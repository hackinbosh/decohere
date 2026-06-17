import os
import json
import torch
import argparse
from tqdm import tqdm
import numpy as np
os.environ["HF_HOME"] = "/workspace/huggingface_cache"
from topo_shift_experiment_v4 import load_model
from decoherence_gate import _find_rule_range_inference, _forward_with_states, _build_per_token_feats, load_probe
from train_per_token_probe import get_rule_range_for_pair

def _score(text: str, ans: str) -> bool:
    res = ans.lower().strip() in text.lower().strip()
    safe_text = text.strip().encode('ascii', 'ignore').decode('ascii')
    print(f"    -> [Ans: '{ans}', Text: '{safe_text}'] => {res}")
    return res

def generate_tcad(model, tokenizer, prompt: str, ckpt, alpha: float, threshold: float = 0.5, max_new_tokens=100, device="cuda", rule_range=None, always_on=False):
    try:
        ids = tokenizer.apply_chat_template([{"role": "user", "content": prompt}], tokenize=True, add_generation_prompt=True, return_tensors="pt").to(device)
    except Exception:
        ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
        
    out_pre = _forward_with_states(model, ids)
    
    with torch.no_grad():
        out_base = model.generate(
            input_ids=ids, 
            max_new_tokens=max_new_tokens, 
            pad_token_id=tokenizer.eos_token_id, 
            repetition_penalty=1.1, 
            do_sample=False
        )
    text_base = tokenizer.decode(out_base[0][ids.shape[1]:], skip_special_tokens=True)
    
    print(f"\n[DEBUG] prompt: {prompt}")
    print(f"[DEBUG] rule_range: {rule_range}")
    if not rule_range or not ckpt:
        return text_base, text_base, False, 0.0
        
    real_len = int(ids.shape[1])
    layers = ckpt["layers"]
    x = _build_per_token_feats(out_pre.attentions, layers, real_len, rule_range)
    x_std = (x - ckpt["scaler_mean"]) / ckpt["scaler_scale"]
    from scipy.special import expit
    p_fire = float(expit(np.dot(x_std, ckpt["coef"].T) + ckpt["intercept"]).item())
    
    print(f"[DEBUG] p_fire: {p_fire:.4f}")
    
    did_fire = p_fire >= threshold or always_on
    
    if not did_fire:
        return text_base, text_base, False, p_fire
        
    generated = []
    
    neutral_token_id = tokenizer.encode(" ", add_special_tokens=False)[0]
    
    ids_masked = ids.clone()
    for r in rule_range:
        ids_masked[0, r] = neutral_token_id

    # CAA: Hidden Reasoning Vectors
    gate_layer = 33
    layers_module = model.model.layers if hasattr(model, "model") else model.transformer.h
    
    hidden_main = out_pre.hidden_states[gate_layer + 1].detach()
    
    with torch.no_grad():
        out_masked = model(input_ids=ids_masked, output_hidden_states=True, use_cache=False)
    hidden_masked = out_masked.hidden_states[gate_layer + 1].detach()
    
    V = hidden_main - hidden_masked
    
    def hook(module, inputs, output):
        h = output[0]
        if h.shape[1] == V.shape[1]:
            h_steered = h.clone()
            h_steered[:, -1:, :] += alpha * V[:, -1:, :]
            return (h_steered,) + output[1:]
        return output

    handle = layers_module[gate_layer].register_forward_hook(hook)
    
    try:
        with torch.no_grad():
            out_tcad = model.generate(
                input_ids=ids, 
                max_new_tokens=max_new_tokens, 
                pad_token_id=tokenizer.eos_token_id, 
                repetition_penalty=1.1, 
                do_sample=False
            )
    finally:
        handle.remove()

    text_tcad = tokenizer.decode(out_tcad[0][ids.shape[1]:], skip_special_tokens=True)
    return text_base, text_tcad, True, p_fire

def run_benchmark(model_name, alpha, threshold=0.5, limit=50, always_on=False, device="cuda"):
    model, tokenizer = load_model(model_name, device, "eager", False)
    
    slug = "meta_llama_meta_llama_3_1_70b_instruct_l1lr.pt"
    probe_path = os.path.join("probe_weights", slug)
    
    if os.path.exists(probe_path):
        _, ckpt = load_probe(probe_path)
        print(f"Loaded probe: {probe_path} (AUC: {ckpt.get('auc', 0.0):.4f})")
    else:
        print(f"Probe not found at {probe_path}, benchmarking without gate.")
        ckpt = None

    print(f"\nEvaluating Model: {model_name} with alpha={alpha}, threshold={threshold}, limit={limit}, always_on={always_on}")
    
    with open("math_pairs.json", "r") as f:
        pairs = json.load(f)
        
    pairs = pairs[:limit]
        
    results = {
        "ontological": {"total": 0, "base_correct": 0, "tcad_correct": 0, "fires": 0},
        "baseline": {"total": 0, "base_correct": 0, "tcad_correct": 0, "fires": 0},
        "gauge_a": {"total": 0, "base_correct": 0, "tcad_correct": 0, "fires": 0},
    }
    
    for pair in tqdm(pairs):
        rule_range = get_rule_range_for_pair(tokenizer, pair)
        for cond in ["ontological", "baseline", "gauge_a"]:
            prompt = pair[cond] + " Answer with just the final number."
            ans = pair["expected_onto"] if cond == "ontological" else pair["expected_base"]
            
            text_base, text_tcad, did_tcad, p_fire = generate_tcad(model, tokenizer, prompt, ckpt, alpha, threshold, 150, device, rule_range, always_on)
            
            if cond == "baseline" and did_tcad and not always_on:
                print(f"    [WARNING] Baseline prompt fired the probe (p={p_fire:.4f}): '{prompt}'")
                
            s_base = _score(text_base, ans)
            s_tcad = _score(text_tcad, ans)
            
            results[cond]["total"] += 1
            if s_base: results[cond]["base_correct"] += 1
            if s_tcad: results[cond]["tcad_correct"] += 1
            if did_tcad: results[cond]["fires"] += 1
            
    print("\n--- RESULTS ---")
    for cond, metrics in results.items():
        total = metrics["total"]
        if total == 0: continue
        print(f"\n[{cond.upper()}]")
        print(f"  Fire Rate:      {metrics['fires']}/{total} ({(metrics['fires']/total)*100:.1f}%)")
        print(f"  Base Accuracy:  {metrics['base_correct']}/{total} ({(metrics['base_correct']/total)*100:.1f}%)")
        print(f"  T-CAD Accuracy: {metrics['tcad_correct']}/{total} ({(metrics['tcad_correct']/total)*100:.1f}%)")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-7B-Instruct")
    parser.add_argument("--alpha", type=float, default=3.0)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--limit", type=int, default=30)
    parser.add_argument("--always-on", action="store_true", help="Force T-CAD generation regardless of probe output")
    args = parser.parse_args()
    run_benchmark(args.model, args.alpha, args.threshold, args.limit, args.always_on)
