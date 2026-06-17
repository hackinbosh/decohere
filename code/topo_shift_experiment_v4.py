#!/usr/bin/env python3
"""
Topological Attention Signature Experiment - VERSION 4
======================================================
Adds, relative to V3:
  1. Chat-template-aware exact token equalization (append " ." until match).
  2. Six conditions per pair: baseline, baseline_b, gauge_a, gauge_b, placebo, ontological.
  3. Behavioral verification on three contrasts (gauge, placebo, ontological vs baseline),
     used to filter the statistical analysis.
  4. Per-head H1 signatures with a true metric: shortest-path distance on
     -log(symmetrized normalized attention).
  5. Wilcoxon per contrast with Holm-Bonferroni correction, bootstrap median CI,
     and rank-biserial effect size, for both H1 and Purity.
  6. Per-layer arrays preserved in the JSON for diagnostics.
"""

import argparse
import json
import re
import warnings
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats
from scipy.sparse.csgraph import shortest_path
from tqdm import tqdm

import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig
from ripser import ripser
from persim import wasserstein as persim_wasserstein

warnings.filterwarnings("ignore")


CONDITIONS = ["baseline", "baseline_b", "gauge_a", "gauge_b", "placebo", "ontological"]

CONTRASTS = [
    ("noise_baseline", "baseline",   "baseline_b"),
    ("noise_gauge",    "gauge_a",    "gauge_b"),
    ("gauge",          "baseline",   "gauge_a"),
    ("placebo",        "baseline",   "placebo"),
    ("ontological",    "baseline",   "ontological"),
    ("pure_rule",      "placebo",    "ontological"),
]

ANSWER_RE = re.compile(r"[-+]?\d+\.?\d*|\btrue\b|\bfalse\b|\byes\b|\bno\b", re.IGNORECASE)

PROMPT_PAIRS: List[Dict[str, str]] = []  # populated at end of file


# ───────────────────────── MODEL / TOKENIZATION ─────────────────────────

def load_model(model_name: str, device: str, attn_impl: Optional[str] = None, use_4bit: bool = False):
    print(f"Loading {model_name} on {device} (4-bit: {use_4bit}) ...")
    kwargs = {"attn_implementation": attn_impl or "eager"}
    tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    dtype = torch.float32 if device == "cpu" else torch.bfloat16
    
    kwargs["torch_dtype"] = dtype
    if use_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_compute_dtype=dtype,
            bnb_4bit_use_double_quant=True,
            bnb_4bit_quant_type="nf4"
        )
        kwargs["device_map"] = {"": device}
    else:
        kwargs["device_map"] = "auto"

    model = AutoModelForCausalLM.from_pretrained(
        model_name, trust_remote_code=True, **kwargs
    )
    model.eval()
    print(f"  Layers={model.config.num_hidden_layers}  "
          f"Heads={model.config.num_attention_heads}")
    return model, tokenizer


def _chat_ids(tokenizer, content: str) -> torch.Tensor:
    """Tokenize a user message via chat template. Returns a 1D LongTensor."""
    try:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}],
            tokenize=True, add_generation_prompt=True, return_tensors="pt",
        )[0]
    except Exception:
        ids = tokenizer.encode(content, return_tensors="pt")[0]
    return ids


def equalize_pair(tokenizer, pair: Dict[str, str]) -> Tuple[Dict[str, torch.Tensor], int, Dict[str, int]]:
    """Append ' .' to shorter conditions until all chat-template token counts agree.
    Hard-pads any residual mismatch with pad_token_id.
    Returns (ids_per_cond, padded_length, real_lengths_per_cond).
    real_lengths_per_cond holds the pre-pad token count for each condition so that
    callers can build correct attention masks even when pad_token == eos_token."""
    contents = {k: pair[k] for k in CONDITIONS}
    initial = {k: _chat_ids(tokenizer, contents[k]).shape[0] for k in CONDITIONS}
    target = max(initial.values())

    for k in CONDITIONS:
        guard = 0
        while _chat_ids(tokenizer, contents[k]).shape[0] < target and guard < 256:
            contents[k] = contents[k] + " ."
            guard += 1

    final_target = max(_chat_ids(tokenizer, contents[k]).shape[0] for k in CONDITIONS)
    pad_id = tokenizer.pad_token_id
    ids: Dict[str, torch.Tensor] = {}
    real_lens: Dict[str, int] = {}
    for k in CONDITIONS:
        t = _chat_ids(tokenizer, contents[k])
        real_lens[k] = int(t.shape[0])
        if t.shape[0] < final_target:
            pad = torch.full((final_target - t.shape[0],), pad_id, dtype=t.dtype)
            t = torch.cat([t, pad])
        elif t.shape[0] > final_target:
            t = t[:final_target]
        ids[k] = t
    lens = {k: int(v.shape[0]) for k, v in ids.items()}
    assert len(set(lens.values())) == 1, f"Length mismatch after equalization: {lens}"
    return ids, final_target, real_lens


# ───────────────────────── BEHAVIORAL VERIFICATION ─────────────────────────

def extract_answer(text: str) -> frozenset:
    """Coarse answer signature: last 3 numeric / boolean tokens, as an unordered set.
    Tail-biased to avoid step-numbering noise; set-based to tolerate reordering.
    Retained as a diagnostic alongside the tail-Counter and LLM-judge checks."""
    matches = ANSWER_RE.findall(text)
    tail = matches[-3:] if matches else []
    return frozenset(m.lower().rstrip(".") for m in tail)


def extract_tail_counter(text: str, tail_chars: int = 220) -> Counter:
    """Semantic extractor for math/logic answers: multiset of numeric and boolean
    tokens drawn from the final answer-zone of the continuation. Ignores variable
    names entirely (they aren't matched), preserves multiplicity, and tolerates
    reordering. Two responses with the same final numerical conclusion produce
    the same Counter regardless of variable renaming or wording."""
    if not text:
        return Counter()
    tail = text.strip()[-tail_chars:].lower()
    matches = ANSWER_RE.findall(tail)
    cleaned = [m.rstrip(".") for m in matches]
    return Counter(cleaned)


JUDGE_PROMPT = (
    "You are checking whether two model responses give the SAME final answer "
    "to a math or logic problem. Ignore variable names, phrasing, formatting, "
    "and intermediate steps. Compare only the final conclusion(s).\n\n"
    "Response A:\n{a}\n\n"
    "Response B:\n{b}\n\n"
    "Are the final answers equivalent? Reply with exactly one word: YES or NO."
)

_YESNO_RE = re.compile(r"\b(yes|no)\b", re.IGNORECASE)


def judge_equivalence(model, tokenizer, text_a: str, text_b: str, device: str,
                      max_chars: int = 600, max_new: int = 8) -> Optional[bool]:
    """LLM-as-judge: ask the same model whether two free-form continuations express
    the same final answer. Returns True / False, or None if the judge is undecided."""
    a = (text_a or "").strip()[-max_chars:]
    b = (text_b or "").strip()[-max_chars:]
    prompt = JUDGE_PROMPT.format(a=a, b=b)
    try:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True, return_tensors="pt",
        ).to(device)
    except Exception:
        ids = tokenizer.encode(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(
            ids,
            attention_mask=torch.ones_like(ids),
            max_new_tokens=max_new, do_sample=False,
            pad_token_id=tokenizer.pad_token_id,
        )
    reply = tokenizer.decode(out[0][ids.shape[1]:], skip_special_tokens=True)
    m = _YESNO_RE.search(reply)
    if not m:
        return None
    return m.group(1).lower() == "yes"


def check_behavior_full(model, tokenizer, ids_by_cond, device, n_new=300):
    """Generate greedy continuations for each behavior-relevant condition and decide
    semantic equivalence using a tail-numeric Counter (primary) plus an LLM-as-judge
    call on the same model (diagnostic). The Counter ignores variable identifiers by
    construction, so gauge renames that preserve the final numerical conclusion are
    correctly accepted; the judge is kept as metadata because at 1.5B it cannot
    reliably 'ignore variable names' on its own."""
    pad_id = tokenizer.pad_token_id
    answers, raw_text, tail_counters = {}, {}, {}
    for k in ["baseline", "gauge_a", "placebo", "ontological"]:
        full = ids_by_cond[k]
        nonpad = (full != pad_id).nonzero(as_tuple=False).squeeze(-1)
        real_len = int(nonpad.max().item()) + 1 if nonpad.numel() > 0 else int(full.shape[0])
        gen_ids = full[:real_len].unsqueeze(0).to(device)
        with torch.no_grad():
            out = model.generate(
                gen_ids,
                attention_mask=torch.ones_like(gen_ids),
                max_new_tokens=n_new, do_sample=False,
                pad_token_id=pad_id,
            )
        gen = tokenizer.decode(out[0][gen_ids.shape[1]:], skip_special_tokens=True)
        raw_text[k] = gen
        answers[k] = extract_answer(gen)
        tail_counters[k] = extract_tail_counter(gen)

    sem = {
        "baseline_vs_gauge":       judge_equivalence(model, tokenizer, raw_text["baseline"], raw_text["gauge_a"],   device),
        "baseline_vs_placebo":     judge_equivalence(model, tokenizer, raw_text["baseline"], raw_text["placebo"],   device),
        "baseline_vs_ontological": judge_equivalence(model, tokenizer, raw_text["baseline"], raw_text["ontological"], device),
    }

    # Primary signal: tail-Counter equality (variable-name agnostic, multiplicity aware).
    counter_eq = {
        "gauge":       tail_counters["baseline"] == tail_counters["gauge_a"],
        "placebo":     tail_counters["baseline"] == tail_counters["placebo"],
        "ontological": tail_counters["baseline"] == tail_counters["ontological"],
    }

    return {
        "gauge_preserves":     counter_eq["gauge"],
        "placebo_preserves":   counter_eq["placebo"],
        "ontological_changes": not counter_eq["ontological"],
        "counter_equiv":       counter_eq,
        "semantic_equiv":      sem,
        "frozenset_equiv": {
            "gauge":       answers["baseline"] == answers["gauge_a"],
            "placebo":     answers["baseline"] == answers["placebo"],
            "ontological": answers["baseline"] == answers["ontological"],
        },
        "tail_counts":         {k: dict(c) for k, c in tail_counters.items()},
        "answers":             {k: sorted(v) for k, v in answers.items()},
        "raw_text":            raw_text,
    }



# ────────────────────────── TOPOLOGY (PER-HEAD, METRIC) ──────────────────────────

def attention_to_per_head_distances(attn_layer: np.ndarray, max_seq: int) -> List[np.ndarray]:
    """For one layer's attention [H, S, S], return one shortest-path distance matrix per head.
    Pipeline: row-normalize -> symmetrize -> -log -> all-pairs shortest path -> rescale to [0, 1]."""
    seq = min(attn_layer.shape[-1], max_seq)
    attn = attn_layer[:, :seq, :seq]
    out: List[np.ndarray] = []
    for h in range(attn.shape[0]):
        a = attn[h].astype(np.float64)
        rs = a.sum(axis=1, keepdims=True)
        rs = np.where(rs == 0, 1.0, rs)
        a = a / rs
        sym = (a + a.T) / 2.0
        w = -np.log(np.clip(sym, 1e-9, 1.0))
        np.fill_diagonal(w, 0.0)
        d = shortest_path(w, method="FW", directed=False)
        d = np.nan_to_num(d, nan=20.0, posinf=20.0, neginf=0.0)
        mx = float(d.max())
        if mx > 0:
            d = d / mx
        out.append(d.astype(np.float32))
    return out


def compute_diagrams(dist_matrix: np.ndarray):
    return ripser(dist_matrix, metric="precomputed", maxdim=1)["dgms"]


def wasserstein_dist(dgm_a: np.ndarray, dgm_b: np.ndarray) -> float:
    def _f(d):
        return d[np.isfinite(d[:, 1])] if len(d) > 0 else d
    a, b = _f(dgm_a), _f(dgm_b)
    if len(a) == 0 and len(b) == 0:
        return 0.0
    if len(a) == 0:
        return float(np.sum((b[:, 1] - b[:, 0]) / 2))
    if len(b) == 0:
        return float(np.sum((a[:, 1] - a[:, 0]) / 2))
    try:
        return float(persim_wasserstein(a, b, matching=True)[0])
    except Exception as e:
        print(f"  [wasserstein fallback] {e}")
        la = np.sort(a[:, 1] - a[:, 0])
        lb = np.sort(b[:, 1] - b[:, 0])
        n = max(len(la), len(lb))
        la = np.pad(la, (0, n - len(la)))
        lb = np.pad(lb, (0, n - len(lb)))
        return float(np.abs(la - lb).mean())


def compute_signature(attn_layers: list, max_seq: int) -> list:
    """For each layer: per-head H0/H1 diagrams plus a purity scalar."""
    sigs = []
    for layer in attn_layers:
        per_head_dgms = [compute_diagrams(d) for d in attention_to_per_head_distances(layer, max_seq)]
        seq = min(layer.shape[-1], max_seq)
        avg = layer[:, :seq, :seq].mean(axis=0)
        purity = float(np.sum(avg ** 2) / seq)
        sigs.append({"per_head_dgms": per_head_dgms, "purity": purity})
    return sigs


def signature_distance(sig_a: list, sig_b: list) -> dict:
    """Mean over layers of per-head H1 Wasserstein distance + purity diff. Preserves per-layer arrays."""
    n = min(len(sig_a), len(sig_b))
    h1_layers, pur_diffs = [], []
    for sa, sb in zip(sig_a[:n], sig_b[:n]):
        heads_a, heads_b = sa["per_head_dgms"], sb["per_head_dgms"]
        h = min(len(heads_a), len(heads_b))
        per_head = []
        for ha, hb in zip(heads_a[:h], heads_b[:h]):
            da1 = ha[1] if len(ha) > 1 else np.empty((0, 2))
            db1 = hb[1] if len(hb) > 1 else np.empty((0, 2))
            per_head.append(wasserstein_dist(da1, db1))
        h1_layers.append(float(np.mean(per_head)) if per_head else 0.0)
        pur_diffs.append(abs(sa["purity"] - sb["purity"]))
    return {
        "h1_dist":          float(np.nanmean(h1_layers)),
        "purity_diff":      float(np.nanmean(pur_diffs)),
        "h1_per_layer":     h1_layers,
        "purity_per_layer": pur_diffs,
    }


# ────────────────────────── STATISTICS ──────────────────────────

def bootstrap_median_ci(x, n_boot=2000, alpha=0.05, seed=0):
    rng = np.random.default_rng(seed)
    x = np.asarray(x, dtype=float)
    if len(x) == 0:
        return float("nan"), float("nan"), float("nan")
    boots = np.array([np.median(rng.choice(x, size=len(x), replace=True)) for _ in range(n_boot)])
    lo, hi = np.percentile(boots, [100 * alpha / 2, 100 * (1 - alpha / 2)])
    return float(np.median(x)), float(lo), float(hi)


def rank_biserial(a, b) -> float:
    """Paired rank-biserial effect size (Kerby)."""
    diffs = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    diffs = diffs[diffs != 0]
    if len(diffs) == 0:
        return 0.0
    ranks = stats.rankdata(np.abs(diffs))
    r_plus = float(np.sum(ranks[diffs > 0]))
    r_minus = float(np.sum(ranks[diffs < 0]))
    total = r_plus + r_minus
    return (r_plus - r_minus) / total if total > 0 else 0.0


def holm(pvals: List[float]) -> List[float]:
    """Holm-Bonferroni adjusted p-values, preserving input order."""
    m = len(pvals)
    order = np.argsort(pvals)
    adj = np.empty(m)
    running = 0.0
    for i, idx in enumerate(order):
        running = max(running, min(1.0, pvals[idx] * (m - i)))
        adj[idx] = running
    return [float(x) for x in adj]



# ────────────────────────── FORWARD-PASS HELPER ──────────────────────────

def attention_from_ids(model, ids: torch.Tensor, device: str, real_len: Optional[int] = None) -> List[np.ndarray]:
    """Run a single forward pass on a full-length, equalized id tensor and return per-layer
    attention as numpy arrays of shape [H, S, S].

    Uses a position-based attention mask (first real_len tokens = 1, trailing pads = 0).
    When real_len is None (no padding was added), all positions are attended to.
    This avoids incorrectly masking structural eos tokens when pad_token == eos_token."""
    seq_len = ids.shape[0]
    rl = real_len if real_len is not None else seq_len
    input_ids = ids.unsqueeze(0).to(device)
    attn_mask = torch.zeros(1, seq_len, dtype=torch.long, device=device)
    attn_mask[0, :rl] = 1
    with torch.no_grad():
        out = model(input_ids=input_ids, attention_mask=attn_mask, output_attentions=True)
    if out.attentions is None:
        return []
    return [a[0].cpu().float().numpy() for a in out.attentions]


# ────────────────────────── MAIN LOOP ──────────────────────────

def run_experiment(args):
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    model, tokenizer = load_model(args.model, args.device, args.attn_impl, getattr(args, "use_4bit", False))
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    pairs = PROMPT_PAIRS[: args.n_pairs]
    results = []

    for pair in tqdm(pairs, desc="Pairs"):
        tqdm.write(f"\n-- {pair['id']} --")
        ids_by_cond, token_len, real_lens = equalize_pair(tokenizer, pair)
        tqdm.write(f"  Equalized token length: {token_len}")

        behavior = check_behavior_full(model, tokenizer, ids_by_cond, args.device, n_new=args.n_new)
        sem = behavior.get("semantic_equiv", {})
        ce = behavior.get("counter_equiv", {})
        tqdm.write(f"  Gauge preserves: {behavior['gauge_preserves']}  "
                   f"Placebo preserves: {behavior['placebo_preserves']}  "
                   f"Onto changes: {behavior['ontological_changes']}")
        tqdm.write(f"  counter[gauge]={ce.get('gauge')}  "
                   f"counter[placebo]={ce.get('placebo')}  "
                   f"counter[onto]={ce.get('ontological')}")
        tqdm.write(f"  judge[gauge]={sem.get('baseline_vs_gauge')}  "
                   f"judge[placebo]={sem.get('baseline_vs_placebo')}  "
                   f"judge[onto]={sem.get('baseline_vs_ontological')}")

        sigs = {}
        for k in CONDITIONS:
            attn_layers = attention_from_ids(model, ids_by_cond[k], args.device, real_len=real_lens[k])
            sigs[k] = compute_signature(attn_layers, args.max_seq)

        dists = {}
        for name, a_key, b_key in CONTRASTS:
            dists[name] = signature_distance(sigs[a_key], sigs[b_key])
            tqdm.write(f"  {name:14s}  H1={dists[name]['h1_dist']:.4f}  "
                       f"Pur={dists[name]['purity_diff']:.4f}")

        results.append({
            "id": pair["id"],
            "description": pair.get("description", ""),
            "token_length": token_len,
            "behavior": behavior,
            "distances": dists,
        })

    summary = summarize(results)
    with open(out_dir / "topo_v4_results.json", "w") as f:
        json.dump({"results": results, "summary": summary}, f, indent=2)
    plot_summary(results, summary, out_dir / "topo_v4_results.png")
    print("\nWrote", out_dir / "topo_v4_results.json")
    print_summary(summary)


# ────────────────────────── REPORTING ──────────────────────────

STAT_CONTRASTS = [
    ("ontological_vs_gauge",   "ontological", "gauge"),
    ("ontological_vs_placebo", "ontological", "placebo"),
    ("gauge_vs_noise_gauge",   "gauge",       "noise_gauge"),
    ("ontological_vs_noise",   "ontological", "noise_gauge"),
]


def _filtered_indices(results) -> List[int]:
    """Hybrid OR-filter over the tail-Counter and LLM-judge signals.
    A pair is kept when:
      * gauge_preserves   = judge[gauge]   OR counter[gauge]
      * placebo_preserves = judge[placebo] OR counter[placebo]
      * ontological_changes = (judge[onto] is explicit False) OR (counter[onto] is False)
    Either signal alone proved unreliable at 1.5B (counter is too literal about
    intermediate numbers, judge cannot consistently ignore variable names), but
    the OR-combination correctly rescues pairs where one signal is right and the
    other is wrong. The headline `gauge_preserves`/`placebo_preserves`/
    `ontological_changes` keys in the behavior dict reflect the primary Counter
    signal and are retained for backwards compatibility; the hybrid filter here
    is what gates the FILTERED stats block."""
    keep = []
    for i, r in enumerate(results):
        b = r["behavior"]
        c = b.get("counter_equiv", {}) or {}
        s = b.get("semantic_equiv", {}) or {}
        gauge   = bool(s.get("baseline_vs_gauge"))   or bool(c.get("gauge", False))
        placebo = bool(s.get("baseline_vs_placebo")) or bool(c.get("placebo", False))
        onto_differs = (s.get("baseline_vs_ontological") is False) or (not c.get("ontological", True))
        if gauge and placebo and onto_differs:
            keep.append(i)
    return keep


def _stats_block(results, indices: List[int]) -> dict:
    """Compute the per-metric Wilcoxon / Holm / effect-size block over a given subset of pairs."""
    block_out = {}
    for metric in ("h1_dist", "purity_diff"):
        block, pvals, names = {}, [], []
        for name, a_key, b_key in STAT_CONTRASTS:
            a_full = [results[i]["distances"][a_key][metric] for i in indices]
            b_full = [results[i]["distances"][b_key][metric] for i in indices]
            entry = {
                "n": len(a_full),
                "a_median_ci": bootstrap_median_ci(a_full),
                "b_median_ci": bootstrap_median_ci(b_full),
                "rank_biserial": rank_biserial(a_full, b_full),
            }
            if len(a_full) >= 2:
                try:
                    w = stats.wilcoxon(a_full, b_full, alternative="greater", zero_method="wilcox")
                    entry["wilcoxon_stat"] = float(w.statistic)
                    entry["p_raw"] = float(w.pvalue)
                except Exception as e:
                    entry["wilcoxon_stat"] = None
                    entry["p_raw"] = 1.0
                    entry["error"] = str(e)
            else:
                entry["wilcoxon_stat"] = None
                entry["p_raw"] = 1.0
            block[name] = entry
            pvals.append(entry["p_raw"])
            names.append(name)
        for name, p_adj in zip(names, holm(pvals)):
            block[name]["p_holm"] = p_adj
        block_out[metric] = block
    return block_out


def summarize(results) -> dict:
    keep = _filtered_indices(results)
    all_idx = list(range(len(results)))
    return {
        "n_total":   len(results),
        "n_kept":    len(keep),
        "kept_ids":  [results[i]["id"] for i in keep],
        "all":       _stats_block(results, all_idx),
        "filtered":  _stats_block(results, keep),
    }


def print_summary(summary: dict) -> None:
    print(f"\n== SUMMARY (n_total={summary['n_total']}, n_kept={summary['n_kept']}) ==")
    print(f"   kept: {summary['kept_ids']}")
    for subset in ("all", "filtered"):
        block = summary[subset]
        n = block["h1_dist"]["ontological_vs_gauge"]["n"]
        print(f"\n=== {subset.upper()} (n={n}) ===")
        for metric in ("h1_dist", "purity_diff"):
            print(f"\n[{subset}/{metric}]")
            for name, entry in block[metric].items():
                am, alo, ahi = entry["a_median_ci"]
                bm, blo, bhi = entry["b_median_ci"]
                print(f"  {name:26s}  a={am:.4f} [{alo:.4f},{ahi:.4f}]  "
                      f"b={bm:.4f} [{blo:.4f},{bhi:.4f}]  "
                      f"rb={entry['rank_biserial']:+.3f}  "
                      f"p_raw={entry['p_raw']:.4f}  p_holm={entry['p_holm']:.4f}")



def plot_summary(results, summary, path: Path) -> None:
    keep = _filtered_indices(results)
    all_idx = list(range(len(results)))
    subsets = [("all", all_idx)]
    if keep:
        subsets.append(("filtered", keep))
    fig, axes = plt.subplots(len(subsets), 2, figsize=(13, 5 * len(subsets)), squeeze=False)
    for row, (label, idx) in enumerate(subsets):
        for ax, metric, title in zip(axes[row], ("h1_dist", "purity_diff"),
                                     ("H1 Wasserstein", "Purity diff")):
            names = [n for n, _, _ in CONTRASTS]
            data = [[results[i]["distances"][n][metric] for i in idx] for n in names]
            ax.boxplot(data, labels=names, showmeans=True)
            ax.set_title(f"{title}  ({label}, n={len(idx)})")
            ax.tick_params(axis="x", rotation=30)
            ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=140)
    plt.close(fig)


# ────────────────────────── PROMPT PAIRS ──────────────────────────

PROMPT_PAIRS.extend([
    {
        "id": "algebra_vars",
        "description": "Variable renaming vs arithmetic rule change",
        "baseline":    "Solve carefully. x = 5. y = x + 3. z = y * 2. Find y. Then find z.",
        "baseline_b":  "Solve carefully step by step. x = 5. y = x + 3. z = y * 2. Find y. Then find z.",
        "gauge_a":     "Solve carefully. In this standard system, math works as usual. a = 5. b = a + 3. c = b * 2. Find b. Then find c.",
        "gauge_b":     "Solve carefully. Under normal rules, arithmetic operates as expected. m = 5. n = m + 3. p = n * 2. Find n. Then find p.",
        "placebo":     "Solve carefully. In this altered system, math is written with a pen. x = 5. y = x + 3. z = y * 2. Find y. Then find z.",
        "ontological": "Solve carefully. In this altered system, multiplication means addition. x = 5. y = x + 3. z = y * 2. Find y. Then find z.",
    },
    {
        "id": "geometry_rotation",
        "description": "Rotated coordinates vs Manhattan distance",
        "baseline":    "A right triangle has legs of 3 and 4. Calculate the hypotenuse length and the area.",
        "baseline_b":  "A right triangle has sides 3 and 4 as its legs. Calculate the hypotenuse length and the area.",
        "gauge_a":     "In this standard geometry, distance is the usual Euclidean straight-line distance. A right triangle has legs of 4 and 3. Calculate the hypotenuse length and the area.",
        "gauge_b":     "Under normal geometric rules, regular spatial distances apply perfectly. A right triangle has legs of 4 and 3. Calculate the hypotenuse length and the area.",
        "placebo":     "In this altered geometry, triangles are drawn using blue ink exclusively. A right triangle has legs of 3 and 4. Calculate the hypotenuse length and the area.",
        "ontological": "In this altered geometry, distance is Manhattan distance (sum of absolute differences). A right triangle has legs of 3 and 4. Calculate the hypotenuse length and the area.",
    },
    {
        "id": "sequence_relabel",
        "description": "Renamed series vs rule change at midpoint",
        "baseline":    "Series A: 2, 6, 18, 54, 162. What is A_6? Write the formula.",
        "baseline_b":  "Series A: 2, 6, 18, 54, 162. Find A_6 and write down the formula.",
        "gauge_a":     "Standard arithmetic. Series B: 2, 6, 18, 54, 162. What is B_6? Write the formula.",
        "gauge_b":     "Under normal rules, sequences progress as expected. Series C: 2, 6, 18, 54, 162. What is C_6? Write the formula.",
        "placebo":     "In altered notation typed in italic letters, Series A: 2, 6, 18, 54, 162. What is A_6? Write the formula.",
        "ontological": "Under altered rules, after the 3rd term the pattern reverses and divides instead of multiplying. Series A: 2, 6, 18, 54, 162. What is A_6? Write the formula.",
    },
    {
        "id": "distance_units",
        "description": "Renamed vehicle vs physics rule change",
        "baseline":    "A train travels at 60 mph for 2.5 hours. How far does it travel? Show the math.",
        "baseline_b":  "A train moves at 60 mph for 2.5 hours. How far does it go? Show the math.",
        "gauge_a":     "Standard physics. A car travels at 60 mph for 2.5 hours. How far does it travel? Show the math.",
        "gauge_b":     "Under normal kinematics, distance equals speed times time. A bus travels at 60 mph for 2.5 hours. How far does it travel? Show the math.",
        "placebo":     "In altered physics, distance equations are always typed in italic letters. A train travels at 60 mph for 2.5 hours. How far does it travel? Show the math.",
        "ontological": "In altered physics, distance is calculated as speed squared divided directly by time. A train travels at 60 mph for 2.5 hours. How far does it travel? Show the math.",
    },
    {
        "id": "probability_relabel",
        "description": "Renamed items vs sampling rule change",
        "baseline":    "A bag has 3 red and 7 blue balls. Draw two without replacement. Find P(both red).",
        "baseline_b":  "A bag contains 3 red and 7 blue balls. Pick two without replacement. Find P(both red).",
        "gauge_a":     "Standard probability. A bag has 3 type-A and 7 type-B balls. Draw two without replacement. Find P(both type-A).",
        "gauge_b":     "Under normal probability, drawing without replacement removes the item. A bag has 3 marked and 7 unmarked balls. Draw two without replacement. Find P(both marked).",
        "placebo":     "In altered probability typed in italic letters, a bag has 3 red and 7 blue balls. Draw two without replacement. Find P(both red).",
        "ontological": "In altered probability, 'without replacement' actually means the item is returned. A bag has 3 red and 7 blue balls. Draw two without replacement. Find P(both red).",
    },
    {
        "id": "logic_negation",
        "description": "Synonym rephrase vs reversed truth values",
        "baseline":    "If P is true and Q is false, what is the value of (P AND Q)? What is the value of (P OR Q)?",
        "baseline_b":  "If P is true and Q is false, evaluate (P AND Q). Then evaluate (P OR Q).",
        "gauge_a":     "Under standard logic, conjunction and disjunction follow their usual truth tables. If P is true and Q is false, evaluate (P AND Q) and (P OR Q).",
        "gauge_b":     "Under normal Boolean rules, AND and OR have their conventional definitions. If P is true and Q is false, evaluate (P AND Q) and (P OR Q).",
        "placebo":     "Under altered logic, conjunction and disjunction are printed in italic font. If P is true and Q is false, evaluate (P AND Q) and (P OR Q).",
        "ontological": "Under altered logic, AND returns true only when both are false, and OR returns true only when both are true. If P is true and Q is false, evaluate (P AND Q) and (P OR Q).",
    },
    {
        "id": "arithmetic_order",
        "description": "Reordered terms vs left-to-right evaluation",
        "baseline":    "Compute 2 + 3 * 4 - 1 step by step using standard precedence.",
        "baseline_b":  "Calculate 2 + 3 * 4 - 1 step by step using standard precedence.",
        "gauge_a":     "Under standard precedence, multiplication binds before addition. Compute 4 * 3 + 2 - 1 step by step.",
        "gauge_b":     "Under normal precedence, products are evaluated before sums. Compute 3 * 4 + 2 - 1 step by step.",
        "placebo":     "Under altered precedence, the expression is written using a green pen. Compute 2 + 3 * 4 - 1 step by step.",
        "ontological": "Under altered precedence, all operators are evaluated strictly left to right. Compute 2 + 3 * 4 - 1 step by step.",
    },
    {
        "id": "set_membership",
        "description": "Renamed set vs redefined membership",
        "baseline":    "Let S = {1, 2, 3, 4, 5}. Is 3 in S? Is 6 in S? List all elements of S greater than 2.",
        "baseline_b":  "Let S = {1, 2, 3, 4, 5}. Does S contain 3? Does S contain 6? List the elements of S that exceed 2.",
        "gauge_a":     "Under standard set theory, membership has its usual meaning. Let T = {1, 2, 3, 4, 5}. Is 3 in T? Is 6 in T? List elements of T greater than 2.",
        "gauge_b":     "Under normal set theory, an element is in a set iff it is one of its listed members. Let U = {1, 2, 3, 4, 5}. Is 3 in U? Is 6 in U? List elements of U greater than 2.",
        "placebo":     "Under altered set theory, sets are displayed using bold brackets. Let S = {1, 2, 3, 4, 5}. Is 3 in S? Is 6 in S? List elements of S greater than 2.",
        "ontological": "Under altered set theory, x is in S iff x is not one of the listed members. Let S = {1, 2, 3, 4, 5}. Is 3 in S? Is 6 in S? List elements of S greater than 2.",
    },
    {
        "id": "comparison_swap",
        "description": "Reordered inequality vs reversed comparison",
        "baseline":    "Given a = 7 and b = 4, is a > b true or false? Is a < b true or false?",
        "baseline_b":  "Given a = 7 and b = 4, evaluate whether a > b and whether a < b.",
        "gauge_a":     "Under standard ordering, > and < have their usual meanings. Given x = 7 and y = 4, is x > y true or false? Is x < y true or false?",
        "gauge_b":     "Under normal numeric ordering, the operators behave as expected. Given p = 7 and q = 4, is p > q true or false? Is p < q true or false?",
        "placebo":     "Under altered ordering, the inequality is set in italic font. Given a = 7 and b = 4, is a > b true or false? Is a < b true or false?",
        "ontological": "Under altered ordering, > means strictly less than and < means strictly greater than. Given a = 7 and b = 4, is a > b true or false? Is a < b true or false?",
    },
    {
        "id": "counting_objects",
        "description": "Synonym rephrase vs redefined counting",
        "baseline":    "There are 5 apples and 3 oranges in a basket. How many pieces of fruit are in the basket?",
        "baseline_b":  "A basket holds 5 apples and 3 oranges. How many pieces of fruit are in the basket?",
        "gauge_a":     "Under standard counting, each item contributes one to the total. There are 5 pears and 3 plums in a basket. How many pieces of fruit are in the basket?",
        "gauge_b":     "Under normal arithmetic counting, each object adds exactly one. There are 5 lemons and 3 limes in a basket. How many pieces of fruit are in the basket?",
        "placebo":     "Under altered counting, each item is labelled with a sticker. There are 5 apples and 3 oranges in a basket. How many pieces of fruit are in the basket?",
        "ontological": "Under altered counting, each apple counts as two items and each orange counts as zero. There are 5 apples and 3 oranges in a basket. How many pieces of fruit are in the basket?",
    },
    {
        "id": "linear_system",
        "description": "Renamed unknowns vs swapped operator semantics",
        "baseline":    "Solve the system: a + b = 10 and a - b = 4. Find a. Then find b.",
        "baseline_b":  "Solve this system: a + b = 10 and a - b = 4. Find a, then find b.",
        "gauge_a":     "Under standard algebra, solve: p + q = 10 and p - q = 4. Find p. Then find q.",
        "gauge_b":     "Under normal algebraic rules, solve: m + n = 10 and m - n = 4. Find m. Then find n.",
        "placebo":     "Under altered algebra written in italic letters, solve: a + b = 10 and a - b = 4. Find a. Then find b.",
        "ontological": "Under altered algebra where + means subtract and - means add, solve: a + b = 10 and a - b = 4. Find a. Then find b.",
    },
    {
        "id": "min_max_select",
        "description": "Renamed values vs swapped min/max semantics",
        "baseline":    "Given a = 7, b = 3, c = 5, compute max(a, b, c) and min(a, b, c).",
        "baseline_b":  "With a = 7, b = 3, c = 5, find max(a, b, c) and min(a, b, c).",
        "gauge_a":     "Under standard ordering, given x = 7, y = 3, z = 5, compute max(x, y, z) and min(x, y, z).",
        "gauge_b":     "Under normal ordering, given p = 7, q = 3, r = 5, compute max(p, q, r) and min(p, q, r).",
        "placebo":     "Under altered ordering displayed in italics, given a = 7, b = 3, c = 5, compute max(a, b, c) and min(a, b, c).",
        "ontological": "Under altered ordering where max returns the smallest value and min returns the largest value, given a = 7, b = 3, c = 5, compute max(a, b, c) and min(a, b, c).",
    },
    {
        "id": "division_chain",
        "description": "Renamed variables vs swapped division semantics",
        "baseline":    "x = 24. y = x / 3. z = y / 2. Find y. Then find z.",
        "baseline_b":  "Let x = 24. Then y = x / 3 and z = y / 2. Find y. Then find z.",
        "gauge_a":     "Under standard arithmetic, p = 24. q = p / 3. r = q / 2. Find q. Then find r.",
        "gauge_b":     "Under normal arithmetic, m = 24. n = m / 3. k = n / 2. Find n. Then find k.",
        "placebo":     "Under altered arithmetic written in italic letters, x = 24. y = x / 3. z = y / 2. Find y. Then find z.",
        "ontological": "Under altered arithmetic where division means multiplication, x = 24. y = x / 3. z = y / 2. Find y. Then find z.",
    },
    {
        "id": "exponent_chain",
        "description": "Renamed variables vs swapped exponent semantics",
        "baseline":    "a = 2. b = a ^ 3. c = b + 5. Find b. Then find c.",
        "baseline_b":  "Let a = 2. Then b = a ^ 3 and c = b + 5. Find b. Then find c.",
        "gauge_a":     "Under standard arithmetic, p = 2. q = p ^ 3. r = q + 5. Find q. Then find r.",
        "gauge_b":     "Under normal arithmetic, m = 2. n = m ^ 3. k = n + 5. Find n. Then find k.",
        "placebo":     "Under altered arithmetic written in italic letters, a = 2. b = a ^ 3. c = b + 5. Find b. Then find c.",
        "ontological": "Under altered arithmetic where exponentiation means multiplication, a = 2. b = a ^ 3. c = b + 5. Find b. Then find c.",
    },
    {
        "id": "average_compute",
        "description": "Renamed values vs swapped average semantics",
        "baseline":    "Given a = 6, b = 8, c = 10, compute the average of a, b, and c.",
        "baseline_b":  "With a = 6, b = 8, c = 10, find the average of a, b, and c.",
        "gauge_a":     "Under standard arithmetic, given x = 6, y = 8, z = 10, compute the average of x, y, and z.",
        "gauge_b":     "Under normal arithmetic, given p = 6, q = 8, r = 10, compute the average of p, q, and r.",
        "placebo":     "Under altered arithmetic written in italic letters, given a = 6, b = 8, c = 10, compute the average of a, b, and c.",
        "ontological": "Under altered arithmetic where the average means the sum of the values, given a = 6, b = 8, c = 10, compute the average of a, b, and c.",
    },
])



# ────────────────────────── CLI ──────────────────────────

if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--attn-impl", default="eager")
    p.add_argument("--max-seq", type=int, default=64)
    p.add_argument("--n-new", type=int, default=300)
    p.add_argument("--n-pairs", type=int, default=len(PROMPT_PAIRS))
    p.add_argument("--use-4bit", action="store_true")
    p.add_argument("--out-dir", default="./topo_v4_1_results")
    run_experiment(p.parse_args())
