#!/usr/bin/env python3
"""
decoherence_gate.py
===================
Step 3 of the Decoherence Gate critical path.

Implements the refined design from Part 2 of the plan:
  - Trigger: topology-aware MLP probe (loaded from probe_weights/*_mlp.pt).
  - Branching: Option C -- temperature-sampled residual perturbations at the
    gate layer (cheapest baseline; only escalate to Options A/B if this moves
    the accuracy delta).
  - Collapse: two-stage aggregator -- 75% top-1 agreement shortcut, otherwise
    KL-to-centroid weighted mean.  Optional abstention when even the centroid
    is too high-entropy.

Token-by-token generation. Each step does:
  1. One forward pass with attentions + hidden states -> probe features.
  2. If probe does not fire: emit greedy argmax from base logits.
  3. If probe fires: run K branches by registering a forward_hook on the gate
     layer that perturbs its output with N(0, sigma^2 I) for varying sigma.
     Aggregate next-token distributions via the consensus rule.

KV cache is not used -- single-prompt generation up to a small max_new_tokens
budget is fast enough for the 16-prompt benchmark and the simpler control flow
makes the hook plumbing tractable.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from probe_utils import top3_layers_for, _spectral_features

@dataclass
class GateConfig:
    layers: List[int]
    gate_layer: int
    fire_threshold: float = 0.5
    branch_sigmas: Tuple[float, ...] = (0.0, 0.05, 0.15, 0.30)
    agreement_frac: float = 0.75
    kl_tau: float = 1.0
    abstain_entropy: Optional[float] = None
    max_new_tokens: int = 120
    is_l1lr: bool = False
    coef: Optional[np.ndarray] = None
    intercept: Optional[float] = None


@dataclass
class GateStats:
    fired_steps: int = 0
    total_steps: int = 0
    stage1_hits: int = 0
    abstentions: int = 0
    branch_kls: List[float] = field(default_factory=list)
    forward_time_s: float = 0.0
    branch_time_s: float = 0.0

def load_probe(weights_path: str | Path):
    """Load a probe checkpoint (MLP or L1-LR)."""
    ckpt = torch.load(weights_path, map_location="cpu", weights_only=False)
    if "coef" in ckpt:
        # L1-LR probe
        return None, ckpt
    else:
        # MLP probe
        from probe_utils import MLPProbe
        net = MLPProbe(int(ckpt["in_dim"]))
        net.load_state_dict(ckpt["state_dict"])
        net.eval()
        return net, ckpt


def _layers_module(model):
    """Return the iterable of transformer blocks for HF causal-LM models we use."""
    if hasattr(model, "model") and hasattr(model.model, "layers"):
        return model.model.layers
    if hasattr(model, "transformer") and hasattr(model.transformer, "h"):
        return model.transformer.h
    raise RuntimeError("Unsupported model architecture for gate hook injection.")


def _per_layer_arrays(out_attentions, out_hidden_states, layers: List[int]):
    """Pull just the layers we need out of HF outputs, as numpy arrays."""
    out = []
    for li in layers:
        a = out_attentions[li][0].detach().cpu().float().numpy()       # [H, S, S]
        h = out_hidden_states[li + 1][0].detach().cpu().float().numpy()  # [S, d]
        out.append((a, h))
    return out


def _build_probe_input(arrays, real_len: int, rest_attn_cache, scaler_mean, scaler_scale):
    """Construct the standardized refined feature vector at inference time.

    rest_attn_cache: dict {layer_idx: [S,S] reference mean attention} accumulated
    from earlier generation steps where the gate did NOT fire (rest = consensus
    of "normal" forward passes within this run). On the very first step, it
    falls back to the layer's own attention so the Frobenius distance is 0."""
    parts = []
    for li_idx, (a, h) in enumerate(arrays):
        purity_h = (a ** 2).sum(axis=(1, 2)) / max(1, a.shape[-1])
        # row-normalise to get a proper attention distribution for entropy
        a_norm = a / np.clip(a.sum(axis=-1, keepdims=True), 1e-9, None)
        p_log = np.where(a_norm > 0, a_norm * np.log(np.clip(a_norm, 1e-12, 1.0)), 0.0)
        entropy_h = (-p_log.sum(axis=-1)).mean(axis=-1)
        mean_attn = a_norm.mean(axis=0).astype(np.float32)
        rest = rest_attn_cache.get(li_idx, mean_attn)
        hidden_last = h[real_len - 1] if real_len > 0 else h[-1]
        hidden_mean = h[:real_len].mean(axis=0) if real_len > 0 else h.mean(axis=0)
        vec = build_layer_features(
            purity_h=purity_h.astype(np.float32),
            entropy_h=entropy_h.astype(np.float32),
            mean_attn=mean_attn,
            hidden_last=hidden_last.astype(np.float32),
            hidden_mean=hidden_mean.astype(np.float32),
            hidden_norm=float(np.linalg.norm(hidden_last)),
            rest_attn=rest,
            real_len=real_len,
        )
        parts.append(vec)
    x = np.concatenate(parts).astype(np.float32)
    x = (x - scaler_mean) / np.where(scaler_scale > 0, scaler_scale, 1.0)
    return x


def _consensus_aggregate(branch_logits: torch.Tensor, cfg: GateConfig, stats: GateStats):
    """branch_logits: [K, V].  Returns next-token id (int) or None for abstain."""
    K, V = branch_logits.shape
    probs = F.softmax(branch_logits, dim=-1)            # [K, V]
    top1 = probs.argmax(dim=-1)                          # [K]
    # Stage 1: 75% agreement.
    vals, counts = torch.unique(top1, return_counts=True)
    best = int(counts.argmax())
    if int(counts[best]) >= int(np.ceil(K * cfg.agreement_frac)):
        stats.stage1_hits += 1
        return int(vals[best]), probs.mean(dim=0)
    # Stage 2: KL-to-centroid weighted aggregation.
    centroid = probs.mean(dim=0)                         # [V]
    centroid = centroid / centroid.sum()
    kls = (probs * (torch.log(probs + 1e-12) - torch.log(centroid + 1e-12))).sum(dim=-1)
    stats.branch_kls.extend(kls.tolist())
    w = torch.softmax(-kls / max(cfg.kl_tau, 1e-6), dim=0)  # [K]
    agg = (w.unsqueeze(-1) * probs).sum(dim=0)
    if cfg.abstain_entropy is not None:
        h_agg = -(agg * torch.log(agg + 1e-12)).sum()
        if float(h_agg) > cfg.abstain_entropy:
            stats.abstentions += 1
            return None, agg
    return int(agg.argmax()), agg


@dataclass
class GateRun:
    text: str
    token_ids: List[int]
    stats: GateStats
    fired: bool


def _forward_with_states(model, input_ids: torch.Tensor, past_key_values=None):
    with torch.no_grad():
        out = model(
            input_ids=input_ids,
            past_key_values=past_key_values,
            use_cache=True,
            output_attentions=True,
            output_hidden_states=True,
        )
    return out


def _run_branch(model, input_ids: torch.Tensor, gate_layer: int, sigma: float, base_hidden: torch.Tensor):
    """Run a forward pass that perturbs the residual stream at the output of
    `gate_layer` by N(0, sigma^2 I).  Returns next-token logits [V].

    We achieve this with a forward_hook on layers[gate_layer]: the hook
    replaces the layer's hidden-state output with `base_hidden + noise`.  We
    pass `base_hidden` in explicitly (captured on the unperturbed forward
    pass) so the noise is added to a known reference rather than to whatever
    the second forward happens to produce -- this keeps branches comparable
    across sigma values."""
    layers = _layers_module(model)
    if sigma <= 0.0:
        noise = torch.zeros_like(base_hidden)
    else:
        noise = torch.randn_like(base_hidden) * sigma * base_hidden.std()
    replacement = (base_hidden + noise).to(base_hidden.dtype)

    def hook(module, inputs, output):
        if isinstance(output, tuple):
            return (replacement,) + output[1:]
        return replacement

    handle = layers[gate_layer].register_forward_hook(hook)
    try:
        with torch.no_grad():
            out = model(
                input_ids=input_ids,
                use_cache=False,
            )
    finally:
        handle.remove()
    return out.logits[0, -1].detach().float().cpu()


_RULE_KEYWORDS = (
    "means", "counts as", "calculated", "instead", "only when", "iff",
    "ordering", "subtract", "geometry", "distance is", "precedence",
    "returns", "defined as", "represents", "acts as", "evaluated as"
)


def _find_rule_range_inference(tokenizer, ids: torch.Tensor, prompt: str) -> List[int]:
    """Locate the rule-statement token indices inside the templated `ids[0]`.

    Mirrors the heuristic in `train_per_token_probe.get_rule_range_for_pair` but
    operates without a baseline reference: pick the first sentence in `prompt`
    that contains a rule keyword, tokenise it, and search for the resulting id
    subsequence inside `ids[0]`.

    Returns an empty list if:
      - no sentence contains a rule keyword (e.g. gauge/baseline prompts), OR
      - the keyword sentence's token IDs cannot be found in the prompt.

    An empty list causes `_build_per_token_feats` to fall back to the whole-prompt
    window — which is exactly what the probe sees during training for
    non-ontological conditions.  This is critical for correct OOD transfer:
    gauge prompts MUST return [] so the probe receives the same feature geometry
    it was trained on for the negative class.
    """
    parts = [p.strip() for p in prompt.split('.') if p.strip()]
    rule_sentence = None
    for part in parts:
        if any(k in part.lower() for k in _RULE_KEYWORDS):
            rule_sentence = part
            break
    # No keyword found → this is not a rule-change prompt.  Return empty.
    if rule_sentence is None:
        return []
    if not rule_sentence:
        return []

    rule_ids = tokenizer.encode(rule_sentence, add_special_tokens=False)
    if not rule_ids:
        return []
    seq = ids[0].tolist()
    R = len(rule_ids)
    for start in range(len(seq) - R + 1):
        if seq[start:start + R] == rule_ids:
            return list(range(start, start + R))
    # Try with a leading space prefix (BPE often encodes mid-sentence words
    # with a leading space marker).
    rule_ids2 = tokenizer.encode(" " + rule_sentence, add_special_tokens=False)
    R2 = len(rule_ids2)
    if rule_ids2 and R2 <= len(seq):
        for start in range(len(seq) - R2 + 1):
            if seq[start:start + R2] == rule_ids2:
                return list(range(start, start + R2))

    # Exact ID match failed.  Do NOT fall back to loose token matching —
    # that produces garbage ranges on gauge prompts and causes spurious fires.
    return []


def _build_per_token_feats(out_attentions, layers, rl: int, rule_range: List[int]):
    """Construct the per-token feature vector. Matches training semantics in
    `train_per_token_probe.build_per_token_features`: features are computed over
    the rows of the attention matrix emitted by the rule-statement tokens
    (`rule_range`), not by the last token. If `rule_range` is empty the
    fallback is the whole prompt-prefix window, matching training's fallback."""
    all_feats = []
    for li in layers:
        attn = out_attentions[li][0].detach().cpu().float().numpy()
        ma = attn.mean(axis=0)  # head-averaged; rows already sum to 1 per head

        valid_range = [t for t in rule_range if t < rl]
        if not valid_range:
            subset = ma[:rl, :rl]
            pre_idx = 0
            rule_start, rule_end = 0, rl
        else:
            subset = ma[valid_range, :][:, :rl]
            pre_idx = min(valid_range)
            rule_start, rule_end = valid_range[0], valid_range[-1] + 1

        p_log = np.where(subset > 0, subset * np.log(np.clip(subset, 1e-12, 1.0)), 0.0)
        entropy = -p_log.sum(axis=-1).mean()
        purity = (subset ** 2).sum(axis=-1).mean()
        preamble_attn = subset[:, :pre_idx].sum(axis=-1).mean() if pre_idx > 0 else 0.0
        self_attn = subset[:, rule_start:rule_end].sum(axis=-1).mean()

        # Spectral features dropped to match train_per_token_probe; they are
        # length-dependent (eigenvalues scale with rl) and were the main source
        # of drift between training (fixed-length prompts) and inference
        # (sequence grows each generation step).
        all_feats.append([entropy, purity, preamble_attn, self_attn])
    return np.concatenate(all_feats).astype(np.float32)


def generate_with_gate(
    model,
    tokenizer,
    prompt: str,
    cfg: GateConfig,
    probe_net: Optional[torch.nn.Module],
    scaler_mean: np.ndarray,
    scaler_scale: np.ndarray,
    device: str = "cpu",
    enabled: bool = True,
    force_fire: bool = False,
) -> GateRun:
    """Generate up to cfg.max_new_tokens greedily, consulting the gate at each step.

    If force_fire is True, the branching mechanism fires unconditionally on
    every token (bypassing the probe score). This is the 'always-on ensemble'
    control arm for the ablation study.
    """
    import time

    try:
        ids = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=True, add_generation_prompt=True, return_tensors="pt",
        ).to(device)
    except Exception:
        ids = tokenizer.encode(prompt, return_tensors="pt").to(device)

    # Locate the rule-statement token range once, before generation begins.
    # The prompt prefix does not change during generation, so this index list
    # stays valid for every step. Matches the training-time `rule_range`
    # produced by train_per_token_probe.get_rule_range_for_pair.
    rule_range = _find_rule_range_inference(tokenizer, ids, prompt)

    stats = GateStats()
    generated: List[int] = []
    fired_any = False
    eos_id = tokenizer.eos_token_id

    # Compute p_fire exactly once based on the prompt prefix
    if force_fire:
        p_fire = 1.0
    elif enabled:
        out_pre = _forward_with_states(model, ids)
        real_len = int(ids.shape[1])
        if cfg.is_l1lr:
            x = _build_per_token_feats(out_pre.attentions, cfg.layers, real_len, rule_range)
            x_std = (x - scaler_mean) / scaler_scale
            from scipy.special import expit
            p_fire = float(expit(np.dot(x_std, cfg.coef.T) + cfg.intercept))
        else:
            # MLP probe not fully supported with constant-fire optimization yet
            p_fire = 0.0
    else:
        p_fire = 0.0
        
    is_gated = p_fire >= cfg.fire_threshold
    if is_gated:
        fired_any = True

    curr_ids = ids
    past_key_values = None
    
    for step in range(cfg.max_new_tokens):
        t0 = time.perf_counter()
        out = _forward_with_states(model, curr_ids, past_key_values)
        past_key_values = out.past_key_values
        stats.forward_time_s += time.perf_counter() - t0
        stats.total_steps += 1

        base_logits = out.logits[0, -1].detach().float().cpu()

        # Apply repetition penalty to all tokens (prompt + generated)
        rep_penalty = 1.1
        full_ids = torch.cat([ids, torch.tensor([generated], device=device)], dim=1) if generated else ids
        for token_id in set(full_ids[0].tolist()):
            if base_logits[token_id] < 0:
                base_logits[token_id] *= rep_penalty
            else:
                base_logits[token_id] /= rep_penalty

        if is_gated:
            stats.fired_steps += 1
            base_hidden = out.hidden_states[cfg.gate_layer + 1].detach().to(device)
            tb0 = time.perf_counter()
            branch_logits = []
            for sigma in cfg.branch_sigmas:
                # Run branch using full ids to avoid mutating KV cache
                lg = _run_branch(model, full_ids, cfg.gate_layer, sigma, base_hidden)
                branch_logits.append(lg)
            stats.branch_time_s += time.perf_counter() - tb0
            
            stacked = torch.stack(branch_logits, dim=0)
            decided, _agg = _consensus_aggregate(stacked, cfg, stats)
            if decided is None:
                next_id = int(base_logits.argmax())
            else:
                next_id = int(decided)
        else:
            next_id = int(base_logits.argmax())

        generated.append(next_id)
        if eos_id is not None and next_id == eos_id:
            break
        curr_ids = torch.tensor([[next_id]], device=device)

    text = tokenizer.decode(generated, skip_special_tokens=True)
    return GateRun(text=text, token_ids=generated, stats=stats, fired=fired_any)

