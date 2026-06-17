#!/usr/bin/env python3
"""
extract_probe_features.py
=========================
Step 1 of the Decoherence Gate critical path.

For a given model, runs each of the 16 PROMPT_PAIRS through all 6 conditions
(baseline, baseline_b, gauge_a, gauge_b, placebo, ontological) and captures
per-layer attention + hidden-state features needed to train the probe.

Reuses the equalization / forward-pass machinery already proven in
topo_shift_experiment_v4.py; nothing about the prompts or padding logic
changes here.

Output: probe_features/{model_slug}_features.npz  + sidecar JSON.
"""

import argparse
import json
import re
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from tqdm import tqdm

from topo_shift_experiment_v4 import (
    CONDITIONS,
    equalize_pair,
    load_model,
)


def _slug(model_name: str) -> str:
    return re.sub(r"[^a-zA-Z0-9]+", "_", model_name).strip("_").lower()


def _per_layer_features(
    attn_layer: np.ndarray,
    hidden_layer: np.ndarray,
    real_len: int,
) -> Dict[str, np.ndarray]:
    """Compute raw per-layer features from one layer's attention + hidden state.

    attn_layer:    [H, S, S]   attention weights for this layer
    hidden_layer:  [S, d]      residual stream entering / leaving this layer
    real_len:      number of non-pad tokens (rows/cols actually meaningful)
    """
    S = attn_layer.shape[-1]
    rl = max(1, min(real_len, S))
    a = attn_layer[:, :rl, :rl].astype(np.float64)         # [H, rl, rl]

    # Row-normalize defensively (eager attention can have tiny float drift).
    rs = a.sum(axis=-1, keepdims=True)
    rs = np.where(rs == 0, 1.0, rs)
    a = a / rs

    # Per-head purity = sum_ij p_ij^2 / rl  (matches v4 definition).
    purity_per_head = (a ** 2).sum(axis=(1, 2)) / rl                       # [H]

    # Per-head attention entropy = mean over rows of -sum_j p log p.
    p_log = np.where(a > 0, a * np.log(np.clip(a, 1e-12, 1.0)), 0.0)
    row_entropy = -p_log.sum(axis=-1)                                      # [H, rl]
    entropy_per_head = row_entropy.mean(axis=-1)                           # [H]

    # Mean attention matrix (across heads) - kept at fixed S to simplify
    # downstream slicing; padded rows/cols are zero by construction since we
    # only sliced the real-len corner.
    mean_attn_full = np.zeros((S, S), dtype=np.float32)
    mean_attn_full[:rl, :rl] = a.mean(axis=0).astype(np.float32)

    # Hidden-state pooled summaries.
    h_real = hidden_layer[:rl].astype(np.float32)                           # [rl, d]
    h_last = hidden_layer[rl - 1].astype(np.float32)                        # [d]
    h_mean = h_real.mean(axis=0)                                            # [d]
    h_norm = float(np.linalg.norm(h_last))

    return {
        "mean_attn":         mean_attn_full,
        "purity_per_head":   purity_per_head.astype(np.float32),
        "entropy_per_head":  entropy_per_head.astype(np.float32),
        "hidden_last":       h_last,
        "hidden_mean":       h_mean,
        "hidden_norm":       np.float32(h_norm),
    }


def _forward_with_states(model, ids: torch.Tensor, device: str, real_len: int):
    seq_len = ids.shape[0]
    input_ids = ids.unsqueeze(0).to(device)
    attn_mask = torch.zeros(1, seq_len, dtype=torch.long, device=device)
    attn_mask[0, :real_len] = 1
    with torch.no_grad():
        out = model(
            input_ids=input_ids,
            attention_mask=attn_mask,
            output_attentions=True,
            output_hidden_states=True,
        )
    attns = [a[0].cpu().float().numpy() for a in out.attentions]
    # hidden_states is a tuple of length n_layers+1 (embeddings + each layer).
    # We use the layer outputs (indices 1..n_layers) so index i lines up with
    # attention layer i.
    hiddens = [h[0].cpu().float().numpy() for h in out.hidden_states[1:]]
    return attns, hiddens


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen2.5-1.5B-Instruct")
    ap.add_argument("--slug", default=None,
                    help="Override the auto-derived slug (useful when --model is a local path)")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--attn-impl", default="eager")
    ap.add_argument("--use-4bit", action="store_true")
    ap.add_argument("--dataset", default=None, help="Path to a custom JSON dataset of pairs")
    ap.add_argument("--n-pairs", type=int, default=None)
    ap.add_argument("--out-dir", default="./probe_features")
    args = ap.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    slug = args.slug if args.slug else _slug(args.model)

    model, tokenizer = load_model(args.model, args.device, args.attn_impl, getattr(args, "use_4bit", False))
    if model.config.pad_token_id is None:
        model.config.pad_token_id = tokenizer.pad_token_id

    if args.dataset:
        with open(args.dataset) as f:
            pairs = json.load(f)
        print(f"Loaded {len(pairs)} pairs from {args.dataset}")
    else:
        raise ValueError("Must provide --dataset")

    if args.n_pairs is not None:
        pairs = pairs[: args.n_pairs]
    n_layers = model.config.num_hidden_layers
    n_heads = model.config.num_attention_heads
    d_model = model.config.hidden_size

    # Storage arrays sized [n_pairs, n_conditions, n_layers, ...]
    n_p, n_c = len(pairs), len(CONDITIONS)
    purity = np.zeros((n_p, n_c, n_layers, n_heads), dtype=np.float32)
    entropy = np.zeros((n_p, n_c, n_layers, n_heads), dtype=np.float32)
    hid_last = np.zeros((n_p, n_c, n_layers, d_model), dtype=np.float32)
    hid_mean = np.zeros((n_p, n_c, n_layers, d_model), dtype=np.float32)
    hid_norm = np.zeros((n_p, n_c, n_layers), dtype=np.float32)
    # Mean attention is large; store at fixed seq_len per-pair.
    mean_attn_list: List[np.ndarray] = []  # per pair, [n_c, n_layers, S, S]
    seq_lens: List[int] = []

    pair_ids = [p["id"] for p in pairs]
    prompts_text = {k: [] for k in CONDITIONS}

    for pi, pair in enumerate(tqdm(pairs, desc="Pairs")):
        ids_by_cond, S, real_lens = equalize_pair(tokenizer, pair)
        seq_lens.append(S)
        for k in CONDITIONS:
            prompts_text[k].append(pair[k])
        attn_block = np.zeros((n_c, n_layers, S, S), dtype=np.float32)
        for ci, cond in enumerate(CONDITIONS):
            attns, hiddens = _forward_with_states(
                model, ids_by_cond[cond], args.device, real_lens[cond]
            )
            for li in range(n_layers):
                feat = _per_layer_features(attns[li], hiddens[li], real_lens[cond])
                purity[pi, ci, li]  = feat["purity_per_head"]
                entropy[pi, ci, li] = feat["entropy_per_head"]
                hid_last[pi, ci, li] = feat["hidden_last"]
                hid_mean[pi, ci, li] = feat["hidden_mean"]
                hid_norm[pi, ci, li] = feat["hidden_norm"]
                attn_block[ci, li] = feat["mean_attn"]
        mean_attn_list.append(attn_block)

    npz_path = out_dir / f"{slug}_features.npz"
    # mean_attn is ragged across pairs (different S per pair); build an
    # explicit 1-D object array so numpy does not try to stack the inner
    # arrays into a single dense tensor.
    mean_attn_obj = np.empty(len(mean_attn_list), dtype=object)
    for _i, _arr in enumerate(mean_attn_list):
        mean_attn_obj[_i] = _arr
    np.savez_compressed(
        npz_path,
        purity=purity,
        entropy=entropy,
        hid_last=hid_last,
        hid_mean=hid_mean,
        hid_norm=hid_norm,
        mean_attn=mean_attn_obj,
        seq_lens=np.array(seq_lens, dtype=np.int32),
    )
    side = {
        "model": args.model,
        "slug": slug,
        "n_layers": n_layers,
        "n_heads": n_heads,
        "d_model": d_model,
        "conditions": CONDITIONS,
        "pair_ids": pair_ids,
        "prompts": prompts_text,
    }
    with open(out_dir / f"{slug}_features.json", "w") as f:
        json.dump(side, f, indent=2)
    print(f"\nWrote {npz_path}")
    print(f"Wrote {out_dir / f'{slug}_features.json'}")


if __name__ == "__main__":
    main()
