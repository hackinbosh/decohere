"""
probe_utils.py
==============
Feature construction + classifiers shared by train_probe.py and
decoherence_gate.py. Kept as a separate module so the gate can call
the exact same feature builder used during training without import
cycles back into the trainer.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


# Map from feature-extraction model slug to the model label used in
# per_layer_analysis.json. Order: largest peak first (we use the top-3).
PER_LAYER_JSON = "per_layer_analysis.json"
SLUG_TO_LABEL = {
    "qwen_qwen2_5_0_5b_instruct": "Qwen-2.5-0.5B-Instruct  (24 layers, 14 heads)",
    "qwen_qwen2_5_1_5b_instruct": "Qwen-2.5-1.5B-Instruct  (28 layers, 12 heads)",
    "qwen_qwen2_5_3b_instruct":   "Qwen-2.5-3B-Instruct  (36 layers, 16 heads)",
    "google_gemma_2_2b_it":       "Gemma-2-2B-it  (26 layers, 8 heads)",
}


def top3_layers_for(slug: str, per_layer_json: str = PER_LAYER_JSON) -> List[int]:
    """Returns the 3 layer indices with the strongest 'onto vs gauge' Cohen's d.

    If the per-layer JSON has no entry for this slug, falls back to evenly-spaced
    mid/deep layers so the script remains runnable on a fresh model."""
    label = SLUG_TO_LABEL.get(slug)
    try:
        data = json.load(open(per_layer_json))
        arr = data[label]["h1_per_layer"]["onto vs gauge_d"]
        idx = list(map(int, np.argsort(arr)[-3:][::-1]))
        return idx
    except Exception:
        return []  # caller supplies fallback


def _spectral_features(mean_attn: np.ndarray, real_len: int) -> np.ndarray:
    """Top-5 singular values + effective rank of the real-len corner of mean_attn."""
    rl = max(1, min(real_len, mean_attn.shape[0]))
    block = mean_attn[:rl, :rl].astype(np.float64)
    try:
        s = np.linalg.svd(block, compute_uv=False)
    except np.linalg.LinAlgError:
        s = np.zeros(rl)
    top5 = np.zeros(5, dtype=np.float32)
    top5[: min(5, s.shape[0])] = s[: min(5, s.shape[0])].astype(np.float32)
    if s.sum() > 0:
        p = s / s.sum()
        p = p[p > 0]
        eff_rank = float(np.exp(-(p * np.log(p)).sum()))
    else:
        eff_rank = 0.0
    return np.concatenate([top5, np.float32([eff_rank])])


def _persistence_surrogates(mean_attn: np.ndarray, real_len: int) -> np.ndarray:
    """Fast topology surrogates on a 16x16 downsampled distance matrix.

    Returns [mean_edge, max_edge, n_components_at_q50]."""
    rl = max(2, min(real_len, mean_attn.shape[0]))
    block = mean_attn[:rl, :rl].astype(np.float64)
    sym = (block + block.T) / 2.0
    d = -np.log(np.clip(sym, 1e-9, 1.0))
    np.fill_diagonal(d, 0.0)
    if rl > 16:
        idx = np.linspace(0, rl - 1, 16).astype(int)
        d = d[np.ix_(idx, idx)]
    off = d[~np.eye(d.shape[0], dtype=bool)]
    mean_e = float(off.mean()) if off.size else 0.0
    max_e = float(off.max()) if off.size else 0.0
    if off.size:
        thr = float(np.quantile(off, 0.5))
        adj = (d <= thr).astype(np.int32)
        np.fill_diagonal(adj, 0)
        # connected components via union-find
        n = adj.shape[0]
        parent = list(range(n))

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x

        for i in range(n):
            for j in range(i + 1, n):
                if adj[i, j]:
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[ri] = rj
        n_comp = float(len({find(i) for i in range(n)}))
    else:
        n_comp = 1.0
    return np.float32([mean_e, max_e, n_comp])


def build_layer_features(
    purity_h: np.ndarray,         # [H]
    entropy_h: np.ndarray,        # [H]
    mean_attn: np.ndarray,        # [S, S]
    hidden_last: np.ndarray,      # [d]
    hidden_mean: np.ndarray,      # [d]
    hidden_norm: float,
    rest_attn: np.ndarray,        # [S, S] cached "rest manifold" reference
    real_len: int,
    ema_hidden: Optional[np.ndarray] = None,  # [d] running EMA for cos-to-EMA, optional
) -> np.ndarray:
    """Construct the ~30-dim per-layer feature vector documented in the plan."""
    feats: List[float] = []
    feats += [float(entropy_h.mean()), float(entropy_h.std())]
    feats += [float(purity_h.mean()), float(purity_h.std()),
              float(purity_h.min()),  float(purity_h.max())]
    feats += _spectral_features(mean_attn, real_len).tolist()
    # Frobenius distance to cached "rest manifold" attention block.
    rl = max(1, min(real_len, mean_attn.shape[0], rest_attn.shape[0]))
    diff = mean_attn[:rl, :rl] - rest_attn[:rl, :rl]
    feats.append(float(np.linalg.norm(diff)))
    feats += _persistence_surrogates(mean_attn, real_len).tolist()
    feats += [float(np.linalg.norm(hidden_last)),
              float(hidden_last.mean()), float(hidden_last.std())]
    if ema_hidden is not None and np.linalg.norm(ema_hidden) > 0:
        cos = float(
            (hidden_last @ ema_hidden)
            / (np.linalg.norm(hidden_last) * np.linalg.norm(ema_hidden) + 1e-9)
        )
    else:
        cos = 0.0
    feats.append(cos)
    return np.array(feats, dtype=np.float32)


class MLPProbe(nn.Module):
    def __init__(self, in_dim: int, hidden: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, 2),
        )

    def forward(self, x):  # logits
        return self.net(x)
