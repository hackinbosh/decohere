
import json
import pathlib
import argparse
import numpy as np
import torch
from torch import nn
from tqdm import tqdm
from sklearn.linear_model import LogisticRegressionCV
from sklearn.metrics import roc_auc_score, balanced_accuracy_score
from transformers import AutoTokenizer

from topo_shift_experiment_v4 import PROMPT_PAIRS, CONDITIONS, equalize_pair
from probe_utils import top3_layers_for, _spectral_features

def standardise_features(X):
    X = np.asarray(X)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    return (X - mean) / std

from typing import List

def get_rule_range_for_pair(tokenizer, pair: dict) -> List[int]:
    """Find the token indices covering the rule statement in the prompt."""
    ids_by_cond, S, real_lens = equalize_pair(tokenizer, pair)
    onto_ids = ids_by_cond['ontological'].tolist()
    
    comma_idx = -1
    period_idx = -1
    
    for idx, t in enumerate(onto_ids):
        s = tokenizer.decode([t])
        if comma_idx == -1 and ',' in s:
            comma_idx = idx
        elif comma_idx != -1 and period_idx == -1 and '.' in s:
            period_idx = idx
            
    if comma_idx != -1 and period_idx != -1:
        # The rule is strictly between the first comma (after 'system') 
        # and the first period (end of rule statement).
        return list(range(comma_idx + 1, period_idx + 1))
        
    return None

def build_per_token_features(mean_attn, rule_range, real_len):
    # mean_attn: [n_layers, S, S]
    # rule_range: List[int]
    
    n_layers = mean_attn.shape[0]
    S = mean_attn.shape[1]
    rl = min(real_len, S)
    
    all_feats = []
    for li in range(n_layers):
        attn = mean_attn[li] # [S, S]
        
        # Slice to rule tokens
        if not rule_range:
            # Fallback to mean if no range
            subset = attn[:rl, :rl]
        else:
            # clip indices to real_len
            valid_range = [t for t in rule_range if t < rl]
            if not valid_range:
                subset = attn[:rl, :rl]
                valid_range = list(range(rl))
            else:
                subset = attn[valid_range, :] # [R, S]
                subset = subset[:, :rl]       # [R, rl]
        
        # Curated features for this layer:
        # 1. Row entropy
        p_log = np.where(subset > 0, subset * np.log(np.clip(subset, 1e-12, 1.0)), 0.0)
        entropy = -p_log.sum(axis=-1).mean()
        
        # 2. Row purity
        purity = (subset**2).sum(axis=-1).mean()
        
        # 3. Attention to preamble (tokens before the rule)
        if rule_range:
            pre_idx = min(rule_range)
            preamble_attn = subset[:, :pre_idx].sum(axis=-1).mean() if pre_idx > 0 else 0.0
            # 4. Self-attention within the rule
            self_attn = subset[:, rule_range[0]:rule_range[-1]+1].sum(axis=-1).mean()
        else:
            preamble_attn = 0.0
            self_attn = purity # fallback
            
        # Spectral features are length-dependent (eigenvalues of an [rl, rl]
        # matrix change with rl during generation) so they are intentionally
        # excluded. The four curated features above are length-invariant when
        # read at fixed rule-token positions thanks to causal masking.
        layer_feats = [entropy, purity, preamble_attn, self_attn]
        all_feats.append(layer_feats)
        
    return np.concatenate(all_feats)

def _lexical_auc(prompts, pair_ids):
    # Same as in train_probe.py
    from sklearn.feature_extraction.text import CountVectorizer
    from sklearn.model_selection import LeaveOneGroupOut
    
    conditions = sorted(prompts.keys())
    texts, y, groups = [], [], []
    for ci, cond in enumerate(conditions):
        label = 1 if cond == "ontological" else 0
        for pi, txt in enumerate(prompts[cond]):
            texts.append(txt)
            y.append(label)
            groups.append(pair_ids[pi])
            
    cv = CountVectorizer(stop_words='english', max_features=500)
    X = cv.fit_transform(texts).toarray()
    y = np.array(y)
    groups = np.array(groups)
    
    logo = LeaveOneGroupOut()
    preds = np.zeros(len(y))
    for train_idx, test_idx in logo.split(X, y, groups):
        clf = LogisticRegressionCV(cv=3, max_iter=1000)
        clf.fit(X[train_idx], y[train_idx])
        preds[test_idx] = clf.predict_proba(X[test_idx])[:, 1]
        
    return roc_auc_score(y, preds)

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--slug", required=True)
    ap.add_argument("--model-path", default=None)
    ap.add_argument("--dataset", default="math_pairs.json", help="Path to a custom JSON dataset of pairs")
    args = ap.parse_args()
    
    # 1. Load data
    feat_dir = pathlib.Path("./probe_features")
    npz = np.load(feat_dir / f"{args.slug}_features.npz", allow_pickle=True)
    with open(feat_dir / f"{args.slug}_features.json") as f:
        side = json.load(f)
        
    # 2. Tokenizer for ranges
    model_name = args.model_path or side['model']
    tokenizer = AutoTokenizer.from_pretrained(model_name)

    # 3. Selected layers
    n_layers = side['n_layers']
    layers = top3_layers_for(args.slug.replace("_lex", "").replace("_math", "")) or list(range(n_layers))
    print(f"Using layers: {layers}")

    # 4. Load pairs (from sidecar or lexical_pairs.json)
    if args.dataset:
        with open(args.dataset) as f:
            all_pairs = json.load(f)
    elif 'lex' in args.slug:
        with open("lexical_pairs.json") as f:
            all_pairs = json.load(f)
    else:
        raise ValueError("Must provide --dataset")
        
    # mean_attn_obj: [n_pairs] elements each [n_c, n_layers, S, S]
    mean_attn_all = npz['mean_attn']
    seq_lens = npz['seq_lens']
    
    X, y, groups = [], [], []
    pair_ids = side['pair_ids']
    
    for pi, pair_id in enumerate(tqdm(pair_ids, desc="Processing pairs")):
        # Find rule range once per pair
        pair = next(p for p in all_pairs if p['id'] == pair_id)
        rule_range = get_rule_range_for_pair(tokenizer, pair)

        pair_attn = mean_attn_all[pi] # [n_c, n_layers, S, S]
        
        for ci, cond in enumerate(side['conditions']):
            # Filter to top-3 layers
            # mean_attn was saved with all layers in extract_probe_features.py
            # We need to map layer indices.
            selected_attn = pair_attn[ci, layers] # [3, S, S]
            
            f = build_per_token_features(selected_attn, rule_range, seq_lens[pi])
            X.append(f)
            y.append(1 if cond == "ontological" else 0)
            groups.append(pair_id)
            
    X = np.array(X)
    y = np.array(y)
    groups = np.array(groups)
    X_std = standardise_features(X)
    
    # 5. Train L1-regularized Logistic Regression with LOPO.
    # We use a plain LogisticRegression with fixed C (no CV) instead of
    # LogisticRegressionCV because the latter's inner CV occasionally picks an
    # overly strong C on the full-data refit and collapses all coefficients to
    # zero (observed previously on Gemma). class_weight='balanced' compensates
    # for the 1:5 class imbalance (1 ontological vs 5 other conditions/pair).
    from sklearn.linear_model import LogisticRegression
    from sklearn.model_selection import LeaveOneGroupOut
    logo = LeaveOneGroupOut()

    LR_KW = dict(
        penalty='l1', solver='liblinear', C=1.0,
        class_weight='balanced', max_iter=2000,
    )

    preds = np.zeros(len(y))
    for train_idx, test_idx in tqdm(logo.split(X_std, y, groups), total=len(set(groups)), desc="LOPO CV"):
        clf = LogisticRegression(**LR_KW)
        clf.fit(X_std[train_idx], y[train_idx])
        preds[test_idx] = clf.predict_proba(X_std[test_idx])[:, 1]

    auc = roc_auc_score(y, preds)
    bacc = balanced_accuracy_score(y, preds > 0.5)

    print(f"\nPer-Token Probe (L1-LR): AUC={auc:.4f}  bacc={bacc:.4f}")

    # 6. Save weights (final train on all data)
    clf_final = LogisticRegression(**LR_KW)
    clf_final.fit(X_std, y)

    # We'll save the scaler mean/std too.
    X_raw = np.array(X)
    scaler_mean = X_raw.mean(axis=0)
    scaler_std = X_raw.std(axis=0)
    scaler_std[scaler_std == 0] = 1.0

    weights_dir = pathlib.Path("./probe_weights")
    weights_dir.mkdir(parents=True, exist_ok=True)

    ckpt = {
        "slug": args.slug,
        "layers": layers,
        "coef": clf_final.coef_,
        "intercept": clf_final.intercept_,
        "scaler_mean": scaler_mean,
        "scaler_scale": scaler_std,
        "auc": auc,
        "bacc": bacc,
        "auc_lex": _lexical_auc(side['prompts'], pair_ids) if 'side' in locals() else 0.0
    }

    save_path = weights_dir / f"{args.slug}_l1lr.pt"
    torch.save(ckpt, save_path)
    print(f"Wrote {save_path}")

    # 7. BoW Adversary
    auc_lex = ckpt["auc_lex"]
    print(f"Lexical BoW Adversary:   AUC={auc_lex:.4f}")
    
    gap = auc - auc_lex
    print(f"Gap (Probe - BoW):      {gap:+.4f}")
    
    if gap >= 0.05:
        print("SUCCESS: Probe significantly beats lexical baseline.")
    else:
        print("FAIL: Probe still relies on lexical shortcuts.")

if __name__ == "__main__":
    main()
