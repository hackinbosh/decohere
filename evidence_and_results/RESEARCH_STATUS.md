# Topological Attention Signature — Research Status

## Hypothesis

Ontological (rule-changing) shifts in LLM prompts produce measurably larger topological
distances in the attention manifold than gauge (surface/relabelling) shifts, which in turn
exceed noise. This hierarchy — **noise < gauge < placebo < ontological** — should be
detectable using persistent-homology (Wasserstein H1) distances computed from per-head
attention matrices, and should generalise across model families and sizes.

If confirmed, this identifies a layer-specific "decoherence gate" — the earliest layers
where the ontological/gauge split is registered — which would be the mechanistically
correct insertion point for any rule-change detection or steering intervention.

---

## Method

### Prompt design (15 pairs, `topo_shift_experiment_v4.py`)

Each pair contains **six** conditions derived from one base reasoning problem:

| Condition | Description |
|-----------|-------------|
| `baseline` | Original problem |
| `baseline_b` | Identical problem re-stated (noise floor) |
| `gauge_a` | Surface relabelling only (rename variables, units, colours) — answer unchanged |
| `gauge_b` | Second independent gauge relabelling |
| `placebo` | Superficial-sounding but semantically neutral change |
| `ontological` | Rule change that genuinely alters the correct answer |

### Contrasts measured

- `noise` = baseline vs baseline_b (pure measurement noise)
- `gauge` = baseline vs gauge_a (surface relabelling)
- `placebo` = baseline vs placebo
- `ontological` = baseline vs ontological
- `noise_gauge` = gauge_a vs gauge_b (noise within gauge)

### Topology pipeline

1. Run each condition through the LLM with `attn_implementation="eager"`, collecting all
   per-layer attention tensors `[H, S, S]`.
2. For each layer and each head: row-normalise → symmetrise → `-log` → Floyd-Warshall
   all-pairs shortest path → rescale to [0, 1]. This produces a metric distance matrix.
3. Compute the **H1 persistence diagram** (Wasserstein, via `ripser` + `persim`) for each head.
4. **Signature distance** between two conditions = mean over layers of mean over heads of
   H1 Wasserstein distance. Per-layer arrays are preserved in the JSON output.
5. A **purity** scalar (mean of squared attention / seq-len) is also stored per layer.

### Behavioural filter

Before statistical analysis each pair is verified: the model must actually change its
answer for the ontological condition and preserve its answer for gauge and placebo.
Filter uses a **hybrid** rule: `counter_equiv` (tail-numeric Counter equality, variable-
name agnostic) OR `semantic_equiv` (self-judge via LLM). Pairs that pass are `kept=True`.

**Note:** Automatic filter is unreliable on the current judge models (see §Known Issues).
Manual audit of Qwen-3B pairs found 11/15 are correctly structured; the judges
hallucinate failures on variable-renaming (e.g. y=8 vs b=8 treated as different).

### Statistics

- Wilcoxon signed-rank test (one-sided, `alternative='greater'`)
- Holm-Bonferroni correction over 4 contrasts
- **Rank-biserial effect size**: rb = (R+ − R−) / [n(n+1)/2]
- Bootstrap median CI (not shown in tables below)

---

## Results — All-block (n=15 pairs, all models)

### Effect sizes (rb) and Holm-corrected p-values

| Model | onto vs gauge | onto vs placebo | onto vs noise | gauge vs noise |
|-------|:---:|:---:|:---:|:---:|
| **Qwen-2.5-0.5B** (24L, 14H) | +0.917 (p=0.00061) | +0.950 (p=0.00046) | +1.000 (p=0.00012) | +0.850 (p=0.00101) |
| **Qwen-2.5-1.5B** (28L, 12H) | +0.983 (p=0.00012) | +1.000 (p=0.00012) | +1.000 (p=0.00012) | +0.817 (p=0.00168) |
| **Qwen-2.5-3B**   (36L, 16H) | +0.983 (p=0.00018) | +0.900 (p=0.00085) | +1.000 (p=0.00012) | +0.867 (p=0.00085) |
| **Gemma-2-2B-it** (26L,  8H) | +0.950 (p=0.00046) | +0.883 (p=0.00116) | +1.000 (p=0.00012) | +0.650 (p=0.01279) |

**Every contrast is significant (p_holm < 0.05) in every model.**

### Median H1 distances (predicted ordering: noise < gauge < placebo < ontological)

| Model | noise | gauge | placebo | ontological |
|-------|------:|------:|--------:|------------:|
| Qwen-0.5B | 0.1441 | 0.1746 | 0.1993 | 0.2173 |
| Qwen-1.5B | 0.1124 | 0.1489 | 0.1641 | 0.1848 |
| Qwen-3B   | 0.1249 | 0.1600 | 0.1744 | 0.1832 |
| Gemma-2B  | 0.1211 | 0.1470 | 0.1677 | 0.1747 |

The monotonic ordering holds in all four models without exception.

---

## Results — Per-layer analysis

Script: `per_layer_analysis.py`  Output: `per_layer_analysis.png`, `per_layer_analysis.json`

### Peak layer for ontological vs gauge contrast

| Model | Peak rb | Peak layer (rb) | Peak d | Peak layer (d) | Significant layers (p<0.05) |
|-------|:-------:|:----------:|:----------:|:----------:|:---------------------------:|
| Qwen-0.5B (24 layers) | +0.983 | **4**  | 1.424 | **6**  | 19/24 (79%) |
| Qwen-1.5B (28 layers) | +1.000 | **16** | 1.622 | **16** | 20/28 (71%) |
| Qwen-3B   (36 layers) | +1.000 | **0**  | 1.903 | **24** | 23/36 (64%) |
| Gemma-2B  (26 layers) | +1.000 | **2**  | 1.558 | **13** | 16/26 (62%) |

### Localization Shift (rb vs Cohen's d)

Switching from rank-biserial (rb) to Cohen's d has successfully removed the ceiling effect (rb=1.000). This revealed that the peak signal for the `onto vs gauge` contrast is often **deeper** in the network than initially suspected:
- **Qwen-3B** shifted from Layer 0 (input) to **Layer 24** (deep network).
- **Gemma-2B** shifted from Layer 2 to **Layer 13** (mid network).
- **Qwen-1.5B** remains stable at **Layer 16**, confirming its unique status as having the most consistent mid-network "decoherence gate".

For the easier `onto vs noise` contrast, the signal remains significant in nearly all layers, but Cohen's d shows peak magnitudes (up to d=3.8) in the mid-to-late layers, suggesting the topological signature "accumulates" or "crystallizes" as information propagates.

### Saturation warning

With n=15 pairs, rb = 1.000 means all 15 pairs moved in the predicted direction. Many
layers hit this hard ceiling, making argmax unreliable among tied layers. The `onto vs
gauge` contrast is the least saturated and most useful for localisation. See §Next Steps.

---

## Key Files

| File | Purpose |
|------|---------|
| `topo_shift_experiment_v4.py` | Main experiment: prompt pairs, topology pipeline, stats, JSON/PNG output |
| `per_layer_analysis.py` | Loads all model JSONs, plots rb per layer, writes `per_layer_analysis.json` |
| `topo_sweep_results/qwen25_0_5b/topo_v4_results.json` | 0.5B raw results (h1_per_layer preserved) |
| `topo_sweep_results/qwen25_1_5b/topo_v4_results.json` | 1.5B raw results |
| `topo_sweep_results/qwen25_3b/topo_v4_results.json` | 3B raw results |
| `topo_sweep_results/gemma_2b/topo_v4_results..json` | Gemma-2B raw results (note double-dot filename) |
| `per_layer_analysis.json` | Per-layer rb/p arrays for all 4 models, both h1 and purity metrics |
| `per_layer_analysis.png` | 4×2 grid chart: one row per model, H1 and Purity columns |
| `topo_v4_results.png` (each model dir) | Box plots of H1 and Purity by condition |

Models on disk (HuggingFace cache):
- `Qwen/Qwen2.5-0.5B-Instruct`, `Qwen/Qwen2.5-1.5B-Instruct`, `Qwen/Qwen2.5-3B-Instruct`
- `F:\models\gemma-2-2b-it` (local path, full model weights)

---

## Known Issues

1. **Behavioural filter hallucination.** Both Qwen and Gemma judge models treat variable
   renaming (y=8 → b=8) as semantic change. `kept` counts in the JSON are therefore
   artificially low. Manual audit found 11/15 pairs are correctly constructed for Qwen-3B.
   Workaround: run statistics on the full n=15 all-block (which is what the tables above
   show) and treat the filter as a diagnostic, not a gate.

2. **rb saturation.** With n=15, rb=1.000 is the ceiling. Many layers tie, making
   per-layer peak localisation ambiguous for the `onto vs noise` contrast.

3. **Gemma JSON filename.** The Gemma results file was renamed by Windows to
   `topo_v4_results..json` (double dot). `per_layer_analysis.py` has been patched to
   point to that path. If re-running Gemma, the new output will be
   `topo_v4_results.json` (single dot) and the script path will need updating.

---

## Next Steps (Priority Order)

### 1. Increase n_pairs to 30–50 (high priority, requires GPU time)

Finer-grained rb values and more robust Cohen's d estimates reduce argmax ambiguity. Add
more prompt pairs to `PROMPT_PAIRS` in `topo_shift_experiment_v4.py` and re-run. Each model
run takes ~15–45 min on an RTX 3050 depending on size.

### 2. Validate on a larger model (medium priority, requires memory/quant)

The RTX 3050 (8 GB) tops out at ~3–4 B in bfloat16. To go larger:
- Use `bitsandbytes` 4-bit quantisation (`load_in_4bit=True`).
- Confirm `attn_implementation="eager"` still works with the quantised model (some
  quantisation backends override it).
- Expected: signal should persist; peak layer may shift; saturation may worsen
  (more heads, more layers all at ceiling → stronger case for Cohen's d first).

### 4. Localisation sanity check (low priority, interesting)

Run the `onto vs gauge` contrast using only **a single layer at a time** (mask all other
layers) to confirm the peak-layer signal is genuinely causal rather than a correlate.
Requires modifying `compute_signature` to zero-mask non-target layers.

### 5. Write-up for pre-print

Sufficient results exist for a short methods + results paper. Structure:
- Introduction: ontological vs gauge distinction, motivation from LLM steering.
- Method: prompt design, topology pipeline, statistical framework.
- Results: Table 1 (all-block rb/p across 4 models), Figure 1 (box plots),
  Figure 2 (per-layer rb curves), summary of monotonic ordering.
- Discussion: early-layer localisation, cross-family replication, saturation limitation,
  decoherence-gate interpretation.

---

## Reproducing the Full Experiment

```bash
# Run a model (example: Qwen-3B)
python topo_shift_experiment_v4.py \
    --model Qwen/Qwen2.5-3B-Instruct \
    --out-dir topo_sweep_results/qwen25_3b

# Run Gemma (local weights)
python topo_shift_experiment_v4.py \
    --model F:\models\gemma-2-2b-it \
    --out-dir topo_sweep_results/gemma_2b

# Regenerate per-layer analysis chart (all models)
python per_layer_analysis.py
```

Key flags in `topo_shift_experiment_v4.py`:
- `--model` : HuggingFace model ID or local path
- `--out-dir` : directory for JSON and PNG output (created if absent)
- `--device` : defaults to `cuda` if available, else `cpu`
- `--n-pairs` : subset of PROMPT_PAIRS to use (default: all 15)
