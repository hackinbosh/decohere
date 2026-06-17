# Topological Telemetry Detects Ontological Rule-Conflict in LLMs

This repository contains the manuscript, code, datasets, and full historical evidence for an
investigation into topological telemetry of rule-conflict in Large Language Models. The primary
finding is diagnostic — telemetry distinguishes *ontological* conflict from *gauge/identity*
shifts — and the telemetry-gated latent interventions are presented as a downstream application.

> **Important — this is the corrected release.** An earlier draft headlined a 70B
> "82% → 92%" causal-control matrix. That figure is **not supported by any raw run log** and
> its 82% baseline is contradicted by the only surviving raw 70B console output (baseline
> 58%). The manuscript here reports only log-backed numbers and explicitly retires the
> 82 → 92 claim. See `AUTHORITATIVE_RECONSTRUCTION.md` for the file-by-file provenance audit
> that drove the correction.

## Headline findings (all log-backed)
- **(Primary) Topology separates ontological conflict from gauge/identity shifts.** The signature
  follows the predicted ordering noise < gauge < placebo < ontological across four diagnostic
  models, and it is semantic rather than syntactic — on Gemma-2-2B-it the probe fires on 96.7% of
  ontological prompts but 0.0% of syntactically identical baseline mappings. A cheap entropy/purity
  probe distilled from it reaches AUC 0.9966 (Gemma-2-2B-it), 0.9853 (Llama-3.1-8B, beats a lexical
  bag-of-words adversary by +0.24), and 1.0000 (Llama-3.1-70B).
- *The two results below are downstream applications of that detector.*
- **The gate is necessary, not just a cost saving.** On Gemma-2-2B-it (n=30) an *always-on*
  intervention matches the gated +10-point gain on conflict prompts but destroys benign-prompt
  accuracy (86.7% → 60.0%, −26.7). The probe gate prevents that regression.
- **Latent-site beats logit-space at 70B (small effect).** Gated CAA at Layer 33 moved
  ontological accuracy 54.0% → 58.0% (+4 pts, n=50), firing on 100% of conflict prompts and 0%
  of benign prompts. Logit-space (T-CAD) was net positive at 2B (Gemma, gated +10) but regressed at
  Llama scale (8B 40% → 30%; 70B 52% → 44%), motivating the latent-space pivot.

## Contents

| Path | Description |
| :--- | :--- |
| `metastable_cognition_preprint.md` | The corrected manuscript. Every quantitative claim cites its source log. |
| `AUTHORITATIVE_RECONSTRUCTION.md` | Provenance audit: timeline, model-by-model truth table, and the adjudication of the 54→58 vs 82→92 contradiction. |
| `code/` | Pipeline scripts referenced by the manuscript. |
| `data/` | Synthetic rule-shift prompt datasets. |
| `evidence_and_results/` | Raw logs and summary artifacts for full transparency, including failed/abandoned arms. |

### `code/`
- `topo_shift_experiment_v4.py` — Phase 0 diagnostics: per-head H1 Wasserstein distances + purity.
- `per_layer_analysis.py` — per-layer localization of the conflict signal.
- `extract_probe_features.py` — entropy/purity/attention feature extraction.
- `train_per_token_probe.py` — L1-LR probe training pipeline.
- `probe_utils.py` — supporting feature utilities.
- `decoherence_gate.py` — runtime gating logic.
- `tcad_benchmark.py` — CAA intervention benchmark (the forward-hook injection used for the 70B run).

### `data/`
- `math_pairs.json`, `lexical_pairs.json` — rule-shift pairs (6 conditions per base problem:
  baseline, baseline_b, gauge_a, gauge_b, placebo, ontological).

### `evidence_and_results/`
**Diagnostic foundation**
- `RESEARCH_STATUS.md` — Phase 0 persistent-homology results establishing the
  noise < gauge < placebo < ontological hierarchy across Qwen and Gemma.
- `per_layer_analysis.json` — per-layer rb/p arrays backing the localization claim.

**Detection & confound**
- `research_notes.md` — the Qwen-2.5-7B syntactic confound (AUC 0.8676, ~60% FPR).
- `decision_memo.md` — falsification of the syntactic-confound hypothesis on Gemma-2.
- `tcad_results.md` — Gemma gated benchmark + fire rates (96.7% / 0.0% / 3.3%).

**Intervention**
- `validation_report.md` — falsification of the Gaussian "thermodynamic anchor" branching arm
  (the +7.1% gain was one rescued prompt and vanished after the KV-cache fix).
- `tcad_always_on_results.md` — the gated-vs-always-on control proving the gate is necessary
  (−26.7 on benign prompts when always-on).
- `walkthrough.md` — the logit-space → latent (CAA) pivot and the Layer-33 hook.
- `probe_train.log` — Llama-3.1-8B probe (AUC 0.9853) vs lexical baseline.
- `tcad_gated.log` — Llama-3.1-8B logit-space T-CAD regression (40% → 30%).
- `tcad_caa_results_long.txt` — **the** raw 70B RunPod console log: the log-backed 54.0% → 58.0%
  result and the 100% / 0% / 0% fire rates.

**Unverified (retained for transparency, not used as results)**
- `experiment_results.md`, `causal_validation_report.md` — the 70B multi-arm causal matrix
  (82% → 92%, covariance −14%, orthogonal +6%). **No raw per-pair log backs these numbers**, the
  82% baseline contradicts the logged 58% baseline, and the CIs were recorded as "TBD". The
  manuscript (§4.4) retires the headline; these files are kept only to document the discrepancy
  and to support a future re-run with saved per-pair output.
