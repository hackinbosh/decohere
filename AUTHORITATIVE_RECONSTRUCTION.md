# Authoritative Project Reconstruction
### Topological Decoherence → Telemetry-Conditioned Latent Intervention

**Reconstructed from:** Antigravity brain logs (`overview.txt`, `transcript.jsonl`,
`user_inputs.jsonl`), versioned artifacts (`walkthrough.md`, `experiment_results.md`,
`metastable_cognition_preprint.md`, `RESEARCH_STATUS.md`) and raw run logs
(`probe_train.log`, `tcad_gated.log`, `extract.log`, `tcad_caa_results_long.txt`).
**Project window:** 2026-05-17 → 2026-06-16.

> **Purpose of this document:** preserve the *log-backed* historical truth of the project
> and explicitly flag where the final write-up drifted from the evidence. Where a claim is
> backed only by a summary artifact (not by a raw run log), it is marked **[UNBACKED]**.

---

## TL;DR — the two contradictions, resolved

1. **"8B vs 70B" is not a real conflict.** Both ran, with different roles:
   - **Llama-3.1-8B** = probe-validation run (RunPod L40S). It is the *only* Llama whose
     weights/probe were downloaded locally, which is why local disk looks "8B".
   - **Llama-3.1-70B** = the headline scale-up (RunPod 2× A100). Its probe/weights stayed
     on the RunPod network volume (later deleted), so only result artifacts came back.
2. **"54→58 vs 82→92" is the real degradation.** The **log-backed** 70B result is
   **54% → 58% (+4%)** — literally one prompt flipping (27/50 → 29/50). The **82% → 92%**
   "causal matrix" figure is **[UNBACKED]** by any raw per-pair log and is almost certainly
   inflated. The June-16 preprint headlines the unbacked number.

---

## Authoritative timeline

### Phase 0 — Diagnostic foundation (May 17, local RTX 3050) — SOLID
Source: `RESEARCH_STATUS.md`, `per_layer_analysis.json`, `topo_sweep_results/`.
- Hypothesis: rule-changing ("ontological") shifts produce larger attention-manifold
  topological distances than surface ("gauge") shifts: **noise < gauge < placebo < ontological**.
- Design: 15 base problems × 6 conditions (`baseline`, `baseline_b`, `gauge_a`, `gauge_b`,
  `placebo`, `ontological`); persistent-homology H1 Wasserstein distance per head + purity scalar.
- Result (n=15): monotonic ordering held in **all four models** (Qwen-2.5-0.5B/1.5B/3B,
  Gemma-2-2B-it); every contrast significant (Holm p<0.05).
- Localization: architecture-specific "decoherence gate" peak layers identified.
- Honest limits noted at the time: rb=1.000 ceiling at n=15; judge-model behavioural filter
  hallucinated on variable renaming (y=8 vs b=8).

### Phase 1 — Qwen-2.5-7B intervention attempts (May 18–21, local) — CAUTIONARY
- **Syntactic confound:** probe initially detected the *syntax* of rule declaration, not conflict.
- **float16 hallucination bug:** Qwen2.5's large vocab overflowed fp16 logits → image-URL /
  `!!!` garbage → fake 0% accuracy. Root cause: unquantized `lm_head`/LayerNorms silently fell
  back to fp16 even with 4-bit `bnb_4bit_compute_dtype=bfloat16`.
- **First overclaim event:** a "+7.1%" headline collapsed under user scrutiny to a *single
  prompt flip* (2/14 → 3/14), evaluated on the training set with **no held-out split**.

### Phase 2 — Gemma-2-2B-it (May 21, local) — POSITIVE
- Chosen to defeat the syntactic confound via identity-mapping hard negatives.
- First net-positive T-CAD: **28.6% (4/14) → 35.7% (5/14)** at α=0.2. Probe peak near Layer 17.

### Phase 3 — Llama-3.1-8B (May 22 AM, RunPod L40S, logit-space T-CAD) — BACKED
Source: `probe_train.log`, `tcad_gated.log` (both downloaded locally).
- **Probe:** AUC **0.9853**, bacc 0.89; beats lexical BoW adversary (0.7429) by **+0.24**
  ("SUCCESS: probe significantly beats lexical baseline") — confound genuinely defeated here.
- **Logit-space T-CAD benchmark (n=30):**
  - Ontological: **40.0% (12/30) → 30.0% (9/30)** = **−10% REGRESSION**
  - Baseline: 86.7% (26/30) → unchanged
  - Gauge_A: 86.7% (26/30) → unchanged
- **Lesson:** logit-space intervention *fails* (acts too late in the pipeline). Motivated the pivot.

### Phase 4 — Llama-3.1-70B (May 22 PM, RunPod 2× A100 SXM, CAA pivot) — CONTESTED
Pivot from logit-space T-CAD to **Contrastive Activation Addition (CAA)** latent steering,
injecting `V = h_main − h_masked` at the localized residual-stream layer (33/34).

**4a. Log-backed benchmark — `walkthrough.md` (Layer 33, α=1.0):**
- Ontological: **27/50 (54.0%) → 29/50 (58.0%)** = **+4%** (one prompt: 27→29)
- Baseline: 58.0% → 58.0% (unchanged)
- Corroborated by raw tqdm logs (`extract.log`, `tcad_caa_results_long.txt` show 27/50, 29/50).

**4b. [UNBACKED] causal control matrix — `experiment_results.md` (Layer 34, N=50, "900 sweeps"):**
| Arm | Accuracy | Δ |
|---|---|---|
| Baseline (no intervention) | 82% (41/50) | — |
| True Vector @ L30 | 82% | 0% |
| True Vector @ L32 | 88% | +6% |
| True Vector @ L33 | 84% | +2% |
| **True Vector @ L34** | **92% (46/50)** | **+10%** |
| True Vector @ L36 | 78% | −4% |
| Isotropic Random | 86% | +4% |
| Orthogonalized Vector | 88% | +6% |
| Dimension-Shuffled V | 82% | 0% |
| **Covariance-Matched** | **68% (34/50)** | **−14%** |

---

## Why 4b is not trustworthy
- Its **82% baseline contradicts the log-backed 58% baseline** in 4a for the same model / N=50.
- An 82% base on "severe conflict prompts" is implausible when 8B scored 40% and the
  documented 70B CAA run scored 54%.
- **No raw per-pair log** backs the 82/92/68 numbers; the preprint version lists confidence
  intervals as "TBD".
- The run was plagued by Cholesky/rank-deficiency errors and "heavy IO load" (logs, May 22 15:29).
- It bears the same fingerprint as the Phase-1 "+7.1%" overclaim that collapsed on inspection.

**Defensible 70B headline:** CAA at Layer 33/34 yields **54% → 58% (+4%)**, baseline 58%.
The covariance-matched control being destructive is *directionally* interesting but inherits
the same lack of raw-log backing.

---

## Model-by-model truth table
| Model | Role | Intervention | Result | Backing |
|---|---|---|---|---|
| Qwen-2.5-0.5/1.5/3B | Diagnostic telemetry | none | Monotonic ordering, all sig. | SOLID |
| Qwen-2.5-7B | Intervention attempt | T-CAD (logit) | "+7.1%" = 1-prompt flip, no held-out | CAUTIONARY |
| Gemma-2-2B-it | Telemetry + intervention | T-CAD (logit) | 28.6% → 35.7% (+7.1pp) | BACKED |
| Llama-3.1-8B | Probe validation | T-CAD (logit) | Onto 40% → 30% (−10%); AUC 0.9853 | BACKED |
| Llama-3.1-70B | Headline scale-up | CAA (latent) | **54% → 58% (+4%)** | BACKED |
| Llama-3.1-70B | Causal matrix | CAA (latent) | 82% → 92% (+10%) | **[UNBACKED]** |

---

## Where the context degraded
The **June 16 preprint** (`metastable_cognition_preprint.md`) is where the drift crystallized:
- It headlines the **[UNBACKED] 82% → 92%** figure (§3.3, §4) as the core result.
- It **drops the Llama-3.1-8B run** from the models list (§8) — erasing the one Llama result
  with raw-log backing (and the −10% logit regression that justified the CAA pivot).
- It presents the covariance −14% control as a clean specificity proof while honestly noting
  the orthogonal **+6%** result that *partially undermines* that story (§4) — the inflated
  headline slipping through is the key degradation artifact.
- The preprint is otherwise well-calibrated (it has explicit "What we do NOT claim" §7 and an
  evidence ladder §10), which is precisely why the unbacked headline is the thing to fix.

Your repeated June-16 prompts ("did you review the complete history?", "go back and read the
brain folder") were pushing against exactly this gap: the preprint was written from the rosier
summary artifact (`experiment_results.md`), not from the raw run logs.

**Nuance — the N=500 sweep:** a local N=500 sweep *did* run (`local_sweep_output.txt`, 3.5 MB,
May 23), but it was the **telemetry** sweep on smaller models, not the **causal-intervention**
sweep. The preprint's "N=500 outstanding" (§8, the Zero-Budget pivot) correctly refers to the
causal arm, which was never completed before RunPod credits ran out.

---

## ⚠️ Security — action required
The brain logs contain a **live Hugging Face access token** (embedded in a 70B SSH command in
`overview.txt`) plus several RunPod SSH host strings / IPs. The token value is **not reproduced
here**. Recommended actions:
- **Revoke that Hugging Face token now** (it is exposed in plaintext logs).
- Treat the `.system_generated/logs/` directory as secret-bearing before sharing it anywhere.

---

## Source provenance map
| Claim / number | Authoritative source |
|---|---|
| Telemetry ordering, n=15, 4 models | `RESEARCH_STATUS.md`, `per_layer_analysis.json` |
| Qwen-7B "+7.1%" = 1-prompt flip | `overview.txt` steps ~676–679 |
| Gemma-2-2B 28.6%→35.7% | `overview.txt` step ~1515 (`walkthrough.md` Run 3) |
| 8B probe AUC 0.9853 / beats BoW | `probe_train.log` |
| 8B logit T-CAD 40%→30% | `tcad_gated.log` |
| 70B CAA 54%→58% (log-backed) | `walkthrough.md`; `extract.log`, `tcad_caa_results_long.txt` |
| 70B 82%→92% causal matrix [UNBACKED] | `experiment_results.md`, preprint §4 |
| Hardware (L40S; 2× A100 SXM) | `overview.txt` steps ~2803, ~3082 |
| Zero-budget / N=500 outstanding | `implementation_plan.md`, preprint §8 |
