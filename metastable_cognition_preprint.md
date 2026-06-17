# Topological Telemetry Detects Ontological Rule-Conflict in Large Language Models

*Detection of ontological-vs-gauge conflict as the primary finding; gated inference-time
intervention as a downstream application.*

**hackinbosh**

> **Revision note.** This is a log-backed correction of the original
> `metastable_cognition_preprint.md` (16 Jun 2026). The original headlined a 70B
> "82% → 92%" causal-control matrix that is **not supported by any raw run log** and whose
> 82% baseline is contradicted by the only surviving raw 70B console output (baseline 58%).
> This version reports only numbers traceable to raw logs (`probe_train.log`, `tcad_gated.log`,
> `tcad_always_on_results.md`, `tcad_caa_results_long.txt`, `validation_report.md`,
> `per_layer_analysis.json`). Every quantitative claim cites its source. See
> `AUTHORITATIVE_RECONSTRUCTION.md` for the full provenance audit.

## Abstract
Large Language Models (LLMs) frequently fail when instructed to follow in-context rules that
contradict their pre-trained priors (e.g., "In this system, + means −"). **Our primary finding
is diagnostic: topological telemetry of the attention manifold reliably distinguishes
*ontological* rule-conflict — instructions that contradict pre-trained priors — from
*gauge*/identity shifts that merely reword or re-label without contradiction.** Across four
diagnostic models the predicted ordering **noise < gauge < placebo < ontological** held with
every contrast significant under Holm correction, and an inexpensive entropy/purity probe
distilled from this signature reaches AUC 0.985–1.00 on Gemma-2-2B-it, Llama-3.1-8B, and
Llama-3.1-70B. Crucially the signal is *semantic, not syntactic*: on Gemma the probe fires on
96.7% of ontological prompts but 0.0% of syntactically identical baseline mappings. In short,
topology tells us *when the model is in an ontological-conflict state*.

We then treat this detector as a control signal and show, as a downstream application, that the
same telemetry can **gate** an inference-time intervention so it activates only on conflict
prompts. Two log-backed results support the gating design without overshadowing the detection
finding: a gating control on Gemma-2-2B-it showing the probe is *necessary* — an always-on
intervention destroys baseline accuracy (86.7% → 60.0%) while the gated version protects it —
and a 70B-scale replication in which the gate fired on 100% of conflict prompts and 0% of benign
prompts, with a small positive accuracy effect (54.0% → 58.0%). Logit-space contrastive decoding
was net positive at 2B scale but failed to scale to the Llama models, motivating the latent-space
pivot. We document the methodology's evolution, catalogue abandoned hypotheses, and separate
log-backed observations from speculative interpretation.

---

## 1. Introduction: Detecting Ontological Conflict, Then Acting On It
The central question of this project is diagnostic: can we *detect*, from internal telemetry
alone, when an in-context rule places a model in conflict with its pre-trained priors — and can
we do so without false-firing on semantically neutral rewordings? Everything else, including the
intervention work, follows from that detector.

We distinguish two kinds of in-context rule-shift:
- **Ontological shifts** contradict pre-trained priors and change the *meaning* of an operation
  (e.g., "in this system, + means −"). These are the states we want to detect.
- **Gauge / identity shifts** re-label or reword without contradiction (e.g., "+ means +", or
  renaming a variable). These should look benign to the detector.

**Representational conflict** refers to situations in which pre-trained associations and
in-context instructions induce incompatible latent constraints over the model's subsequent
computation. We operationalize this through benchmark design (rule-shift prompt pairs) and ask
whether ontological shifts — but not gauge shifts — leave an observable telemetry signature.

Our core empirical observations, in order of evidential strength, are:
1. **Topological telemetry separates ontological conflict from gauge/identity shifts.** The
   ordering noise < gauge < placebo < ontological holds across four diagnostic models, and a
   cheap probe distilled from it detects conflict at AUC 0.985–1.00 while staying dormant on
   syntactically identical non-conflict mappings — the signal is semantic, not syntactic (high
   confidence; multiple architectures). *This is the project's primary finding.*
2. The strongest measurable signature is concentrated near an architecture-specific depth in
   the residual stream (high confidence).
3. *As a downstream application of the detector:* a probe-**gated** intervention preserves
   baseline competence that an always-on intervention destroys (high confidence;
   Gemma-2-2B-it, n=30).
4. *As a downstream application of the detector:* latent-site intervention can produce a small
   positive accuracy change on conflict prompts where logit-space intervention cannot (moderate
   confidence; Llama-3.1-70B, n=50, +4 points).

---

## 2. Chronology of Abandoned Ideas
A core output of this project is the volume of intuitive approaches that failed.

| Idea | Outcome | Source |
| :--- | :--- | :--- |
| Persistent homology (H1 Wasserstein) as runtime signal | Scientifically diagnostic but too expensive online | `RESEARCH_STATUS.md` |
| Entropy/purity proxy probe | Fast and effective; retained | `tcad_results.md` |
| Qwen-2.5-7B topological probe | Syntactic confound (fires on rule-declaration syntax, FPR ~60%) | `research_notes.md`, `decision_memo.md` |
| Gaussian "thermodynamic anchor" branching | Falsified: gated delta vanished after KV-cache fix; +7.1% = one prompt | `validation_report.md` |
| Logit-space contrastive decoding (T-CAD) | Net positive at 2B (Gemma, gated +10 pts) but failed to scale: regressed at 8B (−10 pts) and 70B (52% → 44%) | `tcad_results.md`, `tcad_gated.log`, `walkthrough.md` |
| Always-on (ungated) T-CAD intervention | Destructive on benign prompts (−26.7%) | `tcad_always_on_results.md` |
| Covariance-matched / orthogonal / isotropic controls | Reported once in a summary artifact; **not reproduced in raw logs** | see §4.4 |

---

## 3. Methodological Evolution and Localization

### 3.1 Diagnostic foundation (telemetry)
Using 15 base reasoning problems × 6 conditions (`baseline`, `baseline_b`, `gauge_a`,
`gauge_b`, `placebo`, `ontological`), we computed per-head H1 Wasserstein distances plus a
purity scalar. The predicted ordering **noise < gauge < placebo < ontological** held in all
four diagnostic models (Qwen-2.5-0.5B/1.5B/3B, Gemma-2-2B-it), every contrast significant
under Holm correction (`RESEARCH_STATUS.md`, `per_layer_analysis.json`). This established that
rule-conflict leaves a measurable attention-manifold signature, and that the signal is
concentrated at architecture-specific depths.

### 3.2 Architecture-dependent localization
The conflict signal is not uniformly distributed. The strongest probe response is localized:
- `Gemma-2-2B-it`: dominated by Layer 17 (entropy-driven; weight sum 4.57) — `tcad_results.md`.
- `Meta-Llama-3.1-70B`: strongest near Layer 33/34 — `walkthrough.md`.
This site must be identified empirically per architecture; it is not model-agnostic.

### 3.3 The syntactic confound (Qwen-2.5-7B)
On Qwen-2.5-7B the probe learned the *syntax* of rule declaration rather than conflict: it
assigned p=1.0000 to both `* means /` (ontological) and `* means *` (baseline identity), giving
AUC 0.8676 and a ~60% false-positive rate at threshold 0.5 (`research_notes.md`). Adding the
identity-mapping baselines as hard negatives did not fix it, motivating the move to Gemma-2.

### 3.4 Logit-space intervention: net positive at 2B, fails to scale
Our first intervention was logit-space contrastive decoding (T-CAD), correcting the output
distribution directly. Gated, it was net positive at small scale — on Gemma-2-2B-it it improved
ontological accuracy by +10 points while the gate protected benign prompts (§4.2). But the same
mechanism failed to scale to the Llama models:
- **Llama-3.1-8B (n=30):** ontological accuracy *regressed* 40.0% (12/30) → 30.0% (9/30);
  baseline and gauge unchanged at 86.7% (`tcad_gated.log`).
- **Llama-3.1-70B:** logit-space T-CAD degraded accuracy 52% → 44% ("pipeline fracture")
  before the pivot (`walkthrough.md`).
By the time computation reached the output distribution at Llama scale, the information needed to
recover performance was no longer recoverable from logits alone.

### 3.5 The pivot to latent-site intervention
We abandoned logit intervention and instead intervened directly at the localized latent site.
We extracted a contrastive activation vector `V = h_main − h_masked` from the hidden state at
the localized layer and added it to the residual stream of the final prompt token only
(`h[:, -1:, :] += α·V`). Injecting it into every generated token forced the model into verbose
loops, so single-point injection was used (`walkthrough.md`).

---

## 4. Results

### 4.1 Detection: the probe works, and the confound is real but escapable
| Model | Probe AUC | Notes | Source |
| :--- | :---: | :--- | :--- |
| Qwen-2.5-7B | 0.8676 | Confounded by declaration syntax; FPR ~60% | `research_notes.md` |
| Gemma-2-2B-it | 0.9966 | bACC 0.948; fires 96.7% onto / 0.0% baseline / 3.3% gauge | `decision_memo.md`, `tcad_results.md` |
| Llama-3.1-8B | 0.9853 | bACC 0.89; beats lexical BoW adversary (0.7429) by +0.24 | `probe_train.log` |
| Llama-3.1-70B | 1.0000 | Perfect separation on the n=50 conflict set | `tcad_caa_results_long.txt` |

The Gemma fire-rate pattern (96.7% on ontological vs 0.0% on syntactically identical baseline
mappings) is the cleanest evidence that the signal is semantic, not syntactic.

### 4.2 The gate is necessary, not merely a cost saving (Gemma-2-2B-it, n=30)
We compared a probe-gated logit-space T-CAD intervention against an always-on control on the
same 30 math pairs:

| Arm | Condition | Base | After intervention | Δ |
| :--- | :--- | :---: | :---: | :---: |
| **Gated** | Ontological | 23.3% (7/30) | 33.3% (10/30) | **+10.0** |
| **Gated** | Baseline | 86.7% (26/30) | 86.7% (26/30) | 0.0 (protected, 0% fire) |
| **Gated** | Gauge_A | 70.0% (21/30) | 66.7% (20/30) | −3.3 |
| Always-on | Ontological | 23.3% | 33.3% | +10.0 (matches gated) |
| **Always-on** | **Baseline** | 86.7% | **60.0% (18/30)** | **−26.7 (destructive)** |
| Always-on | Gauge_A | 70.0% | 60.0% | −10.0 |

The always-on arm matches the gated arm's +10-point gain on conflict prompts but *destroys*
benign-prompt accuracy (−26.7 points on baseline). The gate is therefore **mathematically
required for net positive system accuracy**, not just for efficiency (`tcad_always_on_results.md`).

### 4.3 Latent-site intervention at 70B scale (Llama-3.1-70B, n=50)
Single gated CAA run at Layer 33, α=1.0, threshold=0.5 (`tcad_caa_results_long.txt`):

| Condition | Fire Rate | Base | CAA | Δ |
| :--- | :---: | :---: | :---: | :---: |
| **Ontological** | 50/50 (100%) | 27/50 (54.0%) | 29/50 (58.0%) | **+4.0** |
| Baseline | 0/50 (0%) | 29/50 (58.0%) | 29/50 (58.0%) | 0.0 |
| Gauge_A | 0/50 (0%) | 29/50 (58.0%) | 29/50 (58.0%) | 0.0 |

Two properties replicate at scale: (1) the latent intervention produces a *positive* change
(+4 points, i.e. two additional prompts, 27 → 29) where logit-space intervention produced a
*negative* one; (2) the gate's selectivity (100% on conflict, 0% on benign) carries over from
Gemma to 70B. The effect size is small and rests on a two-prompt difference; we treat it as
suggestive, not conclusive.

### 4.4 Causal-control matrix — UNVERIFIED, not used as a result
An earlier summary artifact (`experiment_results.md` / `causal_validation_report.md`) reported
a multi-arm Layer-sweep and specificity matrix at 70B with a **82% baseline rising to 92%**
("True Vector @ L34"), a destructive **−14%** covariance-matched arm, and a **+6%** orthogonal
arm. We were unable to reproduce or substantiate these numbers:
- **No raw per-pair log exists** for any arm of this matrix; the only raw 70B console output
  (`tcad_caa_results_long.txt`) contains a *single* gated run, reported in §4.3.
- Its 82% baseline **directly contradicts** the log-backed 58% baseline on the same model and
  the same n=50 conflict set (§4.3), and is implausible given 8B scored 40% (§3.4).
- Its confidence intervals were recorded as "TBD".
We therefore **retire the 82% → 92% headline** and exclude the matrix from our claims. It is
reported here only to document the discrepancy. Re-running the specificity controls with
saved per-pair output is required before any specificity claim can be made.

---

## 5. Systems Contribution: A Runtime Control Layer
The primary systems contribution is reframing steering vectors from a static injection into a
dynamic, closed-loop control architecture:

> **Telemetry → Detector → Conditional Policy → Intervention → Continue Inference**

The architecture monitors hidden-state telemetry (entropy/purity), and a hysteretically-gated
detector triggers an intervention *only* when a conflict signature is present. The
log-backed justification for the gate is §4.2: the same intervention that helps on conflict
prompts is actively harmful on benign ones, so conditional firing is what makes the net effect
positive. The gate's benign-prompt dormancy was observed on both Gemma-2-2B-it (0.0% fire) and
Llama-3.1-70B (0/50 fire), supporting the design across two architectures and scales.

---

## 6. Theoretical Framing
Several frameworks could explain these observations. One is an active-inference reading, in
which the intervention reduces variational free energy between pre-trained priors and
in-context observations. Another is purely geometric: the intervention shifts the local
decision boundary without any "repair" of internal computation. The current evidence — a small
positive 70B effect and a single architecture's gating-control result — is insufficient to
discriminate between these, and we do not claim either.

---

## 7. What We Do *Not* Claim
- We do not claim to have identified the neural implementation of reasoning.
- We do not claim topology is necessary for deployment (the cheap entropy/purity proxy suffices).
- We do not claim active inference or "metastable cognition" is validated.
- We do not claim latent steering repairs internal computation rather than shifting a boundary.
- We do not claim the method generalizes beyond the tested synthetic domains.
- We do not claim model-agnostic layer locations.
- We do not claim direction-specificity: the covariance/orthogonal controls (§4.4) are
  unverified, so the intervention's specificity remains **untested**, not demonstrated.

---

## 8. Reproducibility
- **Models:** `Qwen-2.5` (0.5B/1.5B/3B/7B), `Gemma-2-2B-it`, `Meta-Llama-3.1-8B-Instruct`,
  `Meta-Llama-3.1-70B-Instruct`. (The 8B run — probe validation and the logit-space failure
  that motivated the pivot — was omitted from the original preprint and is restored here.)
- **Datasets:** Synthetic rule-shift pairs (`math_pairs.json`, `lexical_pairs.json`).
- **Hardware:** Local RTX 3050 (diagnostics, Qwen, Gemma); RunPod L40S (8B); RunPod 2× A100 SXM (70B).
- **Interventions:** (i) gated logit-space contrastive decoding (T-CAD) at the localized signal,
  used on Gemma-2-2B-it (L17) and the Llama models; (ii) latent CAA injection
  `V = h_main − h_masked` at the final prompt token, used at Llama-3.1-70B (L33). Both gated by
  the entropy/purity probe at threshold 0.5.
- **Scale:** Detection across n=15–50; gated/always-on comparison n=30 (Gemma); 70B CAA n=50.
- **Outstanding:** specificity control matrix with saved per-pair output; replication on n=500
  procedurally-generated prompts across seeds with full CIs; dormancy-vs-net-benefit on benign prompts.

---

## 9. Limitations
- Benchmarks are synthetic and narrowly scoped.
- The headline 70B effect rests on n=50 and a two-prompt difference (+4 points).
- The gate-necessity result (§4.2) is currently single-architecture (Gemma-2-2B-it).
- The specificity / causal-control matrix could not be reproduced from logs (§4.4).
- Layer localization may depend on probe design.
- Steering vectors may exploit dataset regularities rather than general reasoning.
- Cross-domain and long-chain transfer are untested.

---

## 10. Evidence Ladder
| Confidence | Claim |
| :--- | :--- |
| **High** | *(Primary finding)* Topological telemetry distinguishes ontological rule-conflict from gauge/identity shifts — ordering noise < gauge < placebo < ontological; cheap probe AUC 0.985–1.00 (Gemma-2/8B/70B); semantic not syntactic (Gemma fires 96.7% onto vs 0.0% on identical baseline mappings). |
| **High** | Signatures localize to architecture-specific depths (Gemma L17, Llama-70B L33/34). |
| **High** | A probe-gated intervention preserves benign-prompt accuracy that an always-on intervention destroys (Gemma, −26.7% avoided). |
| **Moderate** | Latent-site intervention yields a small positive accuracy change on conflict prompts where logit-space intervention regresses (70B, +4 pts, n=50). |
| **Low / Speculative** | The intervention "repairs" representational conflict rather than shifting a decision boundary. |
| **Untested** | Direction-specificity of the intervention (covariance/orthogonal controls not reproduced). |
| **Retired** | The 70B "82% → 92%" causal matrix headline — unsupported by raw logs and contradicted by the 58% baseline. |

---

## Conclusion
The durable result of this project is a detector, not an intervention. Within the evaluated
benchmarks and architectures, inexpensive runtime telemetry distinguishes *ontological*
rule-conflict — instructions that contradict pre-trained priors — from *gauge/identity* shifts
that merely reword without contradiction, and it does so semantically rather than syntactically.
That detector then enables a downstream control application: it localizes candidate
residual-stream sites and *gates* a latent intervention so it fires only under conflict, behaving
better than an always-on one and better than logit-space steering. The strongest of these
intervention results is architectural, not headline accuracy — conditional firing is what keeps
the intervention from harming ordinary prompts — and the accuracy gains themselves are small and
preliminary. Together these findings motivate — but do not yet establish — closed-loop,
telemetry-conditioned inference-time control for large language models, built on top of a
reliable conflict detector.
