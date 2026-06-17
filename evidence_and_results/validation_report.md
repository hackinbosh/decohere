# Series A Validation Report: Topological Decoherence Gate

**Date:** May 21, 2026
**Subject:** Phase 3 Validation of the "Thermodynamic Anchor" Decoherence Gate
**Status:** Mixed. Core theory (detection) validated; Intervention mechanism (branching) rejected.

## Executive Summary
This report summarizes the rigorous three-arm out-of-distribution (OOD) ablation study conducted to validate the "Thermodynamic Anchor" gate in `Qwen2.5-7B-Instruct`. The goal was to isolate the functional value of the topological probe (detecting topological fragmentation during counterfactual mathematical reasoning) from generic ensembling.

After eliminating critical generation-path confounds and correcting a rule-range feature extraction bug, the definitive results demonstrate that the core theoretical finding holds, but the proposed Gaussian branching intervention is ineffective and computationally unscalable. 

## Experimental Design
- **Dataset:** 29 out-of-distribution mathematical rule-shift prompts (14 Ontological, 15 Gauge).
- **Trigger:** L1-LR topological probe trained on lexical pairs (AUC=0.95 in-distribution).
- **Intervention:** $K=4$ residual stream perturbations ($\sigma \in \{0.0, 0.05, 0.15, 0.3\}$) at Layer 12, aggregated via KL-to-centroid consensus.
- **Arms:**
  1. **Baseline:** Gate disabled (greedy decoding).
  2. **Gated:** Branches only when probe $p\_fire \ge 0.5$.
  3. **Always-on:** Branches unconditionally on every token.

## Definitive Findings

### 1. The Branching Intervention is Ineffective (Null Delta)
After equalizing the generation path (ensuring Baseline and Gated use identical `use_cache=True` decoder logic), the accuracy delta between Gated and Baseline vanished entirely.

| Arm | Ontological (n=14) | Gauge (n=15) |
|---|---|---|
| Baseline | 14.3% | 20.0% |
| Gated | 14.3% | 20.0% |
| Always-on | 21.4% | 20.0% |

The previous positive delta was an artefact of KV-cache disabled degradation in the manual loop. The **Always-on** ensemble represents the theoretical ceiling of this intervention, and it yielded a marginal +7.1% gain (rescuing exactly one prompt, `counting_objects`), while incurring massive computational overhead ($K$ forward passes per token).

### 2. Deep Temperature Sampling is Insufficient for Manifold Repair
The Thermodynamic Anchor relies on injecting isotropic Gaussian noise deep in the network. The results suggest this is an ineffective mechanism for repairing fragmented reasoning topologies, particularly under 4-bit quantization where small continuous perturbations are damped by weight rounding. The intervention shakes the model rather than structurally realigning its context.

### 3. The Topological Probe Requires Domain Adaptation
The lexically-trained probe showed weak OOD transfer to the mathematical domain, firing on only 2 of 14 ontological prompts (`algebra_vars`, `comparison_swap`). Furthermore, because causal models only attend to past tokens, attention features over the prompt prefix are strictly constant during generation. This means the L1-LR probe evaluates to a mathematically constant $p\_fire$ across all generation steps, triggering a continuous block of $K=4$ branching that prevents the model from settling into a coherent path.

## Conclusion
The hypothesis that **ontological rule-shifts cause measurable topological decoherence** remains robust (supported by the spectral decomposition analysis: $RB=0.983$ vs $RB=1.0$). We *can* detect when the model is struggling to integrate conflicting rules.

However, the hypothesis that **randomized deep branching resolves this decoherence** is falsified. The Thermodynamic Anchor intervention is too blunt and computationally expensive to scale.

## Next Steps
Future iterations of this architecture must decouple the **Topological Probe** (which is highly valuable) from the **Gaussian Branching Mechanism** (which must be abandoned). We should explore structural interventions (e.g., token-routing or adapter switching) triggered by the probe.
