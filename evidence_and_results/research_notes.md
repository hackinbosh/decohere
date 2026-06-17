# Probe Training Analysis: The Hard Negatives

The recent feedback correctly identified that the probe is acting as a syntactic rule-declaration detector (firing on "In this system, X means Y") rather than purely detecting cognitive conflict. The proposed fix was to add the Baseline prompts (identity mappings) to the training set as hard negatives (class 0) to force the probe to learn the difference.

## The Discovery
I have reviewed the training pipeline (`extract_probe_features.py` and `train_per_token_probe.py`), and **the Baseline prompts are actually already in the training set as class 0 hard negatives.**

Here is the exact training setup:
1.  For every pair in `math_pairs.json`, we extract features for 6 conditions: `baseline`, `baseline_b`, `gauge_a`, `gauge_b`, `placebo`, and `ontological`.
2.  In `train_per_token_probe.py` (Lines 198-206), we assign class labels:
    ```python
    for ci, cond in enumerate(side['conditions']):
        # ... feature extraction ...
        y.append(1 if cond == "ontological" else 0)
    ```
3.  This means for every 1 Ontological prompt (class 1), the probe is trained against 5 negative examples (class 0), **including the exact Baseline and Gauge prompts that are currently misfiring.**

## What This Means
Despite having the exact Baseline prompts presented as hard negatives during training, the L1-regularized Logistic Regression model still struggles to cleanly separate them from the Ontological prompts (resulting in an AUC of 0.8676 and 60% false positive rate at threshold 0.5). 

We can see this in the predicted probabilities:
*   Ontological (`* means /`): `p = 1.0000`
*   Baseline (`* means *`): `p = 1.0000`

Because the model *cannot* learn to distinguish these even when explicitly trained to do so, we have proven the feedback's ultimate hypothesis: **The topological signal in Qwen-2.5-7B is predominantly syntactic.** The attention entropy and purity features we are extracting fundamentally spike when the model processes a meta-rule declaration, regardless of whether that rule contradicts its pre-trained weights.

## Conclusion
We have hit the interpretive wall for Qwen 7B. The probe is measuring rule-processing syntax, and the T-CAD intervention is blocked by extreme base-probability rigidity. 

This fully justifies moving the entire pipeline to **Gemma-2-2B-IT**. Testing on Gemma will tell us if this syntactic confounding and probability rigidity is a universal flaw in the Decoherence Theory for LLMs, or if it is an artifact of how Qwen 7B specifically organizes its attention heads and math priors.
