# Two-channel inferential model of LLM confidence

Companion code for Kavner, A., *Procedural Readout and Declarative Report: A Two-Channel Inferential Theory of Metacognition in Large Language Models* (manuscript submitted for publication).

## What it does

`two_channel_model.py` implements the model specified in the manuscript and runs the six simulations reported there:

| ID | Simulation | Manuscript use |
|----|------------|----------------|
| S1 | Binned expected calibration error (ECE) for a perfectly calibrated system at n = 50 to 5,000 | Why small-sample ECE comparisons need a simulated calibrated null |
| S2 | Criterion shift (c) versus reporting noise (sigma_n) in the declarative channel, scored as continuous and five-category verbal reports | Prediction 1 (post-training as a criterion shift) |
| S3 | Readout versus mimicry accounts of verbal confidence for two models with different knowledge | Prediction 2 (within-difficulty resolution) |
| S4 | Self-consistency confidence on consensually correct and consensually wrong items, compared with token-based confidence and an external verifier | Prediction 3 (consensuality) |
| S5 | Reasoning as post-decisional accumulation: verification versus confirmation | Prediction 4 (reasoning and confidence) |
| S6 | Control efficiency of a criterion-shifted declarative abstention policy against the best threshold on the procedural signal | Prediction 5 (control) |

## Running

```
python -m venv .venv
.venv/bin/pip install numpy scipy matplotlib
.venv/bin/python two_channel_model.py
```

Output: a report printed to the screen, `results.json` (every statistic, unrounded) and `figures/`. The report is described in the next section. The random seed is fixed (20261120), so results reproduce exactly with the package versions below.

Tested with Python 3.13, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2.

## How the output maps to the manuscript

When you run the script, it prints a report with one block per simulation. Each block names the section of the manuscript it supports, states in one sentence what the simulation shows, and prints the values the manuscript reports, rounded and labeled the way they appear there. So you can check any number in the manuscript by finding the matching line in the report. The same values, unrounded, and some additional values the manuscript doesn't report are saved in `results.json`, under the keys listed below.

| Simulation | Where it appears in the manuscript | What it shows | Key in `results.json` |
|------------|-----------------------------------|---------------|------------------------|
| S1 | Three Dissociable Dimensions of Metacognitive Performance, Calibration and Bias | A perfectly calibrated system appears less well calibrated on small test sets, so ECE should not be compared across test sets of different sizes | `S1_ece_small_sample` |
| S2 | Predictions, Prediction 1: Post-Training Acts on the Criterion | Shifting the criterion for reporting confidence changes bias but leaves resolution (AUROC2) unchanged, whereas noise in the report lowers resolution, and a coarse verbal scale makes a criterion shift look like a loss of resolution | `S2_criterion_vs_sensitivity` |
| S3 | Predictions, Prediction 2: Resolution Within Levels of Population Difficulty | If verbal confidence reads out the model's own evidence, its resolution survives once item difficulty is held constant; if it imitates how hard items look to people in general, most of its resolution disappears | `S3_mimicry_vs_readout` |
| S4 | Predictions, Prediction 3: Consensuality | On items where most of the model's sampled answers are wrong, confidence based on its own evidence is higher for wrong answers than correct ones, whereas an external verifier's confidence is not | `S4_consensuality` |
| S5 | Predictions, Prediction 4: Verification and Confirmation in Reasoning | Reasoning that checks the evidence lowers confidence in wrong answers and improves resolution, whereas reasoning that confirms the answer already chosen raises confidence in wrong answers and produces overconfidence | `S5_reasoning` |
| S6 | Predictions, Prediction 5: Control Fails at the Criterion, Not the Monitor | A policy for declining to answer loses most of its value when its criterion is shifted toward answering, even though its resolution stays the same | `S6_control` |

Prediction 6 is stated in the manuscript without a simulation.

## Terms used in the output

- **Confidence:** the probability, between 0 and 1, that the model assigns to its answer being correct.
- **Bias:** mean confidence minus accuracy. Positive values mean overconfidence and negative values mean underconfidence.
- **ECE (expected calibration error):** the average gap between confidence and accuracy within confidence bins, weighted by the number of answers in each bin. Zero means perfect calibration.
- **AUROC2 (type 2 area under the ROC curve):** how well confidence separates correct answers from wrong ones. A value of .50 means no separation and 1.00 means perfect separation. The manuscript calls this resolution.
- **Within strata:** AUROC2 computed separately within groups of items of similar difficulty for people in general, then averaged, so that it reflects only what confidence says beyond item difficulty.
- **Criterion (c):** how readily the model reports high confidence for a given amount of evidence. Raising it makes reports higher across the board without making them more informative.
- **Reporting noise (sigma_n):** random error added when the evidence is turned into a confidence report.
- **Readout and imitation (mimicry):** the two accounts compared in S3. Under readout, verbal confidence reflects the model's own evidence. Under imitation, it reflects only how difficult each item looks in general.
- **Consensually correct and consensually wrong items:** items on which most of the model's sampled answers are correct, or most are wrong.
- **Verification and confirmation:** the two accounts of reasoning compared in S5. Verification gathers further evidence about the truth. Confirmation mostly produces support for the answer already chosen.
- **Oracle:** the best possible policy for declining to answer, using the best threshold on the model's own procedural confidence.
- **Control efficiency:** how much of the oracle's improvement over answering everything a policy achieves. Zero means no better than answering everything and 1 means as good as the oracle.

## Notes

The simulations demonstrate what each account predicts. They are not fits to empirical LLM data. Fitting the model to published per-item confidence data is described in the manuscript as the next step.
