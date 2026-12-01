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

Output: `results.json` (all statistics reported in the manuscript) and `figures/`. The random seed is fixed (20261120), so results reproduce exactly with the package versions below.

Tested with Python 3.13, NumPy 2.5.5, SciPy 1.18.1, Matplotlib 3.11.2.

## Notes

The simulations demonstrate what each account predicts. They are not fits to empirical LLM data. Fitting the model to published per-item confidence data is described in the manuscript as the next step.
