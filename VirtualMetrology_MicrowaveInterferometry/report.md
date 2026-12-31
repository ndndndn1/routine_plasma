# Benchmarking Sensor Robustness in Plasma Diagnostic Models (TokaMark)

- Keyword combination used for this folder: `Virtual Metrology` + `Microwave Interferometry` (+ `Spatially Resolved Mapping`)
- Routine date: 2026-12-30 (paper published 2026-07-05, within 2-year window)

## Paper
- Title: Benchmarking Sensor Robustness in Plasma Diagnostic Models: A Systematic Evaluation on TokaMark
- Authors: Neerav Gupta
- Preprint (arXiv): https://arxiv.org/abs/2607.11915
- Hugging Face Papers: https://hf.co/papers/2607.11915
- Code, data and checkpoints (as stated in the abstract): https://github.com/Neerav-Gupta/tokamark-robustness
- Upstream dataset: FAIR-MAST (Zarr on S3, 11,573 MAST shots) — https://mastapp.site/

## Keyword match (>=2 required)
1. Virtual Metrology: plasma current 100 ms ahead (TokaMark Task 4-4) is inferred from indirect diagnostics and actuator signals.
2. Microwave Interferometry (weak match): the interferometer is one input channel. The paper finds that removing the kinetics group (interferometer and D-alpha) causes little degradation.
3. Spatially Resolved Mapping (weak match): some inputs are multi-channel diagnostics; the paper does not do spatial mapping.

## Methods (summary)
- TokaMark Task 4-4; models trained on 9,950 windows from 200 shots and tested on 2,420 windows from 50 shots, one training run each.
- Models: XGBoost (142 summary features), LSTM (2 layers, hidden 128), Transformer (3 layers), multi-branch CNN.
- Natural missingness (300 shots): interferometer and D-alpha miss about 14-15%, front-loaded and perfectly correlated; plasma and coil currents are complete.
- Six scenarios: random dropout, channel ablation, per-category importance, temporal gap (front / random / pre-event), correlated group failure, disruption-proximate failure.
- Imputation: zero, mean, forward fill. Robustness Score = mean of NRMSE_clean / NRMSE_scenario. Shot-level alarm TPR and mean warning time.

## Conclusions (from the paper)
- End-of-window failure raises LSTM NRMSE by 212%; XGBoost rises by 8-37% (its temporal gaps are approximated at feature level).
- Robustness Score: XGBoost 0.841, Transformer 0.765, CNN 0.764.
- Forward fill removes almost all random-dropout degradation in LSTM and Transformer, but recovers proximate failure only at low severity.
- Under 25% proximate failure LSTM alarm TPR falls to 0.00; mean fill restores it to 1.00 and forward fill to 0.96. All 50 test shots disrupted, so false-alarm rate is unknown.
- Removing plasma current hurts most (+28% to +140%).

## Reference code
`reference_code.py` in this folder is a minimal, runnable PyTorch reproduction of the paper's core experimental loop:
- Generates a synthetic tokamak discharge: plasma current I_p(t) as a smooth bell with a stochastic disruption quench, plus eight indirect diagnostics (D_alpha, interferometer line-integrated density, two pickup coils, two flux loops, a soft X-ray channel, and NBI power actuator) built as noisy linear + nonlinear mixtures of I_p and its derivatives.
- Builds Task 4-4-style supervision: 600-step context window, 100 ms-ahead I_p forecast.
- Trains an LSTM and an MLP stand-in for XGBoost on statistical features.
- Implements the six failure scenarios (random dropout, channel ablation, front gap, random gap, pre-event gap, disruption-proximate failure) and the three imputations (zero/mean/forward-fill).
- Reports NRMSE per scenario and a toy score (1 - mean capped degradation), which is NOT the paper's Robustness Score formula.
- Caveat: the toy LSTM output barely changes under any corruption, so it has not learned to use its inputs; the script does not reproduce any of the paper's findings.
Depends on numpy + torch only; completes on CPU in ~1-2 minutes.
