# Benchmarking Sensor Robustness in Plasma Diagnostic Models (TokaMark)

- Keyword combination used for this folder: `Virtual Metrology` + `Microwave Interferometry` (+ `Spatially Resolved Mapping`)
- Routine date: 2026-12-30 (paper published 2026-07-05, within 2-year window)

## Paper
- Title: Benchmarking Sensor Robustness in Plasma Diagnostic Models: A Systematic Evaluation on TokaMark
- Authors: Neerav Gupta and co-authors (NASA JPL / MAST collaborators per author list; see arXiv page)
- Preprint (arXiv): https://arxiv.org/abs/2607.11915
- Hugging Face Papers: https://hf.co/papers/2607.11915
- Code, data loaders and trained checkpoints: https://github.com/Neerav-Gupta/tokamark-robustness
- Upstream dataset: FAIR-MAST (Zarr on S3, 11,573 MAST shots) — https://mastapp.site/

## Keyword match (>=2 required)
1. Virtual Metrology — The paper benchmarks ML models that "virtually" infer a hard-to-observe physical quantity (future plasma current at t + 100 ms, TokaMark Task 4-4) from a bag of indirect sensor channels — magnetics (flux loops, pickup coils), kinetics (interferometer, D_alpha), radiative (soft X-ray) and actuator commands. This is virtual metrology for tokamak operation.
2. Microwave Interferometry — The paper explicitly lists microwave interferometry among the sensor families whose failure modes are studied; the interferometer is one of the 14 diagnostic input signals in Task 4-4 and has a documented acquisition-trigger failure mode (14-15% front-of-shot NaNs, r = 1.000 correlated with D_alpha). It is also called out as the single most-impactful kinetics input in the correlated-group failure scenario.
3. Spatially Resolved Mapping — Several TokaMark input diagnostics are spatially resolved (multi-channel soft X-ray, flux loops at distinct poloidal positions). The paper's scenario 2 (channel ablation) disables individual spatial channels and measures NRMSE degradation.

## Methods (summary)
- Dataset: TokaMark subset of FAIR-MAST — 11,573 MAST shots (9,270 train / 1,157 val / 1,146 test, 80/10/10 shot-level split). Focus task: Task 4-4, non-Markovian autoregressive forecasting — input is 150 ms of history over 14 diagnostic + 4 actuator signals ((600, 18) tensor), target is plasma current 100 ms into the future.
- Natural missingness characterisation: 300 shots streamed to measure NaN structure per diagnostic category. Findings:
  - Plasma current and coil currents are 0% NaN across all shots (hardware priority for control).
  - Kinetics diagnostics (interferometer, D_alpha) average 14-15% NaN per shot, consistently front-loaded.
  - Interferometer and D_alpha fail together with r = 1.000 correlation — a shared acquisition trigger means they appear and disappear simultaneously. This drives the "correlated group failure" scenario.
- Six physically grounded failure scenarios: (1) random dropout; (2) channel ablation; (3) front-of-shot temporal gap; (4) random temporal gap; (5) pre-event temporal gap; (6) disruption-proximate failure (corruption injected in the final timesteps of the context window). Scenario 6 is novel.
- Architectures benchmarked: (a) XGBoost on 142 summary statistics (9/signal × 14 inputs + 4/actuator × 4 = 142), sparsity-aware missing handling, ~500K tree-nodes, 500 trees, max depth 6; (b) 2-layer LSTM, hidden size 128, on raw (600, 18) tensors; (c) Transformer; (d) TokaMark CNN baseline.
- Three imputation strategies: zero-fill, mean-fill, forward-fill — applied before inference in both NRMSE evaluation and alarm evaluation.
- Metrics:
  - NRMSE on predicted plasma current profile, by scenario and severity.
  - Robustness Score (RS): a standardised aggregator of normalised degradations across scenarios, proposed in this paper as a cross-architecture robustness metric for the TokaMark community.
  - Shot-level alarm evaluation using ground-truth disruption timestamps (t_cut from FAIR-MAST): true-positive rate (TPR), false-alarm rate, mean warning time (MWT).

## Conclusions (as stated by the authors)
- Disruption-proximate sensor failure — where the final 10-20 ms of the context window is corrupted — collapses sequence models (LSTM +212% NRMSE) while a statistical-feature model holds up (XGBoost +37%). Attention/CNN sit in between. This is not an academic failure mode: it is the mode a real reactor sees because disruption-induced heat loads and electromagnetic transients actively degrade sensors just before they are most needed.
- Forward-fill imputation nearly eliminates random-dropout degradation for sequence models (LSTM +57% → ~0%) but gives almost no help when the end of the window is corrupted, since forward-fill carries stale values into the only timesteps the recurrence has not already summarised.
- Shot-level alarm evaluation reverses the NRMSE ranking in several cases. Under disruption-proximate failure, LSTM TPR drops to 0.00 — total alarm collapse — while mean-fill imputation on the same model recovers TPR to 1.00. This is a stark warning that NRMSE and TPR are not interchangeable robustness proxies.
- Plasma current emerges as the single most critical input signal across all four architectures (+73% to +140% NRMSE when removed), confirming engineering priority of keeping that channel healthy.
- Policy implications: every fusion diagnostic-ML paper should report performance both on clean data and under a canonical set of physically motivated sensor-failure scenarios; the RS metric is proposed as the lingua franca for that reporting.

## Reference code
`reference_code.py` in this folder is a minimal, runnable PyTorch reproduction of the paper's core experimental loop:
- Generates a synthetic tokamak discharge: plasma current I_p(t) as a smooth bell with a stochastic disruption quench, plus eight indirect diagnostics (D_alpha, interferometer line-integrated density, two pickup coils, two flux loops, a soft X-ray channel, and NBI power actuator) built as noisy linear + nonlinear mixtures of I_p and its derivatives.
- Builds Task 4-4-style supervision: 600-step context window, 100 ms-ahead I_p forecast.
- Trains an LSTM and an XGBoost-like gradient-boosted MLP on statistical features.
- Implements the six failure scenarios (random dropout, channel ablation, front gap, random gap, pre-event gap, disruption-proximate failure) and the three imputations (zero/mean/forward-fill).
- Reports NRMSE per scenario and computes a toy Robustness Score that follows the paper's definition (1 - mean capped degradation).
- With this synthetic generator (smooth linear/nonlinear mixtures), the LSTM/feature gap is small — the pipeline is in place, but the paper's dramatic +212% NRMSE collapse under scenario 6 only surfaces on FAIR-MAST's real pre-disruption dynamics. Swap `make_dataset` for a FAIR-MAST Zarr loader to reproduce the published numbers.
Depends on numpy + torch only; completes on CPU in ~1-2 minutes.
