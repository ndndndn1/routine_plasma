# TokaMark: A Comprehensive Benchmark for MAST Tokamak Plasma Models

- Keyword combination used for this folder: `Magnetic Equilibrium Reconstruction` + `Virtual Metrology` (+ `Spatially Resolved Mapping`, `Plasma Uniformity Profiling`)
- Routine date: 2026-12-30 (paper published 2026-02-13, within 2-year window)

## Paper
- Title: TokaMark: A Comprehensive Benchmark for MAST Tokamak Plasma Models
- Authors: Cécile Rousseau, Samuel Jackson, Rodrigo H. Ordonez-Hurtado, Nicola C. Amorisco, Tobia Boschi, George K. Holt, Andrea Loreti, Eszter Székely, Alexander Whittle, Adriano Agnello, Stanislas Pamela, Alessandra Pascale, Robert Akers, Juan Bernabe Moreno, Sue Thorne, Mykhaylo Zayats
- Venue: arXiv preprint (acceptance at a venue not verified)
- Preprint (arXiv): https://arxiv.org/abs/2602.10132
- Hugging Face Papers: https://hf.co/papers/2602.10132
- Data source (FAIR-MAST): https://mastapp.site/ (public S3-backed Zarr)
- Code: the paper states that a Python package, baseline models and training scripts are released (the abstract says "upon acceptance"); repository URL not verified.

## Keyword match (>=2 required)
1. Magnetic Equilibrium Reconstruction — One of the four benchmark task groups is "instantaneous equilibrium reconstruction"; given a context window of magnetics (flux loops, pickup coils, Mirnov coils), coil currents and other diagnostics, the model outputs equilibrium-derived quantities including plasma boundary, J_tor and poloidal magnetic flux maps on the same window (reconstruction tasks have t_2 = t_0, t_3 = t_1).
2. Virtual Metrology — The paper explicitly states the plasma state is not directly observable and must be inferred from "indirect" sensors; TokaMark formalises window-to-window prediction y_hat_O([t_2,t_3]) = f_θ(x_I([t_0,t_1]), u_A([t_0,t_3])) where the output set O is a set of unobserved physical quantities inferred from input diagnostics I and actuator commands A. This is the canonical virtual-metrology setup for fusion diagnostics.
3. Spatially Resolved Mapping — Several tasks output 2D flux maps and 1D profiles (Thomson scattering electron temperature/density profiles, poloidal magnetic flux map). The benchmark explicitly handles profiles (2D tensors — vector over time) and videos (3D tensors — image over time) alongside scalar time series.
4. Plasma Uniformity Profiling — Profile-dynamics tasks are a dedicated task group in the benchmark (electron temperature, density and pressure profiles from Thomson scattering).

## Methods (summary)
- Data: FAIR-MAST, 11,573 MAST shots, 39 signals (magnetics, kinetics, radiatives, fast magnetics, currents, actuators, and derived equilibrium quantities from the EFIT pipeline), sampled at 0.2 kHz to 500 kHz, with time-series, profile and video modalities.
- 14 window-to-window tasks in 4 groups: (1) equilibrium reconstruction (shape parameters, plasma boundary, flux map from magnetics and coil currents), (2) magnetics dynamics, (3) profile dynamics, (4) MHD activity (thermal quench, VDE, current quench, locked-mode precursors).
- Task families: reconstruction, autoregressive forecasting, reconstructive forecasting; Markovian and non-Markovian variants.
- Shot-level random 80/10/10 split; 1 ms window stride; no resampling or imputation in the benchmark data preparation.
- Metric: NRMSE (normalised by the signal standard deviation), aggregated over windows, signals, tasks, groups and shots.
- Baseline: multi-branch convolutional encoder-decoder, trained separately per task (NaN replaced by zero, standardised inputs).

## Conclusions (from the paper)
- Baseline group NRMSE: equilibrium reconstruction 0.163, magnetics dynamics 0.126, profile dynamics 0.339, MHD activity 0.476.
- Flux-map reconstruction (Task 1-3) scores 0.255, plasma boundary (Task 1-2) 0.048.
- Task 4-5 (Mirnov forecasting) exceeds 1.0, i.e. no better than predicting the mean.
- The authors present the baseline as a lower bound without physics priors or task-specific tuning.

## Reference code
`reference_code.py` in this folder is a minimal, runnable PyTorch implementation of a TokaMark-style instantaneous equilibrium-reconstruction task. It:
- Simulates an analytic toy flux map (a shaped Gaussian, not a Grad-Shafranov solution) ψ(R,Z) on a 32×32 grid for randomised plasma shapes (elongation κ, triangularity δ, minor radius a, major radius R0, plasma current I_p).
- Picks up a sparse set of 18 "magnetic probes" on a toroidal loop (flux loops + pickup coils) by sampling B_R, B_Z, B_phi at fixed (R,Z) locations — this mimics the magnetics subset of TokaMark's input signals.
- Trains a dense-encoder / convolutional-decoder architecture (dense encoder on the 18 probes → upsampling conv decoder on (R,Z)) that outputs the full flux map ψ(R,Z) and the last-closed-flux-surface mask.
- Reports NRMSE on the held-out set and plots one reconstructed flux map next to the ground truth (ASCII), so the file runs in under a minute on CPU and can be lifted onto FAIR-MAST data by replacing the synthetic dataset.
Depends on numpy + torch only.
