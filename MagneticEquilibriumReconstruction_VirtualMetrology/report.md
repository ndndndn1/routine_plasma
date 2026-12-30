# TokaMark: A Comprehensive Benchmark for MAST Tokamak Plasma Models

- Keyword combination used for this folder: `Magnetic Equilibrium Reconstruction` + `Virtual Metrology` (+ `Spatially Resolved Mapping`, `Plasma Uniformity Profiling`)
- Routine date: 2026-12-30 (paper published 2026-02-13, within 2-year window)

## Paper
- Title: TokaMark: A Comprehensive Benchmark for MAST Tokamak Plasma Models
- Authors: Cécile Rousseau, Samuel Jackson, Rodrigo H. Ordonez-Hurtado, Nicola C. Amorisco, Tobia Boschi, George K. Holt, Andrea Loreti, Eszter Székely, Alexander Whittle, Adriano Agnello, Stanislas Pamela, Alessandra Pascale, Robert Akers, Juan Bernabe Moreno, Sue Thorne, Mykhaylo Zayats
- Venue: KDD 2026 (accepted)
- Preprint (arXiv): https://arxiv.org/abs/2602.10132
- Hugging Face Papers: https://hf.co/papers/2602.10132
- Data source (FAIR-MAST): https://mastapp.site/ (public S3-backed Zarr)
- Code: open-sourced on acceptance (per abstract); standard baseline (CNN) ships with the benchmark.

## Keyword match (>=2 required)
1. Magnetic Equilibrium Reconstruction — One of the four benchmark task groups is "instantaneous equilibrium reconstruction"; given a context window of magnetics (flux loops, pickup coils, Mirnov coils), coil currents and other diagnostics, the model outputs equilibrium-derived quantities including plasma boundary, J_tor and poloidal magnetic flux maps on the same window (reconstruction tasks have t_2 = t_0, t_3 = t_1).
2. Virtual Metrology — The paper explicitly states the plasma state is not directly observable and must be inferred from "indirect" sensors; TokaMark formalises window-to-window prediction y_hat_O([t_2,t_3]) = f_θ(x_I([t_0,t_1]), u_A([t_0,t_3])) where the output set O is a set of unobserved physical quantities inferred from input diagnostics I and actuator commands A. This is the canonical virtual-metrology setup for fusion diagnostics.
3. Spatially Resolved Mapping — Several tasks output 2D flux maps and 1D profiles (Thomson scattering electron temperature/density profiles, poloidal magnetic flux map). The benchmark explicitly handles profiles (2D tensors — vector over time) and videos (3D tensors — image over time) alongside scalar time series.
4. Plasma Uniformity Profiling — Profile-dynamics tasks are a dedicated task group in the benchmark (electron temperature, density and pressure profiles from Thomson scattering).

## Methods (summary)
- Data: FAIR-MAST — 11,573 plasma shots (~2-3 s each) from the Mega Ampere Spherical Tokamak (MAST), with 39 signals spanning magnetics (flux loops, pickup coils, Mirnov coils), radiative diagnostics (D_alpha, soft X-ray channels), kinetic measurements (Thomson scattering, interferometry), actuators (solenoid and PF-coil voltages, gas fueling, NBI) and derived equilibrium quantities (shape parameters, plasma boundaries, J_tor metrics, flux maps). Sampling rates span 0.2 kHz to 500 kHz.
- Modalities: 1D scalar time series, 2D profiles (vector over time), 3D videos (image over time).
- Benchmark design: 14 supervised window-to-window learning tasks organised into 4 groups:
  1. Instantaneous equilibrium reconstruction (shape, boundary, J_tor, flux maps).
  2. Fast magnetics dynamics (high-sampling-rate Mirnov coils).
  3. Profile dynamics (electron T_e, n_e, p_e evolution from Thomson scattering).
  4. Prediction of MHD activity (including disruption precursors).
- Each task specifies (i) an input diagnostic set I, (ii) an optional actuator set A, and (iii) an output set O, together with four times t_0 ≤ t_1 ≤ t_2 ≤ t_3 that define a context window [t_0,t_1] and a target window [t_2,t_3]. Tasks fall into three families:
  - reconstruction (t_2 = t_0, t_3 = t_1): outputs on the same window as inputs — the equilibrium inverse problem.
  - autoregressive forecasting (t_2 ≥ t_1, t_3 > t_2, O ⊆ I): future values of (a subset of) input signals.
  - reconstructive forecasting (t_2 ≥ t_1, t_3 > t_2, O may differ from I): future values of derived or related diagnostics.
- Markovian vs non-Markovian settings are distinguished (does the output depend only on a short input window, or on a longer temporal history?).
- Baseline: a CNN that operates on the harmonised multi-modal tensors with unified evaluation tooling (NRMSE on profiles/time series; task-specific F1 and warning-time metrics on MHD tasks).
- Standardised preprocessing: temporal windowing, signal alignment, metadata normalisation, consistent 80/10/10 shot-level split (9,270 train, 1,157 val, 1,146 test shots).

## Conclusions (as stated by the authors)
- TokaMark is the first large, open benchmark on real tokamak diagnostics; it unifies access to multi-modal MAST data and standardises evaluation across 14 tasks that span equilibrium reconstruction, magnetics dynamics, profile dynamics and MHD prediction.
- The provided CNN baseline is non-trivial and enables transparent comparison. On the equilibrium-reconstruction group, the baseline already exposes the gap between learned reconstructions and physics-based EFIT-style inversion when diagnostics are missing or asynchronous.
- The benchmark exposes four capabilities a reactor-grade AI model must demonstrate: representation learning from complex and incomplete data; reasoning across diverse timescales; robustness to missing information; and generalisation across operating regimes.
- By bundling the data interface (FAIR-MAST Zarr on S3), the task definitions and the baseline, TokaMark enables a reproducible answer to "can data-driven models invert the plasma state from the diagnostics ITER-class devices will actually provide?"

## Reference code
`reference_code.py` in this folder is a minimal, runnable PyTorch implementation of a TokaMark-style instantaneous equilibrium-reconstruction task. It:
- Simulates a Grad-Shafranov-like poloidal flux map ψ(R,Z) on a 32×32 grid for randomised plasma shapes (elongation κ, triangularity δ, minor radius a, major radius R0, plasma current I_p).
- Picks up a sparse set of 18 "magnetic probes" on a toroidal loop (flux loops + pickup coils) by sampling B_R, B_Z, B_phi at fixed (R,Z) locations — this mimics the magnetics subset of TokaMark's input signals.
- Trains a CNN-in-the-decoder architecture (dense encoder on the 18 probes → upsampling conv decoder on (R,Z)) that outputs the full flux map ψ(R,Z) and the last-closed-flux-surface mask.
- Reports NRMSE on the held-out set and plots one reconstructed flux map next to the ground truth (ASCII), so the file runs in under a minute on CPU and can be lifted onto FAIR-MAST data by replacing the synthetic dataset.
Depends on numpy + torch only.
