# CoilStellaration: Engineering-Aware Stellarator Coilset Generation

- Keyword combination used for this folder: `Inverse Problem Solving` + `Magnetic Flux Function` (+ `Surrogate Modeling`)
- Routine date: 2026-12-30 (paper published 2026-11-10, within 2-year window)

## Paper
- Title: CoilStellaration: A Dataset and Benchmark for Engineering-Aware Stellarator Coilset Generation
- Authors: Jan-Hendrik Ewers, Santiago A. Cadena, Nicolò Foppiani, Andrea Merlo (Proxima Fusion, Munich, Germany)
- Preprint (arXiv): https://arxiv.org/abs/2611.12689
- Hugging Face Papers: https://hf.co/papers/2611.12689
- Dataset: https://huggingface.co/datasets/proxima-fusion/coilstellaration (266,549 samples, 177,341 refined DESC coilsets, 14,496 plasma boundaries)
- Related source dataset (ConStellaration, same group): arXiv:2506.19583 — plasma boundaries used as targets.

## Keyword match (>=2 required)
1. Inverse Problem Solving — The paper opens with "Finding suitable geometries is a highly nonlinear inverse problem that generally has neither a closed-form nor a unique solution." The task is inverse coil design: given the target magnetic field produced by a plasma boundary plus engineering constraints, recover the coil geometries and currents that reproduce that field.
2. Magnetic Flux Function — The core objective minimises a normal-field residual on the plasma surface, Σ_j W_j (B_j · n_j / (B* R* a*))^2, i.e. matching the plasma-surface flux function via a Biot-Savart coil-field reconstruction. Each coil is parameterised by Fourier coefficients up to k=7 along its central filament.
3. Surrogate Modeling — The benchmark ships baseline architectures for conditional coilset generation that map (target plasma boundary, engineering requirements) → (coil Fourier coefficients, currents) without running the expensive REGCOIL + DESC optimisation chain, i.e. a learned surrogate for the coil-design inverse problem.

## Methods (summary)
- Targets: quasi-isodynamic plasma boundaries from ConStellaration.
- Sampled requirements: coils per half-period 4-8, normalised coil-plasma distance, coil-coil distance and maximum curvature.
- Generation: REGCOIL warm start, then constrained DESC refinement (coil length vs. quadratic-flux error). Field periods 2-5.
- Benchmark: predict a coilset from (boundary, requirements) in one forward pass; score is the geometric mean of four soft-feasibility terms; splits are disjoint by boundary; fixed-shape and variable-shape tracks.
- Baselines: MLP, ResMLP and ensembles (plus masked and per-coil MLPs for the variable-shape track).

## Conclusions (from the paper)
- Baselines are far from saturated: best fixed-shape mean score 0.13, best strict feasibility 4.4%, and 0% on the tight tier.
- Magnetic-field error is the dominant failure mode.
- As a warm start, learned coilsets help under a limited optimisation budget; with more iterations the REGCOIL start catches up.
- Limitations stated by the authors: filamentary coils, limited engineering constraints, evaluation on target boundaries rather than free-boundary equilibria; outputs are starting points, not final designs.

## Reference code
`reference_code.py` in this folder is a minimal, runnable PyTorch demonstration of the core inverse task CoilStellaration proposes:
- Generates a small synthetic "plasma boundary" as a Fourier-described torus cross-section (R0, a, elongation, triangularity) and samples 2D engineering constraints (coil-to-plasma distance and coil-to-coil distance targets).
- Represents four toroidal filament coils in the vacuum region with k=3 Fourier modes each (36 DoF) and a per-coil current scalar.
- Trains a conditional network that maps (boundary descriptor, constraints) → (coil Fourier coefs, currents), supervised by a Biot-Savart normal-field residual on the plasma surface plus soft penalties on coil-to-plasma and coil-to-coil distance.
- Uses a differentiable Biot-Savart implementation in pure torch (no JAX/DESC dependency) to make the loss tractable on CPU.
- Caveat: in the current run the residual stays near 2e-12 and the distance constraints are met from the start, so the script shows the loss wiring only, not successful learning.
- Prints mean normal-field residual and constraint-violation statistics on held-out boundaries so the file runs end-to-end on CPU.
Depends on numpy + torch only.
