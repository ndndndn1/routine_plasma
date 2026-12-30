# CoilStellaration: Engineering-Aware Stellarator Coilset Generation

- Keyword combination used for this folder: `Inverse Problem Solving` + `Magnetic Flux Function` (+ `Surrogate Modeling`, `Free-boundary Equilibrium`)
- Routine date: 2026-12-30 (paper published 2026-11-10, within 2-year window)

## Paper
- Title: CoilStellaration: A Dataset and Benchmark for Engineering-Aware Stellarator Coilset Generation
- Authors: Jan-Hendrik Ewers, Santiago A. Cadena, Nicolò Foppiani, Andrea Merlo (Proxima Fusion, Munich, Germany)
- Preprint (arXiv): https://arxiv.org/abs/2611.12689
- Hugging Face Papers: https://hf.co/papers/2611.12689
- Dataset: https://huggingface.co/datasets/proxima-fusion/coilstellaration (177,000 optimised coilsets)
- Related source dataset (ConStellaration, same group): arXiv:2506.19583 — plasma boundaries used as targets.

## Keyword match (>=2 required)
1. Inverse Problem Solving — The paper opens with "Finding suitable geometries is a highly nonlinear inverse problem that generally has neither a closed-form nor a unique solution." The task is inverse coil design: given the target magnetic field produced by a plasma boundary plus engineering constraints, recover the coil geometries and currents that reproduce that field.
2. Magnetic Flux Function — The core objective minimises a normal-field residual on the plasma surface, Σ_j W_j (B_j · n_j / (B* R* a*))^2, i.e. matching the plasma-surface flux function via a Biot-Savart coil-field reconstruction. Each coil is parameterised by Fourier coefficients up to k=7 along its central filament.
3. Surrogate Modeling — The benchmark ships baseline architectures for conditional coilset generation that map (target plasma boundary, engineering requirements) → (coil Fourier coefficients, currents) without running the expensive REGCOIL + DESC optimisation chain, i.e. a learned surrogate for the coil-design inverse problem.
4. Free-boundary Equilibrium (related) — The target plasma equilibria come from ConStellaration's free-boundary VMEC++ solutions over the full plasma volume, in vacuum and finite β. Matching coilsets must reproduce the free-boundary B-field.

## Methods (summary)
- Dataset generation pipeline (per boundary):
  1. Equilibrium filtering. Start from the ConStellaration quasi-isodynamic (QI)-optimised target boundaries whose VMEC++ equilibrium solve and QI diagnostics are available.
  2. Sampling engineering requirements. Uniformly sample (i) number of unique coils per half-period N_C ∈ [4,8], (ii) normalised min coil-to-plasma distance d̃_CP ∈ [0.5,1.0], (iii) normalised min coil-to-coil distance d̃_CC ∈ [0.3,0.7], (iv) normalised max curvature κ̃_max ∈ [1.5,5.0], covering both HTS high-field and LTS low-field designs.
  3. Stage 1 — REGCOIL on a winding surface at distance d_WP from the plasma: produces a regularised surface current potential; N_C coils are extracted as initial condition. The regularisation mechanism (max surface current density vs. max field error) is uniformly sampled.
  4. Stage 2 — DESC refinement. Constrained optimisation of coil Fourier coefficients and currents using the augmented Lagrangian method, with explicit constraints on coil-to-plasma distance, coil-to-coil distance and max curvature, minimising a weighted least-squares combination of normalised coil length and normal-field residual.
- Coil parameterisation: Fourier modes up to k = 7 per filament, 46 degrees of freedom per coil, plus one current scalar per coil.
- Normalisation: all coilsets rescaled to major radius 1 m and on-axis field B_target = 1 T.
- Metrics per record: physics (normal-field residual on plasma surface, Poincaré nested-surface diagnostic) and engineering (coil length, coil-to-coil distance, coil-to-plasma distance, max curvature) — plus a "feasibility" label w.r.t. the sampled requirements.
- Benchmark: standardised ML benchmark with baseline architectures for conditional coilset generation — direct map from (target boundary, engineering requirements) to viable coil geometries and currents. Covers specialised (fixed coil count and field-period number) and shared (multi-configuration) regimes.
- Scale: 177,000 optimised filamentary coilsets, spanning multiple coil counts and field-period numbers.

## Conclusions (as stated by the authors)
- CoilStellaration provides the first large-scale dataset explicitly built around trade-offs between engineering requirements and magnetic-field accuracy for a given plasma boundary. It complements QUASR (quasi-symmetric coilsets) and ConStellaration (equilibria).
- The included benchmark and baseline architectures establish the first standardised ML challenge for the conditional coil-design inverse problem; metrics include field residual, feasibility against sampled constraints, and Poincaré-plot quality.
- The authors position learned surrogates as an acceleration path over the REGCOIL + DESC pipeline that generated the data: with the surrogate warming up conventional optimisers, early stellarator design iterations can be interactive rather than overnight batch jobs.
- Open questions the authors leave to the community: handling non-uniqueness of the inverse coil map (several distinct coilsets can match the same plasma), uncertainty-aware generation (confidence intervals on the predicted field residual) and incorporating richer equilibria (finite-β plasma pressure, bootstrap current).

## Reference code
`reference_code.py` in this folder is a minimal, runnable PyTorch demonstration of the core inverse task CoilStellaration proposes:
- Generates a small synthetic "plasma boundary" as a Fourier-described torus cross-section (R0, a, elongation, triangularity) and samples 2D engineering constraints (coil-to-plasma distance and coil-to-coil distance targets).
- Represents four toroidal filament coils in the vacuum region with k=3 Fourier modes each (36 DoF) and a per-coil current scalar.
- Trains a conditional network that maps (boundary descriptor, constraints) → (coil Fourier coefs, currents), supervised by a Biot-Savart normal-field residual on the plasma surface plus soft penalties on coil-to-plasma and coil-to-coil distance.
- Uses a differentiable Biot-Savart implementation in pure torch (no JAX dependency on jax/DESC) to make the loss tractable on CPU.
- Prints mean normal-field residual and constraint-violation statistics on held-out boundaries so the file runs end-to-end on CPU.
Depends on numpy + torch only.
