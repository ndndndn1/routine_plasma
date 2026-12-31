# PTEFIT — Real-Time Plasma Equilibrium Reconstruction with PyTorch / TensorRT

- Paper: G. H. Zheng et al., "A Novel Numerical Algorithms Optimization Method with Machine Learning Frameworks: Application on Real-time Plasmas Equilibrium Reconstruction in EXL-50U Spherical Torus", arXiv:2601.12378 (Jan 2026).
- Link: https://arxiv.org/abs/2601.12378
- Keyword matches (>=2 required): **Magnetic Equilibrium Reconstruction**, **Equilibrium Fitting**, **Free-boundary Equilibrium**, **Magnetic Flux Function**.

## Why this is in scope of the routine

EFIT-class codes are the canonical inverse-problem solver for magnetic confinement plasmas: given a set of indirect sensors (flux loops, magnetic probes, Rogowski coils, MSE), solve for the poloidal flux ψ(R, Z) that simultaneously satisfies the Grad-Shafranov equation and reproduces the measurements. This *is* "plasma shape visualisation and quantification from indirect sensors". The challenge is that the canonical EFIT pipeline takes ~10 ms per time slice — much slower than the sub-millisecond cadence needed for real-time shape and position control. PTEFIT closes that gap by re-implementing the Picard iteration plus the magnetic least-squares fit inside PyTorch and exporting it to TensorRT, achieving an average **0.268 ms per time slice at 129×129 resolution** on the EXL-50U spherical tokamak, and is actually driving feedback control of radial position and isoflux shape.

## Methods

- Free-boundary Grad-Shafranov problem (cylindrical R, Z):
  Δ\* ψ = -μ₀ R J_φ(R, ψ),    J_φ = R p'(ψ) + FF'(ψ) / (μ₀ R)
  where Δ\* = R ∂/∂R (1/R ∂/∂R) + ∂²/∂Z². Source profiles p'(ψ) and FF'(ψ) are expanded on a finite basis (e.g. polynomials in normalised flux ψ̂), giving a parameter vector α.
- Forward measurement model: each flux loop, magnetic probe, MSE channel is a linear functional of ψ once the current density is known. Stack them into M_meas(ψ; α) and compare to instrument readings y_meas.
- PTEFIT's iteration loop (per time slice):
  1. From the current ψ_k, compute the source term J_φ(ψ_k, α_k) using α_k.
  2. Solve Δ\* ψ_{k+1} = -μ₀ R J_φ using a direct Poisson-type solver (here implemented as a sparse matrix–vector op with cached LU factorisation).
  3. Linearise M_meas around ψ_{k+1} and solve a small least-squares problem in α to update α_{k+1} so that the measurements are matched.
  4. Iterate 1-3 to convergence (typically 5-10 Picards).
- ML-framework speed-up:
  - The whole loop is implemented as PyTorch ops on a fixed mesh, so JIT-compilation, fp16 mixed-precision and GPU/TensorRT export become drop-in.
  - The Poisson solve is replaced (or warm-started) by a learned preconditioner: a small CNN that maps the right-hand side (R J_φ) and the previous ψ to an initial guess for the next Picard. This is what the authors describe as "synergising the accuracy of traditional Grad-Shafranov equation solvers with machine learning stability."
  - Measurement-match Jacobian is precomputed once on the mesh and reused as a fixed linear layer.
- Reported deployment: PTEFIT is in routine operation on EXL-50U, drives real feedback control loops, and achieves >98 % overlap of the last closed flux surface (LCFS) vs. an offline reference EFIT on validation shots.

## Conclusion

Re-expressing the EFIT inner loop in a modern ML framework, and replacing the Poisson preconditioner with a small learned warm-start, drops a real-time free-boundary equilibrium reconstruction (with magnetic-measurement fitting) to sub-millisecond inference at 129×129 resolution — fast enough to close the loop on plasma shape and radial-position control in an operating tokamak, while staying physically faithful (Grad-Shafranov residual is part of the loss).

## Code

The paper does not publish a code repository. `reference_code_2.py` is a self-contained PyTorch demonstration of the core idea:

1. Sets up a 65×65 (R, Z) mesh and a fixed-coefficient flux loop / magnetic probe array as the indirect-sensor model.
2. Generates a synthetic ground-truth ψ from a known parameter vector α = (β_p-like, l_i-like, plasma current).
3. Synthesises noisy measurements through the same forward operator.
4. Runs the Picard + measurement-fit loop in pure PyTorch — Poisson via cached sparse LU, parameter update via linear least squares — and reports the LCFS-overlap ratio and per-iteration wall time. A small CNN warm-start is included to show the speed-up.

Run with `python reference_code_2.py` (numpy + torch + scipy.sparse).
