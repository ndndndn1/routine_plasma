# Reconstruction of Tokamak Plasma Emissivity Distribution by Approximation with Basis Functions

- Keyword combination used for this folder: `Tomographic Reconstruction` + `Spatially Resolved Mapping` (+ `Inverse Problem Solving`)
- Routine date: 2026-05-27 (paper published 2025-05-17, within 2-year window)

## Paper
- Title: Reconstruction of Tokamak Plasma Emissivity Distribution by Approximation with Basis Functions
- Authors: Tomasz Czarski, Maryna Chernyshova, Katarzyna Mikszuta-Michalik, Karol Malinowski
- Journal: Sensors 25(10), 3162 (2025)
- DOI: https://doi.org/10.3390/s25103162
- Full text: https://www.mdpi.com/1424-8220/25/10/3162

## Keyword match (>=2 required)
1. Tomographic Reconstruction — The paper addresses radiation tomography of tokamak plasmas: recovering the 2D emissivity distribution from line-integrated measurements along multiple viewing chords. This is a classic tomographic inverse problem.
2. Spatially Resolved Mapping — The goal is to obtain the spatially resolved emissivity map epsilon(R,Z) across the plasma cross-section, not just a scalar or profile, from the set of line-integrated brightness measurements.
3. Inverse Problem Solving — The reconstruction is formulated as a linear inverse problem (b = A * x + noise) that is ill-posed and underdetermined, requiring regularization.

## Methods (summary)
- Diagnostic context: Soft X-ray (SXR) and bolometric camera arrays viewing the DEMO tokamak plasma cross-section along multiple fan-shaped lines of sight. Each detector channel measures a line-integrated brightness.
- Forward model: The measurement vector b is related to the emissivity distribution x via the geometry matrix A, where each row encodes the intersection lengths of a viewing chord with the discretized plasma cross-section.
- Basis-function expansion: Instead of a pixel-based emissivity grid, the emissivity is expanded as x = sum_k alpha_k * phi_k(R,Z), where phi_k are predefined basis functions (e.g. Zernike polynomials, Fourier-Bessel, or custom flux-surface-aligned functions). This reduces the number of unknowns from thousands (pixels) to tens (basis coefficients), and embeds prior knowledge about expected emissivity shapes (smooth, flux-surface-aligned).
- Inversion: The reduced system b = A_basis * alpha is solved via regularized least squares (Tikhonov or truncated SVD). The regularization parameter is chosen by L-curve or GCV.
- Computational efficiency: Because the number of basis coefficients is small, the inversion is fast enough for real-time application — linear computational complexity in the number of basis functions.
- Validation: Tested on synthetic emissivity phantoms (peaked, hollow, poloidally asymmetric) with realistic DEMO camera geometry. Reconstruction quality assessed by relative error norms and visual comparison.

## Conclusions (as stated by the authors)
- The basis-function approach produces accurate emissivity reconstructions from realistic DEMO viewing geometries, even with a limited number of viewing chords, outperforming unconstrained pixel-based methods in regularization stability.
- Flux-surface-aligned basis functions yield the best results for peaked and hollow profiles typical of MHD-quiet plasmas; adding low-order poloidal asymmetry modes handles asymmetric radiation patterns (e.g. impurity accumulation, MARFE precursors).
- The computational cost is compatible with real-time diagnostics, which is critical for DEMO's power-exhaust monitoring where the radiated power crossing the separatrix must be tracked shot-by-shot.
- The linear forward model and compact parameter space make this approach suitable as a fast inner loop in data-assimilation or Bayesian frameworks that combine multiple diagnostics.

## Code availability from the authors
No public code repository accompanies the paper. We provide a self-contained reference implementation below.

## Reference code
See `reference_code.py`. It:
- defines a synthetic tokamak cross-section geometry with fan-shaped viewing chords (mimicking SXR/bolometer cameras);
- constructs the geometry matrix A via line-chord integration;
- generates a synthetic emissivity phantom (peaked Gaussian on flux surfaces);
- expands the emissivity in Zernike-like basis functions and solves the regularized inverse problem;
- reports reconstruction error and plots the original vs reconstructed emissivity map.

Run: `python reference_code.py` (NumPy, SciPy, Matplotlib required).
