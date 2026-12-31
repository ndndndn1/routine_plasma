# CARONTE: a Physics-Informed Extreme Learning Machine-Based Algorithm for Plasma Boundary Reconstruction

- Keyword combination used for this folder: `Magnetic Equilibrium Reconstruction` + `Free-boundary Equilibrium` (+ `Equilibrium Fitting`, `Magnetic Flux Function`)
- Routine date: 2026-05-27 (paper published 2025-12-18, within 2-year window)

## Paper
- Title: CARONTE: a Physics-Informed Extreme Learning Machine-Based Algorithm for Plasma Boundary Reconstruction in Magnetically Confined Fusion Devices
- Authors: A. Gianfico, F. Ferraro, F. Lunardon, A. Rigoni, G. Marchiori, L. Pigatto, M. Bonotto
- Preprint (arXiv): https://arxiv.org/abs/2512.16689
- Published: December 18, 2025

## Keyword match (>=2 required)
1. Magnetic Equilibrium Reconstruction — The paper directly addresses real-time reconstruction of the plasma boundary (last closed flux surface) in tokamaks from magnetic sensor measurements, the core task of magnetic equilibrium reconstruction.
2. Free-boundary Equilibrium — CARONTE solves the homogeneous Grad-Shafranov equation (the free-boundary equilibrium problem) in the vacuum region outside the plasma, using sensor data as boundary conditions to identify the separatrix.
3. Equilibrium Fitting — The algorithm performs equilibrium inversion by fitting network parameters to magnetic measurements in real time, dynamically adapting to evolving plasma equilibrium without pre-computed databases.
4. Magnetic Flux Function — The output of the algorithm is the poloidal magnetic flux function psi(R,Z), from which the plasma boundary (LCFS / separatrix) and X-point locations are extracted.

## Methods (summary)
- Architecture: A single Extreme Learning Machine (ELM) neural network. Input-layer weights are fixed randomly; only the output-layer weights are solved analytically via pseudoinverse (Moore-Penrose), making "training" instantaneous (no iterative backpropagation).
- Physics constraint: The network is constrained to satisfy the homogeneous Grad-Shafranov equation nabla*psi = 0 in the vacuum region. This is enforced by evaluating the PDE residual at a set of collocation points and including it in the linear system alongside the magnetic measurements.
- Input data: Magnetic diagnostic signals — poloidal field probes and flux loops positioned around the tokamak vessel — plus coil currents for the known vacuum field contribution.
- Procedure at each time step: (1) subtract the vacuum field (known from coil currents and Green's functions) from the measurements to isolate the plasma contribution; (2) solve the ELM linear system that enforces the Grad-Shafranov equation and matches the sensor data; (3) evaluate psi on the (R,Z) grid; (4) locate the separatrix and X-point(s) via contour extraction.
- No offline training dataset is required — the method adapts to each time slice independently, which enables generalization across different plasma shapes and devices without retuning.
- Benchmarks: Tested on JET equilibria (conventional tokamak) and RFX-mod2 (reversed-field pinch), outperforming the legacy boundary-reconstruction algorithm (XLOC) used at JET for decades, with improved generalization of the poloidal flux function.

## Conclusions (as stated by the authors)
- CARONTE reconstructs the plasma boundary with accuracy comparable to or better than the established XLOC algorithm at JET, while also generalizing to RFX-mod2 configurations without algorithm retuning.
- The physics-informed ELM approach avoids iterative optimization, yielding computation times compatible with real-time plasma control (sub-millisecond per time step on standard hardware).
- Because no pre-computed equilibrium database is needed, the method is inherently adaptable to new devices and novel plasma configurations (e.g. negative triangularity, advanced divertors).
- The poloidal flux reconstruction in the vacuum region is more physically consistent than polynomial-based methods, thanks to the Grad-Shafranov PDE constraint.

## Code availability from the authors
No public code repository is linked with the preprint. We provide a self-contained reference implementation below.

## Reference code
See `reference_code.py`. It:
- defines a simplified 2D Grad-Shafranov-like PDE problem on an annular domain (vacuum region around a tokamak cross-section);
- implements a Physics-Informed Extreme Learning Machine that solves the homogeneous PDE with sensor boundary conditions in a single linear solve;
- generates synthetic magnetic probe signals from a known analytic psi, then reconstructs psi and extracts the LCFS;
- reports reconstruction error and plots the reconstructed flux map vs ground truth.

Run: `python reference_code.py` (NumPy, SciPy, Matplotlib required).
