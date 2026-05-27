# Data-Driven Surrogate Model for Etch Rate Profiles Using Sensor Data from a Reactive Ion Etcher

- Keyword combination used for this folder: `Surrogate Modeling` + `Spatially Resolved Mapping` (+ `Virtual Metrology`, `Plasma Uniformity Profiling`)
- Routine date: 2026-05-27 (paper published 2024-09-19, within 2-year window)

## Paper
- Title: Data-driven surrogate model for etch rate profiles using sensor data from a reactive ion etcher
- Authors: Abhijit Pranav Pamarty, Robert Neuweiler, Le Quyen Do, Keaton Johnson, James J. Sanchez, Dinesh Koli
- Preprint (arXiv): https://arxiv.org/abs/2409.12925
- Published: September 19, 2024

## Keyword match (>=2 required)
1. Surrogate Modeling — The paper builds a data-driven surrogate that replaces expensive wafer metrology with a fast predictive model mapping tool sensor readings to wafer-level etch rate profiles.
2. Spatially Resolved Mapping — The model predicts the full 2D etch rate spatial profile across the wafer (not just a single average value), capturing center-to-edge uniformity variations.
3. Virtual Metrology — This is a virtual metrology system: it infers post-process wafer quality (etch rate at every measurement site) from in-situ tool sensor data, eliminating the need for physical metrology on every wafer.
4. Plasma Uniformity Profiling — The etch rate profile directly characterizes plasma uniformity; the surrogate captures how process parameters and plasma conditions produce spatially non-uniform etch rates.

## Methods (summary)
- Tool: A capacitively-coupled plasma (CCP) reactive ion etcher in a production 300 mm fabrication facility.
- Sensor data: Multiple real-time sensor channels from the tool (RF power, pressure, gas flows, impedance-related signals, etc.) recorded during each etch step.
- Metrology data: Post-etch film thickness measurements at multiple sites across each wafer, converted to etch rates. These form the ground-truth spatial profiles.
- Autoencoder for profile compression: An autoencoder neural network is trained on the wafer etch rate profiles. The encoder maps each wafer's multi-site etch rate vector into a compact latent-space representation (a few latent variables). The decoder reconstructs the full profile from the latent vector. This learns the dominant spatial modes of etch rate variation.
- Sensor-to-latent mapping via RBF interpolation: Multiquadric radial basis function (RBF) interpolation maps from the tool sensor features to each latent variable. Given a new wafer's sensor data, the RBF model predicts the latent vector, which the decoder then expands into the full etch rate profile.
- Hybrid architecture: The combination of autoencoder (nonlinear dimensionality reduction) and RBF interpolation (smooth function approximation) avoids end-to-end black-box training, making the model interpretable and robust with limited training data.
- Evaluation: Accuracy assessed via interpolation (within the training distribution) and extrapolation (new process conditions); errors analyzed site-by-site across the wafer.

## Conclusions (as stated by the authors)
- The hybrid autoencoder-RBF model accurately predicts full wafer etch rate profiles from tool sensor data, achieving low interpolation errors across the wafer.
- The autoencoder latent space captures the dominant spatial modes of etch rate variation, providing physical insight into the main uniformity patterns.
- RBF interpolation provides a smooth, well-conditioned mapping from sensor space to latent space, avoiding overfitting with small datasets — a critical advantage in production settings where labeled metrology data is expensive.
- Extrapolation performance degrades gracefully, and the latent-space decomposition makes it easy to identify which uniformity mode is poorly predicted outside the training range.
- The method is applicable to other plasma tools and process steps where spatially resolved virtual metrology is desired.

## Code availability from the authors
No public code repository is linked with the preprint. We provide a self-contained reference implementation below.

## Reference code
See `reference_code.py`. It:
- generates synthetic wafer etch rate profiles with center-to-edge and tilt-mode spatial variations driven by process parameters;
- trains an autoencoder to learn a compact latent representation of the profiles;
- builds an RBF interpolation model mapping sensor features to latent variables;
- predicts etch rate profiles for held-out wafers and reports site-by-site errors;
- plots ground-truth vs predicted profiles as wafer maps.

Run: `python reference_code.py` (NumPy, PyTorch, SciPy, Matplotlib required).
