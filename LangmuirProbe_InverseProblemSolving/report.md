# Robust Extraction of Electron Energy Probability Function via Neural Network-Based Smoothing

- Paper: June Young Kim, "Robust Extraction of Electron Energy Probability Function via Neural Network-Based Smoothing", arXiv:2503.23643 (submitted 31 Mar 2025).
- Link: https://arxiv.org/abs/2503.23643
- Keyword matches (>=2 required): **Plato/Langmuir Probe**, **Inverse Problem Solving**, (also touches **Plasma Sheath Dynamics** because nonlinear sheath effects on the probe I-V are the noise source being suppressed).

## Why this is in scope of the routine

The routine asks for "non-invasive plasma diagnostics based on inverse problems" and "indirect-sensor inference of plasma state". A Langmuir probe is a quasi-invasive but de-facto standard indirect sensor for low-temperature plasma: it measures an electrode current vs. bias, and the *plasma state* (electron energy probability function f(ε), and from it n_e and T_e) must be back-solved through the Druyvesteyn inversion d²I/dV² ∝ f(ε). That second-derivative inversion is the inverse problem this paper attacks with a learned smoother instead of Savitzky-Golay / AC modulation.

## Methods

- Forward / sensor model: an electrode is biased over V ∈ [V_floating, V_plasma+]. The probe collects electron current I(V). The Druyvesteyn formula gives
  f(ε) = (2 m_e / e² A) · √(2 e (V_p - V)/m_e) · d²I_e/dV² ,
  with ε = e (V_p - V). The inverse problem is: given a noisy, discretely sampled I(V), recover the smooth second derivative without distorting non-Maxwellian features (bi-Maxwellian, depleted tail, beam component).
- Classical baseline: Savitzky-Golay polynomial smoothing, or analog AC modulation (lock-in detection at 2ω). Both rely on a local-polynomial assumption that flattens narrow EEPF features.
- Proposed method: a feed-forward neural network is trained on synthetic Langmuir probe I(V) curves whose ground-truth EEPF spans Maxwellian, bi-Maxwellian, and Druyvesteyn-shaped distributions with added Gaussian, shot-noise, and sheath-instability perturbations. The network learns a non-local smoothing operator that maps the noisy I(V) to a denoised I(V) (or equivalently directly to d²I/dV²). EEPF is then recovered analytically.
- Validation: synthetic test cases with known EEPF (so the inversion error can be measured) and one experimental Langmuir probe dataset from a low-pressure ICP. Reported gain over SG: ~3-10× reduction in EEPF error at the low-energy peak, plus preservation of bi-Maxwellian shoulder features that SG over-smooths.

## Conclusion

A learned smoothing prior, trained on physically realistic synthetic Langmuir I-V data, is a drop-in replacement for the Savitzky-Golay filter in the Druyvesteyn EEPF inversion and is markedly more robust to (i) electronic noise and (ii) the nonlinear sheath response that breaks local-polynomial assumptions. Because the inversion itself is the analytic Druyvesteyn relation, this preserves physical interpretability — only the noise-removal step is learned — which is a clean template for any indirect-sensor inverse problem where the forward operator is well known but the measurement is noisy.

## Code

The paper does not publish a code repository. `reference_code.py` in this folder is a self-contained reimplementation:

1. Synthesizes Langmuir I-V curves from analytically defined Maxwellian + bi-Maxwellian EEPFs (forward Druyvesteyn).
2. Adds Gaussian noise to simulate the measurement chain.
3. Trains a small 1D CNN to denoise I(V).
4. Computes d²I/dV² via finite differences on the denoised output and recovers the EEPF.
5. Compares against a Savitzky-Golay baseline and prints RMSE on the recovered EEPF.

Run with `python reference_code.py` (requires numpy + torch). On CPU it takes ~30 s end-to-end.
