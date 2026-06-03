# A Deep Learning Approach to Describing the Plasma Sheath

- Paper: E. Webb, Yuzhi Li, C. J. McDevitt (Univ. of Florida, Nuclear Engineering Program), "A Deep Learning Approach to Describing the Plasma Sheath", arXiv:2604.22566 (Apr 2026).
- Link: https://arxiv.org/abs/2604.22566
- Keyword matches (>=2 required): **Plasma Sheath Dynamics**, **Surrogate Modeling**, **Multi-physics Modeling** (the paper trains a parametric PINN across a *hierarchy* of fluid sheath models of different physics fidelity).

## Why this is in scope of the routine

The sheath is the boundary layer between bulk plasma and any wall/electrode. Its potential drop and ion-energy distribution drive almost everything an indirect sensor sees (Langmuir probe I-V, V-I probe impedance, RF self-bias, sputter yield). Yet "the rich physics present in a plasma sheath has inhibited the development of a generally applicable description" (from the abstract). A parametric surrogate that returns sheath profiles in microseconds, trained without simulation data, is exactly the upstream block needed to (a) feed a real-time control loop or (b) act as the forward operator in an inverse-problem solver that ingests V-I / OES / probe data and infers bulk plasma state.

## Methods

- Governing equations (collisionless fluid sheath, simplest member of the hierarchy):
  - continuity: d(n_i u)/dx = 0
  - momentum: m_i n_i u du/dx = -e n_i dφ/dx
  - Boltzmann electrons: n_e = n_0 exp(eφ/kT_e)
  - Poisson: d²φ/dx² = -(e/ε_0)(n_i - n_e)
- Higher fidelity members add ion temperature, finite ionisation, collisions (charge exchange and elastic), and warm/non-Maxwellian electrons.
- PINN parameterisation: a multilayer perceptron N_θ(x; λ) where x is the normalised distance from the sheath edge and λ is a parameter vector encoding (M_B, T_e/T_i, collisionality, etc.). Outputs: ψ_θ = (n_i / n_0, u_i / c_s, eφ / kT_e).
- Loss = Σ over collocation points of the PDE residual (continuity, momentum, Poisson) + boundary loss at the sheath edge (Bohm condition u_i = c_s, φ = 0, dφ/dx = 0) + wall boundary (specified φ_wall or J_total = 0 for a floating wall). No simulation data is required to train.
- Parametric training: λ is sampled jointly with x; once converged, evaluating N_θ at a new λ is a forward pass — orders of magnitude faster than recomputing the ODE/PDE solution per parameter set.
- Validation: the parametric PINN is compared against a reference numerical solution (a shooting method for the ODE form of the same fluid sheath) across the hierarchy of physics models; agreement is shown to be uniformly close, while inference is sub-millisecond.

## Conclusion

A physics-informed neural network, trained purely from the governing fluid equations without simulation data, gives a *parametric* surrogate of the plasma sheath that interpolates across both control parameters (ion temperature, collisionality, wall bias) and across a hierarchy of physics models. Practically, this gives the analyst a single differentiable block that returns sheath profiles for any operating point — useful as the inner forward solver of an inverse-problem state estimator that reads V-I or probe data and recovers the bulk plasma state.

## Code

The paper does not release a code repository. `reference_code.py` is a self-contained PINN that solves the simplest member of the hierarchy (collisionless fluid sheath with Boltzmann electrons), demonstrates parametric training over the bulk-to-sheath Mach number, and plots residuals against a shooting-method reference. Run with `python reference_code.py` (numpy + torch).
