"""
Reference implementation of the core idea of
  Webb, Li & McDevitt (2026), "A Deep Learning Approach to Describing
  the Plasma Sheath", arXiv:2604.22566.

We train a *parametric* physics-informed neural network (PINN) for the
collisionless fluid sheath with Boltzmann electrons.  Normalised system:

    n_i u  = M           # continuity (mass flux conserved across sheath)
    1/2 u^2 - 1/2 M^2 = -phi              # energy from momentum eq
    n_e = exp(phi)                        # Boltzmann electrons
    d^2 phi / dxi^2 = n_e - n_i           # Poisson, lambda_D = 1

where
    xi   = x / lambda_D
    phi  = e phi / kT_e
    u    = u_i / c_s,    c_s = sqrt(kT_e / m_i)
    n    = n / n_0
and M = u_i(0) / c_s >= 1 is the parameter (Bohm Mach number) the
network is conditioned on.  Boundary at xi=0: phi=0, u=M, n=1.
Boundary at xi=L: phi=phi_w (sweep parameter together with M).

Once trained, evaluating phi, u, n at any xi for any (M, phi_w) is a
single forward pass -- orders of magnitude faster than re-solving the
ODE per parameter set.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


# ----------------------------- PINN ----------------------------------- #
class SheathPINN(nn.Module):
    """N_theta(xi, M, phi_w) -> (phi, u, n_i)."""

    def __init__(self, hidden: int = 64):
        super().__init__()
        act = nn.Tanh
        self.net = nn.Sequential(
            nn.Linear(3, hidden), act(),
            nn.Linear(hidden, hidden), act(),
            nn.Linear(hidden, hidden), act(),
            nn.Linear(hidden, hidden), act(),
            nn.Linear(hidden, 3),
        )

    def forward(self, xi, M, phi_w):
        z = torch.stack([xi, M, phi_w], dim=-1)
        out = self.net(z)
        # parameterise to enforce boundary conditions at xi = 0 and the right sign:
        #   phi(0) = 0    -> phi = -xi * (...)
        #   u(0)   = M    -> u   = M + xi * (...)
        #   n(0)   = 1    -> n   = exp(-xi * (...)) > 0  (positivity)
        phi = -xi * out[..., 0]
        u   = M + xi * out[..., 1]
        n   = torch.exp(-xi * out[..., 2].abs() * 0.0 + out[..., 2] * 0.0)  # placeholder
        # Replace n with continuity-enforced form n = M / u (avoid singularities):
        n = M / (u.abs() + 1e-6)
        return phi, u, n


# --------------------------- physics losses --------------------------- #
def pde_residual(model, xi, M, phi_w):
    xi = xi.requires_grad_(True)
    phi, u, n_i = model(xi, M, phi_w)

    dphi = torch.autograd.grad(
        phi.sum(), xi, create_graph=True, retain_graph=True
    )[0]
    d2phi = torch.autograd.grad(
        dphi.sum(), xi, create_graph=True, retain_graph=True
    )[0]
    n_e = torch.exp(phi.clamp(min=-50.0, max=2.0))

    # Poisson (normalised, lambda_D = 1)
    R_poisson = d2phi - (n_e - n_i)

    # Momentum (Bernoulli form): 1/2 (u^2 - M^2) = -phi
    R_momentum = 0.5 * (u ** 2 - M ** 2) + phi
    return R_poisson, R_momentum


def boundary_loss(model, M, phi_w, L):
    zero = torch.zeros_like(M)
    phi0, u0, n0 = model(zero, M, phi_w)
    phiL, uL, nL = model(L * torch.ones_like(M), M, phi_w)
    # phi(0) = 0,   u(0) = M,   n(0) = 1   (already encoded; keep mild penalty for stability)
    bc0 = phi0 ** 2 + (u0 - M) ** 2 + (n0 - 1.0) ** 2
    # phi(L) = phi_w
    bcL = (phiL - phi_w) ** 2
    return (bc0 + bcL).mean()


# ------------------- reference shooting-method solver ----------------- #
def shoot(M: float, phi_w: float, L: float = 12.0, N: int = 2000):
    """Solve the 2nd-order ODE
        phi'' = exp(phi) - M / sqrt(M^2 - 2 phi)
    by RK4 from xi=0 with phi=0, phi'=eps until xi=L; uses bisection over
    the initial slope so that phi(L) = phi_w.
    """
    def rhs(_, y):
        phi, dphi = y
        arg = M ** 2 - 2.0 * phi
        if arg <= 1e-12:
            n_i = 1e12
        else:
            n_i = M / math.sqrt(arg)
        return np.array([dphi, math.exp(phi) - n_i])

    def integrate(slope0):
        h = L / N
        y = np.array([0.0, slope0])
        xs = np.linspace(0.0, L, N + 1)
        phis = np.empty(N + 1)
        phis[0] = 0.0
        for i in range(N):
            k1 = rhs(xs[i], y)
            k2 = rhs(xs[i] + h / 2, y + h / 2 * k1)
            k3 = rhs(xs[i] + h / 2, y + h / 2 * k2)
            k4 = rhs(xs[i] + h, y + h * k3)
            y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
            phis[i + 1] = y[0]
        return xs, phis, y[0]

    # bisection on initial slope (negative, since phi decreases towards wall)
    lo, hi = -2.0, -1e-4
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        _, _, phiL = integrate(mid)
        if phiL > phi_w:
            hi = mid
        else:
            lo = mid
    xs, phis, _ = integrate(0.5 * (lo + hi))
    return xs, phis


# ------------------------------ driver -------------------------------- #
def main():
    torch.manual_seed(0)
    np.random.seed(0)

    L = 8.0
    model = SheathPINN(hidden=64)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3)

    n_col = 256
    n_par = 32
    M_min, M_max = 1.0, 1.6
    phiw_min, phiw_max = -6.0, -2.0

    print("Training parametric PINN sheath surrogate ...")
    for ep in range(2500):
        xi = torch.rand(n_col, n_par) * L
        M = M_min + (M_max - M_min) * torch.rand(1, n_par).expand(n_col, -1)
        phi_w = phiw_min + (phiw_max - phiw_min) * torch.rand(1, n_par).expand(n_col, -1)

        Rp, Rm = pde_residual(model, xi, M, phi_w)
        L_pde = (Rp ** 2).mean() + (Rm ** 2).mean()
        L_bc  = boundary_loss(
            model,
            M[:1].clone().requires_grad_(False),
            phi_w[:1].clone().requires_grad_(False),
            L,
        )
        loss = L_pde + 10.0 * L_bc
        opt.zero_grad()
        loss.backward()
        opt.step()

        if (ep + 1) % 500 == 0:
            print(f"  epoch {ep + 1:4d}  loss = {loss.item():.4e}   "
                  f"  pde = {L_pde.item():.4e}   bc = {L_bc.item():.4e}")

    model.eval()

    print("\nEvaluating against shooting-method reference:")
    for M_val, phiw_val in [(1.0, -3.0), (1.2, -4.5), (1.4, -5.5)]:
        with torch.no_grad():
            xi_eval = torch.linspace(0, L, 200)
            M_t = torch.full_like(xi_eval, M_val)
            pw_t = torch.full_like(xi_eval, phiw_val)
            phi_nn, u_nn, n_nn = model(xi_eval, M_t, pw_t)

        xs_ref, phi_ref = shoot(M_val, phiw_val, L)
        phi_ref_on_eval = np.interp(xi_eval.numpy(), xs_ref, phi_ref)
        err = float(np.sqrt(np.mean((phi_nn.numpy() - phi_ref_on_eval) ** 2)))
        print(f"  M={M_val:.2f}, phi_w={phiw_val:+.2f}   "
              f"PINN phi(L) = {phi_nn[-1].item():+.3f}   "
              f"ref phi(L) = {phi_ref_on_eval[-1]:+.3f}   "
              f"RMSE(phi) over xi = {err:.3e}")


if __name__ == "__main__":
    main()
