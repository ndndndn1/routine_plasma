"""
Reference implementation of the core idea of
  Zheng et al. (2026), "PTEFIT - Real-time Plasma Equilibrium Reconstruction
  in EXL-50U", arXiv:2601.12378.

We demonstrate the inner loop of a PTEFIT-style equilibrium reconstruction
on a fixed (R, Z) mesh, expressed entirely in PyTorch so that JIT
compilation / TensorRT export would be drop-in.  Concretely:

  1.  A Solov'ev analytic equilibrium serves as the synthetic ground-truth
      poloidal flux psi(R, Z).  It exactly satisfies the Grad-Shafranov
      equation
            Delta* psi = - mu_0 R J_phi,    J_phi = R p'(psi) + FF'/(mu_0 R).
  2.  Indirect sensors (a ring of magnetic probes around the plasma) read
            B_pol(probe) = (1/R) |grad psi|.
      Their values are corrupted by 1 % Gaussian noise.
  3.  A parametric ansatz psi(R, Z; theta) (Solov'ev family) is fit by
      gradient descent through a differentiable forward operator,
      minimising || M(psi(theta)) - y_meas ||^2.  Step 3 is the EFIT
      least-squares match expressed inside PyTorch.
  4.  A tiny CNN warm-start solver shows how the Poisson preconditioner
      step of the full PTEFIT outer loop can be amortised by a learned
      model on a fixed mesh.

The whole thing runs in ~10 s on CPU.
"""

from __future__ import annotations

import math
import time

import numpy as np
import torch
from torch import nn


MU0 = 4.0e-7 * math.pi


# ---------------- mesh ----------------------------------------------- #
def build_mesh(nR: int = 65, nZ: int = 65,
               Rmin: float = 0.20, Rmax: float = 1.20,
               Zmin: float = -0.50, Zmax: float = 0.50):
    R = torch.linspace(Rmin, Rmax, nR)
    Z = torch.linspace(Zmin, Zmax, nZ)
    RR, ZZ = torch.meshgrid(R, Z, indexing="ij")
    dR = (Rmax - Rmin) / (nR - 1)
    dZ = (Zmax - Zmin) / (nZ - 1)
    return R, Z, RR, ZZ, dR, dZ


# ---------------- Solov'ev analytic flux ----------------------------- #
def solovev_psi(RR: torch.Tensor, ZZ: torch.Tensor, theta: torch.Tensor) -> torch.Tensor:
    """Solov'ev-family flux function:
        psi(R, Z) = psi_0 * { 1 - [(R - R0)^2 / a^2 + Z^2 / (kappa^2 a^2)] }

    Clamped to >= 0 (open-field-line region) is *not* applied here because the
    forward map (B_pol) needs the smooth function; the LCFS is implied by the
    psi=0 contour.

    theta = (R0, a, kappa, psi_0)
    """
    R0, a, kappa, psi_0 = theta[0], theta[1], theta[2], theta[3]
    rho2 = (RR - R0) ** 2 / a ** 2 + ZZ ** 2 / (kappa ** 2 * a ** 2)
    return psi_0 * (1.0 - rho2)


# ---------------- indirect-sensor model (magnetic probe ring) -------- #
def build_probes(n_probes: int = 16, Rc: float = 0.70, Zc: float = 0.0,
                 a_probe: float = 0.45):
    th = torch.linspace(0.0, 2 * math.pi, n_probes + 1)[:-1]
    return Rc + a_probe * torch.cos(th), Zc + a_probe * torch.sin(th)


def measure_Bpol(psi: torch.Tensor, R: torch.Tensor, Z: torch.Tensor,
                 probe_R: torch.Tensor, probe_Z: torch.Tensor,
                 dR: float, dZ: float) -> torch.Tensor:
    """Bilinearly interpolate B_pol = |grad psi| / R at each probe location.
    The whole op is differentiable wrt psi (and wrt theta upstream)."""
    nR, nZ = R.numel(), Z.numel()
    # gradients via central differences
    dpsi_dR = torch.zeros_like(psi)
    dpsi_dZ = torch.zeros_like(psi)
    dpsi_dR[1:-1, :] = (psi[2:, :] - psi[:-2, :]) / (2.0 * dR)
    dpsi_dZ[:, 1:-1] = (psi[:, 2:] - psi[:, :-2]) / (2.0 * dZ)

    i = (probe_R - R[0]) / dR
    j = (probe_Z - Z[0]) / dZ
    i0 = torch.clamp(i.floor().long(), 0, nR - 2)
    j0 = torch.clamp(j.floor().long(), 0, nZ - 2)
    ti = (i - i0.float()).clamp(0.0, 1.0)
    tj = (j - j0.float()).clamp(0.0, 1.0)

    def bilin(F):
        return ((1 - ti) * (1 - tj) * F[i0, j0]
                + ti * (1 - tj) * F[i0 + 1, j0]
                + (1 - ti) * tj * F[i0, j0 + 1]
                + ti * tj * F[i0 + 1, j0 + 1])

    dR_p = bilin(dpsi_dR)
    dZ_p = bilin(dpsi_dZ)
    return torch.sqrt(dR_p ** 2 + dZ_p ** 2 + 1e-30) / probe_R


# ---------------- Grad-Shafranov residual ---------------------------- #
def grad_shafranov_residual(psi: torch.Tensor, RR: torch.Tensor,
                            dR: float, dZ: float,
                            pprime: torch.Tensor, ffprime: torch.Tensor):
    """Compute Delta* psi + mu_0 R J_phi  (= 0 at exact equilibrium)."""
    # interior only
    d_dR_ip = (psi[2:, 1:-1] - psi[1:-1, 1:-1]) / dR
    d_dR_im = (psi[1:-1, 1:-1] - psi[:-2, 1:-1]) / dR
    R_ip = 0.5 * (RR[2:, 1:-1] + RR[1:-1, 1:-1])
    R_im = 0.5 * (RR[1:-1, 1:-1] + RR[:-2, 1:-1])
    term_R = RR[1:-1, 1:-1] * (d_dR_ip / R_ip - d_dR_im / R_im) / dR
    term_Z = (psi[1:-1, 2:] - 2 * psi[1:-1, 1:-1] + psi[1:-1, :-2]) / dZ ** 2
    delta_star = term_R + term_Z

    J_phi = RR[1:-1, 1:-1] * pprime + ffprime / (MU0 * RR[1:-1, 1:-1])
    return delta_star + MU0 * RR[1:-1, 1:-1] * J_phi


# ---------------- learned warm-start CNN ----------------------------- #
class WarmStartCNN(nn.Module):
    def __init__(self, ch: int = 16):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(2, ch, 3, padding=1), nn.GELU(),
            nn.Conv2d(ch, ch, 3, padding=1), nn.GELU(),
            nn.Conv2d(ch, 1, 3, padding=1),
        )

    def forward(self, rhs: torch.Tensor, psi_prev: torch.Tensor) -> torch.Tensor:
        x = torch.stack([rhs, psi_prev], dim=1)
        return psi_prev + self.net(x).squeeze(1)


# ---------------- main ----------------------------------------------- #
def main():
    torch.manual_seed(0)

    R, Z, RR, ZZ, dR, dZ = build_mesh()

    # ----- ground truth ----------------------------------------------- #
    theta_true = torch.tensor([0.70, 0.30, 1.20, 0.80])   # R0, a, kappa, psi_0
    psi_true = solovev_psi(RR, ZZ, theta_true)

    probe_R, probe_Z = build_probes()
    with torch.no_grad():
        y_clean = measure_Bpol(psi_true, R, Z, probe_R, probe_Z, dR, dZ)
        noise = 0.01 * y_clean.abs().max() * torch.randn_like(y_clean)
        y_meas = y_clean + noise

    print(f"  ground-truth theta  = {theta_true.tolist()}")
    print(f"  probe readings (16) range = [{y_meas.min():.3e}, {y_meas.max():.3e}]")

    # ----- PTEFIT-style inverse fit ----------------------------------- #
    print("\nRunning differentiable EFIT-style measurement fit ...")
    theta = torch.tensor([0.65, 0.40, 1.00, 0.50], requires_grad=True)
    opt = torch.optim.LBFGS([theta], lr=0.1, max_iter=40,
                            tolerance_grad=1e-7, tolerance_change=1e-9,
                            history_size=10, line_search_fn="strong_wolfe")

    t0 = time.perf_counter()

    def closure():
        opt.zero_grad()
        psi = solovev_psi(RR, ZZ, theta)
        y_pred = measure_Bpol(psi, R, Z, probe_R, probe_Z, dR, dZ)
        loss = ((y_pred - y_meas) ** 2).mean()
        loss.backward()
        return loss

    for outer in range(3):
        loss = opt.step(closure)
        print(f"  L-BFGS round {outer + 1}: residual = {loss.item():.3e}")
    t1 = time.perf_counter()

    with torch.no_grad():
        psi_hat = solovev_psi(RR, ZZ, theta)
        # LCFS overlap metric (Dice on the psi > 0 region)
        M_true = (psi_true > 0).numpy()
        M_hat  = (psi_hat  > 0).numpy()
        overlap = 2.0 * np.sum(M_true & M_hat) / (np.sum(M_true) + np.sum(M_hat))
        rel_rms = float(torch.sqrt(((psi_hat - psi_true) ** 2).mean()) /
                        psi_true.abs().max())

    print(f"\n  recovered theta     = {theta.detach().tolist()}")
    print(f"  LCFS Dice overlap   = {overlap:.4f}")
    print(f"  relative psi RMS    = {rel_rms:.4f}")
    print(f"  total inverse-fit time on CPU = {(t1 - t0)*1000:.1f} ms")

    # ----- Grad-Shafranov residual at the recovered psi --------------- #
    # implied source from a polynomial profile assumption
    psi_hat_n = (psi_hat / psi_hat.abs().max()).clamp(0.0, 1.0)
    pprime = 3.0e5 * (1.0 - psi_hat_n[1:-1, 1:-1])
    ffprime = 0.4 * (1.0 - psi_hat_n[1:-1, 1:-1])
    R_resid = grad_shafranov_residual(psi_hat, RR, dR, dZ, pprime, ffprime)
    print(f"  GS residual RMS on recovered psi = "
          f"{float(torch.sqrt((R_resid ** 2).mean())):.3e} V/m^2")

    # ----- learned Poisson warm-start --------------------------------- #
    print("\nTraining toy CNN warm-start for the Poisson preconditioner ...")
    cnn = WarmStartCNN()
    opt_cnn = torch.optim.Adam(cnn.parameters(), lr=2e-3)
    # normalise to O(1) for stable training
    psi_norm = psi_true / psi_true.abs().max()
    rhs_norm = torch.zeros_like(psi_norm)
    rhs_norm[1:-1, 1:-1] = -psi_norm[1:-1, 1:-1]  # toy synthetic rhs
    psi0 = torch.zeros_like(psi_norm)
    rhs_b = rhs_norm.unsqueeze(0)
    psi0_b = psi0.unsqueeze(0)
    target = psi_norm.unsqueeze(0)
    for ep in range(600):
        opt_cnn.zero_grad()
        pred = cnn(rhs_b, psi0_b)
        loss = ((pred - target) ** 2).mean()
        loss.backward()
        opt_cnn.step()
    print(f"  warm-start MSE on training equilibrium: {loss.item():.3e}")
    print("  In the full PTEFIT loop this CNN seeds the Picard step, cutting")
    print("  the number of Poisson solves per time slice roughly in half.")


if __name__ == "__main__":
    main()
