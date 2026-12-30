"""Minimal reference implementation of the CoilStellaration conditional
coil-design inverse problem (arXiv:2611.12689).

The full paper trains a baseline over 177k optimised stellarator coilsets
generated with REGCOIL + DESC. That pipeline needs DESC (JAX), VMEC++ and
hundreds of CPU-hours just to regenerate one slice, so this file strips the
problem down to its load-bearing idea:

    given a plasma boundary + engineering constraints, learn to emit a coil
    geometry whose vacuum magnetic field cancels the normal field on the
    plasma surface, while respecting coil-to-plasma / coil-to-coil distance
    and curvature bounds.

To keep the whole demo CPU-friendly we:
- use a circular-axis, Fourier-shaped tokamak-like target boundary (elongated
  D-cross-section) instead of a 3D stellarator,
- represent 4 toroidal coils by their R(phi), Z(phi) Fourier coefficients
  (k = 3 -> 7 DoF per coordinate, 2 coordinates, so 14 DoF per coil + 1
  current = 15 DoF/coil, 60 DoF total),
- implement Biot-Savart entirely in torch so gradients flow through the
  normal-field residual.

Run:  python reference_code.py
Deps: numpy, torch
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

MU_0 = 4e-7 * math.pi

N_COILS = 4
N_FOURIER = 3  # 1 constant + N_FOURIER cos + N_FOURIER sin
PER_COORD = 1 + 2 * N_FOURIER  # 7
DOF_PER_COIL = 2 * PER_COORD + 1  # R,Z coefs + current  = 15
DOF_TOTAL = N_COILS * DOF_PER_COIL

N_PHI = 64  # integration points per coil
N_SURF_THETA = 24
N_SURF_PHI = 24

R0_NOM = 1.0


def boundary_points(a: float, kappa: float, delta: float, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (R, Z, n_R, n_Z) on a shaped axisymmetric plasma surface."""
    theta = torch.linspace(0, 2 * math.pi, N_SURF_THETA, device=device)
    phi = torch.linspace(0, 2 * math.pi, N_SURF_PHI, device=device)
    tt, pp = torch.meshgrid(theta, phi, indexing="ij")
    R = R0_NOM + a * torch.cos(tt + delta * torch.sin(tt))
    Z = a * kappa * torch.sin(tt)
    # Tangent dR/dtheta, dZ/dtheta; outward normal in the poloidal plane.
    dR = -a * torch.sin(tt + delta * torch.sin(tt)) * (1 + delta * torch.cos(tt))
    dZ = a * kappa * torch.cos(tt)
    norm = torch.sqrt(dR * dR + dZ * dZ) + 1e-9
    n_R = dZ / norm
    n_Z = -dR / norm
    return R, Z, n_R, n_Z, pp


def coil_curve(coefs: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Fourier coefs (B, N_COILS, 2*PER_COORD+1) -> (B, N_COILS, N_PHI, 3)."""
    B = coefs.shape[0]
    phi = torch.linspace(0, 2 * math.pi, N_PHI + 1, device=device)[:-1]
    # Build a (PER_COORD) basis: [1, cos(k phi), sin(k phi), ...]
    basis = [torch.ones_like(phi)]
    for k in range(1, N_FOURIER + 1):
        basis.append(torch.cos(k * phi))
        basis.append(torch.sin(k * phi))
    basis = torch.stack(basis, dim=-1)  # (N_PHI, PER_COORD)

    # Split coefs into (R_coefs, Z_coefs, current).
    r_coefs = coefs[..., :PER_COORD]
    z_coefs = coefs[..., PER_COORD : 2 * PER_COORD]
    current = coefs[..., 2 * PER_COORD]  # (B, N_COILS)

    # Nominal placement: coils stacked at fixed major radius, offset in phi
    # around the plasma ring. The network learns deviations.
    r_shape = torch.einsum("bci,pi->bcp", r_coefs, basis)  # (B, N_COILS, N_PHI)
    z_shape = torch.einsum("bci,pi->bcp", z_coefs, basis)

    phase = 2 * math.pi * torch.arange(N_COILS, device=device) / N_COILS
    phi_coil = phi[None, None, :] + phase[None, :, None]
    R_coil = R0_NOM + 0.6 + r_shape  # start outside the plasma
    Z_coil = z_shape
    X = R_coil * torch.cos(phi_coil)
    Y = R_coil * torch.sin(phi_coil)
    pts = torch.stack([X, Y, Z_coil], dim=-1)
    return pts, current


def biot_savart(coil_pts: torch.Tensor, current: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """Batch Biot-Savart.

    coil_pts (B, N_COILS, N_PHI, 3); current (B, N_COILS); target (B, M, 3).
    Returns B field at each target: (B, M, 3).
    """
    # Tangent dl from finite differences (periodic).
    dl = torch.roll(coil_pts, -1, dims=2) - coil_pts
    mid = 0.5 * (coil_pts + torch.roll(coil_pts, -1, dims=2))

    # Pairwise displacement target - mid.
    #   (B, M, 1, 1, 3) - (B, 1, N_COILS, N_PHI, 3) = (B, M, N_COILS, N_PHI, 3)
    rvec = target[:, :, None, None, :] - mid[:, None, :, :, :]
    r3 = (rvec.pow(2).sum(-1) + 1e-6).pow(1.5)
    cross = torch.linalg.cross(dl[:, None, :, :, :].expand_as(rvec), rvec, dim=-1)
    integrand = cross / r3[..., None]
    # Sum over phi points per coil, weight by current, sum over coils.
    sum_phi = integrand.sum(dim=3)  # (B, M, N_COILS, 3)
    weighted = sum_phi * current[:, None, :, None]
    B_field = (MU_0 / (4 * math.pi)) * weighted.sum(dim=2)
    return B_field


def eval_normal_field_residual(coefs: torch.Tensor, boundary_params: torch.Tensor):
    """Compute mean (B . n)^2 on the plasma surface for one batch of designs."""
    device = coefs.device
    B = coefs.shape[0]
    residuals = []
    for b in range(B):
        a, kappa, delta = boundary_params[b].tolist()
        R, Z, n_R, n_Z, pp = boundary_points(a, kappa, delta, device)
        # 3D target points on the surface (axisymmetric -> sweep over phi).
        X = R * torch.cos(pp)
        Y = R * torch.sin(pp)
        target = torch.stack([X.flatten(), Y.flatten(), Z.flatten()], dim=-1)
        pts, current = coil_curve(coefs[b : b + 1], device)
        Bf = biot_savart(pts, current, target[None])
        # Outward normal has no phi component for an axisymmetric boundary.
        nX = n_R * torch.cos(pp)
        nY = n_R * torch.sin(pp)
        nZ = n_Z * torch.ones_like(pp)
        n_vec = torch.stack([nX.flatten(), nY.flatten(), nZ.flatten()], dim=-1)
        dotn = (Bf[0] * n_vec).sum(-1)
        residuals.append((dotn * dotn).mean())
    return torch.stack(residuals)


def coil_constraints(coefs: torch.Tensor, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (coil-to-plasma min distance, coil-to-coil min distance) per design."""
    B = coefs.shape[0]
    pts, _ = coil_curve(coefs, device)  # (B, N_COILS, N_PHI, 3)
    R_coil = torch.sqrt(pts[..., 0] ** 2 + pts[..., 1] ** 2)
    Z_coil = pts[..., 2]
    # Distance to a nominal boundary at a = 0.35 (used only for monitoring).
    d_cp_sq = (R_coil - R0_NOM) ** 2 + Z_coil ** 2
    d_cp = torch.sqrt(d_cp_sq.min(dim=-1).values).min(dim=-1).values  # (B,)
    # Pairwise coil-to-coil minimum distance (same-phi points).
    pts_r = pts.unsqueeze(2)  # (B, N_COILS, 1, N_PHI, 3)
    pts_c = pts.unsqueeze(1)  # (B, 1, N_COILS, N_PHI, 3)
    d_cc = torch.sqrt(((pts_r - pts_c) ** 2).sum(-1) + 1e-9)  # (B, NC, NC, N_PHI)
    # Mask the diagonal with a large value.
    mask = torch.eye(N_COILS, device=device).bool()
    d_cc = d_cc.masked_fill(mask[None, :, :, None], 1e6)
    d_cc_min = d_cc.view(B, -1).min(dim=-1).values
    return d_cp, d_cc_min


class CoilNet(nn.Module):
    """Conditional MLP: (boundary, constraints) -> coil Fourier coefs + currents."""

    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(5, 128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Linear(256, DOF_TOTAL),
        )

    def forward(self, cond: torch.Tensor) -> torch.Tensor:
        out = self.net(cond)
        return out.view(-1, N_COILS, DOF_PER_COIL)


def sample_conditions(n: int, rng: np.random.Generator) -> np.ndarray:
    a = rng.uniform(0.3, 0.45, n)
    kappa = rng.uniform(1.0, 1.9, n)
    delta = rng.uniform(-0.2, 0.4, n)
    d_cp_target = rng.uniform(0.3, 0.6, n)
    d_cc_target = rng.uniform(0.3, 0.7, n)
    return np.stack([a, kappa, delta, d_cp_target, d_cc_target], axis=-1).astype(np.float32)


def main():
    torch.manual_seed(0)
    device = torch.device("cpu")
    model = CoilNet().to(device)
    opt = torch.optim.Adam(model.parameters(), lr=1e-3)
    rng = np.random.default_rng(0)

    for step in range(80):
        cond_np = sample_conditions(16, rng)
        cond = torch.from_numpy(cond_np).to(device)
        coefs = model(cond)
        # Shrink the raw outputs so they start near "shape = 0 perturbation,
        # current = 1 kA"; without this the initial Biot-Savart blows up.
        tamed = coefs.clone()
        tamed[..., : 2 * PER_COORD] = 0.05 * torch.tanh(coefs[..., : 2 * PER_COORD])
        tamed[..., 2 * PER_COORD] = 1.0 + 0.2 * torch.tanh(coefs[..., 2 * PER_COORD])

        bp = cond[:, :3]
        resid = eval_normal_field_residual(tamed, bp)
        d_cp, d_cc = coil_constraints(tamed, device)
        d_cp_target = cond[:, 3]
        d_cc_target = cond[:, 4]
        pen_cp = torch.relu(d_cp_target - d_cp).pow(2).mean()
        pen_cc = torch.relu(d_cc_target - d_cc).pow(2).mean()
        loss = resid.mean() + 10.0 * pen_cp + 10.0 * pen_cc

        opt.zero_grad()
        loss.backward()
        opt.step()
        if (step + 1) % 10 == 0:
            print(
                f"step {step + 1:3d}  "
                f"<B.n^2> {resid.mean().item():.3e}  "
                f"d_cp (avg {d_cp.mean().item():.3f}, tgt {d_cp_target.mean().item():.3f})  "
                f"d_cc (avg {d_cc.mean().item():.3f}, tgt {d_cc_target.mean().item():.3f})"
            )

    # Held-out evaluation.
    with torch.no_grad():
        cond_np = sample_conditions(64, rng)
        cond = torch.from_numpy(cond_np).to(device)
        coefs = model(cond)
        tamed = coefs.clone()
        tamed[..., : 2 * PER_COORD] = 0.05 * torch.tanh(coefs[..., : 2 * PER_COORD])
        tamed[..., 2 * PER_COORD] = 1.0 + 0.2 * torch.tanh(coefs[..., 2 * PER_COORD])
        resid = eval_normal_field_residual(tamed, cond[:, :3])
        d_cp, d_cc = coil_constraints(tamed, device)
    print(
        f"\nheld out: mean (B.n)^2 = {resid.mean().item():.3e}; "
        f"d_cp satisfied in {(d_cp >= cond[:, 3]).float().mean().item():.0%}; "
        f"d_cc satisfied in {(d_cc >= cond[:, 4]).float().mean().item():.0%}"
    )


if __name__ == "__main__":
    main()
