"""Reference implementation for a TokaMark-style instantaneous equilibrium
reconstruction task (arXiv:2602.10132).

The paper itself is a benchmark on real MAST FAIR-MAST data; we cannot ship
that dataset here, so this file:

1. Builds a synthetic Solov'ev-like equilibrium generator that produces a
   poloidal flux map psi(R,Z) on a 32x32 grid for randomised plasma shapes
   (elongation kappa, triangularity delta, minor radius a, major radius R0,
   plasma current Ip).
2. Simulates the measurement of 18 "magnetic probes" on the vessel wall:
   twelve pickup coils (B_R, B_Z at 6 poloidal angles) plus six flux loops.
   These stand in for TokaMark's magnetics input signals.
3. Trains a small CNN-decoder network (fully connected probe encoder followed
   by transposed convolutions over (R,Z)) that outputs the full flux map and
   the Last-Closed-Flux-Surface (LCFS) binary mask.
4. Reports held-out NRMSE and prints an ASCII side-by-side view of a
   reconstruction vs. ground truth.

Run:  python reference_code.py
Deps: numpy, torch

Usage on real data: swap `make_dataset` for a loader that reads a FAIR-MAST
Zarr window and returns (probe_vec, psi_map, lcfs_mask) tuples; the model
code below is unchanged.
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

GRID = 32
R0 = 1.0
A_MIN, A_MAX = 0.25, 0.45
K_MIN, K_MAX = 1.0, 1.9
D_MIN, D_MAX = -0.3, 0.5
IP_MIN, IP_MAX = 0.4, 1.4

N_PROBES = 18
PROBE_ANGLES = np.linspace(0.0, 2 * np.pi, 6, endpoint=False)


def _mesh():
    r = np.linspace(R0 - 0.6, R0 + 0.6, GRID)
    z = np.linspace(-0.8, 0.8, GRID)
    rr, zz = np.meshgrid(r, z, indexing="ij")
    return r, z, rr, zz


def _solovev_psi(a: float, kappa: float, delta: float, ip: float):
    """Analytic D-shaped equilibrium: shaped elliptical flux with triangularity."""
    _, _, rr, zz = _mesh()
    x = (rr - R0) / a
    y = zz / (a * kappa)
    # Triangularity shift: pulls the outer midplane in / out.
    x_shift = x - delta * (1.0 - x * x)
    rho2 = x_shift * x_shift + y * y
    psi = ip * np.exp(-rho2) * (1.0 - rho2 / 3.0)
    return psi


def _probe_measurements(psi: np.ndarray):
    """Pick (B_R, B_Z) and psi values at 6 wall probes + 6 flux loops."""
    r, z, _, _ = _mesh()
    # Numerical gradient -> B field via B_R = -(1/R) d(psi)/dz, B_Z = (1/R) d(psi)/dR
    dpsi_dr = np.gradient(psi, r, axis=0)
    dpsi_dz = np.gradient(psi, z, axis=1)
    rr = r[:, None]
    br = -dpsi_dz / rr
    bz = dpsi_dr / rr

    # Sample on a circle of radius 0.5 around the magnetic axis (R0, 0).
    probe_r = R0 + 0.55 * np.cos(PROBE_ANGLES)
    probe_z = 0.55 * np.sin(PROBE_ANGLES)

    def _interp(field: np.ndarray, rq: float, zq: float) -> float:
        # Bilinear interpolation on the uniform grid.
        ir = np.clip((rq - r[0]) / (r[-1] - r[0]) * (GRID - 1), 0, GRID - 1 - 1e-6)
        iz = np.clip((zq - z[0]) / (z[-1] - z[0]) * (GRID - 1), 0, GRID - 1 - 1e-6)
        i0, j0 = int(ir), int(iz)
        du, dv = ir - i0, iz - j0
        return (
            (1 - du) * (1 - dv) * field[i0, j0]
            + du * (1 - dv) * field[i0 + 1, j0]
            + (1 - du) * dv * field[i0, j0 + 1]
            + du * dv * field[i0 + 1, j0 + 1]
        )

    probes: list[float] = []
    for pr, pz in zip(probe_r, probe_z):
        probes.append(_interp(br, pr, pz))
        probes.append(_interp(bz, pr, pz))
    for pr, pz in zip(probe_r, probe_z):
        probes.append(_interp(psi, pr, pz))
    return np.asarray(probes, dtype=np.float32)


def _lcfs_mask(psi: np.ndarray, frac: float = 0.3) -> np.ndarray:
    """Binary mask of the plasma region (psi above a fraction of its peak)."""
    thresh = frac * psi.max()
    return (psi > thresh).astype(np.float32)


def make_sample(rng: np.random.Generator):
    a = rng.uniform(A_MIN, A_MAX)
    kappa = rng.uniform(K_MIN, K_MAX)
    delta = rng.uniform(D_MIN, D_MAX)
    ip = rng.uniform(IP_MIN, IP_MAX)
    psi = _solovev_psi(a, kappa, delta, ip).astype(np.float32)
    probes = _probe_measurements(psi)
    mask = _lcfs_mask(psi)
    return probes, psi, mask


def make_dataset(n: int, seed: int):
    rng = np.random.default_rng(seed)
    xs, psis, masks = [], [], []
    for _ in range(n):
        p, psi, m = make_sample(rng)
        xs.append(p)
        psis.append(psi)
        masks.append(m)
    return (
        torch.from_numpy(np.stack(xs)),
        torch.from_numpy(np.stack(psis)),
        torch.from_numpy(np.stack(masks)),
    )


class EquilibriumNet(nn.Module):
    """Dense encoder -> transposed-conv decoder for psi(R,Z) and LCFS mask."""

    def __init__(self, n_probes: int = N_PROBES, grid: int = GRID):
        super().__init__()
        self.grid = grid
        self.encoder = nn.Sequential(
            nn.Linear(n_probes, 128),
            nn.GELU(),
            nn.Linear(128, 256),
            nn.GELU(),
            nn.Linear(256, 4 * 4 * 32),
        )
        self.decoder = nn.Sequential(
            nn.Unflatten(1, (32, 4, 4)),
            nn.ConvTranspose2d(32, 16, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(16, 16, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.ConvTranspose2d(16, 8, kernel_size=4, stride=2, padding=1),
            nn.GELU(),
            nn.Conv2d(8, 2, kernel_size=3, padding=1),
        )

    def forward(self, probes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encoder(probes)
        out = self.decoder(h)
        return out[:, 0], out[:, 1]  # psi, lcfs logits


def _nrmse(pred: torch.Tensor, truth: torch.Tensor) -> float:
    err = torch.sqrt(torch.mean((pred - truth) ** 2))
    rng = truth.max() - truth.min() + 1e-9
    return (err / rng).item()


def _ascii_map(field: np.ndarray) -> str:
    chars = " .:-=+*#%@"
    lo, hi = field.min(), field.max()
    if hi - lo < 1e-9:
        return "flat\n"
    norm = (field - lo) / (hi - lo)
    rows = []
    for row in norm:
        rows.append("".join(chars[int(v * (len(chars) - 1))] for v in row))
    return "\n".join(rows)


def main():
    torch.manual_seed(0)
    xs_tr, psi_tr, m_tr = make_dataset(512, seed=1)
    xs_te, psi_te, m_te = make_dataset(64, seed=2)

    # Standardise probes.
    mu, sd = xs_tr.mean(0, keepdim=True), xs_tr.std(0, keepdim=True) + 1e-6
    xs_tr = (xs_tr - mu) / sd
    xs_te = (xs_te - mu) / sd

    model = EquilibriumNet()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    mse = nn.MSELoss()
    bce = nn.BCEWithLogitsLoss()

    for epoch in range(60):
        perm = torch.randperm(xs_tr.shape[0])
        total = 0.0
        for i in range(0, xs_tr.shape[0], 64):
            idx = perm[i : i + 64]
            opt.zero_grad()
            psi_hat, mask_logits = model(xs_tr[idx])
            loss = mse(psi_hat, psi_tr[idx]) + 0.1 * bce(mask_logits, m_tr[idx])
            loss.backward()
            opt.step()
            total += loss.item() * idx.shape[0]
        if (epoch + 1) % 10 == 0:
            with torch.no_grad():
                psi_hat_te, mask_logits_te = model(xs_te)
                nrmse_psi = _nrmse(psi_hat_te, psi_te)
                mask_pred = (torch.sigmoid(mask_logits_te) > 0.5).float()
                iou = ((mask_pred * m_te).sum() / ((mask_pred + m_te).clamp_max(1).sum() + 1e-9)).item()
            print(f"epoch {epoch + 1:3d}  loss {total / xs_tr.shape[0]:.4f}  "
                  f"psi NRMSE {nrmse_psi:.4f}  LCFS IoU {iou:.3f}")

    with torch.no_grad():
        psi_hat, _ = model(xs_te[:1])
    print("\nground-truth psi(R,Z):")
    print(_ascii_map(psi_te[0].numpy()))
    print("\nreconstructed psi(R,Z):")
    print(_ascii_map(psi_hat[0].numpy()))


if __name__ == "__main__":
    main()
