"""
Reference implementation: Physics-Informed Extreme Learning Machine (PI-ELM)
for plasma boundary reconstruction, inspired by CARONTE (arXiv:2512.16689).

Demonstrates:
- Solving the homogeneous Grad-Shafranov equation (nabla* psi = 0) in the
  vacuum region around a tokamak cross-section.
- Using an Extreme Learning Machine with random input weights and analytic
  output-weight solution (pseudoinverse) to enforce the PDE + boundary data
  simultaneously.
- Reconstructing the poloidal flux psi(R,Z) and extracting the LCFS.

Dependencies: numpy, scipy, matplotlib
"""

import numpy as np
from scipy.linalg import lstsq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def gs_operator_vacuum(R, Z, psi_func):
    """Grad-Shafranov operator in vacuum: R d/dR(1/R dpsi/dR) + d2psi/dZ2 = 0."""
    pass


def analytic_psi(R, Z, R0=1.7, a=0.5, kappa=1.6, delta=0.3, psi0=0.1):
    """Analytic Soloviev-like equilibrium for ground-truth flux."""
    r_norm = np.sqrt(((R - R0) / a) ** 2 + (Z / (kappa * a)) ** 2)
    psi = psi0 * (1.0 - r_norm**2) ** 2
    psi = np.where(r_norm <= 1.0, psi, 0.0)
    return psi


def generate_sensor_data(n_probes=32, R0=1.7, a=0.7):
    """Generate synthetic magnetic probe positions on the vessel wall."""
    theta = np.linspace(0, 2 * np.pi, n_probes, endpoint=False)
    R_probe = R0 + a * np.cos(theta)
    Z_probe = a * 0.8 * np.sin(theta)
    psi_measured = analytic_psi(R_probe, Z_probe)
    return R_probe, Z_probe, psi_measured


def elm_basis(R, Z, W_r, W_z, b, activation="tanh"):
    """Evaluate ELM hidden-layer activations."""
    H = W_r * R[:, None] + W_z * Z[:, None] + b
    if activation == "tanh":
        return np.tanh(H)
    return 1.0 / (1.0 + np.exp(-H))


def elm_gs_residual_basis(R, Z, W_r, W_z, b, dh=1e-4):
    """
    Compute the Grad-Shafranov residual for each ELM basis function.
    GS vacuum: d2psi/dR2 - (1/R) dpsi/dR + d2psi/dZ2 = 0
    Returns matrix G where G[i,j] = GS_operator applied to basis j at point i.
    """
    H0 = elm_basis(R, Z, W_r, W_z, b)

    H_Rp = elm_basis(R + dh, Z, W_r, W_z, b)
    H_Rm = elm_basis(R - dh, Z, W_r, W_z, b)
    d2H_dR2 = (H_Rp - 2 * H0 + H_Rm) / dh**2
    dH_dR = (H_Rp - H_Rm) / (2 * dh)

    H_Zp = elm_basis(R, Z + dh, W_r, W_z, b)
    H_Zm = elm_basis(R, Z - dh, W_r, W_z, b)
    d2H_dZ2 = (H_Zp - 2 * H0 + H_Zm) / dh**2

    gs_residual = d2H_dR2 - (1.0 / R[:, None]) * dH_dR + d2H_dZ2
    return gs_residual


def solve_pielm(R_sensor, Z_sensor, psi_sensor,
                R_colloc, Z_colloc,
                n_hidden=200, lam=1e-6, seed=42):
    """
    Solve the Physics-Informed ELM system:
    - Boundary condition rows: H(sensor) * beta = psi_sensor
    - PDE residual rows:       GS[H](colloc) * beta = 0
    """
    rng = np.random.RandomState(seed)
    W_r = rng.randn(1, n_hidden) * 2.0
    W_z = rng.randn(1, n_hidden) * 2.0
    b = rng.randn(1, n_hidden) * 1.0

    H_bc = elm_basis(R_sensor, Z_sensor, W_r, W_z, b)
    G_pde = elm_gs_residual_basis(R_colloc, Z_colloc, W_r, W_z, b)

    w_pde = 0.1
    A = np.vstack([H_bc, w_pde * G_pde])
    rhs = np.concatenate([psi_sensor, np.zeros(len(R_colloc))])

    ATA = A.T @ A + lam * np.eye(n_hidden)
    ATb = A.T @ rhs
    beta = np.linalg.solve(ATA, ATb)

    return W_r, W_z, b, beta


def predict_psi(R_grid, Z_grid, W_r, W_z, b, beta):
    """Predict psi on a 2D grid."""
    R_flat = R_grid.ravel()
    Z_flat = Z_grid.ravel()
    H = elm_basis(R_flat, Z_flat, W_r, W_z, b)
    psi_flat = H @ beta
    return psi_flat.reshape(R_grid.shape)


def main():
    print("=" * 60)
    print("PI-ELM Plasma Boundary Reconstruction (CARONTE-inspired)")
    print("=" * 60)

    R0, a_plasma, a_vessel = 1.7, 0.5, 0.7
    n_probes = 40
    n_hidden = 300

    R_sensor, Z_sensor, psi_sensor = generate_sensor_data(n_probes, R0, a_vessel)

    rng = np.random.RandomState(123)
    n_colloc = 500
    theta_c = rng.uniform(0, 2 * np.pi, n_colloc)
    r_c = rng.uniform(a_plasma + 0.05, a_vessel - 0.05, n_colloc)
    R_colloc = R0 + r_c * np.cos(theta_c)
    Z_colloc = r_c * 0.8 * np.sin(theta_c)
    R_colloc = np.clip(R_colloc, 0.8, 2.6)

    print(f"Sensors: {n_probes}, Collocation points: {n_colloc}, Hidden units: {n_hidden}")
    W_r, W_z, b, beta = solve_pielm(
        R_sensor, Z_sensor, psi_sensor,
        R_colloc, Z_colloc,
        n_hidden=n_hidden, lam=1e-5
    )

    nR, nZ = 100, 100
    R_1d = np.linspace(R0 - a_vessel - 0.1, R0 + a_vessel + 0.1, nR)
    Z_1d = np.linspace(-a_vessel * 0.8 - 0.1, a_vessel * 0.8 + 0.1, nZ)
    R_grid, Z_grid = np.meshgrid(R_1d, Z_1d)

    psi_pred = predict_psi(R_grid, Z_grid, W_r, W_z, b, beta)
    psi_true = analytic_psi(R_grid, Z_grid)

    vacuum_mask = psi_true == 0.0
    plasma_mask = psi_true > 0.0
    err_vacuum = np.sqrt(np.mean((psi_pred[vacuum_mask] - psi_true[vacuum_mask]) ** 2))
    err_all = np.sqrt(np.mean((psi_pred - psi_true) ** 2))
    max_psi = np.max(np.abs(psi_true))
    print(f"RMSE (vacuum region): {err_vacuum:.6f}")
    print(f"RMSE (full domain):   {err_all:.6f}")
    print(f"Relative error:       {err_all / max_psi * 100:.2f}%")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    ax = axes[0]
    c = ax.contourf(R_grid, Z_grid, psi_true, levels=30, cmap="plasma")
    ax.contour(R_grid, Z_grid, psi_true, levels=[0.001], colors="white", linewidths=2)
    ax.plot(R_sensor, Z_sensor, "ko", ms=3, label="Sensors")
    ax.set_title("Ground Truth psi(R,Z)")
    ax.set_xlabel("R [m]")
    ax.set_ylabel("Z [m]")
    ax.set_aspect("equal")
    plt.colorbar(c, ax=ax)

    ax = axes[1]
    c = ax.contourf(R_grid, Z_grid, psi_pred, levels=30, cmap="plasma")
    ax.contour(R_grid, Z_grid, psi_pred, levels=[0.001], colors="white", linewidths=2)
    ax.plot(R_sensor, Z_sensor, "ko", ms=3, label="Sensors")
    ax.set_title("Reconstructed psi(R,Z) [PI-ELM]")
    ax.set_xlabel("R [m]")
    ax.set_aspect("equal")
    plt.colorbar(c, ax=ax)

    ax = axes[2]
    err_map = np.abs(psi_pred - psi_true)
    c = ax.contourf(R_grid, Z_grid, err_map, levels=30, cmap="hot")
    ax.set_title("Absolute Error")
    ax.set_xlabel("R [m]")
    ax.set_aspect("equal")
    plt.colorbar(c, ax=ax)

    plt.tight_layout()
    plt.savefig("caronte_pielm_reconstruction.png", dpi=150)
    print("Figure saved: caronte_pielm_reconstruction.png")
    print("Done.")


if __name__ == "__main__":
    main()
