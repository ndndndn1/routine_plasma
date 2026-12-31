"""
Reference implementation: Tomographic reconstruction of tokamak plasma
emissivity using basis-function expansion, inspired by Czarski et al.
(Sensors 2025, DOI:10.3390/s25103162).

Demonstrates:
- Line-integrated measurements from fan-shaped camera arrays.
- Geometry matrix construction via chord-pixel intersection.
- Emissivity expansion in Zernike-like basis functions.
- Regularized least-squares inversion (Tikhonov).

Dependencies: numpy, scipy, matplotlib
"""

import numpy as np
from scipy.linalg import lstsq
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def zernike_radial(n, m, rho):
    """Simplified Zernike radial polynomial R_n^m(rho) for low orders."""
    m = abs(m)
    if n == 0 and m == 0:
        return np.ones_like(rho)
    if n == 1 and m == 1:
        return rho
    if n == 2 and m == 0:
        return 2 * rho**2 - 1
    if n == 2 and m == 2:
        return rho**2
    if n == 3 and m == 1:
        return 3 * rho**3 - 2 * rho
    if n == 3 and m == 3:
        return rho**3
    if n == 4 and m == 0:
        return 6 * rho**4 - 6 * rho**2 + 1
    if n == 4 and m == 2:
        return 4 * rho**4 - 3 * rho**2
    return rho ** n


def zernike_basis(R, Z, R0, a, orders=None):
    """
    Evaluate Zernike-like basis functions on the plasma cross-section.
    Returns matrix B: shape (n_pixels, n_basis).
    """
    if orders is None:
        orders = [(0, 0), (1, 1), (2, 0), (2, 2), (3, 1), (3, 3), (4, 0), (4, 2)]

    r_norm = np.sqrt((R - R0) ** 2 + Z ** 2) / a
    theta = np.arctan2(Z, R - R0)

    basis_list = []
    for n, m in orders:
        Rnm = zernike_radial(n, m, np.clip(r_norm, 0, 1))
        if m == 0:
            basis_list.append(Rnm)
        else:
            basis_list.append(Rnm * np.cos(m * theta))
            basis_list.append(Rnm * np.sin(m * theta))

    B = np.column_stack(basis_list)
    mask = (r_norm > 1.0)
    B[mask, :] = 0.0
    return B


def generate_phantom(R_grid, Z_grid, R0=1.7, a=0.5):
    """Generate a synthetic emissivity phantom (peaked + slight asymmetry)."""
    r_norm = np.sqrt((R_grid - R0) ** 2 + Z_grid ** 2) / a
    theta = np.arctan2(Z_grid, R_grid - R0)
    eps = np.exp(-3.0 * r_norm**2) * (1.0 + 0.3 * np.cos(theta))
    eps[r_norm > 1.0] = 0.0
    return eps


def build_geometry_matrix(R_grid, Z_grid, fan_origins, fan_angles, n_chords_per_fan=20):
    """
    Build the geometry matrix A for line-integrated measurements.
    Each row corresponds to one viewing chord; columns are pixel indices.
    """
    dR = R_grid[0, 1] - R_grid[0, 0]
    dZ = Z_grid[1, 0] - Z_grid[0, 0]
    ds = min(dR, dZ) * 0.5
    n_pixels = R_grid.size

    chords = []
    for (R_o, Z_o), angles in zip(fan_origins, fan_angles):
        for ang in angles:
            chords.append((R_o, Z_o, ang))

    n_chords = len(chords)
    A = np.zeros((n_chords, n_pixels))

    R_flat = R_grid.ravel()
    Z_flat = Z_grid.ravel()

    for i, (R_o, Z_o, ang) in enumerate(chords):
        cos_a, sin_a = np.cos(ang), np.sin(ang)
        max_length = 2.5
        n_steps = int(max_length / ds)
        for k in range(n_steps):
            s = k * ds
            R_s = R_o + s * cos_a
            Z_s = Z_o + s * sin_a

            jR = int(round((R_s - R_grid[0, 0]) / dR))
            jZ = int(round((Z_s - Z_grid[0, 0]) / dZ))
            if 0 <= jR < R_grid.shape[1] and 0 <= jZ < R_grid.shape[0]:
                idx = jZ * R_grid.shape[1] + jR
                A[i, idx] += ds

    return A


def setup_cameras(R0=1.7, a_vessel=0.8, n_cameras=4, n_chords=20):
    """Set up fan-shaped camera arrays around the vessel."""
    cam_angles = np.linspace(0, 2 * np.pi, n_cameras, endpoint=False)
    fan_origins = []
    fan_chord_angles = []

    for ca in cam_angles:
        R_cam = R0 + a_vessel * np.cos(ca)
        Z_cam = a_vessel * 0.7 * np.sin(ca)
        fan_origins.append((R_cam, Z_cam))

        center_angle = np.arctan2(-Z_cam, R0 - R_cam)
        fan_spread = np.deg2rad(40)
        chord_angles = np.linspace(center_angle - fan_spread,
                                   center_angle + fan_spread, n_chords)
        fan_chord_angles.append(chord_angles)

    return fan_origins, fan_chord_angles


def tikhonov_solve(A, b, lam=1e-3):
    """Tikhonov-regularized least squares: min ||Ax - b||^2 + lam ||x||^2."""
    ATA = A.T @ A + lam * np.eye(A.shape[1])
    ATb = A.T @ b
    return np.linalg.solve(ATA, ATb)


def main():
    print("=" * 60)
    print("Tomographic Reconstruction via Basis Functions")
    print("(Czarski et al., Sensors 2025 — inspired)")
    print("=" * 60)

    R0, a_plasma, a_vessel = 1.7, 0.5, 0.8
    nR, nZ = 60, 60
    R_1d = np.linspace(R0 - a_vessel, R0 + a_vessel, nR)
    Z_1d = np.linspace(-a_vessel * 0.7, a_vessel * 0.7, nZ)
    R_grid, Z_grid = np.meshgrid(R_1d, Z_1d)

    eps_true = generate_phantom(R_grid, Z_grid, R0, a_plasma)
    print(f"Phantom: {nR}x{nZ} grid, max emissivity = {eps_true.max():.3f}")

    n_cameras, n_chords = 4, 25
    fan_origins, fan_chord_angles = setup_cameras(R0, a_vessel, n_cameras, n_chords)
    print(f"Cameras: {n_cameras}, Chords per camera: {n_chords}")
    print(f"Total measurements: {n_cameras * n_chords}")

    A = build_geometry_matrix(R_grid, Z_grid, fan_origins, fan_chord_angles, n_chords)
    b_meas = A @ eps_true.ravel()

    noise_level = 0.02
    b_meas += noise_level * np.max(np.abs(b_meas)) * np.random.randn(len(b_meas))

    orders = [(0, 0), (1, 1), (2, 0), (2, 2), (3, 1), (3, 3), (4, 0), (4, 2)]
    B = zernike_basis(R_grid.ravel(), Z_grid.ravel(), R0, a_plasma, orders)
    n_basis = B.shape[1]
    print(f"Basis functions: {n_basis}")

    A_basis = A @ B
    alpha = tikhonov_solve(A_basis, b_meas, lam=1e-4)

    eps_recon = (B @ alpha).reshape(R_grid.shape)
    eps_recon = np.maximum(eps_recon, 0.0)

    mask = generate_phantom(R_grid, Z_grid, R0, a_plasma) > 0
    err_plasma = np.sqrt(np.mean((eps_recon[mask] - eps_true[mask]) ** 2))
    rel_err = err_plasma / np.mean(eps_true[mask]) * 100
    print(f"RMSE (plasma region): {err_plasma:.4f}")
    print(f"Relative error:       {rel_err:.1f}%")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    ax = axes[0]
    c = ax.contourf(R_grid, Z_grid, eps_true, levels=30, cmap="inferno")
    for (Ro, Zo), angles in zip(fan_origins, fan_chord_angles):
        ax.plot(Ro, Zo, "w^", ms=8)
        for ang in angles[::5]:
            ax.plot([Ro, Ro + 1.2 * np.cos(ang)],
                    [Zo, Zo + 1.2 * np.sin(ang)], "w-", alpha=0.2, lw=0.5)
    ax.set_title("True Emissivity + Camera Lines")
    ax.set_xlabel("R [m]")
    ax.set_ylabel("Z [m]")
    ax.set_aspect("equal")
    plt.colorbar(c, ax=ax)

    ax = axes[1]
    c = ax.contourf(R_grid, Z_grid, eps_recon, levels=30, cmap="inferno")
    ax.set_title(f"Reconstructed ({n_basis} basis funcs)")
    ax.set_xlabel("R [m]")
    ax.set_aspect("equal")
    plt.colorbar(c, ax=ax)

    ax = axes[2]
    err_map = np.abs(eps_recon - eps_true)
    c = ax.contourf(R_grid, Z_grid, err_map, levels=30, cmap="hot")
    ax.set_title(f"Abs Error (rel={rel_err:.1f}%)")
    ax.set_xlabel("R [m]")
    ax.set_aspect("equal")
    plt.colorbar(c, ax=ax)

    plt.tight_layout()
    plt.savefig("tomo_basis_reconstruction.png", dpi=150)
    print("Figure saved: tomo_basis_reconstruction.png")
    print("Done.")


if __name__ == "__main__":
    main()
