"""
Reference implementation: Autoencoder + RBF interpolation surrogate for
wafer etch rate profile prediction, inspired by Pamarty et al.
(arXiv:2409.12925, Sep 2024).

Demonstrates:
- Autoencoder-based dimensionality reduction of wafer etch rate profiles.
- Multiquadric RBF interpolation from sensor features to latent space.
- Full wafer profile reconstruction from tool sensor data.

Dependencies: numpy, torch, scipy, matplotlib
"""

import numpy as np
import torch
import torch.nn as nn
from scipy.interpolate import RBFInterpolator
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_wafer_sites(n_radial=5, n_angular=8):
    """Generate measurement site coordinates on a wafer (normalized to [-1, 1])."""
    sites = [(0.0, 0.0)]
    for r in np.linspace(0.2, 0.9, n_radial):
        for theta in np.linspace(0, 2 * np.pi, n_angular, endpoint=False):
            sites.append((r * np.cos(theta), r * np.sin(theta)))
    return np.array(sites)


def generate_dataset(n_wafers=500, n_sites=41, n_sensors=10, seed=42):
    """
    Generate synthetic etch rate profiles and corresponding sensor readings.
    Profiles have center-to-edge and tilt spatial modes.
    """
    rng = np.random.RandomState(seed)

    sites = generate_wafer_sites()
    if len(sites) > n_sites:
        sites = sites[:n_sites]
    r = np.sqrt(sites[:, 0] ** 2 + sites[:, 1] ** 2)
    theta = np.arctan2(sites[:, 1], sites[:, 0])

    sensors = rng.randn(n_wafers, n_sensors)
    process_params = sensors[:, :5]

    base_rate = 100.0 + 10.0 * process_params[:, 0:1]
    radial_coeff = 5.0 + 3.0 * process_params[:, 1:2]
    tilt_x_coeff = 2.0 * process_params[:, 2:3]
    tilt_y_coeff = 2.0 * process_params[:, 3:4]
    edge_coeff = 1.5 * process_params[:, 4:5]

    etch_profiles = (
        base_rate
        + radial_coeff * (r[None, :] ** 2)
        + tilt_x_coeff * sites[None, :, 0]
        + tilt_y_coeff * sites[None, :, 1]
        + edge_coeff * (r[None, :] ** 4)
        + rng.randn(n_wafers, len(sites)) * 0.5
    )

    return sensors, etch_profiles, sites


class ProfileAutoencoder(nn.Module):
    """Autoencoder for wafer etch rate profiles."""

    def __init__(self, n_sites, latent_dim=4):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(n_sites, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, latent_dim),
        )
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 16),
            nn.ReLU(),
            nn.Linear(16, 32),
            nn.ReLU(),
            nn.Linear(32, n_sites),
        )

    def forward(self, x):
        z = self.encoder(x)
        return self.decoder(z), z

    def encode(self, x):
        return self.encoder(x)

    def decode(self, z):
        return self.decoder(z)


def train_autoencoder(profiles, latent_dim=4, epochs=300, lr=1e-3):
    """Train autoencoder on etch rate profiles."""
    n_sites = profiles.shape[1]
    model = ProfileAutoencoder(n_sites, latent_dim)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.MSELoss()

    profiles_mean = profiles.mean(axis=0)
    profiles_std = profiles.std(axis=0) + 1e-8
    profiles_norm = (profiles - profiles_mean) / profiles_std

    X = torch.tensor(profiles_norm, dtype=torch.float32)

    model.train()
    for epoch in range(epochs):
        recon, z = model(X)
        loss = criterion(recon, X)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 100 == 0:
            print(f"  AE Epoch {epoch+1}/{epochs}, Loss: {loss.item():.6f}")

    model.eval()
    return model, profiles_mean, profiles_std


def build_rbf_models(sensors, latent_codes, kernel="thin_plate_spline"):
    """Build RBF interpolation models from sensor features to each latent dim."""
    models = []
    for j in range(latent_codes.shape[1]):
        rbf = RBFInterpolator(sensors, latent_codes[:, j], kernel=kernel,
                              smoothing=1.0)
        models.append(rbf)
    return models


def predict_profiles(sensors, rbf_models, autoencoder, prof_mean, prof_std):
    """Predict etch rate profiles from sensor data."""
    latent_pred = np.column_stack([m(sensors) for m in rbf_models])
    z_tensor = torch.tensor(latent_pred, dtype=torch.float32)
    with torch.no_grad():
        profiles_norm = autoencoder.decode(z_tensor).numpy()
    return profiles_norm * prof_std + prof_mean


def plot_wafer_map(ax, sites, values, title=""):
    """Plot etch rate values on wafer coordinates."""
    sc = ax.scatter(sites[:, 0], sites[:, 1], c=values, cmap="RdYlBu_r",
                    s=80, edgecolors="k", linewidths=0.5)
    circle = plt.Circle((0, 0), 1.0, fill=False, color="gray", linewidth=1.5)
    ax.add_patch(circle)
    ax.set_xlim(-1.2, 1.2)
    ax.set_ylim(-1.2, 1.2)
    ax.set_aspect("equal")
    ax.set_title(title)
    return sc


def main():
    print("=" * 60)
    print("Autoencoder + RBF Surrogate for Wafer Etch Rate Profiles")
    print("(Pamarty et al., arXiv:2409.12925 — inspired)")
    print("=" * 60)

    sensors, profiles, sites = generate_dataset(n_wafers=500)
    n_train = 400
    S_train, S_test = sensors[:n_train], sensors[n_train:]
    P_train, P_test = profiles[:n_train], profiles[n_train:]
    print(f"Training wafers: {n_train}, Test wafers: {len(S_test)}")
    print(f"Measurement sites per wafer: {profiles.shape[1]}")
    print(f"Sensor channels: {sensors.shape[1]}")

    latent_dim = 4
    print(f"\n--- Training Autoencoder (latent_dim={latent_dim}) ---")
    ae_model, prof_mean, prof_std = train_autoencoder(P_train, latent_dim=latent_dim)

    P_train_norm = (P_train - prof_mean) / (prof_std + 1e-8)
    with torch.no_grad():
        z_train = ae_model.encode(torch.tensor(P_train_norm, dtype=torch.float32)).numpy()

    print(f"\n--- Building RBF Interpolation Models ---")
    rbf_models = build_rbf_models(S_train, z_train, kernel="thin_plate_spline")

    P_pred = predict_profiles(S_test, rbf_models, ae_model, prof_mean, prof_std + 1e-8)

    site_errors = np.abs(P_pred - P_test)
    rmse = np.sqrt(np.mean((P_pred - P_test) ** 2))
    mae = np.mean(site_errors)
    mape = np.mean(site_errors / np.abs(P_test)) * 100

    print(f"\n--- Test Results ---")
    print(f"RMSE:  {rmse:.3f}")
    print(f"MAE:   {mae:.3f}")
    print(f"MAPE:  {mape:.2f}%")

    fig, axes = plt.subplots(2, 3, figsize=(14, 9))
    for i, idx in enumerate([0, 1, 2]):
        plot_wafer_map(axes[0, i], sites, P_test[idx],
                       f"True (wafer {n_train + idx})")
        sc = plot_wafer_map(axes[1, i], sites, P_pred[idx],
                            f"Predicted (RMSE={np.sqrt(np.mean((P_pred[idx]-P_test[idx])**2)):.2f})")

    plt.tight_layout()
    plt.savefig("etch_rate_surrogate.png", dpi=150)
    print("Figure saved: etch_rate_surrogate.png")
    print("Done.")


if __name__ == "__main__":
    main()
