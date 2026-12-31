"""
Reference implementation: Time-series to wafer spatial profile regression,
inspired by Kim et al. (arXiv:2603.23576, Mar 2026).

Demonstrates the core idea of predicting wafer-level etch depth spatial
distributions from multichannel in-situ process time-series, using a
simplified 1D-CNN + attention encoder (standing in for the frozen LLM
backbone in the original Time-LLM approach).

Dependencies: numpy, torch, matplotlib
"""

import numpy as np
import torch
import torch.nn as nn
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_process_timeseries(n_wafers=400, n_channels=6, n_timesteps=100,
                                n_sites=25, seed=42):
    """
    Generate synthetic multichannel process time-series and wafer etch maps.
    Channels represent: RF power, pressure, gas flow 1-2, OES line 1-2.
    """
    rng = np.random.RandomState(seed)

    x_sites = np.linspace(-1, 1, int(np.sqrt(n_sites)))
    y_sites = np.linspace(-1, 1, int(np.sqrt(n_sites)))
    xx, yy = np.meshgrid(x_sites, y_sites)
    site_coords = np.column_stack([xx.ravel(), yy.ravel()])
    actual_n_sites = len(site_coords)
    r_sites = np.sqrt(site_coords[:, 0]**2 + site_coords[:, 1]**2)

    timeseries_all = []
    etch_maps_all = []

    for i in range(n_wafers):
        rf_power = 300 + 50 * rng.randn()
        pressure = 20 + 5 * rng.randn()
        gas1 = 50 + 10 * rng.randn()
        gas2 = 30 + 8 * rng.randn()

        t = np.linspace(0, 1, n_timesteps)

        ch_rf = rf_power * (1 + 0.05 * np.sin(2 * np.pi * 3 * t)) + 2 * rng.randn(n_timesteps)
        ch_pressure = pressure * np.ones(n_timesteps) + 0.5 * rng.randn(n_timesteps)
        ch_gas1 = gas1 * (1 - 0.1 * t) + 1.0 * rng.randn(n_timesteps)
        ch_gas2 = gas2 * np.ones(n_timesteps) + 0.8 * rng.randn(n_timesteps)
        ch_oes1 = 0.5 * rf_power / 300.0 * (1 + 0.3 * np.sin(2 * np.pi * 5 * t)) + 0.1 * rng.randn(n_timesteps)
        ch_oes2 = 0.3 * pressure / 20.0 * np.exp(-0.5 * t) + 0.05 * rng.randn(n_timesteps)

        ts = np.stack([ch_rf, ch_pressure, ch_gas1, ch_gas2, ch_oes1, ch_oes2], axis=0)

        base_depth = 100.0 + 0.1 * (rf_power - 300) + 0.5 * (pressure - 20)
        radial_nonunif = -5.0 * (gas1 - 50) / 10.0
        tilt_x = 2.0 * (gas2 - 30) / 8.0
        tilt_y = 1.5 * (rf_power - 300) / 50.0

        etch_depth = (
            base_depth
            + radial_nonunif * r_sites**2
            + tilt_x * site_coords[:, 0]
            + tilt_y * site_coords[:, 1]
            + 0.3 * rng.randn(actual_n_sites)
        )

        timeseries_all.append(ts)
        etch_maps_all.append(etch_depth)

    return (np.array(timeseries_all), np.array(etch_maps_all),
            site_coords, actual_n_sites)


class TimeSeriesSpatialEncoder(nn.Module):
    """
    1D-CNN + Self-Attention encoder for multichannel process time-series,
    followed by spatial output projection (simplified Time-LLM analogue).
    """

    def __init__(self, n_channels, n_timesteps, n_sites, d_model=64):
        super().__init__()
        self.conv1 = nn.Conv1d(n_channels, 32, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(32, d_model, kernel_size=5, padding=2)
        self.bn1 = nn.BatchNorm1d(32)
        self.bn2 = nn.BatchNorm1d(d_model)
        self.relu = nn.ReLU()

        self.pos_embed = nn.Parameter(torch.randn(1, n_timesteps, d_model) * 0.02)
        attn_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=4, dim_feedforward=128,
            dropout=0.1, batch_first=True
        )
        self.attention = nn.TransformerEncoder(attn_layer, num_layers=2)

        self.pool = nn.AdaptiveAvgPool1d(1)

        self.spatial_head = nn.Sequential(
            nn.Linear(d_model, 64),
            nn.ReLU(),
            nn.Linear(64, n_sites),
        )

    def forward(self, x):
        """x: (batch, n_channels, n_timesteps)"""
        h = self.relu(self.bn1(self.conv1(x)))
        h = self.relu(self.bn2(self.conv2(h)))

        h = h.permute(0, 2, 1)
        h = h + self.pos_embed

        h = self.attention(h)

        h = h.permute(0, 2, 1)
        h = self.pool(h).squeeze(-1)

        return self.spatial_head(h)


def train_model(model, X_train, y_train, epochs=200, lr=1e-3, batch_size=32):
    """Train the time-series → spatial model."""
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion = nn.MSELoss()

    X = torch.tensor(X_train, dtype=torch.float32)
    y = torch.tensor(y_train, dtype=torch.float32)

    n = len(X)
    model.train()
    for epoch in range(epochs):
        perm = torch.randperm(n)
        total_loss = 0
        n_batches = 0
        for start in range(0, n, batch_size):
            idx = perm[start:start + batch_size]
            pred = model(X[idx])
            loss = criterion(pred, y[idx])
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        scheduler.step()
        if (epoch + 1) % 50 == 0:
            print(f"  Epoch {epoch+1}/{epochs}, Loss: {total_loss/n_batches:.4f}")

    model.eval()
    return model


def plot_wafer_grid(ax, site_coords, values, n_side, title="", vmin=None, vmax=None):
    """Plot etch depth as a grid wafer map."""
    grid = values.reshape(n_side, n_side)
    im = ax.imshow(grid, cmap="RdYlBu_r", origin="lower",
                   extent=[-1, 1, -1, 1], vmin=vmin, vmax=vmax)
    circle = plt.Circle((0, 0), 1.0, fill=False, color="gray", linewidth=1.5)
    ax.add_patch(circle)
    ax.set_title(title, fontsize=10)
    ax.set_aspect("equal")
    return im


def main():
    print("=" * 60)
    print("Time-Series → Wafer Spatial Profiling")
    print("(Kim et al., arXiv:2603.23576 — inspired)")
    print("=" * 60)

    timeseries, etch_maps, site_coords, n_sites = generate_process_timeseries(
        n_wafers=500, n_channels=6, n_timesteps=100
    )
    n_side = int(np.sqrt(n_sites))

    ts_mean = timeseries.mean(axis=(0, 2), keepdims=True)
    ts_std = timeseries.std(axis=(0, 2), keepdims=True) + 1e-8
    timeseries_norm = (timeseries - ts_mean) / ts_std

    etch_mean = etch_maps.mean(axis=0, keepdims=True)
    etch_std = etch_maps.std(axis=0, keepdims=True) + 1e-8
    etch_maps_norm = (etch_maps - etch_mean) / etch_std

    n_train = 400
    X_train, X_test = timeseries_norm[:n_train], timeseries_norm[n_train:]
    y_train, y_test = etch_maps_norm[:n_train], etch_maps_norm[n_train:]
    y_test_raw = etch_maps[n_train:]

    print(f"Train: {n_train}, Test: {len(X_test)}")
    print(f"Time-series shape: {timeseries.shape[1:]} (channels x timesteps)")
    print(f"Spatial sites: {n_sites} ({n_side}x{n_side} grid)")

    print(f"\n--- Training 1D-CNN + Attention Model ---")
    model = TimeSeriesSpatialEncoder(
        n_channels=6, n_timesteps=100, n_sites=n_sites, d_model=64
    )
    n_params = sum(p.numel() for p in model.parameters())
    print(f"  Model parameters: {n_params:,}")
    model = train_model(model, X_train, y_train, epochs=200, lr=1e-3)

    with torch.no_grad():
        y_pred_norm = model(torch.tensor(X_test, dtype=torch.float32)).numpy()
    y_pred_raw = y_pred_norm * etch_std + etch_mean

    rmse = np.sqrt(np.mean((y_pred_raw - y_test_raw) ** 2))
    mae = np.mean(np.abs(y_pred_raw - y_test_raw))
    per_site_rmse = np.sqrt(np.mean((y_pred_raw - y_test_raw) ** 2, axis=0))

    print(f"\n--- Test Results ---")
    print(f"Overall RMSE: {rmse:.3f}")
    print(f"Overall MAE:  {mae:.3f}")
    print(f"Per-site RMSE range: [{per_site_rmse.min():.3f}, {per_site_rmse.max():.3f}]")

    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    vmin = y_test_raw[:4].min()
    vmax = y_test_raw[:4].max()

    for i in range(4):
        plot_wafer_grid(axes[0, i], site_coords, y_test_raw[i], n_side,
                        f"True (wafer {n_train+i})", vmin=vmin, vmax=vmax)
        im = plot_wafer_grid(axes[1, i], site_coords, y_pred_raw[i], n_side,
                             f"Pred (RMSE={np.sqrt(np.mean((y_pred_raw[i]-y_test_raw[i])**2)):.2f})",
                             vmin=vmin, vmax=vmax)

    fig.colorbar(im, ax=axes, shrink=0.6, label="Etch Depth")
    plt.suptitle("Wafer-Level Etch Spatial Profiling from Process Time-Series", fontsize=13)
    plt.tight_layout()
    plt.savefig("wafer_spatial_profiling.png", dpi=150)
    print("Figure saved: wafer_spatial_profiling.png")
    print("Done.")


if __name__ == "__main__":
    main()
