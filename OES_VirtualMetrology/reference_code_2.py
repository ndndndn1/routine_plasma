"""
Reference implementation: SVD-based Virtual Metrology from full OES spectra,
inspired by Dailey et al. (IEEE TSM 2024, DOI:10.1109/TSM.2024.3416844).

Demonstrates:
- Synthetic OES signal generation (time x wavelength matrices).
- SVD feature extraction from the full spectral-temporal signal.
- Comparison of Ridge Regression, MLP, and Random Forest for CD prediction.

Dependencies: numpy, scikit-learn, matplotlib
"""

import numpy as np
from sklearn.decomposition import TruncatedSVD
from sklearn.linear_model import Ridge
from sklearn.neural_network import MLPRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def generate_oes_dataset(n_wafers=300, n_time=50, n_wavelengths=200, seed=42):
    """
    Generate synthetic OES signals and corresponding critical dimension (CD).
    Each wafer has a (n_time x n_wavelengths) OES matrix.
    CD depends on specific spectral features embedded in the OES.
    """
    rng = np.random.RandomState(seed)

    wavelengths = np.linspace(200, 900, n_wavelengths)
    times = np.linspace(0, 60, n_time)

    latent_params = rng.randn(n_wafers, 3)
    cd_values = (50.0
                 + 3.0 * latent_params[:, 0]
                 + 2.0 * latent_params[:, 1]
                 + 1.5 * latent_params[:, 2]
                 + 0.5 * latent_params[:, 0] * latent_params[:, 1]
                 + 0.3 * rng.randn(n_wafers))

    oes_data = []
    for i in range(n_wafers):
        background = 0.5 + 0.1 * rng.randn(n_time, n_wavelengths)
        background = np.abs(background)

        line1_center = 486.1
        line1_strength = 2.0 + 0.4 * latent_params[i, 0]
        line1 = line1_strength * np.exp(-0.5 * ((wavelengths - line1_center) / 3.0) ** 2)

        line2_center = 777.0
        line2_strength = 1.5 + 0.3 * latent_params[i, 1]
        line2 = line2_strength * np.exp(-0.5 * ((wavelengths - line2_center) / 4.0) ** 2)

        line3_center = 656.3
        line3_strength = 1.0 + 0.2 * latent_params[i, 2]
        line3 = line3_strength * np.exp(-0.5 * ((wavelengths - line3_center) / 3.5) ** 2)

        band_center = 400 + 30 * latent_params[i, 0]
        band_strength = 0.3 + 0.1 * latent_params[i, 1]
        broad_band = band_strength * np.exp(-0.5 * ((wavelengths - band_center) / 30.0) ** 2)

        cont_shift = 0.05 * latent_params[i, 2]
        continuum = cont_shift * np.sin(2 * np.pi * wavelengths / 200.0)

        time_env = np.ones(n_time)
        time_env[:10] = np.linspace(0.3, 1.0, 10)
        time_env[-5:] = np.linspace(1.0, 0.5, 5)
        time_decay = 0.02 * latent_params[i, 0] * np.linspace(0, 1, n_time)
        time_env += time_decay

        spectrum = line1 + line2 + line3 + broad_band + continuum
        oes_matrix = background + time_env[:, None] * spectrum[None, :]
        oes_matrix += 0.08 * rng.randn(n_time, n_wavelengths)
        oes_matrix = np.maximum(oes_matrix, 0)

        oes_data.append(oes_matrix)

    return np.array(oes_data), cd_values, wavelengths, times


def extract_svd_features(oes_data, n_components=20):
    """Flatten OES matrices and extract SVD features."""
    n_wafers = oes_data.shape[0]
    oes_flat = oes_data.reshape(n_wafers, -1)

    scaler = StandardScaler()
    oes_scaled = scaler.fit_transform(oes_flat)

    svd = TruncatedSVD(n_components=n_components, random_state=42)
    features = svd.fit_transform(oes_scaled)

    explained_var = svd.explained_variance_ratio_.sum()
    print(f"  SVD: {n_components} components explain {explained_var*100:.1f}% of variance")

    return features, svd, scaler


def extract_handcrafted_features(oes_data, wavelengths):
    """Extract traditional hand-crafted OES features for comparison."""
    n_wafers = oes_data.shape[0]
    features = []

    hbeta_idx = np.argmin(np.abs(wavelengths - 486.1))
    oi_idx = np.argmin(np.abs(wavelengths - 777.0))
    halpha_idx = np.argmin(np.abs(wavelengths - 656.3))

    for i in range(n_wafers):
        oes = oes_data[i]
        f = [
            oes[:, hbeta_idx].mean(),
            oes[:, oi_idx].mean(),
            oes[:, halpha_idx].mean(),
            oes[:, hbeta_idx].std(),
            oes[:, oi_idx].std(),
            oes.mean(),
            oes.std(),
            oes[:, hbeta_idx].max() / (oes[:, oi_idx].max() + 1e-8),
        ]
        features.append(f)
    return np.array(features)


def train_and_evaluate(X_train, y_train, X_test, y_test, label=""):
    """Train Ridge, MLP, and RF models and report metrics."""
    feat_scaler = StandardScaler()
    X_train_s = feat_scaler.fit_transform(X_train)
    X_test_s = feat_scaler.transform(X_test)
    y_scaler = StandardScaler()
    y_train_s = y_scaler.fit_transform(y_train.reshape(-1, 1)).ravel()

    models = {
        "Ridge": Ridge(alpha=1.0),
        "MLP": MLPRegressor(hidden_layer_sizes=(64, 32), max_iter=1000,
                            random_state=42, early_stopping=True,
                            learning_rate_init=1e-3),
        "RandomForest": RandomForestRegressor(n_estimators=100, random_state=42),
    }

    results = {}
    for name, model in models.items():
        model.fit(X_train_s, y_train_s)
        y_pred_s = model.predict(X_test_s)
        y_pred = y_scaler.inverse_transform(y_pred_s.reshape(-1, 1)).ravel()
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        results[name] = {"rmse": rmse, "r2": r2, "pred": y_pred}
        print(f"  {label} {name:15s}: RMSE={rmse:.3f}, R²={r2:.4f}")

    return results


def main():
    print("=" * 60)
    print("SVD-based Virtual Metrology from Full OES Spectrum")
    print("(Dailey et al., IEEE TSM 2024 — inspired)")
    print("=" * 60)

    n_wafers = 400
    oes_data, cd_values, wavelengths, times = generate_oes_dataset(n_wafers=n_wafers)
    print(f"Dataset: {n_wafers} wafers, OES shape per wafer: {oes_data[0].shape}")

    n_train = 300
    oes_train, oes_test = oes_data[:n_train], oes_data[n_train:]
    cd_train, cd_test = cd_values[:n_train], cd_values[n_train:]

    print(f"\n--- SVD Feature Extraction ---")
    svd_features, svd_model, scaler = extract_svd_features(oes_train, n_components=15)
    oes_test_flat = oes_test.reshape(len(oes_test), -1)
    svd_test = svd_model.transform(scaler.transform(oes_test_flat))

    print(f"\n--- Hand-crafted Feature Extraction ---")
    hc_train = extract_handcrafted_features(oes_train, wavelengths)
    hc_test = extract_handcrafted_features(oes_test, wavelengths)
    print(f"  {hc_train.shape[1]} hand-crafted features")

    print(f"\n--- Models with SVD Features ---")
    svd_results = train_and_evaluate(svd_features, cd_train, svd_test, cd_test, "[SVD]")

    print(f"\n--- Models with Hand-crafted Features ---")
    hc_results = train_and_evaluate(hc_train, cd_train, hc_test, cd_test, "[HC] ")

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    for i, name in enumerate(["Ridge", "MLP", "RandomForest"]):
        ax = axes[i]
        ax.scatter(cd_test, svd_results[name]["pred"], alpha=0.6, s=20,
                   label=f"SVD (R²={svd_results[name]['r2']:.3f})")
        ax.scatter(cd_test, hc_results[name]["pred"], alpha=0.6, s=20,
                   marker="^", label=f"HC (R²={hc_results[name]['r2']:.3f})")
        lim = [cd_test.min() - 5, cd_test.max() + 5]
        ax.plot(lim, lim, "k--", lw=1)
        ax.set_xlabel("Actual CD")
        ax.set_ylabel("Predicted CD")
        ax.set_title(name)
        ax.legend(fontsize=8)
        ax.set_aspect("equal")

    plt.suptitle("Virtual Metrology: SVD vs Hand-crafted OES Features", fontsize=13)
    plt.tight_layout()
    plt.savefig("oes_virtual_metrology_2.png", dpi=150)
    print("\nFigure saved: oes_virtual_metrology_2.png")
    print("Done.")


if __name__ == "__main__":
    main()
