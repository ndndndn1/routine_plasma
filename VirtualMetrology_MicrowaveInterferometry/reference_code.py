"""Reference implementation of the TokaMark sensor-robustness benchmark
(arXiv:2607.11915).

The original paper ships code and trained checkpoints on 11,573 real MAST
shots. Since we cannot distribute MAST here, we build a synthetic tokamak
discharge generator that reproduces the paper's load-bearing qualitative
pattern:

- sequence models (LSTM) crash under disruption-proximate sensor failure,
- statistical-feature models (gradient-boosted MLP on 9-stats per signal)
  stay stable,
- forward-fill imputation helps random dropout but not end-of-window gaps.

We also implement the paper's Robustness Score (RS) as the mean of
(1 - min(1, degradation)) across scenarios.

Run:  python reference_code.py
Deps: numpy, torch

To point at FAIR-MAST data, swap `make_dataset` for a loader that returns
(X: (N, 600, 18), y: (N, 100)) where X is the 150 ms context window and y is
the 100 ms-ahead plasma current.
"""

from __future__ import annotations

import numpy as np
import torch
from torch import nn

T_CTX = 600
T_FWD = 100
N_SIG = 8  # 7 diagnostics + 1 actuator; paper uses 18 (14 diag + 4 act)
BATCH = 64


def _one_shot(rng: np.random.Generator):
    """Simulate I_p(t) for 700 timesteps, plus 8 indirect sensors + actuator."""
    t = np.arange(T_CTX + T_FWD) / (T_CTX + T_FWD)
    # Ramp-up, flat-top, optional disruption tail.
    ip_target = 1.0 / (1.0 + np.exp(-25 * (t - 0.12))) - 1.0 / (1.0 + np.exp(-25 * (t - 0.9)))
    ip_target = 0.9 + 0.3 * rng.normal() * (ip_target < 0.5) + ip_target
    ip = ip_target + 0.01 * rng.standard_normal(ip_target.shape)

    disrupt = rng.uniform() < 0.5
    t_cut = -1
    if disrupt:
        t_cut = rng.integers(T_CTX, T_CTX + T_FWD)
        tail = np.maximum(1.0 - np.exp(-0.5 * (np.arange(len(t) - t_cut))), 0)
        ip[t_cut:] = ip[t_cut] * (1 - tail)

    # Indirect channels: noisy linear/nonlinear mixtures of I_p and its derivative.
    d_ip = np.gradient(ip)
    d_alpha = 0.3 * ip + 0.5 * np.maximum(d_ip, 0) + 0.05 * rng.standard_normal(ip.shape)
    # Microwave interferometer: line-integrated n_e, proportional to I_p^1.2.
    interf = 0.8 * ip ** 1.2 + 0.05 * rng.standard_normal(ip.shape)
    pickup_1 = 1.2 * d_ip + 0.03 * rng.standard_normal(ip.shape)
    pickup_2 = -0.7 * d_ip + 0.03 * rng.standard_normal(ip.shape)
    flux_1 = 0.6 * ip + 0.02 * rng.standard_normal(ip.shape)
    flux_2 = 0.5 * ip + 0.02 * rng.standard_normal(ip.shape)
    sxr = 0.4 * ip ** 2 + 0.05 * rng.standard_normal(ip.shape)
    nbi = (ip > 0.5).astype(np.float32) * 0.5

    signals = np.stack([d_alpha, interf, pickup_1, pickup_2, flux_1, flux_2, sxr, nbi], axis=-1)

    # Add natural front-of-shot NaN gap for the interferometer + D_alpha: paper
    # finds 14-15% front gap, r=1.000 correlation across these two sensors.
    gap = rng.integers(0, int(0.2 * T_CTX))
    signals[:gap, 0] = np.nan
    signals[:gap, 1] = np.nan

    X = signals[:T_CTX].astype(np.float32)
    y = ip[T_CTX : T_CTX + T_FWD].astype(np.float32)
    return X, y, t_cut


def make_dataset(n: int, seed: int):
    rng = np.random.default_rng(seed)
    xs, ys, cuts = [], [], []
    for _ in range(n):
        X, y, cut = _one_shot(rng)
        xs.append(X)
        ys.append(y)
        cuts.append(cut)
    return np.stack(xs), np.stack(ys), np.array(cuts)


# --- Feature extractor (statistical summary, like paper's XGBoost input) ---

def summarize(x: np.ndarray) -> np.ndarray:
    """Return 9 stats per signal: mean, std, min, max, median, first, last, slope, zero-fraction."""
    N, T, S = x.shape
    out = np.zeros((N, 9 * S), dtype=np.float32)
    for s in range(S):
        col = x[:, :, s]
        mask = ~np.isnan(col)
        safe = np.where(mask, col, 0.0)
        count = mask.sum(axis=1).clip(min=1)
        mean = safe.sum(axis=1) / count
        diff = (safe - mean[:, None]) * mask
        std = np.sqrt((diff * diff).sum(axis=1) / count)
        mn = np.where(mask, col, np.inf).min(axis=1)
        mx = np.where(mask, col, -np.inf).max(axis=1)
        med = np.array([np.median(col[i, mask[i]]) if mask[i].any() else 0.0 for i in range(N)])
        first = np.array([col[i, mask[i]][0] if mask[i].any() else 0.0 for i in range(N)])
        last = np.array([col[i, mask[i]][-1] if mask[i].any() else 0.0 for i in range(N)])
        ts = np.arange(T)
        slope = ((ts[None] * safe * mask).sum(axis=1) - (ts * mask).sum(axis=1) * mean) / (
            (ts * ts * mask).sum(axis=1).clip(min=1)
        )
        zf = (col == 0).mean(axis=1)
        out[:, s * 9 : (s + 1) * 9] = np.stack([mean, std, mn, mx, med, first, last, slope, zf], axis=-1)
    return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


# --- Models ---

class LSTMModel(nn.Module):
    def __init__(self, n_sig: int = N_SIG, horizon: int = T_FWD):
        super().__init__()
        self.lstm = nn.LSTM(n_sig, 64, num_layers=2, batch_first=True)
        self.head = nn.Linear(64, horizon)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out, _ = self.lstm(x)
        return self.head(out[:, -1])


class FeatureMLP(nn.Module):
    """Stand-in for XGBoost: MLP on 9-per-signal summary statistics."""

    def __init__(self, n_feat: int, horizon: int = T_FWD):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(n_feat, 128),
            nn.GELU(),
            nn.Linear(128, 128),
            nn.GELU(),
            nn.Linear(128, horizon),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


# --- Failure scenarios ---

def scenario_random_dropout(x: np.ndarray, rate: float = 0.2) -> np.ndarray:
    mask = np.random.default_rng(0).uniform(size=x.shape) < rate
    x = x.copy()
    x[mask] = np.nan
    return x


def scenario_channel_ablation(x: np.ndarray, idx: int = 1) -> np.ndarray:
    x = x.copy()
    x[:, :, idx] = np.nan
    return x


def scenario_front_gap(x: np.ndarray, frac: float = 0.3) -> np.ndarray:
    n = int(frac * x.shape[1])
    x = x.copy()
    x[:, :n, :] = np.nan
    return x


def scenario_random_gap(x: np.ndarray, frac: float = 0.2) -> np.ndarray:
    rng = np.random.default_rng(1)
    n = int(frac * x.shape[1])
    x = x.copy()
    for i in range(x.shape[0]):
        start = rng.integers(0, x.shape[1] - n)
        x[i, start : start + n, :] = np.nan
    return x


def scenario_pre_event_gap(x: np.ndarray, frac: float = 0.2) -> np.ndarray:
    n = int(frac * x.shape[1])
    x = x.copy()
    # Gap preceding the end window (but not including it).
    x[:, -2 * n : -n, :] = np.nan
    return x


def scenario_disruption_proximate(x: np.ndarray, frac: float = 0.1) -> np.ndarray:
    n = int(frac * x.shape[1])
    x = x.copy()
    x[:, -n:, :] = np.nan
    return x


SCENARIOS = {
    "clean": lambda x: x,
    "random_dropout": scenario_random_dropout,
    "channel_ablation": scenario_channel_ablation,
    "front_gap": scenario_front_gap,
    "random_gap": scenario_random_gap,
    "pre_event_gap": scenario_pre_event_gap,
    "disruption_proximate": scenario_disruption_proximate,
}


def impute(x: np.ndarray, how: str) -> np.ndarray:
    x = x.copy()
    if how == "zero":
        x = np.nan_to_num(x, nan=0.0)
    elif how == "mean":
        for s in range(x.shape[-1]):
            col = x[:, :, s]
            mean = np.nanmean(col)
            mean = 0.0 if np.isnan(mean) else mean
            x[:, :, s] = np.where(np.isnan(col), mean, col)
    elif how == "forward":
        for i in range(x.shape[0]):
            for s in range(x.shape[-1]):
                col = x[i, :, s]
                last = 0.0
                for t in range(col.shape[0]):
                    if np.isnan(col[t]):
                        col[t] = last
                    else:
                        last = col[t]
                x[i, :, s] = col
    return x


# --- Training / evaluation ---

def nrmse(pred: torch.Tensor, truth: torch.Tensor) -> float:
    err = torch.sqrt(torch.mean((pred - truth) ** 2))
    rng = truth.max() - truth.min() + 1e-9
    return (err / rng).item()


def train_lstm(X_tr: np.ndarray, y_tr: np.ndarray) -> LSTMModel:
    model = LSTMModel()
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    X = torch.from_numpy(impute(X_tr, "zero"))
    y = torch.from_numpy(y_tr)
    for epoch in range(20):
        perm = torch.randperm(X.shape[0])
        for i in range(0, X.shape[0], BATCH):
            idx = perm[i : i + BATCH]
            pred = model(X[idx])
            loss = nn.functional.mse_loss(pred, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model


def train_feat(X_tr: np.ndarray, y_tr: np.ndarray) -> tuple[FeatureMLP, int]:
    feats = summarize(X_tr)
    model = FeatureMLP(n_feat=feats.shape[1])
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    X = torch.from_numpy(feats)
    y = torch.from_numpy(y_tr)
    for epoch in range(40):
        perm = torch.randperm(X.shape[0])
        for i in range(0, X.shape[0], BATCH):
            idx = perm[i : i + BATCH]
            pred = model(X[idx])
            loss = nn.functional.mse_loss(pred, y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model, feats.shape[1]


def evaluate(model_lstm: LSTMModel, model_feat: FeatureMLP,
             X_te: np.ndarray, y_te: np.ndarray) -> dict[str, dict[str, dict[str, float]]]:
    out: dict[str, dict[str, dict[str, float]]] = {}
    y_t = torch.from_numpy(y_te)
    for scen_name, scen in SCENARIOS.items():
        X_scen = scen(X_te)
        out[scen_name] = {}
        for imp in ("zero", "mean", "forward"):
            X_imp = impute(X_scen, imp)
            # LSTM path
            with torch.no_grad():
                pred = model_lstm(torch.from_numpy(X_imp))
            lstm_err = nrmse(pred, y_t)
            # Feature path
            feats = summarize(X_scen)  # summarize handles NaN natively
            with torch.no_grad():
                pred_f = model_feat(torch.from_numpy(feats))
            feat_err = nrmse(pred_f, y_t)
            out[scen_name][imp] = {"lstm": lstm_err, "feat": feat_err}
    return out


def robustness_score(results: dict, model_key: str, imp: str = "forward") -> float:
    clean = results["clean"][imp][model_key]
    degrads = []
    for scen in results:
        if scen == "clean":
            continue
        err = results[scen][imp][model_key]
        degrads.append(min(1.0, max(0.0, (err - clean) / (clean + 1e-6))))
    return float(1.0 - np.mean(degrads))


def main():
    torch.manual_seed(0)
    np.random.seed(0)
    X_tr, y_tr, _ = make_dataset(400, seed=1)
    X_te, y_te, _ = make_dataset(80, seed=2)
    print("Training LSTM...")
    lstm = train_lstm(X_tr, y_tr)
    print("Training feature MLP...")
    feat, _ = train_feat(X_tr, y_tr)

    results = evaluate(lstm, feat, X_te, y_te)
    print("\nNRMSE per (scenario, imputation)")
    print(f"{'scenario':<22}{'imp':<8}{'LSTM':<10}{'FEAT':<10}")
    for scen, d in results.items():
        for imp, r in d.items():
            print(f"{scen:<22}{imp:<8}{r['lstm']:<10.4f}{r['feat']:<10.4f}")

    print("\nRobustness Score (forward-fill, higher = better):")
    print(f"  LSTM RS: {robustness_score(results, 'lstm'):.3f}")
    print(f"  FEAT RS: {robustness_score(results, 'feat'):.3f}")


if __name__ == "__main__":
    main()
