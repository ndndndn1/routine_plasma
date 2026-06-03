"""
Reference implementation of the core idea of
  Kim (2025), "Robust Extraction of Electron Energy Probability Function
  via Neural Network-Based Smoothing", arXiv:2503.23643.

Pipeline:
  1.  Define EEPFs f(eps) for Maxwellian and bi-Maxwellian populations.
  2.  Forward model: integrate Druyvesteyn's relation to synthesize a noisy
      Langmuir-probe electron current I(V).
  3.  Train a small 1-D CNN to denoise I(V).
  4.  Recover f(eps) from the smoothed d^2 I / d V^2 (Druyvesteyn inversion).
  5.  Compare against a Savitzky-Golay baseline.

No external data is needed and no GPU is required (~30 s on CPU).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn


# ------------------------- physical constants ------------------------- #
E_CHARGE = 1.602_176_634e-19   # C
M_E = 9.109_383_7e-31          # kg
K_B = 1.380_649e-23            # J/K
EV = E_CHARGE                  # 1 eV in J


# ------------------------- EEPF samplers ------------------------------ #
def maxwell_eepf(eps_eV: np.ndarray, Te_eV: float) -> np.ndarray:
    """Maxwellian EEPF f(eps) [eV^-3/2], normalised to integral 1 (in eps^1/2 sense)."""
    norm = 2.0 / math.sqrt(math.pi) * Te_eV ** (-1.5)
    return norm * np.exp(-eps_eV / Te_eV)


def bi_maxwell_eepf(eps_eV: np.ndarray, Tc: float, Th: float, frac_hot: float) -> np.ndarray:
    return (1.0 - frac_hot) * maxwell_eepf(eps_eV, Tc) + frac_hot * maxwell_eepf(eps_eV, Th)


# ----------------- forward model: EEPF -> I_e(V) ---------------------- #
def forward_current(eepf_func, V_grid_V: np.ndarray, V_plasma_V: float,
                    n_e: float, A_probe_m2: float) -> np.ndarray:
    """Druyvesteyn forward operator.

    I_e(V) = e A n_e * integral_{0}^{eps_max} sqrt(2 eps / m_e) * f(eps) * eps d eps
             with eps_max = e (V_plasma - V).

    Here we use the equivalent form
      I_e(V) = e A n_e sqrt(2/m_e) * integral_0^{eps_max} sqrt(eps) * F(eps) deps
    where F(eps) = eps * f(eps) is the EEDF (for current you weight by velocity).
    """
    I = np.zeros_like(V_grid_V)
    for i, V in enumerate(V_grid_V):
        eps_max_J = E_CHARGE * (V_plasma_V - V)
        if eps_max_J <= 0:
            I[i] = 0.0
            continue
        # integrate in eV for numerical sanity, convert at the end
        eps_eV = np.linspace(1e-3, eps_max_J / EV, 256)
        f = eepf_func(eps_eV)
        # integrand: sqrt(2 eps / m_e) * eps * f(eps), eps in J
        eps_J = eps_eV * EV
        integrand = np.sqrt(2.0 * eps_J / M_E) * eps_J * f
        # f is given per (eV)^(3/2); convert deps_J: dx = deps_eV * EV
        I[i] = E_CHARGE * A_probe_m2 * n_e * np.trapezoid(integrand, eps_J)
    return I


# ----------------------- synthetic dataset ---------------------------- #
def make_dataset(n_samples: int, V_grid_V: np.ndarray, V_plasma_V: float,
                 rng: np.random.Generator):
    X_noisy = np.empty((n_samples, V_grid_V.size), dtype=np.float32)
    Y_clean = np.empty_like(X_noisy)
    eepf_truth = np.empty((n_samples, 128), dtype=np.float32)
    eps_eV_eval = np.linspace(0.1, V_plasma_V * 0.95, 128)

    for k in range(n_samples):
        if rng.random() < 0.5:
            Te = rng.uniform(1.5, 5.0)
            eepf_func = lambda eps, Te=Te: maxwell_eepf(eps, Te)
        else:
            Tc = rng.uniform(0.8, 2.0)
            Th = rng.uniform(4.0, 9.0)
            fh = rng.uniform(0.05, 0.30)
            eepf_func = lambda eps, Tc=Tc, Th=Th, fh=fh: bi_maxwell_eepf(eps, Tc, Th, fh)

        n_e = rng.uniform(1e15, 1e16)            # m^-3
        A = 1e-6                                  # m^2  (1 mm^2 disc)
        I_clean = forward_current(eepf_func, V_grid_V, V_plasma_V, n_e, A)
        scale = np.max(np.abs(I_clean)) + 1e-30
        I_clean_n = I_clean / scale

        noise_lvl = rng.uniform(0.005, 0.03)
        noise = rng.normal(0.0, noise_lvl, size=I_clean.size).astype(np.float32)
        I_noisy_n = I_clean_n + noise

        X_noisy[k] = I_noisy_n
        Y_clean[k] = I_clean_n
        eepf_truth[k] = eepf_func(eps_eV_eval)

    return X_noisy, Y_clean, eepf_truth, eps_eV_eval


# --------------------------- 1-D CNN ---------------------------------- #
class Smoother(nn.Module):
    def __init__(self, ch=24):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv1d(1, ch, 9, padding=4), nn.GELU(),
            nn.Conv1d(ch, ch, 9, padding=4), nn.GELU(),
            nn.Conv1d(ch, ch, 9, padding=4), nn.GELU(),
            nn.Conv1d(ch, 1, 9, padding=4),
        )

    def forward(self, x):
        return self.net(x)


# --------------- Savitzky-Golay baseline (no scipy dep) --------------- #
def savgol(y: np.ndarray, win: int = 21, order: int = 3) -> np.ndarray:
    half = win // 2
    x = np.arange(-half, half + 1)
    A = np.vander(x, order + 1, increasing=True)
    coeffs = np.linalg.pinv(A.T @ A) @ A.T          # (order+1, win)
    h = coeffs[0]                                   # smoothing filter
    out = np.convolve(y, h[::-1], mode="same")
    return out


# ------------------ Druyvesteyn inversion ----------------------------- #
def druyvesteyn(V: np.ndarray, I_smoothed: np.ndarray, V_plasma: float):
    dV = V[1] - V[0]
    d2I = np.gradient(np.gradient(I_smoothed, dV), dV)
    eps_eV = (V_plasma - V)
    keep = eps_eV > 0
    eps_eV = eps_eV[keep]
    d2I = d2I[keep]
    # Druyvesteyn f(eps) ~ d2I/dV^2 * sqrt(eps); discard normalisation here.
    f = np.where(d2I > 0, d2I * np.sqrt(eps_eV), 0.0)
    if f.max() > 0:
        f = f / np.trapezoid(f, eps_eV)
    order = np.argsort(eps_eV)
    return eps_eV[order], f[order]


# ----------------------------- driver --------------------------------- #
def main():
    torch.manual_seed(0)
    rng = np.random.default_rng(0)

    V_plasma = 12.0                       # V
    V_grid = np.linspace(-5.0, 11.5, 128)

    print("Synthesising training set ...")
    Xn_tr, Yc_tr, _, _ = make_dataset(384, V_grid, V_plasma, rng)
    Xn_te, Yc_te, eepf_tr, eps_eval = make_dataset(32, V_grid, V_plasma, rng)

    Xn_tr_t = torch.from_numpy(Xn_tr).unsqueeze(1)
    Yc_tr_t = torch.from_numpy(Yc_tr).unsqueeze(1)
    Xn_te_t = torch.from_numpy(Xn_te).unsqueeze(1)

    model = Smoother(ch=32)
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)

    def loss_fn(pred, target):
        # weight the second-derivative residual, since EEPF ~ d^2 I / d V^2
        d2_pred = pred[:, :, 2:] - 2 * pred[:, :, 1:-1] + pred[:, :, :-2]
        d2_tgt  = target[:, :, 2:] - 2 * target[:, :, 1:-1] + target[:, :, :-2]
        return ((pred - target) ** 2).mean() + 50.0 * ((d2_pred - d2_tgt) ** 2).mean()

    print("Training 1-D CNN smoother ...")
    for ep in range(1500):
        opt.zero_grad()
        # online noise augmentation: re-noise from the clean targets each step
        sigma = 0.005 + 0.025 * torch.rand(Yc_tr_t.shape[0], 1, 1)
        Xn = Yc_tr_t + sigma * torch.randn_like(Yc_tr_t)
        pred = model(Xn)
        loss = loss_fn(pred, Yc_tr_t)
        loss.backward()
        opt.step()
        if (ep + 1) % 300 == 0:
            print(f"  epoch {ep + 1:4d}  loss = {loss.item():.3e}")

    model.eval()
    with torch.no_grad():
        Yc_pred = model(Xn_te_t).squeeze(1).numpy()

    err_nn = 0.0
    err_sg = 0.0
    for i in range(Xn_te.shape[0]):
        # NN smoothing
        eps_nn, f_nn = druyvesteyn(V_grid, Yc_pred[i], V_plasma)
        f_nn_on_eval = np.interp(eps_eval, eps_nn, f_nn)
        # SG baseline
        I_sg = savgol(Xn_te[i], win=21, order=3)
        eps_sg, f_sg = druyvesteyn(V_grid, I_sg, V_plasma)
        f_sg_on_eval = np.interp(eps_eval, eps_sg, f_sg)
        # normalise truth to integrate to 1 over [0.1, eps_max]
        f_true = eepf_tr[i]
        f_true = f_true / max(np.trapezoid(f_true, eps_eval), 1e-30)
        err_nn += np.sqrt(np.mean((f_nn_on_eval - f_true) ** 2))
        err_sg += np.sqrt(np.mean((f_sg_on_eval - f_true) ** 2))

    err_nn /= Xn_te.shape[0]
    err_sg /= Xn_te.shape[0]
    print(f"\n  mean EEPF RMSE  |  NN-smoother = {err_nn:.4e}   "
          f"Savitzky-Golay = {err_sg:.4e}   "
          f"ratio = {err_sg / max(err_nn, 1e-30):.2f}x")


if __name__ == "__main__":
    main()
