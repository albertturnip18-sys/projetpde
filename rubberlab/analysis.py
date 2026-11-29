# -*- coding: utf-8 -*-
"""Analisis data: metode paper (puncak semi-log, fit persamaan 9), energi, dan fitting ke data."""
from __future__ import annotations

from typing import NamedTuple, Sequence

import numpy as np
from scipy.optimize import curve_fit, least_squares
from scipy.signal import find_peaks

from .config import G, Config, modify
from .simulate import Result, simulate


class PeakFit(NamedTuple):
    gamma: float        # laju peluruhan amplitudo [1/s] (regresi semi-log, Gambar 4 paper)
    omega: float        # frekuensi sudut dari periode puncak awal [rad/s]
    t_peaks: np.ndarray
    a_peaks: np.ndarray


def peaks_gamma_omega(t: np.ndarray, a: np.ndarray, rel: float = 0.03, floor: float = 0.01,
                      n_first: int = 6, min_period: float = 0.35) -> PeakFit:
    """Puncak positif a(t) -> gamma dari ln(a_peak) vs t, omega dari rata-rata periode n_first puncak awal."""
    dt = t[1] - t[0]
    thr = max(rel * float(np.max(a)), floor)
    idx, _ = find_peaks(a, height=thr, distance=max(int(min_period / dt), 1))
    if len(idx) < 4:
        return PeakFit(np.nan, np.nan, t[idx], a[idx])
    # interpolasi parabola 3 titik -> waktu & tinggi puncak sub-sampel (lebih halus dari dt)
    y0, y1, y2 = a[idx - 1], a[idx], a[idx + 1]
    den = y0 - 2 * y1 + y2
    delta = np.where(np.abs(den) > 1e-15, 0.5 * (y0 - y2) / den, 0.0)
    tp = t[idx] + delta * dt
    ap = y1 - 0.25 * (y0 - y2) * delta
    slope, _ = np.polyfit(tp, np.log(ap), 1)
    omega = 2 * np.pi / np.mean(np.diff(tp[:n_first]))
    return PeakFit(-slope, omega, tp, ap)


def a_damped(t, A, g, w, phi):
    """Persamaan (9) paper: a(t) = A e^{-g t}[(g^2-w^2) cos(wt+phi) + 2 g w sin(wt+phi)]."""
    return A * np.exp(-g * t) * ((g ** 2 - w ** 2) * np.cos(w * t + phi)
                                 + 2 * g * w * np.sin(w * t + phi))


def fit_eq9(t, a, A0, omega_guess, gamma_guess=0.35):
    """Fit nonlinear persamaan (9) (Gambar 5 paper). Mengembalikan (parameter, galat standar)."""
    popt, pcov = curve_fit(a_damped, t, a, p0=[-A0, gamma_guess, omega_guess, 0.0], maxfev=20000)
    return popt, np.sqrt(np.diag(pcov))


def mechanical_energy(res: Result) -> dict:
    """
    Energi mekanik tersimpan. Hanya konstan jika tidak ada disipasi (visco none, hysteresis off,
    drag off). Komponen: kinetik, potensial gravitasi, regangan elastik, cabang Maxwell, puntir.
    Cabang Bouc-Wen tidak dimasukkan (tidak punya fungsi energi sederhana).
    """
    M = res.model
    T = len(res.t)
    v2 = np.einsum("ij,ij->i", res.v, res.v)
    ke = 0.5 * M.m_eff * v2
    if M.rigid:
        ke += 0.5 * np.einsum("ij,j,ij->i", res.w, M.I, res.w)
    pe = M.m * G * res.r[:, 2]
    el = np.array([M.W_el(L) if e > 0 else 0.0 for L, e in zip(res.L, res.e)])
    mx = np.zeros(T)
    if M.kind == "maxwell":
        ep = np.maximum(res.e, 0.0)[:, None]
        mx = 0.5 * np.sum(M.kbr * (ep - res.s) ** 2, axis=1)
    tor = 0.5 * M.kappa * res.psi ** 2 if M.rigid else np.zeros(T)
    return dict(kinetic=ke, gravity=pe, elastic=el, maxwell=mx, torsion=tor,
                total=ke + pe + el + mx + tor)


# ----------------------------------------------------------------------------
# Fitting ke data eksperimen (misal CSV phyphox)
# ----------------------------------------------------------------------------
def _apply(cfg: Config, name: str, value: float) -> Config:
    if name == "gamma":
        return modify(cfg, **({"visco__gamma_kv": value} if cfg.visco.kind == "kv"
                              else {"visco__gamma_target": value}))
    if name == "k_static":
        return modify(cfg, band__k_static=value)
    if name == "L0":
        return modify(cfg, band__L0=value)
    raise KeyError(name)


def fit_to_data(t: np.ndarray, a: np.ndarray, cfg: Config,
                free: Sequence[str] = ("A0", "gamma", "k_static"), n_peaks: int = 12,
                A0_guess: float = None, bounds: dict = None) -> dict:
    """
    Fit parameter model ke percepatan vertikal terukur (a(t) mulai saat dilepas, tanpa g).
    Yang dicocokkan adalah fitur puncak: ln(tinggi puncak) dan selang waktu antar puncak.
    Fitur ini tidak sensitif terhadap fase/offset waktu sehingga fit lebih stabil.
    free ⊂ {"A0", "gamma", "k_static", "L0"}.
    """
    pk = peaks_gamma_omega(t, a)
    if len(pk.t_peaks) < 4:
        raise ValueError("data terlalu sedikit puncak untuk difit")
    K = min(n_peaks, len(pk.t_peaks))
    d_amp, d_per = np.log(pk.a_peaks[:K]), np.diff(pk.t_peaks[:K])
    t_end = pk.t_peaks[K - 1] + 1.0

    from .model import build_model
    M0 = build_model(cfg)
    x0_map = {"A0": A0_guess or float(pk.a_peaks[0] / M0.omega0 ** 2),
              "gamma": float(pk.gamma if np.isfinite(pk.gamma) else 0.35),
              "k_static": cfg.band.k_static, "L0": cfg.band.L0}
    default_bounds = {"A0": (1e-3, 0.09), "gamma": (0.02, 3.0),
                      "k_static": (10.0, 120.0), "L0": (0.03, 0.4)}
    bnds = {**default_bounds, **(bounds or {})}
    x0 = np.array([x0_map[k] for k in free])
    lo = np.array([bnds[k][0] for k in free])
    hi = np.array([bnds[k][1] for k in free])

    def build(x):
        c, A0 = cfg, x0_map["A0"]
        for name, val in zip(free, x):
            if name == "A0":
                A0 = val
            else:
                c = _apply(c, name, val)
        return c, A0

    def resid(x):
        try:
            c, A0 = build(x)
            res = simulate(c, A0=A0, t_end=t_end, rtol=1e-7, atol=1e-9)
            ps = peaks_gamma_omega(res.t, res.az)
            na = len(ps.a_peaks)
            r_amp = np.full(K, 1e2)
            r_per = np.full(K - 1, 1e2)
            k = min(na, K)
            r_amp[:k] = (np.log(ps.a_peaks[:k]) - d_amp[:k]) / 0.05
            kk = min(na - 1, K - 1)
            if kk > 0:
                r_per[:kk] = (np.diff(ps.t_peaks[:k])[:kk] - d_per[:kk]) / 0.01
            return np.concatenate([r_amp, r_per])
        except Exception:
            return np.full(2 * K - 1, 1e3)

    sol = least_squares(resid, x0, bounds=(lo, hi), x_scale=np.maximum(np.abs(x0), 1e-3),
                        diff_step=1e-2)
    cfg_fit, A0_fit = build(sol.x)
    return dict(params=dict(zip(free, map(float, sol.x))), cfg=cfg_fit, A0=A0_fit,
                cost=float(sol.cost), success=bool(sol.success), n_peaks=K)
