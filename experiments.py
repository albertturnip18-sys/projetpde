# -*- coding: utf-8 -*-
"""
Eksperimen virtual (matplotlib). Tiap fungsi: menjalankan simulasi, menyimpan PNG ke `out`,
dan mengembalikan dict angka ringkas. Dipanggil oleh run_experiments.py.
"""
from __future__ import annotations

import os
from dataclasses import replace

import numpy as np
from scipy.integrate import solve_ivp

from . import config as C
from .analysis import a_damped, fit_eq9, peaks_gamma_omega
from .dynamics import rhs
from .model import build_model, tune_L0_for_resonance
from .simulate import initial_state, simulate


def _plt():
    import matplotlib.pyplot as plt
    return plt


def _save(fig, out, name):
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, name)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    _plt().close(fig)
    return path


# ----------------------------------------------------------------------------
def exp_validate(out):
    """Replikasi paper: linear + Kelvin-Voigt, m = 440 g."""
    plt = _plt()
    cfg = C.paper_config()
    res = simulate(cfg, A0=0.02, t_end=15)
    M = res.model
    g = M.beta_kv / (2 * M.m_eff)
    w = np.sqrt(M.omega0 ** 2 - g ** 2)
    phi = -np.arctan(g / w)
    pk = peaks_gamma_omega(res.t, res.az)
    popt, _ = fit_eq9(res.t, res.az, 0.02, M.omega0)

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(res.t, res.az, "k.", ms=2, label="simulasi")
    ax[0].plot(res.t, a_damped(res.t, -0.02 / np.cos(phi), g, w, phi), "r-", lw=1, label="pers. (9)")
    ax[0].set(xlabel="t (s)", ylabel="a (m/s$^2$)", title="Replikasi Gbr. 3/5 paper")
    ax[0].legend()
    ax[1].semilogy(pk.t_peaks, pk.a_peaks, "ko", label="puncak")
    ax[1].semilogy(pk.t_peaks, pk.a_peaks[0] * np.exp(-pk.gamma * (pk.t_peaks - pk.t_peaks[0])), "r-",
                   label=f"fit $\\gamma$={pk.gamma:.3f}")
    ax[1].set(xlabel="t (s)", ylabel="$a_{max}$ (m/s$^2$)", title="Semi-log (Gbr. 4 paper)")
    ax[1].legend()
    _save(fig, out, "01_validasi_paper.png")
    return dict(omega0=M.omega0, gamma_in=g, gamma_peaks=pk.gamma, fit_gamma=popt[1], fit_omega=popt[2],
                paper=dict(omega0=9.94, gamma_semilog=0.352, gamma_fit=0.368, omega_fit=9.725))


def exp_ablation(out, A0=0.03, t_end=15):
    """Kontribusi tiap fisika tambahan terhadap a(t), omega, gamma."""
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
    rows = {}
    for name, cfg in C.ablation_ladder().items():
        res = simulate(cfg, A0=A0, t_end=t_end)
        pk = peaks_gamma_omega(res.t, res.az)
        ax[0].plot(res.t, res.az, lw=0.8, label=name)
        ax[1].semilogy(pk.t_peaks, pk.a_peaks, "o-", ms=3, lw=0.6, label=f"{name} ($\\gamma$={pk.gamma:.2f})")
        rows[name] = dict(omega=pk.omega, gamma=pk.gamma)
    ax[0].set(xlabel="t (s)", ylabel="a (m/s$^2$)", title=f"Percepatan vertikal, A0 = {A0*1e3:.0f} mm")
    ax[1].set(xlabel="t (s)", ylabel="$a_{max}$ (m/s$^2$)", title="Peluruhan puncak")
    ax[0].legend(fontsize=7)
    ax[1].legend(fontsize=7)
    _save(fig, out, "02_ablation.png")
    return rows


def exp_amplitude(out):
    """omega dan gamma vs amplitudo awal untuk model-model pada tangga ablation."""
    plt = _plt()
    A0s = np.linspace(0.005, 0.06, 12)
    ladder = C.ablation_ladder()
    pick = ["S0 paper (linear + KV)", "S1 + hiperelastik", "S3 + histeresis Bouc-Wen"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    data = {}
    for name in pick:
        W, Gm = [], []
        for A0 in A0s:
            res = simulate(ladder[name], A0=A0, t_end=10)
            pk = peaks_gamma_omega(res.t, res.az, rel=0.02)
            W.append(pk.omega)
            Gm.append(pk.gamma)
        ax[0].plot(A0s * 1e3, W, "o-", label=name)
        ax[1].plot(A0s * 1e3, Gm, "o-", label=name)
        data[name] = dict(omega=W, gamma=Gm)
    ax[0].set(xlabel="A0 (mm)", ylabel="$\\omega$ (rad/s)", title="Frekuensi vs amplitudo")
    ax[1].set(xlabel="A0 (mm)", ylabel="$\\gamma$ (1/s)", title="Redaman vs amplitudo")
    ax[0].legend(fontsize=8)
    _save(fig, out, "03_sweep_amplitudo.png")
    return data


def exp_mass(out):
    plt = _plt()
    ms = np.linspace(0.265, 0.700, 9)
    cfg = C.extended_config()
    W, Gm = [], []
    for m in ms:
        res = simulate(C.modify(cfg, body__mass=float(m)), A0=0.02, t_end=12)
        pk = peaks_gamma_omega(res.t, res.az, rel=0.02)
        W.append(pk.omega)
        Gm.append(pk.gamma)
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    ax[0].plot(ms * 1e3, W, "ko", label="simulasi (model lengkap)")
    mm = np.linspace(ms[0], ms[-1], 100)
    ax[0].plot(mm * 1e3, np.sqrt(43.5 / mm), "r-", label="$\\sqrt{k/m}$")
    ax[1].plot(ms * 1e3, Gm, "bo-")
    ax[0].set(xlabel="m (g)", ylabel="$\\omega$ (rad/s)", title="Frekuensi vs massa")
    ax[1].set(xlabel="m (g)", ylabel="$\\gamma$ (1/s)", title="Redaman vs massa")
    ax[0].legend()
    _save(fig, out, "04_sweep_massa.png")
    return dict(m=ms.tolist(), omega=W, gamma=Gm)


def drive_amplitude(cfg, F0, Omega, t_end=40.0):
    """Amplitudo z steady-state [m] pada gaya penggerak F0 cos(Omega t)."""
    M = build_model(C.modify(cfg, drive__F0=F0, drive__Omega=Omega))
    tt = np.arange(0, t_end, 0.01)
    sol = solve_ivp(rhs, (0, t_end), initial_state(M, 0.0), t_eval=tt, args=(M,),
                    method="DOP853", rtol=1e-8, atol=1e-10)
    z = sol.y[2][tt > t_end - 10]
    return (z.max() - z.min()) / 2


def exp_resonance(out, F0=0.10):
    plt = _plt()
    ladder = C.ablation_ladder()
    pick = ["S0 paper (linear + KV)", "S1 + hiperelastik", "S3 + histeresis Bouc-Wen"]
    w0 = build_model(ladder[pick[0]]).omega0
    Oms = np.linspace(0.75 * w0, 1.2 * w0, 24)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    data = {}
    for name in pick:
        amp = [drive_amplitude(ladder[name], F0, Om) * 1e3 for Om in Oms]
        ax.plot(Oms, amp, "o-", ms=3, label=name)
        data[name] = amp
    ax.axvline(w0, color="gray", ls="--", lw=0.8)
    ax.set(xlabel="$\\Omega$ (rad/s)", ylabel="amplitudo z steady-state (mm)",
           title=f"Kurva resonansi, $F_0$ = {F0} N")
    ax.legend(fontsize=8)
    _save(fig, out, "05_resonansi.png")
    return dict(Omega=Oms.tolist(), amp=data)


def exp_hysteresis_loop(out, A0=0.04):
    """Loop gaya-regangan: kontribusi viskoelastik dan histeresis; area loop = energi hilang per siklus."""
    plt = _plt()
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, cfg in [("Maxwell saja", C.modify(C.extended_config(), hyst__enabled=False)),
                      ("Maxwell + Bouc-Wen", C.extended_config())]:
        res = simulate(cfg, A0=A0, t_end=3)
        ax[0].plot(res.e * 1e3, res.F, lw=0.9, label=name)
    ax[0].set(xlabel="regangan e (mm)", ylabel="gaya karet F (N)", title="Loop gaya-regangan (3 s pertama)")
    ax[0].legend()
    res = simulate(C.extended_config(), A0=A0, t_end=6)
    ax[1].plot(res.t, res.h * 1e3, "g")
    ax[1].set(xlabel="t (s)", ylabel="h (mm)", title="Variabel histeresis Bouc-Wen")
    _save(fig, out, "06_loop_histeresis.png")
    return {}


def exp_3d(out, A0=0.05, theta0=3.0, t_end=25.0, resonance=True, rigid=True, save_gif=False):
    """Elastic pendulum 3D: massa titik vs benda tegar (rotasi + torsi)."""
    plt = _plt()
    base = C.modify(C.extended_config(), hyst__enabled=False)
    if resonance:
        base = C.modify(base, band__L0=tune_L0_for_resonance(base, 2.0), visco__gamma_target=0.15)
    cases = {"massa titik": C.modify(base, body__rigid_body=False)}
    if rigid:
        cases["benda tegar + torsi"] = C.modify(base, body__rigid_body=True)
    sims = {k: simulate(c, A0=A0, theta0=theta0, twist0=15 if "tegar" in k else 0, t_end=t_end)
            for k, c in cases.items()}
    M = next(iter(sims.values())).model
    print(f"[3D] omega0={M.omega0:.2f}, omega_ayun={M.omega_swing:.2f}, rasio={M.omega0/M.omega_swing:.2f}, "
          f"L0={M.L0*1e3:.0f} mm")

    fig = plt.figure(figsize=(14, 8))
    first = next(iter(sims.values()))
    ax = fig.add_subplot(2, 3, 1, projection="3d")
    sc = ax.scatter(*first.r.T, c=first.t, s=2, cmap="viridis")
    ax.plot([0], [0], [0], "r^")
    ax.set(xlabel="x", ylabel="y", zlabel="z", title="Lintasan 3D (massa titik)")
    fig.colorbar(sc, ax=ax, shrink=0.6, label="t (s)")
    ax = fig.add_subplot(2, 3, 2)
    for k, s in sims.items():
        ax.plot(s.r[:, 0] * 1e3, s.r[:, 1] * 1e3, lw=0.6, label=k)
    ext = max(max(np.abs(s.r[:, :2]).max() for s in sims.values()) * 1e3, 1.0) * 1.15
    ax.set(xlabel="x (mm)", ylabel="y (mm)", title="Tampak atas", xlim=(-ext, ext), ylim=(-ext, ext))
    ax.legend(fontsize=7)
    ax = fig.add_subplot(2, 3, 3)
    for k, s in sims.items():
        ax.plot(s.t, s.lateral * 1e3, label=k)
    ax.set(xlabel="t (s)", ylabel="lateral (mm)", title="Simpangan lateral")
    ax.legend(fontsize=7)
    ax = fig.add_subplot(2, 3, 4)
    for k, s in sims.items():
        ax.plot(s.t, s.az, lw=0.7, label=k)
    ax.set(xlabel="t (s)", ylabel="$a_z$ (m/s$^2$)", title="Percepatan vertikal")
    ax.legend(fontsize=7)
    ax = fig.add_subplot(2, 3, 5)
    if rigid:
        s = sims["benda tegar + torsi"]
        ax.plot(s.t, np.degrees(s.psi), label="puntir $\\psi$ (deg)")
        tilt = np.degrees(np.arccos(np.clip([np.array([[0, 0, 1]]) @ _rot(q) @ np.array([0, 0, 1]) for q in s.q], -1, 1))).ravel()
        ax.plot(s.t, tilt, label="kemiringan benda (deg)")
        ax.legend(fontsize=7)
    ax.set(xlabel="t (s)", title="Rotasi benda tegar")
    ax = fig.add_subplot(2, 3, 6)
    s = first
    ax.plot(s.r[:, 2] + M.L_eq, s.v[:, 2], lw=0.6)
    ax.set(xlabel="$z - z_{eq}$ (m)", ylabel="$v_z$ (m/s)", title="Ruang fase vertikal")
    _save(fig, out, "07_simulasi_3d.png")
    if save_gif:
        _animate(first, os.path.join(out, "08_animasi_3d.gif"))
    return {k: dict(lat_max=float(s.lateral.max())) for k, s in sims.items()}


def _rot(q):
    from .dynamics import quat_to_R
    return quat_to_R(q)


def _animate(res, path, step=10, fps=25):
    plt = _plt()
    from matplotlib.animation import FuncAnimation, PillowWriter
    r, t = res.r[::step], res.t[::step]
    lim = max(np.abs(r[:, :2]).max() * 1.4, 0.02)
    z0, z1 = r[:, 2].min() - 0.02, 0.02
    fig = plt.figure(figsize=(5, 5), dpi=70)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_zlim(z0, z1)
    ax.set_box_aspect([2 * lim, 2 * lim, z1 - z0])
    band, = ax.plot([], [], [], "r-", lw=2)
    mass, = ax.plot([], [], [], "ko", ms=10)
    trail, = ax.plot([], [], [], "b-", lw=0.6, alpha=0.6)
    title = ax.set_title("")

    def upd(i):
        band.set_data_3d([0, r[i, 0]], [0, r[i, 1]], [0, r[i, 2]])
        mass.set_data_3d([r[i, 0]], [r[i, 1]], [r[i, 2]])
        trail.set_data_3d(r[:i + 1, 0], r[:i + 1, 1], r[:i + 1, 2])
        title.set_text(f"t = {t[i]:.2f} s")
        return band, mass, trail

    FuncAnimation(fig, upd, frames=len(r), interval=1000 / fps).save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"  animasi tersimpan: {path}")


REGISTRY = {"validate": exp_validate, "ablation": exp_ablation, "amplitude": exp_amplitude,
            "mass": exp_mass, "resonance": exp_resonance, "hysteresis": exp_hysteresis_loop,
            "3d": exp_3d}
