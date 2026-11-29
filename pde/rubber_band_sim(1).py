#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Simulasi osilator massa-karet gelang (rubber band) -- modifikasi dari
Agliolo Gallitto et al., Phys. Scr. 99 (2024) 066101.

Modifikasi terhadap paper:
  1. Redaman viskoelastik model Zener (pegas k1 paralel dengan seri [pegas k2 + damper beta])
     sebagai pembanding model Kelvin-Voigt (pegas + damper paralel) milik paper.
  2. Gaya pegas nonlinear tipe Duffing terhadap titik setimbang: F = k1*e + k3*(e - e_eq)^3
  3. Karet hanya menarik (tali kendur bila e < 0, tidak bisa mendorong).
  4. Gerak 3D penuh (elastic pendulum): x, y, z. Sumbu z = vertikal (sumbu y pada paper).
  5. Opsi gaya penggerak F0*cos(Omega*t) -> kurva resonansi.

Persamaan (O = titik gantung, r = posisi massa, L = |r|, e = L - L0):
    m r'' = -F(e, s, v_r) * r_hat + m g_vec + F_drive
    Zener : F = k1 e + k3 (e-e_eq)^3 + k2 (e - s),   s' = k2 (e - s) / beta
    KV    : F = k1 e + k3 (e-e_eq)^3 + beta * v_r    (v_r = v . r_hat)
Percepatan yang dikembalikan = "acceleration without g" seperti pada phyphox.

Pemakaian:
    python rubber_band_sim.py all
    python rubber_band_sim.py 3d --theta0 3 --A0 0.05 --resonance --save-gif
    python rubber_band_sim.py {validate|zener|ampsweep|masssweep|3d|drive|all} [--show]

Kebutuhan: numpy, scipy, matplotlib (Pillow untuk menyimpan GIF).
"""
import argparse
import os
import sys
from dataclasses import dataclass, replace

import numpy as np
import matplotlib

from scipy.integrate import solve_ivp
from scipy.signal import find_peaks
from scipy.optimize import curve_fit

G = 9.81  # m/s^2


# ----------------------------------------------------------------------------
# 1. PARAMETER
# ----------------------------------------------------------------------------
@dataclass
class Params:
    m: float = 0.440        # massa total [kg]  (paper: 0.440)
    k1: float = 43.5        # konstanta pegas statis [N/m] (paper: 43.5)
    k2: float = 6.0         # pegas cabang Maxwell (Zener) [N/m]
    beta: float = 0.6       # damper cabang Maxwell / damper KV [N s/m]
    k3: float = -3000.0     # koefisien kubik [N/m^3]; <0 softening (sesuai Gbr 7 paper)
    L0: float = 0.10        # panjang alami karet [m] (ASUMSI, paper tidak menyebut)
    model: str = "zener"    # "zener" atau "kv"
    F0: float = 0.0         # amplitudo gaya penggerak vertikal [N]
    Omega: float = 10.0     # frekuensi sudut penggerak [rad/s]

    @property
    def e_eq(self):         # regangan statis
        return self.m * G / self.k1

    @property
    def L_eq(self):         # panjang setimbang
        return self.L0 + self.e_eq

    @property
    def omega0(self):
        return np.sqrt(self.k1 / self.m)


def kv_params(m=0.440, gamma=0.368, k1=43.5, L0=0.10):
    """Model paper: Kelvin-Voigt linear, beta = 2 m gamma."""
    return Params(m=m, k1=k1, beta=2 * m * gamma, k3=0.0, L0=L0, model="kv")


# ----------------------------------------------------------------------------
# 2. MODEL FISIKA
# ----------------------------------------------------------------------------
def spring_force(p, e, s, vr):
    """Gaya tarik karet (>= 0). Kendur jika e <= 0."""
    if e <= 0.0:
        return 0.0
    dev = e - p.e_eq
    F = p.k1 * e + p.k3 * dev ** 3
    if p.model == "zener":
        F += p.k2 * (e - s)
    else:
        F += p.beta * vr
    return max(F, 0.0)


def rhs(t, u, p):
    """u = [x, y, z, vx, vy, vz, s]"""
    r, v, s = u[0:3], u[3:6], u[6]
    L = np.linalg.norm(r)
    rh = r / L
    e = L - p.L0
    vr = v @ rh
    F = spring_force(p, e, s, vr)
    a = -F * rh / p.m
    a[2] += -G + p.F0 * np.cos(p.Omega * t) / p.m
    ds = p.k2 * (max(e, 0.0) - s) / p.beta if p.model == "zener" else 0.0
    return np.concatenate([v, a, [ds]])


def initial_state(p, A0, theta0_deg=0.0, phi0_deg=0.0):
    """Massa ditarik A0 [m] sepanjang radial dari titik setimbang, lalu miring
    theta0 dari vertikal (azimut phi0), dilepas dari diam (s = e: sudah relaks)."""
    L = p.L_eq + A0
    th, ph = np.radians(theta0_deg), np.radians(phi0_deg)
    r = L * np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), -np.cos(th)])
    return np.concatenate([r, [0.0, 0.0, 0.0], [L - p.L0]])


def simulate(p, A0=0.02, theta0=0.0, phi0=0.0, t_end=15.0, dt=0.005,
             noise=0.0, seed=0):
    """Integrasi DOP853. dt = 0.005 s meniru laju sampling phyphox pada paper."""
    u0 = initial_state(p, A0, theta0, phi0)
    t = np.arange(0.0, t_end + dt / 2, dt)
    sol = solve_ivp(rhs, (0, t_end), u0, t_eval=t, args=(p,),
                    method="DOP853", rtol=1e-9, atol=1e-11)
    U = sol.y.T
    acc = np.array([rhs(ti, ui, p)[3:6] for ti, ui in zip(sol.t, U)])
    if noise > 0:  # derau sensor, paper: 0.01 m/s^2
        acc = acc + np.random.default_rng(seed).normal(0, noise, acc.shape)
    return dict(t=sol.t, r=U[:, :3], v=U[:, 3:6], s=U[:, 6], a=acc)


# ----------------------------------------------------------------------------
# 3. ANALISIS DATA (meniru metode paper)
# ----------------------------------------------------------------------------
def a_damped(t, A, g, w, phi):
    """Persamaan (9) paper: percepatan osilasi teredam."""
    return A * np.exp(-g * t) * ((g ** 2 - w ** 2) * np.cos(w * t + phi)
                                 + 2 * g * w * np.sin(w * t + phi))


def peaks_gamma_omega(t, a, thresh=0.05, n_first=6):
    """gamma dari regresi semi-log puncak (Gbr 4 paper); omega dari periode awal."""
    dt = t[1] - t[0]
    idx, _ = find_peaks(a, height=thresh, distance=int(0.4 / dt))
    if len(idx) < 4:
        return np.nan, np.nan, t[idx], a[idx]
    tp, ap = t[idx], a[idx]
    slope, _ = np.polyfit(tp, np.log(ap), 1)
    omega = 2 * np.pi / np.mean(np.diff(tp[:n_first]))
    return -slope, omega, tp, ap


def fit_eq9(t, a, A0, omega_guess):
    """Fit nonlinear persamaan (9) (seperti Gbr 5 paper)."""
    p0 = [-A0, 0.35, omega_guess, 0.0]
    popt, pcov = curve_fit(a_damped, t, a, p0=p0, maxfev=20000)
    return popt, np.sqrt(np.diag(pcov))


# ----------------------------------------------------------------------------
# 4. EKSPERIMEN
# ----------------------------------------------------------------------------
def exp_validate(out, plt):
    """Replikasi paper: KV linear 1D, m=440 g, gamma=0.368 /s, k=43.5 N/m."""
    p = kv_params()
    sim = simulate(p, A0=0.02, t_end=15)
    t, az = sim["t"], sim["a"][:, 2]
    gam_pk, w_pk, tp, ap = peaks_gamma_omega(t, az)
    popt, perr = fit_eq9(t, az, 0.02, p.omega0)
    g_true = p.beta / (2 * p.m)
    w_true = np.sqrt(p.omega0 ** 2 - g_true ** 2)

    print("\n[VALIDASI] Replikasi paper (KV linear 1D)")
    print(f"  omega0 = sqrt(k/m)      = {p.omega0:.3f} rad/s (paper 9.94)")
    print(f"  gamma (input)           = {g_true:.3f} 1/s     (paper 0.368)")
    print(f"  omega teredam analitik  = {w_true:.3f} rad/s (paper linear 9.93)")
    print(f"  gamma regresi puncak    = {gam_pk:.3f} 1/s  (paper 0.352)")
    print(f"  fit pers.(9): gamma={popt[1]:.4f}, omega={popt[2]:.4f}")

    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(t, az, "k.", ms=2, label="simulasi")
    ax[0].plot(t, a_damped(t, -0.02, g_true, w_true, 0), "r-", lw=1, label="pers. (9) analitik")
    ax[0].set(xlabel="t (s)", ylabel="a (m/s$^2$)", title="Replikasi Gbr. 3/5 paper")
    ax[0].legend()
    ax[1].semilogy(tp, ap, "ko", label="puncak a$_{max}$")
    ax[1].semilogy(tp, ap[0] * np.exp(-gam_pk * (tp - tp[0])), "r-",
                   label=f"fit $\\gamma$={gam_pk:.3f} s$^{{-1}}$")
    ax[1].set(xlabel="t (s)", ylabel="a$_{max}$ (m/s$^2$)", title="Semi-log (Gbr. 4 paper)")
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "01_validasi_paper.png"), dpi=150)


def exp_zener(out, plt):
    """Bandingkan KV linear (paper) vs Zener + nonlinear (usulan)."""
    cases = {
        "KV linear (paper)": kv_params(),
        "Zener linear": replace(Params(), k3=0.0),
        "Zener + nonlinear": Params(),
    }
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    print("\n[ZENER vs KV] A0 = 0.04 m")
    for name, p in cases.items():
        sim = simulate(p, A0=0.04, t_end=15)
        t, az = sim["t"], sim["a"][:, 2]
        gam, w, tp, ap = peaks_gamma_omega(t, az)
        print(f"  {name:20s}: gamma = {gam:.3f} 1/s, omega_awal = {w:.3f} rad/s")
        ax[0].plot(t, az, lw=0.8, label=name)
        ax[1].semilogy(tp, ap, "o-", ms=3, lw=0.6, label=f"{name} ($\\gamma$={gam:.2f})")
    ax[0].set(xlabel="t (s)", ylabel="a (m/s$^2$)", title="Percepatan vertikal")
    ax[1].set(xlabel="t (s)", ylabel="a$_{max}$ (m/s$^2$)", title="Peluruhan puncak")
    ax[0].legend(fontsize=8)
    ax[1].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "02_zener_vs_kv.png"), dpi=150)


def exp_ampsweep(out, plt):
    """omega dan gamma sebagai fungsi amplitudo awal (transisi linear -> nonlinear)."""
    A0s = np.linspace(0.005, 0.06, 14)
    cases = {
        "KV linear": kv_params(),
        "Zener linear": replace(Params(), k3=0.0),
        "Zener + nonlinear": Params(),
    }
    print("\n[SWEEP AMPLITUDO]")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    for name, p in cases.items():
        W, Gm = [], []
        for A0 in A0s:
            sim = simulate(p, A0=A0, t_end=10)
            gam, w, _, _ = peaks_gamma_omega(sim["t"], sim["a"][:, 2], thresh=0.03)
            W.append(w)
            Gm.append(gam)
        ax[0].plot(A0s * 1e3, W, "o-", label=name)
        ax[1].plot(A0s * 1e3, Gm, "o-", label=name)
        print(f"  {name:18s}: omega {W[0]:.3f} -> {W[-1]:.3f} rad/s")
    ax[0].set(xlabel="amplitudo awal $A_0$ (mm)", ylabel="$\\omega$ (rad/s)",
              title="Frekuensi vs amplitudo")
    ax[1].set(xlabel="amplitudo awal $A_0$ (mm)", ylabel="$\\gamma$ (1/s)",
              title="Redaman vs amplitudo")
    ax[0].legend()
    ax[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "03_sweep_amplitudo.png"), dpi=150)


def exp_masssweep(out, plt):
    """omega dan gamma terhadap massa total 265-700 g."""
    ms = np.linspace(0.265, 0.700, 10)
    W, Gm = [], []
    print("\n[SWEEP MASSA]")
    for m in ms:
        p = replace(Params(), m=m)
        sim = simulate(p, A0=0.02, t_end=12)
        gam, w, _, _ = peaks_gamma_omega(sim["t"], sim["a"][:, 2], thresh=0.03)
        W.append(w)
        Gm.append(gam)
        print(f"  m = {m*1e3:5.0f} g: omega = {w:.3f}, gamma = {gam:.3f}")
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].plot(ms * 1e3, W, "ko", label="simulasi (Zener+NL)")
    mm = np.linspace(ms[0], ms[-1], 100)
    ax[0].plot(mm * 1e3, np.sqrt(43.5 / mm), "r-", label="$\\sqrt{k/m}$")
    ax[1].plot(ms * 1e3, Gm, "bo-")
    ax[0].set(xlabel="m (g)", ylabel="$\\omega$ (rad/s)", title="Frekuensi vs massa")
    ax[1].set(xlabel="m (g)", ylabel="$\\gamma$ (1/s)", title="Redaman vs massa")
    ax[0].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(out, "04_sweep_massa.png"), dpi=150)


def exp_drive(out, plt):
    """Kurva resonansi dengan gaya penggerak; softening membelokkan puncak."""
    Oms = np.linspace(7.0, 12.0, 26)
    cases = {"k3 = 0 (linear)": 0.0, "k3 = -3000 (softening)": -3000.0,
             "k3 = -8000 (softening kuat)": -8000.0}
    print("\n[RESONANSI] F0 = 0.1 N")
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for name, k3 in cases.items():
        amp = []
        for Om in Oms:
            p = replace(Params(), k3=k3, F0=0.10, Omega=Om)
            u0 = initial_state(p, 0.0)
            tt = np.arange(0, 40, 0.01)
            sol = solve_ivp(rhs, (0, 40), u0, t_eval=tt, args=(p,),
                            method="DOP853", rtol=1e-8, atol=1e-10)
            z = sol.y[2][tt > 30]
            amp.append((z.max() - z.min()) / 2 * 1e3)
        ax.plot(Oms, amp, "o-", ms=3, label=name)
    ax.axvline(Params().omega0, color="gray", ls="--", lw=0.8)
    ax.set(xlabel="$\\Omega$ (rad/s)", ylabel="amplitudo z steady-state (mm)",
           title="Kurva resonansi")
    ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "05_resonansi.png"), dpi=150)


def animate_3d(sim, path, step=10, fps=25):
    import matplotlib.pyplot as plt
    from matplotlib.animation import FuncAnimation, PillowWriter
    r = sim["r"][::step]
    lim = max(np.abs(r[:, :2]).max() * 1.4, 0.02)
    z0, z1 = r[:, 2].min() - 0.02, 0.02
    fig = plt.figure(figsize=(5, 5), dpi=70)
    ax = fig.add_subplot(111, projection="3d")
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_zlim(z0, z1)
    ax.set_box_aspect([2 * lim, 2 * lim, z1 - z0])
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.set_zlabel("z (m)")
    band, = ax.plot([], [], [], "r-", lw=2)
    mass, = ax.plot([], [], [], "ko", ms=10)
    trail, = ax.plot([], [], [], "b-", lw=0.6, alpha=0.6)
    title = ax.set_title("")

    def update(i):
        band.set_data_3d([0, r[i, 0]], [0, r[i, 1]], [0, r[i, 2]])
        mass.set_data_3d([r[i, 0]], [r[i, 1]], [r[i, 2]])
        trail.set_data_3d(r[:i + 1, 0], r[:i + 1, 1], r[:i + 1, 2])
        title.set_text(f"t = {sim['t'][::step][i]:.2f} s")
        return band, mass, trail

    ani = FuncAnimation(fig, update, frames=len(r), interval=1000 / fps, blit=False)
    ani.save(path, writer=PillowWriter(fps=fps))
    plt.close(fig)
    print(f"  animasi tersimpan: {path}")


def exp_3d(out, plt, args):
    p = Params(m=args.m, k1=args.k1, k2=args.k2, beta=args.beta, k3=args.k3,
               L0=args.L0, model=args.model)
    if args.resonance:
        # Resonansi parametrik elastic pendulum: omega_z = 2 omega_ayun
        # <=> L_eq = 4 e_eq  <=> L0 = 3 e_eq
        p = replace(p, L0=3 * p.e_eq)
        print(f"\n[3D] mode resonansi 2:1 -> L0 = {p.L0:.3f} m")
    w_z = np.sqrt(p.k1 / p.m)
    w_s = np.sqrt(G / p.L_eq)
    print(f"[3D] omega_vertikal = {w_z:.2f}, omega_ayun = {w_s:.2f}, rasio = {w_z/w_s:.2f}")

    sim = simulate(p, A0=args.A0, theta0=args.theta0, phi0=args.phi0, t_end=args.t_end)
    t, r, a = sim["t"], sim["r"], sim["a"]
    lat = np.hypot(r[:, 0], r[:, 1])

    fig = plt.figure(figsize=(13, 8))
    ax1 = fig.add_subplot(2, 3, 1, projection="3d")
    sc = ax1.scatter(r[:, 0], r[:, 1], r[:, 2], c=t, s=2, cmap="viridis")
    ax1.plot([0], [0], [0], "r^")
    ax1.set(xlabel="x", ylabel="y", zlabel="z", title="Lintasan 3D")
    fig.colorbar(sc, ax=ax1, shrink=0.6, label="t (s)")
    ax2 = fig.add_subplot(2, 3, 2)
    ax2.plot(r[:, 0], r[:, 1], lw=0.6)
    ax2.set(xlabel="x (m)", ylabel="y (m)", title="Proyeksi bidang xy", aspect="equal")
    ax3 = fig.add_subplot(2, 3, 3)
    ax3.plot(t, lat * 1e3, "g")
    ax3.set(xlabel="t (s)", ylabel="simpangan lateral (mm)", title="Gerak lateral")
    ax4 = fig.add_subplot(2, 3, 4)
    ax4.plot(t, a[:, 2], "b", lw=0.8)
    ax4.set(xlabel="t (s)", ylabel="$a_z$ (m/s$^2$)", title="Percepatan vertikal (seperti phyphox)")
    ax5 = fig.add_subplot(2, 3, 5)
    ax5.plot(t, a[:, 0], lw=0.8, label="$a_x$")
    ax5.plot(t, a[:, 1], lw=0.8, label="$a_y$")
    ax5.set(xlabel="t (s)", ylabel="a (m/s$^2$)", title="Percepatan lateral")
    ax5.legend()
    ax6 = fig.add_subplot(2, 3, 6)
    ax6.plot(r[:, 2] - (-p.L_eq), sim["v"][:, 2], lw=0.6)
    ax6.set(xlabel="$z - z_{eq}$ (m)", ylabel="$v_z$ (m/s)", title="Ruang fase vertikal")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "06_simulasi_3d.png"), dpi=150)

    if args.save_gif:
        animate_3d(sim, os.path.join(out, "07_animasi_3d.gif"))


# ----------------------------------------------------------------------------
# 5. MAIN
# ----------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("exp", choices=["validate", "zener", "ampsweep", "masssweep",
                                    "3d", "drive", "all"])
    ap.add_argument("--out", default="output", help="folder keluaran")
    ap.add_argument("--show", action="store_true", help="tampilkan jendela plot")
    ap.add_argument("--save-gif", action="store_true", help="simpan animasi 3D (GIF)")
    # parameter fisis (dipakai eksperimen 3d)
    ap.add_argument("--m", type=float, default=0.440)
    ap.add_argument("--k1", type=float, default=43.5)
    ap.add_argument("--k2", type=float, default=6.0)
    ap.add_argument("--beta", type=float, default=0.6)
    ap.add_argument("--k3", type=float, default=-3000.0)
    ap.add_argument("--L0", type=float, default=0.10)
    ap.add_argument("--model", choices=["zener", "kv"], default="zener")
    ap.add_argument("--A0", type=float, default=0.05, help="tarikan awal radial [m]")
    ap.add_argument("--theta0", type=float, default=3.0, help="sudut awal dari vertikal [deg]")
    ap.add_argument("--phi0", type=float, default=0.0, help="azimut awal [deg]")
    ap.add_argument("--t-end", type=float, default=25.0)
    ap.add_argument("--resonance", action="store_true",
                    help="set L0 agar omega_z = 2 omega_ayun (transfer energi vertikal->lateral)")
    args = ap.parse_args()

    if not args.show:
        matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    os.makedirs(args.out, exist_ok=True)
    todo = (["validate", "zener", "ampsweep", "masssweep", "drive", "3d"]
            if args.exp == "all" else [args.exp])
    for name in todo:
        if name == "validate":
            exp_validate(args.out, plt)
        elif name == "zener":
            exp_zener(args.out, plt)
        elif name == "ampsweep":
            exp_ampsweep(args.out, plt)
        elif name == "masssweep":
            exp_masssweep(args.out, plt)
        elif name == "drive":
            exp_drive(args.out, plt)
        elif name == "3d":
            exp_3d(args.out, plt, args)
    print(f"\nSelesai. Gambar disimpan di folder '{args.out}/'.")
    if args.show:
        plt.show()


if __name__ == "__main__":
    sys.exit(main())
