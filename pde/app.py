# -*- coding: utf-8 -*-
"""
Aplikasi Streamlit: simulasi osilator massa-karet (modifikasi Agliolo Gallitto et al., 2024).
Butuh file rubber_band_sim.py di folder yang sama.

Jalankan:  streamlit run app.py
"""
from dataclasses import asdict, replace

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots
from scipy.integrate import solve_ivp

import rubber_band_sim as R

st.set_page_config(page_title="Simulasi Osilator Karet", layout="wide")
st.title("Simulasi Osilator Massa-Karet: Zener + Nonlinear + 3D")
st.caption("Modifikasi dari Agliolo Gallitto et al., Phys. Scr. 99 (2024) 066101")


# ----------------------------------------------------------------------------
# Fungsi komputasi (di-cache agar slider tidak memicu hitung ulang yang sama)
# ----------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def run_sim(pd, A0, theta0, phi0, t_end):
    sim = R.simulate(R.Params(**pd), A0=A0, theta0=theta0, phi0=phi0, t_end=t_end)
    return sim


@st.cache_data(show_spinner=False)
def run_amp_sweep(pd, A0s):
    W, Gm = [], []
    for A0 in A0s:
        sim = R.simulate(R.Params(**pd), A0=A0, t_end=10)
        g, w, _, _ = R.peaks_gamma_omega(sim["t"], sim["a"][:, 2], thresh=0.03)
        W.append(w)
        Gm.append(g)
    return W, Gm


@st.cache_data(show_spinner=False)
def run_mass_sweep(pd, ms, A0):
    W, Gm = [], []
    for m in ms:
        p = replace(R.Params(**pd), m=m)
        sim = R.simulate(p, A0=A0, t_end=12)
        g, w, _, _ = R.peaks_gamma_omega(sim["t"], sim["a"][:, 2], thresh=0.03)
        W.append(w)
        Gm.append(g)
    return W, Gm


@st.cache_data(show_spinner=False)
def run_drive(pd, k3, F0, Oms):
    amp = []
    for Om in Oms:
        p = replace(R.Params(**pd), k3=k3, F0=F0, Omega=Om)
        u0 = R.initial_state(p, 0.0)
        tt = np.arange(0, 40, 0.01)
        sol = solve_ivp(R.rhs, (0, 40), u0, t_eval=tt, args=(p,),
                        method="DOP853", rtol=1e-8, atol=1e-10)
        z = sol.y[2][tt > 30]
        amp.append((z.max() - z.min()) / 2 * 1e3)
    return amp


# ----------------------------------------------------------------------------
# Sidebar: parameter
# ----------------------------------------------------------------------------
sb = st.sidebar
sb.header("Parameter")
model = sb.radio("Model redaman", ["zener", "kv"], format_func=lambda x: {
    "zener": "Zener (viskoelastik)", "kv": "Kelvin-Voigt (paper)"}[x])
m = sb.slider("Massa total m (g)", 265, 700, 440, 5) / 1000
k1 = sb.slider("k1, konstanta statis (N/m)", 20.0, 80.0, 43.5, 0.5)
if model == "zener":
    k2 = sb.slider("k2, cabang Maxwell (N/m)", 0.0, 30.0, 6.0, 0.5)
    beta = sb.slider("beta, damper (N s/m)", 0.05, 3.0, 0.6, 0.05)
else:
    k2 = 0.0
    gamma_in = sb.slider("gamma paper (1/s)", 0.05, 1.0, 0.368, 0.01)
    beta = 2 * m * gamma_in
    sb.caption(f"beta = 2 m gamma = {beta:.3f} N s/m")
k3 = sb.slider("k3, nonlinear (N/m^3)", -10000.0, 5000.0, -3000.0, 100.0)
resonance = sb.checkbox("Mode resonansi 2:1 (L0 = 3 e_eq)", value=False)
L0 = sb.slider("L0, panjang alami karet (m)", 0.05, 0.50, 0.10, 0.01,
               disabled=resonance)
sb.header("Kondisi awal")
A0 = sb.slider("Tarikan awal A0 (mm)", 5, 80, 30, 1) / 1000
theta0 = sb.slider("Sudut awal theta0 (derajat)", 0.0, 30.0, 3.0, 0.5)
phi0 = sb.slider("Azimut awal phi0 (derajat)", 0, 360, 0, 15)
t_end = sb.slider("Durasi simulasi (s)", 5, 40, 15, 1)

p = R.Params(m=m, k1=k1, k2=k2, beta=beta, k3=k3, L0=L0, model=model)
if resonance:
    p = replace(p, L0=3 * p.e_eq)
pd = asdict(p)

sb.markdown("---")
sb.write(f"e_eq = {p.e_eq*1e3:.1f} mm, L_eq = {p.L_eq*1e3:.0f} mm")
sb.write(f"omega0 = {p.omega0:.3f} rad/s")
sb.write(f"omega ayun = {np.sqrt(R.G / p.L_eq):.2f} rad/s")
sb.write(f"rasio omega_z / omega_ayun = {p.omega0 / np.sqrt(R.G / p.L_eq):.2f}")
if A0 > p.e_eq:
    sb.warning("A0 > e_eq: karet bisa kendur (slack) saat naik.")

tab1, tab2, tab3, tab4, tab5 = st.tabs(
    ["1D & validasi paper", "Bandingkan model", "Sweep parameter", "Simulasi 3D", "Resonansi"])

# ----------------------------------------------------------------------------
# Tab 1: 1D + validasi
# ----------------------------------------------------------------------------
with tab1:
    st.subheader("Gerak vertikal (1D) dengan parameter sidebar")
    sim1 = run_sim(pd, A0, 0.0, 0.0, float(t_end))
    t, az = sim1["t"], sim1["a"][:, 2]
    gam, w, tp, ap = R.peaks_gamma_omega(t, az)
    c1, c2, c3 = st.columns(3)
    c1.metric("omega0 = sqrt(k1/m)", f"{p.omega0:.3f} rad/s")
    c2.metric("omega awal (dari periode)", f"{w:.3f} rad/s")
    c3.metric("gamma (regresi semi-log)", f"{gam:.3f} 1/s")

    fig = make_subplots(rows=1, cols=2, subplot_titles=("a(t) vertikal", "Puncak a (semi-log)"))
    fig.add_trace(go.Scatter(x=t, y=az, mode="lines", name="a_z", line=dict(width=1)), 1, 1)
    fig.add_trace(go.Scatter(x=tp, y=ap, mode="markers", name="puncak"), 1, 2)
    if np.isfinite(gam):
        fig.add_trace(go.Scatter(x=tp, y=ap[0] * np.exp(-gam * (tp - tp[0])),
                                 mode="lines", name=f"fit gamma={gam:.3f}"), 1, 2)
    fig.update_yaxes(type="log", row=1, col=2)
    fig.update_xaxes(title_text="t (s)")
    fig.update_yaxes(title_text="a (m/s^2)", row=1, col=1)
    fig.update_layout(height=420, margin=dict(t=40))
    st.plotly_chart(fig, use_container_width=True)

    with st.expander("Replikasi paper (Kelvin-Voigt linear, m = 440 g)", expanded=False):
        pk = R.kv_params()
        sk = run_sim(asdict(pk), 0.02, 0.0, 0.0, 15.0)
        gk, wk, _, _ = R.peaks_gamma_omega(sk["t"], sk["a"][:, 2])
        g_true = pk.beta / (2 * pk.m)
        w_true = np.sqrt(pk.omega0 ** 2 - g_true ** 2)
        st.table({
            "Besaran": ["omega0 (rad/s)", "omega teredam (rad/s)", "gamma (1/s)"],
            "Simulasi": [f"{pk.omega0:.3f}", f"{wk:.3f}", f"{gk:.3f}"],
            "Paper": ["9.94 +- 0.07", "9.93 (linear) / 9.725 (fit)", "0.352 / 0.368"],
        })
        figk = go.Figure()
        figk.add_trace(go.Scatter(x=sk["t"], y=sk["a"][:, 2], mode="markers",
                                  marker=dict(size=2), name="simulasi"))
        figk.add_trace(go.Scatter(x=sk["t"], y=R.a_damped(sk["t"], -0.02, g_true, w_true, 0),
                                  mode="lines", name="pers. (9)"))
        figk.update_layout(height=350, xaxis_title="t (s)", yaxis_title="a (m/s^2)")
        st.plotly_chart(figk, use_container_width=True)

# ----------------------------------------------------------------------------
# Tab 2: bandingkan model
# ----------------------------------------------------------------------------
with tab2:
    st.subheader("KV linear (paper) vs Zener linear vs Zener + nonlinear")
    cases = {
        "KV linear (paper)": R.kv_params(m=m, k1=k1, L0=p.L0),
        "Zener linear": replace(R.Params(m=m, k1=k1, k2=max(k2, 6.0), beta=beta if model == "zener" else 0.6,
                                         L0=p.L0), k3=0.0),
        "Zener + nonlinear": R.Params(m=m, k1=k1, k2=max(k2, 6.0), beta=beta if model == "zener" else 0.6,
                                      k3=k3, L0=p.L0),
    }
    fig2 = make_subplots(rows=1, cols=2, subplot_titles=("a(t)", "Puncak (semi-log)"))
    rows = []
    for name, pc in cases.items():
        s = run_sim(asdict(pc), A0, 0.0, 0.0, float(t_end))
        g, ww, tpp, app = R.peaks_gamma_omega(s["t"], s["a"][:, 2])
        rows.append((name, f"{ww:.3f}", f"{g:.3f}"))
        fig2.add_trace(go.Scatter(x=s["t"], y=s["a"][:, 2], mode="lines", name=name,
                                  line=dict(width=1)), 1, 1)
        fig2.add_trace(go.Scatter(x=tpp, y=app, mode="lines+markers", name=name,
                                  showlegend=False), 1, 2)
    fig2.update_yaxes(type="log", row=1, col=2)
    fig2.update_xaxes(title_text="t (s)")
    fig2.update_layout(height=420, margin=dict(t=40))
    st.plotly_chart(fig2, use_container_width=True)
    st.table({"Model": [r[0] for r in rows],
              "omega awal (rad/s)": [r[1] for r in rows],
              "gamma (1/s)": [r[2] for r in rows]})
    st.caption("Zener memberi omega lebih tinggi karena cabang Maxwell menambah kekakuan dinamis.")

# ----------------------------------------------------------------------------
# Tab 3: sweep
# ----------------------------------------------------------------------------
with tab3:
    st.subheader("Sweep parameter")
    what = st.radio("Variabel yang disapu", ["Amplitudo awal A0", "Massa m"], horizontal=True)
    if st.button("Jalankan sweep"):
        with st.spinner("Menghitung..."):
            if what.startswith("Amplitudo"):
                xs = tuple(float(x) for x in np.linspace(0.005, 0.06, 12))
                W, Gm = run_amp_sweep(pd, xs)
                xl = "A0 (mm)"
                xv = [x * 1e3 for x in xs]
            else:
                xs = tuple(float(x) for x in np.linspace(0.265, 0.700, 9))
                W, Gm = run_mass_sweep(pd, xs, A0)
                xl = "m (g)"
                xv = [x * 1e3 for x in xs]
        fig3 = make_subplots(rows=1, cols=2, subplot_titles=("omega", "gamma"))
        fig3.add_trace(go.Scatter(x=xv, y=W, mode="lines+markers", name="omega"), 1, 1)
        fig3.add_trace(go.Scatter(x=xv, y=Gm, mode="lines+markers", name="gamma"), 1, 2)
        if what == "Massa m":
            fig3.add_trace(go.Scatter(x=xv, y=[np.sqrt(k1 / x) for x in xs], mode="lines",
                                      name="sqrt(k1/m)", line=dict(dash="dash")), 1, 1)
        fig3.update_xaxes(title_text=xl)
        fig3.update_yaxes(title_text="omega (rad/s)", row=1, col=1)
        fig3.update_yaxes(title_text="gamma (1/s)", row=1, col=2)
        fig3.update_layout(height=420, margin=dict(t=40))
        st.plotly_chart(fig3, use_container_width=True)
    else:
        st.info("Klik tombol untuk menjalankan sweep (beberapa detik).")

# ----------------------------------------------------------------------------
# Tab 4: 3D
# ----------------------------------------------------------------------------
with tab4:
    st.subheader("Elastic pendulum 3D")
    sim3 = run_sim(pd, A0, float(theta0), float(phi0), float(t_end))
    t3, r3, a3 = sim3["t"], sim3["r"], sim3["a"]
    lat = np.hypot(r3[:, 0], r3[:, 1])
    st.write(f"Simpangan lateral maksimum: **{lat.max()*1e3:.1f} mm**")

    t_now = st.slider("Posisi waktu (s)", 0.0, float(t_end), 0.0, 0.05)
    i = min(int(round(t_now / 0.005)), len(t3) - 1)
    # --- zoom ke area gerak massa (skala sumbu sengaja tidak 1:1 agar gerak terlihat) ---
    lim = max(lat.max() * 1.4, 0.03)
    z_lo = r3[:, 2].min() - 0.02
    z_hi = min(r3[:, 2].max() + 0.02, -1e-3)
    top = r3[i] * (z_hi / r3[i, 2])  # titik karet di batas atas kotak (segaris dengan karet)

    col3d, colxy = st.columns([3, 2])
    with col3d:
        fig4 = go.Figure()
        fig4.add_trace(go.Scatter3d(
            x=r3[:, 0], y=r3[:, 1], z=r3[:, 2], mode="lines", name="lintasan",
            line=dict(color=t3, colorscale="Viridis", width=3,
                      colorbar=dict(title="t (s)", thickness=12, len=0.6))))
        fig4.add_trace(go.Scatter3d(
            x=r3[:, 0], y=r3[:, 1], z=np.full(len(t3), z_lo), mode="lines",
            name="proyeksi xy", line=dict(color="lightgray", width=2)))
        fig4.add_trace(go.Scatter3d(
            x=[top[0], r3[i, 0]], y=[top[1], r3[i, 1]], z=[top[2], r3[i, 2]],
            mode="lines", name="karet", line=dict(color="red", width=6)))
        fig4.add_trace(go.Scatter3d(
            x=[r3[i, 0]], y=[r3[i, 1]], z=[r3[i, 2]], mode="markers", name="massa",
            marker=dict(size=7, color="black")))
        fig4.update_layout(
            height=560, margin=dict(l=0, r=0, t=10, b=0),
            legend=dict(orientation="h", y=-0.02),
            scene=dict(
                xaxis=dict(range=[-lim, lim], title="x (m)"),
                yaxis=dict(range=[-lim, lim], title="y (m)"),
                zaxis=dict(range=[z_lo, z_hi], title="z (m)"),
                aspectmode="manual", aspectratio=dict(x=1, y=1, z=1.2),
                camera=dict(eye=dict(x=1.7, y=1.7, z=0.9))))
        st.plotly_chart(fig4, use_container_width=True)
        st.caption("Tampilan diperbesar ke area gerak massa; titik gantung berada di atas kotak.")
    with colxy:
        figxy = go.Figure()
        figxy.add_trace(go.Scatter(x=r3[:, 0] * 1e3, y=r3[:, 1] * 1e3, mode="lines",
                                   line=dict(width=1), name="lintasan"))
        figxy.add_trace(go.Scatter(x=[r3[i, 0] * 1e3], y=[r3[i, 1] * 1e3], mode="markers",
                                   marker=dict(size=10, color="black"), name="massa"))
        figxy.update_layout(height=560, margin=dict(l=0, r=0, t=30, b=0), showlegend=False,
                            title="Tampak atas (mm)", xaxis_title="x (mm)", yaxis_title="y (mm)",
                            yaxis=dict(scaleanchor="x", scaleratio=1))
        st.plotly_chart(figxy, use_container_width=True)

    fig5 = make_subplots(rows=2, cols=2, subplot_titles=(
        "a_z (seperti phyphox)", "Percepatan lateral", "Simpangan lateral (mm)", "Ruang fase vertikal"))
    fig5.add_trace(go.Scatter(x=t3, y=a3[:, 2], mode="lines", line=dict(width=1)), 1, 1)
    fig5.add_trace(go.Scatter(x=t3, y=a3[:, 0], mode="lines", name="a_x", line=dict(width=1)), 1, 2)
    fig5.add_trace(go.Scatter(x=t3, y=a3[:, 1], mode="lines", name="a_y", line=dict(width=1)), 1, 2)
    fig5.add_trace(go.Scatter(x=t3, y=lat * 1e3, mode="lines"), 2, 1)
    fig5.add_trace(go.Scatter(x=r3[:, 2] + p.L_eq, y=sim3["v"][:, 2], mode="lines",
                              line=dict(width=1)), 2, 2)
    fig5.update_layout(height=600, showlegend=False, margin=dict(t=40))
    st.plotly_chart(fig5, use_container_width=True)

# ----------------------------------------------------------------------------
# Tab 5: resonansi
# ----------------------------------------------------------------------------
with tab5:
    st.subheader("Kurva resonansi (gaya penggerak vertikal F0 cos(Omega t))")
    F0 = st.slider("F0 (N)", 0.02, 0.3, 0.10, 0.01)
    k3_opts = st.multiselect("Nilai k3 yang dibandingkan",
                             [0.0, -3000.0, -8000.0], default=[0.0, -3000.0, -8000.0])
    if st.button("Jalankan resonansi"):
        Oms = tuple(float(x) for x in np.linspace(0.7 * p.omega0, 1.2 * p.omega0, 26))
        fig6 = go.Figure()
        with st.spinner("Menghitung (bisa 1 sampai 3 menit)..."):
            for kk in k3_opts:
                amp = run_drive(pd, float(kk), float(F0), Oms)
                fig6.add_trace(go.Scatter(x=Oms, y=amp, mode="lines+markers", name=f"k3 = {kk:.0f}"))
        fig6.add_vline(x=p.omega0, line_dash="dash", line_color="gray")
        fig6.update_layout(height=450, xaxis_title="Omega (rad/s)",
                           yaxis_title="amplitudo z steady-state (mm)")
        st.plotly_chart(fig6, use_container_width=True)
    else:
        st.info("Klik tombol untuk menjalankan. Garis putus-putus = omega0.")
