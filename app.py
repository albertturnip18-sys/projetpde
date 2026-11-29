# -*- coding: utf-8 -*-
"""
Aplikasi Streamlit: simulasi osilator massa-karet viskoelastik nonlinear 3D.
Jalankan:  streamlit run app.py
"""
from __future__ import annotations

import numpy as np
import plotly.graph_objects as go
import streamlit as st
from plotly.subplots import make_subplots

import rubberlab as R
from rubberlab import config as C

st.set_page_config(page_title="Simulasi Osilator Karet", layout="wide")
st.title("Simulasi Osilator Massa-Karet Viskoelastik Nonlinear 3D")
st.caption("Pengembangan dari Agliolo Gallitto et al., Phys. Scr. 99 (2024) 066101")


# ----------------------------------------------------------------------------
# Komputasi ter-cache
# ----------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def run_sim(cfg, A0, theta0, phi0, twist0, t_end):
    return R.simulate(cfg, A0=A0, theta0=theta0, phi0=phi0, twist0=twist0, t_end=t_end)


@st.cache_data(show_spinner=False)
def run_ladder(A0, t_end):
    out = {}
    for name, cfg in R.ablation_ladder().items():
        res = R.simulate(cfg, A0=A0, t_end=t_end)
        pk = R.peaks_gamma_omega(res.t, res.az)
        out[name] = dict(t=res.t, a=res.az, tp=pk.t_peaks, ap=pk.a_peaks, omega=pk.omega, gamma=pk.gamma)
    return out


@st.cache_data(show_spinner=False)
def run_amp_sweep(cfg, A0s):
    W, Gm = [], []
    for A0 in A0s:
        res = R.simulate(cfg, A0=A0, t_end=10)
        pk = R.peaks_gamma_omega(res.t, res.az, rel=0.02)
        W.append(pk.omega)
        Gm.append(pk.gamma)
    return W, Gm


@st.cache_data(show_spinner=False)
def run_mass_sweep(cfg, ms, A0):
    W, Gm = [], []
    for m in ms:
        res = R.simulate(R.modify(cfg, body__mass=float(m)), A0=A0, t_end=12)
        pk = R.peaks_gamma_omega(res.t, res.az, rel=0.02)
        W.append(pk.omega)
        Gm.append(pk.gamma)
    return W, Gm


@st.cache_data(show_spinner=False)
def run_drive(cfg, F0, Oms):
    from rubberlab.experiments import drive_amplitude
    return [drive_amplitude(cfg, F0, Om) * 1e3 for Om in Oms]


# ----------------------------------------------------------------------------
# Sidebar: parameter
# ----------------------------------------------------------------------------
sb = st.sidebar
sb.header("Model")
preset = sb.selectbox("Preset", ["Model lengkap (usulan)", "Model paper (pembanding)"])
base = R.extended_config() if preset.startswith("Model lengkap") else R.paper_config()
K = preset[:5]  # kunci widget per preset agar nilai default ikut berganti


def key(n):
    return f"{K}_{n}"


with sb.expander("Karet (elastisitas)", expanded=True):
    law = st.selectbox("Hukum elastik", list(C.LAWS), index=list(C.LAWS).index(base.band.law), key=key("law"),
                       help="neo_hookean / mooney_rivlin / gent = hiperelastik; linear = paper")
    L0 = st.slider("Panjang alami L0 (mm)", 50, 400, int(base.band.L0 * 1e3), 5, key=key("L0")) / 1e3
    k_static = st.slider("k statis terukur (N/m)", 20.0, 80.0, base.band.k_static, 0.5, key=key("ks"))
    n_strands = st.selectbox("Jumlah untai", [1, 2, 4], index=1, key=key("ns"))
    k3, Jm, phi = base.band.k3, base.band.gent_Jm, base.band.mr_phi
    if law == "duffing":
        k3 = st.slider("k3 (N/m^3)", -10000.0, 5000.0, k3, 100.0, key=key("k3"))
    if law == "gent":
        Jm = st.slider("Jm (batas regangan Gent)", 5.0, 100.0, Jm, 1.0, key=key("jm"))
    if law == "mooney_rivlin":
        phi = st.slider("porsi C2", 0.0, 1.0, phi, 0.05, key=key("phi"))
    density = st.number_input("Massa jenis karet (kg/m3, 0 = abaikan massa karet)", 0.0, 2000.0,
                              base.band.density, 50.0, key=key("rho"))

with sb.expander("Viskoelastik (redaman)", expanded=True):
    kind = st.selectbox("Jenis", list(C.VISCO_KINDS), index=list(C.VISCO_KINDS).index(base.visco.kind),
                        key=key("kind"), format_func=lambda x: {"none": "tanpa redaman", "kv": "Kelvin-Voigt (paper)",
                                                                  "maxwell": "Maxwell umum (Prony)"}[x])
    gamma = st.slider("gamma pada omega0 (1/s)", 0.02, 1.5, 0.368, 0.01, key=key("gam"))
    taus_txt = st.text_input("Waktu relaksasi tau_i (s), pisahkan koma",
                             ", ".join(str(x) for x in base.visco.taus), key=key("taus"),
                             disabled=(kind != "maxwell"))

with sb.expander("Histeresis (Bouc-Wen / Mullins)"):
    hyst_on = st.checkbox("Aktifkan", value=base.hyst.enabled, key=key("hon"))
    k_h = st.slider("k_h, bagian histeretik (N/m)", 0.5, 15.0, base.hyst.k_h, 0.5, key=key("kh"), disabled=not hyst_on)
    h_y = st.slider("h_y, saturasi (mm)", 2.0, 40.0, base.hyst.h_y * 1e3, 1.0, key=key("hy"), disabled=not hyst_on) / 1e3

with sb.expander("Benda & lingkungan"):
    mass = st.slider("Massa total (g)", 265, 700, 440, 5, key=key("m")) / 1e3
    rigid = st.checkbox("Benda tegar (rotasi + torsi karet)", value=base.body.rigid_body, key=key("rig"))
    d_att = st.slider("Kait di atas pusat massa (mm)", 0, 150, int(base.body.d_attach * 1e3), 5,
                      key=key("d"), disabled=not rigid) / 1e3
    drag = st.checkbox("Hambatan udara kuadratik", value=base.body.drag_enabled, key=key("drag"))

with sb.expander("Kondisi awal", expanded=True):
    A0 = st.slider("Tarikan awal A0 (mm)", 5, 80, 30, 1, key="A0") / 1e3
    theta0 = st.slider("Sudut awal theta0 (derajat)", 0.0, 30.0, 3.0, 0.5, key="th")
    phi0 = st.slider("Azimut phi0 (derajat)", 0, 360, 0, 15, key="ph")
    twist0 = st.slider("Puntir awal (derajat)", 0, 90, 0, 5, key="tw", disabled=not rigid)
    t_end = st.slider("Durasi (s)", 5, 40, 15, 1, key="te")
    resonance = st.checkbox("Setel L0 untuk resonansi 2:1", value=False, key=key("res"))

try:
    taus = tuple(float(x) for x in taus_txt.split(",") if x.strip())
    cfg = C.Config(
        band=C.Band(L0=L0, n_strands=n_strands, law=law, k_static=k_static, k3=k3, gent_Jm=Jm,
                    mr_phi=phi, density=density),
        visco=C.Viscoelastic(kind=kind, gamma_kv=gamma, taus=taus, weights=tuple(1.0 for _ in taus),
                             gamma_target=gamma),
        hyst=C.Hysteresis(enabled=hyst_on, k_h=k_h, h_y=h_y),
        body=C.Body(mass=mass, rigid_body=rigid, d_attach=d_att, drag_enabled=drag),
    )
    if resonance:
        cfg = R.modify(cfg, band__L0=R.tune_L0_for_resonance(cfg, 2.0))
    M = R.build_model(cfg)
except Exception as ex:  # parameter tidak valid -> tampilkan pesan, jangan crash
    st.error(f"Parameter tidak valid: {ex}")
    st.stop()

sb.markdown("---")
sb.write(f"omega0 = **{M.omega0:.3f}** rad/s, omega ayun = **{M.omega_swing:.2f}** rad/s")
sb.write(f"rasio = **{M.omega0 / M.omega_swing:.2f}**, L setimbang = **{M.L_eq*1e3:.0f}** mm")

tabs = st.tabs(["Model", "Simulasi 1D", "Efek tiap fisika", "Sweep", "3D", "Histeresis", "Resonansi", "Fit data"])

# ----------------------------------------------------------------------------
with tabs[0]:
    st.subheader("Struktur model")
    st.markdown("Benda (massa $m$, inersia $\\mathbf I$) digantung pada karet di kait $A=\\mathbf r+R\\,\\mathbf p$; "
                "$L=|A|$, $\\hat n=A/L$, $e=L-L_0$.")
    st.latex(r"m_{\mathrm{eff}}\ddot{\mathbf r}=-F\,\hat n+m\mathbf g-\tfrac12\rho C_dA_d|\mathbf v|\mathbf v+F_0\cos\Omega t\,\hat z")
    st.latex(r"F=\underbrace{nA\,\sigma(\lambda)}_{\text{hiperelastik}}+\underbrace{\sum_i k_i(e-s_i)}_{\text{Maxwell},\ \dot s_i=(e-s_i)/\tau_i}"
             r"+\underbrace{k_h h}_{\text{Bouc-Wen}}\ ,\quad \lambda=L/L_0")
    st.latex(r"\mathbf I\dot{\boldsymbol\omega}=\boldsymbol\tau-\boldsymbol\omega\times\mathbf I\boldsymbol\omega,\quad "
             r"\boldsymbol\tau=(R\mathbf p)\times(-F\hat n)-(\kappa\psi+c_t\,\omega\!\cdot\!\hat n)\,\hat n")
    st.markdown("Tegangan hiperelastik: neo-Hookean $\\sigma=\\mu(\\lambda-\\lambda^{-2})$; "
                "Mooney-Rivlin dan Gent menambah pelunakan/pengerasan regangan. "
                "$\\mu$ dan $\\lambda_{eq}$ dikalibrasi dari $F(L_{eq})=mg$ dan kekakuan tangen $=k_{static}$.")
    st.subheader("Besaran hasil kalibrasi")
    st.table({"Besaran": list(M.summary().keys()), "Nilai": [str(v) for v in M.summary().values()]})
    st.caption("Parameter yang berasal dari paper: m, k_static, gamma. Parameter lain (L0, k_h, h_y, tau_i, torsi) adalah "
               "asumsi/kalibrasi sampai difit ke data (lihat tab Fit data).")

# ----------------------------------------------------------------------------
with tabs[1]:
    res1 = run_sim(cfg, A0, 0.0, 0.0, 0.0, float(t_end))
    pk = R.peaks_gamma_omega(res1.t, res1.az)
    c1, c2, c3 = st.columns(3)
    c1.metric("omega0 statis", f"{M.omega0:.3f} rad/s")
    c2.metric("omega awal (periode)", f"{pk.omega:.3f} rad/s")
    c3.metric("gamma (semi-log)", f"{pk.gamma:.3f} 1/s")
    fig = make_subplots(rows=1, cols=2, subplot_titles=("a(t) vertikal", "Puncak a (semi-log)"))
    fig.add_trace(go.Scatter(x=res1.t, y=res1.az, mode="lines", line=dict(width=1), name="a_z"), 1, 1)
    fig.add_trace(go.Scatter(x=pk.t_peaks, y=pk.a_peaks, mode="markers", name="puncak"), 1, 2)
    if np.isfinite(pk.gamma):
        fig.add_trace(go.Scatter(x=pk.t_peaks, y=pk.a_peaks[0] * np.exp(-pk.gamma * (pk.t_peaks - pk.t_peaks[0])),
                                 mode="lines", name=f"gamma={pk.gamma:.3f}"), 1, 2)
    fig.update_yaxes(type="log", row=1, col=2)
    fig.update_xaxes(title_text="t (s)")
    fig.update_layout(height=420, margin=dict(t=40))
    st.plotly_chart(fig, use_container_width=True)
    with st.expander("Replikasi paper (linear + Kelvin-Voigt, m = 440 g)"):
        rp = run_sim(R.paper_config(), 0.02, 0.0, 0.0, 0.0, 15.0)
        pp = R.peaks_gamma_omega(rp.t, rp.az)
        st.table({"Besaran": ["omega0 (rad/s)", "gamma semi-log (1/s)"],
                  "Simulasi": [f"{rp.model.omega0:.3f}", f"{pp.gamma:.3f}"],
                  "Paper": ["9.94 +- 0.07", "0.352 +- 0.016"]})

# ----------------------------------------------------------------------------
with tabs[2]:
    st.subheader("Kontribusi tiap fisika tambahan")
    st.caption("Tiap langkah menambah SATU fisika di atas model paper; parameter lain sama.")
    lad = run_ladder(A0, float(t_end))
    fig = make_subplots(rows=1, cols=2, subplot_titles=("a(t)", "Puncak (semi-log)"))
    for name, d in lad.items():
        fig.add_trace(go.Scatter(x=d["t"], y=d["a"], mode="lines", line=dict(width=1), name=name), 1, 1)
        fig.add_trace(go.Scatter(x=d["tp"], y=d["ap"], mode="lines+markers", name=name, showlegend=False), 1, 2)
    fig.update_yaxes(type="log", row=1, col=2)
    fig.update_xaxes(title_text="t (s)")
    fig.update_layout(height=450, margin=dict(t=40))
    st.plotly_chart(fig, use_container_width=True)
    st.table({"Langkah": list(lad), "omega (rad/s)": [f"{d['omega']:.3f}" for d in lad.values()],
              "gamma (1/s)": [f"{d['gamma']:.3f}" for d in lad.values()]})

# ----------------------------------------------------------------------------
with tabs[3]:
    what = st.radio("Variabel yang disapu", ["Amplitudo awal A0", "Massa m"], horizontal=True)
    if st.button("Jalankan sweep"):
        with st.spinner("Menghitung..."):
            if what.startswith("Amplitudo"):
                xs = tuple(float(x) for x in np.linspace(0.005, 0.06, 12))
                W, Gm = run_amp_sweep(cfg, xs)
                xv, xl = [x * 1e3 for x in xs], "A0 (mm)"
            else:
                xs = tuple(float(x) for x in np.linspace(0.265, 0.700, 9))
                W, Gm = run_mass_sweep(cfg, xs, A0)
                xv, xl = [x * 1e3 for x in xs], "m (g)"
        fig = make_subplots(rows=1, cols=2, subplot_titles=("omega", "gamma"))
        fig.add_trace(go.Scatter(x=xv, y=W, mode="lines+markers", name="omega"), 1, 1)
        fig.add_trace(go.Scatter(x=xv, y=Gm, mode="lines+markers", name="gamma"), 1, 2)
        if what == "Massa m":
            fig.add_trace(go.Scatter(x=xv, y=[np.sqrt(k_static / x) for x in xs], mode="lines",
                                     name="sqrt(k/m)", line=dict(dash="dash")), 1, 1)
        fig.update_xaxes(title_text=xl)
        fig.update_layout(height=420, margin=dict(t=40))
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Klik tombol untuk menjalankan sweep (beberapa detik).")

# ----------------------------------------------------------------------------
with tabs[4]:
    res3 = run_sim(cfg, A0, float(theta0), float(phi0), float(twist0), float(t_end))
    t3, r3, A3 = res3.t, res3.r, res3.A
    lat = res3.lateral
    st.write(f"Simpangan lateral maksimum: **{lat.max()*1e3:.1f} mm**")
    t_now = st.slider("Posisi waktu (s)", 0.0, float(t_end), 0.0, 0.05)
    i = min(int(round(t_now / 0.005)), len(t3) - 1)

    lim = max(lat.max() * 1.4, 0.03)
    z_lo = r3[:, 2].min() - 0.06
    z_hi = min(A3[:, 2].max() + 0.03, -1e-3)
    top = A3[i] * (z_hi / A3[i, 2])  # karet terlihat sampai batas atas kotak

    col3d, colxy = st.columns([3, 2])
    with col3d:
        fig = go.Figure()
        fig.add_trace(go.Scatter3d(x=r3[:, 0], y=r3[:, 1], z=r3[:, 2], mode="lines", name="lintasan pusat massa",
                                   line=dict(color=t3, colorscale="Viridis", width=3,
                                             colorbar=dict(title="t (s)", thickness=12, len=0.6))))
        fig.add_trace(go.Scatter3d(x=r3[:, 0], y=r3[:, 1], z=np.full(len(t3), z_lo), mode="lines",
                                   name="proyeksi xy", line=dict(color="lightgray", width=2)))
        fig.add_trace(go.Scatter3d(x=[top[0], A3[i, 0]], y=[top[1], A3[i, 1]], z=[top[2], A3[i, 2]],
                                   mode="lines", name="karet", line=dict(color="red", width=6)))
        fig.add_trace(go.Scatter3d(x=[A3[i, 0], r3[i, 0]], y=[A3[i, 1], r3[i, 1]], z=[A3[i, 2], r3[i, 2]],
                                   mode="lines+markers", name="benda", line=dict(color="black", width=8),
                                   marker=dict(size=[3, 7], color="black")))
        fig.update_layout(height=560, margin=dict(l=0, r=0, t=10, b=0), legend=dict(orientation="h", y=-0.02),
                          scene=dict(xaxis=dict(range=[-lim, lim], title="x (m)"),
                                     yaxis=dict(range=[-lim, lim], title="y (m)"),
                                     zaxis=dict(range=[z_lo, z_hi], title="z (m)"),
                                     aspectmode="manual", aspectratio=dict(x=1, y=1, z=1.2),
                                     camera=dict(eye=dict(x=1.7, y=1.7, z=0.9))))
        st.plotly_chart(fig, use_container_width=True)
        st.caption("Skala sumbu sengaja tidak 1:1 agar gerak terlihat. Titik gantung berada di atas kotak.")
    with colxy:
        fx = go.Figure()
        fx.add_trace(go.Scatter(x=r3[:, 0] * 1e3, y=r3[:, 1] * 1e3, mode="lines", line=dict(width=1), name="lintasan"))
        fx.add_trace(go.Scatter(x=[r3[i, 0] * 1e3], y=[r3[i, 1] * 1e3], mode="markers",
                                marker=dict(size=10, color="black"), name="massa"))
        fx.update_layout(height=560, margin=dict(l=0, r=0, t=30, b=0), showlegend=False, title="Tampak atas (mm)",
                         xaxis_title="x (mm)", yaxis_title="y (mm)")
        st.plotly_chart(fx, use_container_width=True)

    fig = make_subplots(rows=2, cols=2, subplot_titles=("a_z (seperti phyphox)", "Percepatan lateral (dunia)",
                                                        "Simpangan lateral (mm)", "Rotasi: puntir (deg)"))
    fig.add_trace(go.Scatter(x=t3, y=res3.a_body[:, 2], mode="lines", line=dict(width=1)), 1, 1)
    fig.add_trace(go.Scatter(x=t3, y=res3.a_world[:, 0], mode="lines", name="a_x", line=dict(width=1)), 1, 2)
    fig.add_trace(go.Scatter(x=t3, y=res3.a_world[:, 1], mode="lines", name="a_y", line=dict(width=1)), 1, 2)
    fig.add_trace(go.Scatter(x=t3, y=lat * 1e3, mode="lines"), 2, 1)
    fig.add_trace(go.Scatter(x=t3, y=np.degrees(res3.psi), mode="lines"), 2, 2)
    fig.update_layout(height=560, showlegend=False, margin=dict(t=40))
    st.plotly_chart(fig, use_container_width=True)

# ----------------------------------------------------------------------------
with tabs[5]:
    st.subheader("Loop gaya-regangan dan variabel histeresis")
    rh = run_sim(cfg, A0, 0.0, 0.0, 0.0, 6.0)
    fig = make_subplots(rows=1, cols=2, subplot_titles=("Gaya karet F vs regangan e", "h(t) Bouc-Wen (mm)"))
    fig.add_trace(go.Scatter(x=rh.e * 1e3, y=rh.F, mode="lines", line=dict(width=1)), 1, 1)
    fig.add_trace(go.Scatter(x=rh.t, y=rh.h * 1e3, mode="lines"), 1, 2)
    fig.update_xaxes(title_text="e (mm)", row=1, col=1)
    fig.update_xaxes(title_text="t (s)", row=1, col=2)
    fig.update_layout(height=430, showlegend=False, margin=dict(t=40))
    st.plotly_chart(fig, use_container_width=True)
    st.caption("Luas loop = energi yang hilang per siklus (redaman viskoelastik + histeresis).")

# ----------------------------------------------------------------------------
with tabs[6]:
    st.subheader("Kurva resonansi (gaya penggerak vertikal)")
    F0 = st.slider("F0 (N)", 0.02, 0.3, 0.10, 0.01)
    if st.button("Jalankan resonansi"):
        Oms = tuple(float(x) for x in np.linspace(0.75 * M.omega0, 1.2 * M.omega0, 24))
        with st.spinner("Menghitung (1 sampai 2 menit)..."):
            amp = run_drive(cfg, float(F0), Oms)
        fig = go.Figure(go.Scatter(x=Oms, y=amp, mode="lines+markers"))
        fig.add_vline(x=M.omega0, line_dash="dash", line_color="gray")
        fig.update_layout(height=450, xaxis_title="Omega (rad/s)", yaxis_title="amplitudo z steady-state (mm)")
        st.plotly_chart(fig, use_container_width=True)
    else:
        st.info("Klik tombol untuk menjalankan. Garis putus-putus = omega0 statis.")

# ----------------------------------------------------------------------------
with tabs[7]:
    st.subheader("Fit parameter ke data eksperimen (CSV phyphox)")
    st.markdown("Unggah CSV hasil ekspor phyphox (mode *Acceleration without g*). Potong data mulai saat massa dilepas.")
    up = st.file_uploader("File CSV", type=["csv"])
    if up is not None:
        import pandas as pd
        df = pd.read_csv(up, sep=None, engine="python")
        cols = list(df.columns)
        ct = st.selectbox("Kolom waktu", cols, index=0)
        ca = st.selectbox("Kolom percepatan vertikal", cols, index=min(2, len(cols) - 1))
        t_raw, a_raw = df[ct].to_numpy(float), df[ca].to_numpy(float)
        t0 = st.slider("Mulai dari t (s)", float(t_raw.min()), float(t_raw.max()), float(t_raw.min()))
        free = st.multiselect("Parameter yang difit", ["A0", "gamma", "k_static", "L0"], default=["A0", "gamma", "k_static"])
        if st.button("Jalankan fit"):
            m_ = t_raw >= t0
            tg = np.arange(0, t_raw[m_][-1] - t0, 0.005)
            ag = np.interp(tg + t0, t_raw[m_], a_raw[m_] - np.mean(a_raw[m_][-200:]))
            with st.spinner("Fitting..."):
                try:
                    fit = R.fit_to_data(tg, ag, cfg, free=tuple(free))
                except Exception as ex:
                    st.error(f"Fit gagal: {ex}")
                    fit = None
            if fit:
                st.json(fit["params"])
                sim = R.simulate(fit["cfg"], A0=fit["A0"], t_end=float(tg[-1]))
                fig = go.Figure()
                fig.add_trace(go.Scatter(x=tg, y=ag, mode="markers", marker=dict(size=2), name="data"))
                fig.add_trace(go.Scatter(x=sim.t, y=sim.az, mode="lines", name="model terfit"))
                fig.update_layout(height=420, xaxis_title="t (s)", yaxis_title="a (m/s^2)")
                st.plotly_chart(fig, use_container_width=True)
                st.caption("Yang dicocokkan: tinggi dan selang waktu puncak; fase antara data dan model boleh sedikit berbeda.")
    else:
        st.info("Belum ada file. Data asli paper tersedia di https://sites.unipa.it/griaf/download")
