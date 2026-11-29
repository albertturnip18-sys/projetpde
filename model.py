# -*- coding: utf-8 -*-
"""
Model terselesaikan (resolved model): mengubah Config menjadi besaran siap pakai untuk solver.

Isi:
  * Hukum elastik karet. Tegangan nominal uniaksial (lambda = L/L0):
        neo-Hookean   : s = mu (lam - lam^-2)
        Mooney-Rivlin : s = mu [(1-phi) + phi/lam] (lam - lam^-2)
        Gent          : s = mu (lam - lam^-2) / (1 - (lam^2 + 2/lam - 3)/Jm)
    Gaya F_el = n_strands * A * s.  Hukum "linear" dan "duffing" disediakan sebagai pembanding.
  * Kalibrasi: modulus mu dan regangan setimbang lam_eq ditentukan sehingga di titik setimbang
        F_el(L_eq) = m g          (kesetimbangan)
        dF_el/dL (L_eq) = k_el    (kekakuan tangen statis terukur, 43.5 N/m pada paper)
  * Cabang Maxwell: k_i, tau_i; skala k_i dikalibrasi agar redaman pada omega0 = gamma_target.
  * Inersia benda tegar, koefisien drag, dsb.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.optimize import brentq

from .config import G, LAWS, VISCO_KINDS, Config, modify


# ----------------------------------------------------------------------------
# Hukum hiperelastik (bentuk tak-berdimensi g(lam); gaya = n*A*mu*g)
# ----------------------------------------------------------------------------
def make_shape(law: str, Jm: float = 40.0, phi: float = 0.2) -> Callable:
    if law == "neo_hookean":
        return lambda lam: lam - lam ** -2.0
    if law == "mooney_rivlin":
        return lambda lam: ((1.0 - phi) + phi / lam) * (lam - lam ** -2.0)
    if law == "gent":
        def g(lam):
            den = np.maximum(1.0 - (lam * lam + 2.0 / lam - 3.0) / Jm, 1e-3)
            return (lam - lam ** -2.0) / den
        return g
    raise ValueError(f"hukum hiperelastik tidak dikenal: {law}")


def _solve_equilibrium_stretch(g: Callable, L0: float, target_ratio: float) -> float:
    """Cari lam_eq dari  L0 * g/g' = m g / k_el  (rasio gaya/kekakuan di titik setimbang)."""
    def ratio(lam):
        h = 1e-6
        gp = (g(lam + h) - g(lam - h)) / (2 * h)
        return L0 * g(lam) / gp - target_ratio

    lams = np.linspace(1.0005, 12.0, 6000)
    vals = np.array([ratio(x) for x in lams])
    ok = np.isfinite(vals)
    for i in range(len(lams) - 1):
        if ok[i] and ok[i + 1] and vals[i] < 0 <= vals[i + 1]:
            return brentq(ratio, lams[i], lams[i + 1], xtol=1e-12)
    raise ValueError("tidak ditemukan titik setimbang; periksa L0, k_static, massa atau Jm")


# ----------------------------------------------------------------------------
@dataclass
class Model:
    cfg: Config
    # --- massa dan geometri ---
    m: float                 # massa benda (beban gravitasi)
    m_eff: float             # inersia translasi = m + m_karet/3
    L0: float
    law: str
    # --- elastik ---
    k_el: float              # kekakuan tangen statis cabang elastik [N/m]
    k3: float
    Cf: float                # prefaktor gaya hiperelastik n*A*mu [N]
    mu: float                # modulus geser awal [Pa] (nan untuk linear/duffing)
    lam_eq: float
    L_eq: float              # panjang karet (anchor -> kait) di setimbang
    e_eq: float
    shape: Callable
    # --- viskoelastik ---
    kind: str
    kbr: np.ndarray          # kekakuan cabang Maxwell [N/m]
    taus: np.ndarray
    beta_kv: float
    # --- histeresis ---
    hyst_on: bool
    k_h: float
    h_y: float
    n_h: float
    # --- benda tegar ---
    rigid: bool
    d: float                 # offset kait di atas pusat massa [m] (0 jika massa titik)
    I: np.ndarray
    Iinv: np.ndarray
    kappa: float
    c_t: float
    c_rot: float
    # --- udara & gaya luar ---
    drag_c: float            # 0.5 rho Cd A
    F0: float
    Omega: float
    k_static: float
    _wtab: tuple = None

    # ---- gaya & energi elastik --------------------------------------------
    def F_el(self, L: float) -> float:
        if self.law in ("linear", "duffing"):
            e = L - self.L0
            F = self.k_el * e
            if self.law == "duffing":
                F += self.k3 * (e - self.e_eq) ** 3
            return F
        return self.Cf * float(self.shape(L / self.L0))

    def W_el(self, L: float) -> float:
        """Energi regangan elastik W(L) = int_{L0}^{L} F_el dL."""
        if self.law in ("linear", "duffing"):
            e = L - self.L0
            W = 0.5 * self.k_el * e * e
            if self.law == "duffing":
                W += 0.25 * self.k3 * ((e - self.e_eq) ** 4 - self.e_eq ** 4)
            return W
        if self._wtab is None:
            lam = np.linspace(1.0, 10.0, 20001)
            F = self.Cf * self.shape(np.maximum(lam, 1.0 + 1e-12))
            F[0] = 0.0
            W = np.concatenate([[0.0], np.cumsum(0.5 * (F[1:] + F[:-1]) * np.diff(lam))]) * self.L0
            self._wtab = (lam, W)
        lam, W = self._wtab
        return float(np.interp(L / self.L0, lam, W))

    # ---- besaran turunan ---------------------------------------------------
    @property
    def omega0(self) -> float:
        """Frekuensi sudut statis sqrt(k_static / m_eff)."""
        return float(np.sqrt(self.k_static / self.m_eff))

    @property
    def omega_swing(self) -> float:
        """Frekuensi ayunan lateral pendulum (anchor -> pusat massa)."""
        return float(np.sqrt(G / (self.L_eq + self.d)))

    @property
    def gamma_dynamic(self) -> float:
        """Estimasi redaman linear pada omega0 dari cabang Maxwell / KV."""
        w = self.omega0
        if self.kind == "kv":
            return self.beta_kv / (2 * self.m_eff)
        if self.kind == "maxwell" and len(self.kbr):
            im = float(np.sum(self.kbr * w * self.taus / (1 + (w * self.taus) ** 2)))
            return im / (2 * self.m_eff * w)
        return 0.0

    @property
    def stiffness_dynamic(self) -> float:
        """Kekakuan dinamis Re K(omega0) = k_static + sum k_i (w tau)^2/(1+(w tau)^2)."""
        w = self.omega0
        extra = 0.0
        if self.kind == "maxwell" and len(self.kbr):
            extra = float(np.sum(self.kbr * (w * self.taus) ** 2 / (1 + (w * self.taus) ** 2)))
        return self.k_static + extra

    def summary(self) -> dict:
        return {
            "hukum elastik": self.law,
            "massa m (kg)": round(self.m, 4),
            "massa karet (g)": round(self.cfg.band.mass * 1e3, 3),
            "m_eff (kg)": round(self.m_eff, 4),
            "L0 (mm)": round(self.L0 * 1e3, 1),
            "lambda setimbang": round(self.lam_eq, 4),
            "L setimbang (mm)": round(self.L_eq * 1e3, 1),
            "modulus mu (MPa)": None if np.isnan(self.mu) else round(self.mu * 1e-6, 4),
            "k_static (N/m)": self.k_static,
            "omega0 statis (rad/s)": round(self.omega0, 4),
            "kekakuan dinamis (N/m)": round(self.stiffness_dynamic, 3),
            "gamma linear estimasi (1/s)": round(self.gamma_dynamic, 4),
            "omega ayun (rad/s)": round(self.omega_swing, 4),
            "rasio omega0/omega_ayun": round(self.omega0 / self.omega_swing, 3),
        }


# ----------------------------------------------------------------------------
def build_model(cfg: Config) -> Model:
    b, v, h, bd, dr = cfg.band, cfg.visco, cfg.hyst, cfg.body, cfg.drive
    if b.law not in LAWS:
        raise ValueError(f"law harus salah satu dari {LAWS}")
    if v.kind not in VISCO_KINDS:
        raise ValueError(f"visco.kind harus salah satu dari {VISCO_KINDS}")

    m = bd.mass
    m_eff = m + b.mass / 3.0                       # massa karet seragam teregang: 1/3 ikut bergerak
    k_h = h.k_h if h.enabled else 0.0
    k_el = b.k_static - k_h                        # kekakuan statis = elastik + histeretik
    if k_el <= 0:
        raise ValueError("k_h harus lebih kecil dari k_static")

    # --- elastik & kalibrasi ---
    if b.law in ("linear", "duffing"):
        e_eq = m * G / k_el
        lam_eq = 1.0 + e_eq / b.L0
        Cf, mu, shape = 0.0, float("nan"), None
    else:
        shape = make_shape(b.law, b.gent_Jm, b.mr_phi)
        lam_eq = _solve_equilibrium_stretch(shape, b.L0, m * G / k_el)
        Cf = m * G / float(shape(lam_eq))
        mu = Cf / (b.n_strands * b.area)
        e_eq = (lam_eq - 1.0) * b.L0
    L_eq = b.L0 + e_eq

    # --- viskoelastik ---
    omega_ref = np.sqrt(b.k_static / m_eff)
    kbr, taus, beta_kv = np.zeros(0), np.zeros(0), 0.0
    if v.kind == "kv":
        beta_kv = 2.0 * m_eff * v.gamma_kv
    elif v.kind == "maxwell":
        taus = np.asarray(v.taus, float)
        w = np.asarray(v.weights, float)
        if len(taus) != len(w):
            raise ValueError("taus dan weights harus sama panjang")
        if v.gamma_target is None:
            kbr = w.copy()
        else:
            loss = np.sum(w * omega_ref * taus / (1 + (omega_ref * taus) ** 2))
            c = v.gamma_target * 2.0 * m_eff * omega_ref / loss
            kbr = c * w

    # --- benda tegar ---
    wd, th, ht = bd.size
    I = bd.mass * np.array([(th ** 2 + ht ** 2), (wd ** 2 + ht ** 2), (wd ** 2 + th ** 2)]) / 12.0
    drag_c = 0.5 * bd.air_density * bd.cd * bd.drag_area if bd.drag_enabled else 0.0

    return Model(
        cfg=cfg, m=m, m_eff=m_eff, L0=b.L0, law=b.law,
        k_el=k_el, k3=b.k3, Cf=Cf, mu=mu, lam_eq=lam_eq, L_eq=L_eq, e_eq=e_eq, shape=shape,
        kind=v.kind, kbr=kbr, taus=taus, beta_kv=beta_kv,
        hyst_on=h.enabled, k_h=k_h, h_y=h.h_y, n_h=h.n,
        rigid=bd.rigid_body, d=bd.d_attach if bd.rigid_body else 0.0,
        I=I, Iinv=1.0 / I, kappa=bd.torsion_k, c_t=bd.torsion_c, c_rot=bd.rot_damping,
        drag_c=drag_c, F0=dr.F0, Omega=dr.Omega, k_static=b.k_static,
    )


def tune_L0_for_resonance(cfg: Config, ratio: float = 2.0, bracket=(0.02, 1.5)) -> float:
    """L0 agar omega0 = ratio * omega_ayun (resonansi parametrik; ratio = 2 -> 2:1)."""
    def f(L0):
        M = build_model(modify(cfg, band__L0=L0))
        return (M.L_eq + M.d) - ratio ** 2 * G * M.m_eff / M.k_static

    lo, hi = bracket
    if f(lo) * f(hi) > 0:
        raise ValueError("tidak ada L0 dalam rentang untuk rasio resonansi tersebut")
    return brentq(f, lo, hi, xtol=1e-10)
