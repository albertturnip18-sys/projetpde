# -*- coding: utf-8 -*-
"""Integrasi numerik (DOP853) dan pembungkus hasil."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Union

import numpy as np
from scipy.integrate import solve_ivp

from .config import Config
from .dynamics import IH, IPSI, IQ, IR, IS, IV, IW, band_state, quat_to_R, rhs
from .model import Model, build_model


@dataclass
class Result:
    model: Model
    t: np.ndarray
    u: np.ndarray            # (T, n_state)
    a_world: np.ndarray      # (T, 3) percepatan pusat massa (tanpa g, seperti "acceleration without g")
    a_body: np.ndarray       # (T, 3) idem pada kerangka benda (yang dibaca sensor phyphox)
    A: np.ndarray            # (T, 3) posisi kait
    L: np.ndarray            # (T,) panjang karet
    e: np.ndarray            # (T,) regangan e = L - L0
    e_dot: np.ndarray        # (T,)
    F: np.ndarray            # (T,) gaya total karet

    @property
    def r(self): return self.u[:, IR]
    @property
    def v(self): return self.u[:, IV]
    @property
    def q(self): return self.u[:, IQ]
    @property
    def w(self): return self.u[:, IW]
    @property
    def psi(self): return self.u[:, IPSI]
    @property
    def h(self): return self.u[:, IH]
    @property
    def s(self): return self.u[:, IS:]

    @property
    def az(self): return self.a_world[:, 2]

    @property
    def lateral(self):
        """Simpangan lateral pusat massa terhadap sumbu vertikal [m]."""
        return np.hypot(self.r[:, 0], self.r[:, 1])


def initial_state(M: Model, A0: float = 0.02, theta0: float = 0.0, phi0: float = 0.0,
                  twist0: float = 0.0) -> np.ndarray:
    """
    Kait ditarik A0 [m] sepanjang radial dari setimbang, dimiringkan theta0 dari vertikal
    (azimut phi0), dan benda dipuntir twist0 (derajat) terhadap sumbu vertikal; dilepas dari diam.
    Cabang Maxwell sudah relaks (s_i = e) karena karet ditahan cukup lama sebelum dilepas.
    """
    L = M.L_eq + A0
    th, ph, tw = np.radians(theta0), np.radians(phi0), np.radians(twist0)
    A = L * np.array([np.sin(th) * np.cos(ph), np.sin(th) * np.sin(ph), -np.cos(th)])
    q = np.array([np.cos(tw / 2), 0.0, 0.0, np.sin(tw / 2)])
    r = A - np.array([0.0, 0.0, M.d])                 # benda awalnya tegak: R p = (0,0,d)
    u = np.zeros(15 + len(M.kbr))
    u[IR], u[IQ], u[IPSI] = r, q, tw if M.rigid else 0.0
    u[IS:] = max(L - M.L0, 0.0)
    return u


def simulate(model: Union[Config, Model], A0: float = 0.02, theta0: float = 0.0,
             phi0: float = 0.0, twist0: float = 0.0, t_end: float = 15.0, dt: float = 0.005,
             noise: float = 0.0, seed: int = 0, rtol: float = 1e-8, atol: float = 1e-10,
             u0: np.ndarray = None) -> Result:
    """dt = 0.005 s meniru laju sampling phyphox pada paper."""
    M = model if isinstance(model, Model) else build_model(model)
    u0 = initial_state(M, A0, theta0, phi0, twist0) if u0 is None else u0
    t = np.arange(0.0, t_end + dt / 2, dt)
    sol = solve_ivp(rhs, (0.0, t_end), u0, t_eval=t, args=(M,), method="DOP853",
                    rtol=rtol, atol=atol)
    if not sol.success:
        raise RuntimeError(f"integrasi gagal: {sol.message}")
    U, tt = sol.y.T, sol.t

    T = len(tt)
    a_w, a_b = np.zeros((T, 3)), np.zeros((T, 3))
    A, L, e, ed, F = np.zeros((T, 3)), np.zeros(T), np.zeros(T), np.zeros(T), np.zeros(T)
    for i in range(T):
        ui = U[i]
        R, _, _, Ai, Li, _, ei, edi, Fi = band_state(M, tt[i], ui)
        a = rhs(tt[i], ui, M)[IV]
        a_w[i] = a
        a_b[i] = (quat_to_R(ui[IQ]).T @ a) if M.rigid else a
        A[i], L[i], e[i], ed[i], F[i] = Ai, Li, ei, edi, Fi
    if noise > 0:
        g = np.random.default_rng(seed)
        a_w = a_w + g.normal(0, noise, a_w.shape)
        a_b = a_b + g.normal(0, noise, a_b.shape)
    return Result(M, tt, U, a_w, a_b, A, L, e, ed, F)
