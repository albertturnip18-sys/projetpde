# -*- coding: utf-8 -*-
"""
Persamaan gerak (sistem ODE) benda tegar yang digantung pada karet viskoelastik.

Titik gantung O = (0,0,0), sumbu z ke atas. Kait karet berada di titik
    A = r + R p,    p = (0, 0, d)  (kait di atas pusat massa, dalam kerangka benda)
Panjang karet L = |A|, arah n = A/L, regangan e = L - L0, laju regangan e' = v_A . n.

Gaya karet (menarik, F >= 0, kendur jika e <= 0):
    F = F_el(L)                       hiperelastik / linear / Duffing
        + sum_i k_i (e - s_i)         cabang Maxwell   (ds_i/dt = (e - s_i)/tau_i)
        + beta e'                     damper Kelvin-Voigt
        + k_h h                       cabang histeresis Bouc-Wen
Translasi :  m_eff r'' = -F n + m g + F_drag + F_drive
Rotasi    :  I w' = tau - w x (I w) - c_rot w,   tau = R^T [ (R p) x (-F n) - (kappa psi + c_t w.n) n ]
Kinematika:  q' = 1/2 q (x) (0, w),   psi' = (R w) . n   (sudut puntir akumulatif sepanjang karet)

Layout state u (panjang 15 + N_cabang):
    u[0:3]=r  u[3:6]=v  u[6:10]=q  u[10:13]=w(kerangka benda)  u[13]=psi  u[14]=h  u[15:]=s_i
"""
from __future__ import annotations

import math

import numpy as np

from .config import G
from .model import Model

IR, IV, IQ, IW, IPSI, IH, IS = slice(0, 3), slice(3, 6), slice(6, 10), slice(10, 13), 13, 14, 15
_GVEC = np.array([0.0, 0.0, -G])
_ZERO3 = np.zeros(3)
_EPS_SGN = 1e-5


def quat_to_R(q: np.ndarray) -> np.ndarray:
    """Matriks rotasi benda -> dunia dari kuaternion (w, x, y, z), dinormalisasi."""
    w, x, y, z = q / math.sqrt(q @ q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def _qdot(q: np.ndarray, w: np.ndarray) -> np.ndarray:
    a, b, c, d = q
    x, y, z = w
    return 0.5 * np.array([-(b * x + c * y + d * z),
                           a * x + c * z - d * y,
                           a * y - b * z + d * x,
                           a * z + b * y - c * x])


def band_state(M: Model, t: float, u: np.ndarray):
    """Kinematika kait dan gaya karet. Dipakai oleh rhs() dan diagnostik (satu sumber kebenaran)."""
    r, v = u[IR], u[IV]
    if M.rigid:
        R = quat_to_R(u[IQ])
        a_vec = R[:, 2] * M.d
        w_world = R @ u[IW]
        vA = v + np.cross(w_world, a_vec)
    else:
        R, a_vec, w_world, vA = None, _ZERO3, _ZERO3, v
    A = r + a_vec
    L = math.sqrt(A @ A)
    n = A / L
    e = L - M.L0
    e_dot = float(vA @ n)
    if e <= 0.0:
        F = 0.0
    else:
        F = M.F_el(L)
        if M.kind == "maxwell":
            F += float(M.kbr @ (e - u[IS:]))
        elif M.kind == "kv":
            F += M.beta_kv * e_dot
        if M.hyst_on:
            F += M.k_h * u[IH]
        F = max(F, 0.0)
    return R, a_vec, w_world, A, L, n, e, e_dot, F


def rhs(t: float, u: np.ndarray, M: Model) -> np.ndarray:
    R, a_vec, w_world, A, L, n, e, e_dot, F = band_state(M, t, u)
    v = u[IV]
    f_band = -F * n
    f_drag = -M.drag_c * math.sqrt(v @ v) * v if M.drag_c else _ZERO3
    acc = (f_band + f_drag) / M.m_eff + _GVEC * (M.m / M.m_eff)
    if M.F0:
        acc[2] += M.F0 * math.cos(M.Omega * t) / M.m_eff

    du = np.zeros_like(u)
    du[IR] = v
    du[IV] = acc

    if M.rigid:
        w = u[IW]
        tw = -(M.kappa * u[IPSI] + M.c_t * float(w_world @ n))
        tau_w = np.cross(a_vec, f_band) + tw * n
        tau_b = R.T @ tau_w
        du[IW] = M.Iinv * (tau_b - np.cross(w, M.I * w) - M.c_rot * w)
        du[IQ] = _qdot(u[IQ], w)
        du[IPSI] = float(w_world @ n)

    if M.hyst_on:
        h = u[IH]
        z = abs(h / M.h_y) ** M.n_h
        sg = math.tanh(e_dot * h / _EPS_SGN)
        du[IH] = e_dot * (1.0 - z * 0.5 * (1.0 + sg))

    if M.kind == "maxwell":
        du[IS:] = (max(e, 0.0) - u[IS:]) / M.taus
    return du
