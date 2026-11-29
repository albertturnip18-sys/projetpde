# -*- coding: utf-8 -*-
"""
Konfigurasi (parameter) simulasi. Semua parameter fisis ada di sini, dikelompokkan
per komponen fisika. Objek bersifat immutable (frozen) supaya aman di-cache.

Kelompok:
    Band          : geometri + hukum elastisitas karet (hiperelastik)
    Viscoelastic  : redaman (Kelvin-Voigt atau Maxwell umum / deret Prony)
    Hysteresis    : histeresis Bouc-Wen (efek Mullins / permanent set)
    Body          : benda tegar (smartphone), hambatan udara, torsi karet
    Drive         : gaya penggerak vertikal opsional
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Optional, Tuple

G = 9.81  # percepatan gravitasi [m/s^2]

LAWS = ("linear", "duffing", "neo_hookean", "mooney_rivlin", "gent")
VISCO_KINDS = ("none", "kv", "maxwell")


@dataclass(frozen=True)
class Band:
    """Karet gelang (loop). Gaya elastik dihitung dari tegangan hiperelastik uniaksial."""
    L0: float = 0.10              # panjang alami [m]  (ASUMSI; tidak ada di paper)
    n_strands: int = 2            # loop = 2 untai paralel
    width: float = 3e-3           # lebar penampang [m]     (paper: 1 mm x 3 mm)
    thickness: float = 1e-3       # tebal penampang [m]
    density: float = 1100.0       # massa jenis karet [kg/m^3]; 0 -> massa karet diabaikan
    law: str = "neo_hookean"      # lihat LAWS
    k_static: float = 43.5        # kekakuan tangen statis di setimbang [N/m] (paper)
    k3: float = -3000.0           # koefisien kubik [N/m^3], hanya hukum "duffing"
    gent_Jm: float = 40.0         # batas regangan Gent (strain hardening), hukum "gent"
    mr_phi: float = 0.2           # porsi suku C2 Mooney-Rivlin (0..1)

    @property
    def area(self) -> float:
        return self.width * self.thickness

    @property
    def mass(self) -> float:
        return self.density * self.area * self.n_strands * self.L0


@dataclass(frozen=True)
class Viscoelastic:
    """kind = 'none' | 'kv' (pegas // damper, model paper) | 'maxwell' (cabang Maxwell paralel)."""
    kind: str = "maxwell"
    gamma_kv: float = 0.368                       # [1/s] -> beta = 2 m gamma (KV)
    taus: Tuple[float, ...] = (0.03, 0.1, 0.5)    # waktu relaksasi tiap cabang [s]
    weights: Tuple[float, ...] = (1.0, 1.0, 1.0)  # bobot relatif kekakuan cabang
    gamma_target: Optional[float] = 0.368         # [1/s] skala cabang agar redaman pada
                                                  # omega0 = target. None -> weights = k_i [N/m]


@dataclass(frozen=True)
class Hysteresis:
    """Cabang histeresis Bouc-Wen: F_h = k_h * h,  dh/dt = e'(1 - |h/h_y|^n (1+sgn(e' h))/2)."""
    enabled: bool = False
    k_h: float = 2.0       # [N/m] bagian kekakuan statis yang bersifat histeretik
    h_y: float = 0.01      # [m] skala saturasi
    n: float = 1.0


@dataclass(frozen=True)
class Body:
    """Benda yang digantung (smartphone + penyangga + beban)."""
    mass: float = 0.440                           # [kg] massa total (paper: 0.440)
    rigid_body: bool = False                      # True: rotasi 3D + torsi karet; False: massa titik
    size: Tuple[float, float, float] = (0.07, 0.008, 0.15)  # lebar x tebal x tinggi [m]
    d_attach: float = 0.075                       # jarak kait di atas pusat massa [m]
    drag_enabled: bool = True
    cd: float = 1.0                               # koefisien drag
    drag_area: float = 0.005                      # luas efektif [m^2]
    air_density: float = 1.2                      # [kg/m^3]
    torsion_k: float = 1e-4                       # kekakuan puntir karet [N m/rad] (ASUMSI)
    torsion_c: float = 1e-5                       # redaman puntir [N m s/rad]
    rot_damping: float = 1e-5                     # redaman rotasi udara [N m s/rad]


@dataclass(frozen=True)
class Drive:
    F0: float = 0.0       # amplitudo gaya vertikal [N]
    Omega: float = 10.0   # frekuensi sudut [rad/s]


@dataclass(frozen=True)
class Config:
    band: Band = field(default_factory=Band)
    visco: Viscoelastic = field(default_factory=Viscoelastic)
    hyst: Hysteresis = field(default_factory=Hysteresis)
    body: Body = field(default_factory=Body)
    drive: Drive = field(default_factory=Drive)


def modify(cfg: Config, **changes) -> Config:
    """Ubah parameter bertingkat. Contoh: modify(cfg, band__L0=0.2, visco__kind='kv')."""
    groups = {}
    for key, val in changes.items():
        sec, sep, fld = key.partition("__")
        if not sep:
            raise KeyError(f"gunakan format 'bagian__parameter', bukan '{key}'")
        groups.setdefault(sec, {})[fld] = val
    out = cfg
    for sec, kv in groups.items():
        out = replace(out, **{sec: replace(getattr(out, sec), **kv)})
    return out


# ----------------------------------------------------------------------------
# Preset
# ----------------------------------------------------------------------------
def paper_config() -> Config:
    """Model persis seperti paper: pegas linear + damper Kelvin-Voigt, massa titik, tanpa efek lain."""
    return Config(
        band=Band(law="linear", density=0.0),
        visco=Viscoelastic(kind="kv", gamma_kv=0.368),
        hyst=Hysteresis(enabled=False),
        body=Body(drag_enabled=False, rigid_body=False),
    )


def extended_config() -> Config:
    """Model lengkap: hiperelastik + Maxwell 3 cabang + Bouc-Wen + massa karet + drag udara."""
    return Config(
        band=Band(law="neo_hookean"),
        visco=Viscoelastic(kind="maxwell"),
        hyst=Hysteresis(enabled=True),
        body=Body(drag_enabled=True, rigid_body=False),
    )


def ablation_ladder() -> "dict[str, Config]":
    """Tangga model: tiap langkah menambah SATU fisika, untuk melihat kontribusinya."""
    s0 = paper_config()
    s1 = modify(s0, band__law="neo_hookean")                       # + hiperelastik
    s2 = modify(s1, visco__kind="maxwell")                         # + Maxwell (ganti KV)
    s3 = modify(s2, hyst__enabled=True)                            # + histeresis Bouc-Wen
    s4 = modify(s3, band__density=1100.0, body__drag_enabled=True)  # + massa karet + drag udara
    return {
        "S0 paper (linear + KV)": s0,
        "S1 + hiperelastik": s1,
        "S2 + Maxwell 3 cabang": s2,
        "S3 + histeresis Bouc-Wen": s3,
        "S4 + massa karet & drag": s4,
    }
