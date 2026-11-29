"""rubberlab: simulasi osilator massa-karet viskoelastik nonlinear 3D."""
from .config import (Band, Body, Config, Drive, Hysteresis, Viscoelastic, G,
                     ablation_ladder, extended_config, modify, paper_config)
from .model import Model, build_model, tune_L0_for_resonance
from .simulate import Result, initial_state, simulate
from .analysis import (a_damped, fit_eq9, fit_to_data, mechanical_energy,
                       peaks_gamma_omega)

__all__ = [n for n in dir() if not n.startswith("_")]
