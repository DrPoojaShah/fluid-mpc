"""Smith-predictor PID: the standard delay-compensated classical baseline.

The nominal (delay-free and delayed) models are run in parallel on the commanded
infusion; the PID acts on  y_corr = y_meas + (y_model_no_delay - y_model_delayed),
i.e. the measurement corrected to what it would be without the delay. The unknown
hemorrhage enters only through y_meas, so the loop stays feedback-corrected.
The nominal model is the same population-typical (K, rho) the MPC gets.
"""
from __future__ import annotations

import numpy as np

from ..model import PatientParams, SamplingConfig, discretize_zoh
from .pid import PID, PIDGains


class SmithPID:
    def __init__(self, nominal: PatientParams, cfg: SamplingConfig, gains: PIDGains,
                 V_B0: float, u_max: float, du_max: float, y_ref: float = 0.0):
        self.cfg, self.V = cfg, V_B0
        self.Ad, self.Bd = discretize_zoh(nominal, cfg.T)
        self.pid = PID(gains, V_B0, cfg.T, u_max, du_max, y_ref)
        self.reset()

    def reset(self) -> None:
        self.pid.reset()
        self.x_nd = np.zeros(2)            # model without delay (normalized)
        self.x_d = np.zeros(2)             # model with the delay
        self.pipe = [0.0] * self.cfg.d

    def act(self, y: float) -> float:
        y_corr = y + (self.x_nd[0] - self.x_d[0])
        u = self.pid.act(y_corr)
        u_n = u / self.V
        self.x_nd = self.Ad @ self.x_nd + (self.Bd * u_n).ravel()
        arriving = self.pipe[0] if self.cfg.d > 0 else u_n
        self.x_d = self.Ad @ self.x_d + (self.Bd * arriving).ravel()
        if self.cfg.d > 0:
            self.pipe = self.pipe[1:] + [u_n]
        return u
