"""Discrete PID on the normalized measurement, with pump limits and anti-windup.

u = V_B0 * (Kp e + Ki * integral(e) + Kd * de/dt),  e = y_ref - y,
then rate-limited (|du| <= du_max per step) and clipped to [0, u_max].
Integration is frozen (conditional anti-windup) while the output is saturated
and the error would push it further into saturation.
"""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class PIDGains:
    Kp: float
    Ki: float
    Kd: float = 0.0
    d_filter: float = 0.2   # first-order derivative filter coefficient in (0, 1]


class PID:
    def __init__(self, gains: PIDGains, V_B0: float, T: float,
                 u_max: float, du_max: float, y_ref: float = 0.0):
        self.g, self.V, self.T = gains, V_B0, T
        self.u_max, self.du_max, self.y_ref = u_max, du_max, y_ref
        self.reset()

    def reset(self) -> None:
        self.I = 0.0
        self.u_prev = 0.0
        self._e_prev = None
        self._d = 0.0

    def act(self, y: float) -> float:
        e = self.y_ref - y
        if self._e_prev is not None and self.g.Kd != 0.0:
            raw_d = (e - self._e_prev) / self.T
            self._d += self.g.d_filter * (raw_d - self._d)
        self._e_prev = e

        I_try = self.I + e * self.T
        u_unsat = self.V * (self.g.Kp * e + self.g.Ki * I_try + self.g.Kd * self._d)

        lo = max(0.0, self.u_prev - self.du_max)
        hi = min(self.u_max, self.u_prev + self.du_max)
        u = min(max(u_unsat, lo), hi)

        saturated_further = (u != u_unsat) and ((u_unsat > u and e > 0) or (u_unsat < u and e < 0))
        if not saturated_further:
            self.I = I_try
        self.u_prev = u
        return u
