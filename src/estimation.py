"""State and hemorrhage-rate estimation.

LinearKF: Kalman filter on the nominal sampled model, in volume-normalized units,
with the unknown hemorrhage rate as a random-walk (disturbance) state:

    s = [dV/V_B0, r/V_B0, v/V_B0],  s+ = F s + G u_arriving + w,  y = dV/V_B0 + eta

Because the pipeline holds the commanded infusions, the arriving input is known,
so the delay does not enter the filter. The EKF/UKF for the nonlinear plant of
Day 2 will extend this file.
"""
from __future__ import annotations

import numpy as np

from .model import PatientParams, discretize_zoh


class LinearKF:
    def __init__(self, nominal: PatientParams, T: float, meas_std: float,
                 q_x: float = 1e-4, q_v: float = 1e-3, P0_v: float = 1e-2):
        Ad, Bd = discretize_zoh(nominal, T)
        self.F = np.zeros((3, 3))
        self.F[:2, :2] = Ad
        self.F[:2, 2:] = -Bd
        self.F[2, 2] = 1.0
        self.G = np.vstack([Bd, [[0.0]]])
        self.H = np.array([[1.0, 0.0, 0.0]])
        self.Q = np.diag([q_x ** 2, q_x ** 2, q_v ** 2])
        self.R = np.array([[meas_std ** 2]])
        self.P0 = np.diag([1e-6, 1e-6, P0_v ** 2])
        self.reset()

    def reset(self) -> None:
        self.s = np.zeros(3)
        self.P = self.P0.copy()

    def update(self, y: float) -> None:
        S = self.H @ self.P @ self.H.T + self.R
        K = self.P @ self.H.T @ np.linalg.inv(S)
        self.s = self.s + (K @ (np.array([y]) - self.H @ self.s)).ravel()
        I_KH = np.eye(3) - K @ self.H
        self.P = I_KH @ self.P @ I_KH.T + K @ self.R @ K.T

    def predict(self, u_arriving_n: float, residual=None, T: float = 0.5) -> None:
        """residual: optional callable xn(2,) -> g_n (2,) [1/min]; used as the EKF
        mean correction x+ += T g(x) with a finite-difference Jacobian in the covariance."""
        F = self.F
        s_old = self.s.copy()
        self.s = self.F @ self.s + (self.G * u_arriving_n).ravel()
        if residual is not None:
            self.s[:2] += T * residual(s_old[:2])
            J = np.zeros((2, 2)); h = 1e-6
            for j in range(2):
                dx = np.zeros(2); dx[j] = h
                J[:, j] = (residual(s_old[:2] + dx) - residual(s_old[:2] - dx)) / (2 * h)
            F = self.F.copy(); F[:2, :2] += T * J
        self.P = F @ self.P @ F.T + self.Q

    def steady_sigma_y(self, iters: int = 2000) -> float:
        """Stationary posterior std of the dV/V_B0 estimate."""
        P = self.P0.copy()
        for _ in range(iters):
            S = self.H @ P @ self.H.T + self.R
            K = P @ self.H.T @ np.linalg.inv(S)
            Pp = (np.eye(3) - K @ self.H) @ P
            P = self.F @ Pp @ self.F.T + self.Q
        S = self.H @ P @ self.H.T + self.R
        K = P @ self.H.T @ np.linalg.inv(S)
        Pp = (np.eye(3) - K @ self.H) @ P
        return float(np.sqrt((self.H @ Pp @ self.H.T)[0, 0]))

    def steady_gain(self, iters: int = 5000):
        """Steady-state Kalman gain L (3x1) and prior covariance, for closed-loop analysis."""
        P = self.P0.copy()
        for _ in range(iters):
            S = self.H @ P @ self.H.T + self.R
            K = P @ self.H.T @ np.linalg.inv(S)
            Pp = (np.eye(3) - K @ self.H) @ P
            P = self.F @ Pp @ self.F.T + self.Q
        S = self.H @ P @ self.H.T + self.R
        return P @ self.H.T @ np.linalg.inv(S), P
