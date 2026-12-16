"""MPC for fluid resuscitation with input delay (CasADi/Opti, QP).

Prediction model (volume-normalized; z = [dV/V_B0, r/V_B0, pipe_1..pipe_d]):
    z_{i+1} = Az z_i + Bz u_i + Ev v_hat,   v_hat held constant over the horizon
where pipe_1 is the oldest command still in transit. This is the exact sampled
model with the delay absorbed into the state.

Problem:  min sum_i Q (y_{i+1}-y_ref)^2 + Rd (u_i-u_{i-1})^2 + Ru u_i^2 + Ws s_i^2
                 + (z_N-z_ref)' P (z_N-z_ref)
          s.t.  0 <= u <= u_max,  |du| <= du_max,
                y_{i+1} <= y_max - delta + s_i,  s_i >= 0
- y_max is the volume-overload safety limit. delta is a constraint-tightening
  margin = c * (stationary std of the state estimate), so that the true output
  respects y_max with high probability under Gaussian noise. It is soft (slack)
  only so the QP is always feasible; Ws is large.
- P: LQR cost-to-go of the delay-augmented model (heuristic terminal cost; no
  terminal set is enforced in this implementation).
"""
from __future__ import annotations

from dataclasses import dataclass

import casadi as ca
import numpy as np
from scipy.linalg import solve_discrete_are

from ..estimation import LinearKF
from ..model import PatientParams, SamplingConfig, discretize_zoh


@dataclass
class MPCWeights:
    Q: float = 1.0       # output error (normalized y)
    Rd: float = 20.0     # rate of change of normalized infusion (1/min per step)
    Ru: float = 0.0
    Ws: float = 1e3
    N: int = 30          # horizon steps (N*T minutes)
    tighten_c: float = 3.0
    v_decay: float = 1.0     # predicted hemorrhage rate decays as v_hat * v_decay**i over the horizon


def terminal_cost_matrix(Az, Bz, w: "MPCWeights"):
    """LQR cost-to-go of the delay-augmented model; the MPC terminal weight P."""
    nz = Az.shape[0]
    Qz = np.zeros((nz, nz)); Qz[0, 0] = w.Q
    Rr = np.array([[max(w.Ru, w.Rd)]])   # moderate R keeps P well conditioned
    P = solve_discrete_are(Az, Bz, Qz + 1e-9 * np.eye(nz), Rr)
    return 0.5 * (P + P.T)


def augmented_model(nominal: PatientParams, cfg: SamplingConfig):
    Ad, Bd = discretize_zoh(nominal, cfg.T)
    d = cfg.d
    nz = 2 + d
    Az = np.zeros((nz, nz)); Bz = np.zeros((nz, 1)); Ev = np.zeros((nz, 1))
    Az[:2, :2] = Ad
    Ev[:2, 0] = -Bd.ravel()
    if d == 0:
        Bz[:2, 0] = Bd.ravel()
    else:
        Az[:2, 2] = Bd.ravel()            # oldest pipe element arrives
        for i in range(d - 1):
            Az[2 + i, 3 + i] = 1.0        # shift register
        Bz[2 + d - 1, 0] = 1.0            # newest command enters
    return Az, Bz, Ev


class MPC:
    def __init__(self, nominal: PatientParams, cfg: SamplingConfig, V_B0: float,
                 u_max: float, du_max: float, y_ref: float, y_max: float,
                 meas_std: float, w: MPCWeights | None = None,
                 kf_kwargs: dict | None = None,
                 residual=None):
        """residual: object with rate_n(xn) (numpy) and rate_n_ca(xn) (CasADi), returning the
        volume-normalized unmodeled rate g(x) [1/min]. Either BoundResidual (known, oracle)
        or a learned model. It is added to the prediction model and to the EKF."""
        self.cfg, self.V, self.y_ref = cfg, V_B0, y_ref
        self.residual = residual
        self._res_np = residual.rate_n if residual is not None else None
        self.w = w or MPCWeights()
        self.kf = LinearKF(nominal, cfg.T, meas_std, **(kf_kwargs or {}))
        self.delta = self.w.tighten_c * self.kf.steady_sigma_y()
        self.y_ub = y_max - self.delta
        self.u_max_n, self.du_max_n = u_max / V_B0, du_max / V_B0
        self.Az, self.Bz, self.Ev = augmented_model(nominal, cfg)
        self._build()
        self.reset()

    # -- QP construction -------------------------------------------------
    def _build(self):
        w, d = self.w, self.cfg.d
        Az, Bz, Ev = self.Az, self.Bz, self.Ev
        nz = Az.shape[0]
        Cz = np.zeros((1, nz)); Cz[0, 0] = 1.0
        P = terminal_cost_matrix(Az, Bz, w)
        self.z_ref = np.zeros(nz); self.z_ref[:2] = self.y_ref

        self.cost_scale = 1e4   # normalized-unit costs are tiny; rescale for QP-solver conditioning
        opti = ca.Opti()
        # decision variables are in percent (x100) of the normalized quantities, for conditioning
        Us = opti.variable(1, w.N)
        Ss = opti.variable(1, w.N)
        U, S = 0.01 * Us, 0.01 * Ss
        z0 = opti.parameter(nz)
        vh = opti.parameter()
        up = opti.parameter()
        zref = ca.DM(self.z_ref)
        Cres = ca.DM(np.vstack([np.eye(2), np.zeros((nz - 2, 2))]))
        z = z0
        cost = 0
        u_last = up
        for i in range(w.N):
            z_prev = z    # the plant adds T*g(x_k) using the state BEFORE the step
            z = Az @ z + Bz @ U[0, i] + Ev * (vh * w.v_decay ** i)
            if self.residual is not None:
                z = z + Cres @ (self.cfg.T * self.residual.rate_n_ca(z_prev))
            y = (Cz @ z)
            cost += w.Q * (y - self.y_ref) ** 2 + w.Rd * (U[0, i] - u_last) ** 2 \
                + w.Ru * U[0, i] ** 2 + w.Ws * S[0, i] ** 2
            opti.subject_to(y <= self.y_ub + S[0, i])
            opti.subject_to(opti.bounded(0, U[0, i], self.u_max_n))
            opti.subject_to(opti.bounded(-self.du_max_n, U[0, i] - u_last, self.du_max_n))
            opti.subject_to(S[0, i] >= 0)
            u_last = U[0, i]
        e = z - zref
        cost += e.T @ ca.DM(P) @ e
        opti.minimize(self.cost_scale * cost)
        # IPOPT on this convex QP is robust to degenerate (zero-state) cases where
        # OSQP intermittently hit its iteration limit.
        opti.solver("ipopt", {"print_time": False, "ipopt.print_level": 0,
                              "ipopt.sb": "yes", "ipopt.tol": 1e-9,
                              "ipopt.max_iter": 200})
        self.opti, self.Us, self.z0, self.vh, self.up = opti, Us, z0, vh, up

    def reset(self) -> None:
        self.kf.reset()
        self.pipe = [0.0] * self.cfg.d      # normalized commands in transit
        self.u_prev_n = 0.0
        self.n_fail = 0

    # -- one control step --------------------------------------------------
    def act(self, y_meas: float) -> float:
        self.kf.update(y_meas)
        x1, x2, vh = self.kf.s
        z0 = np.concatenate([[x1, x2], self.pipe])
        self.opti.set_value(self.z0, z0)
        self.opti.set_value(self.vh, vh)
        self.opti.set_value(self.up, self.u_prev_n)
        try:
            sol = self.opti.solve()
            u_n = 0.01 * float(sol.value(self.Us)[0])
        except RuntimeError:
            self.n_fail += 1
            u_n = self.u_prev_n                 # hold last command
        u_n = float(np.clip(u_n, max(0.0, self.u_prev_n - self.du_max_n),
                            min(self.u_max_n, self.u_prev_n + self.du_max_n)))
        arriving = self.pipe[0] if self.cfg.d > 0 else u_n
        self.kf.predict(arriving, self._res_np, self.cfg.T)
        if self.cfg.d > 0:
            self.pipe = self.pipe[1:] + [u_n]
        self.u_prev_n = u_n
        return u_n * self.V
