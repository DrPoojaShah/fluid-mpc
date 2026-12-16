"""Computational companions to docs/theory.md.

Everything here is in volume-normalized units (x = [dV_B, r_B]/V_B0, u, v in 1/min) and uses the
delay-augmented nominal model  z+ = Az z + Bz u + Ev v + Ew w,  z = [x; pipe_1..pipe_d]  of the MPC.

1. positivity of the sampled model                      (Lemma 1)
2. ramp-down input and exact worst-case tightening       (Proposition 2)
3. unconstrained receding-horizon gain and the closed-loop LTI system with the Kalman filter,
   plus l_inf gains from disturbances to the tracking error (Theorem 3)
"""
from __future__ import annotations

import numpy as np

from .controllers.mpc import MPCWeights, augmented_model, terminal_cost_matrix
from .estimation import LinearKF
from .model import PatientParams, SamplingConfig, discretize_zoh


# ------------------------------------------------------------------ Lemma 1 / Proposition 2
def is_positive_model(nominal: PatientParams, cfg: SamplingConfig, tol: float = 1e-12) -> bool:
    """Az >= 0 and Bz >= 0 entrywise (so y is monotone nondecreasing in every infusion u_j)."""
    Az, Bz, _ = augmented_model(nominal, cfg)
    return bool(Az.min() >= -tol and Bz.min() >= -tol)


def ramp_down(u_prev: float, du_max: float, n: int) -> np.ndarray:
    """Smallest admissible input sequence: decrease at the maximum allowed rate, never below 0."""
    return np.maximum(u_prev - du_max * (np.arange(n) + 1), 0.0)


def predict_y(z0: np.ndarray, u_seq: np.ndarray, Az, Bz, v: float = 0.0, Ev=None) -> np.ndarray:
    """y_1..y_n (normalized dV_B) from z0 under inputs u_seq (constant v)."""
    z, out = z0.astype(float).copy(), []
    for u in u_seq:
        z = Az @ z + Bz.ravel() * u + (0.0 if Ev is None else Ev.ravel() * v)
        out.append(z[0])
    return np.array(out)


def worst_case_tightening(nominal: PatientParams, cfg: SamplingConfig, w_bar: float, n: int) -> np.ndarray:
    """delta_i, i = 1..n: the largest increase of y_i that |w_k| <= w_bar (both state components,
    every step) can cause. Exact (not conservative) because the model is positive: the worst case
    is the vertex w = +w_bar."""
    Az, _, _ = augmented_model(nominal, cfg)
    nz = Az.shape[0]
    E1 = np.zeros(nz); E1[:2] = 1.0
    g = np.zeros(n)
    v, M = E1.copy(), np.eye(nz)
    for j in range(n):
        g[j] = (M @ E1)[0]          # C Az^j E1
        M = Az @ M
    return w_bar * np.cumsum(g)


# ------------------------------------------------------------------ Theorem 3
def unconstrained_mpc_gain(nominal: PatientParams, cfg: SamplingConfig, w: MPCWeights,
                           return_full: bool = False):
    """First move of the UNCONSTRAINED receding-horizon problem (y_ref = 0):
    u_0 = Kz z0 + Kv v_hat.  Same cost, horizon, terminal weight and bleed-decay as src/controllers/mpc.py."""
    assert cfg.d >= 1
    Az, Bz, Ev = augmented_model(nominal, cfg)
    nz, N = Az.shape[0], w.N
    P = terminal_cost_matrix(Az, Bz, w)
    C = np.zeros((1, nz)); C[0, 0] = 1.0
    Phi = [np.linalg.matrix_power(Az, i) for i in range(N + 1)]
    Gam = np.zeros((N + 1, nz, N)); Psi = np.zeros((N + 1, nz))
    for i in range(1, N + 1):
        for j in range(i):
            Gam[i][:, j] = (Phi[i - 1 - j] @ Bz).ravel()
            Psi[i] += (Phi[i - 1 - j] @ Ev).ravel() * w.v_decay ** j
    D = np.eye(N) - np.eye(N, k=-1)
    e0 = np.zeros((N, 1)); e0[0, 0] = 1.0
    last = np.zeros((1, nz)); last[0, -1] = 1.0          # u_{-1} = newest pipe element
    H = 2 * (Gam[N].T @ P @ Gam[N] + w.Rd * D.T @ D + w.Ru * np.eye(N))
    Fz = 2 * (Gam[N].T @ P @ Phi[N] - w.Rd * D.T @ e0 @ last)
    Fv = 2 * (Gam[N].T @ P @ Psi[N])
    for i in range(1, N + 1):
        CG = C @ Gam[i]
        H += 2 * w.Q * CG.T @ CG
        Fz += 2 * w.Q * CG.T @ (C @ Phi[i])
        Fv += 2 * w.Q * CG.T.ravel() * float((C @ Psi[i])[0])
    Hinv = np.linalg.inv(H)
    Kz = -(Hinv @ Fz)[0]
    Kv = -(Hinv @ Fv)[0]
    if return_full:      # gains for the whole optimal sequence U* = Uz z0 + Uv v_hat
        return -(Hinv @ Fz), -(Hinv @ Fv)
    return Kz, float(Kv)


def closed_loop_system(nominal: PatientParams, cfg: SamplingConfig, w: MPCWeights,
                       meas_std: float, kf_kwargs: dict | None = None):
    """LTI closed loop  xi+ = A xi + Bw w + Bv v + Be eta,   e = Ce xi  (e = y - y_ref, y_ref = 0).
    xi = [z (true augmented plant state); s_pred (Kalman prior)].  Plant = nominal model + w."""
    Az, Bz, Ev = augmented_model(nominal, cfg)
    nz = Az.shape[0]
    kf = LinearKF(nominal, cfg.T, meas_std, **(kf_kwargs or {}))
    L, _ = kf.steady_gain()
    F, G, H = kf.F, kf.G, kf.H
    Kz, Kv = unconstrained_mpc_gain(nominal, cfg, w)
    Kx, Kp = Kz[:2], Kz[2:]
    e0 = np.zeros((1, nz)); e0[0, 0] = 1.0
    Tz = L @ e0                         # s_hat = Tz z + Ts s_pred + L eta
    Ts = np.eye(3) - L @ H
    Ku = np.concatenate([Kx, [Kv]])[None, :]               # u from s_hat
    Kpipe = np.zeros((1, nz)); Kpipe[0, 2:] = Kp           # u from the known pipeline
    pipe0 = np.zeros((1, nz)); pipe0[0, 2] = 1.0           # oldest command arrives next step
    A = np.block([[Az + Bz @ (Ku @ Tz + Kpipe), Bz @ Ku @ Ts],
                  [F @ Tz + G @ pipe0, F @ Ts]])
    Ew = np.zeros((nz, 2)); Ew[:2, :2] = np.eye(2)
    Bw = np.vstack([Ew, np.zeros((3, 2))])
    Bv = np.vstack([Ev, np.zeros((3, 1))])
    Be = np.vstack([Bz @ Ku @ L, F @ L])
    Ce = np.zeros((1, nz + 3)); Ce[0, 0] = 1.0
    return {"A": A, "Bw": Bw, "Bv": Bv, "Be": Be, "Ce": Ce, "Kz": Kz, "Kv": Kv, "L": L}


def linf_gains(sys: dict, n_terms: int = 4000):
    """l_inf -> l_inf gains (sum |impulse response|) from each disturbance to e, and spectral radius.
    For |w_i| <= w_bar (both comps), |v| <= v_bar, |eta| <= eta_bar:
        limsup |e_k| <= g_w w_bar + g_v v_bar + g_eta eta_bar."""
    A, Ce = sys["A"], sys["Ce"]
    rho = float(max(abs(np.linalg.eigvals(A))))
    gw = gv = ge = 0.0
    M = np.eye(A.shape[0])
    for _ in range(n_terms):
        gw += float(np.abs(Ce @ M @ sys["Bw"]).sum())
        gv += float(np.abs(Ce @ M @ sys["Bv"]).sum())
        ge += float(np.abs(Ce @ M @ sys["Be"]).sum())
        M = A @ M
    return {"rho": rho, "g_w": gw, "g_v": gv, "g_eta": ge}


def simulate_closed_loop(sys: dict, w_seq, v_seq, eta_seq) -> np.ndarray:
    """Simulate the LTI closed loop; returns e_k."""
    A = sys["A"]
    xi = np.zeros(A.shape[0])
    out = []
    for k in range(len(v_seq)):
        out.append(float((sys["Ce"] @ xi)[0]))
        xi = A @ xi + sys["Bw"] @ w_seq[k] + sys["Bv"].ravel() * v_seq[k] + sys["Be"].ravel() * eta_seq[k]
    return np.array(out)
