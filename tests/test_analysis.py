import numpy as np
from scipy.optimize import linprog

from src.analysis import (closed_loop_system, is_positive_model, linf_gains, predict_y, ramp_down,
                          simulate_closed_loop, unconstrained_mpc_gain, worst_case_tightening)
from src.controllers.mpc import MPC, MPCWeights, augmented_model
from src.estimation import LinearKF
from src.model import FluidPlant, PatientParams, SamplingConfig

NOM = PatientParams(0.087, 3.4, 4200.0)
CFG = SamplingConfig(T=0.5, tau=3.0)
W = MPCWeights(v_decay=0.6)


def test_model_is_positive_for_all_literature_range_corners():
    for K in (0.028, 0.27):
        for rho in (2.35, 4.45):
            assert is_positive_model(PatientParams(K, rho, 4000.0), CFG)


def test_rampdown_minimizes_peak_output_exactly():
    """Prop. 2: min over admissible inputs of max_i y_i equals the ramp-down peak (v = 0)."""
    Az, Bz, _ = augmented_model(NOM, CFG)
    n, du, umax = 40, 0.006, 0.036
    rng = np.random.default_rng(0)
    for _ in range(25):
        pipe = rng.uniform(0, 0.03, CFG.d)
        z0 = np.concatenate([rng.uniform(-0.06, 0.02, 2), pipe])
        up = pipe[-1]
        y_ramp = predict_y(z0, ramp_down(up, du, n), Az, Bz)
        # LP: min t  s.t. y_i <= t, 0<=u<=umax, |u_j-u_{j-1}|<=du
        Phi = [np.linalg.matrix_power(Az, i) for i in range(n + 1)]
        rows, rhs = [], []
        for i in range(1, n + 1):
            a = np.zeros(n + 1)
            for j in range(i):
                a[j] = (Phi[i - 1 - j] @ Bz)[0, 0]
            a[n] = -1.0
            rows.append(a); rhs.append(-(Phi[i] @ z0)[0])
        for j in range(n):
            a = np.zeros(n + 1); a[j] = 1.0
            if j > 0:
                a[j - 1] = -1.0
            rows.append(a); rhs.append(du + (up if j == 0 else 0.0))
            b = -a.copy(); rows.append(b); rhs.append(du - (up if j == 0 else 0.0))
        res = linprog(np.r_[np.zeros(n), 1.0], A_ub=np.array(rows), b_ub=np.array(rhs),
                      bounds=[(0, umax)] * n + [(None, None)], method="highs")
        assert res.status == 0
        assert abs(res.x[n] - y_ramp.max()) < 1e-7


def test_worst_case_tightening_is_attained_and_not_exceeded():
    n, wbar = 20, 4e-4
    Az, Bz, _ = augmented_model(NOM, CFG)
    delta = worst_case_tightening(NOM, CFG, wbar, n)
    z = np.zeros(Az.shape[0]); rng = np.random.default_rng(3)
    zw = np.zeros_like(z); worst = []
    for i in range(n):
        zw = Az @ zw; zw[:2] += wbar          # w = +w_bar every step
        worst.append(zw[0])
    assert np.allclose(worst, delta)
    for _ in range(50):                       # any other bounded w stays below it
        zz = np.zeros_like(z); ys = []
        for i in range(n):
            zz = Az @ zz; zz[:2] += rng.uniform(-wbar, wbar, 2); ys.append(zz[0])
        assert np.all(np.array(ys) <= delta + 1e-12)


def test_unconstrained_gain_matches_the_qp():
    """Kz, Kv reproduce the MPC's first move when no constraint is active (U* >= 0 everywhere)."""
    c = MPC(NOM, CFG, NOM.V_B0, 1e6, 1e6, 0.0, 1.0, 0.002, W)      # loose limits
    Kz, Kv = unconstrained_mpc_gain(NOM, CFG, W)
    Uz, Uv = unconstrained_mpc_gain(NOM, CFG, W, return_full=True)
    rng = np.random.default_rng(1)
    checked = 0
    for _ in range(60):
        z0 = np.concatenate([rng.uniform(-0.05, -0.01, 2), rng.uniform(0, 0.01, CFG.d)])
        vh = rng.uniform(0.004, 0.012)
        U_full = Uz @ z0 + Uv * vh
        if U_full.min() < 1e-6:          # the u >= 0 bound would be active; not the unconstrained case
            continue
        c.opti.set_value(c.z0, z0); c.opti.set_value(c.vh, vh); c.opti.set_value(c.up, z0[-1])
        u_qp = 0.01 * np.asarray(c.opti.solve().value(c.Us))
        assert np.allclose(u_qp, U_full, atol=1e-6)
        checked += 1
    assert checked >= 5


def test_closed_loop_lti_matches_direct_simulation_and_is_stable():
    sys = closed_loop_system(NOM, CFG, W, meas_std=0.002)
    assert linf_gains(sys)["rho"] < 1.0
    n, rng = 160, np.random.default_rng(5)
    v = np.where(np.arange(n) * CFG.T < 10, 0.01, 0.0)
    eta = rng.uniform(-0.004, 0.004, n)
    w = rng.uniform(-3e-4, 3e-4, (n, 2))
    e_lti = simulate_closed_loop(sys, w, v, eta)
    # direct simulation: true plant (nominal + w), Kalman filter, unconstrained gain
    plant = FluidPlant(NOM, CFG)
    kf = LinearKF(NOM, CFG.T, 0.002)
    # steady-state gain version of the filter, as in the LTI model
    L, _ = kf.steady_gain()
    s = np.zeros(3)                      # prior s_pred
    pipe = [0.0] * CFG.d
    Kz, Kv = sys["Kz"], sys["Kv"]
    e_dir = []
    for k in range(n):
        y = plant.x[0] / NOM.V_B0 + eta[k]
        e_dir.append(plant.x[0] / NOM.V_B0)
        s_hat = s + L.ravel() * (y - s[0])
        u_n = float(Kz @ np.concatenate([s_hat[:2], pipe]) + Kv * s_hat[2])
        s = kf.F @ s_hat + (kf.G * pipe[0]).ravel()
        pipe = pipe[1:] + [u_n]
        plant.step(u_n * NOM.V_B0, v[k] * NOM.V_B0)
        plant.x = plant.x + NOM.V_B0 * np.array([w[k, 0], w[k, 1]])
    assert np.allclose(e_lti, e_dir, atol=1e-9)


def test_linf_bound_dominates_random_and_adversarial_disturbances():
    sys = closed_loop_system(NOM, CFG, W, meas_std=0.002)
    g = linf_gains(sys)
    wbar, vbar, ebar = 3e-4, 0.01, 0.006
    bound = g["g_w"] * wbar + g["g_v"] * vbar + g["g_eta"] * ebar
    rng = np.random.default_rng(7)
    n = 400
    worst = 0.0
    for _ in range(30):
        w = rng.choice([-wbar, wbar], (n, 2)); v = rng.uniform(0, vbar, n); eta = rng.choice([-ebar, ebar], n)
        worst = max(worst, np.abs(simulate_closed_loop(sys, w, v, eta)).max())
    assert worst <= bound + 1e-12
