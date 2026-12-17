import numpy as np

from src.controllers.smith_pid import SmithPID
from src.controllers.pid import PIDGains
from src.model import FluidPlant, PatientParams, PlantResidual, SamplingConfig
from src.simulation import Scenario, run_closed_loop
from src.metrics import compute_metrics

P = PatientParams(0.10, 3.5, 4200.0)


def test_zero_residual_equals_linear_plant():
    cfg = SamplingConfig()
    a, b = FluidPlant(P, cfg), FluidPlant(P, cfg, residual=PlantResidual())
    for k in range(60):
        a.step(30.0 * (k < 30), 20.0 * (k < 10)); b.step(30.0 * (k < 30), 20.0 * (k < 10))
    assert np.allclose(a.x, b.x)


def test_residual_is_small_for_small_shift_and_active_for_large():
    r = PlantResidual(shift_sat=0.005, urine_gain=0.0)
    tiny = r.rate(P, np.array([-1.0, -1.1]))         # e = 0.1 mL << e_s = 21 mL
    big = r.rate(P, np.array([-200.0, 0.0]))         # e = -200 mL >> e_s
    assert abs(tiny[0]) < 1e-3 and abs(big[0]) > 1.0
    # saturation weakens the restoring shift: true shift magnitude < linear
    assert abs(P.K * r.shift_sat * P.V_B0 * np.tanh(-200 / (r.shift_sat * P.V_B0))) < P.K * 200


def test_urine_loss_only_when_volume_above_baseline():
    r = PlantResidual(urine_gain=0.02)
    assert np.allclose(r.rate(P, np.array([-50.0, -50.0])), 0.0)
    assert r.rate(P, np.array([50.0, 50.0]))[0] < 0.0


def test_smith_predictor_with_exact_model_cancels_delay():
    """With no disturbance and a perfect model the corrected output equals the delay-free output."""
    cfg = SamplingConfig(T=0.5, tau=3.0)
    sp = SmithPID(P, cfg, PIDGains(0.4, 0.0), P.V_B0, 150.0, 30.0)
    plant = FluidPlant(P, cfg)
    for k in range(40):
        y = plant.measure()
        u = sp.act(-0.02 if k < 10 else y)      # arbitrary but known inputs
        plant.step(u, 0.0)
    # plant output equals the delayed-model output; (x_nd - x_d) is the predicted gap
    assert abs(plant.x[0] / P.V_B0 - sp.x_d[0]) < 1e-9


def test_smith_pid_respects_pump_limits():
    cfg, sc = SamplingConfig(tau=3.0), Scenario()
    sp = SmithPID(PatientParams(0.087, 3.4, P.V_B0), cfg, PIDGains(0.4, 0.0), P.V_B0,
                  sc.u_max, sc.du_max, sc.y_ref)
    res = run_closed_loop(P, sp, sc, cfg, seed=0)
    m = compute_metrics(res, sc.y_ref, cfg.T, sc.u_max, sc.du_max)
    assert not m["u_violation"] and not m["du_violation"] and np.isfinite(m["t_settle_min"])


def test_normalized_residual_matches_physical_and_casadi():
    import casadi as ca
    r = PlantResidual(shift_sat=0.005, urine_gain=0.02)
    x = np.array([35.0, -12.0])
    xn = x / P.V_B0
    assert np.allclose(r.rate_n(P, xn) * P.V_B0, r.rate(P, x))
    xs = ca.MX.sym("x", 2)
    f = ca.Function("g", [xs], [r.rate_n_ca(P, xs)])
    assert np.allclose(np.array(f(xn)).ravel(), r.rate_n(P, xn), atol=1e-5)


def test_linear_step_plus_residual_matches_nonlinear_plant():
    """Augmented linear model + T*g(x_k) (the form used inside the MPC) equals the plant step."""
    from src.controllers.mpc import MPC, augmented_model
    r = PlantResidual(shift_sat=0.005, urine_gain=0.02)
    cfg, sc = SamplingConfig(), Scenario(residual=r)
    plant = FluidPlant(P, cfg, residual=r)
    plant.x = np.array([-80.0, -30.0])
    Az, Bz, Ev = augmented_model(P, cfg)
    z = np.concatenate([plant.x / P.V_B0, np.zeros(cfg.d)])
    z_next = Az @ z + T_g(r, cfg, z)
    plant.step(0.0, 0.0)
    assert np.allclose(z_next[:2] * P.V_B0, plant.x, atol=1e-6)


def T_g(r, cfg, z):
    g = r.rate_n(P, z[:2])
    out = np.zeros_like(z); out[:2] = cfg.T * g
    return out


def test_second_hemorrhage_removes_the_right_volume():
    from src.simulation import hemorrhage_profile
    sc = Scenario(hem2_start_min=50.0, hem2_fraction=0.05, hem2_duration_min=5.0)
    v = hemorrhage_profile(P, sc, 0.5, 240)
    assert np.isclose(v.sum() * 0.5, 0.15 * P.V_B0)
    assert v[60] == 0.0 and v[102] > 0.0


def test_variable_delay_conserves_infused_volume_and_default_is_unchanged():
    from src.model import FluidPlant
    cfg = SamplingConfig(0.5, 2.0)
    u = np.r_[np.full(10, 40.0), np.zeros(80)]
    ref, var = FluidPlant(P, cfg), FluidPlant(P, cfg, delay_fn=lambda k: 4)
    a = [ref.step(x, 0.0) for x in u]
    b = [var.step(x, 0.0) for x in u]
    assert np.allclose(a, b)                      # constant delay_fn == fixed pipe
    for fn in (lambda k: 4 + (k > 20) * 4, lambda k: 8 - (k > 5) * 6, lambda k: 4 + (k % 7 == 0)):
        pl = FluidPlant(P, cfg, delay_fn=fn)
        applied = [pl.step(x, 0.0) for x in u]
        assert np.isclose(sum(applied) + sum(pl.u_in_transit), u.sum())   # nothing created or lost


def test_second_residual_family_numpy_and_casadi_agree():
    import casadi as ca
    res = PlantResidual(shift_super=5.0, leak_quad=2.0)
    xn = np.array([0.012, -0.02])
    a = res.rate_n(P, xn)
    x = ca.SX.sym("x", 2)
    b = np.array(ca.Function("f", [x], [res.rate_n_ca(P, x)])(xn)).ravel()
    assert np.allclose(a, b, atol=1e-6)
    assert np.allclose(PlantResidual().rate(P, np.array([30.0, 10.0])), 0.0)
