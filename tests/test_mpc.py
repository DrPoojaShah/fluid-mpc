import numpy as np

from src.controllers.mpc import MPC, MPCWeights, augmented_model
from src.estimation import LinearKF
from src.metrics import compute_metrics
from src.model import FluidPlant, PatientParams, SamplingConfig
from src.simulation import Scenario, run_closed_loop

P = PatientParams(0.10, 3.5, 4200.0)


def test_augmented_model_matches_plant():
    """Delay-augmented prediction model reproduces the simulated plant exactly."""
    cfg = SamplingConfig(T=0.5, tau=1.0)
    Az, Bz, Ev = augmented_model(P, cfg)
    plant = FluidPlant(P, cfg)
    z = np.zeros(2 + cfg.d)
    rng = np.random.default_rng(0)
    for _ in range(40):
        u, v = rng.uniform(0, 40), 10.0
        z = Az @ z + (Bz * (u / P.V_B0)).ravel() + (Ev * (v / P.V_B0)).ravel()
        plant.step(u, v)
        assert np.allclose(z[:2] * P.V_B0, plant.x, atol=1e-8)


def test_kf_recovers_constant_hemorrhage():
    cfg = SamplingConfig()
    kf = LinearKF(P, cfg.T, 0.002)
    plant = FluidPlant(P, cfg, noise_std=0.002, rng=np.random.default_rng(1))
    v = 30.0
    for _ in range(80):
        kf.update(plant.measure())
        kf.predict(plant.u_in_transit[0] / P.V_B0)
        plant.step(0.0, v)
    assert abs(kf.s[2] * P.V_B0 - v) < 0.2 * v


def test_mpc_respects_pump_limits_and_never_fails():
    cfg, sc = SamplingConfig(), Scenario(horizon_min=60.0)
    c = MPC(PatientParams(0.087, 3.4, P.V_B0), cfg, P.V_B0, sc.u_max, sc.du_max,
            sc.y_ref, sc.y_max, sc.noise_std, MPCWeights(v_decay=0.6))
    res = run_closed_loop(P, c, sc, cfg, seed=0)
    m = compute_metrics(res, sc.y_ref, cfg.T, sc.u_max, sc.du_max, y_max=sc.y_max)
    assert not m["u_violation"] and not m["du_violation"]
    assert c.n_fail == 0
    assert m["max_deficit"] < 0.04       # clearly better than the open loop (~0.05+)
