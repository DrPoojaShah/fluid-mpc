import numpy as np
import pytest
from scipy.integrate import solve_ivp

from src.model import (FluidPlant, PatientParams, SamplingConfig,
                       continuous_matrices, discretize_euler, discretize_zoh)
from src.patients import generate_cohort, load_ranges

P = PatientParams(K=0.08, rho=1.0, V_B0=5000.0)


def test_euler_matrices_match_handoff():
    A, B = discretize_euler(P, 0.5)
    assert np.allclose(A, [[1 - 0.04, 0.04], [0, 1]])
    assert np.allclose(B.ravel(), 0.5 * np.array([1, 1 / (1 + P.rho)]))


def test_zoh_matches_ode_solution():
    """Exact ZOH step equals integrating the ODE with constant input."""
    T, w = 0.5, 37.0  # w = u - v
    A, B = continuous_matrices(P)
    sol = solve_ivp(lambda t, x: A @ x + B.ravel() * w, [0, T], [-100.0, -50.0],
                    rtol=1e-12, atol=1e-12)
    Ad, Bd = discretize_zoh(P, T)
    x1 = Ad @ np.array([-100.0, -50.0]) + Bd.ravel() * w
    assert np.allclose(x1, sol.y[:, -1], atol=1e-8)


def test_euler_close_to_zoh_for_small_T():
    Ae, Be = discretize_euler(P, 0.01)
    Az, Bz = discretize_zoh(P, 0.01)
    assert np.allclose(Ae, Az, atol=1e-4) and np.allclose(Be, Bz, atol=1e-4)


def test_euler_rejects_unstable_step():
    with pytest.raises(ValueError):
        discretize_euler(PatientParams(K=5.0, rho=1.0, V_B0=5000.0), 0.5)


def test_delay_is_exactly_d_steps():
    cfg = SamplingConfig(T=0.5, tau=1.5)   # d = 3
    assert cfg.d == 3
    plant = FluidPlant(P, cfg)
    plant.step(100.0, 0.0)                  # command at k = 0
    for _ in range(cfg.d - 1):
        assert plant.x[1] == 0.0            # nothing has arrived yet
        plant.step(0.0, 0.0)
    assert plant.x[1] == 0.0
    plant.step(0.0, 0.0)                    # arrives at step k = d
    assert plant.x[1] > 0.0


def test_no_input_no_hemorrhage_stays_at_equilibrium():
    plant = FluidPlant(P, SamplingConfig())
    for _ in range(50):
        plant.step(0.0, 0.0)
    assert np.allclose(plant.x, 0.0)


def test_mass_balance_steady_state():
    """After inputs stop, dV_B -> r_B and r_B = sum(u - v)/(1+rho)."""
    cfg = SamplingConfig(T=0.5, tau=1.0)
    plant = FluidPlant(P, cfg)
    total = 0.0
    for k in range(40):
        u = 20.0 if k < 20 else 0.0
        plant.step(u, 0.0)
        total += u * cfg.T
    for _ in range(2000):
        plant.step(0.0, 0.0)
    assert plant.x[0] == pytest.approx(total / (1 + P.rho), rel=1e-6)
    assert plant.x[1] == pytest.approx(total / (1 + P.rho), rel=1e-6)


def test_cohorts_reproducible_and_distinct():
    r = load_ranges()
    assert generate_cohort(5, 1, r) == generate_cohort(5, 1, r)
    assert generate_cohort(5, 1, r) != generate_cohort(5, 2, r)
    for p in generate_cohort(200, 3, r):
        assert r["K"]["low"] <= p.K <= r["K"]["high"]
        assert r["rho"]["low"] <= p.rho <= r["rho"]["high"]
        assert r["V_B0"]["low"] <= p.V_B0 <= r["V_B0"]["high"]
