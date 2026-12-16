import numpy as np

from src.controllers.pid import PID, PIDGains
from src.metrics import compute_metrics
from src.model import PatientParams, SamplingConfig
from src.simulation import Scenario, run_closed_loop


def _pid(p, cfg, sc, **kw):
    return PID(PIDGains(**kw), p.V_B0, cfg.T, sc.u_max, sc.du_max, sc.y_ref)


def test_pump_limits_always_respected():
    p, cfg, sc = PatientParams(0.05, 1.0, 5000.0), SamplingConfig(), Scenario()
    res = run_closed_loop(p, _pid(p, cfg, sc, Kp=1.0, Ki=0.05), sc, cfg, seed=1)
    m = compute_metrics(res, sc.y_ref, cfg.T, sc.u_max, sc.du_max)
    assert not m["u_violation"] and not m["du_violation"]


def test_nominal_patient_recovers():
    p, cfg, sc = PatientParams(0.08, 1.0, 5000.0), SamplingConfig(), Scenario()
    res = run_closed_loop(p, _pid(p, cfg, sc, Kp=0.10, Ki=0.004), sc, cfg, seed=0)
    m = compute_metrics(res, sc.y_ref, cfg.T, sc.u_max, sc.du_max)
    assert np.isfinite(m["t_settle_min"])


def test_antiwindup_integrator_frozen_when_saturated():
    p, cfg, sc = PatientParams(0.08, 1.0, 5000.0), SamplingConfig(), Scenario()
    c = _pid(p, cfg, sc, Kp=5.0, Ki=1.0)
    for _ in range(200):
        c.act(-0.5)          # large persistent deficit -> saturated at u_max
    assert c.u_prev == sc.u_max
    assert c.I < 1.0         # integral did not run away (would be ~50 otherwise)
