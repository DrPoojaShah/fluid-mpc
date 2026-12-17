"""Closed-loop simulation harness and scenario definition."""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .model import FluidPlant, PatientParams, PlantResidual, SamplingConfig


@dataclass(frozen=True)
class Scenario:
    horizon_min: float = 120.0
    noise_std: float = 0.002
    hem_fraction: float = 0.10     # fraction of V_B0 lost
    hem_duration_min: float = 10.0
    y_ref: float = 0.0
    y_max: float = 0.01            # volume-overload safety limit on dV_B/V_B0
    u_max: float = 150.0           # mL/min
    du_max: float = 30.0           # mL/min per step
    residual: PlantResidual | None = None   # synthetic unmodeled dynamics in the TRUE plant
    hem2_start_min: float = 0.0    # optional second bleed (off when hem2_fraction = 0)
    hem2_fraction: float = 0.0
    hem2_duration_min: float = 0.0
    delay_ramp: tuple | None = None   # (t_start_min, t_end_min, tau_end_min): true delay moves linearly from cfg.tau

    @classmethod
    def from_config(cls, cfg: dict) -> "Scenario":
        return cls(horizon_min=cfg["horizon_min"], noise_std=cfg["noise_std"],
                   hem_fraction=cfg["hemorrhage"]["fraction"],
                   hem_duration_min=cfg["hemorrhage"]["duration_min"],
                   y_ref=cfg["y_ref"], y_max=cfg["y_max"], u_max=cfg["pump"]["u_max"],
                   du_max=cfg["pump"]["du_max"],
                   residual=PlantResidual(**cfg["residual"]) if cfg.get("residual") else None)


def hemorrhage_profile(p: PatientParams, sc: Scenario, T: float, n: int) -> np.ndarray:
    """v_k [mL/min]: constant-rate bleed from t = 0 for hem_duration_min, plus an optional second bleed."""
    rate = sc.hem_fraction * p.V_B0 / sc.hem_duration_min
    t = np.arange(n) * T
    v = np.where(t < sc.hem_duration_min, rate, 0.0)
    if sc.hem2_fraction > 0:
        on = (t >= sc.hem2_start_min) & (t < sc.hem2_start_min + sc.hem2_duration_min)
        v = v + np.where(on, sc.hem2_fraction * p.V_B0 / sc.hem2_duration_min, 0.0)
    return v


def run_closed_loop(p: PatientParams, controller, sc: Scenario, cfg: SamplingConfig,
                    seed: int = 0) -> dict:
    """Simulate one patient. controller.act(y) -> u (mL/min), once per sample."""
    n = int(round(sc.horizon_min / cfg.T))
    v = hemorrhage_profile(p, sc, cfg.T, n)
    delay_fn = None
    if sc.delay_ramp is not None:
        t0, t1, tau_end = sc.delay_ramp
        def delay_fn(k, t0=t0, t1=t1, tau_end=tau_end):
            t = k * cfg.T
            tau = cfg.tau if t <= t0 else tau_end if t >= t1 else cfg.tau + (tau_end - cfg.tau) * (t - t0) / (t1 - t0)
            return int(round(tau / cfg.T))
    plant = FluidPlant(p, cfg, noise_std=sc.noise_std, rng=np.random.default_rng(seed),
                       residual=sc.residual, delay_fn=delay_fn)
    controller.reset()
    out = {k: np.zeros(n) for k in ("t", "dV", "r", "y_meas", "y_true", "u", "v")}
    for k in range(n):
        y_meas = plant.measure()
        u = controller.act(y_meas)
        out["t"][k] = k * cfg.T
        out["dV"][k], out["r"][k] = plant.x
        out["y_meas"][k] = y_meas
        out["y_true"][k] = plant.x[0] / p.V_B0
        out["u"][k], out["v"][k] = u, v[k]
        plant.step(u, v[k])
    return out
