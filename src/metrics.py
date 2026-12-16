"""Closed-loop performance metrics (computed on the TRUE, noise-free output)."""
from __future__ import annotations

import numpy as np


def compute_metrics(res: dict, y_ref: float, T: float, u_max: float,
                    du_max: float, band: float = 0.01,
                    y_max: float | None = None) -> dict:
    y, u, t = res["y_true"], res["u"], res["t"]
    e = y - y_ref
    outside = np.abs(e) > band
    # settling time: last time the error is outside +-band (nan if never settled)
    if outside[-1]:
        t_settle = np.nan
    elif outside.any():
        t_settle = float(t[np.where(outside)[0][-1]] + T)
    else:
        t_settle = 0.0
    du = np.diff(u, prepend=0.0)
    out_extra = {}
    if y_max is not None:
        out_extra = {"y_excess": float(max(0.0, y.max() - y_max)),
                     "min_above_ymax": float(np.sum(y > y_max) * T)}
    return {**out_extra,
        "iae": float(np.sum(np.abs(e)) * T),          # [-]*min
        "rmse": float(np.sqrt(np.mean(e ** 2))),
        "max_deficit": float(max(0.0, -e.min())),     # worst volume shortfall
        "max_overshoot": float(max(0.0, e.max())),    # worst volume excess above target
        "t_settle_min": t_settle,
        "total_infused_mL": float(np.sum(u) * T),
        "u_violation": bool(np.any(u < -1e-9) or np.any(u > u_max + 1e-9)),
        "du_violation": bool(np.any(np.abs(du) > du_max + 1e-9)),
    }
