"""Headroom study: how much could a learned residual possibly gain?

    python -m experiments.run_headroom [--taus 3 5] [--noises 0.002 0.006] [--n 15]
Nonlinear plant (configs/nonlinear.yaml), held-out test cohort, same noise seeds. MPCs:
  mpc_linear    nominal linear model (what we have now)
  mpc_res_nom   nominal params + known residual FORM evaluated at nominal K, rho
                (a perfect shape-learner that knows nothing patient-specific)
  mpc_oracle    true patient params + true residual (upper bound for any learned model)
headroom = (IAE_linear - IAE_oracle) / IAE_linear
Output: results/headroom.csv
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.controllers.mpc import MPC, MPCWeights
from src.metrics import compute_metrics
from src.model import BoundResidual, PatientParams, SamplingConfig
from src.patients import TEST_SEED, generate_cohort
from src.simulation import Scenario, run_closed_loop

ROOT = Path(__file__).resolve().parents[1]


def main(taus, noises, n):
    cfg_all = yaml.safe_load(open(ROOT / "configs" / "nonlinear.yaml"))
    base = Scenario.from_config(cfg_all)
    assert base.residual is not None
    w = MPCWeights(**cfg_all["mpc"])
    nom = cfg_all["nominal_model"]
    test = generate_cohort(n, TEST_SEED)
    rows = []
    for tau, noise in itertools.product(taus, noises):
        cfg = SamplingConfig(T=cfg_all["sampling"]["T"], tau=tau)
        sc = dataclasses.replace(base, noise_std=noise)
        for i, p in enumerate(test):
            nomp = PatientParams(nom["K"], nom["rho"], p.V_B0)
            mk = lambda model, **kw: MPC(model, cfg, p.V_B0, sc.u_max, sc.du_max, sc.y_ref,
                                         sc.y_max, noise, w, **kw)
            ctrls = {
                "mpc_linear": mk(nomp),
                "mpc_res_nom": mk(nomp, residual=BoundResidual(sc.residual, nomp)),
                "mpc_oracle": mk(p, residual=BoundResidual(sc.residual, p)),
            }
            for name, c in ctrls.items():
                r = run_closed_loop(p, c, sc, cfg, seed=i)
                m = compute_metrics(r, sc.y_ref, cfg.T, sc.u_max, sc.du_max, y_max=sc.y_max)
                rows.append({"tau": tau, "noise": noise, "patient": i, "controller": name,
                             "fails": c.n_fail, **m})
        d = pd.DataFrame(rows)
        d = d[(d.tau == tau) & (d.noise == noise)]
        g = d.groupby("controller")[["iae", "max_deficit", "y_excess"]].mean()
        print(f"tau={tau} noise={noise}\n{g.round(4).to_string()}", flush=True)
        pd.DataFrame(rows).to_csv(ROOT / "results" / "headroom.csv", index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--taus", type=float, nargs="+", default=[3.0, 5.0])
    ap.add_argument("--noises", type=float, nargs="+", default=[0.002, 0.006])
    ap.add_argument("--n", type=int, default=15)
    a = ap.parse_args()
    main(a.taus, a.noises, a.n)
