"""Learned-residual MPC vs linear MPC and the known-residual oracle.

    python -m experiments.run_learned [--shift]      (run train_residual first)
Default: the plant residual is the one the net was trained on. --shift: the TEST plant has a
differently shaped residual (shift_sat 0.003, urine_gain 0.04; the net is NOT retrained),
to probe robustness to a wrong learned model. Same test cohort and noise seeds as
run_headroom, whose CSV supplies mpc_linear / mpc_res_nom / mpc_oracle (non-shift case).
Output: results/learned[_shift].csv
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
from pathlib import Path

import pandas as pd
import yaml

from src.controllers.mpc import MPC, MPCWeights
from src.learning import ResidualNet
from src.metrics import compute_metrics
from src.model import BoundResidual, PatientParams, PlantResidual, SamplingConfig
from src.patients import TEST_SEED, generate_cohort
from src.simulation import Scenario, run_closed_loop

ROOT = Path(__file__).resolve().parents[1]


def main(shift: bool, taus, noises, n):
    cfg_all = yaml.safe_load(open(ROOT / "configs" / "nonlinear.yaml"))
    base = Scenario.from_config(cfg_all)
    if shift:
        base = dataclasses.replace(base, residual=PlantResidual(shift_sat=0.003, urine_gain=0.04))
    w = MPCWeights(**cfg_all["mpc"])
    nom = cfg_all["nominal_model"]
    net = ResidualNet.load(ROOT / "models" / "residual_net.npz")
    test = generate_cohort(n, TEST_SEED)
    rows = []
    for tau, noise in itertools.product(taus, noises):
        cfg = SamplingConfig(T=cfg_all["sampling"]["T"], tau=tau)
        sc = dataclasses.replace(base, noise_std=noise)
        for i, p in enumerate(test):
            nomp = PatientParams(nom["K"], nom["rho"], p.V_B0)
            mk = lambda **kw: MPC(nomp, cfg, p.V_B0, sc.u_max, sc.du_max, sc.y_ref, sc.y_max,
                                  noise, w, **kw)
            ctrls = {"mpc_learned": mk(residual=net)}
            if shift:      # linear baseline and known-form oracle are not in the headroom CSV
                ctrls["mpc_linear"] = mk()
                ctrls["mpc_res_nom"] = mk(residual=BoundResidual(sc.residual, nomp))
            for name, c in ctrls.items():
                r = run_closed_loop(p, c, sc, cfg, seed=i)
                m = compute_metrics(r, sc.y_ref, cfg.T, sc.u_max, sc.du_max, y_max=sc.y_max)
                rows.append({"tau": tau, "noise": noise, "patient": i, "controller": name,
                             "fails": c.n_fail, **m})
        d = pd.DataFrame(rows)
        d = d[(d.tau == tau) & (d.noise == noise)]
        print(f"tau={tau} noise={noise}\n"
              f"{d.groupby('controller')[['iae', 'max_deficit', 'y_excess']].mean().round(4).to_string()}",
              flush=True)
        pd.DataFrame(rows).to_csv(ROOT / "results" / ("learned_shift.csv" if shift else "learned.csv"),
                                  index=False)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--shift", action="store_true")
    ap.add_argument("--taus", type=float, nargs="+", default=[3.0, 5.0])
    ap.add_argument("--noises", type=float, nargs="+", default=[0.002, 0.006])
    ap.add_argument("--n", type=int, default=15)
    a = ap.parse_args()
    main(a.shift, a.taus, a.noises, a.n)
