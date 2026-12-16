"""Per-patient paired comparisons with bootstrap 95% CIs (nonlinear plant, 15 held-out patients).

    python -m experiments.paired_stats
Needs results/{sweep_nonlinear,headroom,learned}.csv. PID and Smith-PID are re-run per patient with the
gains tuned by run_sweep (same cohort, same noise seeds). Output: paper/paired_stats.csv
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.controllers.pid import PID, PIDGains
from src.controllers.smith_pid import SmithPID
from src.metrics import compute_metrics
from src.model import PatientParams, SamplingConfig
from src.patients import TEST_SEED, generate_cohort
from src.simulation import Scenario, run_closed_loop

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"


def main(n: int = 15, n_boot: int = 20000):
    cfg_all = yaml.safe_load(open(ROOT / "configs" / "nonlinear.yaml"))
    base = Scenario.from_config(cfg_all)
    nom = cfg_all["nominal_model"]
    test = generate_cohort(n, TEST_SEED)
    sweep = pd.read_csv(RES / "sweep_nonlinear.csv")
    rows = []
    for tau in (3.0, 5.0):
        for noise in (0.002, 0.006):
            cfg = SamplingConfig(cfg_all["sampling"]["T"], tau)
            sc = dataclasses.replace(base, noise_std=noise)
            for name in ("pid", "smith"):
                g = sweep[(sweep.tau == tau) & (sweep.noise == noise) & (sweep.controller == name)].iloc[0]
                gains = PIDGains(g.Kp, g.Ki)
                for i, p in enumerate(test):
                    if name == "pid":
                        c = PID(gains, p.V_B0, cfg.T, sc.u_max, sc.du_max, sc.y_ref)
                    else:
                        c = SmithPID(PatientParams(nom["K"], nom["rho"], p.V_B0), cfg, gains, p.V_B0,
                                     sc.u_max, sc.du_max, sc.y_ref)
                    m = compute_metrics(run_closed_loop(p, c, sc, cfg, seed=i), sc.y_ref, cfg.T,
                                        sc.u_max, sc.du_max, y_max=sc.y_max)
                    rows.append({"tau": tau, "noise": noise, "patient": i, "controller": name, **m})
    d = pd.concat([pd.DataFrame(rows), pd.read_csv(RES / "headroom.csv"), pd.read_csv(RES / "learned.csv")])
    p = d.pivot_table(index=["tau", "noise", "patient"], columns="controller", values="iae")
    rng = np.random.default_rng(0)
    out = []
    pairs = [("mpc_linear", "pid"), ("mpc_linear", "smith"), ("mpc_learned", "pid"), ("mpc_learned", "mpc_linear")]
    for (tau, noise), block in p.groupby(level=[0, 1]):
        for a, b in pairs:
            imp = (100 * (block[b] - block[a]) / block[b]).to_numpy()
            boots = rng.choice(imp, (n_boot, len(imp))).mean(1)
            lo, hi = np.percentile(boots, [2.5, 97.5])
            out.append({"tau": tau, "noise": noise, "controller": a, "versus": b, "mean_improvement_pct": imp.mean(),
                        "ci_low": lo, "ci_high": hi, "wins": int((imp > 0).sum()), "n": len(imp)})
    o = pd.DataFrame(out)
    (ROOT / "paper").mkdir(exist_ok=True)
    o.to_csv(ROOT / "paper" / "paired_stats.csv", index=False)
    print(d.groupby(["tau", "noise", "controller"]).iae.mean().unstack().round(3).to_string())
    print(o.round(1).to_string())


if __name__ == "__main__":
    main()
