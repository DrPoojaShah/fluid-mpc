"""Delay x noise sweep: where does a TUNED classical controller stop being competitive with the MPC?

    python -m experiments.run_sweep [--config baseline.yaml] [--taus 1 3 5] [--tag linear]
Controllers: pid (tuned P/PI), smith (Smith-predictor PI, tuned), mpc.
For each (tau, noise) the PID and Smith gains are re-tuned on the train cohort
(grid over Kp, Ki); the MPC settings are fixed and it receives the true delay.
Final numbers come from the held-out test cohort.
Output: results/sweep_<tag>.csv, results/sweep_<tag>.png
"""
from __future__ import annotations

import argparse
import dataclasses
import itertools
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.controllers.mpc import MPC, MPCWeights
from src.controllers.pid import PID, PIDGains
from src.controllers.smith_pid import SmithPID
from src.metrics import compute_metrics
from src.model import PatientParams, SamplingConfig
from src.patients import TEST_SEED, TRAIN_SEED, generate_cohort
from src.simulation import Scenario, run_closed_loop

ROOT = Path(__file__).resolve().parents[1]
TAUS = [1.0, 2.0, 3.0, 4.0, 5.0]       # min
NOISES = [0.002, 0.006]                 # std of eta (normalized)
N_TUNE, N_TEST = 10, 15
KP_GRID, KI_GRID = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.2], [0.0, 0.001]


def evaluate(make_ctrl, cohort, sc, cfg):
    ms = []
    for i, p in enumerate(cohort):
        r = run_closed_loop(p, make_ctrl(p), sc, cfg, seed=i)
        ms.append(compute_metrics(r, sc.y_ref, cfg.T, sc.u_max, sc.du_max, y_max=sc.y_max))
    return ms


def agg(ms):
    f = lambda k: float(np.nanmean([m[k] for m in ms])) if not all(np.isnan([m[k] for m in ms])) else np.nan
    return {"iae": f("iae"), "deficit": f("max_deficit"), "y_excess": f("y_excess"),
            "overshoot": f("max_overshoot"),
            "viol_frac": float(np.mean([m["y_excess"] > 1e-9 for m in ms])),
            "unsettled_frac": float(np.mean([np.isnan(m["t_settle_min"]) for m in ms])),
            "t_settle": f("t_settle_min")}


def tune(maker, train, sc, cfg):
    best = None
    for Kp, Ki in itertools.product(KP_GRID, KI_GRID):
        a = agg(evaluate(maker(PIDGains(Kp, Ki)), train, sc, cfg))
        score = a["iae"] + 10 * a["y_excess"] + 5 * a["unsettled_frac"]
        if best is None or score < best[0]:
            best = (score, Kp, Ki)
    return best[1], best[2]


def main(config: str, taus: list[float], tag: str):
    cfg_all = yaml.safe_load(open(ROOT / "configs" / config))
    base = Scenario.from_config(cfg_all)
    w = MPCWeights(**cfg_all["mpc"])
    nom = cfg_all["nominal_model"]
    train, test = generate_cohort(N_TUNE, TRAIN_SEED), generate_cohort(N_TEST, TEST_SEED)
    rows = []
    for tau, noise in itertools.product(taus, NOISES):
        cfg = SamplingConfig(T=cfg_all["sampling"]["T"], tau=tau)
        sc = dataclasses.replace(base, noise_std=noise)
        nomp = lambda p: PatientParams(nom["K"], nom["rho"], p.V_B0)
        makers = {
            "pid": lambda g: (lambda p: PID(g, p.V_B0, cfg.T, sc.u_max, sc.du_max, sc.y_ref)),
            "smith": lambda g: (lambda p: SmithPID(nomp(p), cfg, g, p.V_B0, sc.u_max, sc.du_max, sc.y_ref)),
        }
        ctrls, gains = {}, {}
        for cname, mkr in makers.items():
            Kp, Ki = tune(mkr, train, sc, cfg)
            gains[cname] = (Kp, Ki)
            ctrls[cname] = mkr(PIDGains(Kp, Ki))
        ctrls["mpc"] = lambda p: MPC(nomp(p), cfg, p.V_B0, sc.u_max, sc.du_max, sc.y_ref,
                                     sc.y_max, noise, w)
        line = f"tau={tau} noise={noise}:"
        for name, mk in ctrls.items():
            a = agg(evaluate(mk, test, sc, cfg))
            Kp, Ki = gains.get(name, (np.nan, np.nan))
            rows.append({"tau": tau, "noise": noise, "controller": name, "Kp": Kp, "Ki": Ki, **a})
            line += f" {name}: iae={a['iae']:.3f} exc={a['y_excess']:.4f} |"
        print(line, flush=True)
    df = pd.DataFrame(rows)
    out = ROOT / "results"
    df.to_csv(out / f"sweep_{tag}.csv", index=False)
    print(df.round(4).to_string())

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.8))
    cols = {"pid": "tab:blue", "smith": "tab:green", "mpc": "tab:orange"}
    for noise, ls in zip(NOISES, ["-", "--"]):
        for name, c in cols.items():
            d = df[(df.noise == noise) & (df.controller == name)]
            ax[0].plot(d.tau, d.iae, ls, color=c, marker="o", label=f"{name}, noise={noise}")
            ax[1].plot(d.tau, d.deficit, ls, color=c, marker="o")
            ax[2].plot(d.tau, d.y_excess, ls, color=c, marker="o")
    for a, t in zip(ax, ["IAE", "worst deficit", "overload above y_max"]):
        a.set_title(f"{t} ({tag})"); a.set_xlabel("infusion delay τ [min]")
    ax[0].legend(fontsize=6)
    fig.tight_layout(); fig.savefig(out / f"sweep_{tag}.png", dpi=140)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="baseline.yaml")
    ap.add_argument("--taus", type=float, nargs="+", default=TAUS)
    ap.add_argument("--tag", default="linear")
    a = ap.parse_args()
    main(a.config, a.taus, a.tag)
