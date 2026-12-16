"""PID baseline on virtual patients.

Run from the repo root:  python -m experiments.run_pid_baseline [--n 30]
Outputs: results/pid_baseline_trajectories.png, results/pid_baseline_metrics.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.controllers.pid import PID, PIDGains
from src.metrics import compute_metrics
from src.model import SamplingConfig
from src.patients import TEST_SEED, generate_cohort
from src.simulation import Scenario, run_closed_loop

ROOT = Path(__file__).resolve().parents[1]


def main(n_patients: int, n_plot: int = 5):
    cfg_all = yaml.safe_load(open(ROOT / "configs" / "baseline.yaml"))
    cfg = SamplingConfig(**cfg_all["sampling"])
    sc = Scenario.from_config(cfg_all)
    gains = PIDGains(**cfg_all["pid"])
    cohort = generate_cohort(n_patients, TEST_SEED)

    rows, runs = [], []
    for i, p in enumerate(cohort):
        pid = PID(gains, p.V_B0, cfg.T, sc.u_max, sc.du_max, sc.y_ref)
        res = run_closed_loop(p, pid, sc, cfg, seed=i)
        m = compute_metrics(res, sc.y_ref, cfg.T, sc.u_max, sc.du_max)
        rows.append({"patient": i, "K": p.K, "rho": p.rho, "V_B0": p.V_B0, **m})
        runs.append(res)

    df = pd.DataFrame(rows)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    df.to_csv(out / "pid_baseline_metrics.csv", index=False)
    print(df.drop(columns="patient").describe().T[["mean", "std", "min", "max"]].round(4))
    print(f"settled: {df.t_settle_min.notna().sum()}/{len(df)}  "
          f"u violations: {int(df.u_violation.sum())}  du violations: {int(df.du_violation.sum())}")

    fig, ax = plt.subplots(3, 1, figsize=(8, 8), sharex=True)
    for i in range(min(n_plot, len(runs))):
        r, p = runs[i], cohort[i]
        lab = f"K={p.K:.3f}, ρ={p.rho:.2f}, V={p.V_B0:.0f}"
        ax[0].plot(r["t"], r["dV"], label=lab)
        ax[1].plot(r["t"], r["y_true"], label=lab)
        ax[2].plot(r["t"], r["u"], label=lab)
    ax[0].axhline(0, color="k", ls="--", lw=1)
    ax[0].set_ylabel("ΔV_B [mL]")
    ax[1].axhline(sc.y_ref, color="k", ls="--", lw=1, label="target")
    ax[1].set_ylabel("ΔV_B / V_B0")
    ax[2].axhline(sc.u_max, color="r", ls=":", lw=1, label="pump limit")
    ax[2].set_ylabel("u [mL/min]"); ax[2].set_xlabel("time [min]")
    ax[0].legend(fontsize=7)
    ax[0].set_title("PID baseline, held-out virtual patients (placeholder parameter ranges)")
    fig.tight_layout()
    fig.savefig(out / "pid_baseline_trajectories.png", dpi=150)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    main(ap.parse_args().n)
