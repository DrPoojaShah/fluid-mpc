"""Compare PID and MPC on a virtual-patient cohort.

    python -m experiments.run_compare --n 30 --cohort test
Controllers: pid | mpc_nominal (MPC with population-typical K, rho; V_B0 known)
             | mpc_oracle (MPC with the patient's true K, rho; an upper bound).
Cohort 'train' is for any tuning; report final numbers on 'test' only.
"""
from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

from src.controllers.mpc import MPC, MPCWeights
from src.controllers.pid import PID, PIDGains
from src.metrics import compute_metrics
from src.model import PatientParams, SamplingConfig
from src.patients import TEST_SEED, TRAIN_SEED, generate_cohort
from src.simulation import Scenario, run_closed_loop

ROOT = Path(__file__).resolve().parents[1]


def make_controllers(cfg_all: dict, p: PatientParams, cfg: SamplingConfig, sc: Scenario) -> dict:
    nom = PatientParams(cfg_all["nominal_model"]["K"], cfg_all["nominal_model"]["rho"], p.V_B0)
    w = MPCWeights(**cfg_all["mpc"])
    mk = lambda model: MPC(model, cfg, p.V_B0, sc.u_max, sc.du_max, sc.y_ref, sc.y_max, sc.noise_std, w)
    return {
        "pid": PID(PIDGains(**cfg_all["pid"]), p.V_B0, cfg.T, sc.u_max, sc.du_max, sc.y_ref),
        "mpc_nominal": mk(nom),
        "mpc_oracle": mk(p),
    }


def main(n: int, cohort_name: str, n_plot: int = 4, config: str = "baseline.yaml"):
    cfg_all = yaml.safe_load(open(ROOT / "configs" / config))
    cfg = SamplingConfig(**cfg_all["sampling"])
    sc = Scenario.from_config(cfg_all)
    cohort = generate_cohort(n, TEST_SEED if cohort_name == "test" else TRAIN_SEED)

    rows, runs = [], []
    for i, p in enumerate(cohort):
        ctrls = make_controllers(cfg_all, p, cfg, sc)
        runs.append({})
        for name, c in ctrls.items():
            res = run_closed_loop(p, c, sc, cfg, seed=i)   # same noise seed for every controller
            m = compute_metrics(res, sc.y_ref, cfg.T, sc.u_max, sc.du_max, y_max=sc.y_max)
            rows.append({"patient": i, "controller": name, "K": p.K, "rho": p.rho, "V_B0": p.V_B0,
                         "solver_fails": getattr(c, "n_fail", 0), **m})
            runs[-1][name] = res
    df = pd.DataFrame(rows)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    df.to_csv(out / f"compare_{cohort_name}.csv", index=False)

    cols = ["iae", "max_deficit", "max_overshoot", "y_excess", "min_above_ymax", "t_settle_min",
            "total_infused_mL"]
    g = df.groupby("controller")
    print(f"cohort={cohort_name}, n={n}")
    print(g[cols].mean().round(4).to_string())
    print("patients violating y_max:", (df[df.y_excess > 1e-9].groupby("controller").size()
                                         .reindex(g.size().index, fill_value=0)).to_dict())
    print("never settled (+-1%):", df[df.t_settle_min.isna()].groupby("controller").size()
          .reindex(g.size().index, fill_value=0).to_dict())
    print("pump violations:", int(df.u_violation.sum() + df.du_violation.sum()),
          " solver fails:", int(df.solver_fails.sum()))

    fig, ax = plt.subplots(2, n_plot, figsize=(3.6 * n_plot, 6), sharex=True)
    colors = {"pid": "tab:blue", "mpc_nominal": "tab:orange", "mpc_oracle": "tab:green"}
    for j in range(n_plot):
        for name, r in runs[j].items():
            ax[0, j].plot(r["t"], r["y_true"], color=colors[name], label=name)
            ax[1, j].plot(r["t"], r["u"], color=colors[name])
        p = cohort[j]
        ax[0, j].axhline(sc.y_max, color="r", ls=":", lw=1)
        ax[0, j].axhline(sc.y_ref, color="k", ls="--", lw=1)
        ax[0, j].set_title(f"K={p.K:.3f} ρ={p.rho:.2f} V={p.V_B0:.0f}", fontsize=8)
        ax[1, j].set_xlabel("time [min]")
    ax[0, 0].set_ylabel("ΔV_B / V_B0"); ax[1, 0].set_ylabel("u [mL/min]")
    ax[0, 0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / f"compare_{cohort_name}.png", dpi=140)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("--cohort", choices=["train", "test"], default="train")
    ap.add_argument("--config", default="baseline.yaml")
    a = ap.parse_args()
    main(a.n, a.cohort, config=a.config)
