"""Figures for the manuscript.   python -m experiments.make_figures
Needs results/sweep_nonlinear.csv and results/learned.csv. Output: paper/figures/*.pdf
"""
from __future__ import annotations

import dataclasses
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml

from src.analysis import worst_case_tightening
from src.controllers.mpc import MPC, MPCWeights
from src.controllers.pid import PID, PIDGains
from src.controllers.smith_pid import SmithPID
from src.learning import ResidualNet
from src.model import PatientParams, SamplingConfig
from src.patients import TEST_SEED, generate_cohort
from src.simulation import Scenario, run_closed_loop

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
STYLE = {  # fixed colour per controller, plus line style and marker so print/CVD readers can tell them apart
    "pid": ("PID", "#257de0", "-", "o"),
    "smith": ("Smith-PID", "#f47230", "--", "s"),
    "mpc_linear": ("MPC, linear", "#00b894", "-.", "^"),
    "mpc_learned": ("MPC + learned residual", "#f2a600", ":", "D"),
}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": "#e6e6e6", "grid.linewidth": 0.6,
                     "lines.linewidth": 1.8, "legend.frameon": False, "pdf.fonttype": 42})


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight", metadata={"CreationDate": None})
    fig.savefig(ROOT / "results" / f"{name}.png", bbox_inches="tight", dpi=130)
    plt.close(fig)


def trajectories(cfg_all, sweep):
    tau, noise = 5.0, 0.002
    cfg = SamplingConfig(cfg_all["sampling"]["T"], tau)
    sc = dataclasses.replace(Scenario.from_config(cfg_all), noise_std=noise)
    p = generate_cohort(15, TEST_SEED)[0]
    nom = PatientParams(cfg_all["nominal_model"]["K"], cfg_all["nominal_model"]["rho"], p.V_B0)
    w = MPCWeights(**cfg_all["mpc"])

    def gains(name):
        g = sweep[(sweep.tau == tau) & (sweep.noise == noise) & (sweep.controller == name)].iloc[0]
        return PIDGains(g.Kp, g.Ki)

    net = ResidualNet.load(ROOT / "models" / "residual_net.npz")
    mk = lambda **kw: MPC(nom, cfg, p.V_B0, sc.u_max, sc.du_max, sc.y_ref, sc.y_max, noise, w, **kw)
    ctrls = {"pid": PID(gains("pid"), p.V_B0, cfg.T, sc.u_max, sc.du_max, sc.y_ref),
             "smith": SmithPID(nom, cfg, gains("smith"), p.V_B0, sc.u_max, sc.du_max, sc.y_ref),
             "mpc_linear": mk(), "mpc_learned": mk(residual=net)}
    fig, ax = plt.subplots(2, 1, figsize=(6.2, 4.6), sharex=True)
    for name, c in ctrls.items():
        r = run_closed_loop(p, c, sc, cfg, seed=0)
        lab, col, ls, _ = STYLE[name]
        ax[0].plot(r["t"], 100 * r["y_true"], color=col, ls=ls, label=lab)
        ax[1].plot(r["t"], r["u"], color=col, ls=ls)
    ax[0].axhline(0, color="#666666", lw=0.8)
    ax[0].axhline(100 * sc.y_max, color="#666666", lw=0.8, ls=(0, (1, 2)))
    ax[0].text(119, 100 * sc.y_max + 0.15, "overload limit", ha="right", color="#666666", fontsize=8)
    ax[0].set_ylabel("blood-volume change (% of $V_{B0}$)")
    ax[1].set_ylabel("infusion rate (mL/min)"); ax[1].set_xlabel("time (min)")
    ax[0].legend(fontsize=8, loc="lower right", ncol=2)
    save(fig, "trajectories")


def sweep_fig(sweep):
    learned = pd.read_csv(ROOT / "results" / "learned.csv").groupby(["tau", "noise"]).iae.mean()
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.7), sharey=True)
    for a, noise in zip(ax, (0.002, 0.006)):
        for key, col in (("pid", "pid"), ("smith", "smith"), ("mpc", "mpc_linear")):
            d = sweep[(sweep.noise == noise) & (sweep.controller == key)].sort_values("tau")
            lab, c, ls, m = STYLE[col]
            a.plot(d.tau, d.iae, color=c, ls=ls, marker=m, ms=6, label=lab)
        lab, c, ls, m = STYLE["mpc_learned"]
        a.plot([3, 5], [learned[(3.0, noise)], learned[(5.0, noise)]], color=c, ls=ls, marker=m, ms=6, label=lab)
        a.set_title(f"noise s.d. {100 * noise:.1f}% of $V_{{B0}}$", fontsize=9)
        a.set_xlabel("infusion delay $\\tau$ (min)"); a.set_xticks([1, 3, 5])
    ax[0].set_ylabel("mean IAE (min)"); ax[0].legend(fontsize=7.5)
    save(fig, "delay_sweep")


def tightening(cfg_all):
    cfg = SamplingConfig(cfg_all["sampling"]["T"], 3.0)
    nom = PatientParams(cfg_all["nominal_model"]["K"], cfg_all["nominal_model"]["rho"], 4200.0)
    n = 30
    t = cfg.T * np.arange(1, n + 1)
    fig, ax = plt.subplots(figsize=(5.0, 2.9))
    for eps, lab, c, ls in ((2.96e-3, "no learning", "#257de0", "-"), (1.03e-3, "learned residual", "#f47230", "--")):
        ax.plot(t, 100 * worst_case_tightening(nom, cfg, cfg.T * eps, n), color=c, ls=ls, label=lab)
    ax.axhline(1.0, color="#666666", lw=0.8, ls=(0, (1, 2)))
    ax.text(15, 0.72, "overload limit $y_{max}$", ha="right", color="#666666", fontsize=8)
    ax.set_xlabel("prediction horizon (min)"); ax.set_ylabel("worst-case margin $\\delta_i$ (% of $V_{B0}$)")
    ax.legend(fontsize=8)
    save(fig, "overload_margin")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    cfg_all = yaml.safe_load(open(ROOT / "configs" / "nonlinear.yaml"))
    sweep = pd.read_csv(ROOT / "results" / "sweep_nonlinear.csv")
    trajectories(cfg_all, sweep); sweep_fig(sweep); tightening(cfg_all)
    print("wrote", sorted(x.name for x in OUT.glob("*.pdf")))
