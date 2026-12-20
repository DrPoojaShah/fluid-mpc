"""Figures for the manuscript.   python -m experiments.make_figures
Needs results_final/{confirm,delay}.csv (run_final). Output: paper/figures/*.pdf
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
from src.patients import generate_cohort
from src.simulation import Scenario, run_closed_loop

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "paper" / "figures"
FRESH_SEED = 3003
GAINS = yaml.safe_load(open(ROOT / "configs" / "tuned_gains.yaml"))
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


def trajectories(cfg_all):
    tau, noise = 5.0, 0.002
    cfg = SamplingConfig(cfg_all["sampling"]["T"], tau)
    sc = dataclasses.replace(Scenario.from_config(cfg_all), noise_std=noise)
    p = generate_cohort(1, FRESH_SEED)[0]
    nom = PatientParams(cfg_all["nominal_model"]["K"], cfg_all["nominal_model"]["rho"], p.V_B0)
    w = MPCWeights(**cfg_all["mpc"])

    def gains(name):
        return PIDGains(GAINS[f"tau{int(tau)}_noise{noise}"][name], 0.0)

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
    ax[0].set_ylabel("volume change (% of $V_{B0}$)")
    ax[1].set_ylabel("infusion rate (mL/min)"); ax[1].set_xlabel("time (min)")
    ax[0].legend(fontsize=8, loc="lower right", ncol=2)
    save(fig, "trajectories")


def _mean_ci(x):
    return x.mean(), 1.96 * x.std(ddof=1) / np.sqrt(len(x))


def sweep_fig():
    c = pd.read_csv(ROOT / "results_final" / "confirm.csv")
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.8), sharey=True)
    for a, noise in zip(ax, (0.002, 0.006)):
        for key, col in (("pid", "pid"), ("smith", "smith"), ("mpc", "mpc_linear"), ("mpc_learned", "mpc_learned")):
            lab, colr, ls, m = STYLE[col]
            st = [_mean_ci(c[(c.noise == noise) & (c.controller == key) & (c.tau == t)].iae) for t in (1.0, 3.0, 5.0)]
            a.errorbar([1, 3, 5], [x[0] for x in st], yerr=[x[1] for x in st], color=colr, ls=ls, marker=m, ms=5,
                       capsize=2, label=lab)
        a.set_title(f"noise s.d. {100 * noise:.1f}% of $V_{{B0}}$", fontsize=9)
        a.set_xlabel("infusion delay $\\tau$ (min)"); a.set_xticks([1, 3, 5])
    ax[0].set_ylabel("mean IAE (min)"); ax[0].legend(fontsize=7.5)
    save(fig, "delay_sweep")


def mismatch_fig():
    d = pd.read_csv(ROOT / "results_final" / "delay.csv")
    fig, ax = plt.subplots(1, 2, figsize=(6.6, 3.2), gridspec_kw={"wspace": 0.35})
    for key, col in (("smith", "smith"), ("mpc", "mpc_linear"), ("mpc_learned", "mpc_learned")):
        lab, colr, ls, m = STYLE[col]
        g = d[d.controller == key].groupby("tau_ctrl")
        ax[0].plot(g.iae.mean().index, g.iae.mean(), color=colr, ls=ls, marker=m, ms=5, label=lab)
        ax[1].plot(g.y_excess.apply(lambda x: 100 * (x > 1e-9).mean()).index,
                   g.y_excess.apply(lambda x: 100 * (x > 1e-9).mean()), color=colr, ls=ls, marker=m, ms=5)
    ax[0].axhline(d[d.controller == "pid"].iae.mean(), color=STYLE["pid"][1], lw=1.4, label="PID (tuned at 3 min)")
    ax[0].set_ylabel("mean IAE (min)"); ax[0].set_ylim(0, 1.8)
    fig.legend(*ax[0].get_legend_handles_labels(), fontsize=7.5, loc="upper center", ncol=4, bbox_to_anchor=(0.5, 1.02))
    ax[1].set_ylabel("patients over the limit (%)")
    for a in ax:
        a.axvline(3, color="#666666", lw=0.8, ls=(0, (1, 2)))
        a.set_xlabel("delay assumed by the controller (min)"); a.set_xticks([1, 2, 3, 4, 5])
    save(fig, "delay_mismatch")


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
    trajectories(cfg_all); sweep_fig(); mismatch_fig(); tightening(cfg_all)
    print("wrote", sorted(x.name for x in OUT.glob("*.pdf")))
