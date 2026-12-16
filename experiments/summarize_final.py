"""Summarize the output of run_final into tables with paired bootstrap confidence intervals.

    python -m experiments.summarize_final [results_dir]     (default: results_final)

Writes <results_dir>/SUMMARY.md and prints it.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

LABEL = {"pid": "PID", "smith": "Smith-PID", "mpc": "MPC", "mpc_learned": "MPC + learned", "mpc_known": "MPC + known form"}
ORDER = list(LABEL)


def improvement(new: pd.Series, ref: pd.Series) -> str:
    """Mean per-patient IAE reduction (%) of new vs ref, percentile bootstrap 95% CI, wins."""
    d = pd.concat([new, ref], axis=1, join="inner", keys=["new", "ref"])
    r = (100 * (1 - d.new / d.ref)).to_numpy()
    b = np.random.default_rng(0).choice(r, (20_000, len(r))).mean(1)
    lo, hi = np.percentile(b, [2.5, 97.5])
    return f"{r.mean():+.1f}% [{lo:+.1f}, {hi:+.1f}], better in {(r > 0).sum()}/{len(r)}"


def over(d: pd.DataFrame) -> str:
    return f"{100 * (d.y_excess > 1e-9).mean():.0f}%"


def table(header: list[str], rows: list[list]) -> str:
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(map(str, r)) + " |" for r in rows])


def main(folder: Path):
    read = lambda n: pd.read_csv(folder / f"{n}.csv")
    c, safe, delay, scen, seeds = (read(n) for n in ["confirm", "safety", "delay", "scenarios", "seeds"])
    by = lambda d: d.set_index("patient").iae
    md = ["# Final experiments", "", "Positive percentages mean lower IAE (better). Intervals are paired bootstrap 95% CIs.", ""]

    md += ["## 1. Fresh cohort", ""]
    rows, comp = [], []
    for (tau, nz), g in c.groupby(["tau", "noise"]):
        sub = {k: x for k, x in g.groupby("controller")}
        for k in ORDER:
            rows.append([f"{tau:g}", f"{100 * nz:g}%", LABEL[k], f"{sub[k].iae.mean():.3f}", over(sub[k]), len(sub[k])])
        for a, b in [("mpc", "pid"), ("mpc", "smith"), ("mpc_learned", "pid"), ("mpc_learned", "mpc")]:
            comp.append([f"{tau:g}", f"{100 * nz:g}%", f"{LABEL[a]} vs {LABEL[b]}", improvement(by(sub[a]), by(sub[b]))])
    md += [table(["delay (min)", "noise", "controller", "mean IAE", "over limit", "n"], rows), "",
           table(["delay (min)", "noise", "comparison", "IAE reduction"], comp), ""]

    md += ["## 2. Overload mitigation (setpoint offset selected on training patients)", ""]
    rows = []
    for (k, tau, nz), g in safe.groupby(["controller", "tau", "noise"]):
        base = c[(c.controller == k) & (c.tau == tau) & (c.noise == nz)]
        rows.append([LABEL[k], f"{tau:g}", f"{100 * nz:g}%", f"{100 * g.offset.iloc[0]:+.1f}%", over(base), over(g),
                     f"{base.iae.mean():.3f}", f"{g.iae.mean():.3f}"])
    md += [table(["controller", "delay", "noise", "offset", "over limit before", "over limit after", "IAE before", "IAE after"], rows), ""]

    md += ["## 3. Wrong delay (true delay 3 min, noise 0.2%)", ""]
    rows = [[LABEL[k], f"{tc:g}", f"{g.iae.mean():.3f}", over(g), len(g)] for (k, tc), g in delay.groupby(["controller", "tau_ctrl"])]
    md += [table(["controller", "delay assumed (min)", "mean IAE", "over limit", "n"], rows), ""]

    md += ["## 4. Other bleeding patterns (delay 3 min, noise 0.2%)", ""]
    rows, comp = [], []
    for s, g in scen.groupby("scenario"):
        sub = {k: x for k, x in g.groupby("controller")}
        for k in [k for k in ORDER if k in sub]:
            rows.append([s, LABEL[k], f"{sub[k].iae.mean():.3f}", over(sub[k]), len(sub[k])])
        for a, b in [("mpc", "pid"), ("mpc_learned", "pid"), ("mpc_learned", "mpc")]:
            comp.append([s, f"{LABEL[a]} vs {LABEL[b]}", improvement(by(sub[a]), by(sub[b]))])
    md += [table(["scenario", "controller", "mean IAE", "over limit", "n"], rows), "",
           table(["scenario", "comparison", "IAE reduction"], comp), ""]

    md += ["## 5. Retrained networks (delay 5 min, noise 0.2%)", ""]
    ref = by(c[(c.controller == "mpc") & (c.tau == 5) & (c.noise == 0.002)])
    rows = [[int(s), f"{g.iae.mean():.3f}", improvement(by(g), ref)] for s, g in seeds.groupby("net_seed")]
    md += [table(["training seed", "mean IAE", "reduction vs MPC without learning"], rows), ""]

    fails = sum(int(d.solver_fails.sum()) for d in [c, safe, delay, scen, seeds])
    md += [f"Solver failures across all evaluation runs: {fails}", ""]
    text = "\n".join(md)
    (folder / "SUMMARY.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "results_final"))
