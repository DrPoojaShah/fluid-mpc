"""Tables for the extra experiments, with paired bootstrap CIs.

    python -m experiments.summarize_extra [extra_dir] [final_dir]   (defaults: results_extra results_final)
Writes <extra_dir>/SUMMARY.md and prints it. References for pairing (same patients, same noise seeds) come from
<final_dir>/confirm.csv and safety.csv.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd

from experiments.summarize_final import improvement, over, table


def main(extra: Path, final: Path):
    rd = lambda d, n: pd.read_csv(d / f"{n}.csv")
    conf, safe = rd(final, "confirm"), rd(final, "safety")
    ex = {n: rd(extra, n) for n in ["meas", "fam2", "plain", "calib", "delay_var", "offset", "nodelay"] if (extra / f"{n}.csv").exists()}
    by = lambda d: d.set_index("patient").iae
    ref = lambda c, tau, nz, n: by(conf[(conf.controller == c) & (conf.tau == tau) & (conf.noise == nz) & (conf.patient < n)])
    md = ["# Extra experiments", "", "Positive percentages mean lower IAE (better). Intervals are paired bootstrap 95% CIs.", ""]

    if "meas" in ex:
        md += ["## A. Network trained from noisy measurements only (50 fresh patients)", ""]
        rows = []
        for (tau, nz), g in ex["meas"].groupby(["tau", "noise"]):
            n = g.patient.nunique(); m = by(g)
            rows.append([f"{tau:g}", f"{100 * nz:g}%", f"{ref('mpc', tau, nz, n).mean():.3f}", f"{ref('mpc_learned', tau, nz, n).mean():.3f}", f"{g.iae.mean():.3f}", over(g),
                         improvement(m, ref("mpc", tau, nz, n)), improvement(m, ref("mpc_learned", tau, nz, n)), improvement(m, ref("pid", tau, nz, n))])
        md += [table(["delay", "noise", "MPC", "learned (true states)", "learned (measurements only)", "over limit", "meas-only vs MPC", "meas-only vs true-state net", "meas-only vs PID"], rows), ""]

    for key, title in (("fam2", "B. Second mismatch family (stiffening shift + quadratic leak)"), ("plain", "B'. Control: no synthetic mismatch (parameter mismatch only)")):
        if key not in ex:
            continue
        md += [f"## {title}", ""]
        rows, comp = [], []
        for (tau, nz), g in ex[key].groupby(["tau", "noise"]):
            sub = {k: x for k, x in g.groupby("label")}
            for k, x in sub.items():
                rows.append([f"{tau:g}", f"{100 * nz:g}%", k, f"{x.iae.mean():.3f}", over(x), len(x)])
            base = by(sub["MPC"])
            for k in [k for k in sub if k not in ("MPC", "PID retuned")]:
                comp.append([f"{tau:g}", f"{100 * nz:g}%", f"{k} vs MPC", improvement(by(sub[k]), base)])
            comp.append([f"{tau:g}", f"{100 * nz:g}%", "MPC vs PID retuned", improvement(base, by(sub["PID retuned"]))])
        md += [table(["delay", "noise", "controller", "mean IAE", "over limit", "n"], rows), "", table(["delay", "noise", "comparison", "IAE reduction"], comp), ""]

    if "calib" in ex:
        md += ["## C. No-ML alternative: MPC with the best linear fit as nominal model (50 fresh patients)", ""]
        rows = []
        for (tau, nz), g in ex["calib"].groupby(["tau", "noise"]):
            n = g.patient.nunique(); m = by(g)
            rows.append([f"{tau:g}", f"{100 * nz:g}%", f"{ref('mpc', tau, nz, n).mean():.3f}", f"{g.iae.mean():.3f}", f"{ref('mpc_learned', tau, nz, n).mean():.3f}",
                         improvement(m, ref("mpc", tau, nz, n)), improvement(ref("mpc_learned", tau, nz, n), m), over(g)])
        md += [table(["delay", "noise", "MPC default nominal", "MPC fitted nominal", "learned", "fitted vs default", "learned vs fitted", "over limit (fitted)"], rows), ""]

    if "delay_var" in ex:
        md += ["## D. Uncertain or varying delay (noise 0.2%, 50 fresh patients; controllers assume 3 min unless stated)", ""]
        rows, comp = [], []
        for scen, g in ex["delay_var"].groupby("scenario"):
            sub = {k: x for k, x in g.groupby("label")}
            for k in ["PID", "Smith-PID", "MPC assumes 3", "learned assumes 3", "MPC assumes 4", "learned assumes 4"]:
                rows.append([scen, k, f"{sub[k].iae.mean():.3f}", over(sub[k])])
            for a, b in [("MPC assumes 3", "PID"), ("learned assumes 3", "PID"), ("MPC assumes 4", "MPC assumes 3"), ("learned assumes 4", "learned assumes 3")]:
                comp.append([scen, f"{a} vs {b}", improvement(by(sub[a]), by(sub[b]))])
        md += [table(["true delay", "controller", "mean IAE", "over limit"], rows), "", table(["true delay", "comparison", "IAE reduction"], comp), ""]

    if "offset" in ex:
        md += ["## E. Setpoint offset chosen separately at 0.2% noise (100 fresh patients)", ""]
        rows = []
        for (k, tau), g in ex["offset"].groupby(["controller", "tau"]):
            b = conf[(conf.controller == k) & (conf.tau == tau) & (conf.noise == 0.002)]
            rows.append([k, f"{tau:g}", f"{100 * g.offset.iloc[0]:+.1f}%", over(b), over(g), f"{b.iae.mean():.3f}", f"{g.iae.mean():.3f}", improvement(by(g), by(b))])
        md += [table(["controller", "delay", "offset at 0.2% noise", "over limit before", "over limit after", "IAE before", "IAE after", "IAE reduction"], rows), ""]

    if "nodelay" in ex:
        md += ["## F. MPC without a delay model (50 fresh patients)", ""]
        rows = []
        for (tau, nz), g in ex["nodelay"].groupby(["tau", "noise"]):
            n = g.patient.nunique()
            rows.append([f"{tau:g}", f"{100 * nz:g}%", f"{ref('pid', tau, nz, n).mean():.3f}", f"{ref('mpc', tau, nz, n).mean():.3f}", f"{g.iae.mean():.3f}", over(g), improvement(by(g), ref("mpc", tau, nz, n))])
        md += [table(["delay", "noise", "PID", "MPC with delay model", "MPC without", "over limit (without)", "without vs with"], rows), ""]

    fails = sum(int(d.solver_fails.sum()) for d in ex.values())
    md += [f"Solver failures across all runs of these experiments: {fails}", ""]
    text = "\n".join(md)
    (extra / "SUMMARY.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "results_extra"), Path(sys.argv[2] if len(sys.argv) > 2 else "results_final"))
