"""Final experiment suite (nonlinear plant). Parallel; one row per closed-loop run.

    python -m experiments.run_final [--smoke]

Experiments, written to results_final/<name>.csv:
  confirm    fresh cohort (seed 3003, never used during development), 100 patients,
             tau in {1,3,5} x noise in {0.2%, 0.6%}; PID, Smith-PID, MPC, MPC+learned, MPC+known form
  safety     overload mitigation by lowering the controller setpoint. The offset is selected on TRAINING
             patients by a rule fixed in advance (smallest offset with <= 5% of runs over the limit at
             0.6% noise, tau 3 and 5 pooled), then evaluated once on the fresh cohort
  delay      true delay 3 min, controller told 1..5 min; 50 fresh patients
  scenarios  long bleed and double bleed, tau = 3 min; 50 fresh patients
  seeds      residual network retrained with 5 seeds; tau = 5 min; 50 fresh patients
PID / Smith gains are the ones tuned on training patients by run_sweep (configs/tuned_gains.yaml).
Metrics are always computed against the true target y_ref = 0.
"""
from __future__ import annotations

import argparse
import dataclasses
import os
import time
from multiprocessing import Pool
from pathlib import Path

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "VECLIB_MAXIMUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import numpy as np
import pandas as pd
import yaml

from src.controllers.mpc import MPC, MPCWeights
from src.controllers.pid import PID, PIDGains
from src.controllers.smith_pid import SmithPID
from src.learning import ResidualNet, fit_residual_net, make_dataset
from src.metrics import compute_metrics
from src.model import BoundResidual, PatientParams, SamplingConfig
from src.patients import TRAIN_SEED, generate_cohort
from src.simulation import Scenario, run_closed_loop

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_final"
FRESH_SEED = 3003
CFG = yaml.safe_load(open(ROOT / "configs" / "nonlinear.yaml"))
GAINS = yaml.safe_load(open(ROOT / "configs" / "tuned_gains.yaml"))
BASE = Scenario.from_config(CFG)
SCENARIOS = {
    "standard": {},
    "long_bleed": {"hem_fraction": 0.15, "hem_duration_min": 30.0, "horizon_min": 150.0},
    "double_bleed": {"hem2_start_min": 50.0, "hem2_fraction": 0.05, "hem2_duration_min": 5.0},
}


def run_one(job: dict) -> dict:
    p = generate_cohort(job["patient"] + 1, job["cohort_seed"])[-1]
    tau, noise, name = job["tau"], job["noise"], job["controller"]
    tau_ctrl = job.get("tau_ctrl", tau)
    T = CFG["sampling"]["T"]
    cfg_true, cfg_ctrl = SamplingConfig(T, tau), SamplingConfig(T, tau_ctrl)
    sc = dataclasses.replace(BASE, noise_std=noise, **SCENARIOS[job.get("scenario", "standard")])
    nom = PatientParams(CFG["nominal_model"]["K"], CFG["nominal_model"]["rho"], p.V_B0)
    ref = job.get("offset", 0.0)
    w = MPCWeights(**CFG["mpc"])
    g = GAINS[f"tau{int(tau)}_noise{noise}"]
    mk = lambda **kw: MPC(nom, cfg_ctrl, p.V_B0, sc.u_max, sc.du_max, ref, sc.y_max, noise, w, **kw)
    if name == "pid":
        c = PID(PIDGains(g["pid"], 0.0), p.V_B0, T, sc.u_max, sc.du_max, ref)
    elif name == "smith":
        c = SmithPID(nom, cfg_ctrl, PIDGains(g["smith"], 0.0), p.V_B0, sc.u_max, sc.du_max, ref)
    elif name == "mpc":
        c = mk()
    elif name == "mpc_known":
        c = mk(residual=BoundResidual(sc.residual, nom))
    elif name == "mpc_learned":
        c = mk(residual=ResidualNet.load(job.get("net", str(ROOT / "models" / "residual_net.npz"))))
    else:
        raise ValueError(name)
    r = run_closed_loop(p, c, sc, cfg_true, seed=job["patient"])
    m = compute_metrics(r, 0.0, T, sc.u_max, sc.du_max, y_max=sc.y_max)
    keep = {k: v for k, v in job.items() if k != "net"}
    return {**keep, "solver_fails": getattr(c, "n_fail", 0), **m}


def execute(name: str, jobs: list[dict], procs: int) -> pd.DataFrame:
    t0, rows = time.time(), []
    with Pool(procs) as pool:
        for i, row in enumerate(pool.imap_unordered(run_one, jobs, chunksize=2), 1):
            rows.append(row)
            if i % 200 == 0 or i == len(jobs):
                print(f"[{name}] {i}/{len(jobs)} runs, {(time.time() - t0) / 60:.1f} min", flush=True)
    df = pd.DataFrame(rows)
    keys = [k for k in ("cohort_seed", "scenario", "tau", "tau_ctrl", "noise", "offset", "net_seed", "controller", "patient") if k in df]
    df = df.sort_values(keys).reset_index(drop=True)
    df.to_csv(OUT / f"{name}.csv", index=False)
    return df


def grid(patients, controllers, taus, noises, cohort=FRESH_SEED, **extra):
    return [dict(patient=i, controller=c, tau=t, noise=s, cohort_seed=cohort, **extra)
            for t in taus for s in noises for c in controllers for i in range(patients)]


def main(smoke: bool, procs: int):
    global OUT
    if smoke:
        OUT = ROOT / "results" / "smoke"
    OUT.mkdir(parents=True, exist_ok=True)
    n = (lambda k: 2) if smoke else (lambda k: k)

    execute("confirm", grid(n(100), ["pid", "smith", "mpc", "mpc_learned", "mpc_known"], [1.0, 3.0, 5.0], [0.002, 0.006]), procs)

    ctrls = ["pid", "mpc", "mpc_learned"]
    offsets = [0.0, -0.002, -0.004, -0.006, -0.008]
    tune_jobs = [j for o in offsets for j in grid(n(30), ctrls, [3.0, 5.0], [0.006], cohort=TRAIN_SEED, offset=o)]
    tune = execute("safety_tuning", tune_jobs, procs)
    chosen = {}
    for c in ctrls:
        rate = tune[tune.controller == c].assign(v=lambda d: d.y_excess > 1e-9).groupby("offset").v.mean()
        ok = [o for o in offsets if rate[o] <= 0.05]
        chosen[c] = max(ok) if ok else min(offsets)
    print("selected setpoint offsets (training patients):", chosen, flush=True)
    safe_jobs = [j for c in ctrls for j in grid(n(100), [c], [3.0, 5.0], [0.002, 0.006], offset=chosen[c])]
    execute("safety", safe_jobs, procs)

    delay_jobs = [j for tc in [1.0, 2.0, 3.0, 4.0, 5.0]
                  for j in grid(n(50), ["smith", "mpc", "mpc_learned"], [3.0], [0.002], tau_ctrl=tc)]
    delay_jobs += grid(n(50), ["pid"], [3.0], [0.002], tau_ctrl=3.0)
    execute("delay", delay_jobs, procs)

    scen_jobs = [j for s in ("long_bleed", "double_bleed")
                 for j in grid(n(50), ["pid", "smith", "mpc", "mpc_learned"], [3.0], [0.002], scenario=s)]
    execute("scenarios", scen_jobs, procs)

    net_dir = OUT / "nets"
    net_dir.mkdir(exist_ok=True)
    nom = (CFG["nominal_model"]["K"], CFG["nominal_model"]["rho"])
    X, G, pid_ = make_dataset(generate_cohort(48, TRAIN_SEED), nom, SamplingConfig(CFG["sampling"]["T"], 3.0),
                              BASE.residual, episodes_per_patient=3, seed=11)
    seed_jobs = []
    for s in range(1 if smoke else 5):
        net, _ = fit_residual_net(X, G, pid_ >= 40, hidden=32, epochs=5 if smoke else 300, seed=s)
        path = str(net_dir / f"residual_seed{s}.npz")
        net.save(path)
        print(f"[seeds] trained network {s}", flush=True)
        seed_jobs += grid(n(50), ["mpc_learned"], [5.0], [0.002], net=path, net_seed=s)
    execute("seeds", seed_jobs, procs)
    print("ALL DONE", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--procs", type=int, default=8)
    a = ap.parse_args()
    main(a.smoke, a.procs)
