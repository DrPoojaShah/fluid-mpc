"""Additional robustness experiments (nonlinear plant). Parallel; one row per closed-loop run.

    python -m experiments.run_extra [--smoke] [--only meas fam2 delay_var offset nodelay]

Written to results_extra/<name>.csv. All evaluation uses the fresh cohort (seed 3003) and the PID /
Smith gains of configs/tuned_gains.yaml unless stated.
  meas       residual network trained from noisy MEASUREMENTS only (output-error identification, no true states)
  fam2       a second, differently shaped synthetic mismatch (stiffening shift + quadratic leak); PID re-tuned on
             training patients, network re-trained on the new plant; also the network of the first family applied
  delay_var  true delay not equal to the delay assumed: linear drift up / down during the bleed, and an unknown
             per-patient delay in {2, 2.5, 3, 3.5, 4} min; controllers assume 3 min (and MPC also 4 min)
  offset     overload setpoint offset chosen separately at 0.2% noise (rule fixed in advance, training patients)
  plain      control: a plant with NO synthetic mismatch (only the patient-to-nominal parameter mismatch); shows how
             much of the learned gain is not about the synthetic nonlinearity
  calib      no-ML alternative: MPC whose nominal (K, rho) is the best linear fit to the same training data
  nodelay    MPC with no delay model (assumes the command acts immediately)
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

from experiments.run_final import BASE, CFG, FRESH_SEED, GAINS, ROOT
from experiments.run_sweep import tune
from src.controllers.mpc import MPC, MPCWeights
from src.controllers.pid import PID, PIDGains
from src.controllers.smith_pid import SmithPID
from src.learning import (_random_episode, ResidualNet, fit_residual_net, fit_residual_net_from_outputs, make_dataset,
                          make_output_dataset)
from src.metrics import compute_metrics
from src.model import discretize_zoh, BoundResidual, PatientParams, PlantResidual, SamplingConfig
from src.patients import TRAIN_SEED, generate_cohort
from src.simulation import run_closed_loop

OUT = ROOT / "results_extra"
FAM2 = PlantResidual(shift_super=5.0, leak_quad=0.35)
DEFAULT_NET = str(ROOT / "models" / "residual_net.npz")
RAMPS = {"ramp_up": (5.0, 25.0, 4.5), "ramp_down": (5.0, 25.0, 1.5)}
UNCERTAIN_TAUS = [2.0, 2.5, 3.0, 3.5, 4.0]
NOM = (CFG["nominal_model"]["K"], CFG["nominal_model"]["rho"])
T = CFG["sampling"]["T"]


def run_one(job: dict) -> dict:
    p = generate_cohort(job["patient"] + 1, job["cohort_seed"])[-1]
    tau, noise, name = job["tau"], job["noise"], job["controller"]
    tau_ctrl = job.get("tau_ctrl", tau)
    cfg_true, cfg_ctrl = SamplingConfig(T, tau), SamplingConfig(T, tau_ctrl)
    residual = {"fam2": FAM2, "none": None}.get(job.get("family"), BASE.residual)
    sc = dataclasses.replace(BASE, noise_std=noise, residual=residual,
                             delay_ramp=RAMPS.get(job.get("scenario", "")))
    nn = job.get("nom", NOM)
    nom = PatientParams(nn[0], nn[1], p.V_B0)
    ref = job.get("offset", 0.0)
    w = MPCWeights(**CFG["mpc"])
    g = GAINS[f"tau{int(job.get('gain_tau', tau))}_noise{noise}"]
    mk = lambda **kw: MPC(nom, cfg_ctrl, p.V_B0, sc.u_max, sc.du_max, ref, sc.y_max, noise, w, **kw)
    if name == "pid":
        c = PID(PIDGains(job.get("pid_gain", g["pid"]), 0.0), p.V_B0, T, sc.u_max, sc.du_max, ref)
    elif name == "smith":
        c = SmithPID(nom, cfg_ctrl, PIDGains(g["smith"], 0.0), p.V_B0, sc.u_max, sc.du_max, ref)
    elif name == "mpc":
        c = mk()
    elif name == "mpc_known":
        c = mk(residual=BoundResidual(residual, nom))   # not used when the plant has no synthetic residual
    elif name == "mpc_learned":
        c = mk(residual=ResidualNet.load(job.get("net", DEFAULT_NET)))
    else:
        raise ValueError(name)
    r = run_closed_loop(p, c, sc, cfg_true, seed=job["patient"])
    m = compute_metrics(r, 0.0, T, sc.u_max, sc.du_max, y_max=sc.y_max)
    return {**job, "solver_fails": getattr(c, "n_fail", 0), **m}


def execute(name: str, jobs: list[dict], procs: int) -> pd.DataFrame:
    t0, rows = time.time(), []
    with Pool(procs) as pool:
        for i, row in enumerate(pool.imap_unordered(run_one, jobs, chunksize=2), 1):
            rows.append(row)
            if i % 100 == 0 or i == len(jobs):
                print(f"[{name}] {i}/{len(jobs)} runs, {(time.time() - t0) / 60:.1f} min", flush=True)
    df = pd.DataFrame(rows).sort_values(["label", "scenario", "tau", "noise", "controller", "patient"]
                                        if "scenario" in rows[0] else ["label", "tau", "noise", "controller", "patient"])
    df.to_csv(OUT / f"{name}.csv", index=False)
    return df


def jobs_for(patients, controllers, taus, noises, label, cohort=FRESH_SEED, **extra):
    return [dict(patient=i, controller=c, tau=t, noise=s, cohort_seed=cohort, label=label, **extra)
            for t in taus for s in noises for c in controllers for i in range(patients)]


# ------------------------------------------------------------------ experiments
def exp_meas(n, procs, smoke):
    pts = generate_cohort(48, TRAIN_SEED)
    cfg3 = SamplingConfig(T, 3.0)
    Y, U, V, ids = make_output_dataset(pts, NOM, cfg3, BASE.residual, 3, 11)
    best = None
    for s in range(1 if smoke else 3):
        net, hist = fit_residual_net_from_outputs(Y, U, V, ids >= 40, NOM, cfg3, hidden=32,
                                                  epochs=5 if smoke else 600, lr=1e-2, seed=s)
        print(f"[meas] seed {s}: validation output error {min(hist):.3f}", flush=True)
        if best is None or min(hist) < best[0]:
            best = (min(hist), net, s)
    path = str(OUT / "nets" / "residual_from_measurements.npz")
    best[1].save(path)
    print(f"[meas] selected seed {best[2]} by validation output error", flush=True)
    execute("meas", jobs_for(n(50), ["mpc_learned"], [3.0, 5.0], [0.002, 0.006], "learned_from_measurements", net=path), procs)


def _family(name, residual, family_key, n, procs, smoke):
    """Re-tune PID and re-train the network on a plant with a different synthetic mismatch; evaluate on fresh patients."""
    sc2 = dataclasses.replace(BASE, residual=residual)
    train = generate_cohort(2 if smoke else 10, TRAIN_SEED)
    gains = {}
    for tau in (3.0, 5.0):
        for noise in (0.002, 0.006):
            cfg, sc = SamplingConfig(T, tau), dataclasses.replace(sc2, noise_std=noise)
            maker = lambda gg: (lambda p: PID(gg, p.V_B0, T, sc.u_max, sc.du_max, sc.y_ref))
            gains[(tau, noise)] = tune(maker, train, sc, cfg)[0]
            print(f"[{name}] tuned PID gain tau={tau} noise={noise}: {gains[(tau, noise)]}", flush=True)
    pts = generate_cohort(48, TRAIN_SEED)
    X, G, pid_ = make_dataset(pts, NOM, SamplingConfig(T, 3.0), residual, 3, 11)
    net, _ = fit_residual_net(X, G, pid_ >= 40, hidden=32, epochs=5 if smoke else 300, seed=0)
    path = str(OUT / "nets" / f"residual_{name}.npz")
    net.save(path)
    jobs = []
    for (tau, noise), kp in gains.items():
        rows = [("pid", "PID retuned", dict(pid_gain=kp)), ("mpc", "MPC", {})]
        if residual is not None:
            rows.append(("mpc_known", "known form", {}))
        rows += [("mpc_learned", "learned on this plant", dict(net=path)),
                 ("mpc_learned", "learned on first family", dict(net=DEFAULT_NET))]
        for c, label, extra in rows:
            jobs += jobs_for(n(50), [c], [tau], [noise], label, family=family_key, **extra)
    execute(name, jobs, procs)


def exp_fam2(n, procs, smoke):
    _family("fam2", FAM2, "fam2", n, procs, smoke)


def exp_plain(n, procs, smoke):
    _family("plain", None, "none", n, procs, smoke)


def exp_calib(n, procs, smoke):
    """No-ML alternative: the best-fitting LINEAR model (K, rho) on the same training data the network uses."""
    from scipy.optimize import minimize
    pts = generate_cohort(48, TRAIN_SEED)
    rng = np.random.default_rng(11)
    cfg3 = SamplingConfig(T, 3.0)
    Xn, Xn1, W = [], [], []
    for p in pts:
        for _ in range(3):
            X, U, V, Xnext = _random_episode(rng, p, cfg3, BASE.residual, 150.0, 120.0)
            Xn.append(X / p.V_B0); Xn1.append(Xnext / p.V_B0); W.append((U - V) / p.V_B0)
    Xn, Xn1, W = np.vstack(Xn), np.vstack(Xn1), np.concatenate(W)

    def loss(th):
        K, rho = np.exp(th[0]), th[1]
        if rho <= -0.9:
            return 1e9
        A, B = discretize_zoh(PatientParams(K, rho, 1.0), T)
        return float(np.mean((Xn1 - (Xn @ A.T + W[:, None] * B.ravel()[None, :])) ** 2))
    sol = minimize(loss, [np.log(NOM[0]), NOM[1]], method="Nelder-Mead")
    fit = (float(np.exp(sol.x[0])), float(sol.x[1]))
    print(f"[calib] fitted nominal K={fit[0]:.4f} rho={fit[1]:.3f} (default {NOM}); one-step mse {sol.fun:.3e} vs {loss([np.log(NOM[0]), NOM[1]]):.3e}", flush=True)
    execute("calib", jobs_for(n(50), ["mpc"], [3.0, 5.0], [0.002, 0.006], "MPC with fitted linear nominal", nom=fit), procs)


def exp_delay_var(n, procs, smoke):
    jobs = []
    variants = [("pid", 3.0, "PID"), ("smith", 3.0, "Smith-PID"), ("mpc", 3.0, "MPC assumes 3"),
                ("mpc_learned", 3.0, "learned assumes 3"), ("mpc", 4.0, "MPC assumes 4"),
                ("mpc_learned", 4.0, "learned assumes 4")]
    for scen in ("ramp_up", "ramp_down", "uncertain"):
        for c, tc, label in variants:
            for i in range(n(50)):
                tau = UNCERTAIN_TAUS[i % 5] if scen == "uncertain" else 3.0
                jobs.append(dict(patient=i, controller=c, tau=tau, noise=0.002, cohort_seed=FRESH_SEED, label=label,
                                 tau_ctrl=tc, gain_tau=3, scenario=scen))
    execute("delay_var", jobs, procs)


OFFSETS = [0.0, -0.002, -0.004, -0.006, -0.008]


def exp_offset(n, procs, smoke):
    ctrls = ["pid", "mpc", "mpc_learned"]
    tune_jobs = [j for o in OFFSETS for j in jobs_for(n(30), ctrls, [3.0, 5.0], [0.002], "tuning", cohort=TRAIN_SEED, offset=o)]
    tune = execute("offset_tuning", tune_jobs, procs)
    chosen = {}
    for c in ctrls:
        rate = tune[tune.controller == c].assign(v=lambda d: d.y_excess > 1e-9).groupby("offset").v.mean()
        ok = [o for o in OFFSETS if rate[o] <= 0.05]
        chosen[c] = max(ok) if ok else min(OFFSETS)
    print("[offset] selected offsets at 0.2% noise (training patients):", chosen, flush=True)
    execute("offset", [j for c in ctrls for j in jobs_for(n(100), [c], [3.0, 5.0], [0.002], "evaluation", offset=chosen[c])], procs)


def exp_nodelay(n, procs, smoke):
    execute("nodelay", jobs_for(n(50), ["mpc"], [3.0, 5.0], [0.002, 0.006], "MPC without delay model", tau_ctrl=0.0), procs)


EXPS = {"meas": exp_meas, "fam2": exp_fam2, "plain": exp_plain, "calib": exp_calib, "delay_var": exp_delay_var, "offset": exp_offset, "nodelay": exp_nodelay}

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--procs", type=int, default=8)
    ap.add_argument("--only", nargs="*", default=list(EXPS))
    a = ap.parse_args()
    if a.smoke:
        OUT = ROOT / "results" / "smoke_extra"
    (OUT / "nets").mkdir(parents=True, exist_ok=True)
    n = (lambda k: 2) if a.smoke else (lambda k: k)
    for name in a.only:
        EXPS[name](n, a.procs, a.smoke)
    print("ALL DONE", flush=True)
