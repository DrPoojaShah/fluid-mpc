"""Train the residual MLP on simulated virtual-patient data and bound its error.

    python -m experiments.train_residual
Train: TRAIN_SEED cohort (first 40 patients train, last 8 validate; split by PATIENT).
Test:  TEST_SEED cohort, independent episodes. Also checks the operating region: the
states a closed-loop linear MPC actually visits (the distribution that matters for control).
epsilon is reported as max / 99.9th / 99th percentile of ||g - g_hat||_2 [1/min], never
as an average alone.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from src.controllers.mpc import MPC, MPCWeights
from src.learning import fit_residual_net, make_dataset
from src.model import PatientParams, SamplingConfig, discretize_zoh
from src.patients import TEST_SEED, TRAIN_SEED, generate_cohort
from src.simulation import Scenario, run_closed_loop

ROOT = Path(__file__).resolve().parents[1]


def err_report(name, net, X, G):
    E = np.linalg.norm(net.rate_n(X) - G, axis=1)
    print(f"{name:34s} n={len(X):6d} | rms(g)={np.sqrt(np.mean(np.sum(G**2,1))):.2e}  rmse={np.sqrt(np.mean(E**2)):.2e}  "
          f"p99={np.quantile(E,.99):.2e}  p99.9={np.quantile(E,.999):.2e}  max={E.max():.2e}  [1/min]")
    return E


def closed_loop_states(cfg_all, cfg, sc, nom, patients, w):
    """(x_n, target g) along closed-loop linear-MPC trajectories (noisy measurements, true states)."""
    Xs, Gs = [], []
    for i, p in enumerate(patients):
        nomp = PatientParams(nom["K"], nom["rho"], p.V_B0)
        c = MPC(nomp, cfg, p.V_B0, sc.u_max, sc.du_max, sc.y_ref, sc.y_max, sc.noise_std, w)
        r = run_closed_loop(p, c, sc, cfg, seed=100 + i)
        Ad, Bd = discretize_zoh(nomp, cfg.T)
        xn = np.stack([r["dV"], r["r"]], 1) / p.V_B0
        u_del = np.concatenate([np.zeros(cfg.d), r["u"][:len(r["u"]) - cfg.d]]) if cfg.d else r["u"]
        pred = xn[:-1] @ Ad.T + ((u_del[:-1] - r["v"][:-1]) / p.V_B0)[:, None] * Bd.ravel()[None, :]
        Xs.append(xn[:-1]); Gs.append((xn[1:] - pred) / cfg.T)
    return np.vstack(Xs), np.vstack(Gs)


def main():
    cfg_all = yaml.safe_load(open(ROOT / "configs" / "nonlinear.yaml"))
    cfg = SamplingConfig(T=cfg_all["sampling"]["T"], tau=3.0)
    sc = Scenario.from_config(cfg_all)
    nom = (cfg_all["nominal_model"]["K"], cfg_all["nominal_model"]["rho"])
    train_p = generate_cohort(48, TRAIN_SEED)
    X, G, pid = make_dataset(train_p, nom, cfg, sc.residual, episodes_per_patient=3, seed=11)
    val = pid >= 40
    print(f"train samples {int((~val).sum())}, val samples {int(val.sum())}")
    net, hist = fit_residual_net(X, G, val, hidden=32, epochs=300, seed=0)
    print(f"best val loss (scaled MSE) {min(hist):.4f} at epoch {int(np.argmin(hist))}")
    net.save(ROOT / "models" / "residual_net.npz")

    err_report("train (in-sample)", net, X[~val], G[~val])
    err_report("val (held-out train patients)", net, X[val], G[val])
    test_p = generate_cohort(15, TEST_SEED)
    Xt, Gt, _ = make_dataset(test_p, nom, cfg, sc.residual, 3, seed=22)
    E_test = err_report("TEST patients, random excitation", net, Xt, Gt)
    w = MPCWeights(**cfg_all["mpc"])
    Xc, Gc = closed_loop_states(cfg_all, cfg, sc, cfg_all["nominal_model"], test_p[:8], w)
    E_cl = err_report("TEST patients, closed-loop region", net, Xc, Gc)
    zero = np.sqrt(np.mean(np.sum(Gc ** 2, 1)))
    print(f"closed-loop region: error of g_hat=0 (linear MPC) is rms {zero:.2e}; "
          f"g_hat rmse is {np.sqrt(np.mean(E_cl**2))/zero*100:.0f}% of it")
    print(f"epsilon (sup-norm, test random excitation) = {E_test.max():.2e} 1/min = "
          f"{E_test.max()*cfg.T:.2e} of V_B0 per step")


if __name__ == "__main__":
    main()
