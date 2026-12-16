"""Numbers quoted in docs/theory.md.   python -m experiments.run_theory_checks"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import yaml

from experiments.train_residual import closed_loop_states
from src.analysis import (closed_loop_system, is_positive_model, linf_gains, ramp_down,
                          worst_case_tightening)
from src.controllers.mpc import MPCWeights
from src.learning import ResidualNet
from src.model import PatientParams, SamplingConfig
from src.patients import TEST_SEED, generate_cohort
from src.simulation import Scenario

ROOT = Path(__file__).resolve().parents[1]


def main():
    cfg_all = yaml.safe_load(open(ROOT / "configs" / "nonlinear.yaml"))
    T = cfg_all["sampling"]["T"]
    nom = PatientParams(cfg_all["nominal_model"]["K"], cfg_all["nominal_model"]["rho"], 4200.0)
    w = MPCWeights(**cfg_all["mpc"])
    sc = Scenario.from_config(cfg_all)

    print("== Lemma 1: positivity of the sampled model at the literature-range corners")
    ok = all(is_positive_model(PatientParams(K, r, 4000.0), SamplingConfig(T, tau))
             for K in (0.028, 0.27) for r in (2.35, 4.45) for tau in (1.0, 3.0, 5.0))
    print("   all corners positive:", ok, "(Euler would need K*T <= 1:", 0.27 * T, ")")

    print("\n== epsilon on the closed-loop operating region (8 held-out patients, tau=3)")
    cfg3 = SamplingConfig(T, 3.0)
    test = generate_cohort(15, TEST_SEED)
    Xc, Gc = closed_loop_states(cfg_all, cfg3, sc, cfg_all["nominal_model"], test[:8], w)
    net = ResidualNet.load(ROOT / "models" / "residual_net.npz")
    eps0 = np.linalg.norm(Gc, axis=1).max()                     # sup ||g||        (g_hat = 0)
    eps1 = np.linalg.norm(net.rate_n(Xc) - Gc, axis=1).max()     # sup ||g - g_hat|| (learned)
    print(f"   sup||g||        = {eps0:.2e} 1/min   (linear MPC: g_hat = 0)")
    print(f"   sup||g - g_hat|| = {eps1:.2e} 1/min   (learned residual)")

    # bounds on the exogenous signals (normalized, per minute for v)
    vbar = sc.hem_fraction / sc.hem_duration_min          # 0.01 /min, the scenario's bleed rate
    print(f"\n== Theorem 3: l_inf tracking-error bound, constraints inactive (v_bar={vbar:.3f}/min)")
    print("   tau  noise  rho(A_cl)   g_w     g_v     g_eta |  bound(eps0)  bound(eps1)  (e = dV/V_B0)")
    for tau in (1.0, 3.0, 5.0):
        for sig in (0.002, 0.006):
            cfg = SamplingConfig(T, tau)
            g = linf_gains(closed_loop_system(nom, cfg, w, sig))
            row = []
            for eps in (eps0, eps1):
                wbar = T * eps
                row.append(g["g_w"] * wbar + g["g_v"] * vbar + g["g_eta"] * 3 * sig)
            print(f"   {tau:3.0f}  {sig:.3f}  {g['rho']:.4f}   {g['g_w']:6.2f}  {g['g_v']:6.3f}  {g['g_eta']:6.2f} |"
                  f"   {row[0]:.4f}       {row[1]:.4f}")

    print("\n== Proposition 2: worst-case tightening delta_i (y_max margin consumed by |w| <= T*eps)")
    for name, eps in (("eps0", eps0), ("eps1", eps1)):
        d = worst_case_tightening(nom, cfg3, T * eps, 60)
        M = int(np.argmax(d > sc.y_max)) if (d > sc.y_max).any() else None
        print(f"   {name}: delta_10={d[9]:.4f} delta_30={d[29]:.4f} delta_60={d[59]:.4f}; "
              f"exceeds y_max={sc.y_max} at step {None if M is None else M + 1}"
              f" ({'' if M is None else f'{(M + 1) * T:.1f} min'})")
    print("   MPC margin actually used: 3*sigma_est ~ 0.0042 (probabilistic, noise only)")


if __name__ == "__main__":
    main()
