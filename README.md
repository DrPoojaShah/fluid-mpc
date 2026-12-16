# fluid-mpc

ML-assisted model predictive control of intravenous fluid infusion for hemorrhage, with an infusion delay, in simulation.

**This is a simulation and mathematics study. It makes no clinical claims and uses no patient, animal or clinical data.** Everything runs on virtual patients.

Status: research code in progress. The write-up (preprint) and the theoretical analysis (recursive feasibility, tracking-error bound) are not finished.

## Problem

An automated pump infuses fluid to track a target blood volume after a hemorrhage. Patients differ, the volume measurement is noisy, the bleeding rate is unknown, and an infusion takes effect only after a delay. The controller must respect pump limits (level and rate of change) and avoid volume overload.

## Model

Plant: the lumped-parameter blood-volume model of Bighamian, Reisner and Hahn (2016), with their `alpha` renamed `rho`. Two things are added here and are **not** in that paper: an infusion delay `tau` and measurement noise.

```
d(dV_B)/dt = u(t - tau) - v(t) - K (dV_B - r_B)
d(r_B)/dt  = (u(t - tau) - v(t)) / (1 + rho)
y          = dV_B / V_B0 + noise
```

`u` is the infusion rate (control), `v` the hemorrhage rate (unknown disturbance), `K` the fluid-shift gain, `rho` the target volume ratio, `V_B0` the initial blood volume. Time is in minutes, volumes in mL. The sampled model (step `T`, integer delay `d = tau/T`) is `x_{k+1} = A x_k + B (u_{k-d} - v_k) + T g(x_k)`, where `g` is unmodeled dynamics. Exact zero-order-hold and forward-Euler discretizations are provided.

## What is implemented

| Component | File |
|---|---|
| Model, delay, discretizations, synthetic unmodeled dynamics | `src/model.py` |
| Virtual-patient sampler (seeded train / test cohorts) | `src/patients.py` |
| Closed-loop harness and scenarios | `src/simulation.py` |
| Metrics (computed on the true, noise-free output) | `src/metrics.py` |
| PID with pump limits and anti-windup | `src/controllers/pid.py` |
| Smith-predictor PID (delay-compensated classical baseline) | `src/controllers/smith_pid.py` |
| MPC with the delay inside the prediction model (CasADi + IPOPT) | `src/controllers/mpc.py` |
| Kalman filter / EKF with hemorrhage-rate estimation | `src/estimation.py` |
| Learned residual (small MLP) and data generation | `src/learning.py` |

The MPC minimizes output error and infusion-rate changes over a 15 min horizon, subject to pump level and rate limits and a soft volume-overload limit tightened by a noise margin. The predicted bleed rate is assumed to decay over the horizon (decay factor 0.6, chosen on the training cohort).

## Results so far

Mean integral of absolute error (IAE, lower is better) on 15 held-out virtual patients, nonlinear plant. All tuning (PID gains, MPC bleed-decay factor, network training) used the training cohort only. The residual-aware MPC and the oracle are run with the same noise seeds as the others.

| Delay | Noise | Tuned PID | Tuned Smith-PID | Linear MPC | MPC + learned residual | MPC + known residual form |
|---|---|---|---|---|---|---|
| 3 min | 0.002 | 0.733 | 0.791 | 0.668 | 0.613 | 0.581 |
| 3 min | 0.006 | 0.957 | 1.063 | 0.834 | 0.800 | 0.730 |
| 5 min | 0.002 | 1.071 | 1.150 | 0.896 | 0.787 | 0.758 |
| 5 min | 0.006 | 1.191 | 1.376 | 1.034 | 0.962 | 0.902 |

Findings, with their limits:

- At a short delay (1 min) on the linear plant, a tuned P-only PID matches or beats the MPC. The MPC's advantage appears as the delay grows to 3 to 5 min.
- The learned residual beat the linear MPC in all 60 held-out runs and recovered 35 to 81 percent of the gain available to a controller that knows the residual exactly. It also helped when the plant's residual was reshaped at test time without retraining (a mild change, saturation-like in both cases).
- Volume overload at high noise is **not** fixed by learning, and the MPC exceeds the 1 percent overload limit in many high-noise runs (by about 0.2 percent of blood volume). This is a known open issue.
- Learned-model error bound on held-out patients: largest error 1.0e-3 per min along closed-loop trajectories, 8.8e-3 per min over wide random excitation at extreme states. The theory must state which region it assumes.

## Assumptions and caveats (read before citing anything)

- **Parameter ranges** (`configs/patient_ranges.yaml`) were taken from Bighamian et al. (2016) and Parvinian et al. (2021) via an automated read of the published pages that dropped the equations. **They must be checked by hand against the PDFs.** They are ranges of reported fitted values, not population distributions; sampling uniformly inside them is a modelling choice.
- The hemorrhage scenario, noise level, pump limits, delay and the 1 percent overload limit are **assumed**, not taken from the literature.
- The unmodeled dynamics (saturating fluid shift, urine-like loss) are **synthetic** and chosen only to create structural model mismatch. They carry no physiological claim. How much learning helps depends on how close they are to reality.
- The residual is learned from simulator states (full state access). A real system would have to learn from estimated states.
- The MPC terminal cost is heuristic and no terminal set is enforced; the constraint tightening is probabilistic (Gaussian noise), not robust in the worst-case sense.
- Sweeps use 15 test patients and a few delay and noise settings; confidence intervals have not been computed yet.

## Setup

Python 3.10 or newer.

```bash
pip install -r requirements.txt
python3 -m pytest -q
```

## Reproducing the experiments

Run from the repository root. Seeds are fixed; outputs go to `results/` (not tracked).

```bash
# PID baseline on virtual patients, plot of the trajectories
python3 -m experiments.run_pid_baseline --n 30

# PID vs MPC on the held-out cohort (linear plant); stress scenario: --config stress.yaml
python3 -m experiments.run_compare --n 30 --cohort test

# Delay x noise sweep with PID, Smith-PID and MPC, linear and nonlinear plant
python3 -m experiments.run_sweep --config baseline.yaml --taus 1 3 5 --tag linear
python3 -m experiments.run_sweep --config nonlinear.yaml --taus 1 3 5 --tag nonlinear

# Headroom: MPC that knows the true residual (nonlinear plant)
python3 -m experiments.run_headroom

# Train the residual network and report its error bounds, then evaluate it in the MPC
python3 -m experiments.train_residual
python3 -m experiments.run_learned            # add --shift to reshape the plant residual at test time
```

The trained network used for the reported numbers is in `models/residual_net.npz`. The full MPC sweeps take several minutes each.

## Layout

```
configs/       patient ranges and scenario settings (baseline, stress, nonlinear)
src/           model, patients, simulation, metrics, estimation, learning, controllers/
experiments/   runnable scripts (see above)
models/        trained residual network
tests/         unit tests (24)
results/       generated figures and CSVs (not tracked)
```

## References

1. R. Bighamian, A. T. Reisner, J.-O. Hahn. A lumped-parameter subject-specific model of blood volume response to fluid infusion. *Front. Physiol.* 7 (2016) 390. https://doi.org/10.3389/fphys.2016.00390
2. B. Parvinian et al. Credibility assessment of a subject-specific mathematical model of blood volume kinetics for prediction of physiological response to hemorrhagic shock and fluid resuscitation. *Front. Physiol.* 12 (2021) 705222. https://doi.org/10.3389/fphys.2021.705222
3. D. Q. Mayne, J. B. Rawlings, C. V. Rao, P. O. M. Scokaert. Constrained model predictive control: Stability and optimality. *Automatica* 36(6) (2000) 789-814. https://doi.org/10.1016/S0005-1098(99)00214-9
4. L. Hewing, K. P. Wabersich, M. Menner, M. N. Zeilinger. Learning-based model predictive control: Toward safe learning in control. *Annu. Rev. Control Robot. Auton. Syst.* 3 (2020) 269-296. https://doi.org/10.1146/annurev-control-090419-075625

## License

Not yet chosen.
