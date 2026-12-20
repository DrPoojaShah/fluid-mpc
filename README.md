# fluid-mpc

ML-assisted model predictive control of intravenous fluid infusion for hemorrhage, with an infusion delay, in simulation.

**This is a simulation and mathematics study. It makes no clinical claims and uses no patient, animal or clinical data.** Everything runs on virtual patients.

Status: experiments complete; a manuscript draft is in `paper/` (not yet peer reviewed). Theory notes are in `docs/theory.md`, the novelty check in `docs/novelty.md`, and the parameter check in `docs/parameter_check.md`.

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

## Results

Final experiments (`experiments/run_final.py`, outputs in `results_final/`, summary in `results_final/SUMMARY.md`), nonlinear plant, **100 fresh virtual patients** (cohort seed 3003) that were not used for any tuning. Mean integral of absolute error (IAE, lower is better), noise-free output against target 0:

| Delay | Noise | Tuned PID | Tuned Smith-PID | Linear MPC | MPC + learned residual | MPC + known residual form |
|---|---|---|---|---|---|---|
| 1 min | 0.2% | 0.378 | 0.459 | 0.427 | 0.416 | 0.395 |
| 1 min | 0.6% | 0.742 | 0.805 | 0.590 | 0.609 | 0.548 |
| 3 min | 0.2% | 0.713 | 0.779 | 0.656 | 0.604 | 0.570 |
| 3 min | 0.6% | 0.931 | 1.043 | 0.813 | 0.790 | 0.720 |
| 5 min | 0.2% | 1.054 | 1.129 | 0.885 | 0.777 | 0.747 |
| 5 min | 0.6% | 1.165 | 1.354 | 1.016 | 0.952 | 0.891 |

Findings, with their limits (confidence intervals and per-patient win counts are in `results_final/SUMMARY.md`):

- At delays of 3 and 5 min the linear MPC beats both re-tuned classical controllers on all 100 patients (mean IAE reduction vs PID 8 to 16 percent), and the learned residual reduces it further (3 to 12 percent vs linear MPC). The learned improvement was repeated for 5 network training seeds (11 to 15 percent at 5 min, low noise).
- At a delay of 1 min and low noise, the tuned PID is better than the MPC (by 12.5 percent). The learned network was trained at 3 min and is 3 percent worse than the linear MPC at 1 min and high noise.
- **Overload:** at high noise the MPC exceeds the 1 percent overload limit for 48 to 74 percent of patients (largest excess 0.81 percent of blood volume). Shifting the setpoint, with the offset chosen on training patients, reduces this to at most 2 percent, but costs accuracy at low noise and has no guarantee.
- **Delay mismatch** (true 3 min): assuming a shorter delay is harmful (overload for every patient at 1 or 2 min); assuming 4 or 5 min is mild.
- The ordering also held for a long bleed and a double bleed.

**Important qualification (`results_extra/SUMMARY.md`).** A linear MPC whose nominal $(K,\rho)$ is fitted to the same training data, with no neural network, reduces the IAE of the default linear MPC by 4-14% and is 1-3% better than the learned-residual MPC in all four delay/noise settings tested. The network also helps on a plant with no synthetic mismatch. Most of the "learning" gain is therefore nominal-parameter calibration, and a benefit of the nonlinear network beyond that is not demonstrated. An MPC without a delay model is far worse than PID (IAE 3-8 vs 0.7-1.2).

## Assumptions and caveats (read before citing anything)

- **Parameter ranges** (`configs/patient_ranges.yaml`) were checked against the source tables (`docs/parameter_check.md`). They are ranges of reported fitted values, not population distributions; the K range mixes human and sheep fits, and sampling uniformly inside them is a modelling choice.
- The hemorrhage scenario, noise level, pump limits, delay and the 1 percent overload limit are **assumed**, not taken from the literature.
- The unmodeled dynamics (saturating fluid shift, urine-like loss) are **synthetic** and chosen only to create structural model mismatch. They carry no physiological claim. How much learning helps depends on how close they are to reality.
- The residual is learned from simulator states (full state access). A real system would have to learn from estimated states.
- The MPC terminal cost is heuristic and no terminal set is enforced; the constraint tightening is probabilistic (Gaussian noise), not robust in the worst-case sense.
- The final results use one noise realization per patient and one hemorrhage scenario for the main comparison. Earlier design choices were made while looking at a 15-patient development cohort.
- No safety or stability guarantee holds for the constrained or learning-based MPC; see `docs/theory.md` and the paper for what is proved.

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

# Final experiments (about 2.5 hours on 8 processes), then the summary tables
python3 -m experiments.run_final              # --smoke for a 2-patient trial run
python3 -m experiments.summarize_final results_final

# Extra checks (about 2 hours): measurement-only training, second mismatch family, no-mismatch control,
# fitted linear nominal model, varying delay, offset at low noise, MPC without delay model
python3 -m experiments.run_extra              # --smoke for a trial run
python3 -m experiments.summarize_extra results_extra results_final

# Theory checks, paired statistics on the 15-patient development cohort, and the manuscript figures
python3 -m experiments.run_theory_checks
python3 -m experiments.paired_stats
python3 -m experiments.make_figures
```

The trained network used for the reported numbers is in `models/residual_net.npz`. The PID and Smith-PID gains used by `run_final` are in `configs/tuned_gains.yaml`.

## Layout

```
configs/       patient ranges, scenario settings, tuned PID gains
src/           model, patients, simulation, metrics, estimation, learning, controllers/
experiments/   runnable scripts (see above)
models/        trained residual network
tests/         unit tests (33)
docs/          theory notes, novelty check, parameter check
paper/         manuscript (LaTeX) and figures
results_final/ final experiment outputs and SUMMARY.md
results_extra/ extra experiment outputs and SUMMARY.md
results/       exploratory outputs (not tracked)
```

## References

1. R. Bighamian, A. T. Reisner, J.-O. Hahn. A lumped-parameter subject-specific model of blood volume response to fluid infusion. *Front. Physiol.* 7 (2016) 390. https://doi.org/10.3389/fphys.2016.00390
2. B. Parvinian et al. Credibility assessment of a subject-specific mathematical model of blood volume kinetics for prediction of physiological response to hemorrhagic shock and fluid resuscitation. *Front. Physiol.* 12 (2021) 705222. https://doi.org/10.3389/fphys.2021.705222
3. D. Q. Mayne, J. B. Rawlings, C. V. Rao, P. O. M. Scokaert. Constrained model predictive control: Stability and optimality. *Automatica* 36(6) (2000) 789-814. https://doi.org/10.1016/S0005-1098(99)00214-9
4. L. Hewing, K. P. Wabersich, M. Menner, M. N. Zeilinger. Learning-based model predictive control: Toward safe learning in control. *Annu. Rev. Control Robot. Auton. Syst.* 3 (2020) 269-296. https://doi.org/10.1146/annurev-control-090419-075625

## License

MIT License. See [LICENSE](LICENSE).
