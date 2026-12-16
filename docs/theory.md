# Theory notes (working draft)

What is proved, what is only checked numerically, and what is open. Every statement marked **[checked]** has a
test in `tests/test_analysis.py` or a number from `experiments/run_theory_checks.py`.

## 0. Setting and assumptions

Volume-normalized units: `x = [dV_B, r_B] / V_B0`, infusion `u` and hemorrhage `v` in 1/min, sampling step `T`,
integer delay `d = tau/T >= 1`. Delay-augmented state `z = [x; p_1..p_d]`, where `p_1..p_d` are the infusion
commands still in transit (`p_d` is the newest command, `u_{k-1}`). The nominal model (population-typical `K`, `rho`) is

```
z_{k+1} = A z_k + B u_k + E_v v_k + E_w w_k ,      y_k = C z_k = dV_B,k / V_B0
```

- **A1 (plant).** The true plant is the nominal model plus an additive term `w_k in R^2` acting on `x`:
  `T g(x_k)` in the sampled model, so `w_k` contains both the unmodeled nonlinearity and the patient-to-nominal
  parameter error. `|w_k|_inf <= w_bar := T * eps` on a region `R` of state space, with
  `eps = sup_R ||g||_2` (no learning) or `eps = sup_R ||g - g_hat||_2` (learned residual in the prediction model).
- **A2 (hemorrhage).** `v_k >= 0` and `v_k <= v_bar`; it is unknown to the controller.
- **A3 (noise).** `|eta_k| <= eta_bar` (Gaussian noise is unbounded; numbers below use `3 sigma`, so those
  statements hold only while the noise stays inside that bound).
- **A4 (pump).** `0 <= u_k <= u_max`, `|u_k - u_{k-1}| <= du_max`.
- **A5 (region).** The closed-loop state stays in `R`, where `eps` was measured. This is assumed, not proved.

## 1. Positivity (Lemma 1) [checked]

For `K > 0`, the exact zero-order-hold model has `A >= 0` and `B >= 0` entrywise, hence `y_{k+i}` is nondecreasing
in every past and future infusion `u_j`.

*Proof.* The continuous matrix `[[-K, K],[0, 0]]` is Metzler, so `exp(A_c T) = e^{-KT} exp((A_c + K I) T) >= 0`.
`B_d = int_0^T exp(A_c s) B_c ds >= 0` because `B_c = [1, 1/(1+rho)]^T >= 0`. The delay shift register has entries
0 and 1. (Forward Euler is positive only if `K T <= 1`.) Tests check the four corners of the literature ranges. QED

## 2. Pump limits hold for any model error (Proposition 1)

The first move is clipped to `[max(0, u_prev - du_max), min(u_max, u_prev + du_max)]` after the QP (and a solver
failure falls back to holding `u_prev`, which is in that interval). Hence A4 holds at every step whatever the
model, noise or solver outcome. The implemented QP is also always feasible (hard input constraints are satisfied
by `u = u_prev`; the output constraint is soft), so "recursive feasibility" of the *implemented* problem is
trivial. **It carries no safety meaning for the overload limit**; see Section 3.

## 3. What overload avoidance can and cannot be guaranteed (Proposition 2) [checked]

Let `ramp_i = max(u_prev - i du_max, 0)`, the admissible sequence that decreases as fast as the rate limit allows.

**(a)** Every admissible `u` satisfies `u_i >= ramp_i` (induction: `u_i >= max(u_{i-1} - du_max, 0)`).
**(b)** By Lemma 1, `y_i(u) >= y_i(ramp)` for every `i`, for the same `v, w`. So the ramp-down is the
pointwise-smallest output any admissible input can produce, and `min_u max_i y_i` equals the ramp-down peak.
(Checked against a linear program on 25 random states.)
**(c)** `y` is nondecreasing in `w` and nonincreasing in `v`. Therefore the worst case for an *upper* bound is
`w = +w_bar` at every step and `v = 0`, and the largest effect on `y_i` is exactly

```
delta_i = w_bar * sum_{j=0}^{i-1} C A^j E_1 ,   E_1 = [1, 1, 0, ..., 0]^T            (exact, not conservative)
```

**Statement.** Given the committed pipeline and an estimate error bound `e_bar` on `y_0`, there is an admissible input
guaranteeing `y_i <= y_max` for `i = 1..H` against all admissible disturbances **if and only if**
`y_i(ramp) + delta_i + e_bar <= y_max` for `i = 1..H`.

*Proof.* "If": apply the ramp-down (open loop). "Only if": for `w = +w_bar`, `v = 0`, every admissible input
produces `y_i >= y_i(ramp) + delta_i` by (a)-(c), whatever information the controller has. QED

**Corollary (no infinite-horizon deterministic guarantee).** The `r_B` mode is marginal, so `C A^j E_1` tends to a
positive constant and `delta_i` grows linearly in `i`. A persistent positive disturbance can push the volume over any
fixed `y_max` eventually. Overload avoidance can only be guaranteed over a finite horizon, or in probability.

**Numbers [checked]** (`tau = 3 min`, `y_max = 1%`, start from zero ramp-down peak, i.e. the best case):

| | `eps` (1/min) | `delta_10` | `delta_30` | guaranteed horizon |
|---|---|---|---|---|
| no learning, `g_hat = 0` | 2.96e-3 | 0.0148 | 0.0444 | 3.0 min (6 steps) |
| learned residual | 1.03e-3 | 0.0052 | 0.0155 | 9.5 min (19 steps) |

`eps` values are measured along closed-loop linear-MPC trajectories of 8 held-out virtual patients. The MPC's actual
margin (`3 sigma` of the state estimate, about 0.0042) is a probabilistic margin for noise only. This explains why
the overload limit is still exceeded at high noise: it is not a defect of the solver but a limit that no controller
can remove. Reducing `eps` by learning extends the guaranteed horizon (3.0 min to 9.5 min here), which is the one
place where the learned model has a provable safety role.

**Caveat.** For the learned case the statement needs the model *with* `g_hat` to stay order-preserving (A6: the map
`x -> A_x x + T g_hat(x)` has a nonnegative Jacobian on `R`). A learned MLP does not guarantee this. It is not enforced
or checked yet.

## 4. Tracking-error bound when no constraint is active (Theorem 3) [checked]

With `y_ref = 0`, the unconstrained receding-horizon problem (same cost, horizon `N`, terminal weight and
bleed-decay as the implementation) has the linear first move `u_0 = K_z z_0 + K_v v_hat`. With the steady-state Kalman
filter `[x_hat; v_hat]` (hemorrhage as a random walk), the closed loop is the LTI system

```
xi_{k+1} = A_cl xi_k + B_w w_k + B_v v_k + B_eta eta_k ,     e_k = y_k = C_e xi_k ,      xi = [z; Kalman prior]
```

(assembled in `src/analysis.py`; an exact match with a step-by-step simulation is a test).

**Theorem 3.** If `rho(A_cl) < 1` then for all `k`, under A1-A3 and zero initial error,

```
|e_k| <= g_w * w_bar + g_v * v_bar + g_eta * eta_bar ,       g_* = sum_{j>=0} |C_e A_cl^j B_*|   (the l_1 norm of the impulse response)
```

*Proof.* Standard: `e = h * input` and `|e_k| <= ||h||_1 ||input||_inf` per channel; `rho(A_cl) < 1` makes the sums
finite. QED

**Computed constants** (`T = 0.5`, `eta_bar = 3 sigma`, `v_bar = 0.01`/min, `rho(A_cl) = 0.9902` for every row):

| tau (min) | sigma | `g_w` | `g_v` | `g_eta` | bound, `eps = 2.96e-3` | bound, `eps = 1.03e-3` |
|---|---|---|---|---|---|---|
| 1 | 0.002 | 25.8 | 3.43 | 1.40 | 0.081 | 0.056 |
| 3 | 0.002 | 45.2 | 4.94 | 1.35 | 0.124 | 0.081 |
| 5 | 0.002 | 62.6 | 6.27 | 1.29 | 0.163 | 0.103 |
| 3 | 0.006 | 46.4 | 5.71 | 1.42 | 0.151 | 0.107 |
| 5 | 0.006 | 63.6 | 6.96 | 1.35 | 0.188 | 0.127 |

**How to read it.** The bound is valid but **loose** (5 to 19 percent of blood volume). It must cover a worst-case
alternating `v`, and a closed-loop mode at 0.990 makes the `l_1` gains large. Two comparisons with simulation:

- The same LTI loop, driven by the actual 10 min bleed with no noise or `w`, has a worst deficit of 2.6%, 4.1%, 5.5%
  at `tau = 1, 3, 5` min. The full constrained simulations on the nonlinear plant gave mean worst deficits of
  about 2.2% to 2.4%, 4.5%, 6.7% (noise 0.002). So the LTI model predicts the right size and the right growth with delay.
- The bound falls by about a third when `eps` falls from 2.96e-3 to 1.03e-3 (rows 1, 2, 3, 4), showing how a smaller
  model error `eps` enters. See the next section for why this is evidence, not a theorem, for the learned MPC.

## 5. What is not proved (do not claim)

1. **Theorem 3 does not cover the whole trajectory.** `u >= 0` is active after the bleed stops (the controller cannot
   withdraw fluid), so the unconstrained law is not the applied law there. The bound holds only for the regime
   where no constraint is active.
2. **Learned-residual MPC.** The controller with `g_hat` is nonlinear, so Theorem 3 does not apply. A bound of the
   same form with `eps = sup ||g - g_hat||` is a conjecture supported by the simulations, not a result. Proving it
   needs nonlinear ISS of the MPC (terminal ingredients for the learned model), which is open.
3. **No terminal set** is enforced and the terminal cost is a heuristic LQR cost-to-go, so no Lyapunov-based
   closed-loop stability or recursive-feasibility result is claimed for the hard-constrained MPC.
4. **Region assumption A5** (`eps` holds along the closed loop) is assumed. The measured `eps` is along sampled
   trajectories (`sup` over finitely many points), not a certified bound over `R`. Over wide random excitation the
   learned-model error reaches 8.8e-3 per min at extreme states.
5. **Noise.** Gaussian noise is unbounded; bounds use `3 sigma` and fail with small probability.
6. **Everything is for the synthetic residual** and the assumed scenario in `configs/`; none of it is a statement
   about patients.

## 6. Suggested claims for the paper

- Delay-augmented MPC with a Kalman hemorrhage estimator; pump limits are met by construction.
- Exact characterization of the best possible overload protection for this positive system (Proposition 2),
  including the proof that deterministic guarantees exist only over a finite horizon, and how the learned-model error
  `eps` sets that horizon.
- A computable `l_infinity` tracking-error bound for the unconstrained regime, validated against simulation, with its
  looseness stated.
- Empirical benefit of the learned residual, with `eps` bounded on held-out data and the limits above.
