# Extra experiments

Positive percentages mean lower IAE (better). Intervals are paired bootstrap 95% CIs.

## A. Network trained from noisy measurements only (50 fresh patients)

| delay | noise | MPC | learned (true states) | learned (measurements only) | over limit | meas-only vs MPC | meas-only vs true-state net | meas-only vs PID |
|---|---|---|---|---|---|---|---|---|
| 3 | 0.2% | 0.663 | 0.611 | 0.631 | 0% | +4.9% [+4.5, +5.3], better in 50/50 | -3.4% [-3.4, -3.3], better in 0/50 | +12.6% [+12.0, +13.2], better in 50/50 |
| 3 | 0.6% | 0.828 | 0.804 | 0.818 | 68% | +1.3% [+0.4, +2.1], better in 38/50 | -1.8% [-1.9, -1.7], better in 0/50 | +13.9% [+12.4, +15.4], better in 50/50 |
| 5 | 0.2% | 0.892 | 0.784 | 0.813 | 0% | +9.0% [+8.4, +9.6], better in 50/50 | -3.6% [-3.7, -3.6], better in 0/50 | +23.5% [+22.7, +24.4], better in 50/50 |
| 5 | 0.6% | 1.030 | 0.966 | 0.988 | 66% | +4.3% [+3.2, +5.3], better in 41/50 | -2.2% [-2.4, -2.1], better in 0/50 | +16.1% [+14.6, +17.6], better in 50/50 |

## B. Second mismatch family (stiffening shift + quadratic leak)

| delay | noise | controller | mean IAE | over limit | n |
|---|---|---|---|---|---|
| 3 | 0.2% | MPC | 0.514 | 2% | 50 |
| 3 | 0.2% | PID retuned | 0.558 | 0% | 50 |
| 3 | 0.2% | known form | 0.522 | 4% | 50 |
| 3 | 0.2% | learned on first family | 0.492 | 0% | 50 |
| 3 | 0.2% | learned on this plant | 0.487 | 12% | 50 |
| 3 | 0.6% | MPC | 0.647 | 44% | 50 |
| 3 | 0.6% | PID retuned | 0.752 | 10% | 50 |
| 3 | 0.6% | known form | 0.655 | 44% | 50 |
| 3 | 0.6% | learned on first family | 0.654 | 36% | 50 |
| 3 | 0.6% | learned on this plant | 0.608 | 44% | 50 |
| 5 | 0.2% | MPC | 0.639 | 0% | 50 |
| 5 | 0.2% | PID retuned | 0.889 | 0% | 50 |
| 5 | 0.2% | known form | 0.653 | 2% | 50 |
| 5 | 0.2% | learned on first family | 0.601 | 0% | 50 |
| 5 | 0.2% | learned on this plant | 0.614 | 2% | 50 |
| 5 | 0.6% | MPC | 0.739 | 34% | 50 |
| 5 | 0.6% | PID retuned | 0.873 | 0% | 50 |
| 5 | 0.6% | known form | 0.753 | 40% | 50 |
| 5 | 0.6% | learned on first family | 0.721 | 26% | 50 |
| 5 | 0.6% | learned on this plant | 0.701 | 40% | 50 |

| delay | noise | comparison | IAE reduction |
|---|---|---|---|
| 3 | 0.2% | known form vs MPC | -1.4% [-1.6, -1.1], better in 1/50 |
| 3 | 0.2% | learned on first family vs MPC | +4.0% [+3.5, +4.5], better in 50/50 |
| 3 | 0.2% | learned on this plant vs MPC | +5.7% [+4.8, +6.5], better in 47/50 |
| 3 | 0.2% | MPC vs PID retuned | +8.5% [+6.5, +10.7], better in 44/50 |
| 3 | 0.6% | known form vs MPC | -1.2% [-1.3, -1.0], better in 1/50 |
| 3 | 0.6% | learned on first family vs MPC | -1.1% [-1.7, -0.5], better in 17/50 |
| 3 | 0.6% | learned on this plant vs MPC | +6.3% [+5.7, +6.9], better in 48/50 |
| 3 | 0.6% | MPC vs PID retuned | +14.2% [+12.8, +15.6], better in 50/50 |
| 5 | 0.2% | known form vs MPC | -1.9% [-2.3, -1.4], better in 11/50 |
| 5 | 0.2% | learned on first family vs MPC | +5.4% [+4.2, +6.6], better in 41/50 |
| 5 | 0.2% | learned on this plant vs MPC | +4.0% [+3.1, +4.9], better in 44/50 |
| 5 | 0.2% | MPC vs PID retuned | +28.0% [+23.9, +32.0], better in 50/50 |
| 5 | 0.6% | known form vs MPC | -1.7% [-2.0, -1.3], better in 3/50 |
| 5 | 0.6% | learned on first family vs MPC | +2.5% [+1.7, +3.2], better in 42/50 |
| 5 | 0.6% | learned on this plant vs MPC | +5.1% [+4.6, +5.6], better in 49/50 |
| 5 | 0.6% | MPC vs PID retuned | +16.1% [+11.9, +20.3], better in 40/50 |

## B'. Control: no synthetic mismatch (parameter mismatch only)

| delay | noise | controller | mean IAE | over limit | n |
|---|---|---|---|---|---|
| 3 | 0.2% | MPC | 0.532 | 2% | 50 |
| 3 | 0.2% | PID retuned | 0.578 | 0% | 50 |
| 3 | 0.2% | learned on first family | 0.507 | 0% | 50 |
| 3 | 0.2% | learned on this plant | 0.501 | 4% | 50 |
| 3 | 0.6% | MPC | 0.676 | 44% | 50 |
| 3 | 0.6% | PID retuned | 0.781 | 18% | 50 |
| 3 | 0.6% | learned on first family | 0.680 | 36% | 50 |
| 3 | 0.6% | learned on this plant | 0.628 | 46% | 50 |
| 5 | 0.2% | MPC | 0.665 | 0% | 50 |
| 5 | 0.2% | PID retuned | 0.901 | 0% | 50 |
| 5 | 0.2% | learned on first family | 0.621 | 0% | 50 |
| 5 | 0.2% | learned on this plant | 0.634 | 0% | 50 |
| 5 | 0.6% | MPC | 0.775 | 40% | 50 |
| 5 | 0.6% | PID retuned | 0.902 | 0% | 50 |
| 5 | 0.6% | learned on first family | 0.756 | 34% | 50 |
| 5 | 0.6% | learned on this plant | 0.730 | 38% | 50 |

| delay | noise | comparison | IAE reduction |
|---|---|---|---|
| 3 | 0.2% | learned on first family vs MPC | +4.4% [+3.9, +5.0], better in 50/50 |
| 3 | 0.2% | learned on this plant vs MPC | +6.1% [+5.2, +6.8], better in 46/50 |
| 3 | 0.2% | MPC vs PID retuned | +8.5% [+6.6, +10.5], better in 44/50 |
| 3 | 0.6% | learned on first family vs MPC | -0.7% [-1.4, -0.0], better in 19/50 |
| 3 | 0.6% | learned on this plant vs MPC | +7.3% [+6.5, +8.0], better in 48/50 |
| 3 | 0.6% | MPC vs PID retuned | +13.9% [+12.4, +15.3], better in 50/50 |
| 5 | 0.2% | learned on first family vs MPC | +6.0% [+4.8, +7.1], better in 45/50 |
| 5 | 0.2% | learned on this plant vs MPC | +4.2% [+3.2, +5.0], better in 43/50 |
| 5 | 0.2% | MPC vs PID retuned | +26.3% [+22.1, +30.5], better in 50/50 |
| 5 | 0.6% | learned on first family vs MPC | +2.6% [+1.6, +3.4], better in 42/50 |
| 5 | 0.6% | learned on this plant vs MPC | +5.5% [+4.8, +6.2], better in 48/50 |
| 5 | 0.6% | MPC vs PID retuned | +15.0% [+11.0, +19.1], better in 40/50 |

## C. No-ML alternative: MPC with the best linear fit as nominal model (50 fresh patients)

| delay | noise | MPC default nominal | MPC fitted nominal | learned | fitted vs default | learned vs fitted | over limit (fitted) |
|---|---|---|---|---|---|---|---|
| 3 | 0.2% | 0.663 | 0.595 | 0.611 | +10.5% [+10.0, +10.9], better in 50/50 | -2.7% [-2.9, -2.6], better in 0/50 | 0% |
| 3 | 0.6% | 0.828 | 0.793 | 0.804 | +4.3% [+3.6, +5.1], better in 46/50 | -1.4% [-1.6, -1.2], better in 2/50 | 62% |
| 5 | 0.2% | 0.892 | 0.772 | 0.784 | +13.5% [+13.1, +14.0], better in 50/50 | -1.6% [-1.8, -1.4], better in 0/50 | 0% |
| 5 | 0.6% | 1.030 | 0.956 | 0.966 | +7.3% [+6.5, +8.2], better in 50/50 | -1.0% [-1.5, -0.6], better in 16/50 | 50% |

## D. Uncertain or varying delay (noise 0.2%, 50 fresh patients; controllers assume 3 min unless stated)

| true delay | controller | mean IAE | over limit |
|---|---|---|---|
| ramp_down | PID | 0.618 | 0% |
| ramp_down | Smith-PID | 0.733 | 0% |
| ramp_down | MPC assumes 3 | 0.577 | 0% |
| ramp_down | learned assumes 3 | 0.527 | 0% |
| ramp_down | MPC assumes 4 | 0.644 | 0% |
| ramp_down | learned assumes 4 | 0.583 | 0% |
| ramp_up | PID | 0.888 | 98% |
| ramp_up | Smith-PID | 0.899 | 90% |
| ramp_up | MPC assumes 3 | 0.804 | 100% |
| ramp_up | learned assumes 3 | 0.745 | 94% |
| ramp_up | MPC assumes 4 | 0.699 | 0% |
| ramp_up | learned assumes 4 | 0.633 | 0% |
| uncertain | PID | 0.772 | 38% |
| uncertain | Smith-PID | 0.828 | 40% |
| uncertain | MPC assumes 3 | 0.719 | 40% |
| uncertain | learned assumes 3 | 0.670 | 38% |
| uncertain | MPC assumes 4 | 0.680 | 0% |
| uncertain | learned assumes 4 | 0.614 | 0% |

| true delay | comparison | IAE reduction |
|---|---|---|
| ramp_down | MPC assumes 3 vs PID | +6.5% [+5.9, +7.2], better in 50/50 |
| ramp_down | learned assumes 3 vs PID | +14.7% [+14.1, +15.4], better in 50/50 |
| ramp_down | MPC assumes 4 vs MPC assumes 3 | -11.7% [-12.2, -11.1], better in 0/50 |
| ramp_down | learned assumes 4 vs learned assumes 3 | -10.8% [-11.4, -10.2], better in 0/50 |
| ramp_up | MPC assumes 3 vs PID | +9.3% [+8.7, +9.8], better in 50/50 |
| ramp_up | learned assumes 3 vs PID | +16.0% [+15.4, +16.6], better in 50/50 |
| ramp_up | MPC assumes 4 vs MPC assumes 3 | +12.4% [+11.1, +13.7], better in 50/50 |
| ramp_up | learned assumes 4 vs learned assumes 3 | +14.5% [+13.5, +15.6], better in 50/50 |
| uncertain | MPC assumes 3 vs PID | +6.6% [+6.0, +7.3], better in 50/50 |
| uncertain | learned assumes 3 vs PID | +13.2% [+12.5, +14.0], better in 50/50 |
| uncertain | MPC assumes 4 vs MPC assumes 3 | +1.4% [-3.0, +5.8], better in 24/50 |
| uncertain | learned assumes 4 vs learned assumes 3 | +4.2% [-0.3, +8.8], better in 26/50 |

## E. Setpoint offset chosen separately at 0.2% noise (100 fresh patients)

| controller | delay | offset at 0.2% noise | over limit before | over limit after | IAE before | IAE after | IAE reduction |
|---|---|---|---|---|---|---|---|
| mpc | 3 | +0.0% | 5% | 5% | 0.656 | 0.656 | +0.0% [+0.0, +0.0], better in 0/100 |
| mpc | 5 | +0.0% | 0% | 0% | 0.885 | 0.885 | +0.0% [+0.0, +0.0], better in 0/100 |
| mpc_learned | 3 | +0.0% | 0% | 0% | 0.604 | 0.604 | +0.0% [+0.0, +0.0], better in 0/100 |
| mpc_learned | 5 | +0.0% | 0% | 0% | 0.777 | 0.777 | +0.0% [+0.0, +0.0], better in 0/100 |
| pid | 3 | +0.0% | 0% | 0% | 0.713 | 0.713 | +0.0% [+0.0, +0.0], better in 0/100 |
| pid | 5 | +0.0% | 0% | 0% | 1.054 | 1.054 | +0.0% [+0.0, +0.0], better in 0/100 |

## F. MPC without a delay model (50 fresh patients)

| delay | noise | PID | MPC with delay model | MPC without | over limit (without) | without vs with |
|---|---|---|---|---|---|---|
| 3 | 0.2% | 0.723 | 0.663 | 3.011 | 100% | -351.1% [-362.2, -340.2], better in 0/50 |
| 3 | 0.6% | 0.947 | 0.828 | 3.341 | 100% | -301.5% [-315.8, -287.6], better in 0/50 |
| 5 | 0.2% | 1.061 | 0.892 | 7.582 | 100% | -753.5% [-789.2, -718.1], better in 0/50 |
| 5 | 0.6% | 1.176 | 1.030 | 7.959 | 100% | -677.1% [-701.8, -652.2], better in 0/50 |

Solver failures across all runs of these experiments: 0
