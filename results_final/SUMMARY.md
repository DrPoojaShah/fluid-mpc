# Final experiments

Positive percentages mean lower IAE (better). Intervals are paired bootstrap 95% CIs.

## 1. Fresh cohort

| delay (min) | noise | controller | mean IAE | over limit | n |
|---|---|---|---|---|---|
| 1 | 0.2% | PID | 0.378 | 0% | 100 |
| 1 | 0.2% | Smith-PID | 0.459 | 0% | 100 |
| 1 | 0.2% | MPC | 0.427 | 3% | 100 |
| 1 | 0.2% | MPC + learned | 0.416 | 0% | 100 |
| 1 | 0.2% | MPC + known form | 0.395 | 0% | 100 |
| 1 | 0.6% | PID | 0.742 | 0% | 100 |
| 1 | 0.6% | Smith-PID | 0.805 | 0% | 100 |
| 1 | 0.6% | MPC | 0.590 | 65% | 100 |
| 1 | 0.6% | MPC + learned | 0.609 | 54% | 100 |
| 1 | 0.6% | MPC + known form | 0.548 | 51% | 100 |
| 3 | 0.2% | PID | 0.713 | 0% | 100 |
| 3 | 0.2% | Smith-PID | 0.779 | 16% | 100 |
| 3 | 0.2% | MPC | 0.656 | 5% | 100 |
| 3 | 0.2% | MPC + learned | 0.604 | 0% | 100 |
| 3 | 0.2% | MPC + known form | 0.570 | 0% | 100 |
| 3 | 0.6% | PID | 0.931 | 18% | 100 |
| 3 | 0.6% | Smith-PID | 1.043 | 0% | 100 |
| 3 | 0.6% | MPC | 0.813 | 74% | 100 |
| 3 | 0.6% | MPC + learned | 0.790 | 62% | 100 |
| 3 | 0.6% | MPC + known form | 0.720 | 56% | 100 |
| 5 | 0.2% | PID | 1.054 | 0% | 100 |
| 5 | 0.2% | Smith-PID | 1.129 | 42% | 100 |
| 5 | 0.2% | MPC | 0.885 | 0% | 100 |
| 5 | 0.2% | MPC + learned | 0.777 | 0% | 100 |
| 5 | 0.2% | MPC + known form | 0.747 | 0% | 100 |
| 5 | 0.6% | PID | 1.165 | 0% | 100 |
| 5 | 0.6% | Smith-PID | 1.354 | 0% | 100 |
| 5 | 0.6% | MPC | 1.016 | 48% | 100 |
| 5 | 0.6% | MPC + learned | 0.952 | 57% | 100 |
| 5 | 0.6% | MPC + known form | 0.891 | 59% | 100 |

| delay (min) | noise | comparison | IAE reduction |
|---|---|---|---|
| 1 | 0.2% | MPC vs PID | -12.5% [-13.6, -11.3], better in 3/100 |
| 1 | 0.2% | MPC vs Smith-PID | +7.4% [+5.9, +8.9], better in 86/100 |
| 1 | 0.2% | MPC + learned vs PID | -9.5% [-10.6, -8.3], better in 7/100 |
| 1 | 0.2% | MPC + learned vs MPC | +2.7% [+2.5, +2.9], better in 100/100 |
| 1 | 0.6% | MPC vs PID | +20.6% [+19.0, +22.2], better in 99/100 |
| 1 | 0.6% | MPC vs Smith-PID | +26.9% [+25.4, +28.3], better in 100/100 |
| 1 | 0.6% | MPC + learned vs PID | +18.2% [+16.5, +19.9], better in 97/100 |
| 1 | 0.6% | MPC + learned vs MPC | -3.1% [-3.5, -2.6], better in 7/100 |
| 3 | 0.2% | MPC vs PID | +7.9% [+7.5, +8.4], better in 100/100 |
| 3 | 0.2% | MPC vs Smith-PID | +15.9% [+15.4, +16.5], better in 100/100 |
| 3 | 0.2% | MPC + learned vs PID | +15.2% [+14.8, +15.7], better in 100/100 |
| 3 | 0.2% | MPC + learned vs MPC | +7.9% [+7.6, +8.2], better in 100/100 |
| 3 | 0.6% | MPC vs PID | +12.7% [+11.9, +13.6], better in 100/100 |
| 3 | 0.6% | MPC vs Smith-PID | +22.1% [+21.0, +23.1], better in 100/100 |
| 3 | 0.6% | MPC + learned vs PID | +15.3% [+14.3, +16.3], better in 100/100 |
| 3 | 0.6% | MPC + learned vs MPC | +3.0% [+2.5, +3.5], better in 87/100 |
| 5 | 0.2% | MPC vs PID | +16.1% [+15.7, +16.5], better in 100/100 |
| 5 | 0.2% | MPC vs Smith-PID | +21.5% [+21.2, +21.9], better in 100/100 |
| 5 | 0.2% | MPC + learned vs PID | +26.4% [+25.8, +26.9], better in 100/100 |
| 5 | 0.2% | MPC + learned vs MPC | +12.2% [+11.9, +12.6], better in 100/100 |
| 5 | 0.6% | MPC vs PID | +12.8% [+12.1, +13.4], better in 100/100 |
| 5 | 0.6% | MPC vs Smith-PID | +24.8% [+24.1, +25.5], better in 100/100 |
| 5 | 0.6% | MPC + learned vs PID | +18.3% [+17.4, +19.3], better in 100/100 |
| 5 | 0.6% | MPC + learned vs MPC | +6.4% [+5.7, +7.1], better in 96/100 |

## 2. Overload mitigation (setpoint offset selected on training patients)

| controller | delay | noise | offset | over limit before | over limit after | IAE before | IAE after |
|---|---|---|---|---|---|---|---|
| MPC | 3 | 0.2% | -0.8% | 5% | 0% | 0.656 | 0.696 |
| MPC | 3 | 0.6% | -0.8% | 74% | 2% | 0.813 | 0.655 |
| MPC | 5 | 0.2% | -0.8% | 0% | 0% | 0.885 | 1.004 |
| MPC | 5 | 0.6% | -0.8% | 48% | 0% | 1.016 | 0.883 |
| MPC + learned | 3 | 0.2% | -0.6% | 0% | 0% | 0.604 | 0.582 |
| MPC + learned | 3 | 0.6% | -0.6% | 62% | 2% | 0.790 | 0.576 |
| MPC + learned | 5 | 0.2% | -0.6% | 0% | 0% | 0.777 | 0.793 |
| MPC + learned | 5 | 0.6% | -0.6% | 57% | 1% | 0.952 | 0.767 |
| PID | 3 | 0.2% | -0.2% | 0% | 0% | 0.713 | 0.651 |
| PID | 3 | 0.6% | -0.2% | 18% | 2% | 0.931 | 0.835 |
| PID | 5 | 0.2% | -0.2% | 0% | 0% | 1.054 | 1.080 |
| PID | 5 | 0.6% | -0.2% | 0% | 0% | 1.165 | 1.114 |

## 3. Wrong delay (true delay 3 min, noise 0.2%)

| controller | delay assumed (min) | mean IAE | over limit | n |
|---|---|---|---|---|
| MPC | 1 | 1.570 | 100% | 50 |
| MPC | 2 | 0.913 | 100% | 50 |
| MPC | 3 | 0.663 | 8% | 50 |
| MPC | 4 | 0.655 | 0% | 50 |
| MPC | 5 | 0.754 | 0% | 50 |
| MPC + learned | 1 | 1.465 | 100% | 50 |
| MPC + learned | 2 | 0.843 | 100% | 50 |
| MPC + learned | 3 | 0.611 | 0% | 50 |
| MPC + learned | 4 | 0.589 | 0% | 50 |
| MPC + learned | 5 | 0.663 | 0% | 50 |
| PID | 3 | 0.723 | 0% | 50 |
| Smith-PID | 1 | 0.913 | 100% | 50 |
| Smith-PID | 2 | 0.811 | 98% | 50 |
| Smith-PID | 3 | 0.787 | 22% | 50 |
| Smith-PID | 4 | 0.823 | 10% | 50 |
| Smith-PID | 5 | 0.870 | 10% | 50 |

## 4. Other bleeding patterns (delay 3 min, noise 0.2%)

| scenario | controller | mean IAE | over limit | n |
|---|---|---|---|---|
| double_bleed | PID | 1.002 | 0% | 50 |
| double_bleed | Smith-PID | 1.023 | 22% | 50 |
| double_bleed | MPC | 0.921 | 8% | 50 |
| double_bleed | MPC + learned | 0.847 | 0% | 50 |
| long_bleed | PID | 0.812 | 0% | 50 |
| long_bleed | Smith-PID | 0.824 | 0% | 50 |
| long_bleed | MPC | 0.737 | 0% | 50 |
| long_bleed | MPC + learned | 0.696 | 0% | 50 |

| scenario | comparison | IAE reduction |
|---|---|---|
| double_bleed | MPC vs PID | +7.9% [+7.5, +8.4], better in 50/50 |
| double_bleed | MPC + learned vs PID | +15.5% [+14.9, +16.0], better in 50/50 |
| double_bleed | MPC + learned vs MPC | +8.2% [+7.8, +8.6], better in 50/50 |
| long_bleed | MPC vs PID | +9.6% [+8.3, +11.0], better in 50/50 |
| long_bleed | MPC + learned vs PID | +14.5% [+13.7, +15.4], better in 50/50 |
| long_bleed | MPC + learned vs MPC | +5.4% [+4.7, +6.0], better in 48/50 |

## 5. Retrained networks (delay 5 min, noise 0.2%)

| training seed | mean IAE | reduction vs MPC without learning |
|---|---|---|
| 0 | 0.784 | +12.2% [+11.6, +12.7], better in 50/50 |
| 1 | 0.783 | +12.3% [+11.8, +12.8], better in 50/50 |
| 2 | 0.793 | +11.2% [+10.6, +11.8], better in 50/50 |
| 3 | 0.764 | +14.5% [+13.9, +15.1], better in 50/50 |
| 4 | 0.793 | +11.2% [+10.6, +11.8], better in 50/50 |

Solver failures across all evaluation runs: 0
