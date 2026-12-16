# Parameter ranges checked against the source tables

Checked 16 Dec 2026 against text extracted from the publisher PDFs.

| Quantity | Used in this repo | Source table | Values in the source | Match |
|---|---|---|---|---|
| K, low end | 0.028 | Bighamian 2016, Table 2 | 0.028 to 0.147 (7 fits; albumin is the minimum) | Yes |
| K, high end | 0.27 1/min | Parvinian 2021, Table 3 | 0.07 to 0.27 1/min, 20 sheep (subjects 3 and 16 excluded by the authors) | Yes |
| rho (alpha) | 2.35 to 4.45 | Bighamian 2016, Table 2 | Crystalloid fits: 4.45, 4.00, 2.57, 2.35, 2.39 | Yes |
| V_B0 | 3.11 to 5.56 L | Bighamian 2016, Table 2 | 3.11 to 5.56 L (all 7 fits) | Yes |

## Points the paper should state

1. Bighamian Table 2 does not print a unit for K. We take it to be 1/min, consistent with Parvinian Table 3, which prints min^-1.
2. The K range combines human and sheep fits.
3. The human values are fits to group-average responses, not to individual subjects.
4. The low end of K (albumin) and the low end of V_B0 (autologous plasma) come from colloid protocols, while rho uses
   crystalloid protocols only. Crystalloid-only ranges would be K 0.047-0.076 (human) and V_B0 3.27-5.56 L.
5. Parvinian et al. fit a separate ratio for volume loss (alpha_v, 0.35 to 3.20 in the 20 sheep). Our model uses one
   ratio for both infusion and loss. This is a simplification.
