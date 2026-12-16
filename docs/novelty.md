# Novelty check

Checked 16 Dec 2026 with web searches and by reading the closest papers where they were publicly available.
**"Not found" means not found in what was read. It is not proof that no such work exists.**

## Closest work

| Work | What was read | Controller | Controlled variable | Infusion delay modelled? | Theorems? |
|---|---|---|---|---|---|
| Jin, Bighamian, Hahn, IEEE TBME 66(7):1905-1914, 2019, doi:10.1109/TBME.2018.2880927 | **Abstract only** | Adaptive control on a low-order blood-volume model; compared with population PID | Blood volume | Not mentioned in abstract; **full text needed** | Not mentioned in abstract; **full text needed** |
| Grant, Mirinejad, arXiv:2312.06521, 2023 | Full-text search of the 4-page PDF | Receding horizon (MPC), RBF-Galerkin; compared with PID; preliminary | see paper | Not found | Not found |
| Estiri, Mirinejad, "Variational Autoencoder-Based Model Predictive Control for Automated Fluid Resuscitation", https://par.nsf.gov/servlets/purl/10590862 | Full-text search of the 5-page PDF; venue still to be identified | MPC on a learned state-space model; compared with PID | Mean arterial pressure | Not found | Not found |
| Estiri, Mirinejad, arXiv:2609.21821, 2026 | Full-text search of the 12-page PDF | Stochastic RBF-MPC on a learned uncertainty-aware model, online adaptation | Mean arterial pressure | Not found | Not found |
| Jin, Kim, Shipley, Dumont, Hahn, J. Comput. Nonlinear Dyn. 14(10):101003, 2019, doi:10.1115/1.4042686 | Abstract only | Adaptive pole placement, delay via Pade approximation | Cardiovascular variable under a **sedative** (not fluid) | **Yes**, for drug infusion | Not mentioned in abstract |

## What is not new

- MPC or receding-horizon control for fluid resuscitation (Grant and Mirinejad 2023; Estiri and Mirinejad).
- Machine learning inside MPC for fluid resuscitation (Estiri and Mirinejad).
- Model-based closed-loop control of blood volume (Jin, Bighamian and Hahn 2019).
- Compensating transport delay in closed-loop drug infusion (Jin et al. 2019).

None of these should be claimed as a contribution, and all should be cited.

## What appears to be new, among the work found

1. An explicit infusion delay in MPC for hemorrhage fluid resuscitation with a blood-volume model.
2. The exact finite-horizon characterization of when volume overload can be prevented (positivity + ramp-down argument).
3. A controlled measurement of how much a learned residual adds, against re-tuned baselines and a known-form oracle.

Suggested wording: "To our knowledge, ...", with the search date.

## Still open

- Read the full text of Jin, Bighamian and Hahn (2019) for any delay treatment or stability proof. It is paywalled.
- Search IEEE Xplore / Scopus through a university library before submission; web search does not cover them well.
