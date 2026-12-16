# Novelty check (working notes)

Scope and limits of this check: three web searches, plus a read of the closest paper's abstract page and (verbatim)
roughly the first half of its HTML. **Absence of a feature below means "not found in what I read", not "does not
exist".** The other items are search leads that were **not read**.

## Closest work: Estiri & Mirinejad, arXiv:2609.21821 (submitted 18 Sep 2026, v1, no venue stated)

*Adaptive Uncertainty-Aware Modeling and Stochastic Radial Basis Function Predictive Control for Personalized Fluid Resuscitation.*
Kent State University. https://arxiv.org/abs/2609.21821

Reliability: abstract and Sections I to II-B (start) verbatim; Sections III to VI (setup, results, limitations) come from a
machine summary of the HTML and the PDF could not be parsed. **Check every number below against the PDF before
publishing a comparison.**

| | Estiri & Mirinejad | This repo |
|---|---|---|
| Patient model for control | Neural state-space model of mean arterial pressure (variational, uncertainty-aware); not the Bighamian blood-volume model as the control model | Bighamian-Reisner-Hahn lumped blood-volume model |
| Controlled variable | MAP (mmHg) | Blood volume change, `dV_B / V_B0` |
| Infusion delay | Not in the equations read; summary says not discussed | Explicit, built into the prediction model and the estimator |
| Controller | Chance-constrained MPC with RBF trajectory parameterization, solved as an NLP (SLSQP) | QP-structured MPC with delay-augmented model, Kalman/EKF hemorrhage estimator, optional learned residual |
| Learning | Network model fine-tuned online from simulated-patient data | Small MLP residual `g_hat` of the sampled model, fixed after offline training |
| Uncertainty | Chance constraint on predicted MAP (95%) | Noise-based margin; exact worst-case analysis of overload (Prop. 2) |
| Theory | None found in the verbatim parts; the abstract's "stable" is empirical | Positivity lemma, exact overload characterization, `l_inf` tracking bound (limits stated in `theory.md`) |
| Evaluation | Sheep data (16 animals), human data (10 subjects, sessions), virtual-patient generator; baselines Q-MPC, sQ-MPC | Synthetic virtual patients only; tuned PID, tuned Smith-PID, linear MPC, known-residual oracle |

**What this suggests we can claim, carefully.** Among the work I reviewed, this repo treats the infusion delay
explicitly in an MPC for fluid resuscitation and pairs it with analysis (exact overload-protection limits and a
computable tracking bound), where the closest paper reports neither delay nor theorems.

**What we cannot claim.** Performance advantage over their method (different plant, variable and data; no head-to-head
comparison); clinical relevance; any validation on real data. They have animal and human data, which we do not.

## Search leads, not yet read (verify before citing)

- arXiv:2312.06521, "Optimal Control of Fluid Dosing in Hemorrhage Resuscitation" (a receding-horizon controller; reported as preliminary).
- Jin, Bighamian, Hahn, in silico evaluation of a model-based closed-loop fluid resuscitation algorithm (IEEE TBME 2019 per a citation seen in search results; details unverified).
- Hahn-group robust and adaptive closed-loop designs for hemorrhage resuscitation with blood-pressure feedback, one with circle-criterion stability analysis (found in search results, authors and years unverified).
- A hardware-in-the-loop test bed for fluid-resuscitation controllers (Mirinejad, Hahn and others; unverified).
- arXiv:2401.06299 appeared in search results; its content was not checked.

Specific question to settle by reading these: does any of them model an infusion delay or give guarantees? A
delay-focused search (Smith predictor, dead time, resuscitation) is the next step.

## Positioning for the paper

Lead with: delay-aware, model-based, with provable structure (positivity, finite-horizon overload limits, tracking
bound), and an honest account of where learning helps. Do not lead with "outperforms learning-based MPC".
