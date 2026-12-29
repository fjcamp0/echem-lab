---
type: reference
key: montella2012
title: "LSV/CV modelling of electrochemical reactions with interfacial CPE behaviour, using the generalised Mittag–Leffler function"
authors: ["C. Montella"]
container: "Journal of Electroanalytical Chemistry"
volume: "667"
year: 2012
pages: "38–47"
doi: "10.1016/j.jelechem.2011.12.010"
tags: [constant-phase-element, cyclic-voltammetry, superposition, mittag-leffler, ohmic-drop]
used_in: [echemlab/background.py]
validated_by: [tests/test_cpe.py::test_cv_superposition_equals_grunwald_letnikov, tests/test_cpe_ru.py::test_vanishing_ru_is_the_exact_column_on_a_ramp_and_a_cv, tests/test_cpe_ru.py::test_vanishing_ru_on_every_path_is_the_plain_model_plus_q_psi]
---

# Montella 2012

A paper on linear and cyclic voltammetry when the electrode interface is a constant phase element
(CPE) instead of a capacitor. With no reaction it gives the current of a resistance R_Ω in series
with a CPE under a ramp, in the two-parameter Mittag-Leffler function, and builds the cyclic
voltammogram by superposition: one shifted ramp response per change of sweep direction, over
several cycles. With a reaction, the CPE sits in parallel with the faradaic branch, both behind
R_Ω, and the total current is the no-reaction current plus the faradaic current convolved with a
Mittag-Leffler kernel, for any mechanism. A one-step soluble couple is then solved numerically.

## What echem-lab takes from it

- Eqs. 13–16 (p. 40): the CV current of R_Ω in series with a CPE as a sum of shifted ramp
  responses, with coefficients 1, −2, +2, −1 at the knots of each cycle, all cycles counted from
  t = 0 (the electrode at rest before the start).
- Eq. 12 (p. 40): the single-ramp current (K·v·t/τ)·E_γ,2(−t^γ/τ), τ = R_Ω·K, the exact form
  behind the leading term of Allagui et al. 2016 (see `allagui2016`).
- Text of p. 41: the long-time ramp current K·v·t^(1−γ)/Γ(2−γ) for t^γ/τ large.
- Eqs. 17–26 (p. 41) and the text of p. 43: the CPE in parallel with a faradaic current behind
  R_Ω; as R_Ω·I tends to zero the faradaic current is unaffected by the CPE.

## Where in echem-lab

- Manual: `docs/manual/11_methods_references.md` (row "CPE capacitive column").
- `echemlab/background.py` (`cpe_column`, `cpe_knots`): the CPE column of a fit is the sum over
  the knots of the programme (start, every vertex) of Δv_k·(t − t_k)^(1−α)/Γ(2−α). That is eq. 16
  with τ = R_uQ taken to zero, so the column is the R_u → 0 limit of the paper's result. The
  limit, the use of Q·ψ_α as a linear fit column and the bounds 0.5 ≤ α ≤ 1 are echem-lab's own,
  not statements of the paper (the paper's examples run over γ in [0.5, 1]).
- Behind R_u, echem-lab does not simulate the CPE from this paper's kernel; it writes it as
  series R–C branches (see `elements.cpe_ladder`); eqs. 26 and 31–34 are an independent route,
  not used.

## How it is checked

- `tests/test_cpe.py::test_cv_superposition_equals_grunwald_letnikov`: ψ_α of a two-cycle
  programme equals the Grünwald–Letnikov fractional derivative of the potential, first order in the
  step and below 1e-3 at the finest grid, away from the knots.
- `tests/test_cpe_ru.py::test_vanishing_ru_is_the_exact_column_on_a_ramp_and_a_cv`: with R_u tiny
  (1 mΩ), the R_u–CPE circuit current equals Q·ψ_α within 1e-3 of its largest value, on a ramp
  and on a two-cycle CV.
- `tests/test_cpe_ru.py::test_vanishing_ru_on_every_path_is_the_plain_model_plus_q_psi`: with R_u
  vanishing (0.01 Ω), every simulation path gives the R_u = 0 model plus Q·ψ_α within 1e-4 of the
  largest current.

## Notes

- Using the R_u = 0 column when R_uQ is not small is wrong at order τ: relative to the exact
  R_Ω–CPE current, 1.9e-3 at τ = 1e-4 s^γ for γ = 0.9, growing in proportion to τ, and
  largest just after each vertex.
- The paper's figures are not used as quantitative targets: curves are interpolated and the
  window of one figure is not stated.
- The conclusions print E^γ,2 with superscripts (p. 44); equation B.10 (Appendix B, p. 46)
  has a stray bracket. Neither affects the equations used.
- Not to be confused with the later Montella papers that the tests cite as "Montella III" and
  "Montella IV" (2018); those are different papers.
