---
type: reference
key: henstridge2012
title: "Marcus–Hush–Chidsey theory of electron transfer applied to voltammetry: A review"
authors: ["M. C. Henstridge", "E. Laborda", "N. V. Rees", "R. G. Compton"]
container: "Electrochimica Acta"
volume: "84"
year: 2012
pages: "12–20"
doi: "10.1016/j.electacta.2011.10.026"
tags: [marcus-theory, butler-volmer, electron-transfer, voltammetry, solution, rate-law]
used_in: [echemlab/rates.py, echemlab/solution.py, echemlab/surface.py, app_parts/sidebar.py]
validated_by: [tests/test_marcus_solution.py::test_log_rate_matches_the_chidsey_table, tests/test_core_weights.py::test_a6_irreversible_lsv_peak, tests/test_core_weights.py::test_a7_quasi_reversible_step, tests/test_marcus_solution.py::test_marcus_cv_matches_an_independent_method_of_lines]
---

# Henstridge et al. 2012

A review of Marcus–Hush–Chidsey (MHC) theory applied to voltammetry. It states the
Butler–Volmer and MHC rate laws side by side, for couples in solution and bound to a surface,
and then collects the experimental evidence. For monolayers MHC often works well. For the
one-electron couples in solution that it reviews, symmetric MHC fitted voltammograms no better
than Butler–Volmer and usually worse.

## What echem-lab takes from it

- Eqs. 2–3 (p. 12): the Butler–Volmer rate constants of a one-electron couple.
- Eqs. 7–9 (p. 13): the MHC rate constants, with the same normalised integral for solution and
  surface couples, k⁰ defined at the formal potential, and k_ox/k_red = e^θ.
- p. 15 and Fig. 5: the MHC rate levels off at large overpotential, and the difference from
  Butler–Volmer is largest for small λ.
- Solution-phase section (§2.2, pp. 17–18) and Conclusions (p. 19): symmetric MHC fixes α = ½
  at E⁰′ (p. 18), and for the systems reviewed Butler–Volmer is the more adequate
  three-parameter description (p. 19).

## Where in echem-lab

- `echemlab/rates.py` (`butler_volmer`) and `echemlab/solution.py` (`TransferBlock`): the
  Butler–Volmer transfer of a solution couple.
- `echemlab/surface.py` (`marcus_log_kred`) and `echemlab/rates.py` (`MarcusTable`): the
  Marcus–Hush–Chidsey rate. The normalised form used there is the one of eqs. 7–9.
- `app_parts/sidebar.py`: the caption under the solution-phase kinetics choice says that
  Butler–Volmer with α ≠ ½ often fits as well or better than symmetric Marcus, and cites this
  review.
- Manual: `docs/manual/11_methods_references.md` (rows on Butler–Volmer and Marcus–Hush–Chidsey
  transfer).

## How it is checked

- `tests/test_marcus_solution.py::test_log_rate_matches_the_chidsey_table`: the MHC log rate
  against a high-precision evaluation of the same integral. Eqs. 7–9 and Chidsey's corrected
  eq. 8 describe the same rate after normalisation.
- `tests/test_core_weights.py::test_a6_irreversible_lsv_peak` and
  `tests/test_core_weights.py::test_a7_quasi_reversible_step`: the Butler–Volmer transfer
  against closed forms for an irreversible sweep and a quasi-reversible step. These check the
  rate law of eqs. 2–3 in use, not numbers printed in the review.

## Notes

- Eq. 9 (p. 13) prints the lower limit of the integral as ∞; it must be −∞.
- Eq. 15 (p. 15), α = ½ + F(E − E⁰′)/2λ, is the classical Marcus slope. For MHC it overstates
  the curvature at every finite λ. echem-lab does not use it.
- The review treats one-electron transfers only, which agrees with the restriction of
  Marcus kinetics to n = 1 in echem-lab.
- The authors limit their conclusion on solution couples to the systems they discuss; it is not a
  proof that MHC never fits a solution couple.
