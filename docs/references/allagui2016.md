---
type: reference
key: allagui2016
title: "Reevaluation of Performance of Electric Double-layer Capacitors from Constant-current Charge/Discharge and Cyclic Voltammetry"
authors: ["A. Allagui", "T. J. Freeborn", "A. S. Elwakil", "B. J. Maundy"]
container: "Scientific Reports"
volume: "6"
year: 2016
pages: "38568 (article number)"
doi: "10.1038/srep38568"
related: ["A. Allagui, T. J. Freeborn, A. S. Elwakil, B. J. Maundy, Corrigendum: Reevaluation of Performance of Electric Double-layer Capacitors from Constant-current Charge/Discharge and Cyclic Voltammetry, Sci. Rep. 7 (2017) 46828, doi:10.1038/srep46828 (puts Γ(1 + α) into eqs. 7, 9, 10 and 12 of the constant-current section; the sweep equations are unchanged)"]
tags: [constant-phase-element, background-current, mittag-leffler, cyclic-voltammetry, effective-capacitance]
used_in: [echemlab/background.py, echemlab/elements.py, echemlab/surface.py, app_parts/fit_cv.py]
validated_by: [tests/test_cpe.py::test_single_ramp_from_rest_and_its_charge, tests/test_cpe.py::test_current_scales_as_v_alpha_and_c_eff_as_v_alpha_minus_one, tests/test_cpe_ru.py::test_series_ramp_equals_the_mittag_leffler_current, tests/test_cpe_ru.py::test_series_ramp_limits_small_and_large_t, tests/test_series_core.py::test_blank_ramp_is_the_mittag_leffler_current]
---

# Allagui 2016

A paper on supercapacitors that models the device as a resistance R_s in series with a constant
phase element (CPE), impedance R_s + 1/(Q s^α). It solves the response of this circuit to a
constant-current step and to a linear voltage sweep, using the Mittag-Leffler function, and shows
that the R_s–CPE model reproduces the curvature of measured sweeps that a resistor–capacitor model
cannot. echem-lab uses only the circuit mathematics, which does not depend on what the CPE is
physically; the faradaic side and the device data are not used.

## What echem-lab takes from it

- Eq. 22 (p. 5): for one ramp from rest the CPE current is, to leading order, Q·v·t^(1−α)/Γ(2−α),
  with v the sweep rate. This is the building block of the CPE column of a cyclic voltammogram.
- Eq. 20 (p. 5): the charge of the CPE alone under that ramp, Q·v·t^(2−α)/Γ(3−α).
- Eqs. 9 and 21 (pp. 3 and 5): the "effective capacitance" of a CPE is defined differently for a
  current step and for a sweep, so the same (Q, α) gives different values. echem-lab therefore
  fits Q and α and reports no effective capacitance without the excitation it belongs to.
- Eq. 17 (p. 5): the Laplace-domain form of the R_s–CPE ramp current; eq. 18 its time-domain
  integral. The exact closed form it integrates to, (v/R_s)·t·E_α,2(−t^α/(R_sQ)), is not printed in
  the paper; it follows from the transform with a standard Laplace pair (eq. 5, p. 3) and is what
  echem-lab tests against.

## Where in echem-lab

- `echemlab/background.py` (`cpe_column`, `cpe_knots`): the column ψ_α, the CPE current per unit
  Q, is eq. 22 for one ramp, superposed over every change of sweep rate (the superposition itself
  is taken from Montella 2012; see `montella2012`). The module text says a C_eff read from Q
  depends on the excitation (eqs. 9 and 21).
- `echemlab/elements.py` (`cpe_ladder`): the CPE written as series R–C branches; the ramp
  current from rest, Q·v·t^(1−α)/Γ(2−α), is the scale at the end of the history.
- `echemlab/surface.py` (`cpe_series_current`): a resistor in series with the CPE alone, checked
  against the Mittag-Leffler ramp.
- `app_parts/fit_cv.py` (`cpe_caption`): the fit report states that no effective capacitance is
  derived from Q because it depends on the excitation.
- Manual: `docs/manual/11_methods_references.md` (rows "CPE capacitive column" and "CPE behind R_u").

## How it is checked

- `tests/test_cpe.py::test_single_ramp_from_rest_and_its_charge`: the CPE current of an LSV from
  rest equals eq. 22 to 1e-12 relative, and its time integral converges to eq. 20 at second order
  in the grid, below 1e-7.
- `tests/test_cpe.py::test_current_scales_as_v_alpha_and_c_eff_as_v_alpha_minus_one`: at a fixed
  point of the programme the current scales as v^α and an effective capacitance as v^(α−1); a
  consequence of eq. 22 that the paper does not draw.
- `tests/test_cpe_ru.py::test_series_ramp_equals_the_mittag_leffler_current`: the R–CPE ramp equals
  the closed Mittag-Leffler form over 1 ms to 10 s, within 1e-4 of the largest current (1e-3 at
  α = 0.5).
- `tests/test_cpe_ru.py::test_series_ramp_limits_small_and_large_t`: v·t/R at short times and
  eq. 22 at long times.
- `tests/test_series_core.py::test_blank_ramp_is_the_mittag_leffler_current`: the same ramp on the
  native core, against a numerical inversion of the Laplace form.

## Notes

- Eqs. 22 and 23 are a truncated large-time series: they are not valid at short times or close to
  α = 1. echem-lab uses the exact Mittag-Leffler form (or the CPE ladder) where that matters.
- Eq. 6 (p. 3) prints the subscripts as α_i where α is meant, and eq. 19 (p. 5) prints
  E_α[(−bt)^α] where E_α[−(bt)^α] is meant. Neither is used.
- Only the forward sweep from rest is solved. The reverse sweep and later cycles are not in the
  paper.
- The fitted values of the two commercial devices are not used, other than as orders of magnitude.
- Open access. Sci. Rep. numbers articles, not volume pages: locators are the article's own printed
  pages (1–8).
- The eq. 9 cited here is the corrected one, C_eff = QΓ(1 + α)t^(1−α), as the article now reads;
  copies of the first 2016 version print it without Γ(1 + α). Eqs. 14–23 of the sweep are not
  affected.
