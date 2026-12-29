---
type: reference
key: shoup1982
title: "Chronoamperometric current at finite disk electrodes"
authors: ["D. Shoup", "A. Szabo"]
container: "Journal of Electroanalytical Chemistry"
volume: "140"
year: 1982
pages: "237–245"
doi: "10.1016/0022-0728(82)85171-1"
tags: [chronoamperometry, disc-electrode, edge-effect, cottrell, closed-form]
used_in: [echemlab/edge.py, echemlab/series.py, app_parts/series_tab.py]
validated_by: [tests/test_edge.py::test_shoup_szabo_eq8_matches_table_1, tests/test_edge.py::test_limits, tests/test_series.py::test_ca_disc_line_is_shoup_and_szabo, tests/test_series.py::test_disc_rim_diffuses_the_form_consumed_in_a_mixed_bulk, tests/test_app.py::test_series_tab_runs_a_ca_series_against_cottrell]
---

# Shoup and Szabo 1982

The current after a diffusion-limited potential step at an inlaid disc in an insulating plane.
The authors compute it by digital simulation, correct an earlier long-time expansion, and
fit one closed form that holds at all times. At short times the disc behaves like the planar
Cottrell electrode; at long times the rim adds a steady term.

## What echem-lab takes from it

- Eqs. 1–2 (p. 238): the dimensionless time `τ = 4Dt/a²` and the current as `I = 4nFDac₀·f(τ)`.
- Eq. 4 (p. 239): the exact long-time expansion, accurate for `τ > 1`.
- Eq. 8 (p. 239): the all-time form of `f(τ)`, three constants and one exponential,
  within 0.6 % according to the paper. This is the working formula.
- Table I (p. 240): `f(τ)` by eq. 8 at nine values of `τ` from 0.01 to 6.76.

## Where in echem-lab

- `echemlab/edge.py` (`shoup_szabo_f`, `shoup_szabo_ratio`): eq. 8, and its ratio to the
  Cottrell value `(π^½/2)τ^(−½)`. `edge.estimate` gives the excess of a CA at a disc of known
  radius.
- `echemlab/series.py` (`disc_current`, `disc_exact`): the line a disc of known radius gives
  over the times of a CA series, which the series row reports beside the simulated 1D line;
  `disc_exact` says whether the line is exact or only a scale (unequal diffusion coefficients).
- `app_parts/series_tab.py`: the disc line and the caption that explains the rim.
- Manual: `docs/manual/11_methods_references.md` (row "Disc rim (CA)");
  `docs/manual/06_series.md` (the CA series disc line).

## How it is checked

- `tests/test_edge.py::test_shoup_szabo_eq8_matches_table_1`: `f(τ)` at the nine `τ` of
  Table I against the eq. 8 column, within 1.5e-3.
- `tests/test_edge.py::test_limits`: the ratio tends to 1 at very short times, and eq. 8 stays
  within 0.6 % of eq. 4 at `τ` = 2, 10, 100.
- `tests/test_series.py::test_ca_disc_line_is_shoup_and_szabo`: the series row's disc line
  agrees with eq. 8 written out in the test, within 1e-3 at a disc of radius 10 µm; at radius
  3 mm the slope is the Cottrell slope and the intercept is `−πnFDca`.
- `tests/test_series.py::test_disc_rim_diffuses_the_form_consumed_in_a_mixed_bulk`: the disc
  line with a mixed bulk and unequal D, against eq. 8, rel 1e-9.
- `tests/test_app.py::test_series_tab_runs_a_ca_series_against_cottrell`: asserts the
  "Shoup & Szabo 1982, eq. 8" caption.

## Notes

- The paper's own Table I does not fully bear out the 0.6 % claim: its eq. 8 column is about
  0.9 % above the authors' simulation at `τ` = 1.21 (1.696 against 1.680) and 2.25 (1.504
  against 1.491); the other seven points are within 0.6 %. A 1 % excess is far below the 5 %
  warning level used in `edge.py`.
- The paper corrects the long-time expansion of Aoki and Osteryoung (1981), wrong beyond its
  first term (pp. 237–238). That expansion is not used.
