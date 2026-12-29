---
type: reference
key: lovric2010
title: "Square-Wave Voltammetry"
authors: ["M. Lovrić"]
container: "Electroanalytical Methods: Guide to Experiments and Applications, ch. II.3, ed. F. Scholz, 2nd ed., Springer, Berlin Heidelberg"
year: 2010
pages: "121–145"
doi: "10.1007/978-3-642-02915-8_6"
doi_note: "chapter DOI printed on p. 121; Crossref dates it 2009 (online), the printed year is 2010"
tags: [square-wave-voltammetry, surface-voltammetry, quasi-reversible-maximum, rate-constant, peak-width]
used_in: [echemlab/pulse_peaks.py, echemlab/series.py, app_parts/series_tab.py, examples/make_synthetic_swv.py]
validated_by: [tests/test_pulse_peaks.py::test_swv_width_closed_form_against_lovric_and_n_scaling, tests/test_pulse_series.py::test_qr_maximum_and_lovric_table, tests/test_pulse_series.py::test_exact_layer_maximum_is_the_reference, tests/test_pulse_series.py::test_swv_quasireversible_maximum_of_a_layer, tests/test_pulse_series.py::test_the_series_tab_reads_a_layers_quasireversible_maximum, tests/test_pulse_series.py::test_kappa_max_reads_the_row_one_minus_alpha_on_an_oxidation]
---

# Lovrić 2010

A review chapter on the theory and uses of square-wave voltammetry (SWV), mostly from the
Zagreb group's papers, with a theoretical appendix. It defines the waveform (a staircase with
one square-wave period per step, the current sampled at the end of each pulse, the net
response the difference of two successive samples), tabulates the reversible planar peak, and
treats adsorbed reactants in detail. For a surface reaction it gives the frequency at which
the quasi-reversible response peaks and a table that turns that frequency into a standard
rate constant.

## What echem-lab takes from it

- p. 130: for the simple reaction II.3.1 at nE_sw = 50 mV and nΔE = 10 mV the half-peak width
  is 125 mV (the chapter cites Lovrić and Branica 1987 for it). The 100 mV in the same
  sentence is the mixed reaction II.3.5 (adsorbed reactant, dissolved product), a different
  case that echem-lab does not take.
- p. 122: the notation. E_sw is half the peak-to-peak amplitude (echem-lab's
  `amplitude_V`), ΔE the staircase step; f = 1/τ is the square-wave frequency.
- p. 126: λ = k_s(D_o f)^(−1/2)(D_o/D_r)^(α/2) is the kinetic parameter of the dissolved
  couple; the response is quasi-reversible for −1.5 < log λ < 0.5.
- Table II.3.3 (p. 132): κ_max = k_s/f_max for an adsorbed couple, for α = 0.1 to 0.9 and
  nE_sw = 15, 25, 30, 40, 50 mV (for example 0.88 at α = 0.5, 50 mV). The table holds for
  a Butler–Volmer couple on a Langmuir layer (eqs. II.3.45 and II.3.64–II.3.68,
  pp. 140–141), with no interactions between the adsorbed molecules (p. 132).
- p. 133: Δi_p/f goes through a maximum when plotted against log f, and k_s = κ_max·f_max at
  that frequency.
- Eqs. II.3.45 and II.3.64–II.3.65 (pp. 140–141): the table is for the reduction of an
  initially oxidised layer, with α the cathodic transfer coefficient.

## Where in echem-lab

- `echemlab/pulse_peaks.py` (`swv_width`): the reversible width, checked against the 125 mV
  of p. 130. The function itself implements the superposition sum of Bard, Faulkner and White.
- `echemlab/series.py` (`LOVRIC_KAPPA_MAX`, `LOVRIC_NESW_MV`, `kappa_max`, `kappa_row`):
  Table II.3.3 as printed, read only on its nodes, with no interpolation. An oxidative scan
  reads the row 1 − α, because an oxidation at α is the mirror of a reduction at 1 − α, the
  mirror the chapter's eq. II.3.9 (p. 133) implies: the two halves of a surface response
  differ unless α = 0.5.
- `echemlab/series.py` (`qr_maximum`): the maximum of Δi_p/f against log f, located by a
  parabola in log f through the largest point and its two neighbours. The chapter says only
  that the dependence is parabolic (pp. 132–133); the three-point fit is echem-lab's own.
- `app_parts/series_tab.py` (`qr_ks_applies`, `qr_caption`): the Series tab prints
  k_s = κ_max·f_max next to the model's k_s, only for one Butler–Volmer couple on a
  Langmuir layer that matches the model behind the table.
- `examples/make_synthetic_swv.py`: λ with its quasi-reversible range (p. 126) classifies the
  synthetic example.
- Manual: `docs/manual/03_simulate.md`, `docs/manual/06_series.md`,
  `docs/manual/11_methods_references.md` (rows "SWV reference width" and "SWV
  quasi-reversible maximum").

## How it is checked

- `tests/test_pulse_peaks.py::test_swv_width_closed_form_against_lovric_and_n_scaling`:
  `swv_width(0.05, 0.01)` is held to Lovrić's 125 mV within 1 mV, and n = 2 at half the
  amplitude and step gives half the width. `test_simulated_swv_width_and_position` holds a
  simulated reversible peak to the same 125 mV within 1.5 mV.
- `tests/test_pulse_series.py::test_qr_maximum_and_lovric_table`: `kappa_max(0.3, 0.025)` is the
  table's 1.26 and an off-node request returns None.
- `tests/test_pulse_series.py::test_exact_layer_maximum_is_the_reference`: the maximum of
  an exact layer at α = 0.5 peaks at κ = 0.8408, 4.5 % below the table's 0.88, and is held
  within 5 % of it. The table comes from the chapter's own step scheme, so the exact model
  peaks a little lower.
- `tests/test_pulse_series.py::test_kappa_max_reads_the_row_one_minus_alpha_on_an_oxidation`
  and `::test_qr_caption_reads_the_row_of_the_scan_direction`: an oxidative scan at
  α = 0.3 reads the row 0.7 (0.94), a reductive one the row 0.3 (0.97);
  `::test_an_oxidation_at_alpha_is_a_reduction_at_one_minus_alpha` checks the mirror in
  echem-lab's own solver.
- `tests/test_pulse_series.py::test_swv_quasireversible_maximum_of_a_layer` and
  `::test_the_series_tab_reads_a_layers_quasireversible_maximum`: the maximum read from a
  simulated frequency series, and the κ_max the Series tab reads from it.

## Notes

- Eq. II.3.69 (p. 142) prints ϕ_m (lower-case phi) on the left side; it should be Φ_m, the
  current of eq. II.3.70, since the sum on the right runs over Φ_j. A comment in
  `echemlab/series.py` records that this recursion at 50 increments per period (the reading of
  Fig. II.3.6's "M = 50") reproduces the α = 0.5 row of Table II.3.3 to within 0.008, rows
  α = 0.2–0.6 to within 0.026, and misses α = 0.1 and 0.7–0.9 by up to 0.077, where the
  maximum is very flat. Treat those extreme rows as less reliable.
