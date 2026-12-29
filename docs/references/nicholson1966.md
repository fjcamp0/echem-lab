---
type: reference
key: nicholson1966
title: "Semiempirical Procedure for Measuring with Stationary Electrode Polarography Rates of Chemical Reactions Involving the Product of Electron Transfer"
authors: ["R. S. Nicholson"]
container: "Analytical Chemistry"
volume: "38"
year: 1966
pages: "1406"
doi: "10.1021/ac60242a030"
related: ["R. S. Nicholson, I. Shain, Theory of Stationary Electrode Polarography. Single Scan and Cyclic Methods Applied to Reversible, Irreversible, and Kinetic Systems, Anal. Chem. 36 (1964) 706–723, doi:10.1021/ac60210a007 (companion: Table XI, the EC reverse-to-forward peak ratio measured from the extended forward curve)"]
tags: [voltammetry, solution, ec-mechanism, reverse-peak-ratio, baseline, empirical-relation]
used_in: [echemlab/peaks.py, echemlab/series.py, app_parts/peaks_panel.py, app_parts/about.py, examples/literature/nicholson_shain1964_ec/]
validated_by: [tests/test_peaks_cycles_ph.py::test_nicholson_gives_one_for_a_reversible_couple, tests/test_peaks_cycles_ph.py::test_nicholson_matches_the_extended_baseline_for_an_ec, tests/test_peaks_cycles_ph.py::test_nicholson_warns_on_raw_data_and_a_close_switch, tests/test_literature_tables.py::test_c3_ec_reverse_peak_ratio]
---

# Nicholson 1966

A one-page letter. In the theory, the reverse-to-forward peak ratio of a cyclic voltammogram
with a following chemical step (an EC reaction) reads the reverse peak from the forward
curve continued past the switching potential, a baseline an experiment does not give. The
letter gives an empirical relation that gets the same ratio from currents read against the
zero-current axis.

## What echem-lab takes from it

- Eq. 1 (p. 1406): the ratio equals the zero-axis reverse peak over the zero-axis forward peak, plus
  0.485 times the zero-axis current at the switching potential over the forward peak, plus 0.086.
  All currents are absolute values.
- Range of validity (p. 1406): the stated accuracy is 1 % (typically 0.5 %) for kτ from 0.05 to 1.25
  with the switch more cathodic than −60/n mV from the forward peak; up to 2 % for kτ above 1.0
  with the switch at −60/n mV.

## Where in echem-lab

- `echemlab/peaks.py` (`nicholson`): the ratio of one CV wave from zero-axis readings, with the two
  weights as constants. It warns when no background was removed, when the switch is closer than
  60/n mV to the forward peak, and when the reverse peak still lies on the forward side of zero.
  The panel text in `app_parts/peaks_panel.py` quotes the relation and its range.
- `echemlab/series.py` (`peaks`): the reverse peak of a solution CV in a series, `baseline="nicholson"`;
  on a surface layer the baseline is zero and the reverse peak is read directly.

## How it is checked

- `tests/test_peaks_cycles_ph.py::test_nicholson_gives_one_for_a_reversible_couple`: a reversible
  couple gives a ratio of 1 within 1 %, for a reduction first and an oxidation first.
- `tests/test_peaks_cycles_ph.py::test_nicholson_matches_the_extended_baseline_for_an_ec`: EC at kτ
  of 0.25 and 1.0; eq. 1 on zero-axis currents agrees within 1 % with the ratio read from the
  simulated forward curve continued past the switch.
- `tests/test_literature_tables.py::test_c3_ec_reverse_peak_ratio`: at the printed kτ of
  Nicholson and Shain's Table XI inside 0.05–1.25, and three switching potentials, both the
  extended-baseline ratio and eq. 1 are within 0.02 of the printed ratio. Six of these rows
  (kτ 0.066 to 1.05) are the ratio targets of `examples/literature/nicholson_shain1964_ec/`,
  read the same way through `series.peaks`.
- `tests/test_peaks_cycles_ph.py::test_nicholson_warns_on_raw_data_and_a_close_switch`: a CV
  switched 50 mV past E⁰ without background removal gives a value with both warnings (60/n mV
  for n = 1, 30 mV for n = 2).

## Notes

- Eq. 1 is a fit, so its own 1–2 % adds to any tolerance on a ratio computed with it.
- The letter treats EC. echem-lab also applies it to a reversible E mechanism, the kτ → 0
  limit, below the letter's range (the first test above shows it gives 1 within 1 %);
  elsewhere (radial diffusion, other chemistry, a closer switch) the value is an estimate.
  echem-lab does not check kτ.
