---
type: reference
key: lovric_branica1987
title: "Square-wave voltammetric peak current enhancements by adsorption and reversibility of the redox reaction"
authors: ["M. Lovrić", "M. Branica"]
container: "Journal of Electroanalytical Chemistry and Interfacial Electrochemistry"
volume: "226"
year: 1987
pages: "239–251"
doi: "10.1016/0022-0728(87)80047-5"
tags: [square-wave-voltammetry, adsorption, peak-width, reversibility]
used_in: [echemlab/pulse_peaks.py, docs/manual/11_methods_references.md]
validated_by: [tests/test_pulse_peaks.py::test_swv_width_closed_form_against_lovric_and_n_scaling, tests/test_pulse_peaks.py::test_simulated_swv_width_and_position]
---

# Lovrić and Branica 1987

A theoretical and experimental study of how adsorption of the reactant, and the reversibility
of the redox reaction from the adsorbed state, enlarge the square-wave voltammetric peak on a
mercury electrode. It calculates peak current, peak potential and half-peak width against the
rate constant for a simple reaction and for two adsorption schemes, then reports the square-wave
response of ten metal ions in several electrolytes. Context only for echem-lab: it is the
original source of one reference value.

## What echem-lab takes from it

- p. 243, with Fig. 1C (p. 245; caption p. 244): the half-peak width of the reversible square-wave
  response without adsorption is 125/n mV. The calculation in Fig. 1 uses an amplitude of 50 mV, a
  step of 10 mV, a frequency of 100 s⁻¹, α = 0.5 and n = 1. echem-lab takes this as the reference
  width at nΔE_sw = 50 mV and nΔE_s = 10 mV.
- The same page gives, with an adsorbed reactant (scheme A, curve 1), 101/n mV for the
  reversible reaction and 127/n mV for the totally irreversible one at α = 0.5.
  echem-lab does not use these.

echem-lab reads the 125 mV value through Lovrić 2010 (`lovric2010`), which quotes it and cites
this paper; the value was also confirmed on this paper's page.

## Where in echem-lab

- `echemlab/pulse_peaks.py` (`swv_width`): the width computed from the superposition sum is
  compared with this value; the module docstring names the paper as the source Lovrić cites.
- `docs/manual/11_methods_references.md` (SWV reference width row): states the 125 mV value
  and its citation chain.

## How it is checked

- `tests/test_pulse_peaks.py::test_swv_width_closed_form_against_lovric_and_n_scaling`:
  `swv_width(0.05, 0.01)` is within 1 mV of 125 mV, and the width scales as 1/n.
- `tests/test_pulse_peaks.py::test_simulated_swv_width_and_position`: a simulated reversible
  SWV at 50 mV and 10 mV gives a width within 0.5 mV of `swv_width` and within 1.5 mV of 125 mV.

## Notes

- The paper does not define the amplitude; echem-lab reads it, as Lovrić's later chapter does,
  as half the peak-to-peak swing (its pulse amplitude).
- The 125/n mV figure belongs to the reaction without adsorption. The 100 mV quoted beside
  it in Lovrić 2010 is the mixed case (adsorbed reactant, dissolved product), this paper's
  scheme (A), for which p. 243 gives 101/n mV; echem-lab does not use it.
