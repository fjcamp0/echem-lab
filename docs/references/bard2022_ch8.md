---
type: reference
key: bard2022_ch8
title: "Polarography, Pulse Voltammetry, and Square-Wave Voltammetry"
authors: ["A. J. Bard", "L. R. Faulkner", "H. S. White"]
container: "Electrochemical Methods: Fundamentals and Applications, 3rd ed., Wiley, Hoboken (ch. 8)"
year: 2022
pages: "362–382 (§§8.2–8.5)"
doi_note: "none (book; no Crossref record); ISBN 9781119334064, printed on the copyright page"
tags: [pulse-voltammetry, differential-pulse, square-wave, normal-pulse, reversible-couple]
used_in: [echemlab/pulse.py, echemlab/pulse_peaks.py, echemlab/params.py, echemlab/series.py, app_parts/simulate_tab.py]
validated_by: [tests/test_pulse_techniques.py::test_note_s_reproduces_bard_8_5_3_on_the_swv_compiler, tests/test_pulse_techniques.py::test_pt7a_note_s_reproduces_table_8_5_1, tests/test_pulse_techniques.py::test_pt5_dpv_peak_height_position_and_width, tests/test_pulse_peaks.py::test_dpv_width_closed_form_limit_and_growth, tests/test_pulse_peaks.py::test_ep_is_linear_in_the_pulse_with_slope_minus_half, tests/test_pulse_series.py::test_dpv_calibration_line_against_eq_8_4_9, tests/test_pulse_series.py::test_swv_calibration_line_on_a_mechanism_against_table_8_5_1]
---

# Bard, Faulkner and White 2022, chapter 8

Chapter 8 of the third edition, on pulse techniques. Normal pulse voltammetry (NPV) samples the
current at the end of a pulse from a base potential. Differential pulse voltammetry (DPV) plots
the difference between two samples around a small pulse against the base potential. Square-wave
voltammetry (SWV) puts a symmetric double pulse on each tread of a staircase and reads the
difference of the forward and reverse samples. For a reversible couple with planar diffusion the
chapter gives closed forms for the peak position, height and width. The DPV treatment is an
approximation, in which each pulse acts on a solution whose bulk is the surface concentrations
left by the base potential ("effective bulk", §8.4.2, p. 372).

## What echem-lab takes from it

- What each datum is (Fig. 8.2.1 and text, pp. 362 and 370; §8.5.1, p. 376): NPV samples the pulse;
  DPV is δi = i(τ) − i(τ′) against the base potential; SWV gives i_f, i_r and Δi = i_f − i_r
  against the tread.
- Eqs. 8.4.7–8.4.9 (p. 373): the DPV peak current bracket P_A(1 − σ²)/((σ + P_A)(1 + P_Aσ)), its
  position E_max = E_1/2 − ΔE/2, and its height times (1 − σ)/(1 + σ), with σ = exp(nFΔE/2RT).
- Eq. 8.4.10 (p. 374): the limiting half-width, printed as 3.52 RT/nF (90.4, 45.2 and 30.1 mV for
  n = 1, 2, 3). The exact limit of eq. 8.4.7 is 2 ln(3 + 2√2) = 3.5255, so echem-lab uses 90.58/n mV
  and says why.
- Eqs. 8.5.1–8.5.6 (p. 378): the SWV sampled current as a sum over all earlier half-cycles; eq. 8.5.7
  and Table 8.5.1 (p. 380): the net peak height Δψ_p for pulse heights of 0 to 100 mV and steps of
  1 to 20 mV, and the net peak at E_1/2.
- Eq. 8.2.1 (p. 362): the NPV plateau is the Cottrell current at the sampling time.

## Where in echem-lab

- `echemlab/pulse.py` (`pulse_programme`) and `echemlab/params.py` (`Pulse`): the NPV, DPV, SWV
  and cyclic-SWV waveforms and their data, in the book's notation (ΔE_p is half the peak-to-peak).
  The reversal of a cyclic SWV follows §8.5.4 (p. 381); the pulse direction on the return follows
  the definition of the forward pulse on p. 376, which §8.5.4 does not restate.
- `echemlab/pulse_peaks.py`: `dpv_width` (the half height of eq. 8.4.7's bracket, solved in closed
  form, limit `DPV_WIDTH_LIMIT`), `dpv_peak_offset` and `ep_pulse_line` (eq. 8.4.8), `swv_width`,
  `swv_peak` and `_swv_net` (eq. 8.5.3 on a fine grid of staircase offsets).
- `echemlab/series.py`: the pulse keys of a series (t_p, the SWV frequency 1/(2t_p), pulse height
  and step) are named in the notation of §§8.4–8.5. The calibration-line slopes of eqs. 8.4.9 and
  8.5.7 are used as test oracles only (see below), not in the code.
- `app_parts/simulate_tab.py`: the message shown for a pulse technique, where no closed-form check
  is run, says the test suite checks the core against this chapter.
- Manual: `docs/manual/11_methods_references.md` (pulse rows).

## How it is checked

- `tests/test_pulse_techniques.py::test_note_s_reproduces_bard_8_5_3_on_the_swv_compiler`: the
  superposition of Cottrell terms ("note S" of the test) equals eq. 8.5.3 on the SWV waveform that
  `pulse_programme` compiles.
- `tests/test_pulse_techniques.py::test_pt7a_note_s_reproduces_table_8_5_1`: all 20 cells of
  Table 8.5.1 within 1e-4, and with the printed Q₀ = 0 the cells at the largest step fail that
  bound.
- `tests/test_pulse_techniques.py::test_pt5_dpv_peak_height_position_and_width`: the simulated DPV
  peak height against eq. 8.4.9 (3e-3 or 5e-4 depending on the pulse fraction of the period, the
  effective-bulk approximation), and the position E_1/2 − ΔE/2 (eq. 8.4.8); the width is compared
  with the exact superposition sum, not the book.
- `tests/test_pulse_peaks.py::test_dpv_width_closed_form_limit_and_growth` and
  `::test_ep_is_linear_in_the_pulse_with_slope_minus_half`: eq. 8.4.10's limit, within 0.2 mV of
  the printed values, and eq. 8.4.8's slope of −½.
- `tests/test_pulse_series.py::test_dpv_calibration_line_against_eq_8_4_9` and
  `::test_swv_calibration_line_on_a_mechanism_against_table_8_5_1`: slopes within 2e-3 and 3e-3.
- `tests/test_virtual_lod.py`: the DPV and SWV peak functions of a predicted detection limit use
  eq. 8.4.9 and Δψ_p (0.9186 from Table 8.5.1, 0.9122 from eq. 8.5.3 at 2 mV steps).

## Notes

- Eq. 8.5.4a (p. 378) prints Q₀ = 0; Q₀ = 1 is meant, since the solution is uniform before the first
  pulse (p. 377). With Q₀ = 1 the sum reproduces Table 8.5.1; with Q₀ = 0 it does not.
- The book signs currents cathodic positive; echem-lab uses anodic positive, so every reference
  enters the tests with its sign flipped and a reductive DPV or SWV peak reads negative.
- NPV and RPV formulas assume the diffusion layer is renewed in every cycle (pp. 363 and 368).
  echem-lab runs a stationary electrode without renewal and checks against the actual history.
- Table 8.4.1 (p. 373) does not follow eq. 8.4.9 with a single RT/F: its cells differ from it by up
  to 1.6e-3, so the tests compute the formula, not the table.
- Slips noticed in passing, not used: Fig. 8.4.1(a) labels the pulse height "1–50 mV" against
  the text's 10–100 mV (p. 370); p. 377's range of scan rates contradicts v = ΔE_s/2t_p given on
  the same page.
- Not used: §8.1 (polarography), the dropping-mercury-electrode material of §8.2.3, eqs.
  8.3.4–8.3.7, eq. 8.4.11, §8.6.
