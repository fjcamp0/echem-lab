---
type: reference
key: polcyn_shain1966
title: "Multistep Charge Transfers in Stationary Electrode Polarography"
authors: ["D. S. Polcyn", "I. Shain"]
container: "Analytical Chemistry"
volume: "38"
year: 1966
pages: "370–375"
doi: "10.1021/ac60235a002"
tags: [voltammetry, solution, ee-mechanism, multistep, reversible, peak-separation]
used_in: [echemlab/literature.py, examples/literature/polcyn_shain1966_ee/]
validated_by: [tests/test_literature_cases.py::test_case_reproduces_its_printed_row, tests/test_literature_cases.py::test_ee_case_statistical_row_is_flanagans_spacing, tests/test_literature_cases.py::test_forward_peaks_and_width_read_two_waves, examples/literature/polcyn_shain1966_ee/]
---

# Polcyn and Shain 1966

Theory and experiment for stationary-electrode voltammetry of two electron transfers in a row,
A → B → C, with all species in solution. It sorts the cases by the reversibility of each step and
follows the shape of the wave with the separation ΔE⁰ = E⁰₂ − E⁰₁, then tests the results on Cu(II) in
ammonia buffer at a hanging mercury drop.

## What echem-lab takes from it

- Scheme (eq. I, p. 370) and the single diffusion coefficient of eqs. 17–19 (p. 371).
- Reversible–reversible results, one electron each (p. 371): two separate waves for ΔE⁰ of about
  −118/n mV or more negative, each with the shape and height of one reversible electron; merged into one
  wave below about 100/n mV; at ΔE⁰ = 0 one wave with E_p − E_1/2 about 21 mV; for B easier to reduce
  than A one wave of 2^(3/2) times the one-electron height with E_p − E_1/2 = 14.25 mV, centred on the
  mean E⁰. ΔE⁰ is negative when B is harder to reduce.
- p. 373: the one-electron reversible peak lies 28.5/n mV from E⁰.
- Experiment (pp. 374–375): Cu(II) at 2.5 mM in 1 M NH₃–NH₄Cl, E_1/2 of −0.24 and −0.50 V vs SCE,
  a CV at 1.16 V/s (Fig. 6); the first two forward peaks are 258 ± 5 mV apart (p. 375).

## Where in echem-lab

- `examples/literature/polcyn_shain1966_ee/`: the Cu(II) system as a two-step network, with one row per
  case above, and one row at ΔE⁰ = −(RT/F) ln 4 (the statistical limit, see `flanagan1978`).
- `echemlab/literature.py`: the observables `Ep1_mV`, `psi_p1` and `dEp12_mV` read the first of two
  forward peaks and the gap between the first two.

## How it is checked

- `tests/test_literature_cases.py::test_case_reproduces_its_printed_row`: the Cu(II) separation within
  5 mV, the first wave at ΔE⁰ = −180 mV, the merged wave at ΔE⁰ = 0, the statistical row and the
  two-electron wave at ΔE⁰ = +300 mV, each within the tolerance of `case.yaml`.
- `tests/test_literature_cases.py::test_forward_peaks_and_width_read_two_waves`: the two-peak reader.

## Notes

- The paper measures each wave on the descending branch of the one before (the I/II ratios,
  p. 375); echem-lab has no extrapolated baseline, so those ratios are not targets. The
  first-wave row at ΔE⁰ = −180 mV sees a small contribution from the foot of the second wave.
- Not used: the absolute currents of Tables IV and V (drop area and D are not printed), the I/II
  current ratios, and the irreversible cases R–I, I–R and I–I, which the paper treats only
  qualitatively.
- The case has one D for every species, as the theory takes it (eqs. 17–19), and no
  comproportionation step, which with equal D does not change the CV of reversible couples.
