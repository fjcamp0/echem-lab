---
type: reference
key: flanagan1978
title: "Electron transfer to and from molecules containing multiple, noninteracting redox centers. Electrochemical oxidation of poly(vinylferrocene)"
authors: ["J. B. Flanagan", "S. Margel", "A. J. Bard", "F. C. Anson"]
container: "Journal of the American Chemical Society"
volume: "100"
year: 1978
pages: "4248–4253"
doi: "10.1021/ja00481a040"
tags: [voltammetry, multiple-centers, statistical-limit, peak-separation, ee-mechanism]
used_in: [echemlab/literature.py, examples/literature/polcyn_shain1966_ee/, docs/manual/08_literature_cases.md]
validated_by: [tests/test_literature_cases.py::test_case_reproduces_its_printed_row, tests/test_literature_cases.py::test_ee_case_statistical_row_is_flanagans_spacing, examples/literature/polcyn_shain1966_ee/]
---

# Flanagan et al. 1978

Theory and experiment for a molecule with several identical redox centres that do not interact,
using the oxidation of poly(vinylferrocene) as the example. It shows what the voltammetry of such a
molecule looks like when the centres are independent, and how the formal potentials of the
successive steps are spread by statistics alone.

## What echem-lab takes from it

- Eq. 5 (p. 4249): for two identical, independent centres the two formal potentials differ by
  (RT/F) ln 4, which is 35.6 mV at 297 K.
- Eq. 9 and the peak separation (p. 4250): the current is n times that of one centre (twice for two,
  with equal diffusion coefficients), and the peak separation is 58 mV at 25 °C.

## Where in echem-lab

- `examples/literature/polcyn_shain1966_ee/`: one row of the two-step case is the statistical limit,
  with ΔE⁰ = −(RT/F) ln 4.
- `echemlab/literature.py`: the observables `Ep_mV`, `psi_p` and `n_dEp_mV` (the forward peak's
  E_p − E⁰, its current function and n ΔE_p of the CV), read on that row.
- `docs/manual/08_literature_cases.md`, section 8.12: the statistical case, with the paper cited.

## How it is checked

- `tests/test_literature_cases.py::test_case_reproduces_its_printed_row`: the simulated statistical
  row gives E_p − E⁰₁ = −46.30 mV, √πχ_p 0.8926 and n ΔE_p 58 mV within 1 mV, 0.01 and 1 mV
  (`case.yaml`).
- `tests/test_literature_cases.py::test_ee_case_statistical_row_is_flanagans_spacing`: that row's
  ΔE⁰ is −(RT/F) ln 4 and its targets follow from the one-electron wave at E⁰₁ − (RT/F) ln 2. The
  same test checks Polcyn & Shain's two-electron row (see `polcyn_shain1966`).

## Notes

- Only the two-centre limit is used. The poly(vinylferrocene) experiments and the cases with more
  centres are not.
