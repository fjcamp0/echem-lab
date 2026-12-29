---
type: reference
key: olmstead1969
title: "Theory of cyclic voltammetry for a dimerization reaction initiated electrochemically"
authors: ["M. L. Olmstead", "R. G. Hamilton", "R. S. Nicholson"]
container: "Analytical Chemistry"
volume: "41"
year: 1969
pages: "260–267"
doi: "10.1021/ac60271a032"
related: ["M. L. Olmstead, R. S. Nicholson, Cyclic voltammetry theory for the disproportionation reaction and spherical diffusion, Anal. Chem. 41 (1969) 862–864, doi:10.1021/ac60275a004 (companion: the same authors' disproportionation case, read with the same rate-constant convention)"]
tags: [voltammetry, solution, ec2, dimerization, second-order, working-curve]
used_in: [echemlab/mechanism.py, examples/literature/olmstead1969_dimerization/]
validated_by: [tests/test_second_order_native.py::test_d3_olmstead_table_ii_peak_current_function, tests/test_second_order_native.py::test_d3_olmstead_table_iii_reverse_peak_ratio, tests/test_literature_cases.py::test_case_reproduces_its_printed_row, tests/test_literature_cases.py::test_dimerization_case_carries_the_papers_k_by_loss, examples/literature/olmstead1969_dimerization/]
---

# Olmstead, Hamilton and Nicholson 1969

Cyclic-voltammetry theory for a reversible electron transfer followed by an irreversible second-order
dimerization of the product (2R → Z, Z inactive), at planar and spherical electrodes, with equal
diffusion coefficients. It tabulates the peak current function and peak potential against a
dimensionless rate parameter, and the reverse-to-forward peak ratio against a second one.

## What echem-lab takes from it

- Eq. 7 (p. 260): the kinetic parameter ψ = k₂C*/a, with a = nFv/RT. For one electron echem-lab
  takes it equal to λ of Andrieux, Nadjo and Savéant (see `andrieux1970`).
- Table II (p. 263), planar column: the peak current function against ψ, and the peak potential
  n(E⁰ − E_p) where printed (ψ = 0.005, 1 and 6).
- Table III (p. 264) with eqs. 23–24 (p. 263): i_a/i_c against ω = k₂C*τ at aτ = 4 (τ the time from
  E⁰ to the switch); i_a is measured from the extension of the cathodic wave (p. 263).
- Substituting eqs. 3–9 into eq. 2 (p. 260) shows that the paper's k₂ is defined by the loss
  of R, −d[R]/dt = k₂[R]²; that is twice echem-lab's k for a dimerization step (the rate of
  reaction).

## Where in echem-lab

- `echemlab/mechanism.py` (`_tpl_ec2`): the EC₂ template; its note says its k is half the k of papers
  that define it by the loss of the radical (Olmstead 1969, Andrieux 1970).
- `examples/literature/olmstead1969_dimerization/`: the case file states k₂ by loss
  (`rate_convention: loss`) and echem-lab reads it as k₂/2.

## How it is checked

- `tests/test_second_order_native.py::test_d3_olmstead_table_ii_peak_current_function`: the current
  function at ψ = 0.005, 0.1, 1, 6 and 24 within 0.5 %, and the peak potential within 1 mV where
  printed.
- `tests/test_second_order_native.py::test_d3_olmstead_table_iii_reverse_peak_ratio`: i_a/i_c at four
  values of ω within 0.02, with the extended cathodic baseline.
- `tests/test_literature_cases.py::test_case_reproduces_its_printed_row` for the rows of the case
  folder (planar column of Table II); `test_dimerization_case_carries_the_papers_k_by_loss` checks the
  factor 2.

## Notes

- p. 263, eq. 23: aτ = (nF/RT)(E_λ − E⁰) is negative for a reduction first, while Table III
  uses aτ = 4; the magnitude is meant.
- Table II prints no peak potential at ψ = 24 in the planar column.
- Only the planar column is used; the spherical columns and Table IV are not.
