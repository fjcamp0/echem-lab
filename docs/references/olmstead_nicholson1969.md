---
type: reference
key: olmstead_nicholson1969
title: "Cyclic voltammetry theory for the disproportionation reaction and spherical diffusion"
authors: ["M. L. Olmstead", "R. S. Nicholson"]
container: "Analytical Chemistry"
volume: "41"
year: 1969
pages: "862–864"
doi: "10.1021/ac60275a004"
related: ["M. L. Olmstead, R. G. Hamilton, R. S. Nicholson, Theory of cyclic voltammetry for a dimerization reaction initiated electrochemically, Anal. Chem. 41 (1969) 260–267, doi:10.1021/ac60271a032 (companion: the dimerization paper whose rate-constant convention this one is read with)"]
tags: [voltammetry, solution, disproportionation, disp, second-order, working-curve]
used_in: [echemlab/literature.py, examples/literature/olmstead_nicholson1969_disp/]
validated_by: [tests/test_literature_cases.py::test_case_reproduces_its_printed_row, examples/literature/olmstead_nicholson1969_disp/]
---

# Olmstead and Nicholson 1969

A three-page correspondence that extends the cyclic-voltammetry theory of an electron transfer
followed by a second-order step to the disproportionation 2R → O + Z, with the planar and spherical
cases. It tabulates the peak current function and peak potential against ψ = k₂C*/a.

## What echem-lab takes from it

- Scheme (I) and eqs. 2–3 and 7 (p. 862): the reaction 2R → O + Z with rate constant k₂, and the
  kinetic parameter ψ = k₂C_O*/a.
- Table III (p. 864), planar column (ρ = 0): the peak current function and n(E⁰ − E_p) at seven values
  of ψ from 0.005 to 24.

## Where in echem-lab

- `examples/literature/olmstead_nicholson1969_disp/`: the DISP scheme (A + e⁻ ⇌ B, B ⇌ C,
  B + C → A + D) in its DISP2 regime, with B ⇌ C at equilibrium. B is then lost at 2k_dK[B]², which
  is the paper's reaction with k₂ = 2k_dK. The scheme and its two limits come from Bard, Faulkner and
  White, *Electrochemical Methods*, 3rd ed. (Wiley, 2022), §13.3.7, not from this paper.
- `echemlab/literature.py`: the observable `E0_minus_Ep_n_mV` is n(E⁰ − E_p) in the form this paper
  prints.

## How it is checked

- `tests/test_literature_cases.py::test_case_reproduces_its_printed_row` for the seven rows of the
  case folder: the current function within 0.004 and n(E⁰ − E_p) within 1 mV.

## Notes

- The paper does not say how k₂ is defined. echem-lab's own simulations of the case (see its README)
  reproduce Table III within about 0.1 mV and 0.001 when k₂ is read by the loss of R, and miss it by
  up to 6.6 mV and 0.06 when read as the rate of reaction. The case therefore uses the loss reading,
  as in the dimerization paper of the same authors (`olmstead1969`).
- p. 864, Table III: one spherical-column value (ρ × 10⁴ = 6.25, ψ = 0.325) is out of line with its
  neighbours. Only the planar column is used.
- Tables I, II and IV (pp. 863–864) are not used.
