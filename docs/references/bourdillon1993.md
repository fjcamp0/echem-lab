---
type: reference
key: bourdillon1993
title: "New insights into the enzymatic catalysis of the oxidation of glucose by native and recombinant glucose oxidase mediated by electrochemically generated one-electron redox cosubstrates"
authors: ["C. Bourdillon", "C. Demaille", "J. Moiroux", "J. M. Savéant"]
container: "Journal of the American Chemical Society"
volume: "115"
year: 1993
pages: "2–10"
doi: "10.1021/ja00054a001"
doi_note: "Crossref gives pages 1–10, counting the one-page editorial printed before the article; the article's running head reads 2–10. Crossref also writes \"enzymic\"; the title printed on p. 2 says \"Enzymatic\"."
tags: [voltammetry, solution, ec-prime, enzyme, catalysis, mediator, pseudo-first-order]
used_in: [examples/literature/bourdillon1993_gox/]
validated_by: [tests/test_literature_cases.py::test_case_reproduces_its_printed_row, tests/test_literature_cases.py::test_gox_case_rows_are_the_sigma_zero_plateau_of_their_k3, examples/literature/bourdillon1993_gox/]
---

# Bourdillon et al. 1993

Cyclic voltammetry of glucose oxidase with glucose, mediated by one-electron couples (ferrocene
derivatives and promazine, Table I) that the electrode oxidises and the reduced enzyme turns back.
The paper derives the CV of the whole enzyme cycle, gives a dimensionless working analysis, and
reports the mediator–enzyme rate constant k₃ against pH for three mediators.

## What echem-lab takes from it

- Eqs. 1–3 (pp. 2–3), the enzyme cycle, and eq. I (p. 3), the mediator's diffusion equation with the
  enzyme at steady state. Its first-order limit (p. 3), valid when glucose is in large excess and
  k₃[Q]/k₂ is small, is −d[Q]/dt = 2k₃C_E⁰[Q]: an EC′ with k′ = 2k₃C_E⁰.
- Eqs. II, III and VIII (p. 4): the parameters λ = (2k₃C_E⁰/v)(RT/F) and σ, and the plateau height;
  at σ → 0 the current function at the end of the sweep is λ^½.
- Conditions of Fig. 1 (p. 3: 2.7 µM enzyme, 0.08 V/s, 25 °C), E⁰ of the mediators vs SCE (Table I,
  p. 5), and the printed k₃ of three mediators against pH (captions of Fig. 3, p. 5, and Figs. 4–5,
  p. 6).
- The mediator's own wave without enzyme has the reversible peak function 0.446 (p. 4).

## Where in echem-lab

- `examples/literature/bourdillon1993_gox/`: the σ → 0 case as a one-electron mediator and one
  first-order step, with one row for each of nine printed k₃ (four, two and three for the three
  mediators) and one without enzyme. The enzyme and glucose are not species; their effect is the
  single rate constant.

## How it is checked

- `tests/test_literature_cases.py::test_case_reproduces_its_printed_row`: without enzyme the
  reversible wave, and for each k₃ row the current function at the end of the sweep equal to λ^½
  within 0.003.
- `tests/test_literature_cases.py::test_gox_case_rows_are_the_sigma_zero_plateau_of_their_k3`: each
  row's rate constant is 2k₃C_E⁰ and its target λ^½ for the printed k₃.

## Notes

- Out of reach, so not targets: eq. I with σ > 0 (a reductive half-reaction that saturates in
  glucose; echem-lab has no Michaelis–Menten step), and the two one-electron steps of the enzyme
  through the semiquinone (a second-order step takes at most one product). Table II (k₁, k₂) and the
  σ > 0 working curves have no case.
- Where the sweep is too short to reach the plateau (ferrocenecarboxylate at pH 5.6, λ = 0.095) the
  simulated value stays slightly above λ^½.
