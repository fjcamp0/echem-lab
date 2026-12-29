---
type: reference
key: zhao_luong1993
title: "Bioelectrocatalysis of a water-soluble tetrathiafulvalene–2-hydroxypropyl-β-cyclodextrin complex"
authors: ["S. Zhao", "J. H. T. Luong"]
container: "Analytica Chimica Acta"
volume: "282"
year: 1993
pages: "319–327"
doi: "10.1016/0003-2670(93)80217-9"
tags: [tetrathiafulvalene, mediator, solubility, bioelectrocatalysis]
used_in: [echemlab/mixed.py, docs/manual/03_simulate.md, tests/test_mixed.py]
validated_by: []
---

# Zhao and Luong 1993

An experimental paper on tetrathiafulvalene (TTF) as a mediator for enzyme electrodes. Free TTF
is almost insoluble in water, so the authors dissolve it as an inclusion complex with
2-hydroxypropyl-β-cyclodextrin, characterise the complex by cyclic voltammetry, and use it as a
homogeneous mediator for glucose, xanthine and lactate oxidases and for NADH. Context only for
echem-lab: the paper supplies the order of magnitude of the aqueous solubility that echem-lab
gives its neutral mediator Med.

## What echem-lab takes from it

- p. 319 and p. 324: the solubility of free TTF in aqueous solution is very low, about
  1 mg L⁻¹ (stated in the introduction on p. 319 and again in the electrocatalysis section on
  p. 324). At the molar mass of TTF (204.3 g mol⁻¹, not given in the paper) this is about
  4.9 µM, which echem-lab rounds to S₀ ≈ 5 µM for the neutral mediator in
  its example of a dissolving solid.

The paper gives the solubility only as a mass concentration and without a temperature for that
figure; the molar value is echem-lab's conversion.

## Where in echem-lab

- `echemlab/mixed.py` (module docstring): S₀ ≈ 5 µM for the neutral mediator in water, as the
  example of a solubility law.
- `docs/manual/03_simulate.md` (the dissolution example of a mixed model): a neutral
  mediator Med with a solubility of about 5 µM in water dissolves from S0 while Med⁺ is
  released from S1.

## How it is checked

- Nothing is checked against it. The value is an input, not a target: `tests/test_mixed.py`
  uses 5 µM as the solubility in its dissolution tests (for example
  `test_dissolution_radiation_closed_form`), whose targets are closed forms of their own.

## Notes

- The paper's own experiments use the cyclodextrin complex, not free TTF; the solubility
  figure is background, stated without a measurement of its own.
- On p. 324 a TTF-saturated solution shows the catalytic activity of a complex solution with
  0.015 mM TTF, about three times the 4.9 µM of 1 mg L⁻¹; the 5 µM is an order of magnitude,
  not a measured value.
