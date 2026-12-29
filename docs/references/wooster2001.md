---
type: reference
key: wooster2001
title: "Resistance transitions detected by analysis of the voltammetry of tetrathiafulvalene microparticles adhered to electrode surfaces under conditions of dynamic resistance compensation"
authors: ["T. J. Wooster", "A. M. Bond", "M. J. Honeychurch"]
container: "Electrochemistry Communications"
volume: "3"
year: 2001
pages: "746–752"
doi: "10.1016/S1388-2481(01)00254-5"
doi_note: "not printed in the paper; from the PII on p. 746, confirmed on Crossref"
tags: [uncompensated-resistance, solid-state-voltammetry, resistance-transition, test-parameters, context]
used_in: [tests/test_ru_law_core.py, tests/test_ru_law_surface.py]
validated_by: []
---

# Wooster, Bond and Honeychurch 2001 (context only)

The authors use a potentiostat that measures the uncompensated resistance `R_u` at every step
of a staircase voltammogram and corrects the potential on the fly. On microcrystals of an
organic solid cast on glassy carbon they find that `R_u` depends on potential: the solid is
resistive when neutral and drops to nearly the bare-electrode value once it is oxidised to a
conducting salt.

## What echem-lab takes from it

- Fig. 4(a) (p. 749; graph-read, approximate): `R_u` falls from about 300 Ω
  (neutral solid) to about 150 Ω (oxidised salt) over the oxidation wave. These two numbers
  size the resistance step in the tests of the potential-dependent `R_u` law.
- p. 748: the working electrode is a glassy-carbon disc of 7.21 mm² (7.2 mm² in the figure
  captions). This is the electrode area used in those tests.

No equation of the paper is implemented.

## Where in echem-lab

- `tests/test_ru_law_core.py`: the sigmoidal resistance law of the thin-layer and thick-film
  cases (300 → 150 Ω), and the area constant `AREA` (7.2 mm²).
- `tests/test_ru_law_surface.py`: the same `AREA`.

## How it is checked

- Nothing is compared with the paper; the numbers only make the test cases realistic. The
  `R_u` law itself is tested against independent integrations.

## Notes

- The DOI is not printed in the paper; it follows from the PII on its first page (p. 746) and
  resolves on Crossref.
- The resistances are graph-read, so they are approximate.
