---
type: reference
key: anson1964
title: "Application of Potentiostatic Current Integration to the Study of the Adsorption of Cobalt(III)–(Ethylenedinitrilo)tetraacetate on Mercury Electrodes"
authors: ["F. C. Anson"]
container: "Analytical Chemistry"
volume: "36"
year: 1964
pages: "932–934"
doi: "10.1021/ac60210a068"
doi_note: "not printed; from Crossref, whose title has a stray parenthesis after Ethylenedinitrilo (title as printed on p. 932)"
tags: [chronocoulometry, adsorption, double-layer-charge, anson-plot]
used_in: [echemlab/series.py, docs/manual/06_series.md, docs/manual/11_methods_references.md]
validated_by: [tests/test_anson_series.py::test_record_and_api_run_series_carry_the_anson_block]
---

# Anson 1964

A two-page letter that applies potentiostatic current integration, now called chronocoulometry, to a
reactant adsorbed on a hanging mercury drop. The charge after a potential step is plotted against
the square root of time. The paper prints no equation; the technique itself is that of its refs. 2
and 3 (p. 934): Christie, Lauer, Osteryoung and Anson, Anal. Chem. 35 (1963) 1979, and a paper by
Christie, Lauer and Osteryoung then in press in J. Electroanal. Chem.

## What echem-lab takes from it

- The reading of the plot (p. 933): the intercept on the charge axis, above the double-layer
  charge, is diagnostic of an adsorbed reactant and gives the amount adsorbed. echem-lab's
  Γ_Anson is the same reading.
- The double-layer charge is measured from the same step in supporting electrolyte alone (p. 932),
  which makes Γ slightly low because the capacity is probably highest without the reactant (p. 934).
  echem-lab sets Q_dl from the double-layer capacitance the run was simulated with, so that error
  does not arise.
- The slope is proportional to the bulk concentration (p. 933).
- The case of a species both dissolved and adsorbed, with an approximate isotherm from the
  intercept against concentration (p. 933). echem-lab leaves this case out of the Series tab and
  says so in the known limitations.

The closed forms echem-lab compares against (slope, intercept) come from Bard, Faulkner and White
2022, eq. 6.6.2 (p. 296), not from this paper.

## Where in echem-lab

- `echemlab/series.py` (`ANSON_SOURCE`, written into the manifest by `anson_record`): cites the
  closed form to Bard and the application to this letter, p. 933.
- `echemlab/series.py` (`anson_line`): Γ_Anson = (intercept − Q_dl)/nFA, signed so the step's own
  direction is positive, from the least-squares line of q against t^½.
- `docs/manual/06_series.md` (6.5.1) and `docs/manual/11_methods_references.md` (Anson line row):
  say what the letter gives and that it prints no equation.

## How it is checked

- `tests/test_anson_series.py::test_record_and_api_run_series_carry_the_anson_block`: the manifest's
  `closed_form` text names eq. 6.6.2 and Anson 1964. No figure or number of this letter is used as
  a test target; the series tests compare echem-lab against eq. 6.6.2 and the layer's own
  relaxation.

## Notes

- The letter never uses the word chronocoulometry; it says potentiostatic current integration.
- It gives no rule for which points enter the line. echem-lab's window (every point after the
  first, with an advised start) is its own choice.
