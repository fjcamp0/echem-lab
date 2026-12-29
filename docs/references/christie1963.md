---
type: reference
key: christie1963
title: "Determination of Charge Passed Following Application of Potential Step in Study of Electrode Processes"
authors: ["J. H. Christie", "G. Lauer", "R. A. Osteryoung", "F. C. Anson"]
container: "Analytical Chemistry"
volume: "35"
year: 1963
pages: "1979"
doi: "10.1021/ac60205a003"
tags: [chronocoulometry, potential-step, adsorption, anson-plot]
used_in: [echemlab/series.py, docs/manual/06_series.md, docs/manual/11_methods_references.md]
validated_by: []
---

# Christie, Lauer, Osteryoung and Anson 1963

A one-page letter that proposes measuring the charge passed after a potential step, instead of the
current, to study electrode reactions. It integrates the current of a step for an electrode reaction
with finite forward and back rate constants (Gerischer and Vielstich's current, eq. 1), shows that
the charge plotted against t^½ becomes a straight line with a characteristic intercept, and says the
intercept would also reveal an adsorbed reactant. It reports no experimental data; it announces that
a full account will follow.

## What echem-lab takes from it

- Eq. 11 (p. 1979): for a step to a diffusion-limited current, the charge grows as t^½ and the
  plot passes through the origin. The slope is the integral of the Cottrell current, 2nFAc√D/√π,
  which is the diffusion term echem-lab compares its Anson line with.
- Eq. 9 (p. 1979): with finite electrode kinetics the plot has an intercept on the t^½ axis, and
  it vanishes as the step grows.
- Text after eq. 11 (p. 1979): an adsorbed reactant gives a positive intercept on the charge
  axis for steps large enough to make the kinetic term negligible. This is the reading echem-lab's
  Γ_Anson uses.

The letter does not print the expression echem-lab cites for the closed form of the charge
(diffusion term plus double-layer charge plus nFAΓ); that is Bard, Faulkner and White 2022,
eq. 6.6.2, p. 296.

## Where in echem-lab

- `echemlab/series.py` (`ANSON_SOURCE`, written into the manifest by `anson_record`): names the
  letter as the origin of the technique.
- `echemlab/series.py` (`anson_line`): the least-squares line of q against t^½ and the Γ read
  from its intercept.
- `docs/manual/06_series.md` (6.5.1) and `docs/manual/11_methods_references.md` (Anson line
  row): the method is attributed to this letter and to Anson 1964.

## How it is checked

- No test targets a number of this letter. `tests/test_anson_series.py` checks the Anson line
  against Bard's eq. 6.6.2 and against the layer's own relaxation; its manifest test
  (`test_record_and_api_run_series_carry_the_anson_block`) checks the source text, which names
  Bard and Anson 1964, not this letter.

## Notes

- Only the Q-versus-t^½ technique is used. The double-step chronocoulometry the manual
  says echem-lab does not offer is a later paper (Christie, Osteryoung and Anson,
  J. Electroanal. Chem. 13 (1967) 236), not this letter.
- The letter is correspondence: its content is two equations of the step response and a
  qualitative statement, so it is context for the method, not a source of values.
