---
type: reference
key: miles_compton2000
title: "Simulation of Square-Wave Voltammetry: EC and ECE Electrode Processes"
authors: ["A. B. Miles", "R. G. Compton"]
container: "The Journal of Physical Chemistry B"
volume: "104"
year: 2000
pages: "5331–5342"
doi: "10.1021/jp0006882"
tags: [square-wave, voltammetry, solution, ec-mechanism, ece-mechanism, finite-difference]
used_in: [echemlab/literature.py, docs/manual/08_literature_cases.md]
validated_by: []
---

# Miles and Compton 2000

A finite-difference simulation of square-wave voltammetry at a planar, uniformly accessible electrode
for an EC reaction (OX ⇌ C after the electron transfer) and an ECE reaction (the product C is oxidised
too), with Nernstian couples and the reduced form alone at the start. It reports the net peak height,
width and position against the rate of the chemistry and, for EC, the equilibrium constant.

## What echem-lab takes from it

- The waveform and its conventions (Fig. 1, p. 5331; sampling and eq. 19, p. 5334; conditions, p. 5338):
  amplitude, step, pulse duration, currents sampled at the end of each half-cycle, net current as the
  forward minus the reverse one.
- The dimensionless net peak ΔI_DL,p of eq. A1 (p. 5341), normalised with the square-wave period
  τ = 2t_p.

## Where in echem-lab

- `echemlab/literature.py` (`_measure_pulse`): the observables `Ep_mV`, `W_half_mV` and `dI_DL_p`, the
  last scaled as in eq. A1; defined in [chapter 8](../manual/08_literature_cases.md) of the manual.

## How it is checked

- No public test: the literature cases built on this paper's figures read their targets off the
  figures, and digitised data are not published with echem-lab.

## Notes

- echem-lab reads E_p on the staircase axis, where a reversible net peak lies 0.45 mV past E⁰′ in the
  scan direction; the paper's curves start at zero.
- Not used in echem-lab's code: the EC and ECE results of the figures, and the approximate analytical
  solution of the appendix (eqs. A2–A4).
