---
type: reference
key: dragu_buda2007
title: "Basic discretisation techniques used in cyclic voltammetry numerical simulations. Comparisons and practical aspects"
authors: ["D. Dragu", "M. Buda"]
container: "Revue Roumaine de Chimie"
volume: "52"
year: 2007
pages: "577–585"
doi_note: "none assigned; a Crossref search by title finds no record. Issue 6."
tags: [cyclic-voltammetry, discretisation, convergence, time-grid, validation]
used_in: [echemlab/convergence.py]
validated_by: []
---

# Dragu and Buda 2007 (context only)

A comparison of explicit, Laasonen implicit and Crank–Nicolson discretisations, on equal and
unequal space grids and with the box method, for the cyclic voltammetry of a one-electron
couple. The simulations are compared with experimental voltammograms of
Co(bipyridine)₃²⁺/³⁺ at five scan rates (150 to 350 mV/s; the 300 mV/s curve is used for the
accuracy tables).

## What echem-lab takes from it

- Table 5 (printed p. 583): for the exponential-grid Laasonen scheme, the number of time points
  per semicycle N_P is raised from 100 to 100 000 (the space nodes N_X, an outcome of the
  scheme, go from 31 to 65). The peak-current difference from the experiment goes from −0.3 %
  to +3.2 % and settles there; the peak potential difference goes from +4.5 % to −0.8 %.
  The reference I_p is 2.2015 µA (p. 580). The coarsest run is thus closer to the experiment in
  peak current than the converged one (not in peak potential), which is the point echem-lab
  makes: agreement with an experiment does not show that a run has converged.
- p. 582: the authors take N_P = 500 as a working compromise and see little gain above about
  2000.

## Where in echem-lab

- `echemlab/convergence.py` (module docstring): cites Table 5 for the statement that
  agreement with an experiment does not show convergence. The convergence check itself compares a
  run with a finer one and uses no number from the paper.

## How it is checked

- No test takes a number from this paper; it is cited as context for the wording of the check.

## Notes

- Table 5 refines the time mesh directly and the space mesh only through the scheme's
  rule, with MDC = 5 and β = 0.1 held. The abstract and the text do not describe the trend as
  a convergence study.
