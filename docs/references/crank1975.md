---
type: reference
key: crank1975
title: "The Mathematics of Diffusion"
authors: ["J. Crank"]
container: "The Mathematics of Diffusion, 2nd ed., Clarendon Press, Oxford"
year: 1975
pages: "ch. 9, pp. 160–202; §7.2.2, p. 107; §4.3.2, p. 47"
doi_note: "none (book); ISBN 0 19 853344 6 as printed"
tags: [diffusion, concentration-dependent-diffusion, kirchhoff-transformation, slab, textbook]
used_in: [echemlab/surface.py]
validated_by: [tests/test_film_transport.py::test_large_step_follows_the_boltzmann_similarity_solution, tests/test_film_routing.py::test_ca_of_a_nernstian_film_is_the_slab_series]
---

# Crank 1975

The standard monograph on the mathematics of diffusion, with solutions for constant and for
concentration-dependent diffusion coefficients in a plane sheet, cylinder and sphere, and the
numerical methods for the latter. echem-lab uses it for a film whose charge-transport
coefficient depends on the oxidised fraction, and for the slab solution that a thin film with a
fixed surface value reduces to.

## What echem-lab takes from it

- Eq. 7.24 (§7.2.2, p. 107): the transformation s = ∫₀^c D dc / ∫₀¹ D dc, used by Crank and Henry to
  improve the convergence of the iteration for concentration-dependent D. A footnote on the same
  page ascribes it to Kirchhoff (1894). echem-lab uses this Kirchhoff potential to carry the flux of
  its film: Φ(θ) = ∫D(s)ds / D(½).
- Chapter 9 (pp. 160–202): calculated results for variable diffusion coefficients. It treats
  D = D₀ exp(kC/C₀) for sorption and desorption (Figs. 9.9 and 9.10, pp. 172–173; Fig. 9.17,
  p. 181). echem-lab takes its exponential law for D(θ) between D_red and D_ox from this setting;
  the form is flagged as provisional in the code. No equation or figure of the chapter is used
  as a numerical target.
- Eq. 4.17 (§4.3.2, p. 47): the series solution for a sheet with a uniform start and equal
  surface concentrations, with the exponentials exp(−D(2n+1)²π²t/4l²). It is the closed form
  for a film with the surface concentration fixed and no flux at the far side (the symmetry
  plane), against which the film tests compare.

## Where in echem-lab

- `echemlab/surface.py` (module docstring and `_ExponentialLaw`): the film with state-dependent
  charge transport, the exponential law, and the Kirchhoff potential carrying the flux.

## How it is checked

- `tests/test_film_transport.py::test_large_step_follows_the_boltzmann_similarity_solution`:
  the film with D(θ) is compared with an independent similarity solution computed with SciPy
  (`_similarity_flux`); Crank's chapter 9 is named as the setting; the book is not the numerical
  reference. Crank and Henry's printed tables, for a linear law, are checked in
  `test_large_step_against_crank_henry_tables` ([crankhenry1949a](crankhenry1949a.md)).
- `tests/test_film_routing.py::test_ca_of_a_nernstian_film_is_the_slab_series`: a potential
  step on a Nernstian film from far below to far above E⁰ is compared with the series of
  eq. 4.17's slab.

## Notes

- Crank normalises s by the integral of D over the whole range, so that s runs from 0 to 1;
  echem-lab divides by D(½). Both are the same transform up to a constant factor.
- The exponential law is a choice of echem-lab's, provisional until the original papers on it
  are read; this book gives the method and the results for exponential D, not a rule for which
  D(θ) a redox film follows.
