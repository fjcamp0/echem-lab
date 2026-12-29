---
type: reference
key: andrieux1980
title: "Electron transfer through redox polymer films"
authors: ["C. P. Andrieux", "J. M. Savéant"]
container: "Journal of Electroanalytical Chemistry and Interfacial Electrochemistry"
volume: "111"
year: 1980
pages: "377–381"
doi: "10.1016/S0022-0728(80)80058-1"
tags: [redox-film, charge-transport, diffusion, butler-volmer, voltammetry, finite-film]
used_in: [echemlab/notation.py, echemlab/surface.py, echemlab/films.py, echemlab/mixed.py, app_parts/sidebar.py, app_parts/about.py]
validated_by: [tests/test_film_kinetics.py::test_andrieux_saveant_fig3_right, tests/test_film_kinetics.py::test_fast_boundary_is_todays_nernstian_film, tests/test_film_kinetics.py::test_thin_film_is_the_kinetic_layer]
---

# Andrieux and Savéant 1980

A five-page note on a polymer film of redox centres on a platinum electrode. The authors explain
the change of the voltammogram with scan rate, from a surface-like wave to a diffusion-like one, by
electron hopping between centres. Centres sit in planes a distance Δx apart, neighbouring planes
exchange electrons with one rate constant, and the plane-by-plane rate equations are the
finite-difference form of Fick's second law. Charge transport through the film is therefore
diffusion with an apparent coefficient, inside a finite space with no flux at the outer side. They
state the boundary-value problem for a Nernstian and for a Butler–Volmer electrode/film interface,
plot simulated voltammograms (Figs. 2 and 3), and estimate the transport coefficient of their film.
None of the paper's equations is numbered.

## What echem-lab takes from it

The relations are unnumbered. echem-lab's comments label them R1 to R10 in reading order.

- Hopping as diffusion (pp. 378–379, R2 to R6): the apparent diffusion coefficient is
  D = k·Γ⁰·Δx². As printed on p. 379 the relation lacks the factor Δx² (a misprint, see Notes).
- The film problem (p. 379, R7 and R8): diffusion in 0 < x < δ for both redox states, uniform start,
  no flux at x = δ.
- The Nernstian interface (p. 379, R9): the ratio of the two forms at x = 0 follows the potential.
  This is the boundary that echem-lab's Nernstian film already had.
- The kinetic interface (p. 379, R10): at x = 0 the flux into the film follows a Butler–Volmer rate
  law with the standard rate constant k_s. This is the boundary echem-lab adds for a film with
  finite k_s.
- The dimensionless thickness W = δ·(Fv/RTD)^½ (p. 379) and the rate parameter
  Λ = k_s·(RT/FDv)^½. In echem-lab's notation w = nFvτ/RT with τ = δ²/D, so w = W² for one electron.
- Fig. 3, right panel (p. 380): the quasi-reversible film at W = 10.4 and Λ = 1, 0.1 and 0.01.

## Where in echem-lab

- `echemlab/surface.py` (`SURFACE_CITATIONS["andrieux_saveant1980"]`, the film boundary of
  `_KineticFilm`): the electrode/film boundary is a conductance in series with the first film cell;
  the diffusion flux of each state into the film equals its net production by the couples' rates at
  the boundary values. A rate κ = k_s·τ going to infinity gives the Nernstian film.
- `echemlab/films.py` (`make_film_block`) and `echemlab/mixed.py`: the film as a boundary block of
  the native solver, alone or with solution species.
- `app_parts/sidebar.py`, `app_parts/about.py`: the help text states that in a finite film the rate
  acts at the electrode/film boundary after this paper. `docs/manual/11_methods_references.md` lists
  the finite-film row with R10 as the rate-law boundary.

## How it is checked

- `tests/test_film_kinetics.py::test_andrieux_saveant_fig3_right`: a shape check against the
  quasi-reversible panel at W = 10.4, mirrored to an oxidation (symmetric at α = ½). The paper
  states no transfer coefficient; the test takes α = ½. The reference values are the peak heights
  and the forward peak position of an independent numerical solution of R7 to R10 with that α, which
  reproduces the printed panel only approximately. The tolerances are 0.01 on the normalised peak
  currents and 0.2 RT/F on the forward peak position. It is not a precision check against the paper.
- `tests/test_film_kinetics.py::test_fast_boundary_is_todays_nernstian_film` and
  `tests/test_film_kinetics.py::test_thin_film_is_the_kinetic_layer`: the limits of the boundary
  (κ → ∞ is the Nernstian film, w → 0 is the kinetic layer) that any implementation of R10 must
  meet.
- `tests/test_film_dissolution.py`: a film model's citation list includes this paper.

## Notes

- Misprints in the original (p. 379): R6 prints D = k·Γ⁰ for D = k·Γ⁰·Δx². On p. 380 the header of
  Fig. 3 prints δ/(Fv/RTD)^½ where δ·(Fv/RTD)^½ is meant.
- The printed W labels of Fig. 2 and of the left panel of Fig. 3 do not reproduce the curves; the
  cause is unresolved. The right panel does, approximately. echem-lab does not validate against
  those labels.
- The paper's k_s is an interfacial rate constant in cm s⁻¹, echem-lab's k⁰. echem-lab's film
  boundary uses k_s = k⁰/d in s⁻¹, so the paper's Λ is echem-lab's κ/√w with κ = k_s·τ.
- The paper's own estimate of D, the centre spacing and k′ for its film is not used.
