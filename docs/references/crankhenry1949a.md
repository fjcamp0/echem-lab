---
type: reference
key: crankhenry1949a
title: "Diffusion in media with variable properties. Part I. The effect of a variable diffusion coefficient on the rates of absorption and desorption"
authors: ["J. Crank", "M. E. Henry"]
container: "Transactions of the Faraday Society"
volume: "45"
year: 1949
pages: "636–650"
doi: "10.1039/tf9494500636"
tags: [diffusion, concentration-dependent-diffusion, sorption, desorption, slab, numerical-tables]
used_in: [tests/test_film_transport.py]
validated_by: [tests/test_film_transport.py::test_large_step_against_crank_henry_tables]
---

# Crank & Henry 1949, Part I

Numerical sorption and desorption curves for a plane sheet whose diffusion coefficient
depends on the concentration of the penetrant. The authors compute them by a similarity
solution at early times and by finite differences on half the sheet afterwards, and print
the times at which the sheet has taken up or lost each tenth of its final amount. Chapter 9
of Crank's *The Mathematics of Diffusion* (1975) grew out of this work.

## What echem-lab takes from it

- Eq. 28 (p. 640): D = D₀(1 + ac), with c the concentration relative to the surface value
  and D₀ the coefficient at c = 0.
- Tables I and II (p. 641): D₀t/l² at M_t/M_∞ = 0.1, 0.2, …, 0.9 for a = 10, 7.5, 4.8, 2.5
  and 0, for absorption (Table I) and desorption (Table II). The sheet has thickness 2l and
  both faces are held at the new surface concentration. a = 0 is the constant-coefficient
  series, printed alongside. Table II prints nothing past 0.6 or 0.7 for a > 0.
- p. 638: the accuracy the authors claim, "less than 5 in the third decimal place".

echem-lab's engine uses none of these values. Its film has an exponential D(θ), not this
law. The test adds the linear law to the film for the comparison and leaves the engine as
it is.

## How it is checked

- `tests/test_film_transport.py::test_large_step_against_crank_henry_tables`: a large
  Nernstian potential step on a film fixes θ at the electrode, and the film's far face
  carries no flux, so the film is half of the paper's sheet (θ = c, film thickness = l).
  Absorption is an oxidation step and desorption a reduction step. The film reaches each
  tenth at the printed D₀t/l² to within 5 × 10⁻³, the paper's own accuracy; the largest
  departure is 4.9 × 10⁻³ (Table I, a = 4.8). The printed a = 0 column itself departs from
  the exact series by up to 2.2 × 10⁻³ (0.565 against 0.5672 at M_t/M_∞ = 0.8; 0.124 against
  0.1257 at 0.4), read on the page render of p. 641, 2026-12-29.

## Notes

- Five Table II entries lie 0.008–0.028 (4–14 %) above what the film gives: a = 4.8 at M_t/M_∞ = 0.6
  and 0.7 (printed 0.131, 0.198; film 0.113, 0.170), and a = 2.5 at 0.5, 0.6 and 0.7
  (printed 0.120, 0.166, 0.241; film 0.106, 0.158, 0.232). An independent solver in the
  test (uniform finite volumes, no echem-lab code) agrees with the film there to 10⁻³, so
  the test holds those five entries to the independent solver, not to the print. The
  printed a = 2.5 column also rises unevenly (steps 0.054, 0.046, 0.075).
- The values were read on the page renders. A text-layer transcription of this scan
  scrambles the table columns.
