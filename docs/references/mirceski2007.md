---
type: reference
key: mirceski2007
title: "Square-Wave Voltammetry: Theory and Application"
authors: ["V. Mirčeski", "Š. Komorsky-Lovrić", "M. Lovrić"]
container: "Monographs in Electrochemistry (series ed. F. Scholz), Springer, Berlin Heidelberg"
year: 2007
pages: "61–66"
doi: "10.1007/978-3-540-73740-7"
doi_note: "not printed; Crossref, built on the e-ISBN 978-3-540-73740-7 of the imprint page. Pages are those of sect. 2.5 used here."
tags: [square-wave-voltammetry, surface-voltammetry, quasi-reversible-maximum, rate-constant]
used_in: [echemlab/series.py, docs/manual/06_series.md, docs/manual/11_methods_references.md, docs/manual/12_known_limitations.md]
validated_by: [tests/test_pulse_techniques.py::test_pt14_eq_2_97_at_25_increments_reproduces_table_2_3, tests/test_pulse_techniques.py::test_pt14_quasireversible_maximum_of_a_layer]
---

# Mirčeski, Komorsky-Lovrić and Lovrić 2007

A monograph on square-wave voltammetry. Section 2.5 treats a surface reaction of an immobilised
couple: the integral equation for the current, its numerical solution, the dimensionless
kinetic parameter ω = k_sur/f, and the quasi-reversible maximum of the net peak current
against log ω. A table gives the value of ω at that maximum for a range of transfer
coefficients and amplitudes.

## What echem-lab takes from it

- Eq. 2.97 (p. 61): the numerical solution of the surface integral equation, a recursion over
  the current of earlier increments. The book's sum is written for 25 increments per
  half-period (p. 9), so the 50 in the formula is twice that.
- Fig. 2.41 (p. 62): the net voltammograms against ω; the net peak current is a parabolic
  function of log ω (p. 62), drawn in Fig. 2.43 (p. 64).
- p. 65 and eq. 2.98: the maximum sits near ω ≈ 1, and k_sur = ω_max·f_max gives the standard
  rate constant from the frequency of the maximum.
- Table 2.3 (printed p. 66): ω_max for α_a = 0.1 to 0.9 (rows) and nE_sw = 15, 25, 30, 40,
  50 mV (columns), with simulation conditions stated as the same as Fig. 2.41, whose caption
  gives ΔE = 5 mV. At α_a = 0.5 it reads 1.19 at 25 mV and 0.88 at 50 mV. These two entries
  are the only ones echem-lab compares against; the whole table equals Lovrić's Table II.3.3
  read at α = 1 − α_a (see lovric2010).
- Table 2.4 (p. 66) averages ω_max over α_a for each amplitude; echem-lab does not use it.

## Where in echem-lab

- `echemlab/series.py` (`qr_maximum`): the docstring names this table next to Lovrić 2010 as the
  source of the quasi-reversible maximum that the function locates (parabola through the
  largest point of Δi_p/f against log f and its neighbours).
- `echemlab/series.py` (comment above `LOVRIC_KAPPA_MAX`): records that echem-lab's exact layer
  peaks about 2.5 % below the tabulated 0.88 under this book's sampling.
- Manual: `docs/manual/06_series.md` (k_s of an adsorbed couple), `docs/manual/11_methods_references.md`
  (row "SWV quasi-reversible maximum"), `docs/manual/12_known_limitations.md`.

## How it is checked

- `tests/test_pulse_techniques.py::test_pt14_eq_2_97_at_25_increments_reproduces_table_2_3`:
  eq. 2.97 at 25 increments per half-period, ΔE = 5 mV, α_a = 0.5, reproduces the table's 0.88
  and 1.19 within 0.005 (the test notes values 0.8807 and 1.1910), so the table carries the
  book's own step scheme.
- `tests/test_pulse_techniques.py::test_pt14_quasireversible_maximum_of_a_layer` (slow):
  on a grid of ω around the table value, sampled as the book does (mean over the last 1/25
  of each pulse), the exact layer model peaks at 0.8581 and 1.1602 (held to 1e-4), and
  echem-lab's simulated layer within 1e-3 of it. That is 2.5 % below the table; the test
  above ties the table to the book's 25-increment scheme.

## Notes

- Only the α_a = 0.5 row at 25 and 50 mV is compared; the other entries of Table 2.3 are
  not checked against echem-lab.
- The table is for a Butler–Volmer couple on a layer without interactions (p. 61).
