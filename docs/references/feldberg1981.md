---
type: reference
key: feldberg1981
title: "Optimization of explicit finite-difference simulation of electrochemical phenomena utilizing an exponentially expanded space grid. Refinement of the Joslin–Pletcher algorithm"
authors: ["S. W. Feldberg"]
container: "Journal of Electroanalytical Chemistry"
volume: "127"
year: 1981
pages: "1–10"
doi: "10.1016/S0022-0728(81)80462-7"
doi_note: "Crossref also registers 10.1016/0368-1874(81)87216-4 for the same article; that record carries the subtitle, the other omits it"
tags: [simulation, finite-difference, expanding-grid, mesh, cottrell]
used_in: [echemlab/solution.py]
validated_by: [tests/test_core_weights.py::test_a1_cottrell_at_the_default, tests/test_core_weights.py::test_a2_cottrell_profile]
---

# Feldberg 1981

A refinement of the exponentially expanding space grid for explicit finite-difference simulation of
planar diffusion. Box widths grow by a constant factor away from the electrode. The author derives
the coefficients from a flux balance written directly in the space coordinate, treats the first box
and the electrode plane separately, and tests the scheme against the Cottrell current, the
error-function profile and a catalytic mechanism, with flux errors below 0.1 %.

Context only: echem-lab solves the diffusion problem with its own weights on an expanding grid; the
paper is cited for the grid form and, beside a textbook and Soft Potato, for the size of the domain.

## What echem-lab takes from it

- Eq. 3 (p. 2): the distance of the outer face of box i on a geometrically expanding grid,
  `x_i = Δx(e^(βi) − 1)/(e^β − 1)`. In the paper the concentration points sit at the box centres
  (eq. 7, p. 3); echem-lab puts its nodes on the eq. 3 positions, with `γ = e^β`.
- Eq. 25 (p. 5): the number of boxes that puts the outer boundary at or beyond `6√(D·t_max)`, a
  criterion the paper takes from Joslin and Pletcher.

## Where in echem-lab

- `echemlab/solution.py` (`DOMAIN_FACTOR`, `_mesh`): the nodes follow a geometric law with the
  domain length `6·√(D_max·t_max)`; the comment on `DOMAIN_FACTOR` cites this paper beside the
  textbook of Compton, Laborda and Ward.
- Manual: `docs/manual/11_methods_references.md` (rows "Expanding grid" and the reference list).

## How it is checked

- `tests/test_core_weights.py::test_a1_cottrell_at_the_default`: the current on the default mesh
  against the Cottrell current, within 5e-5 relative at every output after the step. This tests the
  mesh as a whole, not the paper's coefficients.
- `tests/test_core_weights.py::test_a2_cottrell_profile`: the concentration profile against
  c*·erf(x/2√(Dt)) at 0.1 and 1 s, within 1e-3 of c*.

## Notes

- The grid expansion limit (β ≤ 0.5), the first-box rule and the electrode boundary of the
  paper belong to its explicit scheme and are not used.
- Eq. 15 (p. 4) prints an exponent `i − ¼` where `i − 5/4` follows. Not used.
