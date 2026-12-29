---
type: reference
key: wopschall1967
title: "Effects of adsorption of electroactive species in stationary electrode polarography"
authors: ["R. H. Wopschall", "I. Shain"]
container: "Analytical Chemistry"
volume: "39"
year: 1967
pages: "1514–1527"
doi: "10.1021/ac50156a018"
tags: [voltammetry, adsorption, langmuir, mixed-surface-solution, flux-balance]
used_in: [echemlab/mixed.py]
validated_by: [tests/test_mixed.py::test_card, tests/test_batch.py]
---

# Wopschall and Shain 1967

The paper treats reversible charge transfer, O + ne⁻ ⇌ R, in linear-sweep and cyclic
voltammetry when the reactant, the product or both adsorb on the electrode following a
Langmuir isotherm, with semi-infinite planar diffusion. It sets up the boundary problem, solves
it numerically, and reports how the peak shape, a pre-peak or post-peak, and the peak current
depend on the adsorption strength and on the surface coverage.

## What echem-lab takes from it

- Eq. 7 (p. 1515): the flux balance at the electrode, in which the diffusive flux of each
  species is shared between the electron transfer and the change of its adsorbed amount. It
  is the coupling pattern for the mixed surface–solution model.
- Eqs. 8–9 (p. 1515): the Langmuir isotherm for the adsorbed amount. echem-lab does not impose
  the isotherm; it lets the exchange run at finite rates, which reduces to it at equilibrium.

Only the structure of the coupling is taken. The paper's solutions (pre-peaks, Tables I–IV)
are not used.

## Where in echem-lab

- `echemlab/mixed.py`: at `x = 0` the flux into a dissolved species is the heterogeneous flux
  minus the uptake by the surface states, "generalised" to rate laws
  `k_ads·c(0)·(Γ_max − ΣΓ) − k_des·Γ_j`. The paper is listed in `MIXED_CITATIONS`
  under `wopschall1967` and in the model's assumptions.
- Manual: `docs/manual/13_mixed_models.md` (§13.2, uptake, release and dissolution).

## How it is checked

- `tests/test_mixed.py::test_card`: the model card of a mixed model cites `wopschall1967`.
- `tests/test_batch.py`: its manifest and card assertions cite `wopschall1967`; again only a
  citation check.
- No test compares a simulated curve with the paper's numerical results, so the numbered
  tables are not a validation target here.

## Notes

- Eq. 13 (p. 1515) as printed lacks a closing parenthesis; the intended prefactor is
  `−1/√(πD_R)`. Not used.
