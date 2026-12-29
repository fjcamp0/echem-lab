---
type: reference
key: noyes_whitney1897
title: "The rate of solution of solid substances in their own solutions"
authors: ["A. A. Noyes", "W. R. Whitney"]
container: "Journal of the American Chemical Society"
volume: "19"
year: 1897
pages: "930–934"
doi: "10.1021/ja02086a003"
doi_note: "the article starts in the lower half of p. 930, after the end of a preceding article, and ends at the top of p. 934; Crossref prints the title in capitals"
tags: [dissolution, solubility, rate-law, solid-state, mixed-model]
used_in: [echemlab/mixed.py, app_parts/mixed_form.py, docs/manual/03_simulate.md, docs/manual/13_mixed_models.md]
validated_by: [tests/test_mixed.py::test_dissolution_radiation_closed_form, tests/test_mixed.py::test_dissolution_keys_card_and_initial_state, tests/test_film_dissolution.py::test_keys_values_and_card, tests/test_batch.py::test_mixed_dissolution_yaml_round_trip]
---

# Noyes and Whitney 1897

A short experimental paper on how fast a slightly soluble solid dissolves in its own solution.
The authors turned bottles of water holding sticks of benzoic acid and of lead chloride at
25 °C, titrated the solution after fixed times, and tested whether the rate is proportional to
the distance from saturation. They conclude that it is.

## What echem-lab takes from it

- p. 932: the law dx/dt = C(S − x), with S the solubility (concentration of the saturated
  solution), x the concentration at time t and C a constant; the authors justify it by
  diffusion through a thin film of saturated solution around the solid. Its integrated form is
  also given there.
- p. 934: the summary of the finding, that the rate is proportional to the difference between
  the saturated concentration and the concentration of the solution ("a general one" is the
  authors' own claim from two substances).
- echem-lab uses only the form of the rate: a solid has unit activity, so its dissolution rate
  is set by the undersaturation S₀ − c(0) at the electrode and not by the amount left.
  The constant is echem-lab's k_dis (a heterogeneous rate constant, cm/s).

## Where in echem-lab

- `echemlab/mixed.py` (`Dissolution`, `DISSOLUTION_CITATIONS`): the surface state S_j dissolves at
  r = k_dis·(S₀ − c(0))·g(Γ_j), with the gate g switching it off when the solid is gone; the
  paper is among the citations that `mixed.describe` returns for any model that has a
  Dissolution.
- `app_parts/mixed_form.py`: the help text of the dissolution table names the law.
- Manual: `docs/manual/03_simulate.md` and `docs/manual/13_mixed_models.md`.

## How it is checked

- `tests/test_mixed.py::test_dissolution_radiation_closed_form`: the amount dissolved from an
  unlimited solid follows the closed form for a radiation (first-order flux) boundary, from
  kinetic to transport control.
- `tests/test_mixed.py::test_dissolution_keys_card_and_initial_state`: the description from
  `mixed.describe` cites this paper for a model with a Dissolution, and not for one without.
- `tests/test_film_dissolution.py::test_keys_values_and_card`: the same check for a film
  model with dissolution.
- `tests/test_batch.py::test_mixed_dissolution_yaml_round_trip`: the YAML of a mixed model
  carries `noyes_whitney1897`.

## Notes

- The paper's rate is in a stirred, well-mixed bulk; echem-lab puts the same driving
  difference at the boundary of a diffusion layer, which is the radiation condition of
  Carslaw and Jaeger. The paper does not state that boundary condition.
