---
type: reference
key: scholz2005_miscibility
title: "Electrochemistry of Immobilized Particles and Droplets"
authors: ["F. Scholz", "U. Schröder", "R. Gulaboski"]
container: "Springer, Berlin Heidelberg (section 5.11.6, Redox Mixed Phases and Miscibility Gaps)"
year: 2005
pages: "171–178"
doi: "10.1007/b137048"
doi_note: "DOI of the whole book (Crossref); ISBN 978-3-540-22005-3 (print), 978-3-540-26190-2 (online). Section 5.11.6 has no DOI of its own."
tags: [phase-transition, miscibility-gap, insertion-solid, hysteresis, frumkin-isotherm]
used_in: [echemlab/surface.py, echemlab/mixed.py, docs/manual/03_simulate.md, docs/manual/13_mixed_models.md]
validated_by: [tests/test_surface_phase.py::test_metadata_names_the_regime_and_the_averaged_current, tests/test_mixed_laws.py::test_card_names_each_law_and_its_sources, tests/test_mixed_laws.py::test_card_classifies_by_the_interaction_uptake_reaches]
---

# Scholz, Schröder and Gulaboski 2005, section 5.11.6

Context only. A section of a monograph on immobilised microparticles. It treats a solid that
is reduced by taking up cations, when its oxidised and reduced forms dissolve in each other
only up to a limit. The mixing is ideal inside each phase and the limit is imposed from
outside, so the potential range between the two saturated compositions becomes a
miscibility gap. When both phases have the same formal potential (the book's case 2), the
gap is an inert zone, and the book's reversible simulations show a small prewave and a
sharp spike on each sweep, the two spikes held apart at any scan rate.

## What echem-lab takes from it

- Section 5.11.6 (pp. 171–178) as a whole: the picture of a phase change with hysteresis,
  which echem-lab maps onto its Frumkin layer of attracting redox centres. echem-lab does not
  take its equations.
- Case 2 of the three cases of pp. 173–174: the same formal potential in both phases, so
  nothing reacts inside the gap and the gap is symmetric. This is the case the Frumkin
  layer past νGθ_T = 2 corresponds to, and it is cited as such.
- Case 3 (pp. 173–174): a lattice term that makes the inert zone wider than the gap. echem-lab
  states that its one-parameter gap cannot represent it, nor an asymmetric gap.
- Eqs. 5.50–5.51 (p. 172): the two critical potentials from the saturation limits. They are the
  book's way of imposing the gap and are not implemented.

## Where in echem-lab

- `echemlab/surface.py` (`SURFACE_ASSUMPTIONS["frumkin_phase"]`, `describe`): the
  assumptions and the regime text name the section and case 2, state that nucleation, growth and
  phase boundaries inside the layer are not modelled, and that an asymmetric gap or a
  lattice term (case 3) is not representable. The reference list of the model description carries
  the full citation, section and pages, under the key `scholz2005`.
- `echemlab/mixed.py` (`_law_citations`): adds `scholz2005` to the references of an interacting
  layer whose interaction passes the critical value g = 2.
- Manual: `docs/manual/03_simulate.md` (the paragraph "Past νGθ_T = 2: a phase
  transition") and `docs/manual/13_mixed_models.md`, where the section is quoted for the
  miscibility gap behind the phase law.

## How it is checked

Only that the citation travels with the model description; no number of the book is
compared.

- `tests/test_surface_phase.py::test_metadata_names_the_regime_and_the_averaged_current`:
  a layer with νGθ_T = 7 reports the phase-transition regime and lists `scholz2005` among its
  references.
- `tests/test_mixed_laws.py::test_card_names_each_law_and_its_sources`: the interacting
  layer past g = 2 cites `laviron1974`, `laviron_roullier1980` and `scholz2005`.
- `tests/test_mixed_laws.py::test_card_classifies_by_the_interaction_uptake_reaches`: a
  layer whose uptake raises the effective interaction to 3 cites `scholz2005`, and the same
  layer without uptake does not.

## Notes

- The mean-field Frumkin gap and the book's saturation limits do not map one to one: for a
  given split, the saturation fraction of the book and the spinodal fraction of the regular
  solution differ, so a fit of the Frumkin layer returns the interaction parameter and not
  a miscibility limit.
- The book's own simulations are thermodynamic only; p. 176 notes that a real phase change
  also shows nucleation, which echem-lab does not model.
- The page range of the section is 171–178; section 5.11.7 begins on p. 178.
