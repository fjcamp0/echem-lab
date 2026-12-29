---
type: reference
key: zoski2007_ch3
title: "Solvents and Supporting Electrolytes"
authors: ["S. Creager"]
container: "Handbook of Electrochemistry, ch. 3, C. G. Zoski (ed.), Elsevier, Amsterdam"
year: 2007
pages: "57–72 (chapter); used: Fig. 3.2, p. 63"
doi: "10.1016/b978-044451958-0.50004-5"
doi_note: "chapter DOI, title and author from Crossref"
tags: [potential-window, water, supporting-electrolyte, sanity-check]
used_in: [echemlab/sense.py]
validated_by: [tests/test_sense.py::test_e0_far_outside_window, tests/test_sense.py::test_e0_window_follows_declared_reference, tests/test_sense.py::test_rhe_window_at_the_model_temperature]
---

# Creager 2007

The chapter on solvents and supporting electrolytes of Zoski's Handbook. echem-lab
reads one figure of it, the usable potential range of water, to warn about a standard potential
that no aqueous experiment could reach.

## What echem-lab takes from it

- Fig. 3.2 (p. 63): the potential window of water against SCE, for pH 0, 7 and 14 on Pt, Hg and
  C electrodes, read off the figure. The union of those bars runs from about
  +1.6 V on C at pH 0 to about −1.9 V on C or Hg at pH 14. This is an indicative window: the real
  one depends on electrode, electrolyte and pH.

## Where in echem-lab

- `echemlab/sense.py` (`WATER_WINDOW_SCE_V` = (−1.9, 1.6), `WINDOW_MARGIN_V` = 0.5,
  `WINDOW_SOURCE`): an E⁰ is warned about only when it lies beyond the window by more than the
  margin, because the reference may be undeclared. The window is shifted to the model's declared
  reference, and to RHE at the run's pH and temperature.
- Manual: `docs/manual/03_simulate.md`, the table of checks on a model (row "E⁰"), and
  `docs/manual/12_known_limitations.md`.

## How it is checked

- `tests/test_sense.py::test_e0_far_outside_window`: an E⁰ of 3.0 V gives a warning that says
  "indicative" and cites Zoski; with no reference declared, the potential is read as vs SHE
  and the window is shifted by the SCE offset.
- `tests/test_sense.py::test_e0_window_follows_declared_reference`: against SCE the window is the
  figure's, unshifted: 2.05 V does not warn, 2.2 V does.
- `tests/test_sense.py::test_rhe_window_at_the_model_temperature`: the window converted to RHE at
  pH 14 and 350 K.

## Notes

- Only Fig. 3.2 is used; nothing else of the chapter enters the code. The figure draws bars on
  a 1 V grid, so the two limits are good to about a tenth of a volt.
- Fig. 3.2 is itself a compilation (its caption cites Rieger 1994, Bard and Faulkner 1980 and
  Rocklin 1993).
