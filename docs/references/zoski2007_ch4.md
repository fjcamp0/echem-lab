---
type: reference
key: zoski2007_ch4
title: "Reference Electrodes"
authors: ["T. J. Smith", "K. J. Stevenson"]
container: "Handbook of Electrochemistry, ch. 4, C. G. Zoski (ed.), Elsevier, Amsterdam"
year: 2007
pages: "73–110 (chapter); used: Table 4.1 p. 75, Table 4.14 p. 108"
doi: "10.1016/b978-044451958-0.50005-7"
doi_note: "not printed on the chapter's pages; chapter DOI from Crossref; book ISBN 978-0-444-51958-0"
tags: [reference-electrodes, potential-scale, sce, ag-agcl, temperature-drift]
used_in: [echemlab/reference.py, app_parts/display.py]
validated_by: [tests/test_reference.py::test_tabulated_values_equal_the_cited_chapter, tests/test_reference.py::test_tabulated_electrodes_round_trip_and_keep_the_tabulated_differences]
---

# Smith and Stevenson 2007

The chapter on reference electrodes of Zoski's Handbook: the standard hydrogen electrode, the
mercury-based and silver-based electrodes, filling solutions, liquid junctions, calibration and
temperature dependence. echem-lab takes from it the potentials, against SHE at 25 °C, of the
reference electrodes its selector offers, and the temperature drift of the SCE.

## What echem-lab takes from it

- Table 4.1 (p. 75), a table of potential-scale conversions between aqueous reference electrodes;
  its first column gives each electrode against NHE/SHE (the other entries are differences of
  that column, to the printed millivolt): SCE (saturated KCl) +0.241 V; Ag/AgCl, saturated
  KCl/NaCl, +0.197 V; Ag/AgCl, 3 M KCl/NaCl, +0.209 V; Hg/Hg₂SO₄ (saturated K₂SO₄) +0.640 V.
- Table 4.14 (p. 108), temperature-dependent potentials: the SCE equation is centred at 25 °C, so
  its linear coefficient, −6.61 × 10⁻⁴ V/K, is the drift at 25 °C (0.2412 V at 25 °C, in agreement
  with Table 4.1).

## Where in echem-lab

- `echemlab/reference.py` (`reference.TABULATED`, `Tabulated`): the four offsets and the SCE
  drift, each with its table and page in the source string. Converting a potential from
  electrode A to B adds offset(A) − offset(B). The drift is recorded but not applied.
- `app_parts/display.py` (`REF_HELP`): the selector's help text names Table 4.1 and the chapter.
- Manual: `docs/manual/02_conventions.md` (the four tabulated potentials) and
  `docs/manual/11_methods_references.md` (row "Tabulated offsets vs SHE").

## How it is checked

- `tests/test_reference.py::test_tabulated_values_equal_the_cited_chapter`: the four offsets and the SCE
  drift, written out in the test from Tables 4.1 and 4.14, equal the stored table; each source
  string names Table 4.1, p. 75; the SCE entry also names Table 4.14, p. 108; Ag/AgCl in
  3.5 M KCl and Hg/HgO are absent.
- `tests/test_reference.py::test_tabulated_electrodes_round_trip_and_keep_the_tabulated_differences`: a
  round trip between the electrodes is the identity, and SCE to Ag/AgCl moves by the differences
  printed in Table 4.1 (+0.044 V saturated, +0.032 V in 3 M KCl), and Hg/Hg₂SO₄ to SCE by
  +0.399 V.

## Notes

- Left out on purpose. Ag/AgCl in 3.5 M KCl: the chapter lists it as a filling solution (p. 93)
  but tabulates no potential. Hg/HgO: the only number, 0.098 V, is the standard potential in the
  text (p. 91) and is repeated in Table 4.1 under a "1 M NaOH" column, where it is probably a copy
  of the standard value; both stay a user-supplied value. Ag|AgCl and Hg|Hg₂SO₄ slopes of
  Table 4.14 are not used: the Ag|AgCl polynomial is the unit-activity electrode, not the
  KCl-filled one (it gives 0.222 V at 25 °C), and the Hg|Hg₂SO₄ coefficients look misprinted (a
  drift three to four orders of magnitude below the others), with no electrolyte named.
- Table 4.1 puts KCl and NaCl fillings in one column per concentration. echem-lab names the
  electrodes by KCl only and does not vouch for the NaCl reading. Values are to 1 mV, with no
  uncertainty given.
- The tabulated offsets contain no liquid-junction potential and hold at 25 °C only; a converted
  potential carries those as an error of a few millivolts or more.
- Slips in the chapter: p. 87, the calomel half-reaction is printed Hg₂Cl₂ + 2e⁻ ⇌ 2Hg + Cl⁻ with
  one chloride where two are meant; p. 89, the standard-potential subscript reads Hg|HgSO₄ for
  the Hg|Hg₂SO₄ couple, and eq. 4.4 uses RT/F for a two-electron couple. None is used.
