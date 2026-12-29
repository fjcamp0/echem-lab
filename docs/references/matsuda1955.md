---
type: reference
key: matsuda1955
title: "Zur Theorie der Randles-Sevčikschen Kathodenstrahl-Polarographie"
authors: ["H. Matsuda", "Y. Ayabe"]
container: "Zeitschrift für Elektrochemie, Berichte der Bunsengesellschaft für physikalische Chemie"
volume: "59"
year: 1955
pages: "494–503"
doi: "10.1002/bbpc.19550590605"
tags: [voltammetry, solution, quasi-reversible, kinetic-parameter, regime-limits, half-wave-potential]
used_in: [echemlab/deltaep.py, echemlab/peaks.py, echemlab/start_values.py, app_parts/deltaep_panel.py, app_parts/series_tab.py]
validated_by: [tests/test_deltaep.py::test_matsuda_ayabe_regimes, tests/test_peaks.py::test_diffusion_matches_nernstian_planar_diffusion, tests/test_start_values.py::test_e0_takes_the_diffusion_correction_with_the_d_that_will_apply]
---

# Matsuda and Ayabe 1955

A theory of single-sweep linear-potential voltammetry at a dropping mercury electrode, in
German. It treats one soluble redox couple under semi-infinite linear diffusion and a
Butler–Volmer rate law, and describes only the forward peak: there is no reverse sweep and no
peak separation in the paper. It defines one dimensionless kinetic parameter, sorts the wave
into reversible, quasi-reversible and totally irreversible, and gives peak height, peak
potential and half-peak width for each.

## What echem-lab takes from it

- Eq. 14 (p. 496): the kinetic parameter Λ. With activity coefficients of 1 it is the standard
  rate constant divided by `(D_O^(1−α)·D_R^α·nFv/RT)^½`; Nicholson's ψ is Λ/√π.
- Limits of the three regimes (p. 500, §3; also pp. 497–499): reversible for Λ ≥ 15, totally
  irreversible for Λ ≤ 10^(−2(1+α)), quasi-reversible between. They were derived for the forward
  peak of one sweep.
- Eq. 22 (p. 498): the reversible half-peak width, 0.057/n V (2.20 RT/nF).
- Eq. 19 (p. 498): the reversible peak-current coefficient, 0.447.
- Eq. 9 (p. 496): the reversible half-wave potential, which carries the term
  `(RT/nF)·ln√(D_R/D_O)` when the two diffusion coefficients differ.

## Where in echem-lab

- `echemlab/deltaep.py` (`regime`): the Matsuda–Ayabe regime of a Λ, with the two limits as
  constants. The panel text in `app_parts/deltaep_panel.py` states that they are applied to a
  cyclic voltammogram by extension.
- `echemlab/peaks.py` (`reference`): the Nernstian planar-diffusion reference of the half-peak
  width, 2.20 RT/nF = 56.5 mV (eq. 22).
- `echemlab/start_values.py` (`e0_value`): the starting E⁰ is the median E₁/₂ corrected by
  −(RT/2nF)·ln(D_Red/D_Ox) (eq. 9), applied when the two D differ. The peak-current coefficient
  0.447 (eq. 19) is quoted beside the Randles–Ševčík constant there.
- Manual: `docs/manual/11_methods_references.md` (rows on the half-peak width, the regime and E⁰) and `docs/manual/06_series.md` (regime limits).

## How it is checked

- `tests/test_deltaep.py::test_matsuda_ayabe_regimes`: Λ = 20 is reversible, Λ = 1 is
  quasi-reversible, and a Λ just under 10^(−2·1.5) at α = 0.5 is totally irreversible.
- `tests/test_peaks.py::test_diffusion_matches_nernstian_planar_diffusion`: engine CVs at three
  scan rates give a half-peak width within 1.5 mV of 56.5 mV.
- `tests/test_start_values.py::test_e0_takes_the_diffusion_correction_with_the_d_that_will_apply`:
  with D_R = 4·D_O the suggested E⁰′ is E₁/₂ − (RT/F)·ln 2, and the correction vanishes when
  the D row is applied as well.

## Notes

- The limits come from a single sweep. echem-lab reads a regime from a CV by extension, so a
  regime label on a CV is a guide, not a result of the paper.
- The paper says the classification is for convenience; there is no sharp boundary.
- The paper has no reverse sweep. That the CV midpoint of a reversible couple is E₁/₂ rests on
  the Nicholson–Shain tables, not on this paper.
- Eq. 27 (p. 498) prints `1/√π` where `2/√π` follows from the preceding equation (eq. 32 has the
  2). Not used by echem-lab.
- The Mn²⁺ and Zn²⁺ values of the paper's Table 1 (log k_f⁰) could not be reproduced from its
  own equations. Not used.
