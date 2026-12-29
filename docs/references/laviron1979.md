---
type: reference
key: laviron1979
title: "General expression of the linear potential sweep voltammogram in the case of diffusionless electrochemical systems"
authors: ["E. Laviron"]
container: "Journal of Electroanalytical Chemistry"
volume: "101"
year: 1979
pages: "19–28"
doi: "10.1016/S0022-0728(79)80075-3"
tags: [voltammetry, surface-confined, butler-volmer, working-curve, peak-separation]
used_in: [echemlab/surface.py, echemlab/deltaep.py, echemlab/mixed.py, echemlab/start_values.py, echemlab/peaks.py]
validated_by: [tests/test_deltaep.py::test_surface_curve_reproduces_laviron_table_1, tests/test_surface.py::test_irreversible_peak_potential_and_width, tests/test_surface.py::test_laviron_ks_from_peak_separation, tests/test_surface.py::test_reversible_layer_peak]
---

# Laviron 1979

Laviron derives the linear-sweep and cyclic voltammogram of a redox couple that is fixed on
the electrode (no diffusion), with Butler–Volmer kinetics and any degree of reversibility. He
writes the current as a dimensionless function of one kinetic parameter, gives the limiting
peak potentials and widths for fast and for slow transfer, and tabulates the peak separation
against that parameter so that a rate constant can be read from it.

## What echem-lab takes from it

- Eqs. 3–5 (p. 20): the rate law of a Langmuir layer (Butler–Volmer exchange of the two
  surface fractions, with their sum fixed). This is the base law of every surface couple.
- Eq. 6 (p. 20): the dimensionless current, normalised by `n²F²vAΓ/RT`.
- Eq. 7 (p. 20): the kinetic parameter `m = (RT/F)(k_s/nv)`, which fixes how reversible the
  wave looks at a given sweep rate.
- Eq. 21 (p. 22): the anodic peak potential in the totally irreversible limit.
- p. 22 (unnumbered): the limiting widths at half height, 90.6/n mV for the reversible wave
  and 62.5/((1−α)n) mV for the anodic totally irreversible one.
- Eq. 22 (p. 23): `k_s` from the peak separation when `nΔE_p` is large.
- Table 1 (p. 26): `nΔE_p` against `1/m` for α = 0.5. It is the reference for the
  peak-separation working curve.

## Where in echem-lab

- `echemlab/surface.py`: the surface-couple rate law (Langmuir layer, Butler–Volmer); the
  paper is listed in `SURFACE_CITATIONS` under `laviron1979`.
- `echemlab/deltaep.py` (`surface_curve`, `estimate_surface`): `k_s` from `ΔE_p` at each scan
  rate, using `m = (RT/F)(k_s/nv)`. The working curve is computed by simulation, not read from
  the printed table; the table is the test.
- `echemlab/start_values.py`: the starting `k_s` of a Langmuir layer, and the thin-film limit
  of a finite film, come from this working curve.
- `echemlab/peaks.py` (`reference`): the half-width of a reversible layer peak, half of the
  90.6/n mV full width at half height (3.53 RT/nF at 25 °C).
- `echemlab/mixed.py`: the layer side of mixed surface–solution models is Laviron's layer;
  the paper is in `MIXED_CITATIONS`.
- Manual: `docs/manual/11_methods_references.md` (the `k_s` from `ΔE_p` rows).

## How it is checked

- `tests/test_deltaep.py::test_surface_curve_reproduces_laviron_table_1`: the simulated
  `nΔE_p(1/m)` at eight values of `1/m` from 0.5 to 14 agrees with Table 1 within 0.5 mV.
- `tests/test_surface.py::test_irreversible_peak_potential_and_width`: peak potential from
  eq. 21 and width 62.5/((1−α)n) mV, at `m = 0.01`, for α = 0.5 and 0.3.
- `tests/test_surface.py::test_laviron_ks_from_peak_separation`: eq. 22 recovers `k_s` from
  the `ΔE_p` of a simulated cycle within 2 %.
- `tests/test_surface.py::test_reversible_layer_peak`: reversible layer, width 90.6/n mV and
  the peak height written with eq. 6.

## Notes

- Eq. 11 (thin-layer cell, p. 21) has a misprint, `c_O/c_R` should read `c_O/c_T`. echem-lab
  does not use the thin-layer form.
- The reversible peak height the tests check, `n²F²vAΓ/4RT`, is the maximum of the Nernstian
  layer wave (ψ = 1/4 in the units of eq. 6). It is a standard result, not a numbered equation
  of this paper.
