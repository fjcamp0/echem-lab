---
type: reference
key: roullier1983
title: "Effect of uncompensated ohmic drop in surface linear potential sweep voltammetry. Application to the determination of surface rate constants"
authors: ["L. Roullier", "E. Laviron"]
container: "Journal of Electroanalytical Chemistry and Interfacial Electrochemistry"
volume: "157"
year: 1983
pages: "193–203"
doi: "10.1016/S0022-0728(83)80350-7"
doi_note: "Crossref gives the title without the printed second sentence; the title is as printed"
tags: [surface-voltammetry, uncompensated-resistance, ohmic-drop, peak-separation, double-layer-charging, rate-constant]
used_in: [echemlab/surface.py, echemlab/mixed.py, echemlab/fit.py, app_parts/simulate_tab.py, app_parts/sidebar.py]
validated_by: [tests/test_surface.py::test_ohmic_peak_separation_matches_roullier_laviron_table2, tests/test_ohmic_film.py::test_thin_film_matches_roullier_laviron_table2, tests/test_layer_blocks.py::test_e3_roullier_laviron_table_2_through_the_core, tests/test_surface.py::test_fitting_ru_and_ks_together_reports_their_strong_correlation]
---

# Roullier and Laviron 1983

The effect of an uncompensated resistance R_u on the linear-sweep voltammogram of a reversible
surface couple, with a potential-independent double-layer capacity charged through the same
resistance. The ohmic drop shifts, broadens and skews the peaks, and mimics slow electron
transfer: from the voltammogram alone the two cannot be told apart. The authors tabulate the
peak separation that R_u and the capacity cause, propose subtracting it before reading a rate
constant from the peak separation, and estimate the highest rate constant measurable for
mercury and glassy-carbon electrodes.

## What echem-lab takes from it

- Eq. 4 (p. 195): the current of a reversible layer behind R_u, with the capacity, as a
  differential equation in the potential. It is exact when read as di/dE; as printed with
  di/dt it lacks a factor v (see Notes).
- Eqs. 5–6 (p. 195): the two dimensionless parameters, λ = (nF/RT)Q₀vR_u and μ = vCR_u (both
  in V), with Q₀ = nFAΓ_T (eq. 2, p. 194). λ is the ohmic parameter of the faradaic current and
  μ the steady drop of the charging current.
- Table 2 (p. 196): the peak separation ΔE_p,r (mV, quoted as ±0.2 mV) of a reversible couple
  as a function of λ and μ, for n = 1 and 298 K. The 12 cells used lie in the part of the table
  that an independent solution of the equation reproduces within 0.3 mV.
- The equation the authors solve, "eqn. (9)", is cited but not printed (p. 195 onwards);
  echem-lab does not need it, because its own derivation from Kirchhoff's law reproduces
  Table 2.

## Where in echem-lab

- `echemlab/surface.py` (`_ohmic_layer`, constant `OHMIC_C_FLOOR`): the layer behind R_u and a
  constant C_dl, with the ohmic drop u = iR_u as a state. For a reversible layer it integrates
  eq. 4 in time with a signed sweep slope, so both legs of a cycle are right; kinetic, Frumkin,
  chain, Marcus and square layers add their own rate law at E − u.
- `echemlab/mixed.py`: the same E_eff = E − iR_u shared by every channel of a mixed model.
- `app_parts/sidebar.py`: the fit options offer each file's C_dl through R_u, and R_u itself,
  as fit parameters.
- `echemlab/fit.py`: with R_u > 0 each sweep's C_dl is an optimiser variable, because the
  capacity is then charged through R_u and no longer enters linearly.
- `app_parts/simulate_tab.py`: the caption shows λ of eq. 5 for a single couple behind R_u.
- Manual: `docs/manual/03_simulate.md` ("R_u on the surface").

## How it is checked

- `tests/test_surface.py::test_ohmic_peak_separation_matches_roullier_laviron_table2`: 12
  cells of Table 2 (λ from 0.0005 to 0.2 V, μ from 0.00025 to 0.02 V), simulated ΔE_p within
  0.3 mV (the table's ±0.2 mV plus the output grid).
- `tests/test_ohmic_film.py::test_thin_film_matches_roullier_laviron_table2`: a thin film
  (w = 10⁻⁴) behind R_u and C_dl reproduces three cells of Table 2 within 0.3 mV.
- `tests/test_layer_blocks.py::test_e3_roullier_laviron_table_2_through_the_core`: three cells,
  through the core layer block.
- `tests/test_surface.py::test_fitting_ru_and_ks_together_reports_their_strong_correlation`:
  the paper's point that R_u and a slow k_s shape a peak alike; a joint fit reports the
  correlation (above 0.95).

## Notes

- Eq. 4 (p. 195) is printed with di/dt; the correct form is di/dE (it lacks a factor v
  otherwise). Eq. 1 (p. 194) is dimensionally wrong as printed, for the same reason. Eq. 3
  (p. 194) misplaces a parenthesis (read exp[nF(E − E′° − iR_u)/RT]), and eq. 7 (p. 195)
  prints I = IR_u for I = iR_u.
- Not every cell of Table 2 can be trusted. Eighteen of its 153 entries differ from an
  independent solution by 0.4 to 46 mV; they sit at small λ with large μ (the μ = 0.02 V
  column is not even monotonic in λ) and at isolated cells with λ = 0.07 to 0.14 V. Validate
  only against cells with μ ≤ 0.01 V, μ = 0.0125 V except at λ = 0.0005 V, and λ ≥ 0.06 V
  except four cells at μ ≥ 0.0175 V.
- Table 1 (p. 194) lists the limiting k_s of four electrodes. Those values are order-of-magnitude
  only (the entries for the second capillary and the hanging drop are interchanged relative to
  Fig. 3, p. 198) and are not used.
- The first-order correction proposed in the paper, subtracting ΔE_p,r from the measured ΔE_p,
  assumes the ohmic and kinetic separations add; the authors call it an approximation.
- The remark in echem-lab's interface that λ ≈ 0.01 V separates the peaks by about 11 mV holds
  only for negligible charging: Table 2 (p. 196) gives 10.8 mV at μ = 0.00025 V, 19.6 mV at
  0.0025 V and 46.6 mV at 0.01 V.
- The paper's own worked example with positive feedback (p. 199) prints μ = 2.5 × 10⁻⁴ V, where
  its inputs give 5 × 10⁻⁴ V.
