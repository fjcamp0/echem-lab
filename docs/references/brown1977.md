---
type: reference
key: brown1977
title: "Cyclic and differential pulse voltammetric behavior of reactants confined to the electrode surface"
authors: ["A. P. Brown", "F. C. Anson"]
container: "Analytical Chemistry"
volume: "49"
year: 1977
pages: "1589–1595"
doi: "10.1021/ac50019a033"
tags: [voltammetry, adsorbed-layer, reversible-layer, peak-current, peak-shape]
used_in: [app_parts/simulate_tab.py, echemlab/peaks.py]
validated_by: [tests/test_series.py::test_surface_references_gives_the_reversible_layer_peak_only_where_it_applies, tests/test_series.py::test_surface_layer_peak_is_linear_in_scan_rate, tests/test_peaks.py::test_layer_matches_closed_forms, tests/test_peaks.py::test_reference_scales_with_n_and_T_and_limits_the_diffusion_tail]
---

# Brown and Anson 1977

Cyclic and differential-pulse voltammetry of reactants adsorbed irreversibly on carbon. The paper
starts from the ideal Nernstian layer, then adds activity coefficients that depend on the coverages
of the two forms (a Frumkin-type model, after Laviron 1974) to explain peaks lower and broader than
the ideal one, and finally treats differential-pulse voltammetry through an uncompensated
resistance in series with the double-layer and faradaic capacitances.

## What echem-lab takes from it

Only the ideal-layer part.

- Eq. 2 (p. 1590): the current of a reversible adsorbed layer is proportional to ξ/(1 + ξ)², with
  ξ = exp[(nF/RT)(E − E°)]. It is a symmetric peak of the squared-hyperbolic-secant shape.
- Eq. 3 (p. 1590): the peak magnitude, i_p = n²F²Γ_T·ν/(4RT) per unit area, linear in scan rate.

## Where in echem-lab

- `app_parts/simulate_tab.py` (`surface_references`): the reference peak current
  n²F²vAΓ/4RT offered beside a simulated layer, only where it holds (one reversible couple, no
  R_u, no film, no interactions, no dispersion). Laviron 1974 (eqs. 13 and 15) is cited with it.
- `echemlab/peaks.py` (`reference`): the layer's "tail" value, the current 100 mV past the peak
  over the peak current, 4·eˣ/(1 + eˣ)² with x = nF·(0.1 V)/RT. It follows from the shape of eq. 2.
  `docs/manual/11_methods_references.md` cites eq. 2, p. 1590, for it.

## How it is checked

- `tests/test_series.py::test_surface_references_gives_the_reversible_layer_peak_only_where_it_applies`:
  the reference equals n²F²vAΓ/4RT by hand and the simulated peak to 10⁻³; with n = 2 it scales as
  n²; behind R_u or on a finite film the reference is withheld.
- `tests/test_series.py::test_surface_layer_peak_is_linear_in_scan_rate`: the simulated peak of a
  reversible one-electron layer is F²vAΓ/4RT at 0.01, 0.1 and 1 V/s, to 10⁻³, with log–log slope 1.
- `tests/test_peaks.py::test_layer_matches_closed_forms`: the measured tail of a simulated layer
  equals the sech² reference within 10⁻³.
- `tests/test_peaks.py::test_reference_scales_with_n_and_T_and_limits_the_diffusion_tail`: the layer
  tail follows its closed form at other n and T.

## Notes

- The paper's current is cathodic-positive. echem-lab reports anodic-positive current, so only the
  magnitude of eq. 3 is used.
- The Frumkin extension of the paper (eqs. 5 to 10, p. 1591) describes the same interacting layer
  that echem-lab implements from Laviron 1974 and Laviron and Roullier 1980. echem-lab's code and
  manual do not cite this paper for it, and its tables of nonideality parameters r are not used.
- Differential-pulse voltammetry through R_u (eqs. 14 to 19) is not implemented. Eq. 19 (p. 1594) as
  printed has 2RT·i_p in the numerator where 2·i_p is meant.
