---
type: reference
key: clark1997
title: "Voltammetric Peak Broadening for Cytochrome c/Alkanethiolate Monolayer Structures: Dispersion of Formal Potentials"
authors: ["R. A. Clark", "E. F. Bowden"]
container: "Langmuir"
volume: "13"
year: 1997
pages: "559–565"
doi: "10.1021/la960650+"
tags: [surface-confined, formal-potential, dispersion, peak-broadening, voltammetry, gaussian]
used_in: [echemlab/surface.py, echemlab/mixed.py, app_parts/mixed_form.py, app_parts/about.py]
validated_by: [tests/test_surface.py::test_dispersion_broadens_but_keeps_peak_potential, tests/test_dispersion_quadrature.py::test_the_shipped_rule, tests/test_dispersion_quadrature.py::test_reversible_error_is_within_the_truncated_mass, tests/test_dispersion_quadrature.py::test_reversible_peak_potential_and_width_do_not_move, tests/test_oracle_mixed.py::test_dispersion_is_the_gaussian_convolution_of_laviron]
---

# Clark and Bowden 1997

An experimental paper on cytochrome c adsorbed on carboxylic-acid alkanethiol monolayers on gold.
Its voltammetric peaks are much wider than the ideal 90.6 mV even when the electron transfer is
reversible. The authors argue that the width comes from a distribution of formal potentials among
the adsorbed molecules, and they reproduce the wide peaks with a Gaussian distribution of E⁰′. The
paper prints no numbered equation. The distribution model is taken from Nahir and Bowden (1996),
which it cites, and is only described in words.

## What echem-lab takes from it

- Fig. 11 (p. 564): voltammograms of a reversible surface-confined couple whose E⁰′ follows a
  Gaussian of standard deviation σ = 2, 20 and 40 mV. The peak is wider and lower as σ grows and
  stays centred on the mean E⁰′. The paper prints no equation for the population or its numerical
  rule.
- The headline value, σ = 40 mV for cytochrome c on the 11-carbon acid monolayer (abstract, p. 559);
  with it the computed width matches the measured 135 mV of that monolayer (p. 560; Table 1, p. 561;
  fit on p. 564).

## Where in echem-lab

- `echemlab/surface.py` (`SurfaceModel.sigma_E0_V`, `_dispersion_nodes`): independent sites whose
  E⁰′ is shifted by Gaussian weights on a uniform grid over ±5σ, spaced at most RT/4nF with at least
  21 nodes. For a reversible layer this is a quadrature of the convolution of the Gaussian with the
  Nernstian layer response. The rule is echem-lab's own.
- `echemlab/mixed.py`, `app_parts/mixed_form.py`, `app_parts/about.py`: the dispersion carried to
  mixed models, the form's help text and the description of the surface mode.

## How it is checked

- `tests/test_surface.py::test_dispersion_broadens_but_keeps_peak_potential`: at σ = 40 mV the peak
  is wider than 120 mV and below 0.8 of the undispersed height, and its potential does not move
  (within 1 mV). These are bounds on the behaviour of Fig. 11, not values read from it.
- `tests/test_dispersion_quadrature.py::test_the_shipped_rule`: the grid has 21, 33 and 157 nodes at
  σ = 2, 20 and 100 mV, spans ±5σ, and its weights sum to 1.
- `tests/test_dispersion_quadrature.py::test_reversible_error_is_within_the_truncated_mass`: against
  the exact convolution of the reversible layer at σ = 2, 20, 100 and 300 mV, the rule is within
  the Gaussian mass outside ±5σ (5.7×10⁻⁷ of the peak).
- `tests/test_dispersion_quadrature.py::test_reversible_peak_potential_and_width_do_not_move`: peak
  potential and half-height width agree with a wider, finer rule to 0.1 µV.
- `tests/test_oracle_mixed.py::test_dispersion_is_the_gaussian_convolution_of_laviron`: at σ = 30
  mV, the charge as the Gaussian convolution by adaptive quadrature against the oracle's
  Gauss–Hermite sites.

## Notes

- The paper prints no width or height for its curves. A direct convolution of the Gaussian with the
  Nernstian layer gives, at σ = 40 mV and 25 °C, a width at half height near 136 mV and a peak near
  0.69 of the undispersed one; these are not paper values, and no public test pins them.
- The paper fits reversible peaks only and states that the electron-transfer rate is dispersed
  too. echem-lab carries the dispersion to finite-k_s kinetics and to chains of couples with one
  shift per site; that extension is not in the paper, and a dispersed rate is not represented.
- The authors state that the real distribution is not Gaussian: protein on weak sites gives
  tailing on the positive side.
- The caption of Fig. 11 (p. 564) prints 11-MHDA where the text on the same page means 11-MUDA.
