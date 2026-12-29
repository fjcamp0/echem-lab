---
type: reference
key: cottrell1903
title: "Der Reststrom bei galvanischer Polarisation, betrachtet als ein Diffusionsproblem"
authors: ["F. G. Cottrell"]
container: "Zeitschrift für Physikalische Chemie"
volume: "42"
year: 1903
pages: "385–431"
doi: "10.1515/zpch-1903-4229"
tags: [chronoamperometry, diffusion, potential-step, cottrell-equation, history]
used_in: [echemlab/analytical.py, echemlab/series.py]
validated_by: [tests/test_analytical.py::test_cottrell_fit_recovers_d_and_background_exactly, tests/test_engine.py::test_ca_matches_cottrell, tests/test_native_solver.py::test_native_ca_matches_cottrell, tests/test_series.py::test_ca_slope_is_cottrell_on_both_engines]
---

# Cottrell 1903

The paper, in German, that treats the current after a potential step as a diffusion problem.
Cottrell takes the diffusion theory of Stefan for a column of solution whose end concentration is
fixed (p. 397), notes that holding the electrode potential constant fixes that end concentration
(p. 389), and derives the current as a function of time. The rest of the paper (section V from
p. 400, experiments on the residual and limiting current; section VI from p. 415, the steady state)
is not used by echem-lab.

## What echem-lab takes from it

- Eq. 15 (p. 398): the current at a surface held at fixed concentration falls as 1/√t,
  `I = −nFq(c₀ − c₁)√(k/πt)`, with k the diffusion constant, q the cross-section, the effective
  electrode area (p. 389) and c₀, c₁ the bulk and surface concentrations. Taking c₁ = 0 gives the
  Cottrell equation echem-lab implements; the minus sign is the paper's convention for the current.
- Eqs. 11 and 14 (p. 398): the concentration profile and its gradient at the surface from which
  eq. 15 follows.

## Where in echem-lab

- `echemlab/analytical.py` (`cottrell`, `fit_cottrell`): the planar Cottrell transient and the
  fit of D with a constant background. The docstring cites Bard and Faulkner's textbook form,
  not this paper; the equation is the same.
- `echemlab/series.py` (`cottrell_slope`): the closed-form slope of I against t^-½, the reference
  for a CA series far past E⁰′. Its docstring names Cottrell and the textbook equation.

## How it is checked

- `tests/test_analytical.py::test_cottrell_fit_recovers_d_and_background_exactly`: a noise-free
  transient generated from `cottrell` plus a background gives back D to 1e-10.
- `tests/test_engine.py::test_ca_matches_cottrell`: the simulated CA current at t/2 is within
  1 % of the Cottrell value.
- `tests/test_native_solver.py::test_native_ca_matches_cottrell`: the native CA solver
  matches Cottrell at every point after the step, within 1e-4 relative.
- `tests/test_series.py::test_ca_slope_is_cottrell_on_both_engines`: the CA series slope against the
  Cottrell slope, within 1e-3 relative on both engines.

## Notes

- The pages do not print a year; volume 42 is dated 1903 by Crossref. Textbooks list the paper
  as 1902 or 1903.
- The paper writes the equation for a concentration difference c₀ − c₁ and a general
  diffusion constant k, not for the electrode-reaction variables used today.
- Eq. 15 is derived for a column of constant cross-section: planar diffusion. It is not the
  disc or microelectrode current, where echem-lab uses other forms.
