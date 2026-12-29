---
type: reference
key: bard2022_ch6
title: "Transient Methods Based on Potential Steps"
authors: ["A. J. Bard", "L. R. Faulkner", "H. S. White"]
container: "Electrochemical Methods: Fundamentals and Applications, 3rd ed., Wiley, Hoboken (ch. 6)"
year: 2022
pages: "262–264, 275–279, 295–296"
doi_note: "none (book; no Crossref record); ISBN 9781119334064, printed on the copyright page"
tags: [chronoamperometry, cottrell, potential-step, chronocoulometry, nernstian-step]
used_in: [echemlab/series.py, echemlab/analytical.py, app_parts/series_tab.py]
validated_by: [tests/test_series.py::test_ca_step_potential_series_follows_the_nernstian_step, tests/test_anson_series.py::test_solution_slope_is_twice_cottrell_and_gamma_is_zero, tests/test_analytical.py::test_cottrell_fit_recovers_d_and_background_exactly]
---

# Bard, Faulkner and White 2022, chapter 6

Chapter 6 of the third edition of the standard textbook, on potential-step methods at a planar
electrode with semi-infinite linear diffusion. echem-lab uses three results: the Cottrell current,
the current of a Nernstian step to any potential (the sampled-transient wave) and the
chronocoulometric charge with its intercept. The third edition renames "sampled-current"
voltammetry as sampled-transient voltammetry (footnote 11, p. 275); equation numbers below are
those of the third edition, not the second.

## What echem-lab takes from it

- Eq. 6.1.12 (p. 263): the Cottrell equation, i = nFAD_O^½C_O*/(π^½t^½), for a step to a potential
  where the surface concentration is zero.
- Eqs. 6.2.8 and 6.2.9 (p. 277): the current of a step to any potential for a Nernstian couple
  with only O in the bulk, the Cottrell current divided by (1 + ξθ), with θ = exp[nf(E − E⁰′)] and
  ξ = (D_O/D_R)^½.
- Eq. 6.2.15 (p. 278): the anodic Cottrell current, for a step that starts from the reduced form.
- Eqs. 6.6.1 and 6.6.2 (pp. 295–296): the chronocoulometric charge, 2nFAD_O^½C_O*t^½/π^½ plus the
  double-layer charge plus nFAΓ_O; the intercept of Q against t^½ is the sum of the last two.

## Where in echem-lab

- `echemlab/analytical.py` (`cottrell`, `fit_cottrell`): the Cottrell current and a least-squares
  fit of a CA step to it with a constant background. Its docstring cites eq. 6.1.12 (p. 263)
  and Cottrell 1903.
- `echemlab/series.py` (`cottrell_slope`): the closed-form slope of I against t^−½ for a Nernstian
  step is eq. 6.2.8. With R also in the bulk the numerator becomes C_O* − θC_R*; that case is
  echem-lab's own derivation (the book leaves it as a problem, p. 278; p. 279 says the general step
  equations hold with R in the bulk, which gives the same current) and reduces to eq. 6.2.8,
  eq. 6.1.12 and eq. 6.2.15 in the limits.
- `echemlab/series.py` (`anson_line`, `ANSON_SOURCE`) and `app_parts/series_tab.py`: the line of Q
  against t^½ is compared with eq. 6.6.2. For a solution step the slope is twice the Cottrell
  slope and the intercept is Q_dl; for a layer the slope is zero and the intercept is Q_dl plus the
  layer's charge. The layer's equilibrium charge for the step, taken as nFAΓ when the step
  converts the layer whole, is an echem-lab extension of the book's nFAΓ_O.
- Manual: `docs/manual/11_methods_references.md` (CA and chronocoulometry rows).

## How it is checked

- `tests/test_series.py::test_ca_step_potential_series_follows_the_nernstian_step`: with both
  forms in the bulk and unequal diffusion coefficients, the simulated slopes follow the closed
  form of eq. 6.2.8 with C_O* − θC_R*, change sign at the rest potential and reach Cottrell past
  E⁰′, within 2e-3 relative. The test writes the formula itself.
- `tests/test_anson_series.py::test_solution_slope_is_twice_cottrell_and_gamma_is_zero`: the slope
  of Q against t^½ for a solution couple is 2nFAc√(D/π) to 1e-4, and the apparent Γ is close to
  zero.
- `tests/test_analytical.py::test_cottrell_fit_recovers_d_and_background_exactly`: noise-free
  Cottrell data returns D and the background to 1e-10.

## Notes

- Signs: the book counts cathodic current positive; echem-lab counts anodic current positive, so
  every reference enters the code with its sign flipped.
- The box of eq. 6.6.2 (p. 296) prints Q_d1 where Q_dl is meant; the text has Q_dl.
- The book's Fig. 6.6.1 has its earliest point (about 10 ms) below the line. echem-lab leaves the
  t = 0 sample out of the fit and advises a minimum time.
- The book's ref. 1 of ch. 6 (p. 306) dates Cottrell's paper, Z. Phys. Chem. 42, 385, to 1902;
  volume 42 spans 1902–1903, and echem-lab cites the original as Cottrell 1903 (entry
  `cottrell1903`).
- The book writes the half-reaction as O + e → R in §6.1.1 (p. 262) while carrying n in eq. 6.1.12.
