---
type: reference
key: laviron1980
title: "Theoretical study of a 1e, 1H+ surface electrochemical reaction (four-member square scheme) when the protonation reactions are at equilibrium"
authors: ["E. Laviron"]
container: "Journal of Electroanalytical Chemistry and Interfacial Electrochemistry"
volume: "109"
year: 1980
pages: "57–67"
doi: "10.1016/S0022-0728(80)80106-9"
tags: [surface-voltammetry, square-scheme, protonation, apparent-rate-constant, ph-dependence, adsorbed-layer]
used_in: [echemlab/surface.py, echemlab/layers.py, echemlab/lumping.py, echemlab/mixed.py, echemlab/sense.py, echemlab/model_file.py, app_parts/simulate_tab.py]
validated_by: [tests/test_surface.py::test_square_reversible_peak_at_laviron_E_r, tests/test_surface.py::test_square_with_fast_protonation_is_one_couple_with_laviron_ks_app, tests/test_surface.py::test_square_kinetic_layer_matches_an_independent_population_ode, tests/test_lumping.py::test_merged_rate_constant_is_laviron_1980_eq_42a, tests/test_oracle_mixed.py::test_fast_square_is_one_nernstian_couple_at_laviron_E_r, tests/test_lumping.py::test_square_lumps_to_one_couple_at_the_apparent_e0, tests/test_network.py::test_wegscheider_derives_a_square_e0_to_round_off]
---

# Laviron 1980

A theory of a one-electron, one-proton reaction of adsorbed species, written as a square of four
states: oxidised and reduced forms, each protonated or not, joined by two electron transfers and
two protonations. The four species share one Langmuir isotherm. The paper writes the population
equations for any rates, then solves the case where the protonations are at equilibrium. In that
case the square behaves as a single one-electron couple with an apparent potential and an
apparent standard rate constant, both functions of pH. The rate constant goes through a minimum
between the two pKa values, and the paper reads two 2e, 2H⁺ azo-type systems in that light.

## What echem-lab takes from it

- Eqs. 10–15 and 19 (p. 59): the population equations of the four fractions, with a
  Butler–Volmer rate on each electron transfer and a first-order protonation on each side.
  The paper solves only the fast-protonation limit; echem-lab integrates these equations at
  finite protonation rates, which goes beyond what is printed.
- Eq. 30 (p. 60): the thermodynamic cycle, γ² = K₁/K₂ = K_a2/K_a1. It fixes the standard
  potential of the protonated couple from the unprotonated one and the two pKa values.
- Eqs. 37 and 41 (p. 62): the apparent potential E_r of the square, which echem-lab uses as the
  peak potential of the reversible case. It runs −59 mV per pH unit between the two pKa values
  and is flat outside them.
- Eq. 42a (p. 62): the apparent rate constant for α = β = ½,
  k_s,app = k_s2[1 + (k_s1/k_s2)(K₁K₂)^½](1 + K₁)^−½(1 + K₂)^−½.
- Eqs. 43–47 (pp. 62–63): with fast protonation the square reduces to one couple at E_r with
  k_s,app.

## Where in echem-lab

- `echemlab/surface.py` (`SurfaceSquare`, `square_E0_H`, `square_apparent_E0`,
  `square_apparent_ks`): eq. 30, eq. 41 and eq. 42a. `square_apparent_ks` raises unless
  α = β = ½, as the closed form requires. The population ODE of eqs. 10–15 is
  `_square_parts`.
- `echemlab/layers.py`: when every equilibrium is fast, the layer is one couple at E_r
  (eqs. 43–47).
- `echemlab/lumping.py`: a solution square with fast protonations is merged into one couple at the
  apparent E⁰′ of the cycle (eq. 30); for α = ½ the merged rate constant equals eq. 42a (with k⁰ in
  cm/s instead of k_s).
- `echemlab/mixed.py`, `echemlab/sense.py`, `echemlab/model_file.py`: the same square on a
  mixed model, the cycle relation of eq. 30 quoted in the chemical-sense notes, and the rule
  that the E⁰′ of the protonated couple is left empty and derived from the cycle.
- `app_parts/simulate_tab.py`: the closed forms of eqs. 41 and 42a are shown as context next
  to a simulated square.
- Manual: `docs/manual/03_simulate.md`, `docs/manual/10_surface_models.md`,
  `docs/manual/11_methods_references.md` (row "Surface square scheme").

## How it is checked

- `tests/test_surface.py::test_square_reversible_peak_at_laviron_E_r`: with every equilibrium
  fast, the simulated peak sits at E_r of eq. 41 within 0.1 mV, with height F²vAΓ/4RT and width
  90.6 mV, at five pH values.
- `tests/test_surface.py::test_square_with_fast_protonation_is_one_couple_with_laviron_ks_app`:
  the square equals one couple at E_r with the k_s,app of eq. 42a, and k_s,app tends to k_s1
  at low pH and k_s2 at high pH. The test would reject the printed eq. 42 (see Notes).
- `tests/test_surface.py::test_square_kinetic_layer_matches_an_independent_population_ode`:
  two cycles against eqs. 10–15 integrated inside the test, within 1e-6 of the peak current.
- `tests/test_surface.py::test_square_E_r_slope_is_59mV_per_pH_between_the_pKa`: E_r falls by RT
  ln10/F per pH between the two pKa and is flat beyond them (eqs. 30 and 41).
- `tests/test_lumping.py::test_merged_rate_constant_is_laviron_1980_eq_42a` and
  `::test_square_lumps_to_one_couple_at_the_apparent_e0`: the merged rate constant and E⁰′.
- `tests/test_oracle_mixed.py::test_fast_square_is_one_nernstian_couple_at_laviron_E_r`: the
  mixed-model square against the Nernstian couple at E_r.
- `tests/test_network.py::test_wegscheider_derives_a_square_e0_to_round_off`: eq. 30 as the
  derived E⁰ of the protonated couple.

## Notes

- Eq. 42 (p. 62) prints the exponents of the last two factors as +½; they must be −½, as in
  eq. 42a. As printed it differs from 42a by a factor (1 + K₁)(1 + K₂) and does not tend to
  k_s1 at low pH. echem-lab implements 42a.
- Eq. 8 (p. 59) has the adsorption coefficients b_O and b_Q interchanged between the two
  couples; eq. 9 is unaffected.
- The text on p. 63 cites "eqns. (42) and (43a)"; there is no eq. 43a; eq. 42a is meant.
- Fig. 4 (p. 64) labels its curves k_s1/k_s2; each curve matches eq. 42a with the reciprocal
  ratio, so read the labels as k_s2/k_s1. Do not validate against those labels.
- The statement on p. 63 that i₁/i₂ depends on potential whenever α or β differs from ½ is
  broader than the algebra supports: with protonation at equilibrium the ratio depends on
  potential only for α ≠ β.
- The paper's current is cathodic positive; echem-lab's is anodic positive.
- Not to be confused with Laviron and Roullier 1980 (Frumkin interactions), a different paper.
