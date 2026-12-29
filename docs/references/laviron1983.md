---
type: reference
key: laviron1983
title: "Electrochemical reactions with protonations at equilibrium. Part VIII. The 2e, 2H⁺ reaction (nine-member square scheme) for a surface or for a heterogeneous reaction in the absence of disproportionation and dimerization reactions"
authors: ["E. Laviron"]
container: "Journal of Electroanalytical Chemistry and Interfacial Electrochemistry"
volume: "146"
year: 1983
pages: "15–36"
doi: "10.1016/S0022-0728(83)80110-7"
doi_note: "Crossref gives the series title only; the part number and subtitle are as printed"
related: ["E. Laviron, Electrochemical reactions with protonations at equilibrium. Part X. The kinetics of the p-benzoquinone/hydroquinone couple on a platinum electrode, J. Electroanal. Chem. 164 (1984) 213–227, doi:10.1016/S0022-0728(84)80207-7 (companion: constants of p-benzoquinone and the closed form of E°)"]
tags: [square-scheme, protonation, quinone, two-electron, ph-dependence, surface-voltammetry]
used_in: [echemlab/literature.py, examples/literature/laviron1984_quinone/, tests/test_chain_oracle.py, docs/manual/08_literature_cases.md, docs/manual/11_methods_references.md]
validated_by: [tests/test_literature_cases.py::test_quinone_case_targets_are_the_closed_form, tests/test_literature_cases.py::test_quinone_case_raises_no_sense_warning_at_any_row, tests/test_chain_oracle.py::test_the_closed_form_variance_is_the_slope_of_the_populations, tests/test_chain_oracle.py::test_reversible_chain_is_the_oracle, tests/test_literature_cases.py::test_case_reproduces_its_printed_row, examples/literature/laviron1984_quinone/]
---

# Laviron 1983 (with Part X, 1984)

Part VIII is a theory of the two-electron, two-proton reaction written as a nine-member square
scheme: three rows of one-electron couples (oxidised, semiquinone, reduced) joined by six
protonations. It treats a surface (Langmuir) layer or a heterogeneous reaction with equal
diffusion coefficients, with the protonations at equilibrium and no disproportionation or
dimerisation. Under those assumptions the scheme behaves as two successive one-electron
couples with apparent potentials E_r1 and E_r2 and apparent rate constants.
Part X (1984) applies it to p-benzoquinone/hydroquinone on platinum, gives the six pKa and two
standard potentials, and the closed form of the apparent E° of the couple against pH.

## What echem-lab takes from it

From Part VIII (1983):

- Eqs. 7–13 (p. 17): at equilibrium each one-electron couple obeys the Nernst relation, for a
  surface and for a heterogeneous reaction alike.
- Eqs. 18–21 (p. 18): the four relations that close the squares, e.g.
  E₁° − E₂° = (2.3RT/F)(pKa2 − pKa1). Three of them give the potentials echem-lab infers for the
  quinone case (eqs. 19, 20 and 21).
- Eqs. 79–84 (p. 30): the nine-member scheme is "kinetically equivalent to two successive ladder
  schemes", with equilibrium potentials E_r1 and E_r2 (eqs. 81–82) and
  ρ_s = exp[(F/2RT)(E_r1 − E_r2)] (eq. 83), whose square is the global constant of semiquinone
  formation.
- Assumptions (p. 16): α = 0.5 and equal D for species of the same oxidation state.

From Part X (1984), constants and the closed form for p-benzoquinone:

- Eqs. 3–5 (p. 214): the sums f13, f24, f56 of the protonated and unprotonated forms of each
  column.
- Eqs. 18–19 (p. 218): E_r1 and E_r2; eq. 11 (p. 215): E° = ½(E_r1 + E_r2).
- Constants (p. 216): pKa4 = 4.1, pKa5 = 9.85, pKa6 = 11.4; pKa2 = −1 adopted; pKa3 = −7 adopted;
  pKa1 not known, taken so negative that its terms drop out between pH 0 and 7. Potentials against
  NHE: E3° = 0.099 V (p. 216), E5° = 0.459 V (p. 218); measured line E° = 0.700 V at pH 0 with slope
  −0.0592 V per pH (p. 217).

## Where in echem-lab

- `examples/literature/laviron1984_quinone/`: the quinone case, the square less its two cations. The
  full scheme is fixed by eight constants, six pKa and two standard potentials (Part VIII, p. 17).
  Three potentials (E3°, E4°, E6°) are inferred from the closing relations; the case file says for
  each constant whether it is printed, inferred or chosen. The apparent E⁰′ against pH is the closed
  form of eq. 11.
- `echemlab/literature.py`: the mV-per-pH observable of a case, with the quinone case as its
  example.
- `tests/test_chain_oracle.py`: the chain of surface couples S0 ⇌ S1 ⇌ S2 uses eqs. 7–13
  (Nernst on each couple) and the constant ρ_s of eq. 83. The paper prints no current–potential
  curve for this case; the oracle formula for the current, the one-peak condition ρ_s ≤ 4 and
  the ρ_s = 2 identity with two independent sites are echem-lab's own derivation.
- Manual: `docs/manual/08_literature_cases.md` (section 8.10),
  `docs/manual/11_methods_references.md` (row "Redox chain").

## How it is checked

- `tests/test_literature_cases.py::test_quinone_case_targets_are_the_closed_form`: each pH row
  equals the closed form of eq. 11 to 0.01 mV, E5° and the four pKa are the printed values, and
  the inferred E3° equals E2° − 59.16 mV·(pKa4 − pKa3) (eq. 19), within 0.5 mV of the printed
  0.099 V.
- `tests/test_literature_cases.py::test_quinone_case_raises_no_sense_warning_at_any_row`: the
  cited square is chemically sensible at every pH of the rows.
- `tests/test_literature_cases.py::test_case_reproduces_its_printed_row` (quinone rows): the
  simulated CV midpoint against the closed form of eq. 11 within 1 mV at pH 0–14.
- `tests/test_chain_oracle.py::test_the_closed_form_variance_is_the_slope_of_the_populations`:
  p₁²/(p₀p₂) = ρ_s² at every potential.
- `tests/test_chain_oracle.py::test_reversible_chain_is_the_oracle`: the reversible chain
  against the closed form built on those relations.

## Notes

- Part X, p. 218, prints "pKa3 = −1" in the sentence giving E2° = 0.756 V; only the adopted
  −7 gives 0.756 V (with −1 it would be 0.401 V). The case uses −7.
- The closed form above pH 10 is theory with these constants, not data: the paper says the
  system is complicated there by addition of OH⁻ (p. 217).
- The measured line E° = 0.700 V at pH 0 sits 8 mV above the closed form at pH 0
  (0.6918 V); the paper calls the agreement good (p. 217).
- Part VIII prints no i–E curve for the reversible two-electron surface wave; it refers to
  Part VII for the quantities ρ and E_t.
- The kinetic rate constants of Part X (Tafel plots on platinum, Figs. 4, 6, 7 and Tables 1–3,
  pp. 218–224) are not used.
