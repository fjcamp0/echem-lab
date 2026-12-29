---
type: reference
key: young_babbitt1983
title: "Electrochemical Study of the Oxidation of α-Methyldopamine, α-Methylnoradrenaline, and Dopamine"
authors: ["T. E. Young", "B. W. Babbitt"]
container: "The Journal of Organic Chemistry"
volume: "48"
year: 1983
pages: "562–566"
doi: "10.1021/jo00152a029"
doi_note: "Crossref gives the title in sentence case with markup (\".alpha.\" for α); pages 562–566 match the print. The article starts part-way down p. 562 and its Experimental Section ends on p. 566, where the next paper begins."
tags: [catecholamine, dopamine, quinone, cyclization, ece, ph-gated]
used_in: [echemlab/mechanism.py, echemlab/literature.py, docs/manual/08_literature_cases.md, examples/literature/young_babbitt1983_dopamine/]
validated_by: [tests/test_literature_cases.py::test_dopamine_template_is_the_literature_case, tests/test_literature_cases.py::test_dopamine_observed_rate_is_the_gate_and_is_not_simulated, tests/test_literature_cases.py::test_case_reproduces_its_printed_row, examples/literature/young_babbitt1983_dopamine/]
---

# Young and Babbitt 1983

Cyclic voltammetry and chronoamperometry at a carbon-paste electrode of three catecholamines
(α-methyldopamine, α-methylnoradrenaline, dopamine) in 1 M HClO₄ and McIlvaine buffers, 15–30 °C.
Each is oxidised to its o-quinone; once the side-chain ammonium loses its proton, the free amine
adds to the ring (an indoline), and a second oxidation gives the aminochrome. The paper reports the
observed rate against pH (Tables I–III) and the free-amine quinone's own rate (Table IV).

## What echem-lab takes from it

- Dopamine, 25 °C; potentials vs SCE. Printed: k_c = 25.6 s⁻¹ for the free-amine quinone
  (Table IV, p. 564).
- Printed: pKa 9.58 for the quinone's ammonium, from titrating the 3,4-dimethoxy analogue of
  dopamine (p. 564). The data fix only Ka·k_c, so k_c and this pKa go together.
- Printed: eq. 1 (p. 564), 1/k_o = [H⁺]/(Ka·k_c) + 1/k₁, k₁ being the deprotonation rate.
  echem-lab keeps the gate and drops k₁ (not printed), so its rate runs high (most at pH 7.26).
- Printed: k_o at pH 6.33, 6.56, 6.81, 7.01, 7.26 (Table III, 25 °C, p. 564), used as targets.
- Printed: D = 0.54e-5 cm²/s, chronoamperometry in 1 M HClO₄ (p. 562); the other species take
  it.
- Inferred: E⁰′ of dopamine/quinone, the midpoint of the peaks in 1 M HClO₄, pH 0.60 (0.648 and
  0.470 V, p. 562), where the quinone does not cyclize; the paper treats this wave as irreversible
  with α = 0.5 (p. 562), for which the midpoint is E⁰′. Moved to pH 0 by 59.16 mV/pH.
- Inferred: E⁰′ of the cyclized couple, from peaks B and B′ read off Fig. 4 (p. 563, pH 6.81),
  good to a few tens of mV; the pH slope is assumed. The paper prints no E⁰′.
- Chosen: the paper calls the sequence ECC, its last step a homogeneous redox transfer (pp. 562–563;
  Scheme I, p. 565, draws the cross exchange between the two couples). echem-lab oxidises the
  cyclized species at the electrode only (ECE), both couples Nernstian (no k⁰ given).

## Where in echem-lab

- `examples/literature/young_babbitt1983_dopamine/`: the case, with the provenance of every
  constant.
- `echemlab/mechanism.py`, template `Dopamine (2e⁻/2H⁺, cyclization)`: the same species,
  couples and gated step.
- `echemlab/literature.py`, `observed_rate`: `log10_k_obs` rows are not simulated; the rate is
  k_c times the free-amine fraction at the row's pH.
- `docs/manual/08_literature_cases.md`, section 8.14.

## How it is checked
- `tests/test_literature_cases.py::test_dopamine_observed_rate_is_the_gate_and_is_not_simulated`:
  `observed_rate` equals the gate formula at each Table III pH without a run, about ten-fold
  per pH unit.
- `tests/test_literature_cases.py::test_case_reproduces_its_printed_row`: the five Table III rows
  within 0.15 in log₁₀ (largest residual 0.137 at pH 7.26, mostly the missing k₁) and the CV
  midpoint in 1 M HClO₄ within 1 mV.
- `tests/test_literature_cases.py::test_dopamine_template_is_the_literature_case`: template and
  case agree.

## Notes
- The HClO₄ midpoint row only checks the file: E⁰ came from it, and a Nernstian couple gives about
  29 mV of separation, not the 178 mV printed (p. 562).
