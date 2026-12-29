---
type: reference
key: chidsey1991
title: "Free Energy and Temperature Dependence of Electron Transfer at the Metal-Electrolyte Interface"
authors: ["C. E. D. Chidsey"]
container: "Science"
volume: "251"
year: 1991
pages: "919–922"
doi: "10.1126/science.251.4996.919"
doi_note: "not printed on the 1991 pages (publisher's cover sheet only); erratum Science 252 (1991) 631, doi 10.1126/science.252.5006.631.c"
tags: [marcus-theory, electron-transfer, monolayer, rate-law, overpotential, reorganisation-energy]
used_in: [echemlab/surface.py, echemlab/rates.py, echemlab/literature.py, echemlab/mechanism.py, echemlab/solution.py, app_parts/sidebar.py]
validated_by: [tests/test_marcus_solution.py::test_log_rate_matches_the_chidsey_table, tests/test_literature_cases.py::test_case_reproduces_its_printed_row, examples/literature/chidsey1991_mhc/, tests/test_marcus_solution.py::test_marcus_cv_matches_an_independent_method_of_lines]
---

# Chidsey 1991

Chidsey measures the rate of electron transfer of a ferrocene group held at a fixed distance
from a gold electrode by an alkanethiol monolayer, using potential steps over a wide range of
overpotential and at three temperatures. The rate levels off at large overpotential instead of
growing exponentially, which Butler–Volmer kinetics cannot give. He explains it by summing a
Marcus rate over the occupied or empty electronic states of the metal, weighted by the Fermi
function. That model is now called Marcus–Hush–Chidsey. A separate erratum corrects two
details.

## What echem-lab takes from it

- Eqs. 4–6 (p. 921): the rate as a sum over metal states of a Marcus rate times the Fermi
  occupancy (reduction) or vacancy (oxidation).
- Eqs. 7–8 (p. 921), with the erratum (Science 252 (1991) 631): the same sum as an integral of a
  Gaussian in the state energy times a Fermi factor. The printed width factor is misprinted and
  the erratum gives the corrected one; echem-lab uses the corrected form.
- Fitted parameters (p. 921): λ = 0.85 eV and υρ = 6.73 × 10⁴ s⁻¹ eV⁻¹ at 25 °C, with υρ chosen so
  that k_f + k_b = 2.5 s⁻¹ at E⁰′.
- Fig. 3 (p. 920), caption: three measured rate constants, 2.33 s⁻¹ at E⁰′, 276 s⁻¹ at
  +0.323 V and 2980 s⁻¹ at −0.577 V.

## Where in echem-lab

- `echemlab/surface.py` (`marcus_log_kred`): ln(k_red/k_s) of Marcus–Hush–Chidsey kinetics, the
  integral of eqs. 7–8 normalised to k_s at E⁰′, with k_ox = k_red·e^η. echem-lab takes the
  working form from Weber and Creager 1994; it is the same integral as Chidsey's corrected
  eq. 8 with the same sign of η.
- `echemlab/rates.py` (`MarcusTable`): the same rate as a table read from a spline, shared by
  solution couples and layers.
- `echemlab/literature.py`: the literature case evaluates the rate law at a set overpotential
  and the decay rate of a simulated potential step, as Chidsey measured k_f + k_b (Fig. 3).
- `echemlab/mechanism.py`, `echemlab/solution.py`, `app_parts/sidebar.py`: a transfer with a
  reorganisation energy λ runs Marcus–Hush–Chidsey kinetics.
- Manual: `docs/manual/08_literature_cases.md`, `docs/manual/11_methods_references.md`.

## How it is checked

- `tests/test_marcus_solution.py::test_log_rate_matches_the_chidsey_table`: `marcus_log_kred`
  against a high-precision evaluation of the corrected eqs. 7–8 at λ = 0.85 and 0.5 eV and eight
  overpotentials, to 2e-8 in ln k.
- Literature case `examples/literature/chidsey1991_mhc/`, run by
  `tests/test_literature_cases.py::test_case_reproduces_its_printed_row`: the layer at the
  fitted λ, with k_s computed from λ and υρ, reproduces the three rate constants printed in the
  Fig. 3 caption (p. 920), both from the rate law and from the decay of a simulated potential
  step, within 0.10 in log₁₀ k.

## Notes

- The paper derives the law only for a surface-bound centre at a fixed distance, with the rate in
  s⁻¹. echem-lab also applies the same dependence on η to a diffusing couple with k⁰ in cm/s;
  the paper does not make that extension.
- At E⁰′ the corrected equations with the fitted λ and υρ give 2.60 s⁻¹, a little above the
  printed 2.5 s⁻¹. The case uses the value computed from the equations.
- The paper gives no closed form for k_s against λ. From the corrected eqs. 7–8 (our
  derivation), k_s = υρ k_BT · I with I → π e^(−λ/4k_BT) for λ ≫ k_BT; the limit is within
  10 % of the integral from λ ≈ 0.5 eV up. υρ is not known a priori, so echem-lab fits k_s and
  λ as separate parameters.
- Eq. 3 puts α on the oxidation term, the reverse of the usual convention. It is not used.
- Note 23 (p. 922) prints υρ and υ as about 10⁻⁵; the fitted value, and the note's own formula,
  give about 10⁵.
