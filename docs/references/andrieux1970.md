---
type: reference
key: andrieux1970
title: "Electrodimerization. I. One-electron irreversible dimerization. Diagnostic criteria and rate determination procedures for voltammetric studies"
authors: ["C. P. Andrieux", "L. Nadjo", "J. M. Savéant"]
container: "Journal of Electroanalytical Chemistry and Interfacial Electrochemistry"
volume: "26"
year: 1970
pages: "147–186"
doi: "10.1016/S0022-0728(70)80072-9"
doi_note: "not printed; from Crossref, whose title stops at the series word Electrodimerization (part number and subtitle as printed on p. 147)"
tags: [voltammetry, solution, ec2, dimerization, pure-kinetic-zone, peak-potential, second-order]
used_in: [echemlab/mechanism.py, examples/literature/olmstead1969_dimerization/]
validated_by: [tests/test_second_order_native.py::test_d1_ec2_pure_kinetic_peak_and_d11_no_negative_concentration, tests/test_second_order_native.py::test_d2_ec2_slopes_in_scan_rate_and_concentration, tests/test_literature_cases.py::test_ec2_template_shifts_19_7_mV_per_decade_of_v_in_its_pure_kinetic_zone, tests/test_literature_cases.py::test_case_slopes, tests/test_literature_cases.py::test_case_reproduces_its_printed_row, examples/literature/olmstead1969_dimerization/]
---

# Andrieux, Nadjo and Savéant 1970

A long theoretical paper on the electrochemical dimerization of a radical made at the electrode
(DIM 1: A⁺ + e⁻ ⇌ A, 2A → A–A; DIM 2 adds the radical's reaction with its parent ion). It maps the
kinetic zones of linear-sweep voltammetry and gives closed forms for the limiting ones. echem-lab uses
only the single-wave DIM 1 results.

## What echem-lab takes from it

- Table 1 (p. 157): the rate law, with k defined by the loss of the radical, −dC_A/dt = kC_A²; twice the
  k of a reaction-rate convention.
- p. 151: the LSV kinetic parameter λ = (RT/F)(kC⁰/v).
- Pure kinetic zone (pp. 160–161): the peak current function 0.527, the peak potential
  E_p = E₁ − 0.902 RT/F + (RT/3F) ln(2λ/3), and a peak shift of 19.7 mV per decade at 25 °C, anodic
  with C⁰ and cathodic with v.
- Zone limit (p. 166): for a peak potential good to 2 mV at 25 °C the pure kinetic formula holds from
  log λ = 0.11.

## Where in echem-lab

- `echemlab/mechanism.py` (`_tpl_ec2`): the EC₂ template; its note gives the factor 2 between the
  paper's k and echem-lab's.
- `examples/literature/olmstead1969_dimerization/`: rows at λ = 24, 100 and 1000 and the two slopes,
  with the closed-form E_p as the target.

## How it is checked

- `tests/test_second_order_native.py::test_d1_ec2_pure_kinetic_peak_and_d11_no_negative_concentration`:
  E_p within 0.1 mV of the closed form and the current function within 10⁻³ of 0.527, for λ from 10⁴
  to 10⁸.
- `tests/test_second_order_native.py::test_d2_ec2_slopes_in_scan_rate_and_concentration`: −19.7 mV per
  decade of v and +19.7 per decade of C⁰, within 0.5 mV.
- `tests/test_literature_cases.py::test_ec2_template_shifts_19_7_mV_per_decade_of_v_in_its_pure_kinetic_zone`:
  the same slope and closed form through the EC₂ template.
- `tests/test_literature_cases.py::test_case_slopes` and `test_case_reproduces_its_printed_row` for the
  case folder.

## Notes

- p. 161: the printed E_p carries (RT/F) ln[⅔·RT/F] in its second term. It must be
  (RT/3F) ln[⅔·RT/F]: only that reproduces the paper's own 25 °C constant of −0.058 V. echem-lab uses
  the corrected form, written as (RT/3F) ln(2λ/3).
- p. 161: the 25 °C peak current is printed without units for D, C⁰ and j; echem-lab uses the
  dimensionless 0.527 instead.
- The DIM 2 results, the other zones and the spherical or polarographic forms are not used.
