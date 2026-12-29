---
type: reference
key: nadjo1973
title: "Linear sweep voltammetry: kinetic control by charge transfer and/or secondary chemical reactions. I. Formal kinetics"
authors: ["L. Nadjo", "J. M. Savéant"]
container: "Journal of Electroanalytical Chemistry and Interfacial Electrochemistry"
volume: "48"
year: 1973
pages: "113–145"
doi: "10.1016/S0022-0728(73)80300-6"
doi_note: "not printed; from Crossref, whose title stops before the part number and subtitle (title as printed on p. 113)"
tags: [linear-sweep-voltammetry, ec2, dimerization, disp1, kinetic-zones, peak-potential]
used_in: [docs/manual/08_literature_cases.md, docs/manual/11_methods_references.md]
validated_by: [tests/test_second_order_native.py::test_d1_ec2_pure_kinetic_peak_and_d11_no_negative_concentration, tests/test_second_order_native.py::test_d2_ec2_slopes_in_scan_rate_and_concentration, tests/test_second_order_native.py::test_d4_disp1_against_ece_and_i4, tests/test_literature_cases.py::test_ec2_template_shifts_19_7_mV_per_decade_of_v_in_its_pure_kinetic_zone, tests/test_literature_cases.py::test_disp_template_disp1_limit]
---

# Nadjo and Savéant 1973

Linear sweep voltammetry of a reduction followed by a chemical step, with slow electron transfer
included. For each scheme (first-order follow-up, dimerization, ECE, DISP1, DISP2) the authors
add a Butler–Volmer step to the follow-up chemistry, solve the integral equations numerically
for α = 0.5 (Tables 1–10) and draw kinetic-zone diagrams. The zone criterion is a 2 mV error on
the peak potential. Planar, semi-infinite diffusion throughout.

## What echem-lab takes from it

- Dimerization, pure kinetic zone: eq. 30 (p. 127) gives the peak position, shifted by
  (RT/3nF) ln of the dimensionless rate, and eq. 31 (p. 127) and Table 5 (p. 126) give the
  peak current function 0.527; Table 5's limit column gives 0.902 for the shifted peak
  potential, which eq. 31 misprints (Notes). The peak moves by 19.7/n mV per decade of scan
  rate in the cathodic direction and by the same amount per decade of concentration in the
  other direction (p. 127).
- The rate constant of the dimerization is defined by the loss of the radical (eq. 25, p. 125),
  twice echem-lab's rate-of-reaction constant k (k_d = 2k).
- DISP1 limit (p. 135): ξ_p → 0.783 − ½ ln(λ/2) with ψ_p → 0.992 (Table 7, p. 136). This puts
  it (RT/2F) ln 2 (8.9 mV at 25 °C) on the cathodic side of the ECE position. The paper does
  not print this shift, but it follows from the limit on p. 135. echem-lab derives the same
  one for its tests.
- Zone limit between the mixed (KO) and the pure-kinetic (KP) zones of the dimerization at
  log λ = 0.13 (p. 125; eqs. 36–37, p. 127).
- Labels of the B ⇌ C constants in ECE and DISP (p. 131): k_b is printed over the forward arrow,
  the reverse of the labelling echem-lab's documentation attributes to Bard.

## Where in echem-lab

- The paper is not cited in a module; it supports the closed forms of the second-order tests and
  the manual: `docs/manual/08_literature_cases.md` (the dimerization and DISP cases) and
  `docs/manual/11_methods_references.md` (the references table).
- The `olmstead1969_dimerization` case takes the same pure-kinetic peak from Andrieux,
  Nadjo and Savéant 1970 and does not cite this paper; the manual's section on the case
  names this paper as the print with the correct prefactor.

## How it is checked

- `tests/test_second_order_native.py::test_d1_ec2_pure_kinetic_peak_and_d11_no_negative_concentration`:
  E_p within 0.1 mV of the pure-kinetic closed form at λ = 10⁴, 10⁶ and 10⁸ and ψ_p within 10⁻³ of
  0.527, with the same coefficient 0.902.
- `tests/test_second_order_native.py::test_d2_ec2_slopes_in_scan_rate_and_concentration`: the slopes
  of ∓19.7 mV per decade of v and of c⁰, within 0.5 mV.
- `tests/test_second_order_native.py::test_d4_disp1_against_ece_and_i4`: DISP1 against ECE, a shift
  of −(RT/2F) ln 2 = −8.90 mV within 0.2 mV and ψ_p within 1 % of 0.992. The ECE reference uses
  −0.780 from Nicholson and Shain; this paper's −0.783 differs by 0.08 mV.
- `tests/test_literature_cases.py::test_ec2_template_shifts_19_7_mV_per_decade_of_v_in_its_pure_kinetic_zone`
  and `::test_disp_template_disp1_limit`: the same two limits through the app's mechanism
  templates, within 0.5 mV.

## Notes

- Eq. 31 prints ξ′_p = 0.502; Table 5 (p. 126), whose entries run toward it, and Andrieux,
  Nadjo and Savéant 1970 all give 0.902. With 0.502 the peak would sit 10.3 mV too positive.
- The closed form in the first two tests, the (RT/3nF) prefactor and 0.902, is the one of
  eq. 30 and Table 5; the tests cite Andrieux et al. 1970 for it, with the prefactor
  misprint of that paper corrected.
- The paper's zone limit is log λ = 0.13, against 0.11 in Andrieux et al. 1970 (p. 166).
  The manual's dimerization case uses 0.11 for the zone edge and names 0.13 in its source
  note; the test values (λ ≥ 10³) lie well inside both.
- Tables 2–4 and 6–10 (slow charge transfer, the DISP2 pure-kinetic position) are not used.
