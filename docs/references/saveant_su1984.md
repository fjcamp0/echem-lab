---
type: reference
key: saveant_su1984
title: "Homogeneous redox catalysis of electrochemical reaction. Part VI. Zone diagram representation of the kinetic regimes"
authors: ["J. M. Savéant", "K. B. Su"]
container: "Journal of Electroanalytical Chemistry and Interfacial Electrochemistry"
volume: "171"
year: 1984
pages: "341–349"
doi: "10.1016/0022-0728(84)80125-4"
doi_note: "not printed; from Crossref, whose title stops at the series title (part number and subtitle as printed on p. 341)"
tags: [voltammetry, solution, redox-catalysis, ec-prime, zone-diagram, second-order]
used_in: [examples/literature/saveant_su1984_catalysis/]
validated_by: [tests/test_second_order_native.py::test_d10_saveant_su_kt_zone, tests/test_literature_tables.py::test_c5_ec_prime_ks_plateau_and_half_wave, tests/test_literature_cases.py::test_case_reproduces_its_printed_row, examples/literature/saveant_su1984_catalysis/]
---

# Savéant and Su 1984

A short communication that maps the linear-sweep behaviour of homogeneous redox catalysis (a mediator
P ⇌ Q, then Q + A → P + B with a second-order rate constant) onto a zone diagram in two parameters,
λ₁ = (RT/F)k₁c_P°/v and γ = c_A°/c_P°. Each zone has its own limiting peak or plateau, listed in a table.

## What echem-lab takes from it

- Scheme and dimensionless problem (pp. 341–343): −dc_Q/dt = k₁c_Q c_A, the same convention as echem-lab's
  second-order step.
- Table 1 (p. 344), three zones: D, no catalysis, the mediator's own wave (Ψ_p 0.446, peak and width as
  for a reversible wave); KS, the kinetic plateau (λ₁γ)^½ with half-wave at E⁰; KT, total catalysis,
  Ψ_p = 0.609γ with ξ_p = 0.409 − ½ ln(λ₁/γ) and ξ_p − ξ_p/2 = 1.41.
- Fig. 1 (p. 343): the zone diagram, boundaries drawn for a 5 % error on the peak or plateau.
  Each case row is a point well inside one zone, confirmed by that zone's own signature (no
  peak and a plateau for KS, Ψ_p/γ for KT, Ψ_p 0.446 for D).

## Where in echem-lab

- `examples/literature/saveant_su1984_catalysis/`: rows for D, KS and KT1; the file's own model
  is the KT1 point.

## How it is checked

- The KT1 test runs the second-order step (`second_order`); the KS test runs the catalytic step
  as pseudo-first-order, k = k₁c_A°, which is the KS condition.
- `tests/test_second_order_native.py::test_d10_saveant_su_kt_zone`: at the KT1 point, Ψ_p/γ within 3 %,
  E_p within 5 mV of the Table 1 form, and ξ_p − ξ_p/2 within 5 mV.
- `tests/test_literature_tables.py::test_c5_ec_prime_ks_plateau_and_half_wave`: no peak, plateau within
  2 % of (λ₁γ)^½, half-wave at E⁰ within 2 mV on both sweeps.
- `tests/test_literature_cases.py::test_case_reproduces_its_printed_row`: the three rows of the case
  folder (D: 0.003, 1 mV, 1 mV; KS: 2 %, 2 mV; KT1: 3 %, 5 mV, 2 mV).

## Notes

- Use Table 1, not the text of p. 345: the text prints the KT peak current with c_P° where c_A° is
  meant, and a KT peak potential whose logarithm argument is not dimensionless and disagrees with
  Table 1.
- p. 344, Table 1: the header says "peak current" over a column that holds the peak potential; the K
  and KD rows point to figures that plot ξ_p/2, not ξ_p. K and KD have no closed form there (curves
  only) and are not targets.
- Costentin and Savéant 2014, sometimes cited for the zone diagram, treats two-electron catalysis and
  is a different paper.
