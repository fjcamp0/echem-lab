---
type: reference
key: nicholson1965
title: "Theory and Application of Cyclic Voltammetry for Measurement of Electrode Reaction Kinetics"
authors: ["R. S. Nicholson"]
container: "Analytical Chemistry"
volume: "37"
year: 1965
pages: "1351–1355"
doi: "10.1021/ac60230a016"
tags: [cyclic-voltammetry, solution, quasi-reversible, peak-separation, working-curve, rate-constant]
used_in: [echemlab/deltaep.py, echemlab/start_values.py, echemlab/integral_equation.py, echemlab/series.py, app_parts/deltaep_panel.py]
validated_by: [tests/test_deltaep.py::test_solution_curve_reproduces_nicholson_table_i, tests/test_deltaep.py::test_native_engine_reproduces_nicholson_table_i, tests/test_start_values.py::test_k0_from_psi_is_nicholsons_definition_and_bounds_suggest_nothing, tests/test_film_kinetics.py::test_thick_film_follows_nicholson_working_curve, tests/test_literature_tables.py::test_a10_table_ii_at_the_printed_psi, examples/literature/nicholson1965_table2/]
---

# Nicholson 1965

Nicholson shows that for a single quasi-reversible couple in solution, the separation of the
cathodic and anodic peaks of a cyclic voltammogram depends on one dimensionless parameter ψ,
and tabulates n·ΔE_p against ψ. Reading ψ off that curve gives the standard rate constant. The
paper tests this on Cd²⁺ at mercury at four scan rates and discusses how uncompensated
resistance mimics slow kinetics.

## What echem-lab takes from it

- Eqs. 14 and 17 (p. 1352): ψ = γ^α·k_s/(πaD_O)^½, with a = nFv/RT and γ = (D_O/D_R)^½. This
  converts a ψ read from the working curve into k⁰.
- Eqs. 1–7 and 13 (p. 1352): the model behind the curve, planar semi-infinite diffusion of both
  forms with Butler–Volmer kinetics, and the integral equation for the surface flux.
- Initial state (p. 1352): the system starts in equilibrium.
- Conditions of the table (p. 1353): α = 0.5, a start 6.5 RT/nF positive of E_1/2
  (γ·C_O*/C_R* = e^6.5), a switch 141/n mV past E_1/2, one cycle.
- Table I (p. 1353): n·ΔE_p for thirteen values of ψ from 0.1 to 20. It is the reference for the
  working curve.
- Switching potential (p. 1353): once n·|E_λ − E_1/2| exceeds 90 mV the reverse wave changes
  only slightly.
- Table II (p. 1354): n·ΔE_p, ψ and k_s of Cd²⁺ at 48, 60, 90 and 120 V/s.

## Where in echem-lab

- `echemlab/deltaep.py` (`solution_curve`, `invert`, `estimate_solution`): k⁰ from ΔE_p at each
  scan rate. The working curve is simulated for the model's α, n and potential window, not read
  from the printed table; the table is the test.
- `echemlab/start_values.py` (`k0_from_psi`, `rate_estimates`): the starting k⁰ of an E couple
  is taken from ΔE_p on that simulated curve, with eq. 17 for ψ.
- `echemlab/integral_equation.py`: the integral-equation solver for planar diffusion follows
  eqs. 1–7 and 13 and starts at equilibrium as the paper does.
- `echemlab/series.py`: the switching-potential note on how ΔE_p and the peak ratio depend on E_λ.
- Manual: `docs/manual/11_methods_references.md`, `docs/manual/06_series.md`, and
  `docs/manual/08_literature_cases.md` (section 8.3).

## How it is checked

- `tests/test_deltaep.py::test_solution_curve_reproduces_nicholson_table_i`: simulated
  n·ΔE_p(ψ) within 1.6 mV of every pair of Table I.
- `tests/test_deltaep.py::test_native_engine_reproduces_nicholson_table_i`: the same conditions
  run directly on the native engine at each printed ψ, within 1.6 mV.
- `tests/test_start_values.py::test_k0_from_psi_is_nicholsons_definition_and_bounds_suggest_nothing`:
  the starting k⁰ follows eq. 17, and a lower bound alone suggests nothing.
- `tests/test_film_kinetics.py::test_thick_film_follows_nicholson_working_curve`: a thick
  surface film reaches the solution working curve (Table I recomputed without rounding) within
  1 mV.
- `tests/test_literature_tables.py::test_a10_table_ii_at_the_printed_psi`: Table II, with k⁰
  from eq. 17 at the printed ψ, within 3 mV of the printed n·ΔE_p.
- Literature case `examples/literature/nicholson1965_table2/`: Cd²⁺ at four scan rates against
  Table II, tolerance 3 mV in n·ΔE_p.

## Notes

- The 1.6 mV tolerance is just above the largest difference between independent calculations and
  the printed integers (1.56 mV at ψ = 0.75). It is not an accuracy stated by the paper.
- Table I is for α = 0.5 and gives no temperature. ΔE_p is nearly independent of α for
  0.3 < α < 0.7, increasingly so for larger ψ.
- The paper reads "λ is the period of the triangular wave" (p. 1352); from its equations λ is
  the time of the reversal, half a period.
- The paper estimates α = 0.25 for Cd²⁺ (p. 1354), outside the range where ΔE_p is
  α-insensitive. The literature case runs at α = 0.5, the α of the working curve (Fig. 3,
  Table I) from which the paper read ψ, and says so. The paper's D values are not printed.
- The paper's remark that ΔE_p varies by about 20 % with α at ψ = 0.1 was not reproduced by
  an independent simulation (about 8 %). Not used.
- The first printed form of eq. 18 is ambiguous; only the grouping that makes ψ dimensionless
  is sensible. echem-lab handles uncompensated resistance by its own model.
