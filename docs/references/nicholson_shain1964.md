---
type: reference
key: nicholson_shain1964
title: "Theory of Stationary Electrode Polarography. Single Scan and Cyclic Methods Applied to Reversible, Irreversible, and Kinetic Systems"
authors: ["R. S. Nicholson", "I. Shain"]
container: "Analytical Chemistry"
volume: "36"
year: 1964
pages: "706–723"
doi: "10.1021/ac60210a007"
related: ["R. S. Nicholson, I. Shain, Correction. Theory of Stationary Electrode Polarography, Anal. Chem. 36 (1964) 1212, doi:10.1021/ac60213a053 (corrects eq. 87, p. 722, which echem-lab does not use)"]
tags: [voltammetry, solution, reversible, ec-mechanism, catalytic, peak-potential, working-curve]
used_in: [echemlab/peaks.py, echemlab/start_values.py, echemlab/series.py, app_parts/peaks_panel.py, examples/literature/nicholson_shain1964_ec/, examples/literature/nicholson_shain1964_catalytic/]
validated_by: [tests/test_peaks.py::test_diffusion_dep_is_nicholson_shain_table_ii, tests/test_core_weights.py::test_reversible_helper_against_nicholson_shain, tests/test_chemistry_cases.py::test_c1_ec_pure_kinetic_peak, tests/test_literature_tables.py::test_c2_ce_table_vii, tests/test_literature_tables.py::test_c2_ec_reversible_table_ix, tests/test_literature_tables.py::test_c2_ec_irreversible_table_x, tests/test_literature_tables.py::test_c2_ec_prime_table_xii, tests/test_literature_tables.py::test_c3_ec_reverse_peak_ratio, tests/test_film_kinetics.py::test_thick_irreversible_film_follows_nicholson_shain, examples/literature/nicholson_shain1964_ec/, examples/literature/nicholson_shain1964_catalytic/]
---

# Nicholson and Shain 1964

The standard theory of linear-sweep and cyclic voltammetry at a stationary planar electrode
with semi-infinite diffusion. It treats a reversible couple, an irreversible one, and several
kinetic cases: a chemical step before the electron transfer (CE), a reversible or irreversible
follow-up step (EC), and a catalytic regeneration (EC′), with and without a switch of the sweep
direction. Results are given as tables of the current function √π·χ against potential and
as working curves of peak potentials and peak-current ratios. All cases are reductions first.
echem-lab uses the tables as printed targets for its solution simulator.

## What echem-lab takes from it

- Eq. 24 (p. 708): E₁/₂ = E⁰ + (RT/nF)·ln√(D_R/D_O), the half-wave potential the tables'
  potential axes refer to.
- Table I (p. 708), reversible peak: √π·χ = 0.4463 at (E − E₁/₂)·n = −28.50 mV. 0.4463 is
  the Randles–Ševčík dimensionless current.
- Table II (p. 710), reversible couple: the anodic peak against the switching potential, from
  34.4 mV at a switch 65/n mV past E₁/₂ down to 29.3 mV at 300/n mV. With the cathodic peak
  of Table I it gives the Nernstian peak separation for a given switch, 57.8/n mV at the last row.
- Table III (p. 710) and eq. 50 (p. 711), irreversible charge transfer: peak √π·χ = 0.4958 and
  the peak potential E_p = E⁰ − (RT/αn_aF)(0.780 + ln√(D_O b) − ln k_s).
- Eq. 83 (p. 718) and Table X (p. 719), EC with an irreversible follow-up: for large k_f/a the
  peak potential is E_p = E₁/₂ − (RT/nF)(0.780 − ln√(k_f/a)), about 30/n mV per decade of sweep
  rate. Table XI (p. 719): the ratio of anodic to cathodic peak current against k_fτ.
- Table VII (p. 714), CE: the half-peak potential. Table IX (p. 718), EC with a reversible
  follow-up: the peak potential. Both on potential axes shifted by a logarithmic term printed
  in the table footnotes.
- Table XII and eq. 85 (p. 720), EC′: the half-peak potential against k_f/a and the plateau
  √π·χ = √(k_f/a).

## Where in echem-lab

- `echemlab/peaks.py` (`diffusion_dep`, `reference`): the Nernstian ΔE_p reference of a CV is
  Table I plus Table II, interpolated linearly in the switch, held at the last row beyond 300/n mV,
  and undefined closer than 65/n mV where the paper prints nothing. It scales with temperature
  as RT/F. `app_parts/peaks_panel.py` draws it as the reference line of the diagnostic chart.
- `echemlab/start_values.py`: the coefficient 0.4463 of Table I (`RS_COEFF`) in the diffusion
  coefficient estimate, and the D-ratio correction of the starting E⁰ from eq. 24.
- `echemlab/series.py`: the reverse peak of an EC mechanism is read onto the baseline of
  Nicholson and Shain's EC working curve (Table XI), through Nicholson's 1966 relation.
- `examples/literature/nicholson_shain1964_ec/` (case VI) and `.../nicholson_shain1964_catalytic/`
  (case VII): literature cases built on Tables X, XI and XII and eqs. 83 and 85.
- Manual: `docs/manual/08_literature_cases.md` (sections 8.6 and 8.7),
  `docs/manual/11_methods_references.md`.

## How it is checked

- `tests/test_peaks.py::test_diffusion_dep_is_nicholson_shain_table_ii`: the reference ΔE_p at
  each of the eight printed switches equals 28.50 mV plus the Table II entry.
- `tests/test_core_weights.py::test_reversible_helper_against_nicholson_shain`: the
  semi-integration helper gives √π·χ = 0.4463 and −28.5 mV, and the anodic peaks of Table II
  within 0.45 mV, always below the table.
- `tests/test_chemistry_cases.py::test_c1_ec_pure_kinetic_peak`: simulated E_p within 0.1 mV of
  eq. 83 and ψ_p within 1e-3 of 0.4958 at k_f/a = 100 and 10⁴.
- `tests/test_literature_tables.py::test_c2_ce_table_vii`, `::test_c2_ec_reversible_table_ix`,
  `::test_c2_ec_irreversible_table_x`, `::test_c2_ec_prime_table_xii`: the printed potential
  within 1 mV and one printed current function per column within 0.5 %.
- `tests/test_literature_tables.py::test_c3_ec_reverse_peak_ratio`: Table XI within 0.02 over
  k_fτ = 0.05–1.25, nine printed pairs.
- `tests/test_film_kinetics.py::test_thick_irreversible_film_follows_nicholson_shain`: a thick
  film follows eq. 50 and Table III (peak current within 0.3 %, E_p within 1 mV).
- `tests/test_literature_cases.py::test_case_reproduces_its_printed_row` for the two cases above:
  Table X within 1 mV, Table XI within 0.02, Table XII within 1 mV, eq. 85 plateau within 1 %.

## Notes

- The correction (Anal. Chem. 36 (1964) 1212) concerns eq. 87 only; echem-lab does not use it.
- Table II (p. 710) heads its switch column "(E₁/₂ − E_λ)n" with negative entries; for a reduction
  the minus sign belongs to (E_λ − E₁/₂). Read the rows as switches 65 to 300/n mV past E₁/₂.
- Two different equations carry the number 83, one on p. 718 (the EC peak potential) and one on
  p. 720 (the catalytic series). Cite them with the page.
- Tables I, VII, IX, X and XII print the minus sign of the potential only on the first row of
  each block; it applies down the block.
- The reverse-peak current of Table XI is measured from the extension of the forward curve;
  a simulator must use the same baseline to compare with it.
- In Table X the peak current changes by only about 10 % over three decades of k_f/a, so the
  peak potential is the useful diagnostic (p. 719).
- The CE and EC-reversible tables assume the chemical step is fast against the sweep
  (l/a large; pp. 714, 717); the tests run them at l/a = 10³.
