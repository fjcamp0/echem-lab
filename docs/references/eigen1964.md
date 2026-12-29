---
type: reference
key: eigen1964
title: "Proton Transfer, Acid-Base Catalysis, and Enzymatic Hydrolysis. Part I: Elementary Processes"
authors: ["M. Eigen"]
container: "Angewandte Chemie International Edition in English"
volume: "3"
year: 1964
pages: "1–19"
doi: "10.1002/anie.196400011"
doi_note: "not printed; from Crossref, which capitalises the subtitle (title as printed on p. 1)"
tags: [proton-transfer, diffusion-controlled, recombination-rate, sense-warnings]
used_in: [echemlab/sense.py, docs/manual/03_simulate.md, docs/manual/11_methods_references.md]
validated_by: [tests/test_sense.py::test_protonation_above_diffusion_limit, tests/test_sense.py::test_surface_protonation_above_limit_and_infinite_is_equilibrium]
---

# Eigen 1964

Part I of a review of proton transfer in water, from relaxation (temperature-jump and
field-pulse) measurements. It treats the recombination of H⁺ with a base, or of HO⁻ with an
acid, as a diffusion-controlled encounter followed by a proton jump inside the encounter
complex, and tabulates the recombination rate constants (Table 4). Part II of the review, on
catalysis and enzymes, is a separate paper.

## What echem-lab takes from it

- The encounter rate constant for protolytic reactions is generally 10¹⁰–10¹¹ M⁻¹ s⁻¹, and it is
  the maximum value of the overall recombination rate constant (p. 5).
- For "normal" acids the measured recombination constants lie between 10⁹ and 10¹¹ M⁻¹ s⁻¹
  (p. 10).
- Table 4 (pp. 8–9): almost all aqueous values of k_H⁺ lie at or below 10¹¹ M⁻¹ s⁻¹. The exception
  is H⁺ + HO⁻, 1.4 × 10¹¹ (Table 4a, p. 8), described on p. 6 as faster than any other reaction of
  its charge type in water. HF/F⁻ and sulfate sit at about 10¹¹.

These support 10¹¹ M⁻¹ s⁻¹ as the top of the usual range for a protonation k_f, not as a hard
physical ceiling.

## Where in echem-lab

- `echemlab/sense.py` (`K_PROTONATION_MAX` = 1e11 M⁻¹ s⁻¹ and `K_PROTONATION_SOURCE`, the latter
  printed in every protonation k_f warning): a k_f above the bound is flagged as faster than the
  encounter of H⁺ with its base; the source text names H⁺ + HO⁻ as a known faster case that is
  flagged too.
- `docs/manual/03_simulate.md` (the chemical-sense warnings table, protonation row) and
  `docs/manual/11_methods_references.md` (references table).

## How it is checked

- `tests/test_sense.py::test_protonation_above_diffusion_limit`: k_f = 1e12 M⁻¹ s⁻¹ is warned and
  the note names Eigen and the diffusion limit; k_f = 1e11 is not warned (the comparison is a
  strict >). The test uses no number of the paper other than the threshold.
- `tests/test_sense.py::test_surface_protonation_above_limit_and_infinite_is_equilibrium`: the
  same bound on a surface square: kH = 1e13 is warned, +inf is not.

## Notes

- One number serves every protonation, whatever the charges of the base. The encounter limit
  depends on charge and size (eq. 10, p. 5): oppositely charged pairs are faster, and like charges
  near the site lower it by a factor of 2–3 (p. 11).
- Table 4 values are mostly at zero ionic strength and 283–298 K (p. 10); they are orders of
  magnitude, not error bars.
- The same threshold's source text also cites Bard, Faulkner and White 2022, §3.5.4(g),
  p. 162, whose 10¹¹–10¹² M⁻¹ s⁻¹ is the pre-exponential factor anticipated for an
  electron self-exchange reaction; echem-lab reads it as the order of a bimolecular rate
  constant in general (see the Bard 2022 chapter 3 entry). The threshold itself is Eigen's.
