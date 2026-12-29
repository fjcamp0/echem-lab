---
type: reference
key: currie1995
title: "Nomenclature in evaluation of analytical methods including detection and quantification capabilities (IUPAC Recommendations 1995)"
authors: ["L. A. Currie"]
container: "Pure and Applied Chemistry"
volume: "67"
year: 1995
pages: "1699–1723"
doi: "10.1351/pac199567101699"
doi_note: "not printed; from Crossref"
tags: [calibration, detection-limit, quantification-limit, iupac, nomenclature]
used_in: [echemlab/calibrate.py, docs/manual/16_calibration.md, docs/manual/11_methods_references.md]
validated_by: [tests/test_calibrate.py::test_line_recovers_slope_noise_lod_over_seeded_replicates]
---

# Currie 1995

The IUPAC recommendation on the vocabulary of analytical measurement. Its §3.7 (pp. 1708–1716)
defines the critical value L_C (the decision threshold), the minimum detectable value L_D (a
property of the method, fixed by the false-positive and false-negative probabilities) and the
minimum quantifiable value L_Q, and gives their expressions under stated conditions.

## What echem-lab takes from it

echem-lab computes its detection and quantification limits with the ICH Q2(R1) constants
LOD = 3.3·s/b and LOQ = 10·s/b. This paper is cited as the IUPAC reading of those constants and
for the conditions under which they hold:

- For α = β = 0.05, normal data and a known, constant σ, the detection limit in the signal domain is
  2 × 1.645σ = 3.29σ (eq. 17, p. 1712; eq. 13, p. 1711), and in concentration x_D = S_D/A with the
  slope A known (eq. 18, p. 1713). ICH's 3.3 is that number rounded up.
- The σ in it is σ_o, the standard deviation of the net signal at zero, which equals the blank's
  standard deviation only when the variance of the blank estimate is negligible (eq. 16, p. 1712).
- With σ estimated from few data, Currie uses Student's t and a non-centrality factor δ instead of
  the normal quantile (eqs. 11 and 14, pp. 1710–1711), and with slope and intercept estimated from
  the calibration, a factor K/I on the slope's error that can be much greater than one (eq. 20,
  p. 1714). The limit is then usually larger than 3.29σ.
- The quantification limit L_Q = 10σ with a default relative standard deviation of 10 % (eqs. 21–22,
  p. 1715), which is the 10 of the ICH formula.

## Where in echem-lab

- `echemlab/calibrate.py` (`SOURCES["LOD_IUPAC"]`, written into every calibration manifest): the
  3.29σ statement with its conditions and a pointer to eqs. 16–18 (pp. 1712–1713).
- `echemlab/calibrate.py` (`_detection`, the `s_basis` text when blanks are available): says that σ_o
  is close to the blank's SD only when the intercept's variance is negligible (eq. 16).
- `docs/manual/16_calibration.md` (the IUPAC entry of the section on LOD and LOQ) and
  `docs/manual/11_methods_references.md` (LOD, LOQ row).

No code computes anything from this paper: the constants are ICH's, and echem-lab reports limits
only, with no critical value or detection decision.

## How it is checked

- `tests/test_calibrate.py::test_line_recovers_slope_noise_lod_over_seeded_replicates` asserts, over
  2000 seeded replicates, that (LOD·b/3.3)² averages σ² within 3 % and that LOQ = LOD·10/3.3: the
  ICH constants. No test uses a number of this paper; a Currie-based test would need σ_o and the K/I
  factor of eq. 20.

## Notes

- Currie warns that a limit is not "simply" a fixed multiple of a background standard deviation
  (p. 1711, Note 2), and that parameters taken from a calibration that does not cover the whole
  measurement process can make the limit much too small (p. 1714).
- Currie's paper does not mention ICH.
