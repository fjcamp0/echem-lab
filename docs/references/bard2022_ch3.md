---
type: reference
key: bard2022_ch3
title: "Basic Kinetics of Electrode Reactions"
authors: ["A. J. Bard", "L. R. Faulkner", "H. S. White"]
container: "Electrochemical Methods: Fundamentals and Applications, 3rd ed., Wiley, Hoboken (ch. 3)"
year: 2022
pages: "123–125, 162"
doi_note: "none (book; no Crossref record); ISBN 9781119334064, printed on the copyright page"
tags: [transition-state-theory, rate-constant-limits, homogeneous-kinetics, sense-warnings]
used_in: [echemlab/sense.py, docs/manual/03_simulate.md]
validated_by: [tests/test_sense.py::test_implied_deprotonation_above_kT_h]
---

# Bard, Faulkner and White 2022, chapter 3

Chapter 3 of the third edition of the standard textbook, on the kinetics of electrode reactions.
echem-lab takes two upper bounds on solution rate constants from it, both used by the
chemical-sense warnings that flag a rate constant no real step could have.

## What echem-lab takes from it

- §3.1.3 (Transition State Theory), eq. 3.1.14 (p. 125): the rate constant of an elementary step
  is κ(kT/h)·exp(−ΔG‡/RT), κ being the transmission coefficient between 0 and 1. The derivation runs
  over pp. 124–125. With no barrier and κ = 1 this reduces to kT/h, about 6.2 × 10¹² s⁻¹ at 25 °C.
  Using that as the ceiling of a first-order rate constant is echem-lab's reading of the equation;
  the book does not state a ceiling.
- §3.5.4(g) (Predictions for Homogeneous Reactions, p. 162): from Marcus theory the self-exchange
  rate constant k_ex relates to the electrode k⁰ through their pre-exponential factors (eq. 3.5.51),
  and A_ex is "anticipated" as 10¹¹–10¹² M⁻¹ s⁻¹ (p. 162, ref. 101 of the book). echem-lab reads
  that range as the order of magnitude of a bimolecular rate constant with no barrier.

## Where in echem-lab

- `echemlab/sense.py` (`k_first_order_max`, `K_FIRST_ORDER_SOURCE`): k_B·T/h as the largest
  first-order rate constant. echem-lab warns when a protonation implies a deprotonation
  k_b = k_f·10^(−pKa) above it, and the message cites eq. 3.1.14.
- `echemlab/sense.py` (comment above `K_PROTONATION_MAX` and `K_PROTONATION_SOURCE`): the
  10¹¹–10¹² M⁻¹ s⁻¹ range is quoted beside Eigen's encounter limit; the threshold itself, 10¹¹, is
  Eigen's (see the Eigen 1964 entry).
- `docs/manual/03_simulate.md` (the chemical-sense warnings table): the protonation and the
  deprotonation rows.

## How it is checked

- `tests/test_sense.py::test_implied_deprotonation_above_kT_h`: k_B·T/h equals 6.21 × 10¹² s⁻¹ to
  0.1 %, and a k_b implied above it names k_B·T/h and eq. 3.1.14 in the warning.
- The 10¹¹–10¹² range enters only the text of the protonation warning; no test uses its numbers.

## Notes

- The page's range belongs to the pre-exponential factor of an electron self-exchange reaction in
  solution, which the book only anticipates; the code and manual state it for a bimolecular
  reaction in general.
- Footnote 4 (p. 125) notes that for a second-order step the same form carries units of M⁻¹ s⁻¹
  through the standard-state concentration, so with no barrier the book's own bimolecular prefactor
  is kT/h, about 6 × 10¹² M⁻¹ s⁻¹: above the p. 162 range, which is therefore not a no-barrier
  bimolecular rate in the book's terms.
