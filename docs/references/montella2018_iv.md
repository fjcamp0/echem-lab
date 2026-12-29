---
type: reference
key: montella2018_iv
title: "Further investigation of the equivalence of staircase and linear sweep voltammograms. IV - Averaged-current staircase voltammetry applied to electrochemical reactions involving soluble species"
authors: ["C. Montella"]
container: "Journal of Electroanalytical Chemistry"
volume: "817"
year: 2018
pages: "73–88"
doi: "10.1016/j.jelechem.2018.03.050"
related: ["C. Montella, J. Electroanal. Chem. 808 (2018) 348–361, doi 10.1016/j.jelechem.2017.12.016 (Part III, adsorbed species; key montella2018)"]
tags: [staircase-voltammetry, sampling-parameter, reversible-couple, linear-sweep-equivalence]
used_in: [app_parts/sidebar.py]
validated_by: [tests/test_staircase_technique.py::test_g5_sampling_at_gamma_0_3_reproduces_the_cv_peak]
---

# Montella 2018 (Part IV)

Part IV of a series on when a staircase voltammogram equals the linear-scan one, here for
soluble species. It writes the staircase current of a reversible couple in closed form, finds
the sampling position within each step that makes a sampled staircase match the ramp, and
compares that with the step-averaged current. It then adds electron-transfer kinetics,
uncompensated resistance and double-layer charging numerically.

## What echem-lab takes from it

- Sampling parameter γ (p. 73; eq. 8, p. 75): a sampled staircase datum is read at time
  (n + γ − 1)ΔT of step n, so γ = 1 is the end of the step; eq. 19 (p. 76) is the sampled
  current of a reversible couple under semi-infinite planar diffusion. echem-lab's
  `Acquisition.gamma` uses the same convention.
- Statement after eq. 20 (p. 76), repeated in the conclusion (p. 82): for a reversible couple
  without ohmic drop or double-layer charging, under semi-infinite planar diffusion, the γ
  that best matches the cyclic staircase to the CV (least mean squared deviation, eq. 15,
  p. 75) is close to 0.3, as the author had found earlier (J. Electroanal. Chem. 796 (2017)
  96). The match needs small steps, |z|fΔE ≤ 0.5 (12.8 mV at 25 °C, one electron); Fig. 1
  (p. 77) gives γopt = 0.276, 0.282 and 0.287 at |z|fΔE = 1, 0.5 and 0.25. The same holds
  for an inlaid disk (Appendix B, p. 85) at |z|fΔE = 0.2 (about 5 mV).
- Limits of that value (conclusion, p. 82): in a thin-layer cell the optimal γ depends on the
  sweep rate and falls between 0 and 0.3 as the sweep rate rises (Fig. 2, p. 78: 0.07 at
  L = 0.2); with finite electron-transfer rate, ohmic drop or double-layer charging it varies
  non-monotonically with sweep rate, and in some cases the staircase sampled at its best γ
  still differs clearly from the cyclic voltammogram (Figs. 3 and 4 of the paper). The
  step-averaged current stays close to the ramp in those cases, provided the step is small
  (p. 82).

## Where in echem-lab

- `app_parts/sidebar.py` (`STAIRCASE_HELP`, and the γ input of `staircase_acquisition`,
  default 0.3): the help text points to this paper for γ = 0.3 reproducing the CV of a solution
  couple.

## How it is checked

- `tests/test_staircase_technique.py::test_g5_sampling_at_gamma_0_3_reproduces_the_cv_peak`:
  for a reversible couple with semi-infinite planar diffusion, 0.1 V/s and a 5 mV step, the
  forward peak sampled at γ = 0.3 is 1.002 ± 0.005 of the Randles–Ševčík peak (1.0017
  measured). Sampled at the end of each step it is about 14 % low (0.861). That figure is
  echem-lab's own measurement, not the paper's.

## Notes

- The paper's "close to 0.3" rounds fitted optima of 0.28–0.29 (Fig. 1, p. 77); it gives no
  figure for the loss from sampling at the end of a step.
- The 0.3 claim is for a reversible couple, small steps and semi-infinite planar or disk
  diffusion. It does not cover a thin layer, slow kinetics, R_u or C_dl (see the limits
  above); there the step average is the safer reading.
- The file read is the printed article, so the pages above are the journal's.
