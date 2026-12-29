---
type: reference
key: laborda2013
title: "Asymmetric Marcus–Hush theory for voltammetry"
authors: ["E. Laborda", "M. C. Henstridge", "C. Batchelor-McAuley", "R. G. Compton"]
container: "Chemical Society Reviews"
volume: "42"
year: 2013
pages: "4894–4905"
doi: "10.1039/c3cs35487c"
tags: [marcus-hush, electron-transfer, asymmetry, butler-volmer, review]
used_in: [app_parts/sidebar.py]
validated_by: []
---

# Laborda 2013

A tutorial review of the asymmetric Marcus–Hush (AMH) model of electron transfer at
electrodes. It extends the symmetric Marcus–Hush–Chidsey rate with one asymmetry parameter γ,
built from the force constants of the oxidised and reduced forms, and relates γ to the
transfer coefficient at the formal potential. It compares the model with Butler–Volmer and
symmetric Marcus–Hush for couples in solution and for monolayers.

Context only: echem-lab implements the symmetric model and Butler–Volmer; the asymmetry
parameter γ is not implemented.

## What echem-lab takes from it

- pp. 4902 and 4904: for couples in solution, AMH fits are typically indistinguishable from
  Butler–Volmer; the review recommends fitting such data with Butler–Volmer and converting α to γ
  through its eq. 21. The app's note on the solution form relies on this together with the review of
  Henstridge et al. (Electrochim. Acta 2012).

## Where in echem-lab

- `app_parts/sidebar.py`: the caption under the λ field of a solution couple with Marcus
  kinetics says that Butler–Volmer with α ≠ ½ often fits as well or better, and cites this
  review.

## How it is checked

- No test: the paper is cited in one user-facing caption and no number of it enters the code.
