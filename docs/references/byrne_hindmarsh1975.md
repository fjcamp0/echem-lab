---
type: reference
key: byrne_hindmarsh1975
title: "A Polyalgorithm for the Numerical Solution of Ordinary Differential Equations"
authors: ["G. D. Byrne", "A. C. Hindmarsh"]
container: "ACM Transactions on Mathematical Software"
volume: "1"
year: 1975
pages: "71–96"
doi: "10.1145/355626.355636"
tags: [stiff-ode, bdf, variable-order, order-selection, chord-newton, scipy]
used_in: [echemlab/bdf.py]
validated_by: [tests/test_bdf.py::test_sentinel_cap_off_equals_upstream_bdf, tests/test_bdf.py::test_sentinel_solver_state_after_each_step]
related: ["L. F. Shampine, M. W. Reichelt, The MATLAB ODE Suite, SIAM Journal on Scientific Computing 18 (1997) 1–22, doi:10.1137/S1064827594276424"]
---

# Byrne and Hindmarsh 1975

The design paper of EPISODE, a package with two variable-order, variable-step integrators
behind one driver: a stiff one built on backward differentiation formulas (BDFs) of orders 1
to 5 (section 2, pp. 74–84) and a nonstiff one on implicit Adams formulas (section 3).
Both keep their history in a Nordsieck array and use truly variable-step formulas. Only
section 2 bears on echem-lab, and only through SciPy.

## What echem-lab takes from it

Context only, through SciPy. `echemlab/bdf.py` is a vendored copy of SciPy 1.18.1's `BDF`,
whose docstring cites this paper for "the general framework of the BDF algorithm". The
framework it keeps is:

- p. 84: the method starts at order 1, which needs no history, and uses orders up to 5.
- Eqs. 2.24–2.25 (p. 78): a chord Newton iteration on I − (h/l₁)J, with J evaluated at the
  predicted value and kept until the iteration fails to converge (the paper also re-forms
  it when a direct test finds it inaccurate, which SciPy does not do).
- Eqs. 2.46 and 2.48 (pp. 82–83): the order is changed by at most one, after q + 1 steps at
  order q, to the order with the largest step-ratio η, whose exponents are 1/q, 1/(q+1) and
  1/(q+2) for orders q − 1, q and q + 1.
- p. 77 (footnote 2): no local extrapolation, the step is advanced with the corrected value.

## Where in echem-lab

- `echemlab/bdf.py` (`BDF`): the order and step selection after an accepted step, the Newton
  iteration (`solve_bdf_system`) and the start at order 1. These lines are upstream's, pinned
  by the sentinel tests below.
- echem-lab's own departure: the Jacobian age cap (`jac_max_age`) refreshes J at an accepted state
  once it is 0.1 V of sweep old, against the paper's reuse rule (p. 78). The paper calls its own
  update strategy open (p. 91).

## How it is checked

- `tests/test_bdf.py::test_sentinel_cap_off_equals_upstream_bdf` and
  `::test_sentinel_solver_state_after_each_step`: with the cap off the copy follows SciPy's
  order, step size and Jacobian history step for step, so these tests pin the rules above.
  No test refers to the paper's equations.

## Notes

SciPy keeps the paper's framework, not its machinery. It does not use the Nordsieck array, the truly
variable-step formulas or the error coefficients of eqs. 2.38–2.44. It is a quasi-constant-step
method: the step changes on a different schedule from the paper's, which may change it after any
step (p. 82). Its error constants κγ_k + 1/(k+1) are Shampine and Reichelt's (1997, eq. 5); SciPy
cites Hairer and Wanner's *Solving Ordinary Differential Equations I* (§III.2) for the error
estimate, and its safety factor and step-ratio bounds are SciPy's own. Orders 1–4 are numerical
differentiation formulas, not this paper's BDFs, and the paper's iteration matrix I − (h/l₁)J is
SciPy's only at order 5, where κ = 0.

Eq. 2.51 (p. 84), the interpolation used for output, is misprinted: the sum should read
[(t* − tₙ)/h]^j, not (t* − tₙ)/h^j. As printed, the j = 0 term fails to return yₙ at t* = tₙ.
echem-lab does not use it.
