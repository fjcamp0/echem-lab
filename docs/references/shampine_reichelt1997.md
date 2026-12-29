---
type: reference
key: shampine_reichelt1997
title: "The MATLAB ODE Suite"
authors: ["L. F. Shampine", "M. W. Reichelt"]
container: "SIAM Journal on Scientific Computing"
volume: "18"
year: 1997
pages: "1–22"
doi: "10.1137/S1064827594276424"
tags: [stiff-ode, bdf, numerical-differentiation-formulas, variable-order, newton-iteration, scipy]
used_in: [echemlab/bdf.py, echemlab/solution.py]
validated_by: [tests/test_bdf.py::test_sentinel_cap_off_equals_upstream_bdf, tests/test_bdf.py::test_sentinel_solver_state_after_each_step, tests/test_bdf.py::test_vendored_units_are_upstream_1_18_1_verbatim, tests/test_bdf.py::test_jac_max_age_refreshes_a_jacobian_that_moves_with_t]
related: ["G. D. Byrne, A. C. Hindmarsh, A Polyalgorithm for the Numerical Solution of Ordinary Differential Equations, ACM Transactions on Mathematical Software 1 (1975) 71–96, doi:10.1145/355626.355636"]
---

# Shampine and Reichelt 1997

The design paper of MATLAB's ODE suite. Only its section 2 (pp. 2–5) matters here: the
numerical differentiation formulas (NDFs), which are the backward differentiation formulas
(BDFs) of orders 1 to 5 with one extra term that lowers the truncation error at a small cost
in stability, a compact way to change the step size in the backward-difference
representation, and the simplified Newton iteration that `ode15s` solves.

## What echem-lab takes from it

echem-lab does not code this method from the paper. `echemlab/bdf.py` is a vendored copy of
SciPy 1.18.1's `BDF`, and SciPy's docstring cites this paper for the quasi-constant step
size and the NDFs. What the copy runs is the paper's:

- Eqs. 1–5 (p. 2): BDF of order k, the predictor, and the NDF with the extra term
  κγ_k(y_{n+1} − y⁽⁰⁾_{n+1}) (eq. 4); the leading error term κγ_k + 1/(k+1) (eq. 5).
- Table 1 (p. 3): the coefficients κ = −0.1850, −1/9, −0.0823, −0.0415, 0 for orders 1 to 5.
  Order 5 is a plain BDF, since the paper judged BDF5 too poorly stable to reduce.
- p. 4: changing the step by ρ = h*/h as D* = D(RU), with the matrices R and U built from
  ρ and from 1.
- p. 5: the simplified Newton iteration on I − h/((1−κ)γ_k)·J with the accumulated
  difference, and the rule that a Jacobian is re-formed only after a failed Newton
  iteration with a stale one.

The paper does not give the order and step selection that SciPy runs, nor the Newton
tolerance, nor the first step. The order rule (change by at most one, after q + 1 steps,
to the largest step ratio) is Byrne and Hindmarsh's (1975); its constants are SciPy's.

## Where in echem-lab

- `echemlab/bdf.py` (`BDF`): κ, γ and the error constants in `__init__`; the predictor,
  Ψ, the iteration matrix and the error estimate in the step; `solve_bdf_system` (Newton);
  `compute_R` and `change_D` (the step change); `BdfDenseOutput`. Used by the core for
  class (c) models, `solution.AUTO_INTEGRATOR`.
- One departure from the paper's Jacobian rule, which is echem-lab's own: `jac_max_age`.
  On a sweep the electrode rates make J move with time while Newton keeps converging, so
  the paper's rule never refreshes it. With the cap, J is re-evaluated at the accepted
  state once it is that old, without restarting the solve. The core passes
  `solution.JAC_MAX_AGE_V` (0.1 V of sweep) divided by the sweep rate, on sweep legs not
  already under the C_dl = 0 root step bound.
- A step bound on sweep legs (`solution.BDF_MAX_STEP_V`, 0.2 V of sweep) is also
  echem-lab's own: the paper's error control is local and does not prevent a long step into
  the foot of a multi-electron wave.
- Manual: `docs/manual/11_methods_references.md` (rows "BDF" and "Jacobian age cap").

## How it is checked

- `tests/test_bdf.py::test_sentinel_cap_off_equals_upstream_bdf`: with the cap off, the copy
  reproduces the installed SciPy `BDF` step for step, bit for bit. With
  `test_sentinel_solver_state_after_each_step` and
  `test_vendored_units_are_upstream_1_18_1_verbatim` it makes the mapping above a statement
  about upstream: if SciPy changes the method, the sentinel fails. No test compares κ with
  Table 1 directly.
- `::test_jac_max_age_refreshes_a_jacobian_that_moves_with_t`
  and two more `test_jac_max_age_*` tests: the cap.
- `tests/test_jacobian_age.py::test_bdf_runs_n2_over_one_volt_with_no_restart` and
  `::test_bdf_enters_the_wave_foot_on_a_bounded_step`: the cap and the step bound inside the
  core.

## Notes

- SciPy's class is called BDF but integrates NDFs: κ ≠ 0 at orders 1–4, so only order 5 is a
  true BDF. SciPy has no switch for plain BDFs or for a lower maximum order, which
  `ode15s` offers (pp. 4, 14).
- After a rejected step SciPy keeps the old LU factorisation; the paper says it is natural to
  re-form it whenever the step or the order changes (p. 5). echem-lab inherits SciPy's choice.
