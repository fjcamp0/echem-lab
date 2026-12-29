"""
solution.py — echem-lab's own solver for species in solution (planar or radial, method of lines).

echem-lab's engine for solution models, the only one since 2.0: built on and validated
against Soft Potato, it never imported softpotato, and Soft Potato is not a runtime
dependency. engine.run runs it for every solution model
(Numerics.engine "auto", the default, or "native"; engine.resolve_engine). Like surface.py, it
converts lab units to SI itself.

Discretisation:
- Finite volumes centred on the nodes of a geometric mesh; node 0 sits at x = 0 with half
  a control volume, the last node is held at the bulk. Mass is conserved exactly by the
  discrete equations, and the current is read from the half-cell balance at node 0 (flux
  form, below), not from a gradient.
- Box weights (`_metric`): Rudolph's "box1Y". The geometric mesh is
  the image of an equally spaced grid Y under x = Φ(Y) = (e^Y − 1)/a (Rudolph 2004 eq. 22,
  e^ΔY = γ, 1/a = h₀/(γ − 1)); faces sit at Y_i + ΔY/2 and the volumes and face
  conductances are Φ'·ΔY and 1/(Φ'·ΔY) there (his eqs. 45–46 with P = 0, moved from his
  cell-centred box 2 to nodes). On the transient diffusion layer the error then follows
  the first step rather than growing as box1's (ln γ)² term: 3.5e-5 against 1.5e-4 on
  Cottrell at mesh_refine 1. Not the first step alone: on a profile linear in x
  the boundary flux reads sinh(ΔY/2)/(ΔY/2) − 1 ≈ (ln γ)²/24 high whatever h₀ (9.9e-5 at
  γ = 1.05, 1.7e-5 at 1.02), so convergence needs h₀ and ln γ to shrink
  together, as mesh_refine does. γ = 1 (a uniform grid) is the limit gf = 1/h. The other
  weights (arithmetic faces, exact volumes, "box1") stay behind a private switch for
  cross-engine tests at Soft Potato's discretisation.
- After a potential step the first mesh step also resolves the diffusion length of the
  first output time, √(D_min·t₁)/50; on a sweep it resolves
  √(D_min·τ)/(50·2.3), τ = RT/(n_max·F·|v|) (`step_first_time`). Both caps use
  the smallest D, so strongly unequal D gets a finer first step than 1.x's.
- Species are interleaved per node (index = node·n_s + species): diffusion is a band of
  ±n_s, linear chemistry a block on the diagonal. States that live at x = 0 only (E_eff
  behind R_u with C_dl > 0, the m states of a BoundaryBlock) form a border after the band,
  coupled to node 0 alone. The Jacobian is analytic and sparse (CSC); its constant part
  (diffusion, chemistry) is built once.
- Radau (L-stable), leg by leg, so a vertex of the programme never falls inside a step.

Boundary at x = 0, for each species i:
    -D_i ∂c_i/∂x = (heterogeneous flux into i) + (flux the BoundaryBlock sends into i),
with the electron-transfer rates evaluated at E_eff. Behind R_u, one Kirchhoff row on E_eff:
C_dl·dE_eff/dt = (E - E_eff)/R_u - i_F, i_F the total over
the transfers and the block. C_dl > 0: an ODE row, no floor, integrating E_eff - E0(leg)
(continuous across legs). C_dl = 0: state-space form, E_eff the root of
(E - E_eff)/R_u = i_F at every evaluation, bracketed by [E - R_u·i_F(E), E] with one
evaluation (`kirchhoff_root`), and the Jacobian gains the rank-one term through it. No
iteration over runs. The current is i_F in flux form plus C_dl·dE_eff/dt (from the dense
output), never the drop (E - E_eff)/R_u. A series element (elements.py: the CPE
ladder) adds its states after the block's and its current to the row and to the reported
current (read from the states), its capacitance in C_dl's place; with `charge` its charge
q_S joins q_C. Behind R_u the cell starts at rest at E_start
(CA: the potential held before the step): E_eff(0) = E_start and the bulk has every
electron transfer at its Nernst equilibrium with E_start, totals kept (`_at_rest`).
Without R_u the start is a step from the bulk as entered.

Current without R_u: in flux form (half-cell balance at x = 0), not from the rate law, which
is ill-conditioned for fast kinetics (see the comment where it is computed).

Boundary blocks (the interface is frozen, see the section "boundary
blocks" below): m states at x = 0 whose rates, the flux they send into the solution and
the current they carry a block writes in place on a fixed sparsity pattern, with their
Jacobian values. The electron transfers are themselves a size-0 TransferBlock, so the
core has one boundary loop; a caller's block (mixed.py's layer or film) follows it. The
spec may have no species at all: then there is no mesh, only the block (behind R_u if
any).

Charge (`charge=True`, mixed.py's interval-averaged current): two more border states
integrate the faradaic current, q_F = ∫ i_F dt (every transfer and the block, at E_eff)
and q_B = ∫ i_B dt (the block alone), coulombs from 0 at rest before t = 0 (q(0⁻)):
without R_u the t = 0 projection onto the Nernst rows counts its charge at t = 0, as a
jump's does (metadata["algebraic"]["start_charge_C"]). Their rows are the
current's own Jacobian, so the integrator carries them consistently with the states that
the current moves: Radau's collocation keeps a linear invariant exactly, and q_F minus the
electrons held at node 0 and in the block changes only by well-conditioned terms (the
diffusive face flux, the chemistry), so q is not limited by the ill-conditioning of the
rate law. `charge_at` (a ChargeReader) reads both, and q_C = C_dl·(E_eff − E_start),
from each leg's dense output restricted to those rows (programme.py's observations).

Inputs:  a pH-resolved MechanismSpec (possibly without species), Electrode (planar,
         sphere, hemisphere or cylinder: the radial metric), Waveform or
         programme.Programme (legs), numerics, optional output times (and their legs),
         C_dl (F) and BoundaryBlock.
Outputs: SimResult (time s, potential V, current A, IUPAC anodic > 0; profiles in mM on
         x in m; behind R_u also E_eff; with a block, its states and current).
"""

from __future__ import annotations

import math
import re
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field, replace
from typing import Callable, Iterator, Mapping, Protocol

import numpy as np
import pandas as pd
from scipy import sparse
from scipy.integrate import OdeSolution, solve_ivp

# Radau's dense-output piece, to keep only the observation rows of it (_LeanDense). A
# private SciPy class while scipy's Radau is the default; test_programme guards it.
from scipy.integrate._ivp.radau import RadauDenseOutput
from scipy.linalg.lapack import zgbtrf, zgbtrs
from scipy.optimize import brentq
from scipy.special import expit

from . import bdf, integrators, propagate
from . import grid as grid_mod
from .elements import ConstantResistance, SeriesElement, SeriesResistance
from .mechanism import CYCLE_TOL_V, M_TO_MOL_M3, SECOND_ORDER_KINDS, MechanismSpec
from .network import (
    compile_network,
    equilibrium_rows,
    equilibrium_with_electrode,
    from_mechanism,
    without,
)
from .params import (
    CM2_S_TO_M2_S,
    CM_S_TO_M_S,
    RTOL_FLOOR,
    UM_TO_M,
    Electrode,
    Numerics,
    Waveform,
)
from .programme import JUMP_V, TIME_ULPS, Programme, as_programme, time_ulps
from .rates import MarcusTable, butler_volmer, capped_pair
from .surface import (
    FARADAY,
    GAS_CONSTANT,
    MARCUS_ETA_MARGIN,
    MARCUS_ETA_ROUND,
    _segment_masks,
)

# The default temperature, Soft Potato's (engine.F_RT_25C). A run takes its own from
# spec.T_K (spec.f = F/RT); these module values are only the defaults of the blocks and
# helpers below, for callers (and tests) that build them without a spec.
T_K = 298.15
F_RT = FARADAY / (GAS_CONSTANT * T_K)  # 1/V

# A "reversible" transfer (k0 None) is Butler–Volmer at this k0 in both engines, so the
# cross-engine comparison measures discretisation only. Why 1 m/s, and why Soft Potato's
# exact Nernst condition cannot be used everywhere: engine.py, next to its import.
REVERSIBLE_K0_M_S = 1.0
# At microelectrodes and in thin reaction layers 1 m/s is not fast against mass transport:
# k₀ = max(1 m/s, REVERSIBLE_K0_FACTOR·D_max/L_min) (reversible_k0). 1e5: at 1e4 a 10 µm sphere
# stays on the 1 m/s floor and a reversible LSV is 5.4e-5 (0.1 V/s) and 1.0e-4 (1 V/s) of i_max
# off the exact Duhamel form; 1e5 gives 8.7e-6 / 2.1e-5 (10 µm) and 1.6e-5 (1 µm); 1e6 gains
# nothing at 1 µm (grid-limited).
REVERSIBLE_K0_FACTOR = 1e5
# Where E_eff is prescribed or on a row (no R_u, C_dl > 0, or the algebraic E_eff
# row at C = 0), a transfer with k0 None is not BV at reversible_k0 but a row of the
# node-0 Nernst block (NernstBlock: one multiplier per couple). The BV
# stand-in stays on the Kirchhoff root (BDF, an R_u law reading E_eff, _kirchhoff="root"),
# for a cycle of transfers and wherever NERNST_ROWS is False (tests and benchmarks only).
NERNST_ROWS = True
# The multiplier's atol is the concentration atol times this transfer coefficient (m/s):
# √(D·F·v/RT) of a 1e-9 m²/s species at 0.1 V/s is 2e-5 m/s; 1e-5 gives 1e-13 mol m⁻² s⁻¹
# at a 1 mM bulk (NernstBlock's default r_atol).
NERNST_R_ATOL_M_S = 1e-5
# Absolute tolerance cap, mol/m³; see solver_atol and engine.SOLVER_RTOL.
SOLVER_ATOL_MAX = 1e-8
# Chemical kinds the core runs on a pH-resolved spec (second order too; protonation
# steps resolve to reversible ones before the core sees them).
NATIVE_KINDS = ("first_order", "reversible", *sorted(SECOND_ORDER_KINDS))
# After a jump behind R_u, the drop (E − E_eff) has fallen to e^-14 ≈ 1e-6 of ΔE after this
# many R_u·C_dl: past it the drop no longer beats its own round-off, and an output reads
# dE_eff/dt from the dense output instead of Kirchhoff's law.
JUMP_RELAXED_TAU = 14.0

# Mesh, shared with 1.x's engine._mesh_kwargs (one policy, so mesh_refine meant the same in
# both engines). The first step is capped at a fiftieth of the shortest length the physics
# sets (electrode radius, reaction layer √(D/k)), expansion 1.02; without such a length,
# Soft Potato's own default of 100 points at expansion 1.05. Reasons: engine.py.
MESH_RESOLUTION = 50
MESH_GAMMA = 1.02
SP_MESH_POINTS = 100
SP_MESH_GAMMA = 1.05
# A sweep's first mesh step resolves √(D_min·τ)/(MESH_RESOLUTION·SWEEP_FIRST_STEP_FACTOR),
# τ = RT/(n_max·F·|v|) the time the sweep takes to cross RT/nF (step_first_time). 2.3 is
# the measured need with margin: the reversible CV's χ_p went 6.2e-5 → 2.8e-5 of the
# exact value for +19 nodes.
SWEEP_FIRST_STEP_FACTOR = 2.3
# Domain 6·√(D_max·t_max): Compton, Laborda & Ward 2014 eq. 2.20 (p. 33; D_max, p. 88)
# and Feldberg 1981 (outer boundary at 6√(Dt)); also Soft Potato's
# GeometricExpandingMesh.from_diffusion_layer default (grid/geometric.py, 3.4.2), sized on
# the fastest-diffusing species as its pipeline._build_auto_grid does.
DOMAIN_FACTOR = 6.0

# Output times when none are given: 2000 per volt of programme travel (0.5 mV apart), as
# 1.x's engine.OHMIC_POINTS_PER_V and surface.simulate; a step gets CA_POINTS.
POINTS_PER_V = 2000
CA_POINTS = 1001

# Kirchhoff root at C_dl = 0 (kirchhoff_root): Newton and bisection steps stop when the
# bracket or the step is below KIRCHHOFF_XTOL_V + 4 ulp of E_eff. 1e-13 V moves a current
# of slope n·F/RT·i (the steepest law) by ~4e-12 of it, far below any rtol the core takes
# (RTOL_FLOOR 1e-10). KIRCHHOFF_MAX_ITER bounds a root: a 2 V bracket halves to 1e-13 V
# in 45 bisections, and every Newton step that leaves the bracket is replaced by one (the
# root cannot hang); reaching it raises KirchhoffRootError.
KIRCHHOFF_XTOL_V = 1e-13
KIRCHHOFF_MAX_ITER = 200
# Largest |E - E_eff| the root may return (V): far past any drop a cell sustains (an i_p of
# 10 mA behind 100 Ω is 1 V). The supported domain: no sign change of the Kirchhoff
# residual within it raises KirchhoffRootError (a trial state of Radau's: step rejected).
KIRCHHOFF_WINDOW_V = 10.0
# dy/dt the RHS returns where kirchhoff_root raises (a trial state of Radau's): finite and
# huge, so that every use scipy's Radau makes of it rejects the step. NaN does not: its
# error estimate on a rejected step, norm(solve_lu(LU, fun(t, y + error) + ZE)), is not
# checked for finiteness, and NaN > 1 is False, so the step would be accepted unchecked.
# 1e100 squared and summed over 1e6 rows stays finite.
KIRCHHOFF_REJECT = 1e100
# Several equilibria at C_dl > 0: an R_u law reading E_eff
# whose Kirchhoff residual has several roots (a bistable ohmic drop) is allowed in the ODE
# form, where E_eff is a state that follows one branch and jumps where it ends; the run
# records in metadata that E_eff jumped (-h' ≤ 0 met at an accepted output). The C_dl = 0
# root form refuses it.
# Refusal classes: appended to a failure of a run at C = 0 behind R_u, so that
# the message names the class and the remedy. On the Kirchhoff root: a sweep ≳ 0.8 V
# past a fast couple's E0 leaves the minor species ~1e-14 of c*, far below atol, where an
# atol-sized error moves the root by volts (seen on a solution couple and on a mixed model
# at 300 Ω–10 kΩ); on the algebraic E_eff row: near a fold,
# where ∂i_F/∂E_eff reaches −1/R_u (index 1 lost exactly there).
ROOT_FAILURE_HINT = (
    " (refused class: C_dl = 0 behind R_u, E_eff from the Kirchhoff root; a sweep far past "
    "a fast couple's E0 can be too stiff for the exact form, see the manual's known "
    "limitations; enter a C_dl > 0 or keep the window nearer E0)"
)
ALG_ROW_FAILURE_HINT = (
    " (refused class: C = 0 behind R_u on the algebraic E_eff row; its solve can fail near a "
    "fold, where ∂i_F/∂E_eff reaches −1/R_u (possible loss of index 1), or on a sweep far "
    "past a fast couple's E0; enter a C_dl > 0)"
)
EEFF_JUMP_NOTE = (
    "E_eff met several Kirchhoff equilibria (the R_u law's bistable drop) and jumped between "
    "branches at C_dl > 0; the C_dl = 0 form refuses such a run"
)
# Half-width of the time difference that gives dc(0)/dt for the current, as a fraction of
# the leg.
DC0_STEP = 1e-7

# Staircases: a programme of holds only (every leg at a constant E, at least
# two legs) on a model whose legs are affine in the state (no R_u; a block only when its
# rows keep the band narrow, BAND_MAX: a layer alone, not one beside a mesh; the
# check below reads the Jacobian and one more RHS, so second-order chemistry is found and
# left to the integrator) runs each hold by exact propagation (echemlab.propagate, the
# Talbot rule) instead of Radau, which took 35-90 steps per step to resolve the transient
# after the jump (12-21 ms). A leg whose propagation fails its own check runs on
# Radau. False runs every leg on the integrator (the restart-per-step path; tests).
EXACT_HOLDS = True
# Relative size of the state perturbation of the affinity check, and the largest
# departure from A·δ it accepts as round-off (relative to |A|·|δ| + |f|)
AFFINE_PROBE = 1e-3
AFFINE_TOL = 1e-9
# Narrowest band limit (lower + upper) of an exactly propagated hold; 4·n_s above it
BAND_MAX = 8
# Largest condition number of G·B (constraint rows times the multipliers' columns) at which
# a hold's index-2 rows are eliminated exactly (_reduce_index2); one couple has
# |G·B| = (w_O + w_R)/vol0, so far below this, which only a degenerate block reaches
INDEX2_COND_MAX = 1e12

# Integrators a leg can run on (`simulate(..., _integrator=)`, tests and the
# benchmark only). "auto" (the default): resolved per run by
# resolve_integrator, by model class (AUTO_INTEGRATOR: MassMatrixRadau for classes (a) and
# (b), BDF for class (c)), recorded in
# metadata["integrator"]["requested"]
# beside the "method" that ran. "Radau": scipy's
# (a pinned "Radau" still runs scipy's on a scalar-rtol run without block states).
# "BDF": the vendored copy of scipy's, measured beside Radau
# (echemlab.bdf: scipy's step for step, plus a Jacobian age cap). "MassMatrixRadau":
# the vendored copy (echemlab.integrators), equal to scipy's Radau step for step at M = I
# (same counts, currents to round-off), the only one that takes a vector rtol or a
# singular M and the only one with sensitivities: a run with a row of its own rtol (a
# block's rtol(), the E_eff row's EEFF_RTOL) goes to it from "Radau"; BDF refuses such a run.
INTEGRATORS = ("auto", "Radau", "BDF", "MassMatrixRadau")
# What "auto" resolves to, per model class ((a) algebraic rows, (b) a per-row rtol or
# block states, (c) the rest). A table that differs per class reads the class first, as
# MassMatrixRadau builds the run (resolve_integrator). Class (c) runs on BDF: ×0.62 of
# MassMatrixRadau's wall over the 17 class (c) benchmark cases,
# none slower, every accuracy test passing. A run with
# sensitivities still takes MassMatrixRadau (resolve_integrator); fits: fit.FIT_INTEGRATOR.
AUTO_INTEGRATOR = {"a": "MassMatrixRadau", "b": "MassMatrixRadau", "c": "BDF"}
# A fit's pin of "auto" in every class (auto_pinned) and its log of the runs'
# integrator counts (run_log). Context variables, not module globals: two fits in one
# process (Streamlit sessions, each on its own thread) never see each other's.
_AUTO_PIN: ContextVar[str | None] = ContextVar("echemlab_auto_pin", default=None)
_RUN_LOG: ContextVar[list | None] = ContextVar("echemlab_run_log", default=None)
# The E_eff row's own rtol, as a fraction of the core's rtol; None = the core's. Kept None: a
# tighter row (÷10, ÷100) buys nothing at k_s 1 s⁻¹ and ≤ 2.6× at 1e3 s⁻¹ (BV layer behind 147
# Ω, CV at 0.1 V/s, rtol 1e-8; +5–11 % RHS calls), and the drop (E − E_eff)/R_u reads alike, so
# the error is shared by the layer's rows and the flux-form reading, not owed to the row's
# scale.
EEFF_RTOL = None
# C_dl = 0 behind R_u (the Kirchhoff-root path): a sweep leg's step is capped at
# max_step = ROOT_MAX_STEP_RT_F·(RT/F)/|v| (0.2 → 5.1 mV of sweep, 0.05 s at 0.1 V/s).
# Why: the current reads node 0's dc/dt from the integrator's dense output, which no error
# estimate controls; with no E_eff row in the error norm Radau's steps grew to ~0.27 s on
# EC′ k 1e4 behind 1 kΩ and the current erred by 3.2e-3 of i_p (0.2 → ≤ 9.1e-8 over EC′ at
# R_u 10 Ω–10 kΩ, k 1e2–1e6 s⁻¹). A hold (v = 0) is not capped: nothing drives it at a
# fixed rate, its transient decays as the time since the step and Radau's own steps
# already follow that.
# On by default: robustness over speed. Running this path on BDF instead was about 2× faster but
# is not used: BDF's Newton iterates reach slightly negative fractions where a fast law has no
# Kirchhoff root (a dissolving film behind 500 Ω fails), and it leaves 1.7e-5 of i_p at 10 kΩ, k
# 1e6.
# None switches the cap off (for comparisons only).
ROOT_MAX_STEP_RT_F = 0.2
# Jacobian age on a sweep leg: the potential the applied E may move on one Jacobian.
# Why: on a sweep the electrode rates move as exp(±αnF(E − E⁰)/RT), and neither Radau nor
# BDF refreshes J while Newton converges, which on these linear rows it does in one or two
# iterations under any J. A J taken at a CV's vertex 1 V past E⁰ was kept for 840 mV of
# the reverse sweep; the error estimate, filtered through that far stiffer matrix, stopped
# seeing the electrode node, and the current drifted 2 % (Radau) to 6.5 % (BDF) of i_p off
# at Normal, ×2 at Fast, until a failed Newton refreshed J and the state jumped back (a
# one-sample drop). Measured on that case: 1 V still fails, 0.5 V and below agree with a
# fresh J at every step to 2e-5 of i_p.
# The vendored integrators take the cap as their option, J refreshed at an accepted step
# without restarting the solve: MassMatrixRadau and BDF
# (echemlab.bdf): no measurable cost at 0.1 V, and 0.2 V already
# holds n = 2 (0.5 V does not: 7e-3 of i_p). Holds keep E fixed: no cap. None switches
# both caps off (comparisons only).
JAC_MAX_AGE_V = 0.1
# scipy's Radau ("Radau" pinned, scalar rtol, no block states: explicit only)
# takes no such option and is not subclassed: its sweep
# leg runs in solve_ivp pieces of this span instead, each starting on a fresh J
# (_age_pieces), and each restart costs steps: scipy's BDF, run so on class (c) cases, took +4 %
# RHS calls at 0.5 V, +13-18 % at 0.2 V, +32-37 % at 0.1 V against unsplit legs; 0.2 V holds
# every n = 1 case surveyed to ≤ 2e-4 of i_p of a fresh J at every step.
JAC_PIECE_V = 0.2
# BDF's step limit on a sweep leg: no step spans more than this of the sweep. Why:
# the pieces bound BDF's steps to JAC_PIECE_V as a side effect; without them (the
# vendored BDF's age cap, no restart) BDF's order-1 steps grow by ×10 over the quiet part
# of a sweep, before the wave, to 0.3 V and more, and the step that enters the wave's foot
# passes the error test with the foot missed: n = 2, ±0.8 V, Normal, 1.4e-3 of i_p at one
# sample (2.1e-7 with the limit), and n = 2-3 over ±1-1.2 V whole curves 5-8× i_p off with
# no error raised. The J age cap cannot help (J is fresh, the step is too long). Survey
# (60 cases: n 1-3, ±0.5-1.2 V, ψ 0.1/10, 0.1/1 V/s, against MassMatrixRadau at rtol
# 1e-10): with the limit every case up to n·E = 3 V is within 1e-6 of i_p but two n = 3
# ones that stop on the step-size error (with the pieces: 11 such), n = 3 at ±1.2 V 1e-4 to
# 8e-4; RHS calls about equal (the quiet steps it cuts are few, the collapse at the foot it
# avoids is many). Same span as the pieces (0.1 V measured alike). None: off.
BDF_MAX_STEP_V = 0.2
# C = 0 behind R_u, current-function blocks: where E_eff is found.
# "algebraic": on the index-1 algebraic row of MassMatrixRadau's singular M, in the error
# norm, under the root's sweep-leg cap ROOT_MAX_STEP_RT_F (node 0's dc/dt, read from the
# dense output, is no better controlled on the row), the default; "root": the state-space
# Kirchhoff root at every evaluation, kept for an R_u law that reads E_eff and for
# BDF, and for comparisons. `simulate(..., _kirchhoff=)` chooses per run (tests, benchmarks).
# The algebraic row's state is the ohmic drop u = E − E_eff (V), not ξ = E_eff − E0 as on
# the ODE row: its current u/R_u is then read from
# the state, not as the difference of two ~0.3 V numbers, whose round-off over R_u = 0.05 Ω
# stalled Radau's Newton on a reversible Frumkin layer (on x86) and on the gallery's Langmuir
# layer behind most R_u of 1–3 Ω (isolated values still stop: manual §12.2). Its error
# weight stays ξ's, rtol·(RT/F + |E − u − E0|), through
# MassMatrixRadau's `y_mag`. Moving the state from ξ to u changed the C = 0 runs that
# converged before by ≤ 2.1e-6 of i_p, the solver's own error at rtol 1e-8.
KIRCHHOFF_ROW = "algebraic"
# simulate's `equilibrium`: "kinetic" every step on its rates (the default; fast
# steps reach the core lumped, lumping.py), "algebraic" fast steps as equilibrium rows
EQUILIBRIUM_FORMS = ("kinetic", "algebraic")
# Index-2 states (multipliers) recomputed from the differentiated constraint at every leg's
# start. False leaves them as carried (the h-scaled index-2 error survives an
# inconsistent multiplier; tests compare the two).
REINIT_MULTIPLIERS = True
# Newton on the index-1 rows at a leg's start: iterations, and the scaled increment
# (|Δy|/(atol + rtol·|y|), max norm) it stops at
INDEX1_MAX_ITER = 30
INDEX1_TOL = 1e-6
# _newton_index1 accepts a step within the rows' tolerance that shrank by less than this
# factor from the previous one (stalled at round-off)
INDEX1_STALL = 0.5
# ... when every residual is within this many ulps-worth of its row's terms Σ|J_ij·y_j|
INDEX1_STALL_EPS = 256 * np.finfo(float).eps
# ... and, past the rows' tolerance, a step of at most this many tolerances whose size the
# residual's round-off explains (2.4 measured on a square at rest behind 1e-2 Ω)
INDEX1_STALL_SIZE_MAX = 100.0

ASSUMPTIONS = [
    "semi-infinite diffusion in one dimension, planar, spherical, hemispherical or "
    "cylindrical (domain r0 + 6√(D_max·t_max), bulk held at its far end)",
    "a cylinder is long against its radius (L ≫ r0): its ends are neglected",
    "a hemisphere is the sphere's flux density on half the sphere's area",
    "electron transfers at E_eff with Butler–Volmer or Marcus–Hush–Chidsey rates; "
    "'reversible' is the exact Nernst condition at x = 0 (one multiplier per couple) where "
    "E_eff is prescribed or on a row, else Butler–Volmer at k0 = max(1 m/s, "
    "1e5·D_max/L_min), L_min the electrode radius or the thinnest reaction layer (the "
    "Kirchhoff root, a staircase or pulse without R_u beside rate-form equilibrium rows "
    "and no block with algebraic rows, two or more reversible couples, or one beside a "
    "block with algebraic rows, behind R_u at C_dl = 0, a cycle of transfers)",
    "first-order and reversible homogeneous chemistry only",
    "behind R_u: Kirchhoff C_dl·dE_eff/dt = (E - E_eff)/R_u - i_F solved with the species "
    "(one run, no iteration); C_dl = 0 exactly is solved as such (E_eff the Kirchhoff "
    "root, or an algebraic row when a boundary block has algebraic rows), no capacitance "
    "floor",
    "behind R_u the cell starts at rest at E_start (E_eff(0) = E_start; for CA the "
    "potential held before the step; the bulk with every electron transfer at its Nernst "
    "equilibrium with E_start, totals kept): no charging "
    "current at t = 0, and the current is continuous at the vertices (C_dl charges through "
    "R_u); without R_u, C_dl·dE/dt is right-continuous (C_dl times the first leg's signed "
    "slope at t = 0)",
]

# What manifests record as the solver of a native run (provenance.manifest).
SOLUTION_SOLVER = (
    "echemlab.solution (method of lines, finite volumes, scipy solve_ivp Radau; no Soft "
    "Potato); R_u, if any, in the boundary condition (one run, no iteration)"
)


def describe_native(model, geometry: str = "planar") -> dict:
    """Regime and assumptions of a solution model run on the native engine (model card);
    `geometry` is the electrode's (radial runs reach the native core by default)."""
    ru = float(getattr(model, "Ru_ohm", 0.0))
    regime = f"species in solution, {geometry} (echemlab.solution, native engine)"
    if ru > 0:
        regime += f", R_u = {ru:.4g} Ω in the boundary condition"
    return {"model": "solution", "regime": regime, "assumptions": list(ASSUMPTIONS)}


@dataclass
class SimResult:
    """Output of one simulation, in SI except concentrations (mM)."""

    time: np.ndarray
    potential: np.ndarray
    current: np.ndarray
    x: np.ndarray
    profiles: dict[str, np.ndarray]  # species -> (n_times, n_x) array
    metadata: dict = field(default_factory=dict)
    # Behind R_u: E_eff on the run's internal time nodes (`nodes`), so a fit can start the
    # next run from it; None without R_u.
    potential_eff: np.ndarray | None = None
    nodes: np.ndarray | None = None
    # With a BoundaryBlock (native engine): its states (n_times, m) and its current (A).
    boundary_states: np.ndarray | None = None
    current_boundary: np.ndarray | None = None
    # With charge=True: times -> (2, n) array of [q_F, q_B] (C), the faradaic charge passed
    # since t = 0 (all transfers and the block; the block alone), from the dense output;
    # and the faradaic current at the output times (A), the part of `current` it averages.
    charge_at: Callable[[np.ndarray], np.ndarray] | None = None
    current_faradaic: np.ndarray | None = None
    # Native engine: the leg (index into the programme) each output time belongs to.
    out_legs: np.ndarray | None = None
    # Chronocoulometry (Waveform.observation "charge"): q(t) − q(0⁻) at the output
    # times (C), "total" (with C_dl's charge) as `current` is; None otherwise.
    charge: np.ndarray | None = None
    # With sens_keys: ∂current/∂key at the output times (Sensitivities)
    sens: Sensitivities | None = None
    # With Numerics.grid "adaptive": the patched grid the run used (grid.GridPlan),
    # which a fit hands to the perturbed runs of one Jacobian; None on the fixed grid.
    grid_plan: object | None = None

    def to_frame(self) -> pd.DataFrame:
        """Time, potential and current as a DataFrame for plotting and export."""
        return pd.DataFrame(
            {"time_s": self.time, "potential_V": self.potential, "current_A": self.current}
        )


def solver_atol(spec: MechanismSpec, rtol: float = 1e-8) -> float:
    """Absolute tolerance (mol/m³): rtol of the largest bulk, never above SOLVER_ATOL_MAX.

    Scaling with the preset's rtol (params.Numerics) keeps the relative error the same at
    any concentration, and lets the convergence check (rtol ÷ 100) tighten atol too: with
    a fixed atol it could not see an atol-limited run. Normal (1e-8) is the case measured
    in engine.py; Fast (1e-6) keeps the cap SOLVER_ATOL_MAX (1e-8) at ≥ 1 mM; Strict tightens atol
    with rtol.
    """
    c_max = max(s.c_mM for s in spec.species)  # mM is mol/m³; validate() makes it > 0
    return min(SOLVER_ATOL_MAX, rtol * c_max)


def mesh_lengths(spec: MechanismSpec, electrode: Electrode) -> list[float]:
    """Lengths (m) the first mesh step must resolve: electrode radius, reaction layers."""
    lengths = []
    if electrode.geometry != "planar":
        lengths.append(electrode.radius_um * UM_TO_M)
    d_min = min(s.D_cm2_s for s in spec.species) * CM2_S_TO_M2_S
    c_max = max(s.c_mM for s in spec.species)  # mol/m³, bounds a pseudo-first-order rate
    for c in spec.chemistry:
        # each direction by its total reaction order n, L = √(D_min/(k·c_max^(n−1)))
        # (the order's own scale, never Π c^(ν−1)).
        # First order and the forward second-order rate keep 1.x's expression to the bit.
        rate = c.k / M_TO_MOL_M3 * c_max if c.kind in SECOND_ORDER_KINDS else c.k
        kb = c.kb or 0.0
        n_b = reverse_order(c)
        if n_b > 1 and kb:
            kb = kb / M_TO_MOL_M3 ** (n_b - 1) * c_max ** (n_b - 1)
        rate = max(rate, kb)
        if rate > 0:
            lengths.append((d_min / rate) ** 0.5)
    return lengths


def reverse_order(c) -> int:
    """Total order of a chemical step's reverse direction (its products; 1 for a first-order
    reversible step; 0 when it has no reverse rate). Second-order steps with a k_b are
    the reversible second-order steps (comproportionation A + C ⇌ 2 B: order 2)."""
    if c.kind in ("reversible", "protonation"):
        return 1
    if c.kb is None or not c.kb:
        return 0
    return len(c.products)


def diffusion_first_step(spec: MechanismSpec, t_max: float, refine: float = 1.0) -> float:
    """First step (m) of Soft Potato's default mesh: SP_MESH_POINTS·refine nodes growing by
    1 + (SP_MESH_GAMMA - 1)/refine over DOMAIN_FACTOR·√(D_max·t_max)."""
    d_max = max(s.D_cm2_s for s in spec.species) * CM2_S_TO_M2_S
    length = DOMAIN_FACTOR * math.sqrt(d_max * t_max)
    gamma = 1 + (SP_MESH_GAMMA - 1) / refine
    n = round(SP_MESH_POINTS * refine)
    return length * (gamma - 1) / (gamma ** (n - 1) - 1)  # n - 1 steps sum to length


def capped_first_step(
    spec: MechanismSpec, electrode: Electrode, t_max: float, refine: float = 1.0
) -> float | None:
    """First step (m) when a physical length caps it, else None (default mesh).

    A fiftieth of the shortest length, but never coarser than the diffusion mesh: a slow
    step has √(D/k) far beyond the diffusion layer, and taken alone it left three nodes
    across the domain at k = 1e-12 s⁻¹ and ~1e-3 of i_p at
    k = 0.1 s⁻¹, in both engines.
    """
    lengths = mesh_lengths(spec, electrode)
    if not lengths:
        return None
    capped = min(lengths) / (MESH_RESOLUTION * refine)
    return min(capped, diffusion_first_step(spec, t_max, refine))


# ---------------------------------------------------------------------- boundary blocks
# The frozen BoundaryBlock interface: names and signatures do not change.
# Contract, frozen with them:
# - fluxes and currents are per unit electrode area at x = 0; the core multiplies by the
#   electrode area A₀. Flux mol m⁻² s⁻¹ (into the solution > 0), current A m⁻² (anodic > 0),
#   electrons(z) mol e⁻ m⁻². A block keeps its own state units (fractions are allowed).
# - E in evaluate/current is E_eff, the potential at the interface after the ohmic drop,
#   never the applied E.
# - ∂i/∂E_eff ≥ 0 for every block, and the current identity
#   current = F·(∂electrons/∂z·dz + flux_electrons·flux); both are
#   checked by `check_block` in tests.
# - Series elements (R_u(z, E_eff), the CPE ladder, R_p) are not block methods: they are a
#   separate, unfrozen protocol on the Kirchhoff row that reads block states by `names`.
@dataclass(frozen=True, eq=False)  # ndarray fields: == would raise, identity is enough
class BlockPattern:
    """Fixed sparsity of a block's Jacobian blocks, local indices, built once.

    The block's flux goes out through k channels: `species[q]` is the dissolved species
    (index into c0) channel q feeds. Channels may share a species (two states of a film
    releasing the same species with different electron counts); the core adds them.
    `flux_electrons[q]` is the number of electrons removed from the block's reference
    state per mol sent into the solution through channel q.

    Each Jacobian block is (rows, cols) of its nonzeros; entries may repeat (they add):
    zz ∂dz/∂z (z, z); zc ∂dz/∂c0 (z, channel); fz ∂flux/∂z (channel, z); fc ∂flux/∂c0
    (channel, channel). A column `q` of zc/fc stands for c0[species[q]].

    A species the block reads but sends nothing to (an anion's activity in E⁰′, a pKa
    read from dissolved H⁺) is a zero-flux channel: declare it with flux_electrons 0 and
    leave its flux 0; its c0 partials then have a column in zc and dcur_dc.
    """

    species: np.ndarray
    flux_electrons: np.ndarray
    zz: tuple[np.ndarray, np.ndarray]
    zc: tuple[np.ndarray, np.ndarray]
    fz: tuple[np.ndarray, np.ndarray]
    fc: tuple[np.ndarray, np.ndarray]

    @classmethod
    def build(cls, species=(), flux_electrons=(), zz=None, zc=None, fz=None, fc=None):
        """A pattern from sequences; a missing block is empty."""

        def pair(p):
            """(rows, cols) as int arrays."""
            if p is None:
                return np.zeros(0, int), np.zeros(0, int)
            return np.asarray(p[0], int).ravel(), np.asarray(p[1], int).ravel()

        sp_, w = np.asarray(species, int).ravel(), np.asarray(flux_electrons, float).ravel()
        if sp_.shape != w.shape:
            raise ValueError("one flux_electrons weight per channel")
        return cls(sp_, w, pair(zz), pair(zc), pair(fz), pair(fc))


class BoundaryTerms:
    """Values a block writes in place at one instant (preallocated by the core).

    dz (m,): rates; on an algebraic row (BoundaryBlock.algebraic > 0) the residual
    of its constraint. flux (k,): per channel, into the solution. current: A m⁻².
    zz, zc, fz, fc: Jacobian values on the BlockPattern's entries. dz_dE (m,), dflux_dE
    (k,), dcur_dz (m,), dcur_dc (k,, per channel), dcur_dE: the E_eff, z and c0 partials.
    With jac=False only dz, flux and current are written.
    """

    __slots__ = ("dz", "flux", "current", "zz", "zc", "fz", "fc", "dz_dE", "dflux_dE",
                 "dcur_dz", "dcur_dc", "dcur_dE")  # fmt: skip

    def __init__(self, pattern: BlockPattern, m: int):
        k = len(pattern.species)
        self.dz, self.flux, self.current = np.zeros(m), np.zeros(k), 0.0
        self.zz, self.zc = np.zeros(len(pattern.zz[0])), np.zeros(len(pattern.zc[0]))
        self.fz, self.fc = np.zeros(len(pattern.fz[0])), np.zeros(len(pattern.fc[0]))
        self.dz_dE, self.dflux_dE = np.zeros(m), np.zeros(k)
        self.dcur_dz, self.dcur_dc, self.dcur_dE = np.zeros(m), np.zeros(k), 0.0


class ParamTerms:
    """∂dz/∂p (n_p, m), ∂flux/∂p (n_p, k) and ∂i/∂p (n_p,) for the parameter keys `keys`,
    filled in place by BoundaryBlock.dparams. ∂y₀/∂p
    comes from rebuilding the block at p ± δ, not from here.

    `keys` are the fit keys of params/config (`ads.ET1.E0`, `X1.k_des`, …), so the
    sensitivities need no translation table. The core zeroes every row before each call;
    a block writes only the rows of keys it owns, found by name (never by
    position), and leaves the others as they are.
    """

    __slots__ = ("keys", "dz", "flux", "current")

    def __init__(self, keys: tuple[str, ...], m: int, k: int):
        self.keys = tuple(keys)
        self.dz, self.flux = np.zeros((len(keys), m)), np.zeros((len(keys), k))
        self.current = np.zeros(len(keys))


class BoundaryBlock(Protocol):
    """States at x = 0 (adsorbed amounts, a film's profile, none for the transfers) coupled
    to the solution through the flux they send into it and the current they carry.

    Frozen (module comment above): size, names, pattern, algebraic and the methods
    below. `BlockBase` gives the defaults (no rtol of its own, no breakpoints, no
    sensitivities, no scales, all rows differential).
    """

    size: int  # m ≥ 0 (the TransferBlock has m = 0)
    names: tuple[str, ...]
    pattern: BlockPattern
    # int (m,): 0 differential; 1 or 2 the DAE index with E_eff prescribed (the core
    # demotes a 2 to 1 where E_eff is on its algebraic row; "Algebraic block rows" below)
    algebraic: np.ndarray

    def initial(self, E_start: float, c_bulk: np.ndarray) -> np.ndarray:
        """States at t = 0, given the starting potential and the bulk (mol/m³)."""
        ...

    def atol(self) -> np.ndarray:
        """Absolute tolerance per state, in the states' own units."""
        ...

    def rtol(self) -> float | None:
        """Relative tolerance of the block's rows; None = the core's (vector rtol)."""
        ...

    def scales(self, area_m2: float, t_scale: float, D_min: float | None) -> tuple[float, float]:
        """(c mol/m³, i A) scales the block sets, used where they exceed the bulk's.

        t_scale (s) is the programme's characteristic time (RT/(F|v|) on a sweep, the
        shortest leg on steps), never a scan rate; D_min is None without species.
        """
        ...

    def evaluate(self, t: float, E: float, c0: np.ndarray, z: np.ndarray,
                 out: BoundaryTerms, jac: bool) -> None:  # fmt: skip
        """Write rates, fluxes, current (and with jac their partials) at (t, E_eff, c0, z).

        c0 holds the surface concentration of every dissolved species (n_s,), mol/m³.
        """
        ...

    def current(self, t: float, E: float, c0: np.ndarray, z: np.ndarray) -> tuple[float, float]:
        """(i A m⁻², ∂i/∂E_eff) at E_eff, cheap: no state derivatives and no Jacobian."""
        ...

    def electrons(self, z: np.ndarray) -> float | np.ndarray:
        """Electrons removed from the block's reference state, mol e⁻ m⁻²; z (m,) or (m, n).

        The anodic current is +F·d(electrons)/dt plus F·flux_electrons·flux.
        """
        ...

    def breakpoints(
        self, t0: float, t1: float, E0: float, slope: float
    ) -> tuple[np.ndarray, np.ndarray]:
        """(times, max_step): sorted times inside (t0, t1) where the leg E0 + slope·(t - t0)
        is split, and one step limit (s, inf = none) per resulting piece."""
        ...

    def dparams(self, t: float, E: float, c0: np.ndarray, z: np.ndarray, out: ParamTerms) -> bool:
        """Fill out's rows for the fit keys this block owns (out zeroed by the core; other
        rows untouched); False if it gives none."""
        ...

    def content(self, z: np.ndarray) -> Mapping[str, float | np.ndarray]:
        """What the states hold, by name, for reporting; z (m,) or (m, n)."""
        ...


class BlockBase:
    """Defaults of the optional parts of a BoundaryBlock."""

    size: int = 0
    names: tuple[str, ...] = ()

    @property
    def algebraic(self) -> np.ndarray:
        """Every row differential (a block with algebraic rows overrides this)."""
        return np.zeros(self.size, np.int8)

    def rtol(self) -> float | None:
        """The core's rtol."""
        return None

    def scales(self, area_m2: float, t_scale: float, D_min: float | None) -> tuple[float, float]:
        """No scales of its own."""
        return 0.0, 0.0

    def breakpoints(self, t0, t1, E0, slope) -> tuple[np.ndarray, np.ndarray]:
        """No grading: no split, no step limit."""
        return np.zeros(0), np.array([np.inf])

    def dparams(self, t, E, c0, z, out: ParamTerms) -> bool:
        """No sensitivities."""
        return False

    def content(self, z: np.ndarray) -> dict:
        """Each state by its name."""
        z = np.asarray(z)
        return {name: z[j] for j, name in enumerate(self.names)}


class TransferBlock(BlockBase):
    """The electron transfers between dissolved species, as a size-0 block.

    Reduction rate of transfer j: k_f·c_O - k_b·c_R (Butler–Volmer or Marcus, rates.py),
    flux -rate into Ox and +rate into Red, current -n·F·rate. The incidence matrix
    (incidence[s, j] = +1 for Red, -1 for Ox) is kept: the core reads the transfers'
    current in flux form through flux_electrons = w, the minimum-norm solution of
    Iᵀw = -n (least squares). The flux form (`flux_form`) needs only that this
    system have an exact solution: always at full column rank, and also for a cycle of
    transfers whose electron counts close (A/B, B/C, A/C with n 1, 1, 2). A cycle whose
    counts do not close keeps the rate form. No transfers: an empty
    flux-form block (no rank of a 0 × 0 matrix, which NumPy 2.4.4 refuses).
    """

    def __init__(
        self,
        transfers,
        index: dict[str, int],
        eta_max: float,
        k0_rev: float = REVERSIBLE_K0_M_S,
        labels=None,
        f: float = F_RT,
    ):
        """`k0_rev` (m/s) stands in for a "reversible" transfer (k0 None; reversible_k0).
        `labels`: each transfer's fit-key prefix ("ET2"), for `dparams`; by
        default ET1, ET2, … in the order given. `f`: F/RT (1/V) at the run's temperature
        (spec.f)."""
        self.size, self.names = 0, ()
        self.labels = (tuple(labels) if labels is not None
                       else tuple(f"ET{j}" for j in range(1, len(transfers) + 1)))  # fmt: skip
        if len(self.labels) != len(transfers):
            raise ValueError("one label per transfer")
        # a transfer's k0 and α are fit keys only when the user gave a k0 (not the stand-in)
        self.kinetic = tuple(t.k0_cm_s is not None for t in transfers)
        involved = sorted({index[t.ox] for t in transfers} | {index[t.red] for t in transfers})
        local = {s: q for q, s in enumerate(involved)}
        self.laws = []  # (o, r local; n·F/RT; E0; k0 m/s; α; Marcus table or None)
        fc_r, fc_c = [], []
        for t in transfers:
            o, r = local[index[t.ox]], local[index[t.red]]
            k0 = k0_rev if t.k0_cm_s is None else t.k0_cm_s * CM_S_TO_M_S
            alpha = 0.5 if t.k0_cm_s is None else t.alpha
            table = MarcusTable(t.lambda_eV * f, eta_max) if t.marcus else None  # λ in kT
            self.laws.append((o, r, t.n * f, t.E0, k0, alpha, table, float(t.n)))
            fc_r += [o, o, r, r]
            fc_c += [o, r, o, r]
        self.incidence = np.zeros((len(involved), len(transfers)))
        for j, (o, r, *_) in enumerate(self.laws):
            self.incidence[o, j], self.incidence[r, j] = -1.0, 1.0
        q = -np.array([law[7] for law in self.laws])  # electrons removed per unit rate
        w = np.linalg.lstsq(self.incidence.T, q, rcond=None)[0] if transfers else np.zeros(0)
        # exact when the least-squares residual is round-off (lstsq's own accuracy on
        # small integer matrices, ~1e-15 of n): consistent cycles included
        resid = float(np.max(np.abs(self.incidence.T @ w - q), initial=0.0))
        self.flux_form = resid <= 1e-12 * max(1.0, float(np.max(np.abs(q), initial=0.0)))
        self.pattern = BlockPattern.build(involved, w, fc=(fc_r, fc_c))

    def initial(self, E_start, c_bulk) -> np.ndarray:
        """No states."""
        return np.zeros(0)

    def atol(self) -> np.ndarray:
        """No states."""
        return np.zeros(0)

    def electrons(self, z: np.ndarray):
        """No states: nothing held."""
        z = np.asarray(z)
        return 0.0 if z.ndim < 2 else np.zeros(z.shape[1])

    def _rates(self, E):
        """Per transfer (k_f, k_b, dk_f/dE, dk_b/dE), m/s and m s⁻¹ V⁻¹."""
        for o, r, nf, e0, k0, alpha, table, n in self.laws:
            if table is None:
                f_ox, f_red, d_ox, d_red = butler_volmer(E, e0, alpha, nf)
            else:
                f_ox, f_red, d_ox, d_red = table.factors(E, e0, nf)
            yield o, r, n, k0 * f_red, k0 * f_ox, k0 * d_red, k0 * d_ox

    def evaluate(self, t, E, c0, z, out: BoundaryTerms, jac: bool) -> None:
        """Fluxes into Ox and Red, current and (jac) their partials."""
        sp_ = self.pattern.species
        flux = out.flux
        flux[:] = 0.0
        cur = 0.0
        if jac:
            out.fc[:] = 0.0
            out.dflux_dE[:] = 0.0
            out.dcur_dc[:] = 0.0
            dcur_dE = 0.0
        for j, (o, r, n, kf, kb, dkf, dkb) in enumerate(self._rates(E)):
            co, cr = c0[sp_[o]], c0[sp_[r]]
            rate = kf * co - kb * cr  # reduction rate, mol m⁻² s⁻¹
            flux[o] -= rate
            flux[r] += rate
            q = -n * FARADAY  # i = -nF·rate (IUPAC: reduction is cathodic)
            cur += q * rate
            if jac:
                drate = dkf * co - dkb * cr
                out.fc[4 * j : 4 * j + 4] += (-kf, kb, kf, -kb)  # (o,o) (o,r) (r,o) (r,r)
                out.dflux_dE[o] -= drate
                out.dflux_dE[r] += drate
                out.dcur_dc[o] += q * kf
                out.dcur_dc[r] -= q * kb
                dcur_dE += q * drate
        out.current = cur
        if jac:
            out.dcur_dE = dcur_dE

    def current(self, t, E, c0, z) -> tuple[float, float]:
        """Σ -nF·rate and its E_eff-derivative."""
        sp_ = self.pattern.species
        cur = dcur = 0.0
        for o, r, n, kf, kb, dkf, dkb in self._rates(E):
            co, cr = c0[sp_[o]], c0[sp_[r]]
            cur -= n * FARADAY * (kf * co - kb * cr)
            dcur -= n * FARADAY * (dkf * co - dkb * cr)
        return cur, dcur

    def dparams(self, t, E, c0, z, out: ParamTerms) -> bool:
        """∂flux/∂p and ∂i/∂p for the keys `<label>.E0` (V), `.k0` (cm/s, a given k0 only)
        and `.alpha` (Butler–Volmer with a given k0) of its transfers, found by
        name; False when it owns none of `out.keys`. The rate factors depend on E − E⁰
        only, so ∂/∂E⁰ = −∂/∂E (the cap and the Marcus clamp included); ∂/∂α multiplies
        both BV exponents' slopes by −nf·(E − E⁰), through `capped_pair` as the factors."""
        where = {key: q for q, key in enumerate(out.keys)}
        sp_ = self.pattern.species
        got = False
        for law, label, kinetic in zip(self.laws, self.labels, self.kinetic):
            o, r, nf, e0, k0, alpha, table, n = law
            rows = [(where.get(f"{label}.E0"), "E0")]
            if kinetic:
                rows += [(where.get(f"{label}.k0"), "k0")]
                if table is None:
                    rows += [(where.get(f"{label}.alpha"), "alpha")]
            rows = [(q, what) for q, what in rows if q is not None]
            if not rows:
                continue
            got = True
            if table is None:
                f_ox, f_red, d_ox, d_red = butler_volmer(E, e0, alpha, nf)
            else:
                f_ox, f_red, d_ox, d_red = table.factors(E, e0, nf)
            co, cr = c0[sp_[o]], c0[sp_[r]]
            for q, what in rows:
                if what == "E0":  # k_f = k0·f_red, k_b = k0·f_ox
                    dkf, dkb = -k0 * d_red, -k0 * d_ox
                elif what == "k0":
                    dkf, dkb = CM_S_TO_M_S * f_red, CM_S_TO_M_S * f_ox
                else:
                    arg = nf * (E - e0)
                    _, _, a_ox, a_red = capped_pair((1 - alpha) * arg, -alpha * arg, -arg, -arg)
                    dkf, dkb = k0 * a_red, k0 * a_ox
                drate = dkf * co - dkb * cr
                out.flux[q, o] -= drate
                out.flux[q, r] += drate
                out.current[q] += -n * FARADAY * drate
        return got


class NernstBlock(BlockBase):
    """K reversible couples O_j + n_j e⁻ ⇌ R_j held at Nernst at node 0: one multiplier r_j
    per couple (its reduction flux, mol m⁻² s⁻¹), `algebraic = 2`, its row the
    constraint g_j = w_O·c_O(0) − w_R·c_R(0) with the bounded
    weights w_O = 1/(1 + e^ϑ), w_R = e^ϑ/(1 + e^ϑ), ϑ = n_j·F(E_eff − E⁰_j)/RT (never
    c_O − e^ϑ·c_R, which overflows). Fluxes ∓r_j into O_j and R_j, current −Σ n_j·F·r_j,
    flux_electrons (n/2, −n/2) per couple (TransferBlock's minimum-norm weights: Iᵀw = −n).
    Species may repeat across couples (EE: B is R of one couple and O of the next); each
    couple has its own two channels, which the core adds on node 0.

    The core builds it from the spec's k0-None transfers (_nernst_route); it holds no
    electrons of its own (they stay in node 0's species).
    """

    def __init__(self, couples, r_atol: float = 1e-13, labels=None, f: float = F_RT):
        """couples: (ox index, red index, E⁰ V, n) per couple; `r_atol` mol m⁻² s⁻¹;
        `labels` each couple's fit-key prefix for `dparams` (default ET1, ET2, …); `f`
        F/RT (1/V) at the run's temperature (spec.f)."""
        cp = [(int(o), int(r), float(e0), int(n)) for o, r, e0, n in couples]
        k = len(cp)
        self.labels = (tuple(labels) if labels is not None
                       else tuple(f"ET{j}" for j in range(1, k + 1)))  # fmt: skip
        if len(self.labels) != k:
            raise ValueError("one label per couple")
        self.size, self.names = k, tuple(f"nernst_r{j + 1}" for j in range(k))
        self.couples = tuple(cp)
        self.ox = np.array([c[0] for c in cp], int)
        self.red = np.array([c[1] for c in cp], int)
        self.E0 = np.array([c[2] for c in cp], float)
        self.n = np.array([c[3] for c in cp], float)
        self.nf = self.n * f
        self.r_atol = float(r_atol)
        j = np.arange(k)
        species = np.ravel(np.column_stack([self.ox, self.red]))
        fe = np.ravel(np.column_stack([self.n / 2, -self.n / 2]))
        pairs = np.repeat(j, 2)  # couple of each channel: 0, 0, 1, 1, …
        chan = np.arange(2 * k)
        self.pattern = BlockPattern.build(species, fe, zc=(pairs, chan), fz=(chan, pairs))

    @property
    def algebraic(self) -> np.ndarray:
        """Every r_j a multiplier: index 2 with E_eff prescribed (the core demotes it to 1
        where E_eff is on its algebraic row)."""
        return np.full(self.size, 2, np.int8)

    def initial(self, E_start, c_bulk) -> np.ndarray:
        """r = 0 (the core makes the multipliers consistent)."""
        return np.zeros(self.size)

    def atol(self) -> np.ndarray:
        """The multipliers' atol, mol m⁻² s⁻¹."""
        return np.full(self.size, self.r_atol)

    def electrons(self, z):
        """Nothing held: the couples' electrons are in node 0's species."""
        z = np.asarray(z)
        return 0.0 if z.ndim < 2 else np.zeros(z.shape[1])

    def evaluate(self, t, E, c0, z, out: BoundaryTerms, jac: bool) -> None:
        """g_j, the fluxes ∓r_j, the current and (jac) their partials."""
        th = self.nf * (E - self.E0)
        wo, wr = expit(-th), expit(th)
        co, cr = c0[self.ox], c0[self.red]
        out.dz[:] = wo * co - wr * cr
        out.flux[0::2] = -z
        out.flux[1::2] = z
        out.current = -FARADAY * float(self.n @ z)
        if jac:
            out.zc[0::2] = wo
            out.zc[1::2] = -wr
            out.fz[0::2] = -1.0
            out.fz[1::2] = 1.0
            out.dz_dE[:] = -self.nf * wo * wr * (co + cr)
            out.dflux_dE[:] = 0.0
            out.dcur_dz[:] = -FARADAY * self.n
            out.dcur_dc[:] = 0.0
            out.dcur_dE = 0.0

    def current(self, t, E, c0, z) -> tuple[float, float]:
        """(−Σ n·F·r, 0): no current function of E_eff (why E_eff goes on a row)."""
        return -FARADAY * float(self.n @ np.asarray(z)), 0.0

    def dparams(self, t, E, c0, z, out: ParamTerms) -> bool:
        """∂g_j/∂E⁰_j = −∂g_j/∂E for the keys `<label>.E0` of its couples; the
        fluxes and the current read r alone. False when it owns none of `out.keys`."""
        where = {key: q for q, key in enumerate(out.keys)}
        th = self.nf * (E - self.E0)
        wo, wr = expit(-th), expit(th)
        co, cr = c0[self.ox], c0[self.red]
        got = False
        for j, label in enumerate(self.labels):
            q = where.get(f"{label}.E0")
            if q is not None:
                out.dz[q, j] = self.nf[j] * wo[j] * wr[j] * (co[j] + cr[j])
                got = True
        return got


class NodeZeroBlock(BlockBase):
    """A caller's block and the node-0 Nernst block as the core's one `boundary`:
    simulate takes a single block, so both share node 0 through this composite, which
    concatenates their states (the caller's first), channels and Jacobian patterns. No
    interface change: the caller's block sees its own states and terms only.

    The core reports the caller's part alone (SimResult.boundary_states, current_boundary,
    q_B) through `m_user` and `user_mask`; content, electrons, scales, breakpoints and rtol
    are the caller's (the Nernst rows take the core's rtol). `user` may be None.
    """

    def __init__(self, user, nernst: NernstBlock):
        """`user` the caller's block (or None), `nernst` the Nernst block."""
        self.user, self.nernst = user, nernst
        mu = int(user.size) if user is not None else 0
        pu = user.pattern if user is not None else BlockPattern.build()
        pn = nernst.pattern
        ku = len(pu.species)
        self.m_user, self.k_user = mu, ku
        self.size = mu + nernst.size
        self.names = (tuple(user.names) if user is not None else ()) + nernst.names
        self.user_mask = np.arange(self.size) < mu

        def cat(a, b, rb, cb):
            """Pattern pair a then b shifted by (rb, cb)."""
            return np.concatenate([a[0], b[0] + rb]), np.concatenate([a[1], b[1] + cb])

        self.pattern = BlockPattern.build(
            np.concatenate([pu.species, pn.species]),
            np.concatenate([pu.flux_electrons, pn.flux_electrons]),
            zz=cat(pu.zz, pn.zz, mu, mu), zc=cat(pu.zc, pn.zc, mu, ku),
            fz=cat(pu.fz, pn.fz, ku, mu), fc=cat(pu.fc, pn.fc, ku, ku),
        )  # fmt: skip
        self._ut = BoundaryTerms(pu, mu)
        self._nt = BoundaryTerms(pn, nernst.size)
        # where each Jacobian block of the Nernst part starts in the concatenation
        self._cut = {key: len(getattr(pu, key)[0]) for key in ("zz", "zc", "fz", "fc")}

    @property
    def algebraic(self) -> np.ndarray:
        """The caller's indices, then the Nernst rows' (2)."""
        own = np.asarray(self.user.algebraic, int) if self.user is not None else np.zeros(0)
        return np.concatenate([own, np.asarray(self.nernst.algebraic, int)]).astype(np.int8)

    def initial(self, E_start, c_bulk) -> np.ndarray:
        """Both blocks' starts."""
        own = self.user.initial(E_start, c_bulk) if self.user is not None else np.zeros(0)
        return np.concatenate([np.asarray(own, float), self.nernst.initial(E_start, c_bulk)])

    def atol(self) -> np.ndarray:
        """Both blocks' atol."""
        own = self.user.atol() if self.user is not None else np.zeros(0)
        return np.concatenate([np.asarray(own, float), self.nernst.atol()])

    def rtol(self) -> float | None:
        """The caller's (the core applies it to the caller's states only)."""
        return self.user.rtol() if self.user is not None else None

    def scales(self, area_m2, t_scale, D_min) -> tuple[float, float]:
        """The caller's (the Nernst rows carry the solution's scale)."""
        return self.user.scales(area_m2, t_scale, D_min) if self.user is not None else (0.0, 0.0)

    def breakpoints(self, t0, t1, E0, slope):
        """The caller's."""
        if self.user is None:
            return super().breakpoints(t0, t1, E0, slope)
        return self.user.breakpoints(t0, t1, E0, slope)

    def dparams(self, t, E, c0, z, out: ParamTerms) -> bool:
        """The caller's sensitivities on its states and channels, then the Nernst rows' own
        (their E⁰ keys), each into its part."""
        z = np.asarray(z)
        mu, ku = self.m_user, self.k_user

        def part(cut_z, cut_k, current):
            """ParamTerms on copies of out's rows (a row a part does not own keeps its
            value, as the contract asks: check_block plants a stale row)."""
            sub = ParamTerms(out.keys, 0, 0)
            sub.dz, sub.flux = out.dz[:, cut_z].copy(), out.flux[:, cut_k].copy()
            sub.current = out.current.copy() if current else np.zeros(len(out.keys))
            return sub

        got = False
        if self.user is not None:
            sub = part(slice(None, mu), slice(None, ku), True)
            got = bool(self.user.dparams(t, E, c0, z[:mu], sub))
            if got:
                out.dz[:, :mu], out.flux[:, :ku], out.current[:] = sub.dz, sub.flux, sub.current
        own = part(slice(mu, None), slice(ku, None), False)
        if self.nernst.dparams(t, E, c0, z[mu:], own):
            out.dz[:, mu:], out.flux[:, ku:] = own.dz, own.flux
            out.current[:] += own.current
            got = True
        return got

    def content(self, z):
        """The caller's content."""
        return {} if self.user is None else self.user.content(np.asarray(z)[: self.m_user])

    def electrons(self, z):
        """The caller's electrons (the Nernst block holds none)."""
        z = np.asarray(z)
        if self.user is None:
            return 0.0 if z.ndim < 2 else np.zeros(z.shape[1])
        return self.user.electrons(z[: self.m_user])

    def evaluate(self, t, E, c0, z, out: BoundaryTerms, jac: bool) -> None:
        """Both blocks into their own terms, then concatenated into `out`."""
        mu, ku = self.m_user, self.k_user
        ut, nt = self._ut, self._nt
        if self.user is not None:
            self.user.evaluate(t, E, c0, z[:mu], ut, jac)
        self.nernst.evaluate(t, E, c0, z[mu:], nt, jac)
        out.dz[:mu], out.dz[mu:] = ut.dz, nt.dz
        out.flux[:ku], out.flux[ku:] = ut.flux, nt.flux
        out.current = ut.current + nt.current
        self.user_current = ut.current
        if jac:
            for key, a in self._cut.items():
                dst = getattr(out, key)
                dst[:a], dst[a:] = getattr(ut, key), getattr(nt, key)
            out.dz_dE[:mu], out.dz_dE[mu:] = ut.dz_dE, nt.dz_dE
            out.dflux_dE[:ku], out.dflux_dE[ku:] = ut.dflux_dE, nt.dflux_dE
            out.dcur_dz[:mu], out.dcur_dz[mu:] = ut.dcur_dz, nt.dcur_dz
            out.dcur_dc[:ku], out.dcur_dc[ku:] = ut.dcur_dc, nt.dcur_dc
            out.dcur_dE = ut.dcur_dE + nt.dcur_dE

    def current(self, t, E, c0, z) -> tuple[float, float]:
        """Sum of both blocks' (i, ∂i/∂E_eff)."""
        z = np.asarray(z)
        i, di = self.nernst.current(t, E, c0, z[self.m_user :])
        if self.user is not None:
            iu, diu = self.user.current(t, E, c0, z[: self.m_user])
            i, di = i + iu, di + diu
        return i, di


def _nernst_route(spec: MechanismSpec, index: dict[str, int]) -> list[int]:
    """Indices of the transfers the node-0 Nernst block takes: every k0-None one,
    unless the transfers form a cycle (incidence rank below their number: the Nernst
    constraints would then fix one ratio twice, and a cycle whose E⁰ do not close has no
    solution), which keeps them all on Butler–Volmer at reversible_k0."""
    rev = [j for j, t in enumerate(spec.transfers) if t.k0_cm_s is None and not t.marcus]
    if not rev:
        return []
    inc = np.zeros((len(index), len(spec.transfers)))
    for j, t in enumerate(spec.transfers):
        inc[index[t.ox], j], inc[index[t.red], j] = -1.0, 1.0
    if np.linalg.matrix_rank(inc) < len(spec.transfers):
        return []
    return rev


def _equilibrium_route(spec: MechanismSpec, index: dict[str, int], eq) -> tuple[list, list]:
    """(routed, implied) for a run with equilibrium rows: _nernst_route's rule
    with the fast steps counted in the cycles. A k0-None transfer whose ratio the Nernst
    rows already routed and the equilibria fix (a square scheme's second couple: four
    ratios, three independent) is implied: left out, its flux carried by the others
    (every species of the cycle is at equilibrium with E at node 0, and the flux-form
    current reads all paths alike), when its E⁰ closes the cycle to CYCLE_TOL_V. A cycle
    that does not close keeps every k0-None transfer on Butler–Volmer at reversible_k0,
    as _nernst_route does. Kinetic transfers fix no ratio and take no part."""
    rev = [j for j, t in enumerate(spec.transfers) if t.k0_cm_s is None and not t.marcus]
    if not rev:
        return [], []
    inc = np.zeros((len(index), len(spec.transfers)))
    for j, t in enumerate(spec.transfers):
        inc[index[t.ox], j], inc[index[t.red], j] = -1.0, 1.0
    routed, implied, basis = [], [], eq.N  # eq.N has full column rank (no loop)
    for j in rev:
        trial = np.hstack([basis, inc[:, [j]]])
        if np.linalg.matrix_rank(trial) > basis.shape[1]:
            routed.append(j)
            basis = trial
        else:
            implied.append(j)
    # ln c along the routed Nernst pairs (at E = 0: ln(c_R/c_O) = n·f·E⁰) and the equilibria
    edges: dict[int, list] = {}
    for j in routed:
        t = spec.transfers[j]
        o, r, d = index[t.ox], index[t.red], t.n * spec.f * t.E0
        edges.setdefault(o, []).append((r, d))
        edges.setdefault(r, []).append((o, -d))
    for a, b, lnk in zip(eq.a, eq.b, eq.lnK):
        edges.setdefault(int(a), []).append((int(b), float(lnk)))
        edges.setdefault(int(b), []).append((int(a), -float(lnk)))
    logp: dict[int, float] = {}
    for start in edges:
        if start in logp:
            continue
        logp[start], todo = 0.0, [start]
        while todo:
            s_ = todo.pop()
            for nxt, d in edges[s_]:
                if nxt not in logp:
                    logp[nxt] = logp[s_] + d
                    todo.append(nxt)
    for j in implied:
        t = spec.transfers[j]
        gap = logp[index[t.red]] - logp[index[t.ox]] - t.n * spec.f * t.E0
        if abs(gap) > spec.f * CYCLE_TOL_V * t.n:  # in volts per electron, as the cycle check
            return [], []
    return routed, implied


@dataclass(frozen=True)
class DenseTerms:
    """A block's terms as dense arrays over every species (the pre-2.0 BoundaryTerms).

    Kept for `surface._LayerLaw.terms` and
    for tests (`dense_terms`). Same units and signs as BoundaryTerms.
    """

    dz: np.ndarray  # (m,)
    flux: np.ndarray  # (n_s,)
    current: float
    dz_dz: np.ndarray  # (m, m)
    dz_dc: np.ndarray  # (m, n_s)
    dz_dE: np.ndarray  # (m,)
    dflux_dz: np.ndarray  # (n_s, m)
    dflux_dc: np.ndarray  # (n_s, n_s)
    dflux_dE: np.ndarray  # (n_s,)
    dcur_dz: np.ndarray  # (m,)
    dcur_dc: np.ndarray  # (n_s,)
    dcur_dE: float


def dense_terms(block: BoundaryBlock, t: float, E: float, c0: np.ndarray, z: np.ndarray):
    """block.evaluate(jac=True) scattered onto dense arrays over every species (tests)."""
    p, m, ns = block.pattern, block.size, len(c0)
    out = BoundaryTerms(p, m)
    block.evaluate(t, E, np.asarray(c0, float), np.asarray(z, float), out, True)
    sp_ = p.species

    def dense(shape, rows, cols, vals):
        """COO sum of the entries."""
        a = np.zeros(shape)
        np.add.at(a, (rows, cols), vals)
        return a

    flux = np.bincount(sp_, out.flux, minlength=ns) if len(sp_) else np.zeros(ns)
    return DenseTerms(
        dz=out.dz.copy(), flux=flux, current=float(out.current),
        dz_dz=dense((m, m), *p.zz, out.zz), dz_dc=dense((m, ns), p.zc[0], sp_[p.zc[1]], out.zc),
        dz_dE=out.dz_dE.copy(), dflux_dz=dense((ns, m), sp_[p.fz[0]], p.fz[1], out.fz),
        dflux_dc=dense((ns, ns), sp_[p.fc[0]], sp_[p.fc[1]], out.fc),
        dflux_dE=np.bincount(sp_, out.dflux_dE, minlength=ns) if len(sp_) else np.zeros(ns),
        dcur_dz=out.dcur_dz.copy(),
        dcur_dc=np.bincount(sp_, out.dcur_dc, minlength=ns) if len(sp_) else np.zeros(ns),
        dcur_dE=float(out.dcur_dE),
    )  # fmt: skip


def check_block(block: BoundaryBlock, t: float, E: float, c0, z, h_z=None, h_c=None,
                h_E: float = 1e-7, param_keys: tuple[str, ...] = (),
                param_fd: Mapping[str, tuple[Callable[[float], BoundaryBlock], float]]
                | None = None) -> dict[str, float]:  # fmt: skip
    """Contract checks of one block at one point, for tests (debug mode): worst errors.

    - "jacobian": analytic partials (z, c0, E_eff) against central differences of
      (dz, flux, current), each row against its own scale;
    - "outside": the largest finite-difference entry that BlockPattern does not declare,
      relative to its row (a missing nonzero would silently drop a term);
    - "identity": |current - F·(∂electrons/∂z·dz + flux_electrons·flux)| over the scale of
      its terms, the first term a directional derivative by Ridders' extrapolation
      (`_ridders`), so that nonlinear electrons() pass too (a fixed
      central difference read 1.7e-7 for z³);
    - "current": |current() - evaluate| for (i, ∂i/∂E_eff), relative;
    - "dcur_dE": how negative ∂i/∂E_eff is, relative to itself, its difference and
      F/RT·|i| (≥ 0 required: a positive value is a violation beyond
      round-off);
    - "dparams" (with param_keys, the fit keys of params/config): 0 when dparams finds its
      rows by key (the same values with the keys reversed), leaves the row of a key it
      does not own untouched (a stale value there stays) and writes nothing when it
      returns False; inf otherwise, or the relative difference of the reversed rows.
      With param_fd (fit key → (rebuild(value) -> block, value)) every key there must be
      answered: dparams True and its row equal to central differences of the blocks
      rebuilt at value·(1 ± 1e-6) (relative to the row), inf when it is not answered (a
      block that looks for a mistyped key writes nothing, which the rest cannot see).
    """
    c0, z = np.asarray(c0, float), np.asarray(z, float)
    m, ns = block.size, len(c0)
    h_z = np.full(m, 1e-7) if h_z is None else np.broadcast_to(h_z, (m,))
    h_c = np.full(ns, 1e-7) if h_c is None else np.broadcast_to(h_c, (ns,))
    d = dense_terms(block, t, E, c0, z)

    def pack(tt):
        """(dz, flux, current) as one vector."""
        return np.concatenate([tt.dz, tt.flux, [tt.current]])

    def fd(fun, x, h):
        """Central differences, one column per entry of x."""
        cols = []
        for k in range(len(x)):
            xp, xm = x.copy(), x.copy()
            xp[k] += h[k]
            xm[k] -= h[k]
            cols.append((pack(fun(xp)) - pack(fun(xm))) / (2 * h[k]))
        return np.array(cols).T.reshape(m + ns + 1, len(x))

    num_z = fd(lambda zz: dense_terms(block, t, E, c0, zz), z, h_z)
    num_c = fd(lambda cc: dense_terms(block, t, E, cc, z), c0, h_c)
    num_E = fd(lambda ee: dense_terms(block, t, ee[0], c0, z), np.array([E]), [h_E])
    an_z = np.vstack([d.dz_dz, d.dflux_dz, d.dcur_dz[None]])
    an_c = np.vstack([d.dz_dc, d.dflux_dc, d.dcur_dc[None]])
    an_E = np.concatenate([d.dz_dE, d.dflux_dE, [d.dcur_dE]])[:, None]
    scale = np.abs(pack(d)) + np.max(np.abs(np.hstack([num_z * z, num_c * c0, num_E])),
                                     axis=1, initial=0.0) + 1e-300  # fmt: skip
    worst = 0.0
    for an, num, x in ((an_z, num_z, z), (an_c, num_c, c0), (an_E, num_E, np.ones(1))):
        if num.size:
            worst = max(worst, float(np.max(np.abs(an - num) * np.abs(x) / scale[:, None])))
    # entries the pattern declares (dense positions), everywhere else the FD must vanish
    p, sp_ = block.pattern, block.pattern.species
    mask_z = np.zeros((m + ns + 1, m), bool)
    mask_z[p.zz] = True
    mask_z[m + sp_[p.fz[0]], p.fz[1]] = True
    mask_z[-1] = True
    mask_c = np.zeros((m + ns + 1, ns), bool)
    mask_c[p.zc[0], sp_[p.zc[1]]] = True
    mask_c[m + sp_[p.fc[0]], sp_[p.fc[1]]] = True
    mask_c[-1, sp_] = True
    outside = 0.0
    for num, mask, x in ((num_z, mask_z, z), (num_c, mask_c, c0)):
        if num.size:
            outside = max(outside, float(np.max(np.where(mask, 0.0, np.abs(num) * np.abs(x)
                                                         / scale[:, None]))))  # fmt: skip
    # ∂electrons/∂z·dz as a directional derivative, its first step 1e-2 of z over dz (the
    # rounding of electrons() then ~1e2·eps), Richardson-extrapolated so that nonlinear
    # storage is not penalised by the difference's truncation error
    flux_ch = BoundaryTerms(p, m)
    block.evaluate(t, E, c0, z, flux_ch, False)
    de = de_abs = 0.0
    # an algebraic row's dz is its constraint's residual, not a rate (a reversible
    # layer's residual of 1e2 set the step and left 1e-9 of round-off in the slope)
    rate = np.where(np.asarray(block.algebraic) == 0, d.dz, 0.0)
    if m and np.any(rate):
        step = 1e-2 * (np.max(np.abs(z)) + 1e-300) / np.max(np.abs(rate))

        def slope(v):
            """∂/∂s electrons(z + s·v) at s = 0."""
            return _ridders(lambda s: float(block.electrons(z + s * v)), step)

        # the same along |dz|: the size of the terms that cancel inside ∂electrons/∂z·dz
        # (a film's diffusion moves charge between cells, not out of the film)
        de, de_abs = slope(rate), abs(slope(np.abs(rate)))
    parts = p.flux_electrons * flux_ch.flux
    identity = abs(d.current - FARADAY * (de + float(np.sum(parts))))
    identity /= FARADAY * (de_abs + float(np.sum(np.abs(parts)))) + abs(d.current) + 1e-300
    i_c, di_c = block.current(t, E, c0, z)
    cur = max(abs(i_c - d.current) / (abs(d.current) + 1e-300),
              abs(di_c - d.dcur_dE) / (abs(d.dcur_dE) + 1e-300))  # fmt: skip
    # relative to the slope a current of this size has over RT/F (round-off past a cap)
    neg = max(0.0, -d.dcur_dE) / (abs(d.dcur_dE) + abs(num_E[-1, 0]) + F_RT * abs(d.current)
                                  + 1e-300)  # fmt: skip
    return {"jacobian": worst, "outside": outside, "identity": identity, "current": cur,
            "dcur_dE": neg,
            "dparams": _check_dparams(block, t, E, c0, z, param_keys, param_fd or {})}  # fmt: skip


def _ridders(f: Callable[[float], float], h: float, shrink: float = 1.4,
             levels: int = 10) -> float:  # fmt: skip
    """f'(0) by Ridders' method (Numerical Recipes §5.7): central differences at steps h,
    h/shrink, … extrapolated to step 0 (Neville tableau), the estimate whose error
    estimate is smallest; it stops once the error grows past twice the best (round-off)."""
    a = np.empty((levels, levels))
    a[0, 0] = (f(h) - f(-h)) / (2 * h)
    best, err = a[0, 0], math.inf
    for i in range(1, levels):
        h /= shrink
        a[0, i] = (f(h) - f(-h)) / (2 * h)
        fac = shrink**2
        for j in range(1, i + 1):
            a[j, i] = (a[j - 1, i] * fac - a[j - 1, i - 1]) / (fac - 1)  # h² term removed
            fac *= shrink**2
            e = max(abs(a[j, i] - a[j - 1, i]), abs(a[j, i] - a[j - 1, i - 1]))
            if e <= err:
                best, err = a[j, i], e
        if abs(a[i, i] - a[i - 1, i - 1]) >= 2 * err:
            break
    return float(best)


def _check_dparams(block: BoundaryBlock, t, E, c0, z, keys, param_fd) -> float:
    """check_block's "dparams" entry: rows by fit key, owned rows only (contract of
    ParamTerms), owned keys (param_fd) answered and equal to rebuilt-block differences;
    0 without keys."""
    keys = tuple(keys) + tuple(q for q in param_fd if q not in keys)
    if not keys:
        return 0.0
    k = len(block.pattern.species)

    def rows(o):
        """Every row of o as one (n_p, m + k + 1) array."""
        return np.hstack([o.dz, o.flux, o.current[:, None]])

    ref = ParamTerms(keys, block.size, k)  # zeroed, as the core passes it
    gives = block.dparams(t, E, c0, z, ref)
    alien = "\x00not a fit key"
    rev = ParamTerms(keys[::-1] + (alien,), block.size, k)
    rev.dz[-1], rev.flux[-1], rev.current[-1] = np.nan, np.nan, np.nan  # a stale row
    gives_rev = block.dparams(t, E, c0, z, rev)
    a, b = rows(ref), rows(rev)
    if bool(gives) != bool(gives_rev) or not np.all(np.isnan(b[-1])):
        return math.inf
    if not gives:
        return 0.0 if not np.any(a) and not np.any(b[:-1]) and not param_fd else math.inf
    b = b[:-1][::-1]
    worst = float(np.max(np.abs(a - b) / (np.abs(a) + 1e-300), initial=0.0))
    for key, (rebuild, value) in param_fd.items():
        h = 1e-6 * abs(value) if value else 1e-6
        ends = []
        for v in (value + h, value - h):
            o = BoundaryTerms(block.pattern, block.size)
            rebuild(v).evaluate(t, E, c0, z, o, False)
            ends.append(np.concatenate([o.dz, o.flux, [o.current]]))
        fd_row, row = (ends[0] - ends[1]) / (2 * h), a[keys.index(key)]
        if not (np.all(np.isfinite(fd_row)) and np.all(np.isfinite(row))):
            return math.inf  # a NaN would slip through max() below
        size = float(np.max(np.abs(fd_row), initial=0.0))
        if size > 0 and not np.any(row):
            return math.inf  # owned but not answered: a mistyped key
        worst = max(worst, float(np.max(np.abs(row - fd_row), initial=0.0)) / (size + 1e-300))
    return worst


# ---------------------------------------------------------------------- checks
def validate_native(spec: MechanismSpec, electrode: Electrode, wave: Waveform | Programme) -> None:
    """Raise ValueError for what the native engine does not model. Every
    homogeneous step the network compiler accepts runs (first and second order, reversible
    or not); what stays refused is the compiler's own (compile_network's checks)."""
    electrode.validate()
    wave.validate()
    problems = []
    for i, c in enumerate(spec.chemistry, 1):
        if c.kind not in NATIVE_KINDS:
            problems.append(f"C{i}: the native engine does not take '{c.kind}' steps "
                            "(a pH-resolved spec has no protonation step)")  # fmt: skip
    if problems:
        raise ValueError("; ".join(problems))


# ---------------------------------------------------------------------- pieces
def _mesh(
    spec: MechanismSpec,
    electrode: Electrode,
    t_max: float,
    numerics: Numerics,
    t_first: float | None = None,
):
    """Node positions (m), from x = 0 to past 6√(D_max t_max), with engine's policy.

    `t_first` (s), from step_first_time (the first output after a potential step, or a
    sweep's τ/2.3²), also caps the first step at √(D_min·t_first)/(MESH_RESOLUTION·refine);
    γ stays the policy's.
    """
    refine = numerics.mesh_refine
    d_max = max(s.D_cm2_s for s in spec.species) * CM2_S_TO_M2_S
    length = DOMAIN_FACTOR * math.sqrt(d_max * t_max)
    dx0 = capped_first_step(spec, electrode, t_max, refine)
    if dx0 is not None:
        gamma = 1 + (MESH_GAMMA - 1) / refine
    else:
        gamma = 1 + (SP_MESH_GAMMA - 1) / refine
        dx0 = diffusion_first_step(spec, t_max, refine)
    if t_first is not None:
        d_min = min(s.D_cm2_s for s in spec.species) * CM2_S_TO_M2_S
        dx0 = min(dx0, math.sqrt(d_min * t_first) / (MESH_RESOLUTION * refine))
    k = max(2, math.ceil(math.log1p(length * (gamma - 1) / dx0) / math.log(gamma) - 1e-9))
    x = dx0 * (gamma ** np.arange(k + 1) - 1) / (gamma - 1)
    return x


def _at_breakpoint(tt: np.ndarray, t0: float) -> np.ndarray:
    """Times past t0 by round-off only (≤ 1e6 ulps of tt): the breakpoint itself."""
    return (tt > t0) & (tt - t0 < 1e6 * np.spacing(np.abs(tt)))  # ulps of tt, not of 1


def step_first_time(
    wave: Waveform | Programme | None,
    segs,
    t_out: np.ndarray,
    n_max: int = 1,
    f: float = F_RT,
) -> float | None:
    """Shortest time (s) the first mesh step must resolve as √(D t), else None.

    A step is CA's start (the bulk is not at rest with E_step) or a jump of E between
    legs. Its current varies on the scale of the first output time after it, so the first
    mesh step must resolve √(D t₁) there (box1Y read 3.5e-4 of Cottrell at 1 ms,
    first-step limited). A sweep's wave varies on τ = RT/(n_max·F·|v|) (the fastest leg):
    it gives τ/SWEEP_FIRST_STEP_FACTOR², so the cap is √(D τ)/(50·2.3) (the
    reversible CV was first-step limited at 6.2e-5 without it).
    A programme that starts on a hold (CA, a staircase) starts with a step; `wave` is not
    read (kept for the callers' signature). `f`: F/RT (1/V) at the run's temperature.
    """
    starts = [0.0] if segs[0][3] == 0 else []
    for (t0, t1, e0, slope), nxt in zip(segs[:-1], segs[1:]):
        if abs(nxt[2] - (e0 + slope * (t1 - t0))) > 1e-9:  # V; a sweep vertex is continuous
            starts.append(nxt[0])
    firsts = []
    for t0 in starts:
        # an output within round-off of the step is the step (the current's `hair` rule),
        # not an interval to resolve (2e-16 s asked for a 1e-14 m step)
        after = t_out[(t_out > t0) & ~_at_breakpoint(t_out, t0)]
        if after.size:
            firsts.append(float(after[0] - t0))
    v = max((abs(seg[3]) for seg in segs), default=0.0)
    if v > 0:
        firsts.append(1.0 / (n_max * f * v) / SWEEP_FIRST_STEP_FACTOR**2)
    return min(firsts) if firsts else None


METRICS = ("box1Y", "box1")  # box1Y the default; box1 = 1.x's weights, tests only
# Exponent P of the radial metric r^P (Rudolph 2004 eq. 11): 2 sphere and hemisphere (a
# hemisphere is the sphere's flux density on half the area), 1 cylinder (ends neglected).
RADIAL_EXPONENT = {"planar": 0, "cylinder": 1, "sphere": 2, "hemisphere": 2}


def _metric(
    x: np.ndarray, scheme: str = "box1Y", geometry: str = "planar", r0: float | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Box volumes `vol` (m, per node) and face factors `gf` (1/m, per face) of the mesh.

    Conductance of face j (between nodes j and j + 1) is D·gf[j]; node j stores vol[j].
    box1Y (module docstring): x = Φ(Y) = (e^Y − 1)/a on equally spaced Y, so
    Φ'(Y) = x + 1/a; face j at Y_j + ΔY/2, x_f = (x_j + 1/a)·√γ − 1/a, gf = 1/(Φ'(x_f)·ΔY);
    vol = Φ'(x_j)·ΔY, half of Φ'(0)·ΔY at node 0. The held last node's volume is unused.
    box1: faces at arithmetic midpoints, gf = 1/h, exact half-sums of h as volumes; box1Y
    on a uniform grid (γ = 1) is its limit, the same arrays when planar.

    Radial geometries (`r0` the electrode radius in m, x = r − r₀): Rudolph 2004
    eq. 16 integrates the box over r^P dr, so faces carry w = (1 + x_f/r₀)^P and volumes
    the midpoint w(x_j)·Φ'(x_j)·ΔY of ∫w·Φ' dY (his eqs. 45–46, checked on the render);
    node 0 keeps its planar half box (w = 1 at the electrode, where block fluxes are per
    unit area). The uniform box1Y keeps that midpoint rule (its γ → 1 limit, w(x_j)·h),
    so it differs from radial box1 by O(h²/r₀²). box1 takes the exact ∫w dx over its
    arithmetic box (factored, so it does not cancel as r₀ → ∞). Everything is per unit
    electrode area: the core multiplies by A₀.
    """
    p = RADIAL_EXPONENT[geometry]
    if p and not (r0 is not None and r0 > 0 and math.isfinite(r0)):
        raise ValueError(f"a {geometry} metric needs a positive radius r0")

    def w(xx):
        """Radial weight (r/r₀)^P at distance xx from the electrode."""
        return (1.0 + xx / r0) ** p if p else np.ones_like(xx)

    h = np.diff(x)
    if scheme == "box1":
        if not p:
            return np.concatenate([[h[0] / 2], (h[:-1] + h[1:]) / 2, [h[-1] / 2]]), 1.0 / h
        xf = 0.5 * (x[:-1] + x[1:])
        edges = np.concatenate([[0.0], xf, [x[-1]]])
        lo, hi = edges[:-1], edges[1:]
        # ∫_lo^hi (1 + x/r₀)^P dx, factored: the difference of the primitive r₀/(P+1)·(…)^(P+1)
        # cancels when the box is thin against r₀ (2.45 % at r₀ = 1e6 m,
        # zero volumes beyond)
        u = (lo + hi) / r0
        shell = 1.0 + u / 2 if p == 1 else 1.0 + u + (lo * lo + lo * hi + hi * hi) / (3 * r0 * r0)
        return (hi - lo) * shell, w(xf) / h
    if scheme != "box1Y":
        raise ValueError(f"metric must be one of {', '.join(METRICS)}")
    # γ from the mesh itself: _mesh builds x_i = h₀(γ^i − 1)/(γ − 1) exactly
    gamma = h[1] / h[0]
    # box1Y is exact only on that image of an equally spaced Y: refuse anything else rather
    # than weight it silently wrong
    if not gamma > 1.0 - 1e-9 or not np.allclose(h[1:] / h[:-1], gamma, rtol=1e-6, atol=0.0):
        raise ValueError("box1Y needs a geometric mesh with ratio γ ≥ 1 (solution._mesh's)")
    if gamma <= 1.0 + 1e-9:  # uniform: the γ → 1 limit, Φ' constant (1/a → ∞ cancels)
        vol = np.concatenate([[h[0] / 2], w(x[1:-1]) * (h[:-1] + h[1:]) / 2, [h[-1] / 2]])
        vol[-1] *= w(x[-1:])[0]
        return vol, w(0.5 * (x[:-1] + x[1:])) / h
    d_y = math.log(gamma)
    inv_a = h[0] / (gamma - 1)
    x_face = (x[:-1] + inv_a) * math.sqrt(gamma) - inv_a
    gf = w(x_face) / ((x_face + inv_a) * d_y)
    vol = w(x) * (x + inv_a) * d_y
    vol[0] = 0.5 * inv_a * d_y
    vol[-1] *= 0.5
    return vol, gf


def node_volumes(
    x: np.ndarray, scheme: str = "box1Y", geometry: str = "planar", r0: float | None = None
) -> np.ndarray:
    """Control volume of each node (m, per unit electrode area): Σ vol·c is the amount the
    discrete scheme conserves.

    The held last node gets its half box. Replaces a trapezoid over x, which is box1's.
    """
    return _metric(x, scheme, geometry, r0)[0]


def _linear_operator(
    x: np.ndarray,
    D: np.ndarray,
    K: np.ndarray,
    scheme: str = "box1Y",
    geometry: str = "planar",
    r0: float | None = None,
    weights: tuple[np.ndarray, np.ndarray] | None = None,
) -> tuple[sparse.csr_matrix, np.ndarray, np.ndarray]:
    """Diffusion + chemistry on the interleaved concentrations; last node held (zero row).

    Returns the operator and the `_metric` arrays (vol, gf) it was built from; `weights`
    (vol, gf), when given, are a grid's own (grid.build: a patched grid).
    """
    n, ns = len(x), len(D)
    vol, gf = _metric(x, scheme, geometry, r0) if weights is None else weights
    rows, cols, vals = [], [], []
    for s in range(ns):
        j = np.arange(n - 1)  # every node but the held one
        right = D[s] * gf[j] / vol[j]
        left = np.where(j > 0, D[s] * gf[j - 1] / vol[j], 0.0)
        rows += [j * ns + s] * 3
        cols += [(j + 1) * ns + s, np.maximum(j - 1, 0) * ns + s, j * ns + s]
        vals += [right, left, -(right + left)]
    for a in range(ns):
        for b in range(ns):
            if K[a, b] != 0:
                j = np.arange(n - 1)
                rows.append(j * ns + a)
                cols.append(j * ns + b)
                vals.append(np.full(n - 1, K[a, b]))
    m = sparse.coo_matrix(
        (np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n * ns,) * 2
    )
    return m.tocsr(), vol, gf


def reversible_k0(spec: MechanismSpec, electrode: Electrode) -> float:
    """k₀ (m/s) of a "reversible" transfer: Butler–Volmer fast against mass transport.

    The error of BV standing in for Nernst scales as the mass-transfer coefficient over k₀
    (D/(r₀k₀), 3.3e-4 of i_max at r₀ = 1 µm with 1 m/s). The fastest coefficient
    is D_max over the shortest physical length (electrode radius, reaction layer √(D/k);
    mesh_lengths), so k₀ = max(1 m/s, REVERSIBLE_K0_FACTOR·D_max/L_min). Planar runs with
    no such length keep 1 m/s. Where E_eff is prescribed or on a row, the node-0 Nernst
    block (NERNST_ROWS) replaces this stand-in; it stays on the Kirchhoff root, on BDF and
    for a cycle of transfers.
    """
    lengths = mesh_lengths(spec, electrode) if spec.species else []
    if not lengths:
        return REVERSIBLE_K0_M_S
    d_max = max(s.D_cm2_s for s in spec.species) * CM2_S_TO_M2_S
    return max(REVERSIBLE_K0_M_S, REVERSIBLE_K0_FACTOR * d_max / min(lengths))


def _marcus_eta_max(spec: MechanismSpec, wave: Waveform | Programme, ohmic: bool) -> float:
    """Table half-range (kT) every Marcus transfer can reach, as surface._marcus_eta_max."""
    # every leg's ends (a CV's vertices, a staircase's steps); behind R_u E_eff also
    # starts from the rest potential E_start
    prog = as_programme(wave)
    ends = prog.ends() + ((prog.E_start,) if ohmic else ())
    reach = max(
        (spec.f * max(abs(e - t.E0) for e in ends) for t in spec.transfers if t.marcus),
        default=0.0,
    )
    eta = MARCUS_ETA_ROUND * math.ceil((reach + MARCUS_ETA_MARGIN) / MARCUS_ETA_ROUND)
    return eta + (MARCUS_ETA_ROUND if ohmic else 0.0)  # E_eff lags E: one more band


def _programme(wave: Waveform | Programme) -> list[tuple[float, float, float, float]]:
    """(t0, t1, E at t0, dE/dt) per leg (programme.Leg); CA is one leg at E_step."""
    return [tuple(leg) for leg in as_programme(wave).legs]


def _output_times(wave: Waveform | Programme, segs, t_eval) -> np.ndarray:
    """Checked output times; by default POINTS_PER_V of travel plus the vertices (a
    programme that only holds, CA or a staircase: CA_POINTS evenly)."""
    end = segs[-1][1]
    if t_eval is None:
        if all(s[3] == 0 for s in segs):
            return np.linspace(0.0, end, CA_POINTS)
        travel = sum(abs(s[3]) * (s[1] - s[0]) for s in segs)
        n = max(int(POINTS_PER_V * travel), 50) + 1
        return np.unique(np.concatenate([np.linspace(0.0, end, n), [s[0] for s in segs]]))
    t = np.asarray(t_eval, float)
    if (t.ndim != 1 or t.size == 0 or not np.all(np.isfinite(t)) or np.any(np.diff(t) <= 0)
            or t[0] < 0 or t[-1] > end * (1 + 1e-9)):  # fmt: skip
        raise ValueError(f"t_eval must be strictly increasing finite times in [0, {end:g}] s")
    t = np.minimum(t, end)  # a rounding past the end is the end
    if np.any(np.diff(t) <= 0):  # [.., end, end + 1e-10] would repeat the end
        raise ValueError(f"t_eval must be strictly increasing finite times in [0, {end:g}] s")
    return t


def programme_duration(wave: Waveform) -> float:
    """Duration of a waveform's programme, s (any technique; 1.x read it from Soft Potato's
    technique object)."""
    return float(_programme(wave)[-1][1])


# Points of 1.x's default output grid (Soft Potato's technique.time_grid()): uniform
# over the programme, plus its vertices
LEGACY_GRID_POINTS = 1001


def legacy_time_grid(wave: Waveform) -> np.ndarray:
    """1.x's default output times of a CV, LSV or CA (Soft Potato 3.4.2's time_grid: 1001
    uniform times and the vertices), for callers whose tables were read on it."""
    segs = _programme(wave)
    end = segs[-1][1]
    uniform = np.linspace(0.0, end, LEGACY_GRID_POINTS)
    vertices = np.array([s[0] for s in segs], float)
    # a uniform time within round-off of a vertex is that vertex, not a second output time
    # (2.8e-14 s apart on a four-cycle CV); the vertices are kept exactly
    tol = 1e-12 * max(1.0, end)
    near = np.min(np.abs(uniform[:, None] - vertices[None, :]), axis=1) <= tol
    return np.unique(np.concatenate([uniform[~near], vertices]))


def _time_scale(segs, f: float = F_RT) -> float:
    """Characteristic time of the programme (s): RT/(F|v|) on a sweep leg, the leg itself
    when it holds E; the shortest over the legs (BoundaryBlock.scales). `f` = F/RT."""
    return min(1.0 / (f * abs(s)) if s else t1 - t0 for t0, t1, _, s in segs)


def _at_rest(spec: MechanismSpec, compiled, c_bulk: np.ndarray, E_start: float) -> np.ndarray:
    """The bulk of a cell at rest at E_start behind R_u:
    every electron transfer at its Nernst equilibrium with E_start, c_R/c_O =
    exp(−n f (E_start − E⁰)), the E⁰ TransferBlock's rates use (detailed balance of
    Butler–Volmer and Marcus alike), with the reversible volume steps, conserved totals
    kept. A uniform bulk far from it started C_dl = 0 on a ~1e-20 s transient that Radau
    could not cross; this keeps the "at rest" convention (no current at t = 0)."""
    ln_k = {}
    for r, rx in enumerate(compiled.network.reactions):
        if compiled.volume[r] or not rx.label.startswith("ET"):
            continue
        t = spec.transfers[int(rx.label[2:]) - 1]  # from_mechanism's key ET<i>, 1-based
        ln_k[r] = -t.n * spec.f * (E_start - t.E0)
    return equilibrium_with_electrode(compiled, c_bulk, ln_k)


def _content_gradient(block, key: str, z: np.ndarray) -> np.ndarray:
    """∂content(z)[key]/∂z by central differences (m,): an R_u law's θ, for any block (the
    frozen interface gives no ∂content/∂z; a deviation block's x = u + x_eq(e_r) is not
    linear in z). One call on the (m, 2m) batch of shifted states, as the
    frozen content takes z (m, n): 2m scalar calls cost ~70 % of a film's run."""
    z = np.asarray(z, float)
    m = z.size
    h = 1e-6 * np.maximum(np.abs(z), 1e-3)
    shift = np.diag(h)
    zs = np.concatenate([z[:, None] + shift, z[:, None] - shift], axis=1)
    vals = np.asarray(block.content(zs)[key], float).reshape(2 * m)
    return (vals[:m] - vals[m:]) / (2 * h)


def _roots_counted(sg: np.ndarray) -> int:
    """Roots of a sampled function from its signs in order: each exact zero is one (a
    touching zero, a fold, too), and each sign change between nonzero neighbours one; a
    change through a zero (+, 0, −) is that zero alone."""
    roots, prev = 0, 0.0
    for v in sg:
        if v == 0:
            roots += 1
        elif prev != 0 and v != prev:
            roots += 1
        prev = v
    return roots


class KirchhoffRootError(ArithmeticError):
    """kirchhoff_root could not certify a root of (E - E_eff)/R_u = i_F(E_eff)."""


class KirchhoffMultipleRootsError(KirchhoffRootError):
    """An R_u law that reads E_eff gives the Kirchhoff residual several roots in the bracket
    (refused rather than one picked). Attributes: E (V), the bracket
    (lo, hi) (V), the sign changes counted and the points sampled; `t` (s) once the core
    adds it."""

    def __init__(self, message: str, E: float, bracket: tuple[float, float], changes: int,
                 points: np.ndarray):  # fmt: skip
        super().__init__(message)
        self.E, self.bracket, self.changes, self.points = E, bracket, changes, points
        self.t: float | None = None


class KirchhoffSlopeError(KirchhoffRootError):
    """A root solve of a current-function run at C_dl = 0 met
    ∂i_F/∂E_eff ≤ −1/R_u (the Kirchhoff residual's slope changed sign: the BoundaryBlock
    contract asks ∂i_F/∂E_eff ≥ 0) on an accepted state, so the drop may have several roots
    and the one found is not certified unique: refused rather than one picked, as an R_u
    law's is (KirchhoffMultipleRootsError). Attributes: E (V), `t` (s) once the core adds
    it."""

    def __init__(self, message: str, E: float):
        super().__init__(message)
        self.E = E
        self.t: float | None = None


def _c0_own(err: Exception) -> Exception:
    """`err`, marked as raised by the C = 0 path itself (a Kirchhoff root or slope refusal, a
    failed leg naming its refused class, the index-1 Newton): the fallback's trigger by
    provenance, so that a block's error of the same type or wording propagates.
    The type and message are left as they are."""
    err._c0_path = True
    return err


def kirchhoff_root(
    current: Callable[[float], tuple[float, float]],
    E: float,
    r_u: float,
    x0: float | None = None,
    *,
    law: SeriesResistance | None = None,
    theta: float = math.nan,
    stats: dict | None = None,
) -> tuple[float, int]:
    """E_eff solving (E - E_eff)/R_u = i_F(E_eff), and the number of current evaluations.

    `current(x)` returns the total current from E_eff (A, every block and transfer, and
    R_p's g_p·x, anodic > 0) and its E_eff-derivative (A/V). With h(x) = (E - x)/R_u -
    i_F(x), h(E) = -i_F(E) and x₁ = E - R_u·i_F(E): when ∂i_F/∂E_eff ≥ 0 (the BoundaryBlock
    invariant, on physical states) h is strictly decreasing and h(x₁) = i_F(E) - i_F(x₁) has
    the other sign (or vanishes), so [x₁, E] brackets the one root whatever the law (the
    block gives no hint). The bracket is certified, not assumed: its far end is evaluated,
    and if h has not changed sign there (a law whose slope is negative, or a root beyond the
    window) it is pushed further out, doubling, up to KIRCHHOFF_WINDOW_V from E. Newton from
    the warm start x0 (or from E) then keeps h(lo) ≥ 0 ≥ h(hi); a step that leaves the
    bracket, or a slope -h'(x) ≤ 0, is replaced by a bisection. The root returned is within
    KIRCHHOFF_XTOL_V + 4 ulp of a sign change of h (bisection) or a Newton step that small
    from the last evaluation, the derivative taken as the law gives it.

    `law`: an R_u law that reads E_eff, R = law.resistance(theta, x); `r_u` is then
    its R_max, so the bracket is [E - R_max·i(E), E],
    certified as above, and Newton's slope is 1/R + (E - x)·R'/R² + ∂i/∂E_eff. h is not
    sure to be monotone: on that bracket the law's analytic tiers first
    (`proves_unique`, no current evaluated), else h sampled at `sample_points`, its sign
    changes counted; more than one raises
    KirchhoffMultipleRootsError, whichever root Newton would reach. `stats` (a dict)
    accumulates the tier counts and the sampling's evaluations; without a law it counts
    under "falling" the evaluations where -h' ≤ 0 (∂i_F/∂E_eff ≤ −1/R_u: h not monotone),
    which the core refuses on accepted states (KirchhoffSlopeError).

    Raises KirchhoffRootError, naming the cause, when the law returns a non-finite value,
    when h keeps its sign over the whole window (|R_u·i_F| beyond it, or negative
    differential resistance steeper than -1/R_u), or when KIRCHHOFF_MAX_ITER iterations
    do not converge.
    """
    what = f"R_u {r_u:g} Ω" if law is None else f"R_u law {type(law).__name__}, R_max {r_u:g} Ω"

    def h_at(x: float) -> tuple[float, float]:
        """(h(x), -h'(x)), the current checked finite."""
        i, di = current(x)
        if not (math.isfinite(i) and math.isfinite(di)):
            raise _c0_own(
                KirchhoffRootError(
                    f"i_F({x:.6g} V) = {i!r} A with slope {di!r} A/V: not finite (E {E:.6g} V)"
                )
            )
        if law is None:
            if stats is not None and 1.0 / r_u + di <= 0.0:
                stats["falling"] = stats.get("falling", 0) + 1
            return (E - x) / r_u - i, 1.0 / r_u + di
        r, _, r_x = law.resistance(theta, x)
        return (E - x) / r - i, 1.0 / r + (E - x) * r_x / (r * r) + di

    h_e, s_e = h_at(E)
    evals = 1
    if h_e == 0.0:
        return E, evals  # i(E) = 0: the bracket is the point E
    # the root lies on the side h(E) points to: h decreasing, h(E) = -i_F(E) > 0 above E
    side = 1.0 if h_e > 0 else -1.0
    width = min(max(r_u * abs(h_e), KIRCHHOFF_XTOL_V), KIRCHHOFF_WINDOW_V)
    while True:
        far = E + side * width
        h_f, s_f = h_at(far)
        evals += 1
        if h_f == 0.0 or (h_f > 0) != (h_e > 0):
            break
        if width >= KIRCHHOFF_WINDOW_V:
            raise _c0_own(
                KirchhoffRootError(
                    f"no root of (E - E_eff)/R_u = i_F within {KIRCHHOFF_WINDOW_V:g} V of "
                    f"E = {E:.6g} V ({what}): i_F(E) = {-h_e:.6g} A, "
                    f"h({far:.6g} V) = {h_f:.6g} A keeps the sign of h(E) — the drop exceeds the "
                    f"window or ∂i_F/∂E_eff < -1/R_u (-h' there {s_f:.6g} A/V)"
                )
            )
        width = min(2.0 * width, KIRCHHOFF_WINDOW_V)
    # orient so that h(lo) > 0 > h(hi)
    lo, hi = (E, far) if h_e > 0 else (far, E)
    if law is not None:
        evals += _unique_or_refuse(h_at, law, E, lo, hi, -h_e, (h_e, h_f), stats)
    if h_f == 0.0:
        return far, evals
    if x0 is None or not lo <= x0 <= hi:
        x, h, s_x = E, h_e, s_e  # Newton from the end already evaluated
    else:
        x = x0
        h, s_x = h_at(x)
        evals += 1
    for _ in range(KIRCHHOFF_MAX_ITER):
        if h == 0.0:
            return x, evals
        if h > 0:  # the sign change lies above x
            lo = x
        else:
            hi = x
        tol = KIRCHHOFF_XTOL_V + 4 * np.spacing(abs(x))
        new = math.nan
        if s_x > 0:  # -h'(x)
            step = h / s_x
            if abs(step) <= tol:  # converged: tested before the bracket, which x may sit on
                return x + step, evals
            new = x + step
        if not lo < new < hi:  # False for NaN too: a bisection
            new = 0.5 * (lo + hi)
            if hi - lo <= tol:
                return new, evals
        x = new
        h, s_x = h_at(x)
        evals += 1
    raise _c0_own(
        KirchhoffRootError(
            f"the Kirchhoff root did not converge in {KIRCHHOFF_MAX_ITER} iterations: bracket "
            f"[{lo:.15g}, {hi:.15g}] V at E = {E:.6g} V ({what})"
        )
    )


def _unique_or_refuse(h_at, law, E, lo, hi, i_E, h_ends, stats) -> int:
    """Uniqueness of the root on the certified bracket [lo, hi] (h(E) and h(far end)
    known, `h_ends`): the law's analytic tier, else the sign changes of h on law.sample_points;
    raises
    KirchhoffMultipleRootsError on more than one. Returns the current evaluations spent."""
    tier = law.proves_unique(E, lo, hi, i_E)
    if stats is not None:
        key = tier if tier is not None else "sampled"
        stats[key] = stats.get(key, 0) + 1
    if tier is not None:
        return 0
    pts = np.asarray(law.sample_points(E, lo, hi), float)
    known = {E: h_ends[0], (hi if lo == E else lo): h_ends[1]}
    hv = np.empty(pts.size)
    n = 0
    for k, x in enumerate(pts):
        if x in known:
            hv[k] = known[x]
        else:
            hv[k] = h_at(float(x))[0]
            n += 1
    changes = _roots_counted(np.sign(hv))
    if stats is not None:
        stats["sample_evals"] = stats.get("sample_evals", 0) + n
    if changes > 1:
        raise _c0_own(KirchhoffMultipleRootsError(
            f"the R_u law {type(law).__name__} gives the Kirchhoff residual "
            f"(E - E_eff)/R_u(E_eff) - i(E_eff) {changes} roots in [{lo:.6g}, {hi:.6g}] V at "
            f"E = {E:.6g} V (bistable ohmic drop): refused at C_dl = 0 rather than one picked; "
            f"give C_dl > 0",
            E, (lo, hi), changes, pts,
        ))  # fmt: skip
    return n


class _Border:
    """The Jacobian on a fixed pattern: the constant operator plus border entries whose
    positions are registered once, so each call only sums values into CSC data."""

    def __init__(self, n: int, linear, entries: list[tuple[np.ndarray, np.ndarray]]):
        lin = linear.tocoo()
        rows = np.concatenate([lin.row] + [np.asarray(r, int) for r, _ in entries])
        cols = np.concatenate([lin.col] + [np.asarray(c, int) for _, c in entries])
        key = cols.astype(np.int64) * n + rows
        uniq, inv = np.unique(key, return_inverse=True)
        self.n, self.nnz = n, len(uniq)
        self.indices = (uniq % n).astype(np.int32)
        counts = np.bincount(uniq // n, minlength=n)
        self.indptr = np.concatenate([[0], np.cumsum(counts)]).astype(np.int32)
        self.inv = inv[lin.nnz :]
        self.base = np.bincount(inv[: lin.nnz], weights=lin.data, minlength=self.nnz)

    def matrix(self, values: list) -> sparse.csc_matrix:
        """CSC of the constant part plus the border values (in registration order)."""
        vals = np.concatenate([np.asarray(v, float).ravel() for v in values])
        data = self.base + np.bincount(self.inv, weights=vals, minlength=self.nnz)
        return sparse.csc_matrix((data, self.indices, self.indptr), shape=(self.n, self.n))


# ---------------------------------------------------------------------- run
def simulate(
    spec: MechanismSpec,
    electrode: Electrode,
    wave: Waveform | Programme,
    t_eval: np.ndarray | None = None,
    Cdl_F: float = 0.0,
    numerics: Numerics = Numerics(),
    boundary: BoundaryBlock | None = None,
    charge: bool = False,
    *,
    out_legs: np.ndarray | None = None,
    series: SeriesElement | None = None,
    resistance: SeriesResistance | None = None,
    R_p_ohm: float = math.inf,
    equilibrium: str | None = None,
    sens_keys: tuple[str, ...] | None = None,
    sens_block: object | None = None,
    _metric_scheme: str = "box1Y",
    _integrator: str = "auto",
    _kirchhoff: str = "auto",
) -> SimResult:
    """One run of the native engine on a validated, pH-resolved MechanismSpec.

    The spec may have no species (n_s = 0: no mesh, the block alone, behind R_u if any).
    `wave` is a 1.x Waveform or a programme of legs (programme.Programme): a
    Waveform is compiled to its legs, with the same results. `out_legs` (with `t_eval`)
    names the leg of each output time, so a sample at a leg's end is the left limit inside
    that leg; by default a vertex belongs to the leg that starts there.
    With `charge`, also the charges passed (SimResult.charge_at, a ChargeReader; module
    docstring).
    `series` (elements.SeriesElement): a series element on the Kirchhoff row behind
    R_u, e.g. a CPE ladder. Its capacitance takes C_dl's place (then `Cdl_F` must be 0),
    its states follow the block's, and its current joins the row and the reported current.
    `resistance` (elements.SeriesResistance): an R_u law R(θ, E_eff) in place of
    spec.Ru_ohm (then 0: one R_u), θ the boundary block's content `resistance.reads`.
    `R_p_ohm`: a parallel resistance from E_eff to ground (inf = none), its current
    E_eff/R_p on the row, in the reported current and, with `charge`, in q_C.
    `equilibrium` (EQUILIBRIUM_FORMS): "kinetic" runs every chemical step on its
    rate constants, a `fast` flag ignored (the engine's front end lumps fast steps first,
    lumping.py: the default path); "algebraic" holds each step marked `fast` at
    equilibrium by a multiplier per node (network.EquilibriumRows, module comment
    "Equilibrium rows" below `simulate`), the alternative for what lumping refuses. None
    (the default) reads `numerics.equilibrium`: "algebraic" there is "algebraic"
    here, "lumped" is "kinetic" (the front end, engine.run, lumped the spec or left it
    unlumped on purpose), so every path that hands its Numerics to the core follows it.
    `numerics.grid` "adaptive" (echemlab.grid) runs twice: a coarse first run, then
    this run on the static patch grid.plan makes from it (SimResult.grid_plan,
    metadata["grid"]); a numerics that carries a plan (a fit's Jacobian columns) runs once,
    on it. The fixed grid (the default) is built through grid.build.
    `_metric_scheme` is for tests only, not a user option: "box1" runs 1.x's discretisation
    (its weights, no first-step cap after a step), the one Soft Potato shares.
    `_integrator` (INTEGRATORS) is for tests and the benchmark only, not a user option:
    "auto" (the default) runs AUTO_INTEGRATOR of the model's class (resolve_integrator;
    BDF on class (c), MassMatrixRadau elsewhere and with sensitivities);
    "Radau", "BDF" and "MassMatrixRadau" are honoured as given.
    metadata["integrator"] records the request ("requested"), the integrator that ran
    ("method") and the model class the run was built as ("class").
    `_kirchhoff` (tests and benchmarks only): at C = 0 behind R_u, "auto" puts
    E_eff on the algebraic row (KIRCHHOFF_ROW = "algebraic", the default) except where
    only the root runs (an R_u law that reads E_eff, or _integrator "BDF", which has no
    mass matrix), and always when the block has algebraic rows; "root" keeps the
    state-space root (refused with algebraic block rows: no current function);
    "algebraic" demands the row (refused elsewhere). Runs that are not C = 0 behind R_u
    take no Kirchhoff root or row whatever the value ("root" and "auto" leave them as
    they are).
    A default run on the row that fails (a refusal or a solver failure) is run again on the
    root, and its metadata["kirchhoff_fallback"] keeps the row's message; if the root fails
    too, the row's error is raised (a minor species a round-off below zero can stop
    the row on a model the root runs, e.g. the film-dissolution series at 1 kΩ).
    A block's algebraic rows (BoundaryBlock.algebraic 1 or 2) run on
    MassMatrixRadau's singular M: module comment "Algebraic block rows" below `simulate`.
    A transfer with k0 None is a row of the node-0 NernstBlock wherever E_eff is
    prescribed or on a row (NERNST_ROWS; with a caller's block, both share node 0 as one
    NodeZeroBlock, the result reporting the caller's part alone; metadata["nernst_rows"]),
    and Butler–Volmer at reversible_k0 elsewhere (the Kirchhoff root, two or more such
    transfers behind R_u at C = 0, a cycle of transfers). A staircase without R_u holds
    the rows exactly (_solve_affine eliminates the multipliers on each hold).
    `sens_keys`: fit keys whose ∂current/∂key the run also returns
    (SimResult.sens, a Sensitivities; module comment "sensitivities" at the end), on the
    vendored Radau with the plain run's steps; the keys it cannot answer are listed there
    with the reason. None (the default) runs without sensitivities. Sensitivities cover jumps,
    exact holds, a caller's block (the keys it owns, found by probing its dparams) and the charges
    (Sensitivities.charge_at, Sensitivities.observe). `sens_block(key, value)`: the
    caller's block rebuilt with one of its keys at `value` (its start state
    and electrons at p ± δ): an object called as sens_block(key, value) → block, with a
    method value(key) → the key's value (layers.BlockRebuild, SurfaceLayerBlock.rebuild());
    without it, the caller's block answers no key.
    """
    adaptive = getattr(numerics, "grid", "fixed") == "adaptive" and numerics.grid_plan is None
    if adaptive and boundary is not None:
        # the adaptive grid is validated on solution models only: a surface layer, film or
        # mixed model (a BoundaryBlock) runs on the fixed grid, and says so
        sim = simulate(spec, electrode, wave, t_eval, Cdl_F, replace(numerics, grid="fixed"),
                       boundary, charge, out_legs=out_legs, series=series,
                       resistance=resistance, R_p_ohm=R_p_ohm, equilibrium=equilibrium,
                       sens_keys=sens_keys, sens_block=sens_block,
                       _metric_scheme=_metric_scheme, _integrator=_integrator,
                       _kirchhoff=_kirchhoff)  # fmt: skip
        sim.metadata["grid"] = {
            "policy": "fixed",
            "note": "adaptive grid not applied beside a boundary block",
        }
        return sim
    if adaptive and spec.species and _metric_scheme == "box1Y":
        # a first run on the fixed grid, then this run on the patched grid it plans
        # (grid.py); everything but the grid as asked, the first run without sensitivities
        # or charges (only its profiles are read)
        first = simulate(spec, electrode, wave, t_eval, Cdl_F,
                         replace(numerics, grid_plan=grid_mod.FIRST_RUN), boundary, False,
                         out_legs=out_legs, series=series, resistance=resistance,
                         R_p_ohm=R_p_ohm, equilibrium=equilibrium,
                         _integrator=_integrator, _kirchhoff=_kirchhoff)  # fmt: skip
        plan = grid_mod.plan(first, numerics, grid_mod.jump_times(wave), spec)
        sim = simulate(spec, electrode, wave, t_eval, Cdl_F,
                       replace(numerics, grid_plan=plan), boundary, charge,
                       out_legs=out_legs, series=series, resistance=resistance,
                       R_p_ohm=R_p_ohm, equilibrium=equilibrium, sens_keys=sens_keys,
                       sens_block=sens_block, _integrator=_integrator,
                       _kirchhoff=_kirchhoff)  # fmt: skip
        sim.metadata["grid"] = {"policy": "adaptive", "plan": "from a first run",
                                **plan.record()}  # fmt: skip
        return sim
    requested = _integrator
    _integrator = resolve_integrator(
        _integrator,
        classify=lambda: _model_class(
            spec, electrode, wave, t_eval, Cdl_F, numerics, boundary, charge,
            out_legs=out_legs, series=series, resistance=resistance, R_p_ohm=R_p_ohm,
            equilibrium=equilibrium, _metric_scheme=_metric_scheme, _kirchhoff=_kirchhoff,
        ),
        sensitivities=sens_keys is not None,
    )  # fmt: skip
    sim = _simulate_resolved(spec, electrode, wave, t_eval, Cdl_F, numerics, boundary, charge,
                             out_legs=out_legs, series=series, resistance=resistance,
                             R_p_ohm=R_p_ohm, equilibrium=equilibrium, sens_keys=sens_keys,
                             sens_block=sens_block, _metric_scheme=_metric_scheme,
                             _integrator=_integrator, _kirchhoff=_kirchhoff)  # fmt: skip
    if (hasattr(getattr(numerics, "grid_plan", None), "dphi_face") and sim.x.size
            and _metric_scheme == "box1Y"):  # box1 (tests) ignores a plan: fixed grid  # fmt: skip
        sim.grid_plan = numerics.grid_plan  # the patched grid this run used
        sim.metadata["grid"] = {"policy": "adaptive", "plan": "given",
                                **numerics.grid_plan.record()}  # fmt: skip
    sim.metadata.setdefault("integrator", {})["requested"] = requested
    log = _RUN_LOG.get()
    if log is not None:
        log.append(dict(sim.metadata["integrator"]))
    return sim


@contextmanager
def auto_pinned(name: str | None) -> Iterator[None]:
    """Within the block, "auto" resolves to `name` in every model class (None: the table).

    For fits (fit.FIT_INTEGRATOR): a fit that takes sensitivities runs its plain
    runs on MassMatrixRadau too, so its residual and its Jacobian come from one integrator.
    A run with sensitivities still never resolves to BDF."""
    if name is not None and (name not in INTEGRATORS or name == "auto"):
        raise ValueError(f"auto_pinned takes one of {', '.join(INTEGRATORS[1:])} or None")
    token = _AUTO_PIN.set(name)
    try:
        yield
    finally:
        _AUTO_PIN.reset(token)


@contextmanager
def run_log() -> Iterator[list[dict]]:
    """A list that collects metadata["integrator"] of every simulate run in the block (the
    integrator that ran and its counts: the fit weighs a plain run's work by it)."""
    log: list[dict] = []
    token = _RUN_LOG.set(log)
    try:
        yield log
    finally:
        _RUN_LOG.reset(token)


def resolve_integrator(name: str, classify=None, sensitivities: bool = False) -> str:
    """The integrator a run asked for as `name` (INTEGRATORS) runs on: any name but "auto"
    itself; an unknown name is refused. "auto" → AUTO_INTEGRATOR of the run's model class,
    or a fit's pin (auto_pinned) in every class. A table that is the same in every
    class needs no class.
    Per class, `classify()` gives the class as MassMatrixRadau builds the run
    (_model_class), never as the candidate would: BDF turns the Nernst rows and the
    algebraic E_eff row off, so a class judged on its build would be a BV stand-in, not
    class (a). A run with `sensitivities` never resolves to BDF (it answers none)."""
    if name not in INTEGRATORS:
        raise ValueError(f"_integrator must be one of {', '.join(INTEGRATORS)}")
    if name != "auto":
        return name
    resolved = set(AUTO_INTEGRATOR.values())
    pin = _AUTO_PIN.get()
    if pin is not None:  # a fit's pin (auto_pinned): the same in every class
        chosen = pin
    elif len(resolved) == 1:
        chosen = resolved.pop()
    elif classify is None:  # a per-class choice needs the class first
        raise NotImplementedError("AUTO_INTEGRATOR differs per class: resolve after the "
                                  "model's class is known")  # fmt: skip
    else:
        chosen = AUTO_INTEGRATOR[classify()]
    return "MassMatrixRadau" if sensitivities and chosen == "BDF" else chosen


def _model_class(spec, electrode, wave, t_eval, Cdl_F, numerics, boundary, charge, **kw) -> str:
    """The run's model class ("a", "b", "c") as MassMatrixRadau builds it:
    _simulate_once's own rows, built and not integrated. `kw` are
    _simulate_resolved's keywords; the sensitivities are left out (they add no row)."""
    equilibrium = kw.pop("equilibrium")
    if equilibrium is None:  # _simulate_resolved's default
        chosen = getattr(numerics, "equilibrium", "lumped")
        equilibrium = "algebraic" if chosen == "algebraic" else "kinetic"
    kw.update(equilibrium=equilibrium, sens_keys=None, sens_block=None,
              _integrator="MassMatrixRadau", _info={}, _class_only=True)  # fmt: skip
    return _simulate_once(spec, electrode, wave, t_eval, Cdl_F, numerics, boundary, charge,
                          **kw)  # fmt: skip


def _simulate_resolved(
    spec,
    electrode,
    wave,
    t_eval,
    Cdl_F,
    numerics,
    boundary,
    charge,
    *,
    out_legs,
    series,
    resistance,
    R_p_ohm,
    equilibrium,
    sens_keys,
    sens_block,
    _metric_scheme,
    _integrator,
    _kirchhoff,
) -> SimResult:
    """simulate's body with `_integrator` already resolved (never "auto")."""
    if equilibrium is None:
        chosen = getattr(numerics, "equilibrium", "lumped")
        equilibrium = "algebraic" if chosen == "algebraic" else "kinetic"
    kw = dict(out_legs=out_legs, series=series, resistance=resistance, R_p_ohm=R_p_ohm,
              equilibrium=equilibrium, sens_keys=sens_keys, sens_block=sens_block,
              _metric_scheme=_metric_scheme, _integrator=_integrator)  # fmt: skip
    args = (spec, electrode, wave, t_eval, Cdl_F, numerics, boundary, charge)
    info: dict = {}
    try:
        return _simulate_once(*args, **kw, _kirchhoff=_kirchhoff, _info=info)
    except (RuntimeError, ArithmeticError) as err:
        if not (info.get("row_default") and _numerical_failure(err)):
            raise
        try:
            sim = _simulate_once(*args, **kw, _kirchhoff="root")
        except (RuntimeError, ArithmeticError) as root_err:
            if _numerical_failure(root_err):
                raise err from None
            raise
        sim.metadata["kirchhoff_fallback"] = str(err)
        return sim


def _numerical_failure(err: BaseException) -> bool:
    """A refusal or solver failure of the C = 0 path (the fallback's trigger): an
    error the core raised and marked (_c0_own), never one judged by its type or message: a
    block's own error, a KirchhoffRootError or a RuntimeError naming "refused class"
    included, is the caller's and propagates."""
    return getattr(err, "_c0_path", False) is True


def _simulate_once(
    spec: MechanismSpec,
    electrode: Electrode,
    wave: Waveform | Programme,
    t_eval: np.ndarray | None = None,
    Cdl_F: float = 0.0,
    numerics: Numerics = Numerics(),
    boundary: BoundaryBlock | None = None,
    charge: bool = False,
    *,
    out_legs: np.ndarray | None = None,
    series: SeriesElement | None = None,
    resistance: SeriesResistance | None = None,
    R_p_ohm: float = math.inf,
    equilibrium: str = "kinetic",
    sens_keys: tuple[str, ...] | None = None,
    sens_block: object | None = None,
    _metric_scheme: str = "box1Y",
    _integrator: str = "MassMatrixRadau",
    _kirchhoff: str = "auto",
    _info: dict | None = None,
    _class_only: bool = False,
) -> SimResult | str:
    """simulate's run on one Kirchhoff path (`_info` receives "row_default": True when the
    default put E_eff on the algebraic row of a current function); `_integrator`
    resolved (resolve_integrator: "auto" is resolved before). `_class_only`: build
    the rows, then return the model class ("a", "b", "c") without integrating."""
    f_rt = spec.f  # F/RT (1/V) at the run's temperature
    _integrator = resolve_integrator(_integrator)
    if _kirchhoff not in ("auto", "algebraic", "root"):
        raise ValueError("_kirchhoff must be 'auto', 'algebraic' or 'root'")
    if KIRCHHOFF_ROW not in ("algebraic", "root"):
        raise ValueError(f"KIRCHHOFF_ROW must be 'algebraic' or 'root', got {KIRCHHOFF_ROW!r}")
    if equilibrium not in EQUILIBRIUM_FORMS:
        raise ValueError(f"equilibrium must be one of {', '.join(EQUILIBRIUM_FORMS)}")
    validate_native(spec, electrode, wave)
    prog = as_programme(wave)
    numerics.validate()
    if not (np.isfinite(Cdl_F) and Cdl_F >= 0):
        raise ValueError("C_dl must be finite and ≥ 0")
    law = resistance
    if law is not None:
        if spec.Ru_ohm > 0:
            raise ValueError("an R_u law replaces spec.Ru_ohm: give one or the other")
        r_lo, r_hi = float(law.r_min), float(law.r_max)
        if not (math.isfinite(r_lo) and math.isfinite(r_hi) and 0 < r_lo <= r_hi):
            raise ValueError(f"an R_u law needs 0 < R_min ≤ R_max < inf, got {r_lo}, {r_hi}")
        if law.reads is not None and boundary is None:
            raise ValueError(f"the R_u law reads the block content {law.reads!r}: give a block")
    R_p_ohm = float(R_p_ohm)
    if not R_p_ohm > 0:  # NaN too
        raise ValueError(f"R_p must be > 0 (inf: none), got {R_p_ohm}")
    g_p = 0.0 if math.isinf(R_p_ohm) else 1.0 / R_p_ohm  # S
    if isinstance(law, ConstantResistance):  # the constant path, as spec.Ru_ohm
        r_u, law = law.R, None
    else:
        r_u = float(spec.Ru_ohm)
    ohmic = r_u > 0 or law is not None
    # R_u's upper bound: the bracket, the hair constant after a jump
    r_max = law.r_max if law is not None else r_u
    nb = 0  # states of the series element
    if series is not None:
        if not ohmic:
            raise ValueError("a series element sits behind R_u: give R_u > 0")
        if Cdl_F > 0:
            raise ValueError("a series element's capacitance replaces C_dl: give one "
                             "or the other")  # fmt: skip
        # the root form (C = 0) never meets a ladder, which lumps C_∞ > 0: its branches always
        # sit on the ODE row (the arrow through ie in the Jacobian)
        if not (math.isfinite(series.capacitance()) and series.capacitance() > 0):
            raise ValueError("a series element needs a finite capacitance > 0 on the row")
        nb = int(series.size)
    names = [s.name for s in spec.species]
    index = {name: i for i, name in enumerate(names)}
    ns = len(names)
    D = np.array([s.D_cm2_s for s in spec.species], float) * CM2_S_TO_M2_S
    c_bulk = np.array([s.c_mM for s in spec.species], float)  # mM = mol/m³
    # The volume chemistry comes from the compiled reaction network: its
    # K_lin is 1.x's chemistry matrix to the bit, and the bulk starts with every
    # reversible step at equilibrium, totals kept (unchanged if at_pH did it).
    compiled = compile_network(*from_mechanism(spec), check_cycles=False) if ns else None
    if compiled is not None:
        c_bulk = compiled.equilibrium_bulk(c_bulk)
        if ohmic and spec.transfers:
            c_bulk = _at_rest(spec, compiled, c_bulk, prog.E_start)
    # the steps marked fast as equilibrium rows (equilibrium="algebraic"); the bulk
    # above has them at equilibrium already, the rest of the chemistry runs on its rates,
    # and the mesh is the one of the slow steps alone (no reaction layer to resolve)
    eq, kinetic, mesh_spec = None, compiled, spec
    fast = [f"C{i}" for i, c in enumerate(spec.chemistry, 1) if c.fast]
    if equilibrium == "algebraic" and fast and ns:
        eq = equilibrium_rows(compiled, fast, c_ref=float(np.max(c_bulk)))
        net, values = from_mechanism(spec)
        kinetic = compile_network(without(net, fast), values, check_cycles=False)
        mesh_spec = replace(spec, chemistry=tuple(c for c in spec.chemistry if not c.fast))
    n_f = len(eq.labels) if eq is not None else 0
    # second-order equilibria as rows; their ∂g/∂c is filled per call (below)
    nl_eq = eq is not None and not eq.linear
    if nl_eq and (flat := eq.degenerate(c_bulk)):
        raise ValueError(f"{', '.join(flat)}: a second-order equilibrium whose constraint is "
                         "degenerate in the bulk (both sides vanish to second order, e.g. "
                         "2 B ⇌ P + Q from an empty bulk) cannot be held as algebraic rows; "
                         "leave it kinetic")  # fmt: skip
    if nl_eq and boundary is not None:
        raise ValueError("a second-order equilibrium as algebraic rows beside a surface block "
                         "is not modelled; leave the step kinetic")  # fmt: skip
    if eq is not None:
        # a transfer between two forms of one fast group: its ratio fixed twice at node 0
        # (by E and by K), as lumping refuses it ("forms of one fast equilibrium")
        group = _fast_groups(eq, ns)
        inside = [f"ET{j}" for j, t in enumerate(spec.transfers, 1)
                  if group[index[t.ox]] == group[index[t.red]]]  # fmt: skip
        if inside:
            raise ValueError(f"{', '.join(inside)}: a transfer between two forms of one fast "
                             "equilibrium (equilibrium rows) is not modelled")  # fmt: skip
    area = electrode.area_m2  # A₀ by geometry; blocks and the metric are per unit A₀
    r0 = electrode.radius_um * UM_TO_M if electrode.geometry != "planar" else None
    segs = [tuple(leg) for leg in prog.legs]
    t_out = _output_times(prog, segs, t_eval)
    masks = _leg_masks(segs, t_out, out_legs)
    if ns:
        n_max = max((tr.n for tr in spec.transfers), default=1)
        t_first = (step_first_time(prog, segs, t_out, n_max, f=f_rt)
                   if _metric_scheme == "box1Y" else None)  # fmt: skip
        # nodes and weights from the one grid interface (grid.build), fixed or a plan
        mesh = grid_mod.build(mesh_spec, electrode, segs[-1][1], numerics, t_first,
                              _metric_scheme, r0)  # fmt: skip
        x = mesh.x
        # a network with a step of order > 1 has no constant chemistry matrix; its
        # whole volume source then enters the Jacobian on the compiled local pattern, its
        # values filled per call (border entries below), and the operator is diffusion alone
        k_lin = kinetic.K_lin if kinetic.K_lin is not None else np.zeros((ns, ns))
        linear, vol, gf = _linear_operator(x, D, k_lin, _metric_scheme, electrode.geometry, r0,
                                           weights=(mesh.vol, mesh.gf))  # fmt: skip
    else:  # no solution: no mesh, the border alone
        x, vol, gf, linear = np.zeros(0), np.ones(1), np.zeros(0), sparse.csr_matrix((0, 0))
    n_x = len(x)
    n_c = n_x * ns
    # The right-hand side is evaluated in flux form, not as linear @ y (which stays for the
    # Jacobian): differences of concentrations first, then the scale; each chemical step's
    # net rate once, then its stoichiometry. linear @ y sums products of order D/h² ≈ 2.5e12
    # s⁻¹ (reaction layer at k = 1e9 s⁻¹) that cancel: it read 2.4e-4 mol m⁻³ s⁻¹ on a
    # uniform bulk whose exact value is 0, and Radau shrank its steps to chase that noise
    # (square scheme at pH = pKa: hours; 20 s in flux form, E_1/2 as Soft Potato's).
    # Soft Potato evaluates its equations the same way.
    conductance = D[None, :] * gf[:, None]  # (n_x - 1, n_s), m/s
    chemistry = kinetic.volume_source if kinetic is not None else None
    volume_rx = kinetic is not None and len(kinetic.kf) > 0
    # nonlinear volume chemistry (a step of order > 1):
    # same flux-form source in the RHS, exact Jacobian values per call
    nl_chem = volume_rx and kinetic.K_lin is None

    def transport(c):
        """Diffusion and chemistry on the interleaved c; node 0 without its boundary flux,
        the last node held (zero)."""
        c = c.reshape(n_x, ns)
        dc = np.zeros_like(c)
        face = conductance * (c[1:] - c[:-1])  # into node j from node j + 1, mol m⁻² s⁻¹
        dc[0] = face[0] / vol[0]
        dc[1:-1] = (face[1:] - face[:-1]) / vol[1:-1, None]
        if volume_rx:
            dc[:-1] += chemistry(c[:-1])
        else:
            # no volume reaction: its source is +0 (the call was ~6 % of an SWV's
            # wall time); adding the scalar keeps the bits, a -0 included
            dc[:-1] += 0.0
        return dc.ravel()

    # The Kirchhoff row: C_dl·dE_eff/dt = (E - E_eff)/R_u - i_F, E_eff an
    # absolute state. C_dl > 0: an ODE row, no floor ("ode"). C_dl = 0: state-space form,
    # E_eff the bracketed root of (E - E_eff)/R_u = i_F at every evaluation ("root").
    # with a series element its capacitance (a CPE's C_∞) is the row's C
    c_row = series.capacitance() if series is not None else Cdl_F
    ode = ohmic and c_row > 0
    root = ohmic and not ode
    eta_max = _marcus_eta_max(spec, prog, ohmic)
    # One boundary loop: the transfers as a size-0 block, then the caller's block.
    user = boundary  # the caller's block (None: none); `boundary` below is the core's one
    if user is not None:
        a_u = np.asarray(user.algebraic)
        if a_u.shape != (user.size,) or not np.all(np.isin(a_u, (0, 1, 2))):
            raise ValueError("a block's algebraic holds one index per state: 0, 1 or 2")
    has_alg_user = user is not None and bool(np.any(np.asarray(user.algebraic)))
    # the k0-None transfers go to the node-0 Nernst block where E_eff is prescribed
    # (no R_u) or on a row (C_dl > 0, or the algebraic E_eff row at C = 0); on the root
    # path (BDF, an R_u law reading E_eff, _kirchhoff="root" or KIRCHHOFF_ROW "root" with
    # no algebraic block rows) they stay BV at reversible_k0
    row_ok = (
        _kirchhoff != "root"
        and not (law is not None and law.reads_e_eff)
        and (KIRCHHOFF_ROW == "algebraic" or _kirchhoff == "algebraic" or has_alg_user)
    )
    # a staircase without R_u runs on the rows too: the exact-hold propagator
    # eliminates the multipliers on each hold (_solve_affine's `alg`); on Radau the rows
    # took an SWV of 242 legs from 4.0 to 38.9 s. With equilibrium rows the run is on the
    # integrator anyway (nernst_only below).
    # Beside equilibrium rows without exact electron weights (the rate form) a Nernst row
    # is refused below; a staircase there keeps the BV stand-in
    stairs = (not ohmic and len(segs) > 1 and not has_alg_user
              and all(sg[3] == 0.0 for sg in segs))  # fmt: skip
    keep_bv = stairs and eq is not None and _equilibrium_weights(spec, index, eq) is None
    routed, implied = [], []
    # beside second-order equilibrium rows the node-0 projection has no closed form
    # (_nernst_equilibrium is linear in c): k0-None transfers stay BV at reversible_k0
    if NERNST_ROWS and _integrator != "BDF" and (not root or row_ok) and not keep_bv and not nl_eq:
        if eq is None:
            routed = _nernst_route(spec, index)
        else:
            routed, implied = _equilibrium_route(spec, index, eq)
    if root and (len(routed) > 1 or (routed and has_alg_user)):
        # at C = 0 behind R_u every Nernst row pins the one E_eff: two such rows leave
        # (r, E_eff) of rank 1 in the E_eff column, the index-1 row would have to change
        # with the potential (EE at the vertex: singular), so several stay BV
        routed, implied = [], []
    transfer_k0 = reversible_k0(spec, electrode)
    nernst = None
    if routed:
        trs = [spec.transfers[j] for j in routed]
        nernst = NernstBlock([(index[t.ox], index[t.red], t.E0, t.n) for t in trs],
                             labels=[f"ET{j + 1}" for j in routed], f=f_rt)  # fmt: skip
        boundary = NodeZeroBlock(user, nernst)
    bv_transfers = tuple(t for j, t in enumerate(spec.transfers)
                         if j not in routed and j not in implied)  # fmt: skip
    transfer = TransferBlock(bv_transfers, index, eta_max, transfer_k0, f=f_rt,
                             labels=[f"ET{j + 1}" for j, t in enumerate(spec.transfers)
                                     if j not in routed and j not in implied])  # fmt: skip
    blocks = [transfer] + ([boundary] if boundary is not None else [])
    # with equilibrium rows the flux form reads the transfers through electron
    # weights on every species that the fast steps conserve (Nᵀ_f w = 0), so the node-0
    # multipliers ρ, index 2 and never sampled, drop out of the current (module comment
    # "Equilibrium rows"); None: no exact such weights (the rate form, or refused)
    w_all = _equilibrium_weights(spec, index, eq) if eq is not None else None
    if eq is not None and w_all is None and nernst is not None:
        raise ValueError("a transfer at Nernst (k0 None) joins forms that fast steps keep "
                         "at equilibrium, or the transfers' electron counts do not close "
                         "over the fast steps: its Nernst row and the equilibrium rows "
                         "would fix one ratio twice; give the transfer a k0")  # fmt: skip
    m = boundary.size if boundary is not None else 0
    m_user = user.size if user is not None else 0
    # declared index per block state (with E_eff prescribed)
    declared = np.asarray(boundary.algebraic, int) if m else np.zeros(0, int)
    has_alg = bool(np.any(declared))
    if _kirchhoff == "algebraic" and not root:
        raise ValueError("_kirchhoff='algebraic' is for C = 0 behind R_u only")
    if _kirchhoff == "root" and root and has_alg_user:
        raise ValueError("_kirchhoff='root' needs a current function: a block with algebraic "
                         "rows runs on the algebraic E_eff row")  # fmt: skip
    # the algebraic E_eff row: where a block has algebraic rows (no current
    # function exists, so no root), on request, and by default (KIRCHHOFF_ROW) where
    # the root is not the only path: an R_u law that reads E_eff keeps the root's
    # uniqueness check, scipy's BDF has no singular M
    by_default = (
        _kirchhoff == "auto"
        and KIRCHHOFF_ROW == "algebraic"
        and not (law is not None and law.reads_e_eff)
        and _integrator != "BDF"
    )
    alg_row = root and (has_alg or _kirchhoff == "algebraic" or by_default)
    if _info is not None and alg_row and by_default and not has_alg_user:
        # the Nernst rows too: a failed default row run reruns on the root, where the
        # k0-None transfers are BV at reversible_k0 again
        _info["row_default"] = True
    root = root and not alg_row
    # the row's pointwise contract check: current functions only (with algebraic
    # block rows the relevant slope is a Schur complement, judged by Radau's Newton)
    slope_check = alg_row and not has_alg
    # the sweep-leg step cap of a row run without the caller's algebraic rows: a current
    # function, or the Nernst rows that replaced the BV stand-in there (it keeps its
    # step policy)
    row_capped = alg_row and not has_alg_user
    if alg_row and law is not None and law.reads_e_eff:
        # the root proves its root unique or refuses; Radau's Newton on the row follows
        # one branch silently and has no uniqueness check of its own: refused
        raise ValueError("an R_u law that reads E_eff is not run on the algebraic E_eff row "
                         "(C = 0 with algebraic block rows, or _kirchhoff='algebraic'): its "
                         "uniqueness check is the root's; give C_dl > 0")  # fmt: skip
    # E_eff is read from a state of y: ξ = E_eff − E0 of the leg on the ODE row, the drop
    # u = E − E_eff on the algebraic row (KIRCHHOFF_ROW's comment)
    erow = ode or alg_row
    c_div = c_row if ode else 1.0  # the row's divisor: C on the ODE row, 1 on the algebraic
    ie = n_c  # index of E_eff (if erow)
    iz = n_c + (1 if erow else 0)  # first block state
    iw = iz + m  # first series state (v_1 … v_nb), if any (after z)
    iq = iw + nb  # first charge state (q_F, q_B, then q_S with a series element), if any
    n_y = iq + ((2 + (1 if nb else 0) + (1 if g_p else 0)) if charge else 0)
    iqs = iq + 2  # q_S = ∫ i_ser dt, with charge and a series element
    iqp = iqs + (1 if nb else 0)  # q_p = ∫ i_p dt, with charge and R_p
    # the equilibrium rows' multipliers ρ last, node-major, every node but the held
    # bulk one (n_x - 1 nodes × n_f steps)
    irho = n_y
    n_rho = (n_x - 1) * n_f
    n_y += n_rho
    w_idx = np.arange(iw, iq)
    spans = [(iz, iz)] + ([(iz, iw)] if boundary is not None else [])
    terms = [BoundaryTerms(b.pattern, b.size) for b in blocks]
    chans = [b.pattern.species for b in blocks]

    # Concentration scale (tolerances). A block can carry the electroactive material when
    # the bulk is empty (a stripped layer, mixed.py): it then supplies the scale, which
    # would otherwise be 0 and leave the states with no absolute tolerance.
    c_scale = float(c_bulk.max()) if ns else 0.0
    i_scale = 0.0
    t_scale = _time_scale(segs, f_rt)
    if ns:
        n_max = max((t.n for t in spec.transfers), default=1)
        # the fastest sweep; a programme that only holds (CA, a staircase) crosses RT/F in
        # its shortest leg. Only the sign of i_scale is read below (1.x's CA read the
        # Waveform's unused scan rate here)
        v = max(abs(s[3]) for s in segs) or 1.0 / (f_rt * t_scale)
        i_scale = n_max * FARADAY * area * c_scale * math.sqrt(D.max() * n_max * f_rt * v)
    for b in blocks:
        c_blk, i_blk = b.scales(area, t_scale, float(D.min()) if ns else None)
        c_scale, i_scale = max(c_scale, c_blk), max(i_scale, i_blk)
    # the fastest sweep, or one RT/F over the shortest leg (a programme that only holds)
    sweep_rate = max(abs(sg[3]) for sg in segs) or 1.0 / (f_rt * t_scale)
    if nb:  # a series element carries current too (a CPE behind R_u on a blank)
        i_scale = max(i_scale, series.scale(sweep_rate))
    if g_p:  # R_p carries E_eff/R_p: at most the largest |E| of the programme over R_p
        e_far = max(max(abs(e0), abs(e0 + sl * (t1 - t0))) for t0, t1, e0, sl in segs)
        i_scale = max(i_scale, g_p * max(e_far, 1.0 / f_rt))
    if ohmic and not i_scale > 0:
        # Behind R_u the core needs a current scale (block contract): no row divides by it
        # (ξ and u both take atol rtol·RT/F), but a row on u/R_u at atol rtol·R_u·i_scale
        # makes Radau's Newton matrix singular at 0, so the refusal stays
        raise ValueError(
            "behind R_u the core needs a current scale: no dissolved species is in the bulk "
            "and no block's scales(area, t_scale, D_min) gives a current (BlockBase "
            "returns (0, 0)); give the block a scales() method"
        )

    def flux_sum():
        """Σ over blocks of their flux scattered on the species (mol m⁻² s⁻¹)."""
        flux = np.zeros(ns)
        for ch, tm in zip(chans, terms):
            if len(ch):
                flux += np.bincount(ch, tm.flux, minlength=ns)
        return flux

    def user_current():
        """The caller's block's current at the last evaluation, A m⁻² (q_B's integrand)."""
        return terms[-1].current if nernst is None else boundary.user_current

    def evaluate_all(t, E_eff, y, jac):
        """Every block at (t, E_eff, c(0), z) into its preallocated terms."""
        c0 = y[:ns]
        for b, tm, (a, e) in zip(blocks, terms, spans):
            b.evaluate(t, E_eff, c0, y[a:e], tm, jac)

    roots = {"x": None, "evals": 0, "solves": 0}  # warm start and counts (C_dl = 0)
    check = {}  # uniqueness proof's tier counts, sampled evaluations (R_u law reading E_eff)
    reads = law is not None and law.reads is not None

    def theta_of(y):
        """θ, the block content the R_u law reads (NaN when it reads none)."""
        return float(boundary.content(y[iz:iw])[law.reads]) if reads else math.nan

    def theta_gradient(y):
        """∂θ/∂z (m,) by central differences of content at every Jacobian. Not cached when
        it looks linear: probes cannot prove it (a deviation layer's intermediate species
        vanishes at both extremes, so near and far probes all read linear and its E_ref
        column was lost), and the frozen interface
        declares no linearity."""
        return _content_gradient(boundary, law.reads, y[iz:iw])

    def law_at(y, x):
        """(R, ∂R/∂θ, ∂R/∂E_eff) of the R_u law at the state y and E_eff = x."""
        if law is None:
            return r_u, 0.0, 0.0
        return law.resistance(theta_of(y), x)

    def total_at(t, y):
        """The current from E_eff into the cell's parallel branches, i(x) and ∂i/∂x (A,
        A/V): every block and transfer, and R_p's g_p·x."""
        c0 = y[:ns]
        zs = [y[a:e] for a, e in spans]

        def total(x):
            i = di = 0.0
            for b, z in zip(blocks, zs):
                ib, dib = b.current(t, x, c0, z)
                i, di = i + ib, di + dib
            if g_p:
                return area * i + g_p * x, area * di + g_p
            return area * i, area * di

        return total

    def rising_at(t, e_app, x, y):
        """1 if the Kirchhoff residual rises at the accepted state (t, y), E_eff = x
        (-h' ≤ 0: several equilibria met at C_dl > 0), else 0."""
        _, di = total_at(t, y)(x)
        r, _, r_x = law_at(y, x)
        return int(1.0 / r + (e_app - x) * r_x / (r * r) + di <= 0.0)

    def physical(y):
        """True when node 0's concentrations are all ≥ 0 (the state is physical as it is)."""
        return ns == 0 or float(np.min(y[:ns])) >= 0.0

    def clipped(y):
        """y with node 0's concentrations clipped at 0, where the slope check judges it: the
        block contract ∂i_F/∂E_eff ≥ 0 holds on physical states only, and a round-off
        below zero (−8.9e-12 mM on the gallery's 08b_film_loss model at 100 Ω, where it made
        ∂i_F/∂E_eff = −7.7/R_u) is not a contract breach; skipping the check there instead
        followed a real loss of index 1 met beside a spectator at −1e-12. The nearest
        physical state, not a tolerance: no scale to justify."""
        if physical(y):
            return y
        y = y.copy()
        y[:ns] = np.maximum(y[:ns], 0.0)
        return y

    def row_slope_error(t, e_app, x):
        """KirchhoffSlopeError for the algebraic row of a current-function run whose
        Kirchhoff residual does not fall at an accepted state (the row
        follows one branch by continuation; where 1/R + ∂i/∂E_eff ≤ 0 it is on the unstable
        middle branch or past a fold, which the root refuses and the row must too)."""
        err = _c0_own(KirchhoffSlopeError(
            f"at t = {t:.6g} s: the algebraic E_eff row at E = {e_app:.6g} V, E_eff = "
            f"{x:.6g} V met ∂i_F/∂E_eff ≤ −1/R_u at an accepted state (negative differential "
            "conductance steeper than −1/R_u on a physical state, outside the block contract "
            "∂i_F/∂E_eff ≥ 0): refused at C_dl = 0 rather than one branch followed; give "
            f"C_dl > 0"
            f"{ALG_ROW_FAILURE_HINT}",
            e_app,
        ))  # fmt: skip
        err.t = t
        return err

    def e_eff(t, e_app, y, e0, strict=True):
        """E_eff at (t, y): the applied E without R_u, the state plus the leg's E0 with
        C_dl > 0, E less the drop on the algebraic row, else the Kirchhoff root
        (warm-started from the previous one)."""
        if alg_row:
            return e_app - y[ie]
        if erow:
            return e0 + y[ie]
        if not ohmic:
            return e_app
        return root_at(t, e_app, y, strict)

    def root_at(t, e_app, y, strict=True):
        """The Kirchhoff root at (t, y), warm-started, counted. `strict` (an
        accepted state, not a trial one of the integrator's Newton): a slope of h that
        changed sign during the solve is refused (KirchhoffSlopeError)."""
        total = total_at(t, y)
        seen = {}
        try:
            if law is None:
                x, n = kirchhoff_root(total, e_app, r_u, roots["x"], stats=seen)
            elif law.reads_e_eff:
                x, n = kirchhoff_root(total, e_app, r_max, roots["x"], law=law,
                                      theta=theta_of(y), stats=check)  # fmt: skip
            else:  # R(θ) fixed for this evaluation: h decreasing on contract laws
                x, n = kirchhoff_root(total, e_app, law_at(y, e_app)[0], roots["x"],
                                      stats=seen)  # fmt: skip
            if strict and seen.get("falling"):
                err = _c0_own(KirchhoffSlopeError(
                    f"the root of (E - E_eff)/R_u = i_F at E = {e_app:.6g} V "
                    f"met ∂i_F/∂E_eff ≤ −1/R_u ({seen['falling']} of {n} evaluations): the "
                    "ohmic drop may have several roots (negative differential conductance "
                    "steeper than −1/R_u, outside the block contract ∂i_F/∂E_eff ≥ 0); "
                    "refused at C_dl = 0 rather than one picked; give C_dl > 0",
                    e_app,
                ))  # fmt: skip
                raise err  # its time added below
        except (KirchhoffMultipleRootsError, KirchhoffSlopeError) as err:
            if not _numerical_failure(err):
                raise  # a block's own error (from its current()): left as it is
            err.t = t
            err.args = (f"at t = {t:.6g} s: {err.args[0]}",)
            raise
        except KirchhoffRootError as err:
            if not _numerical_failure(err):
                raise
            # read on an accepted state (the Jacobian, the outputs, a leg's seed): name the
            # class; inside rhs the step is rejected and the message dropped
            err.args = (f"at t = {t:.6g} s: {err.args[0]}{ROOT_FAILURE_HINT}",)
            raise
        roots["x"] = x
        roots["evals"] += n
        roots["solves"] += 1
        return x

    def rhs(t, y, e0, t0, slope):
        """dy/dt: transport on c, boundary fluxes at node 0, then E_eff, z and q."""
        e_app = e0 + slope * (t - t0)
        try:
            x = e_eff(t, e_app, y, e0, strict=False)  # a trial state of Radau's Newton
        except KirchhoffRootError as err:
            if not _numerical_failure(err):
                # a block's own error: raised, not turned into a
                # rejected step and then a marked solver failure that hides it
                raise
            # Radau's Newton iterates may visit states no physical run reaches (a
            # concentration below 0 where a far-from-equilibrium spectator is drained in
            # ~1e-20 s): there ∂i_F/∂E_eff < 0 can hold and |i_F| reach 1e14 A, with no
            # root within the window. A huge dy/dt (KIRCHHOFF_REJECT) makes scipy's
            # Radau reject the step (its Newton does not converge, its error estimate
            # exceeds 1); the error itself is raised wherever an accepted state is read
            # (the Jacobian, the outputs). Several roots (an R_u law) are kept, so that
            # a leg that fails on them reports the refusal, not a step-size failure
            if isinstance(err, KirchhoffMultipleRootsError):
                roots["refused"] = err
            return np.full(n_y, KIRCHHOFF_REJECT)
        evaluate_all(t, x, y, False)
        out = np.empty(n_y)
        if ns:
            out[:n_c] = transport(y[:n_c])
            out[:ns] += flux_sum() / vol[0]
        if n_rho:  # ±ρ into the forms of each fast step, g = w_b·c_b − w_a·c_a
            rho = y[irho:].reshape(n_x - 1, n_f)
            out[: n_c - ns] += (rho @ eq.N.T).ravel()
            out[irho:] = eq.residual(y[: n_c - ns].reshape(n_x - 1, ns)).ravel()
        i_f = area * sum(tm.current for tm in terms)
        i_ser = 0.0
        if nb:  # the branches read ξ = E_eff − E0 and their own shifted potentials
            out[iw:iq], i_ser = series.rates(y[ie], y[iw:iq])
        if erow:
            # C·dE_eff/dt on the ODE row; at C = 0 the algebraic row's residual, amperes,
            # whose drop is the state itself (no cancellation)
            u_drop = y[ie] if alg_row else e_app - x
            drop = u_drop / (r_u if law is None else law_at(y, x)[0])
            if g_p:
                out[ie] = (drop - i_f - i_ser - g_p * x) / c_div
            else:
                out[ie] = (drop - i_f - i_ser) / c_div
        if m:
            out[iz:iw] = terms[-1].dz
        if charge:
            out[iq] = i_f
            out[iq + 1] = area * user_current() if user is not None else 0.0
            if nb:
                out[iqs] = i_ser
            if g_p:
                out[iqp] = g_p * x
        return out

    # Border entries, registered once in a fixed order; jac() fills values in that order.
    entries = []
    for ch, b, (a, e) in zip(chans, blocks, spans):
        p, zi = b.pattern, np.arange(a, e)
        entries += [(ch[p.fc[0]], ch[p.fc[1]]), (ch[p.fz[0]], zi[p.fz[1]]),
                    (zi[p.zc[0]], ch[p.zc[1]]), (zi[p.zz[0]], zi[p.zz[1]])]  # fmt: skip
        if erow:
            entries += [(ch, np.full(len(ch), ie)), (np.full(len(ch), ie), ch),
                        (np.full(e - a, ie), zi), (zi, np.full(e - a, ie))]  # fmt: skip
        if charge:
            q_rows = [iq] + ([iq + 1] if b is boundary and user is not None else [])
            for r in q_rows:
                entries += [(np.full(len(ch), r), ch), (np.full(e - a, r), zi)]
    if erow:
        entries.append(([ie], [ie]))
        if charge:
            entries += [([iq], [ie])] + ([([iq + 1], [ie])] if user is not None else [])
    if nb:
        # an arrow through ie: (ie, v), (v, ie), the branches' diagonal;
        # (ie, ie) gains W = Σ w_k in the entry above; q_S's row is the current's gradient
        entries += [(np.full(nb, ie), w_idx), (w_idx, np.full(nb, ie)), (w_idx, w_idx)]
        if charge:
            entries += [([iqs], [ie]), (np.full(nb, iqs), w_idx)]
    if erow and g_p and charge:
        entries.append(([iqp], [ie]))  # q_p's row: dq_p/dt = g_p·(E0 + ξ)
    if root:
        # State-space form: E_eff = G(c(0), z), dG/dy = -(∂i_F/∂y)/(1/R_u + ∂i_F/∂E_eff), so
        # every row that reads E_eff gains the rank-one term (∂row/∂E_eff)·dG/dy.
        # Rows: node-0 species any block touches, the block states, the
        # charges; columns: the same species and the block states.
        touched = np.unique(np.concatenate([np.asarray(ch, int) for ch in chans]))
        z_idx = np.arange(iz, iw)
        k_rows = np.concatenate([touched, z_idx, np.arange(iq, irho)]).astype(int)
        k_cols = np.concatenate([touched, z_idx]).astype(int)
        entries.append((np.repeat(k_rows, len(k_cols)), np.tile(k_cols, len(k_rows))))
    if nl_chem:
        # ∂(dc_i/dt)/∂c_s of the volume chemistry at every node but the held one, on
        # the compiled pattern: registered once, node-major
        j_nl = (np.arange(n_x - 1) * ns)[:, None]
        entries.append(((j_nl + kinetic.jac_rows).ravel(), (j_nl + kinetic.jac_cols).ravel()))
    lin_full = sparse.block_diag([linear, sparse.csr_matrix((n_y - n_c, n_y - n_c))])
    if n_rho:  # the equilibrium rows' couplings are constant (first order)
        lin_full = lin_full + _equilibrium_coupling(eq, n_x, ns, irho, n_y)
    if nl_eq:
        # ∂g/∂c of second-order equilibrium rows, per node, values filled per call
        k_eq, s_eq = eq.jac_pattern
        j_eq = np.arange(n_x - 1)[:, None]
        entries.append(((irho + j_eq * n_f + k_eq).ravel(), (j_eq * ns + s_eq).ravel()))
    border = _Border(n_y, lin_full, entries)
    stage_call = [False]  # a sensitivity stage, not an accepted state (stage_jac)
    last_jac = [None]  # BDF: the last Jacobian assembled (jac below)

    def jac(t, y, e0, t0, slope):
        """Analytic Jacobian: the constant band plus node 0 and the border."""
        e_app = e0 + slope * (t - t0)
        # Radau refreshes J at accepted states only; scipy's BDF also at a predictor after a
        # failed Newton: no slope refusal there
        try:
            x = e_eff(t, e_app, y, e0, strict=_integrator != "BDF")
        except KirchhoffRootError as err:
            # scipy's BDF calls jac at (t_new, y_predict) after a Newton failure, a
            # trial state as rhs's are; a predictor with node-0 concentrations below 0 (the
            # DPV behind a sigmoid R_u law at C_dl = 0: i_F(E) of the wrong sign, no root
            # within 10 V) has no root. There the last Jacobian is returned, unchanged: the
            # Newton that follows meets rhs's KIRCHHOFF_REJECT, fails with J current, and
            # BDF halves the step, as a rejected Radau step does. A run's first J (no last
            # one) and a block's own error still raise; accepted states (the outputs) are
            # read strictly whatever the integrator. Every solve_ivp starts without one
            # (_new_solve): BDF's first J of a leg or piece is at its accepted start state.
            # Nor does the age cap's refresh, at an accepted state.
            if (_integrator != "BDF" or last_jac[0] is None or bdf.at_accepted_state()
                    or not _numerical_failure(err)):  # fmt: skip
                raise
            if isinstance(err, KirchhoffMultipleRootsError):
                roots["refused"] = err  # as rhs keeps it: a failed leg names the refusal
            return last_jac[0]
        evaluate_all(t, x, y, True)
        # the R_u law's terms: -h' gains (E - x)·R_x/R², and the
        # block's columns (E - x)·R_θ·∂θ/∂z/R², on the row (ODE) or in dG/dy (root)
        r_now, r_th, r_x = law_at(y, x)
        # E − x is the drop only on the ODE row or the root: r_x ≠ 0 is a law reading E_eff,
        # refused on the algebraic row, so there drop_x is never read as E − x
        drop_x = (e_app - x) * r_x / (r_now * r_now) if r_x else 0.0
        dz_law = None
        if r_th:
            u_drop = y[ie] if alg_row else e_app - x  # the algebraic row's state is the drop
            dz_law = u_drop * r_th / (r_now * r_now) * theta_gradient(y)
        # column ie: ∂/∂u = −∂/∂E_eff at fixed E on the algebraic row (its state is the drop
        # u = E − E_eff); ∂/∂ξ = ∂/∂E_eff on the ODE row. Negation is exact, so the ODE
        # row's values are its old bits
        sgn = -1.0 if alg_row else 1.0
        vals = []
        v0 = vol[0]
        di_dE = 0.0
        for b, tm in zip(blocks, terms):
            vals += [tm.fc / v0, tm.fz / v0, tm.zc, tm.zz]
            if erow:
                dz_row = -area * tm.dcur_dz / c_div
                if dz_law is not None and b is boundary:
                    dz_row = dz_row - dz_law / c_div
                # the first and last entries are column ie's (sgn)
                vals += [sgn * tm.dflux_dE / v0, -area * tm.dcur_dc / c_div, dz_row,
                         sgn * tm.dz_dE]  # fmt: skip
            if charge:
                # the charge rows are the currents' gradients
                vals += [area * tm.dcur_dc, area * tm.dcur_dz]
                if b is boundary and user is not None:  # q_B: the caller's block alone
                    dz_b = tm.dcur_dz if nernst is None else tm.dcur_dz * boundary.user_mask
                    vals += [area * tm.dcur_dc, area * dz_b]
            di_dE += area * tm.dcur_dE
        w_sum = 0.0
        if nb:
            dv_dx, dv_dv, di_dv = series.jacobian()
            w_sum = -float(np.sum(di_dv))  # ∂i_ser/∂ξ (the current reads ξ − v only)
        if slope_check and _integrator != "BDF" and not stage_call[0]:
            # Radau refreshes J at accepted states only (the root's strict reading, above);
            # off a physical state, the slope at the clipped one, from current() (no terms
            # touched: the rows below still read the ones at y)
            if (1.0 / r_now + drop_x + di_dE + g_p <= 0.0 if physical(y)
                    else rising_at(t, e_app, x, clipped(y))):  # fmt: skip
                raise row_slope_error(t, e_app, x)
        if erow:  # column ie throughout (sgn)
            if law is None and not g_p:
                vals.append([sgn * -(1 / r_u + di_dE + w_sum) / c_div])
            else:
                vals.append([sgn * -(1 / r_now + drop_x + di_dE + w_sum + g_p) / c_div])
            if charge:
                vals.append([sgn * di_dE])
                if user is not None:  # the Nernst rows have ∂i/∂E_eff = 0
                    vals.append([sgn * area * terms[-1].dcur_dE])
        if nb:
            vals += [-di_dv / c_row, dv_dx, dv_dv]
            if charge:
                vals += [[w_sum], di_dv]
        if erow and g_p and charge:
            vals.append([sgn * g_p])
        if root:
            row_E = np.zeros(n_y)  # ∂(row)/∂E_eff at fixed y
            grad = np.zeros(n_y)  # ∂i_F/∂y at fixed E_eff, A per unit of y
            for ch, tm, (a, e) in zip(chans, terms, spans):
                if len(ch):
                    row_E[:ns] += np.bincount(ch, tm.dflux_dE, minlength=ns) / v0
                    grad[:ns] += area * np.bincount(ch, tm.dcur_dc, minlength=ns)
                row_E[a:e] += tm.dz_dE
                grad[a:e] += area * tm.dcur_dz
            if dz_law is not None:
                grad[iz:iw] += dz_law
            if charge:
                row_E[iq] = di_dE
                row_E[iq + 1] = area * terms[-1].dcur_dE if user is not None else 0.0
                if g_p:
                    row_E[iqp] = g_p
            if law is None and not g_p:
                dg = -grad[k_cols] / (1.0 / r_u + di_dE)
            else:
                dg = -grad[k_cols] / (1.0 / r_now + drop_x + di_dE + g_p)
            vals.append(np.outer(row_E[k_rows], dg))
        if nl_chem:  # exact, never frozen (×19 to ×570 slower without)
            vals.append(kinetic.volume_jac_values(y[: n_c - ns].reshape(n_x - 1, ns)))
        if nl_eq:
            vals.append(eq.jac_values(y[: n_c - ns].reshape(n_x - 1, ns)))
        mat = border.matrix(vals)
        if _integrator == "BDF":
            last_jac[0] = mat  # scipy copies it into its own I - c·J (never written to)
        return mat

    jac.new_solve = lambda: last_jac.__setitem__(0, None)  # _new_solve

    def stage_jac(t, y, e0, t0, slope):
        """jac at a sensitivity stage: the same assembly, without the accepted-state
        slope refusal (a stage is no accepted state)."""
        stage_call[0] = True
        try:
            return jac(t, y, e0, t0, slope)
        finally:
            stage_call[0] = False

    rtol = numerics.rtol
    rtol_rows = np.full(n_y, rtol)  # one rtol per row: a block's own, the E_eff row's
    for b, (a, e) in zip(blocks, spans):
        own = b.rtol() if b.size else None
        if nernst is not None and b is boundary:
            e = a + m_user  # the caller's rtol on its own states, the core's on the Nernst rows
        if own is not None:
            if not (math.isfinite(own) and RTOL_FLOOR <= own < 1):
                raise ValueError(f"a block's rtol() must be in [{RTOL_FLOOR:g}, 1), got {own}")
            rtol_rows[a:e] = own
    if erow and EEFF_RTOL is not None:
        # checked as a block's rtol() is (NaN would become the floor, inf
        # or a large factor an rtol ≥ 1)
        row = EEFF_RTOL * rtol
        if not (math.isfinite(row) and 0 < row < 1):
            raise ValueError(f"EEFF_RTOL must be a finite factor > 0 giving an rtol < 1, "
                             f"got {EEFF_RTOL}")  # fmt: skip
        rtol_rows[ie] = max(RTOL_FLOOR, row)
    method, rtol_arg = _ivp_method(_integrator, rtol_rows, rtol, block_states=m > 0)
    if (has_alg or alg_row or n_rho) and method is not integrators.MassMatrixRadau:
        if _integrator == "BDF":
            raise NotImplementedError("algebraic rows need the vendored MassMatrixRadau "
                                      "(singular M): scipy's BDF has none")  # fmt: skip
        method = integrators.MassMatrixRadau  # "Radau" is the same method at M = I
    # the run's model class from the rows it was just built with:
    # (a) algebraic rows (a block's, the Nernst rows, the algebraic E_eff row, the
    # equilibrium multipliers), (b) a row with its own rtol or block states, (c) the rest.
    # "auto" reads it on a MassMatrixRadau build (_model_class) before choosing per class
    run_class = (
        "a"
        if has_alg or alg_row or n_rho or nernst is not None
        else "b"
        if m > 0 or isinstance(rtol_arg, np.ndarray)
        else "c"
    )
    if _class_only:
        return run_class
    # the sweep-leg step cap: the root path's, and the algebraic row's of a current function
    # (E_eff in the error norm does not control node 0's dc/dt either; EC′ behind
    # 10 Ω read 4.7e-5 of i_p uncapped on the row, 2.5e-9 capped)
    capped = root or row_capped
    if (
        capped
        and ROOT_MAX_STEP_RT_F is not None
        and not (math.isfinite(ROOT_MAX_STEP_RT_F) and ROOT_MAX_STEP_RT_F > 0)
    ):
        raise ValueError(f"ROOT_MAX_STEP_RT_F must be None or > 0, got {ROOT_MAX_STEP_RT_F}")
    atol = np.full(n_y, min(SOLVER_ATOL_MAX, rtol * c_scale))  # = solver_atol without a block
    if ode:
        # The row integrates ξ = E_eff - E0(leg), E0 the applied potential at the leg's
        # start: E_eff shifted by a constant within a
        # leg, continuous across legs (ξ is carried over below). Error scale
        # rtol·(RT/F + |E_eff - E0(leg)|) V, not rtol·|E_eff|. The current never reads the
        # drop (E - E_eff)/R_u. Against an ODE row on the drop u read as u/R_u: 10-60× less
        # accurate on a BV layer alone behind 147 Ω (CV at 0.1 V/s; ≤ 2.7e-6 of i_p at rtol
        # 1e-8), the flux-form reading's cost, not this scale's; the vector rtol (the E_eff
        # row's entry, EEFF_RTOL) is where a tighter row goes.
        atol[ie] = rtol / f_rt
    if alg_row:
        atol[ie] = rtol / f_rt  # the same scale on the algebraic row (index 1)
    # at rest at t = 0: E_eff(0) = E_start (CA: the potential held before the step)
    # (ξ = E_start − E0 on the ODE row; the drop u = E(0) − E_start on the algebraic row)
    e_row0 = (segs[0][2] - prog.E_start) if alg_row else (prog.E_start - segs[0][2])
    y = np.concatenate([np.tile(c_bulk, n_x), [e_row0] if erow else [],
                        np.zeros(n_y - iz)])  # fmt: skip
    if nernst is not None:  # the multipliers' atol: the concentration atol as a flux
        nernst.r_atol = float(atol[0]) * NERNST_R_ATOL_M_S
    if m:
        # the layer starts at rest at E_start (CA: the potential held before the step), with or
        # without R_u: a programme whose first leg jumps (a staircase's first step, a CA) moves
        # the layer's charge in that jump (Montella III eq. 17 starts from θ_r(ξ_init)). A
        # CV/LSV starts at E_start anyway.
        y[iz:iw] = boundary.initial(prog.E_start, c_bulk)
        atol[iz:iw] = boundary.atol()
    if reads:
        z0 = y[iz:iw]
        if law.reads not in boundary.content(z0):
            raise ValueError(f"the R_u law reads {law.reads!r}, which the block's content does "
                             f"not hold: {', '.join(boundary.content(z0))}")  # fmt: skip
    if nb:
        # every capacitor at rest at E_start, shifted like ξ; tolerances at the fastest
        # sweep (sweep_rate above)
        y[iw:iq] = series.initial(prog.E_start - segs[0][2])
        atol[iw:iq] = series.atol(sweep_rate)
    if charge:
        # q rides along without steering the steps: its error is that of the states it
        # mirrors (module docstring). A finite atol (the scale charge over RT/nF of sweep)
        # let it pick other steps, which moved a dissolving solid's Γ by 100 atol and a
        # BV-at-1e6 layer's average by 2e-4 of i_p, back and forth with the atol
        atol[iq:irho] = np.inf
        if g_p and _integrator == "BDF":
            # scipy's BDF integrates a row outside its error control one derivative
            # short: dq_p/dt = g_p·E_eff, and on a sweep E_eff is nearly linear in t, so
            # the error test (on ξ, whose higher differences vanish there) passes long
            # low-order steps that leave q_p 14-26 % off (current and E_eff
            # right, q_p wrong from the first quarter of the leg). Radau's stage order
            # keeps the row exact (to 1e-15) at the same steps. A charge atol: rtol of
            # the R_p charge at RT/F over the programme's time scale (+2 % steps measured)
            atol[iqp] = rtol * g_p * t_scale / f_rt
    if n_rho:
        # ρ is index 2: MassMatrixRadau weighs it by h, so its atol
        # is a concentration, h·ρ against the concentrations' own
        atol[irho:] = atol[0]

    # Algebraic rows (module comment "Algebraic block rows"): the per-row index on
    # MassMatrixRadau's singular M, node 0 at rest at E_start, the effective-index rule
    index_eff = np.zeros(n_y, int)
    index_eff[iz:iw] = declared
    if alg_row:
        index_eff[ie] = 1
    index_eff[irho:] = 2  # the equilibrium rows' multipliers
    jumps = []  # (t0, extent ξ mol m⁻², charge C) of each node-0 projection at a jump
    q_start = (0.0, 0.0)  # the t = 0 projection's charge per unit area, C m⁻² (q_F, q_B)
    start_charge = None  # its charge in C where it is counted (metadata), None otherwise
    if np.any(declared == 2):
        # node 0 moved onto the constraints at E_start (CA: the potential before the step).
        # Behind R_u the spec transfers are already at rest there (`_at_rest`) and do not
        # move; a caller's block's node-0 rows behind R_u (and a mixed model's `_emptied_start`) can
        # still be moved, uncounted. Without
        # R_u the start is a step from the bulk as entered, and the projection's charge is
        # counted in q_F and q_B as consistent() counts a jump's: uncounted, the first averaged
        # bin missed it and i(0) of a non-rest start read low by O(first mesh step) (3.8 %
        # on Normal), and chronocoulometry's q(t) by the same charge. It is recorded apart
        # from `jumps`, which lists potential jumps; behind R_u it stays uncounted, so
        # those runs keep every bit
        y, xi0, q0, q0_user = _project_node0(
            boundary, terms[-1], declared, y, segs[0][0], prog.E_start, ns, iz, iw, vol[0],
            chans[-1], parts=np.arange(m) < m_user, fast=eq,
        )  # fmt: skip
        if not ohmic:
            q_start = (q0, q0_user)
            start_charge = area * q0
            if charge:
                y[iq] += area * q0
                y[iq + 1] += area * q0_user  # q_B: the caller's rows' share
        if alg_row and g_p and ns == 0:
            # a block alone behind R_u at C = 0 with R_p rests where it carries no
            # current, E_eff = E_start/(1 + R_u·g_p), not at E_start: projected there, it
            # had to discharge E_start/R_p within (R_u‖R_p)·C_layer (5e-12 s for a layer of
            # 1e-8 mol cm⁻² behind 1e-2 Ω), a multiplier transient that Radau's Newton
            # could not follow at its round-off ("step size")
            y, e_rest = _rest_projection(boundary, terms[-1], declared, y, segs[0][0],
                                         prog.E_start, (iz, iw, vol[0], chans[-1]), law_at,
                                         g_p)  # fmt: skip
            y[ie] = segs[0][2] - e_rest  # the drop u = E(0) − E_eff at rest (Newton's start)
        if alg_row:
            # with E_eff on its row a row that reads E_eff is index 1 there
            # (the (r, E_eff) constraint Jacobian is nonsingular), so declared 2 → 1
            evaluate_all(segs[0][0], prog.E_start, y, True)
            demote = (declared == 2) & (terms[-1].dz_dE != 0.0)
            index_eff[iz:iw][demote] = 1
    i2_rows = np.flatnonzero(index_eff == 2)
    i2_block = i2_rows[i2_rows < iw]  # the block's (node 0 projected at a jump), not ρ
    i1_rows = np.flatnonzero(index_eff == 1)
    algebraic_run = bool(index_eff.any())
    ivp_options = {}
    if algebraic_run:
        ivp_options = {"mass": (index_eff == 0).astype(float), "index": index_eff}

    def reinit(t0, e0, slope, y):
        """y with its index-2 states from the differentiated constraint (REINIT_MULTIPLIERS)."""
        if i2_rows.size and REINIT_MULTIPLIERS:
            y = _multipliers(rhs, jac, y, (e0, t0, slope), i2_rows, index_eff == 0, t0,
                             slope if not ohmic else 0.0, terms[-1], iz, atol)  # fmt: skip
        return y

    def consistent(t0, e0, slope, y, jump, multipliers=True):
        """y made consistent at a leg's start: node 0 projected at a jump
        of E (index 2, its charge into q_F and q_B), the index-2 states from the
        differentiated constraint (not with `multipliers` False: an exact hold computes
        them itself), the index-1 states by Newton, the others held."""
        y = y.copy()
        args = (e0, t0, slope)
        if i2_block.size and jump:
            y, xi, q, q_user = _project_node0(
                boundary, terms[-1], index_eff[iz:iw], y, t0, e0, ns, iz, iw, vol[0],
                chans[-1], parts=np.arange(m) < m_user, fast=eq,
            )  # fmt: skip
            if charge:
                y[iq] += area * q
                y[iq + 1] += area * q_user  # q_B: the caller's rows' share of the jump
            jumps.append((t0, xi, area * q))
        if multipliers:
            y = reinit(t0, e0, slope, y)
        if i1_rows.size:
            if root_seed and alg_row:
                # the drop at the exact root of a current function
                y[ie] = e0 - root_at(t0, e0, y)
            if alg_row:
                # Newton on the drop as E_eff resolves it: the block reads E_eff = E − u
                # rounded to E's ulp, so a step of u below it moved u/R_u and not i_F, and
                # the Newton chased it with the multipliers (a reversible Frumkin layer
                # behind 1e-3 Ω: 600 of a multiplier's atol per ulp, never converging at
                # the vertex). Read through the rounded E_eff the residual is the old ξ row's,
                # its stall that one's (ulp floor against E0), and the drop is left on it,
                # snapped to e0 − fl(e0 − u) so that E − u is exact at t0 (Sterbenz: the
                # outer difference is exact for |u| ≤ |e0|/2; the identity at e0 = 0), so
                # rhs and rhs_rounded agree at the consistent start
                y = newton(rhs_rounded, y, args, np.where(i1_rows == ie, abs(e0), 0.0))
                y[ie] = e0 - (e0 - y[ie])
            else:
                y = newton(rhs, y, args, None)
        return y

    def newton(f, y, args, ref):
        """_newton_index1 on the index-1 rows; its failure on the C = 0 path names the refused
        class, like a failed leg's (a layer behind 1 mΩ stopped here with the bare
        "did not converge")."""
        try:
            return _newton_index1(f, jac, y, args, i1_rows, atol, rtol, ref)
        except RuntimeError as err:
            if not (fail_hint and _numerical_failure(err)) or fail_hint in str(err):
                raise
            raise _c0_own(RuntimeError(f"{err}{fail_hint}")) from err

    def rhs_rounded(t, y, e0, t0, slope):
        """rhs with the algebraic row's drop read as E − E_eff, E_eff = E − u rounded."""
        return rhs(t, _drop_through_rounded_eeff(y, ie, e0 + slope * (t - t0)), e0, t0, slope)

    # a run whose blocks are current functions seeds the algebraic row from the root
    root_seed = alg_row and not has_alg

    n_t = len(t_out)
    states = np.empty((n_t, n_y))
    dc0 = np.empty((n_t, ns))  # dc(0)/dt at the output times, for the flux-form current
    de_out = np.zeros(n_t)  # d electrons(z)/dt of the block (mol e⁻ m⁻² s⁻¹), likewise
    deff = np.zeros(n_t)  # dE_eff/dt (V/s) for the charging current C_dl·dE_eff/dt (ode)
    kirchhoff_at = np.zeros(n_t, bool)  # outputs at the start of a leg after a jump (ode)
    relaxed = np.zeros(n_t, bool)  # ... past JUMP_RELAXED_TAU: dE_eff/dt the slope (ode)
    lean = []  # dense output of the observation rows only, per leg (ChargeReader)
    # q_S last: ChargeReader reads rows[3] as the series element's charge
    q_rows = [iq, iq + 1] + ([ie] if ode else []) + ([iqs] if nb and charge else [])
    q_rows += [iqp] if g_p and charge else []  # q_p after q_S: ChargeReader adds both
    prev = None  # the previous leg's (t0, dense output): a vertex's backward difference
    e_leg = segs[0][2]  # E0 of the leg whose ξ = E_eff - E0 the ODE row holds
    retried = 0  # legs integrated again in local time (_solve_local)
    # holds by exact propagation (EXACT_HOLDS): a staircase on an affine model
    # (not with no physical state: a blank with R_p alone has only its charges, which the
    # propagator's empty matrix refuses)
    # the node-0 Nernst rows alone as algebraic rows (index 2, no caller's
    # algebraic block, no index-1 row, no equilibrium multiplier ρ: those sit
    # past the charges and act at every node, outside _reduce_index2's form): each hold
    # eliminates their multipliers exactly; the other row sets run on the integrator
    nernst_only = (algebraic_run and nernst is not None and not has_alg_user
                   and not i1_rows.size and not n_rho)  # fmt: skip
    # not with nonlinear chemistry: a hold is affine only when the chemistry is
    exact = (EXACT_HOLDS and not ohmic and len(segs) > 1 and iq > 0 and not nl_chem
             and (not algebraic_run or nernst_only)
             and all(seg[3] == 0.0 for seg in segs))  # fmt: skip
    alg_exact = i2_rows if algebraic_run else None
    sens = None
    if sens_keys is not None:
        sens = _CoreSens(sens_keys, dict(
            spec=spec, integrator=_integrator, user=user, series=series, law=law, g_p=g_p,
            resistance_given=resistance is not None,
            n_rho=n_rho, root=root, ns=ns, exact=exact,
            flux_form=(TransferBlock(spec.transfers, index, eta_max, transfer_k0, f=f_rt).flux_form
                       if nernst is not None else transfer.flux_form),
            ohmic=ohmic, algebraic_run=algebraic_run, E_start=prog.E_start, segs=segs,
            alg_row=alg_row, geometry=electrode.geometry, erow=erow, ode=ode, names=names,
            n_t=len(t_out), n_y=n_y, n_c=n_c, n_x=n_x, y0=y, atol_c=float(atol[0]) if ns else 0.0,
            nernst=nernst, declared=declared, routed=routed, index=index, iz=iz, iw=iw, ie=ie,
            iq=iq, vol=vol, chans=chans, blocks=blocks, spans=spans, area=area, c_div=c_div,
            c_row=c_row, r_u=r_u, charge=charge, gf=gf, D=D, i1_rows=i1_rows,
            stage_jac=stage_jac, chemistry=chemistry,
            # the caller's block, jumps, exact holds
            m_user=m_user, boundary=boundary, terms_b=terms[-1] if m else None, c_bulk=c_bulk,
            sens_block=sens_block, index_eff=index_eff, i2_block=i2_block,
            nernst_only=nernst_only, t_first=segs[0][0], rhs=rhs, jac=jac, transfer=transfer,
            iqs=iqs, q_start=q_start,
        ))  # fmt: skip
        if sens.hook is not None and method is not integrators.MassMatrixRadau:
            method = integrators.MassMatrixRadau  # "Radau" step for step (M = I)
    # the integrator's work over the run (counts of the benchmarks; failed attempts included)
    counts = {"method": _integrator if isinstance(method, str) else method.__name__,
              "nfev": 0, "njev": 0, "nlu": 0, "steps": 0, "hold_nlu": 0,
              "reduced_nlu": 0, "class": run_class}  # fmt: skip
    exact_legs = 0
    guard = propagate.SpectrumGuard()  # the pattern's analysis, kept over the legs
    # widest band the banded solves take: a block coupled to node 0 past a mesh is a band
    # of n_c, dearer than Radau; the layer alone (n_s = 0) or the mesh alone qualify
    band_max = max(BAND_MAX, 4 * ns)
    # the class a failed leg names: C = 0 behind R_u on the root or the row
    fail_hint = ROOT_FAILURE_HINT if root and not alg_row else (
        ALG_ROW_FAILURE_HINT if alg_row else "")  # fmt: skip

    def c0_mark(err):
        """A failed leg's error, marked as the C = 0 path's own when it names the class."""
        return _c0_own(err) if fail_hint else err

    for (t0, t1, e0, slope), sel in zip(segs, masks):
        if erow:
            y = y.copy()
            if ode:  # E_eff continuous across the start of the leg
                y[ie] += e_leg - e0
            # (the algebraic row's drop u is carried as it is: the leg's consistent start
            # re-solves it, from the root on a current function, at a jump too)
            y[iw:iq] += e_leg - e0  # the series potentials are shifted alike
            e_leg = e0
        ask = np.union1d(t_out[sel], [t1])  # always reach the leg's end: the next starts there
        # the blocks' breakpoints: the leg in pieces, each with its step limit,
        # under the root path's cap on a sweep leg (ROOT_MAX_STEP_RT_F, C_dl = 0 behind R_u)
        pieces = _leg_pieces(blocks, t0, t1, e0, slope)
        root_capped = capped and ROOT_MAX_STEP_RT_F is not None and slope != 0.0
        if root_capped:
            root_cap = ROOT_MAX_STEP_RT_F / (f_rt * abs(slope))  # constant per leg
            pieces = [(ta, tb, min(st, root_cap)) for ta, tb, st in pieces]
        try_exact = exact and len(pieces) == 1 and pieces[0][2] == np.inf
        # the Jacobian's age on a sweep leg: the vendored integrators' option
        # (JAC_MAX_AGE_V; MassMatrixRadau and BDF), or pieces for scipy's
        # Radau, the one path left on an upstream integrator (JAC_PIECE_V); a hold (slope
        # 0) is never capped.
        # Nor a leg under the C = 0 step cap (root_capped): its accuracy was measured with
        # the cap (≤ 9.1e-8 of i_p), and there a refreshed J turned the extreme C = 0 case's
        # refusal (naming its class) into a crawl (scipy's Radau on the root fallback: > 150 s
        # against 14 s; the mixed model on
        # MassMatrixRadau: 86 s against ~12 s).
        leg_options = dict(ivp_options)
        if alg_row:
            # the drop's error weight, the one ξ has on the ODE row: rtol·(RT/F + |E_eff − E0|)
            leg_options["y_mag"] = _drop_row_mag(ie, e0, t0, slope)
        if JAC_MAX_AGE_V is not None and slope != 0.0 and not root_capped:
            if method is integrators.MassMatrixRadau or method is bdf.BDF:
                leg_options["jac_max_age"] = JAC_MAX_AGE_V / abs(slope)
            else:
                pieces = _age_pieces(pieces, JAC_PIECE_V / abs(slope))
        if method is bdf.BDF and BDF_MAX_STEP_V is not None and slope != 0.0 and not root_capped:
            # BDF's sweep-leg step limit, as a piece limit (_solve_leg passes it as max_step;
            # the τ retry takes the pieces' smallest)
            bdf_cap = BDF_MAX_STEP_V / abs(slope)
            pieces = [(ta, tb, min(st, bdf_cap)) for ta, tb, st in pieces]
        if algebraic_run:
            # a jump of the potential the block reads: E without R_u (E_eff is continuous
            # with C > 0; on the algebraic row E_eff takes the jump, index 1); an exact
            # hold eliminates the multipliers itself, the integrator needs them
            e_before = prev[2] if prev is not None else prog.E_start
            jump = not ohmic and abs(e0 - e_before) > JUMP_V
            y_pre = y
            y = consistent(t0, e0, slope, y, jump, multipliers=not try_exact)
            if sens is not None and sens.hook is not None and i2_block.size and jump:
                sens.projected(y_pre, y, t0, e0)  # s through node 0's projection
        sol = None
        if try_exact:
            sol = _solve_affine(rhs, jac, t0, t1, y, ask, (e0, t0, slope), iq, atol / rtol,
                                guard, band_max, alg=alg_exact)  # fmt: skip
            exact_legs += sol is not None
            if sol is not None:  # the holds' own solves, apart from the ODE legs'
                counts["hold_nlu"] += int(sol.nlu)
                if isinstance(sol.sol, propagate.ReducedLeg):  # a Nernst row's reduced hold
                    counts["reduced_nlu"] += int(sol.nlu)
            if sol is None and algebraic_run:
                y = reinit(t0, e0, slope, y)  # the integrator's consistent multipliers
        # a run with exact holds answers no key (its hook is None)
        hook = sens.hook if sens is not None else None
        if hook is not None:
            sens.begin_leg(y, e0, t0, slope)
            if sol is not None:  # s on the exact hold (the augmented affine system)
                sens.exact_leg(sol, y, t0, t1, e0, slope)
        if sol is None:
            # options only with algebraic rows: the M = I call keeps its old signature
            leg_kw = {"options": leg_options} if leg_options else {}
            if hook is not None:
                leg_kw["sens"] = hook
            sol = _solve_leg(rhs, jac, pieces, y, ask, (e0, t0, slope), rtol_arg, atol,
                             method, **leg_kw)  # fmt: skip
        _count(counts, sol)
        # an R_u law's several roots, met by this leg's rejected steps (rhs), stop it: the
        # refusal is raised, not the step-size failure it causes
        refused = roots.pop("refused", None)
        if not sol.success and refused is not None:
            raise refused
        if not sol.success and t0 > 0:
            # Retry in the leg's own time τ = t - t0. Behind R_u the leg can start on a
            # ~1e-11 s transient (R_u·C), and Radau's first step from it fell below the
            # spacing of floats at t0 (7e-15 s at 47.5 s): a film run failed so
            # from the state a round-off reached. Unsplit, under the
            # pieces' smallest step limit, with the Jacobian's age cap as on the leg.
            first = sol.message
            cap = min(p[2] for p in pieces)
            local_kw = dict(leg_options)  # the vendored integrators' jac_max_age, if any
            if alg_row:  # the drop's weight in τ = t − t0
                local_kw["y_mag"] = _drop_row_mag(ie, e0, 0.0, slope)
            if (slope != 0.0 and JAC_MAX_AGE_V is not None and not root_capped
                    and "jac_max_age" not in local_kw):  # fmt: skip
                local_kw["piece"] = JAC_PIECE_V / abs(slope)  # scipy's Radau: pieces again
            if hook is not None:  # the leg's sensitivities again from its start, in τ
                sens.begin_leg(y, e0, t0, slope, offset=t0)
                local_kw["sens"] = hook
            sol = _solve_local(rhs, jac, t0, t1, y, ask, (e0, t0, slope), rtol_arg, atol,
                               method, **({"max_step": cap} if cap < np.inf else {}),
                               **local_kw)  # fmt: skip
            _count(counts, sol)
            refused = roots.pop("refused", None)
            if not sol.success and refused is not None:
                raise refused
            if not sol.success:
                raise c0_mark(
                    RuntimeError(
                        f"native solver failed on the leg from t = {t0} s: {first}; "
                        f"retried in the leg's own time: {sol.message}{fail_hint}"
                    )
                )
            retried += 1
        if not sol.success:
            raise c0_mark(RuntimeError(f"native solver failed: {sol.message}{fail_hint}"))
        states[sel] = sol.y[:, np.isin(ask, t_out[sel])].T
        if hook is not None:
            sens.end_leg(sol, sel, t_out)
        # Central difference of the dense output, one-sided at the leg's ends (a vertex
        # belongs to the leg that starts there). The step DC0_STEP·leg is far below the
        # solver's steps and far above round-off; the result weighs ~vol0/δ of the current.
        # Near the leg's start the half-width shrinks to half the time since it, so the
        # difference never reaches back across a start-up transient (CA at
        # 1e-12 s read 84 % low with a fixed 1e-7 s width).
        tt = t_out[sel]
        half = DC0_STEP * (t1 - t0)
        full = half
        half = np.where(tt > t0, np.minimum(half, 0.5 * (tt - t0)), half)
        ta = np.maximum(tt - half, t0)
        tb = np.minimum(tt + half, t1)
        # An output a few ulps past a vertex (linspace(0, 14, 2801) gives
        # 7.000000000000001) left a half-width at the spacing of floats: 0/0 = NaN, and at
        # 8 ulps a 0.4 % error from round-off. Such an output is
        # the vertex to within round-off: it takes the vertex's one-sided difference.
        hair = _at_breakpoint(tt, t0)
        ta = np.where(hair, t0, ta)
        tb = np.where(hair, np.minimum(t0 + full, t1), tb)
        # Leg-end vertex rule, one for every class: an output at a vertex
        # where E is continuous takes the backward difference of the previous leg's dense
        # output over its last DC0_STEP of that leg. The state is continuous there, but the
        # new leg's first instants carry the fast response to the change of slope (a film's
        # or the diffusion layer's √t, a fast layer's 1/k relaxation, a fast dissolved
        # couple's half-cell storage jump vol0·c_N′·Δv): the forward difference read
        # 6e-4–3.8e-2 of i_p off the flux of the same states near E⁰. For an algebraically
        # reversible quantity the left limit is a chosen convention (the continuum current
        # is continuous). After a jump of E the current does jump: the forward difference.
        at_vertex = np.zeros(tt.size, bool)
        if prev is not None and abs(e0 - prev[2]) <= JUMP_V:
            at_vertex = (tt == t0) | hair
        if at_vertex.any():
            p0, p_sol, _ = prev
            # DC0_STEP of the previous leg, at least 1e6 ulps of t0 (the hair scale; a leg
            # of 1e-9 s at t = 1 s left a width below round-off)
            # and at most the leg; the width actually represented in floats divides
            t_a = max(t0 - max(DC0_STEP * (t0 - p0), 1e6 * np.spacing(t0)), p0)
            back_w = t0 - t_a
            # an exact hold before: its exact derivative at its end, the left limit (a
            # difference of two propagated states read 2.8 % off after a 1 µs hold)
            p_affine = isinstance(p_sol, propagate.AffineLeg)
            if not p_affine:
                p_a, p_b = p_sol(t_a), p_sol(t0)
        if tt.size:  # a leg with no output time (t_eval inside an earlier leg)
            # a hold propagated exactly (EXACT_HOLDS) reads dc(0)/dt = A·y + b at node 0,
            # no difference; an output at the leg's start keeps the one-sided difference
            # over the jump's first instants, as the integrator's
            exact_at = ((tt > t0) & ~hair if isinstance(sol.sol, propagate.AffineLeg)
                        else np.zeros(tt.size, bool))  # fmt: skip
            # vertex outputs after an exact hold read its exact derivative (above)
            exact_back = at_vertex & p_affine if at_vertex.any() else np.zeros(tt.size, bool)
            diff = ~exact_at & ~exact_back
            if diff.any():
                ya, yb = sol.sol(ta[diff]), sol.sol(tb[diff])
                span = (tb - ta)[diff]
                back = at_vertex[diff]
                if back.any():  # the vertex rule above
                    ya[:, back] = p_a[:, None]
                    yb[:, back] = p_b[:, None]
                    span[back] = back_w
                rows = np.flatnonzero(sel)[diff]
                dc0[rows] = ((yb[:ns] - ya[:ns]) / span).T
                if hook is not None:  # the same differences of s
                    sens.leg_diffs(rows, ta[diff], tb[diff], span, back,
                                   (t_a, t0) if back.any() else None, ya, yb)  # fmt: skip
                if m:
                    de = boundary.electrons(yb[iz:iw]) - boundary.electrons(ya[iz:iw])
                    de_out[rows] = de / span
            at_back = np.full(int(exact_back.sum()), t0)
            p_leg = prev[1] if prev is not None else None
            for mask, leg, at in ((exact_at, sol.sol, tt[exact_at]),
                                  (exact_back, p_leg, at_back)):  # fmt: skip
                if not mask.any():
                    continue
                rows = np.flatnonzero(sel)[mask]
                dy = leg.derivative(at)
                dc0[rows] = dy[:ns].T
                if hook is not None:  # the exact derivative of s, likewise
                    sens.exact_diffs(rows, leg is sol.sol, at, leg(at), dy)
                if m:
                    # d electrons(z)/dt along ż, a central difference in the state (a
                    # difference in time of the propagated z read the rule's round-off,
                    # 1e-13 of Γ, over 5e-9 s: 6.5e-7 of i_p at a Langmuir layer
                    # staircase's step ends)
                    z, dz = leg(at)[iz:iw], dy[iz:iw]
                    size = np.max(np.abs(dz), axis=0)
                    h = np.where(size > 0, 1e-6 * np.max(np.abs(z), axis=0)
                                 / np.where(size > 0, size, 1.0), 1.0)  # fmt: skip
                    de = boundary.electrons(z + h * dz) - boundary.electrons(z - h * dz)
                    de_out[rows] = de / (2 * h)
            if ode:  # no exact hold behind R_u (EXACT_HOLDS): every output is in `diff`
                d_e = (yb[ie] - ya[ie]) / span
                # dE_eff/dt is continuous at a vertex (C_dl charges through R_u) but the
                # leg's forward difference cannot resolve an R_u·C below its width (1e-11 s
                # at 1e-6 Ω): a vertex takes the backward difference of the leg that ends
                # there, the value the continuous derivative has (the
                # vertex rule above, which `ya`, `yb` and `span` already carry). At a jump
                # of the applied E, E_eff stays continuous but its derivative does not (the
                # backward difference would read the previous leg's 0 A
                # where the new leg starts at ΔE/R_u): those points take Kirchhoff's law
                # with this leg's E, after the flux-form i_F (`kirchhoff_at` below)
                at_start = (tt == t0) | hair
                if prev is not None and np.any(at_start) and abs(e0 - prev[2]) > JUMP_V:
                    # A few ulps later (hair) an R_u·C far below them has relaxed and
                    # the drop is a cancellation again: past
                    # JUMP_RELAXED_TAU time constants such an output (≤ 1e6 ulps from
                    # t0) has a relaxed E_eff following E: it reads the leg's slope. The
                    # error is R_u·di/dt, with R_u·C_dl < 1e-11 s there (µV/s at 1 nF);
                    # the dense output across so short an R_u·C is no derivative (it
                    # read −3.8 V/s for 0.1). Before that many, Kirchhoff
                    # R_max: the slowest relaxation an R_u law allows
                    late = hair & (tt - t0 > JUMP_RELAXED_TAU * r_max * c_row)
                    kirchhoff_at[np.flatnonzero(sel)[at_start & ~late]] = True
                    relaxed[np.flatnonzero(sel)[late]] = True
                    d_e = np.where(late, slope, d_e)
                deff[sel] = d_e
        if charge:
            lean.append(_LeanDense(sol, q_rows))
        prev = (t0, sol.sol, e0 + slope * (t1 - t0))
        y = sol.y[:, -1]
    # t = 0: the cell is at rest (E_eff(0) = E_start, no current), the convention the
    # faradaic part below follows; a CA step's charging spike at 0⁺ is not reported there
    deff[t_out == 0.0] = 0.0

    E = np.empty(n_t)
    slopes = np.empty(n_t)
    e0_out = np.empty(n_t)  # E0 of each output's leg (ξ = E_eff - E0 with C_dl > 0)
    leg_out = np.empty(n_t, int)
    for k, ((t0, _, e0, slope), sel) in enumerate(zip(segs, masks)):
        leg_out[sel] = k
        E[sel] = e0 + slope * (t_out[sel] - t0)
        slopes[sel] = slope
        e0_out[sel] = e0
    # Current of the electron transfers in flux form: the flux each species receives at
    # x = 0 is what its half cell stores, minus what diffuses in from node 1 and what the
    # chemistry makes there. The rate form k_f·c_O - k_b·c_R is a difference of numbers
    # ~k0/k_diffusive larger than the result (1e9 for the reversible couple): an error of
    # atol in c(0) moved the current by twice i_p. The transfers' current is then
    # F·w·(their flux), w = TransferBlock's flux_electrons, exact when Iᵀw = -n holds
    # (TransferBlock.flux_form: full column rank, or a cycle whose electron counts close).
    c_all = states[:, :n_c].reshape(n_t, n_x, ns)
    if ns:
        face = D * gf[0] * (c_all[:, 1] - c_all[:, 0])
        chem = chemistry(c_all[:, 0])
    else:
        face = chem = np.zeros((n_t, 0))
    # t = 0 is a convention: without R_u the bulk need not be at equilibrium with E_start
    # (behind R_u it is, `_at_rest`, and the rule below then reads the true zero), so the model's
    # current at that instant is a start-up spike (2.5 i_p for the reversible couple, gone
    # in ~vol0/k_f ≈ 1e-11 s) that no output grid carries. As Soft Potato, whose current
    # is the gradient of the profile, t = 0 reports the flux of the initial profile alone,
    # without the half cell's storage: zero from a uniform bulk (the rate
    # form there broke the cross-engine agreement; the storage term read 0.5 i_p at
    # E_start = E0).
    # The chemistry in the half cell is part of that storage: kept at t = 0 it reported
    # 65 nA from a uniform bulk not at chemical equilibrium (Ox = Red = 0.5 mM, E = E0,
    # Ox → P at 1e3 s⁻¹), where the convention gives zero.
    dc0[t_out == 0.0] = 0.0
    chem[t_out == 0.0] = 0.0
    received = vol[0] * (dc0 - chem) - face  # (n_t, n_s), mol m⁻² s⁻¹ into the solution
    has_block = boundary is not None  # a size-0 block still sends flux and current
    i_block = np.zeros(n_t) if has_block else None
    i_nernst = np.zeros(n_t)  # the Nernst rows' share of i_block, A
    rate_tr = np.empty(n_t)  # the transfers' rate-form current, for a cycle that keeps it
    e_eff_out = E.copy()
    r_out = np.full(n_t, r_u)  # R_u at each output (the law's at the state)
    blk_t = terms[-1]
    roots["x"] = None
    # An R_u law reading E_eff with C_dl > 0 may meet states
    # where the Kirchhoff residual rises (several equilibria, E_eff jumps between branches):
    # allowed, the outputs where it holds counted and noted (EEFF_JUMP_NOTE)
    watch = ode and law is not None and law.reads_e_eff
    rising = 0
    for k in range(n_t):
        e_eff_out[k] = e_eff(t_out[k], E[k], states[k], e0_out[k])
        if law is not None:
            r_out[k] = law_at(states[k], e_eff_out[k])[0]
        if watch:
            rising += rising_at(t_out[k], E[k], e_eff_out[k], states[k])
        if slope_check and rising_at(t_out[k], E[k], e_eff_out[k], clipped(states[k])):
            raise row_slope_error(t_out[k], E[k], e_eff_out[k])
        evaluate_all(t_out[k], e_eff_out[k], states[k], False)
        rate_tr[k] = area * terms[0].current
        if has_block:
            i_block[k] = area * blk_t.current
            if t_out[k] > 0:
                # Sampled current rule: F·[d electrons/dt from the dense output +
                # flux_electrons·flux], for the reason the solution side uses the flux
                # form: a fast surface couple's rate law multiplies the tolerance on z by
                # ks·e^(nf|η|) (1e-4 A of noise at ks = 1e6 s⁻¹)
                ex = float(boundary.pattern.flux_electrons @ blk_t.flux)
                i_block[k] = area * FARADAY * (de_out[k] + ex)
                if nernst is not None:  # the multipliers' flux, F·(n/2)·(∓r) per couple
                    ku = boundary.k_user
                    fe_n = boundary.pattern.flux_electrons[ku:]
                    i_nernst[k] = area * FARADAY * float(fe_n @ blk_t.flux[ku:])
                # t = 0: the initial profile's flux alone (convention above)
                if ns and len(chans[-1]):
                    if nernst is not None:
                        # the caller's flux only: the Nernst rows are read with the
                        # transfers, in flux form (below)
                        ku = boundary.k_user
                        received[k] -= np.bincount(chans[-1][:ku], blk_t.flux[:ku],
                                                   minlength=ns)  # fmt: skip
                    else:
                        received[k] -= np.bincount(chans[-1], blk_t.flux, minlength=ns)
    # transfers in flux form when Iᵀw = -n is exact, else in rate form; the block always
    # by its sampled current: the rate-form fallback would add the block's rate law, the fast
    # layer's tolerance noise included
    i_tr = rate_tr
    reader = transfer
    if nernst is not None:
        # the Nernst rows read like the transfers they replace, in flux form over
        # every transfer (no cycle: _nernst_route), not by their sampled multipliers: the
        # left-limit vertex rule then holds for them too (the sampled r read the new leg's
        # half-cell storage jump, 5.6e-3 of i_p at a vertex on E⁰; behind 1 kΩ at C = 0 the
        # Nernst E_eff of a depleted node 0, c_O(0) ~ 1e-10 mM, turned 1e-15 mM of c_O into
        # 1.7e-4 of i_p at the re-solved vertex), with the same peaks (to 1e-8) on a planar
        # reversible CV and on a 5 µm hemisphere with D_R = D_O/5
        reader = TransferBlock(spec.transfers, index, eta_max, transfer_k0, f=f_rt)
    if w_all is not None:  # weights the fast steps conserve, no ρ read
        i_tr = area * FARADAY * (received @ w_all)
    elif reader.flux_form and eq is None:
        tp = reader.pattern
        i_tr = area * FARADAY * (received[:, tp.species] @ tp.flux_electrons)
    i_rest = i_block if has_block else 0.0
    if nernst is not None:
        i_rest = (i_block - i_nernst) if user is not None else 0.0
    faradaic = i_tr + i_rest
    # One t = 0 convention for every part: the initial profile's
    # flux alone, which from the uniform initial profile is 0. A block's current there is
    # its storage and its flux into the half cell, both left out like the transfers'; the
    # rate form of a cycle of transfers likewise. Behind R_u, C_dl·dE_eff/dt is 0 too
    # (deff above), so the whole current reads 0 at t = 0; without R_u only C_dl·dE/dt
    # (right-continuous) remains
    at0 = t_out == 0.0
    faradaic[at0] = 0.0
    if has_block:
        i_block[at0] = 0.0
    # Behind R_u the current is i_F in flux form plus C_dl·dE_eff/dt, never the drop
    # (E - E_eff)/R_u: E_eff's error scale includes rtol·|E_eff| (~0.5 V), far above the
    # drop at small R_u (7-15× worse, and wrong as R_u → 0).
    # A series element's current in rate form, Σ w_k·(ξ − v_k) read from the states
    # (20–50× better than C_k·dV_k/dt by dense difference), sampled like
    # C_dl·dE_eff/dt (the CPE current kinks at a vertex). 0 at t = 0
    # (at rest every v_k = ξ)
    i_ser = (series.current(states[:, ie], states[:, iw:iq].T) if nb
             else np.zeros(n_t))  # fmt: skip
    # R_p's current E_eff/R_p, read from E_eff like the rest; exact
    # without R_u (E/R_p), at t = 0 too
    i_p = g_p * e_eff_out if g_p else np.zeros(n_t)
    drop0 = None
    if ohmic and not ode and not g_p and at0.any() and segs[0][2] == prog.E_start:
        # Exception, behind R_u at C = 0 from a start not at rest (a mixed model's
        # `_emptied_start`): E_eff(0) is the consistent root, and the current there is the
        # model's own, bounded by R_u (no spike): i(0) = (E_start − E_eff(0))/R_u, 0 at a
        # rest start. Kept on the convention: a first leg that jumps at t = 0 (CA: E_eff(0)
        # is read at the jumped E) and R_p (no rest at E_start). The block's part is its
        # rate current there, the caller's part alone beside Nernst rows (t_out[0] = 0).
        # A drop within E_eff's error scale (the row's atol, rtol·RT/F) is a rest start's
        # root error (2e-19 V for a BV couple 70 mV off E⁰): kept at 0
        # (the algebraic row's state is that drop, E(0) = E_start here; the root's is read)
        u0 = states[0, ie] if alg_row else prog.E_start - e_eff_out[0]
        drop = u0 / r_out[0]
        if abs(u0) <= rtol / f_rt:
            drop = 0.0
        faradaic[0] = drop
        drop0 = drop
        if has_block and drop != 0.0:
            evaluate_all(0.0, e_eff_out[0], states[0], False)
            i_block[0] = area * (boundary._ut if nernst is not None else blk_t).current
    if ode and g_p:
        # t = 0 behind R_u at C > 0: the cell at rest carries no current through R_u, but
        # i_p(0) = E_start/R_p is read from the state while C·dE_eff/dt is zeroed. Kirchhoff
        # at rest (E = E_eff = E_start; not the first leg's E, which a CA has stepped to)
        # gives C·dE_eff/dt = -i_p there, so the total reads 0
        deff[at0] = -(faradaic[at0] + i_ser[at0] + i_p[at0]) / c_row
    if kirchhoff_at.any():
        # C·dE_eff/dt = (E − E_eff)/R_u − i_F − i_ser − i_p with the new leg's E: the drop
        # there is the jump (≫ E_eff's error scale, the reason it is not used elsewhere);
        # i_ser and i_p subtracted, they are added back below
        k = kirchhoff_at
        deff[k] = ((E[k] - e_eff_out[k]) / r_out[k] - faradaic[k] - i_ser[k] - i_p[k]) / c_row
    current = faradaic.copy()
    if ode:
        current = current + c_row * deff + i_ser
    elif not ohmic and Cdl_F > 0:  # a hold's slope is 0; a jump's spike is in q_C only
        current = current + Cdl_F * slopes
    if g_p:
        current = current + i_p

    sens_out = None
    if sens is not None:
        sens_out = sens.result(dict(
            at0=at0, reader=reader, i_tr=i_tr, deff=deff, slopes=slopes,
            c_node=c_all[:, :2] if ns else None,
            states=states, e_eff=e_eff_out, t_out=t_out, E=E, faradaic=faradaic,
            i_bnd=(i_block - i_nernst) if user is not None else None,
            kirchhoff_at=kirchhoff_at, relaxed=relaxed, drop0=drop0, segs=segs,
            charge_at=(ChargeReader(segs, lean, prog.E_start, c_row, ode,
                                    extra_rows=(nb > 0) + (g_p > 0)) if charge else None),
        ))  # fmt: skip
    profiles = {name: states[:, s:n_c:ns] for s, name in enumerate(names)}
    meta = {"engine": "native", "mesh_points": n_x, "metric": _metric_scheme,
            "geometry": electrode.geometry, "area_m2": area,
            "reversible_k0_m_s": transfer_k0, "assumptions": list(ASSUMPTIONS)}  # fmt: skip
    if eq is not None:
        # the steps held as equilibrium rows, and how the transfers were read
        meta["equilibrium_rows"] = {
            "steps": list(eq.labels),
            "current": "flux" if w_all is not None else "rate",
            # k0-None transfers whose ratio the others and the equilibria fix (left out)
            "implied": [{"ox": spec.transfers[j].ox, "red": spec.transfers[j].red}
                        for j in implied],
        }  # fmt: skip
    if nernst is not None:
        # the k0-None transfers held at Nernst by the node-0 block (ox/red names)
        meta["nernst_rows"] = [{"ox": spec.transfers[j].ox, "red": spec.transfers[j].red}
                               for j in routed]  # fmt: skip
    if algebraic_run:
        meta["algebraic"] = {
            "declared": [int(v) for v in declared],
            "effective": [int(v) for v in index_eff[iz:iw]],
            "kirchhoff_index": 1 if alg_row else 0,
            "jumps": [{"t": float(a), "extent_mol_m2": float(b), "charge_C": float(c)}
                      for a, b, c in jumps],
            # the t = 0 projection's charge (C), in q_F from t = 0 on (not a potential jump,
            # so not in `jumps`); None behind R_u (the start at rest) or with no projection
            "start_charge_C": None if start_charge is None else float(start_charge),
        }  # fmt: skip
    if ohmic:
        mode = "ode" if ode else ("algebraic" if alg_row else "root")
        meta.update(Ru_ohm=r_u, Cdl_F=Cdl_F, kirchhoff=mode)
        if law is not None:
            # an R_u law: Ru_ohm is its R_max (the bound the core uses for its brackets)
            meta["Ru_ohm"] = r_max
            meta["resistance"] = {"law": type(law).__name__, "reads": law.reads,
                                  "R_min_ohm": float(law.r_min), "R_max_ohm": r_max}  # fmt: skip
            if root and law.reads_e_eff:
                # roots proved unique per analytic tier, roots
                # sampled, and the current evaluations the sampling spent
                meta["resistance"]["uniqueness"] = dict(check)
            if watch:
                meta["resistance"]["rising_outputs"] = rising
                meta["resistance"]["e_eff_jumped"] = rising > 0
                if rising:
                    meta["resistance"]["note"] = EEFF_JUMP_NOTE
        if nb:
            meta["series"] = {"element": type(series).__name__, "states": nb,
                              "capacitance_F": c_row}  # fmt: skip
        if root:
            # current evaluations per root, over the run
            meta["kirchhoff_root"] = {"roots": roots["solves"], "evaluations": roots["evals"]}
            # the sweep-leg step cap; None when switched off
            meta["root_path"] = {"max_step_RT_F": ROOT_MAX_STEP_RT_F}
        if row_capped:
            # the same cap on the algebraic row of a current function, and of the
            # Nernst rows in its place
            meta["row_path"] = {"max_step_RT_F": ROOT_MAX_STEP_RT_F}
    if g_p:
        meta["R_p_ohm"] = R_p_ohm
    if retried:
        meta["legs_retried"] = retried  # absent when every leg succeeded at once
    if exact:
        # holds propagated exactly / all legs (absent when the programme is not eligible)
        meta["exact_holds"] = {"legs": exact_legs, "of": len(segs)}
    meta["integrator"] = counts
    return SimResult(
        time=t_out,
        potential=E,
        current=current,
        x=x,
        profiles=profiles,
        metadata=meta,
        potential_eff=e_eff_out if ohmic else None,
        nodes=t_out if ohmic else None,
        boundary_states=states[:, iz : iz + m_user] if user is not None else None,
        current_boundary=(i_block - i_nernst) if user is not None else None,
        charge_at=(
            ChargeReader(segs, lean, prog.E_start, c_row, ode, extra_rows=(nb > 0) + (g_p > 0))
            if charge
            else None
        ),  # fmt: skip
        current_faradaic=faradaic.copy() if charge else None,
        out_legs=leg_out,
        sens=sens_out,
        grid_plan=mesh.plan if ns else None,  # a plan, or a first run's floor
    )


# Algebraic block rows.
# A block declares per state 0 (differential) or its DAE index with E_eff prescribed (1 or
# 2: BoundaryBlock.algebraic, a frozen interface); its dz on such a row is the constraint's
# residual. The core runs them on MassMatrixRadau with M = 0 on those rows
# and owns the consistent initial values:
# - effective index: a declared 2 is demoted to 1 when E_eff is on its algebraic row (R_u >
#   0, C = 0) and the row reads E_eff (dz_dE ≠ 0 at the start): the constraint Jacobian in
#   (multiplier, E_eff) is nonsingular there, and an index-1 variable declared 2 would have
#   its error scaled by 1/h;
# - node 0 at an index-2 constraint (a multiplier r sends flux ∓r into node 0
#   whose storage stays): at t = 0 (at rest at E_start) and at every jump of E without
#   R_u, g = 0 has no solution with c(0) held, so node 0's amounts are moved along the
#   block's own fz column, n⁺ = n⁻ + S·ξ (S = ∂flux/∂r scattered on the species), ξ the
#   bracketed root of g(c(0)⁻ + S·ξ/vol₀) = 0 with every c(0) ≥ 0. Node 0's total is kept
#   to round-off; the charge F·A·(flux_electrons·fz)·ξ of a jump goes into q_F and q_B
#   (a step's charge, not in the sampled current; q_B takes the caller's rows' share only).
#   Several index-2 rows (the Nernst block's K couples): a vector ξ ∈ R^K,
#   n⁺ = n⁻ + S·ξ with S the K flux columns, G(ξ) = 0 by damped Newton (analytic
#   Jacobian Z·S/vol₀, Z = ∂g/∂c(0) from zc) with backtracking that keeps every c(0) ≥ 0
#   and lowers max|G|: G is monotone per couple but coupled through shared species (EE),
#   so no bracket exists in general. One row keeps
#   the bracketed root;
# - then the multipliers from dg/dt = 0 (REINIT_MULTIPLIERS) and the index-1 states by
#   Newton with the differential states held (`_newton_index1`), at every leg's start.
NODE0_NEWTON_MAX_ITER = 100


def _rest_projection(block, tm, index, y, t, e_start, layout, law_at, g_p):
    """(y, E_rest): a block alone (n_s = 0) behind R_u at C = 0 with R_p, its index-2 rows
    projected at the rest potential, where the block carries no current and R_u feeds R_p
    alone: (e_start − x) = R_u·g_p·x, x = e_start/(1 + R_u·g_p) for a constant R_u.
    A content-reading law makes R_u depend on the state projected at x: the root is then
    bracketed in [0, e_start] (the residual is e_start at 0 and −R_u·g_p·e_start at
    e_start) and solved by brentq, each trial projected from the same y (a fixed-point
    iteration diverged for MixingResistance(100, 10000)).
    `layout`: _project_node0's (iz, iw, vol0, chans)."""
    iz, iw, vol0, chans = layout

    def at(x):
        """y with the block projected at E_eff = x (from the given y)."""
        return _project_node0(block, tm, index, y, t, x, 0, iz, iw, vol0, chans)[0]

    def residual(x):
        """(e_start − x) − R_u(state at x)·g_p·x (V): zero at rest."""
        return (e_start - x) - law_at(at(x), x)[0] * g_p * x

    x = e_start / (1.0 + law_at(y, e_start)[0] * g_p)
    if e_start == 0.0 or abs(residual(x)) <= 4.0 * np.finfo(float).eps * abs(e_start):
        return at(x), x  # a constant R_u (or a law flat at the rest state)
    x = brentq(residual, 0.0, e_start, xtol=4.0 * np.finfo(float).eps * abs(e_start),
               rtol=4.0 * np.finfo(float).eps)  # fmt: skip
    return at(x), x


# Equilibrium rows. simulate's
# equilibrium="algebraic" holds each step marked fast, a ⇌ b first order, at equilibrium
# by a multiplier ρ per node (every node but the held bulk one): dc_a/dt gains −ρ, dc_b/dt
# +ρ, and the row 0 = w_b·c_b − w_a·c_a (network.EquilibriumRows, bounded weights) is of
# DAE index 2 (it holds no ρ, and no E: no projection at a jump of E for its own sake).
# Every species keeps its own state and D (lumping's D_eff = Σ f_i·D_i is exact at
# equilibrium; with equal D the rows and lumping agree to ≤ 1e-6 of i_p, measured
# ≤ 3e-7). The rest:
# - the bulk starts at equilibrium (compiled.equilibrium_bulk, every reversible step), ρ
#   from the hidden constraint dg/dt = 0 (`_multipliers`, with the block's index-2 rows);
# - where node 0 is projected onto Nernst rows (t = 0, a jump without R_u), it moves along
#   the fast steps' columns too: one closed form over Nernst pairs and equilibria
#   (`_nernst_equilibrium` with `fast`), no charge on the fast part;
# - the current reads the transfers in flux form through weights w on every species with
#   Iᵀw = −n and N_fᵀw = 0 (`_equilibrium_weights`): node 0's received flux then needs no
#   ρ, which, index 2, is the least accurate state; without such w (a transfer inside a
#   group, unequal n between two groups) the transfers' rate form, and Nernst rows refused;
# - the slow chemistry and the mesh are those of the other steps alone.
def _fast_groups(eq, ns: int) -> np.ndarray:
    """Group label per species (n_s,): species joined by the fast steps share one."""
    group = np.arange(ns)
    for a, b in zip(eq.a, eq.b) if eq.linear else eq.pairs:
        ga, gb = group[a], group[b]
        group[group == gb] = ga
    return group


def _equilibrium_weights(spec: MechanismSpec, index: dict[str, int], eq) -> np.ndarray | None:
    """Electron weights w (n_s,) with Iᵀw = −n over every transfer and N_fᵀw = 0 over the
    fast steps (minimum norm), or None when no such w is exact."""
    ns, nt = len(index), len(spec.transfers)
    incidence = np.zeros((ns, nt))
    for j, t in enumerate(spec.transfers):
        incidence[index[t.ox], j] -= 1.0
        incidence[index[t.red], j] += 1.0
    q = np.concatenate([[-float(t.n) for t in spec.transfers], np.zeros(eq.N.shape[1])])
    A = np.vstack([incidence.T, eq.N.T])
    w = np.linalg.lstsq(A, q, rcond=None)[0]
    resid = float(np.max(np.abs(A @ w - q), initial=0.0))
    # exact to lstsq's round-off on small integer matrices (TransferBlock's test)
    return w if resid <= 1e-12 * max(1.0, float(np.max(np.abs(q), initial=0.0))) else None


def _equilibrium_coupling(eq, n_x: int, ns: int, irho: int, n_y: int) -> sparse.csr_matrix:
    """The constant Jacobian entries of the equilibrium rows: ∂(dc/dt)/∂ρ = N_f and
    ∂g/∂c = (−w_a, w_b), at every node but the held bulk one."""
    n_f = len(eq.labels)
    j = np.repeat(np.arange(n_x - 1), n_f)  # node of each ρ
    k = np.tile(np.arange(n_f), n_x - 1)  # its step
    r_idx = irho + j * n_f + k
    if not eq.linear:
        # only ∂(dc/dt)/∂ρ = N_f is constant; ∂g/∂c is a border entry (per call)
        i_s, k_s = np.nonzero(eq.N)
        jj = np.repeat(np.arange(n_x - 1), len(i_s))
        rows = jj * ns + np.tile(i_s, n_x - 1)
        cols = irho + jj * n_f + np.tile(k_s, n_x - 1)
        vals = np.tile(eq.N[i_s, k_s], n_x - 1)
        return sparse.csr_matrix((vals, (rows, cols)), shape=(n_y, n_y))
    rows = np.concatenate([j * ns + eq.a[k], j * ns + eq.b[k], r_idx, r_idx])
    cols = np.concatenate([r_idx, r_idx, j * ns + eq.a[k], j * ns + eq.b[k]])
    vals = np.concatenate([-np.ones(j.size), np.ones(j.size), -eq.w_a[k], eq.w_b[k]])
    return sparse.csr_matrix((vals, (rows, cols)), shape=(n_y, n_y))


def _project_node0(block, tm, index, y, t, x, ns, iz, iw, vol0, chans, *, parts=None, fast=None):
    """(y, ξ mol m⁻², charge C m⁻²) with node 0 moved onto the block's index-2 constraints
    at E_eff = x; the charge F·Σ_a(flux_electrons·fz_a)·ξ_a is per unit electrode area and
    ξ is the extents' sum. With `parts` (bool per block state), also the charge of the
    index-2 rows it marks (the caller's block in a NodeZeroBlock: q_B's share).
    `fast` (network.EquilibriumRows): node 0 moved along the fast steps' columns
    too, with no charge, so that it lands on the Nernst rows and the equilibria at once."""
    rows = np.flatnonzero(np.asarray(index) == 2)
    if rows.size == 0:
        return (y, 0.0, 0.0, 0.0) if parts is not None else (y, 0.0, 0.0)
    block.evaluate(t, x, y[:ns], y[iz:iw], tm, True)
    p = block.pattern
    k = rows.size
    S = np.zeros((ns, k))  # ∂flux/∂z_j per species, one column per index-2 row
    fe = np.zeros(k)  # electrons per unit extent of each row
    for a, j in enumerate(rows):
        col = np.zeros(len(p.species))
        on_j = p.fz[1] == j
        np.add.at(col, p.fz[0][on_j], tm.fz[on_j])
        if ns:
            S[:, a] = np.bincount(chans, col, minlength=ns)
        fe[a] = float(p.flux_electrons @ col)
    to_node0 = np.any(S != 0.0, axis=0)
    if not np.any(to_node0) and not isinstance(block, NodeZeroBlock):
        # constraints on the block's own states (a reversible layer's Nernst rows);
        # every row is the caller's, so q_B takes the whole charge
        y, xi, q = _project_internal(block, tm, index, rows, y, t, x, ns, iz, iw)
        return (y, xi, q) if parts is None else (y, xi, q, q)
    if not np.all(to_node0):
        raise NotImplementedError(
            "an index-2 row whose state sends no flux into node 0 beside node-0 rows, or "
            "inside a NodeZeroBlock: only node-0 constraints, or a block's own with no "
            "node-0 rows beside them, are projected"
        )
    c0 = y[:ns].copy()
    z = y[iz:iw].copy()
    nernst = _nernst_rows_of(block, rows)
    c_new = None
    joint = fast is not None and bool(np.any(S[np.concatenate([fast.a, fast.b])]))
    if joint:
        # the rows a fast step's forms take part in. Nernst rows and equilibria are
        # both linear in c at fixed E: one closed form over the union of their pairs, then
        # the extents of [S, N_f] by least squares; the charge is S's part alone
        c_eq = _nernst_equilibrium(nernst, c0, x, fast) if nernst is not None else None
        if c_eq is None:
            raise NotImplementedError(
                "node 0 projected onto index-2 rows other than the Nernst block's, or onto "
                "Nernst rows whose ratios the fast equilibria do not close, beside "
                "equilibrium rows: not modelled"
            )
        moves = np.linalg.lstsq(np.hstack([S, fast.N]), vol0 * (c_eq - c0), rcond=None)[0]
        xi, c_new = moves[:k], c_eq
    elif k == 1:
        xi = np.array([_node0_bracketed(block, tm, int(rows[0]), S[:, 0], c0, z, t, x, vol0)])
    elif nernst is not None and (c_eq := _nernst_equilibrium(nernst, c0, x)) is not None:
        # the rows are linear in c at fixed E: their equilibrium in closed form, then the
        # extents from S (well conditioned, ±1 entries), not Newton on Z·S, which a
        # strongly inverted pair makes singular to 1e-15
        xi = np.linalg.lstsq(S, vol0 * (c_eq - c0), rcond=None)[0]
        c_new = c_eq  # as computed: c0 + S·ξ/vol₀ would lose a 1e-16 minor species
    else:
        xi = _node0_newton(block, tm, rows, S, c0, z, t, x, vol0, chans)
    y = y.copy()
    y[:ns] = np.maximum(c0 + S @ xi / vol0, 0.0) if c_new is None else c_new
    q_rows = FARADAY * fe * xi  # C m⁻², anodic > 0
    q = float(np.sum(q_rows))
    if parts is None:
        return y, float(np.sum(xi)), q
    return y, float(np.sum(xi)), q, float(np.sum(q_rows[np.asarray(parts)[rows]]))


# Block-internal projection: an index-2 row
# whose multiplier r_j sends nothing into node 0 but moves the block's own differential
# states (a reversible layer's Nernst rows) is met at a jump of E without R_u, and at t = 0,
# by moving those states along the multipliers' own flow, dy_d/dξ_j = ∂f_d/∂r_j (the zz
# column of r_j), never by a tangent step: in content coordinates that flow is the
# reaction's (each content kept exactly), and the flows of different rows commute (for
# ReversibleLayerBlock: each column reads only the states it moves, as x ∓ ξ in content),
# so y_d(ξ) is the flow along any path to ξ, and G(ξ) = g(y_d(ξ)) = 0 is solved by damped
# Newton with the exact Jacobian ∂g/∂y_d·M(y_d(ξ)), each step's flow integrated from the
# last iterate (LSODA, rtol 1e-12). The charge is
# F·Δelectrons (the block's books, as q_B), in q_F and q_B alike.
INTERNAL_PROJECTION_MAX_ITER = 60
INTERNAL_PROJECTION_TOL = 1e-12  # on |g_j| / max(1, Σ_d |∂g_j/∂y_d·y_d|) at the start


def _project_internal(block, tm, index, rows, y, t, x, ns, iz, iw):
    """(y, extent mol e⁻ m⁻² = charge/F, charge C m⁻²) with the block's own states moved
    onto its index-2 rows at E_eff = x along the multipliers' flow (comment above)."""
    p = block.pattern
    index = np.asarray(index)
    diff = np.flatnonzero(index == 0)
    k = rows.size
    zr, zc = p.zz
    c0 = y[:ns]
    z0 = y[iz:iw].copy()
    pos = {int(j): a for a, j in enumerate(rows)}
    dpos = -np.ones(len(z0), int)
    dpos[diff] = np.arange(diff.size)

    def at(zd, want_jac):
        """(g (k,), ∂g/∂y_d (k, n_d), M = ∂f_d/∂r (n_d, k)) at the differential states zd."""
        z = z0.copy()
        z[diff] = zd
        block.evaluate(t, x, c0, z, tm, want_jac)
        g = tm.dz[rows].copy()
        if not want_jac:
            return g, None, None
        G = np.zeros((k, diff.size))
        M = np.zeros((diff.size, k))
        for e in range(zr.size):
            i, j = int(zr[e]), int(zc[e])
            if i in pos and dpos[j] >= 0:
                G[pos[i], dpos[j]] += tm.zz[e]
            elif j in pos and dpos[i] >= 0:
                M[dpos[i], pos[j]] += tm.zz[e]
        return g, G, M

    def scaled(g, G, zd):
        """Each residual over its own terms at the start (at least 1: λ-like rows are
        O(1)); fixed, so that the merit max|g|/scale only falls along the iteration."""
        return np.abs(g) / den

    def flow(start, xi):
        """y_d moved from `start` along the straight path s·ξ (the commuting flows' sum):
        each Newton step moves from the last iterate, so the flow's integration error
        shrinks with the step instead of piling up from z0."""
        if not np.any(xi):
            return start.copy()

        def rhs(_s, zd):
            """dy_d/ds = M(y_d)·ξ."""
            return at(zd, True)[2] @ xi

        sol = solve_ivp(rhs, (0.0, 1.0), start, method="LSODA", rtol=1e-12, atol=1e-14)
        if not sol.success:
            raise RuntimeError(f"at t = {t:.6g} s the projection's flow failed: {sol.message}")
        return sol.y[:, -1]

    xi = np.zeros(k)
    zd = z0[diff].copy()
    g, G, M = at(zd, True)
    den = np.maximum(1.0, np.abs(G) @ np.abs(zd))
    res = scaled(g, G, zd)
    for _ in range(INTERNAL_PROJECTION_MAX_ITER):
        if np.max(res) <= INTERNAL_PROJECTION_TOL:
            break
        J = G @ M
        try:
            step = np.linalg.solve(J, -g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(J, -g, rcond=None)[0]
        lam = 1.0
        while lam > 1e-12:
            trial = xi + lam * step
            zt = flow(zd, lam * step)
            gt, Gt, Mt = at(zt, True)
            rt = scaled(gt, Gt, zt)
            if np.all(np.isfinite(zt)) and np.max(rt) < np.max(res):
                break
            lam *= 0.5
        else:
            break
        xi, zd, g, G, M, res = trial, zt, gt, Gt, Mt, rt
    if np.max(res) > 1e3 * INTERNAL_PROJECTION_TOL:
        raise RuntimeError(
            f"at t = {t:.6g} s no move of the block's states along its multipliers' flow "
            f"meets its {k} index-2 rows (largest scaled residual {np.max(res):.3g})"
        )
    y = y.copy()
    y[iz:iw][diff] = zd
    q = FARADAY * float(block.electrons(y[iz:iw]) - block.electrons(z0))
    # the extent in mol e⁻ m⁻² (the multipliers' own units are the block's)
    return y, q / FARADAY, q


def _nernst_rows_of(block, rows):
    """The NernstBlock whose rows are exactly `rows` (the block, or a NodeZeroBlock's Nernst
    part with no index-2 row of the caller's), else None. Only NernstBlock's own
    constraints qualify: a subclass that overrides evaluate() has rows the closed form does
    not know."""
    nb = block.nernst if isinstance(block, NodeZeroBlock) else block
    if not isinstance(nb, NernstBlock) or type(nb).evaluate is not NernstBlock.evaluate:
        return None
    if nb is block:
        return block if rows.size == block.size else None
    own = np.arange(block.m_user, block.size)
    return nb if np.array_equal(rows, own) else None


def _nernst_equilibrium(nb: NernstBlock, c0: np.ndarray, x: float, fast=None):
    """Node 0 with every couple of `nb` at Nernst at E = x, each connected set of species
    keeping its total (each couple turns one O into one R): c_s = T·p_s/Σp, ln p along the
    couples, ln(c_R/c_O) = −n·F(E − E⁰)/RT, in log space (no overflow). None for a cycle
    of couples whose ratios do not close (Newton's case). `fast` (EquilibriumRows):
    its steps a ⇌ b join the pairs, ln(c_b/c_a) = ln K."""
    logp = {}
    adj: dict[int, list] = {}
    for o, r, th in zip(nb.ox, nb.red, nb.nf * (x - nb.E0)):
        adj.setdefault(int(o), []).append((int(r), -th))
        adj.setdefault(int(r), []).append((int(o), th))
    if fast is not None:
        for a, b, lnk in zip(fast.a, fast.b, fast.lnK):
            adj.setdefault(int(a), []).append((int(b), float(lnk)))
            adj.setdefault(int(b), []).append((int(a), -float(lnk)))
    c = c0.copy()
    for start in adj:
        if start in logp:
            continue
        logp[start], comp, todo = 0.0, [start], [start]
        while todo:
            s_ = todo.pop()
            for nxt, d in adj[s_]:
                want = logp[s_] + d
                if nxt not in logp:
                    logp[nxt] = want
                    comp.append(nxt)
                    todo.append(nxt)
                elif abs(logp[nxt] - want) > 1e-9 * (1.0 + abs(want)):
                    return None
        lp = np.array([logp[q] for q in comp])
        w = np.exp(lp - lp.max())
        total = float(np.sum(np.maximum(c0[comp], 0.0)))
        c[comp] = total * w / w.sum()
    return c


def _node0_bracketed(block, tm, j, s, c0, z, t, x, vol0) -> float:
    """ξ, the bracketed root of row j's constraint with node 0 moved by s·ξ/vol₀ and every
    c(0) ≥ 0 (one index-2 row)."""

    def g(xi):
        """The constraint's residual with node 0 moved by ξ along s."""
        block.evaluate(t, x, np.maximum(c0 + s * xi / vol0, 0.0), z, tm, False)
        return float(tm.dz[j])

    # every c(0) ≥ 0: ξ within the amounts the column can take from node 0
    lo = max((-c0[k] * vol0 / s[k] for k in np.flatnonzero(s > 0)), default=-np.inf)
    hi = min((c0[k] * vol0 / -s[k] for k in np.flatnonzero(s < 0)), default=np.inf)
    g0 = g(0.0)
    if g0 == 0.0:
        return 0.0
    width = max(float(np.sum(c0)) * vol0, np.finfo(float).tiny)
    for k, b in enumerate((lo, hi)):  # an open side: widen until the sign changes
        if not np.isfinite(b):
            b = width if k else -width
            for _ in range(200):
                if g(b) * g0 < 0:
                    break
                b *= 2.0
            if k:
                hi = b
            else:
                lo = b
    # a root on the bound itself counts
    a_, b_ = (lo, 0.0) if g(lo) * g0 <= 0 else (0.0, hi)
    if not g(a_) * g(b_) <= 0:
        raise RuntimeError(
            f"at t = {t:.6g} s no move of node 0 along the block's flux satisfies its "
            "index-2 constraint with every concentration ≥ 0"
        )
    return brentq(g, a_, b_, xtol=np.finfo(float).tiny, rtol=4 * np.finfo(float).eps,
                  maxiter=500)  # fmt: skip


def _node0_newton(block, tm, rows, S, c0, z, t, x, vol0, chans) -> np.ndarray:
    """ξ (K,) with every index-2 constraint at 0 at node 0 moved by S·ξ/vol₀, c(0) ≥ 0:
    damped Newton on G(ξ), Jacobian Z·S/vol₀ (Z = ∂g/∂c(0) from the block's zc), each
    step halved until c(0) stays ≥ 0 and the largest scaled residual falls.

    Each residual is judged against its own terms, |g_j| / Σ|Z_j,s|·c_s (w_O·c_O + w_R·c_R
    for a Nernst row), never against Σc: a couple whose weight is 1e-16 (A/B at −0.9 V and
    B/C at +0.9 V at E = 0, from A alone) has |g| ~ 6e-16 mol/m³ far from its equilibrium,
    half of A to convert."""
    p = block.pattern
    ns, k = S.shape
    eps = np.finfo(float).eps
    scale = max(float(np.sum(c0)), np.finfo(float).tiny)  # mol/m³
    floor = -16 * eps * scale  # a round-off below zero is clipped, not a violation

    def moved(xi):
        """Node 0 moved by S·ξ/vol₀."""
        return c0 + S @ xi / vol0

    def at(xi):
        """(scaled residuals, Jacobian ∂G/∂ξ = Z·S/vol₀) at node 0 moved by ξ (clipped)."""
        c = np.maximum(moved(xi), 0.0)
        block.evaluate(t, x, c, z, tm, True)
        Z = np.zeros((k, ns))
        for a, j in enumerate(rows):
            on = p.zc[0] == j
            np.add.at(Z[a], chans[p.zc[1][on]], tm.zc[on])
        terms = np.abs(Z) @ c  # each row's own size: its round-off is ~eps of it
        g = tm.dz[rows].copy()
        r = np.sign(g)  # no terms but g ≠ 0 (an affine row at c = 0): unconverged, 1
        on = terms > 0
        r[on] = g[on] / terms[on]
        return g, r, Z @ S / vol0

    xi = np.zeros(k)
    g, r, J = at(xi)
    tol = 16 * eps  # relative to each row's own terms
    for _ in range(NODE0_NEWTON_MAX_ITER):
        if np.max(np.abs(r)) <= tol:
            return xi
        try:
            step = np.linalg.solve(J, -g)
        except np.linalg.LinAlgError:
            step = np.linalg.lstsq(J, -g, rcond=None)[0]
        lam, accepted = 1.0, False
        while lam > 1e-12:
            trial = xi + lam * step
            if np.min(moved(trial), initial=0.0) >= floor:
                gt, rt, Jt = at(trial)
                if np.max(np.abs(rt)) < np.max(np.abs(r)):
                    accepted = True
                    break
            lam *= 0.5
        if not accepted:
            break
        moved_by = np.max(np.abs(S @ (trial - xi))) / vol0
        xi, g, r, J = trial, gt, rt, Jt
        if moved_by <= 4 * eps * scale:  # the step no longer moves node 0
            break
    if np.max(np.abs(r)) > 1e3 * tol:
        raise RuntimeError(
            f"at t = {t:.6g} s no move of node 0 along the blocks' fluxes satisfies its "
            f"{k} index-2 constraints with every concentration ≥ 0 (largest residual "
            f"{np.max(np.abs(r)):.3g} of its own terms)"
        )
    return xi


def _multipliers(rhs, jac, y, args, rows, diff, t, slope, tm, iz, atol):
    """y with its index-2 states from dg/dt = 0: ∂g/∂y_d·f_d(y) + ∂g/∂E·dE/dt = 0 over the
    differential rows d (dE/dt the applied slope without R_u, else 0: E_eff is then a state
    in y_d), solved for the multipliers, which f_d reads (Newton, a few steps)."""
    y = y.copy()
    loc = rows - iz
    own = (loc >= 0) & (loc < tm.dz_dE.size)  # the block's rows (not the equilibrium rows' ρ: no E)
    for _ in range(4):
        f = rhs(t, y, *args)
        J = sparse.csr_matrix(jac(t, y, *args))  # evaluates the block with jac=True last
        Jg = J[rows][:, diff]
        dz_dE = np.zeros(rows.size)
        dz_dE[own] = tm.dz_dE[loc[own]]
        phi = Jg @ f[diff] + dz_dE * slope
        A = (Jg @ J[diff][:, rows]).toarray()
        try:
            step = np.linalg.solve(A, -phi)
        except np.linalg.LinAlgError:
            return y  # left as carried: the h-scaled error absorbs it
        y[rows] += step
        if np.all(np.abs(step) <= 1e-10 * (np.abs(y[rows]) + atol[rows])):
            break
    return y


def _drop_through_rounded_eeff(y: np.ndarray, ie: int, e_app: float) -> np.ndarray:
    """A copy of y whose drop u (row ie) is read through E_eff = E − u rounded to a double:
    u → e_app − fl(e_app − u), what the block sees of it (the leg-start Newton's rhs_rounded;
    a module function so that a test sees it used without depending on the processor)."""
    y = y.copy()
    y[ie] = e_app - (e_app - y[ie])
    return y


def _newton_index1(rhs, jac, y, args, rows, atol, rtol, ref=None):
    """y with its index-1 states solved from their rows, the others held (Newton).

    `ref` (per row, or None): an offset the row's round-off is counted against, added to |y|
    in the ulp floor: E0 of the leg on the algebraic Kirchhoff row, whose drop u is read
    through E_eff = E − u (the leg-start Newton's `rhs_rounded`), so its round-off is E's."""
    y = y.copy()
    t = args[1]
    last = math.inf
    for _ in range(INDEX1_MAX_ITER):
        f = rhs(t, y, *args)[rows]
        J = sparse.csr_matrix(jac(t, y, *args))[rows][:, rows].toarray()
        try:
            step = np.linalg.solve(J, -f)
        except np.linalg.LinAlgError as err:
            # the C = 0 path's own, as the non-convergence below: the caller's newton names
            # the class (a singular row is ALG_ROW_FAILURE_HINT's loss of index 1) and a
            # current function falls back to the root
            raise _c0_own(
                RuntimeError(f"at t = {t:.6g} s the index-1 rows are singular: {err}")
            ) from err
        y[rows] += step
        # a floor of a few ulps of y: a tight rtol·atol scale can fall below what a double
        # resolves, counted on the represented value: ξ = 1e-6 V on E_eff
        # = −0.5 V iterates forever on ±3e-17 V of round-off (mixed_model at rtol
        # 1e-10, the vertex)
        mag = np.abs(y[rows]) if ref is None else np.abs(y[rows]) + ref
        ulps = 8 * np.finfo(float).eps * mag / INDEX1_TOL
        scale = np.maximum(atol[rows] + rtol * np.abs(y[rows]), ulps)
        size = float(np.max(np.abs(step) / scale))
        if size <= INDEX1_TOL:
            return y
        # stalled at the residual's round-off within the rows' own tolerance: a
        # Nernst row in ln-content reads |λ|·eps (1.8e-15 at λ −13.6), which a small R_u
        # turns into a multiplier noise of |λ|·eps/(n·f·R_u·FAΓ), above INDEX1_TOL·atol
        # (2e-3 of r's atol at 200 Ω, a vertex at 0.1 V/s): Newton no longer contracts
        if size >= INDEX1_STALL * last:
            # ... and only where the residual is itself round-off of its row's terms (Σ|J·y|
            # over the whole row, differential states included): a Newton two-cycle on a
            # residual of O(1) is not a stall
            Jr = sparse.csr_matrix(jac(t, y, *args))[rows]
            f_new = rhs(t, y, *args)[rows]
            mag = np.abs(y)
            if ref is not None:  # a state carried against an offset (as the floor)
                mag[rows] += ref
            terms = abs(Jr) @ mag + np.abs(f_new)
            noise = INDEX1_STALL_EPS * terms
            # the step may exceed the rows' tolerance by what that round-off makes of it,
            # |J⁻¹|·noise (a reversible square at rest behind 1e-2 Ω with R_p,
            # λ_O −20.2: |λ|·eps moved u by 1.2e-7 s⁻¹ per ulp against its atol 9.7e-8)
            # (at most INDEX1_STALL_SIZE_MAX tolerances: a differential column's |J·y| can
            # inflate that allowance, and a two-cycle 0 → 1 → 0 would pass it)
            within = size <= 1.0 or (
                size <= INDEX1_STALL_SIZE_MAX
                and np.all(np.abs(step) <= np.abs(np.linalg.inv(J)) @ noise)
            )
            if within and np.all(np.abs(f_new) <= noise):
                return y
        last = size
    raise _c0_own(RuntimeError(f"at t = {t:.6g} s Newton on the index-1 rows did not "
                               f"converge in {INDEX1_MAX_ITER} iterations"))  # fmt: skip


def _drop_row_mag(ie: int, e0: float, t0: float, slope: float):
    """MassMatrixRadau's `y_mag` for the algebraic Kirchhoff row: |y| with row ie, the drop
    u = E − E_eff, read as |ξ| = |E(t) − u − E0| (E = E0 + slope·(t − t0)), the magnitude
    the row's relative tolerance would weigh with ξ = E_eff − E0 as the state (as the ODE
    row keeps it)."""

    def mag(t, y):
        """|y|, row ie as |E_eff − E0|."""
        m = np.abs(y)
        m[ie] = abs((e0 + slope * (t - t0)) - y[ie] - e0)
        return m

    return mag


def _ivp_method(name: str, rtol_rows: np.ndarray, rtol: float, block_states: bool = False):
    """(solve_ivp method, rtol to pass) for INTEGRATORS' `name` and the rows' rtol: a scalar
    when every row shares one (the core's `rtol` when there is no row: n_s = 0 and a block
    of no states); else the vendored Radau with the vector (from "Radau": the same method,
    step for step, at M = I), and BDF refuses (scipy's, and its vendored copy, take a
    scalar). `block_states` (a block has states): "Radau" runs the vendored copy for its
    Newton rounding floor, scalar rtol or not. "BDF" runs the vendored BDF (echemlab.bdf):
    scipy's step for step, plus the Jacobian age cap a sweep leg takes (JAC_MAX_AGE_V)."""
    vendored = integrators.MassMatrixRadau
    if rtol_rows.size == 0 or np.all(rtol_rows == rtol_rows[0]):
        one = float(rtol_rows[0]) if rtol_rows.size else rtol
        if name == "BDF":
            return bdf.BDF, one
        own = name == "MassMatrixRadau" or (name == "Radau" and block_states)
        return (vendored if own else name), one
    if name == "BDF":
        raise NotImplementedError(
            "a row with its own rtol (a block's rtol(), the E_eff row) needs the vendored "
            "MassMatrixRadau: BDF takes a scalar rtol"
        )
    return vendored, rtol_rows


def _count(counts: dict, sol) -> None:
    """Add one solve_ivp call's RHS, Jacobian and LU counts and accepted steps."""
    counts["nfev"] += int(sol.nfev)
    counts["njev"] += int(sol.njev)
    counts["nlu"] += int(sol.nlu)
    dense = getattr(sol, "local", (sol.sol,))[0]
    if dense is not None:
        counts["steps"] += len(dense.ts) - 1
    counts["steps"] += getattr(sol, "steps_before", 0)  # a failed leg's earlier pieces


def _leg_pieces(blocks, t0: float, t1: float, e0: float, slope: float) -> list[tuple]:
    """(ta, tb, max_step) pieces of one leg: every block's `breakpoints` merged. The times
    of all blocks split the leg; a piece's step limit is the smallest any block gives over
    it (inf: none). One piece, no limit, when no block splits or limits."""
    cuts, limits = [], []
    for b in blocks:
        times, steps = b.breakpoints(t0, t1, e0, slope)
        times = np.asarray(times, float)
        steps = np.asarray(steps, float)
        if steps.size != times.size + 1 or np.any(np.diff(times) <= 0) or (
                times.size and (times[0] <= t0 or times[-1] >= t1)):  # fmt: skip
            raise ValueError("a block's breakpoints must be sorted times inside the leg, "
                             "with one step limit per piece")  # fmt: skip
        if np.any(~(steps > 0)):
            raise ValueError("a block's step limits must be > 0 (inf: none)")
        cuts.append(times)
        limits.append((np.concatenate([[t0], times, [t1]]), steps))
    edges = np.unique(np.concatenate([[t0, t1], *cuts]))
    pieces = []
    for ta, tb in zip(edges[:-1], edges[1:]):
        mid = 0.5 * (ta + tb)
        step = min((float(st[np.searchsorted(ed, mid) - 1]) for ed, st in limits),
                   default=np.inf)  # fmt: skip
        pieces.append((float(ta), float(tb), step))
    return pieces


def _age_pieces(pieces: list[tuple], age: float) -> list[tuple]:
    """`pieces` (_leg_pieces) cut so that none spans more than `age` seconds, each keeping
    its step limit: every solve_ivp piece starts on a fresh Jacobian (JAC_PIECE_V, for an
    integrator that takes no age option). Equal sub-pieces; a piece within `age` is kept."""
    out = []
    for ta, tb, step in pieces:
        # the 1e-9 keeps a piece of exactly `age` (to round-off) whole
        k = max(1, math.ceil((tb - ta) / age - 1e-9))
        edges = np.linspace(ta, tb, k + 1)
        edges[0], edges[-1] = ta, tb  # the leg's own ends, bit for bit
        out += [(float(a), float(b), step) for a, b in zip(edges[:-1], edges[1:])]
    return out


def _new_solve(jac) -> None:
    """Tell the core's jac a new solve_ivp starts (BDF's last-J stand-in for a
    rootless predictor never crosses into a leg's or a piece's start, an accepted state)."""
    reset = getattr(jac, "new_solve", None)
    if reset is not None:
        reset()


def _solve_leg(rhs, jac, pieces, y, ask, args, rtol, atol, method, options=None, sens=None):
    """solve_ivp of one leg over its pieces (_leg_pieces), each under its step limit,
    the state carried across; one call when the leg is one piece with no limit. The
    pieces' results join into one solution: its times `ask`, y there, one dense output
    (OdeSolution of every piece's steps) and the summed counts. `sens` (a SensitivityHook)
    rides along; the pieces' s(t) join into `sens_dense`."""
    t0, t1 = pieces[0][0], pieces[-1][1]
    common = dict(method=method, args=args, jac=jac, rtol=rtol, atol=atol, dense_output=True)
    common.update(options or {})  # mass and index with algebraic rows
    s_ts, s_ip = [], []
    if sens is not None:
        common["sens"] = sens
    if len(pieces) == 1 and pieces[0][2] == np.inf:
        _new_solve(jac)
        sol = solve_ivp(rhs, (t0, t1), y, t_eval=ask, **common)
        if sens is not None and sol.success:
            _sens_record(sens, s_ts, s_ip)
            sol.sens_dense = _SensDense(s_ts, s_ip, sens.s.shape)
        return sol
    ys, ts, interps = [], [], []
    nfev = njev = nlu = 0
    for k, (ta, tb, step) in enumerate(pieces):
        # each asked time in the first piece that holds it; tb always, to carry the state
        mine = ask[(ask > ta) & (ask <= tb)] if k else ask[ask <= tb]
        ev = np.union1d(mine, [tb])
        lim = {"max_step": step} if step < np.inf else {}
        _new_solve(jac)
        sol = solve_ivp(rhs, (ta, tb), y, t_eval=ev, **common, **lim)
        nfev, njev, nlu = nfev + sol.nfev, njev + sol.njev, nlu + sol.nlu
        if not sol.success:
            sol.nfev, sol.njev, sol.nlu = nfev, njev, nlu
            # the earlier pieces' accepted steps, which _count would not see in this
            # piece's dense output (17 counted instead of 51)
            sol.steps_before = sum(len(t) for t in ts) - (1 if ts else 0)
            sol.message = f"{sol.message} (piece {k + 1} of {len(pieces)}, from t = {ta} s)"
            return sol
        ys.append(sol.y[:, np.isin(ev, mine)])
        if sens is not None:
            _sens_record(sens, s_ts, s_ip)
        dense = sol.sol
        ts.append(np.asarray(dense.ts, float)[1 if k else 0 :])
        interps.extend(dense.interpolants)
        y = sol.y[:, -1]
    out = sol
    out.t = ask
    out.y = np.concatenate(ys, axis=1)
    out.sol = OdeSolution(np.concatenate(ts), interps)
    out.nfev, out.njev, out.nlu = nfev, njev, nlu
    if sens is not None:
        out.sens_dense = _SensDense(s_ts, s_ip, sens.s.shape)
    return out


class _AffineSolution:
    """A leg propagated exactly (`_solve_affine`), shaped as solve_ivp's result for the
    leg loop: y at the asked times, the dense output (the leg itself), the counts."""

    success = True
    message = "exact propagation of an affine hold"

    def __init__(self, leg: propagate.AffineLeg, ask: np.ndarray, y: np.ndarray):
        self.sol = leg
        self.t = ask
        self.y = y
        self.nfev, self.njev, self.nlu = 4, 2, leg.solves


def _solve_affine(
    rhs,
    jac,
    t0,
    t1,
    y0,
    ask,
    args,
    n_c: int,
    scale: np.ndarray,
    guard: propagate.SpectrumGuard | None = None,
    band_max: int | None = None,
    alg: np.ndarray | None = None,
):
    """A hold y' = A·y + b by exact propagation (EXACT_HOLDS), or None when the leg is not
    affine in y (the Jacobian at y0 does not predict the RHS at y0 + δ to AFFINE_TOL), a
    row past n_c (the charges) is read by another, the band of the first n_c rows is wider
    than `band_max`, their spectrum may leave the real axis (propagate.SpectrumGuard: an
    irreversible cycle, EC′), or the two Talbot rules disagree past propagate.CHECK_TOL of
    `scale`: the caller then runs the integrator. `n_c` here counts every state A acts on
    (the mesh and the block's states).

    `alg`: the states of index-2 rows 0 = G·x + g (the node-0 Nernst rows, their
    multipliers r read by the differential rows x' = A_xx·x + B·r + b_x and by nothing
    else). The hold is then the index-2 DAE, reduced exactly: dG·x/dt = 0 gives
    r = R·x + ρ, R = −(G·B)⁻¹·G·A_xx, ρ = −(G·B)⁻¹·G·b_x, and x' = (A_xx + B·R)·x + b_x + B·ρ
    is propagated (propagate.ReducedLeg reads y back with r inserted). G·(A_xx + B·R) = 0:
    the constraint keeps the value it had at the leg's start (its projection). The
    spectrum guard reads A_xx + B·G, the stand-in's pattern (BV at a finite k0 couples
    node 0 by B·κG, κ > 0). Where A_xx has no off-diagonal entry on B·G's couplings, their
    ratios do not depend on κ, so a symmetriser found at κ = 1 serves every κ; with G·B's
    eigenvalues real and < 0 the symmetrised B·G is negative semidefinite, so the bound on
    the largest eigenvalue holds for every κ ≥ 1; the reduced spectrum is the κ → ∞ limit
    plus a zero per row. _reduce_index2 refuses a hold outside those two conditions."""
    guard = guard if guard is not None else propagate.SpectrumGuard()
    A = sparse.csr_matrix(jac(t0, y0, *args))
    if A[:, n_c:].count_nonzero():
        return None
    f0 = rhs(t0, y0, *args)
    # time-independent at fixed y (else a block whose coefficients move with t would be
    # frozen at t0): the RHS at the leg's middle must be the same and its Jacobian too (y' =
    # 1 − (1 + t)·y from y0 = 0 passes the RHS test alone and gives 0.632 for 0.478): same A
    # and same f(y0) at both times make b the same
    tm = 0.5 * (t0 + t1)
    fm = rhs(tm, y0, *args)
    if np.any(np.abs(fm - f0) > AFFINE_TOL * (np.abs(f0) + abs(A) @ np.abs(y0))):
        return None
    am = sparse.csr_matrix(jac(tm, y0, *args))
    excess = abs(am - A) - AFFINE_TOL * (abs(A) + abs(am))
    if excess.nnz and excess.data.max() > 0:
        return None
    # δ of mixed signs on every row, AFFINE_PROBE of the state's scale
    sign = np.where(np.arange(y0.size) % 3 == 1, -1.0, 1.0)
    delta = AFFINE_PROBE * sign * (np.abs(y0) + scale)
    delta[n_c:] = 0.0
    f1 = rhs(t0, y0 + delta, *args)
    bound = AFFINE_TOL * (abs(A) @ np.abs(delta) + np.abs(f0) + np.abs(f1))
    if not np.all(np.isfinite(f1)) or np.any(np.abs(f1 - f0 - A @ delta) > bound):
        return None
    if alg is not None and len(alg):
        reduced = _reduce_index2(A, f0, y0, np.asarray(alg, int), n_c)
        if reduced is None:
            return None
        keep, A_red, f_red, proxy, R, rho = reduced
        n_red = n_c - len(alg)
        if band_max is not None and sum(propagate.bandwidth(A_red[:n_red, :n_red])) > band_max:
            return None
        if not guard(proxy, t1 - t0):
            return None
        leg = propagate.ReducedLeg(t0, t1, y0[keep], A_red, f_red, n_red, y0.size, keep,
                                   np.asarray(alg, int), R, rho)  # fmt: skip
        _, err = leg.check((scale + np.abs(y0))[keep])
        if not err <= propagate.CHECK_TOL:
            return None
        return _AffineSolution(leg, ask, leg(np.asarray(ask, float)))
    if band_max is not None and sum(propagate.bandwidth(A[:n_c, :n_c])) > band_max:
        return None
    if not guard(A[:n_c, :n_c], t1 - t0):
        return None
    leg = propagate.AffineLeg(t0, t1, y0, A, f0, n_c)
    # against the state's own size too: a layer's atol/rtol (1e-9 mol m⁻²) is ~1e-3 of
    # its Γ, where the rules' round-off (1e-13 of Γ) read 1e-10 of the scale
    _, err = leg.check(scale + np.abs(y0))
    if not err <= propagate.CHECK_TOL:
        return None
    return _AffineSolution(leg, ask, leg(np.asarray(ask, float)))


def _reduce_index2(A, f0, y0, alg, n_c):
    """The hold's index-2 rows `alg` eliminated (`_solve_affine`): (keep, A_red,
    f_red, proxy, R, rho), or None when the rows are not of that form (a row reads its
    own or another multiplier, a multiplier sits past n_c, or G·B is singular). A_red and
    f_red = x'(t0) are over the kept states (the charges last, as in A); proxy = A_xx + B·G
    on the first n_c of them, for the spectrum guard; r = R·x + ρ."""
    n = y0.size
    if np.any(alg >= n_c):
        return None
    k = alg.size
    is_alg = np.zeros(n, bool)
    is_alg[alg] = True
    keep = np.flatnonzero(~is_alg)
    n_x = keep.size
    new = np.cumsum(~is_alg) - 1  # a kept state's position in x
    slot = np.full(n, -1)
    slot[alg] = np.arange(k)  # a multiplier's position in r
    coo = sparse.coo_matrix(A)
    ra, ca, va = coo.row, coo.col, coo.data
    xr, xc = ~is_alg[ra], ~is_alg[ca]
    if np.any(va[~xr & ~xc] != 0):  # a constraint row reads a multiplier
        return None
    # raw triplets, not sparse objects: a leg is a few hundred µs of scipy's constructors
    sel = xr & xc
    r_xx, c_xx, v_xx = new[ra[sel]], new[ca[sel]], va[sel]
    sel = xr & ~xc
    B = np.zeros((n_x, k))  # dense: the multipliers feed a few node-0 rows and the charges
    np.add.at(B, (new[ra[sel]], slot[ca[sel]]), va[sel])
    sel = ~xr & xc
    G = np.zeros((k, n_x))
    np.add.at(G, (slot[ra[sel]], new[ca[sel]]), va[sel])
    S = G @ B
    if not np.all(np.isfinite(S)) or np.linalg.cond(S) > INDEX2_COND_MAX:
        return None
    # the proxy's argument (_solve_affine) needs B·G dissipative and alone on its
    # couplings: G·B's eigenvalues (B·G's nonzero ones) real and < 0, and no off-diagonal
    # entry of A_xx where B·G has one, so that the κ-free ratios of those couplings keep
    # one symmetriser for every κ (A_xx coupling the same two
    # species passes the proxy at κ = 1 while the reduced matrix grows as e^{0.44 t})
    lam = np.linalg.eigvals(S)
    if np.any(np.abs(lam.imag) > 1e-12 * np.abs(lam).max()) or np.any(lam.real >= 0.0):
        return None
    on_b = np.flatnonzero(np.any(B != 0, axis=1))
    on_g0 = np.flatnonzero(np.any(G != 0, axis=0))
    bg = (B[on_b] @ G[:, on_g0]) != 0.0  # B·G's pattern on its rows and columns
    row_at, col_at = np.full(n_x, -1), np.full(n_x, -1)
    row_at[on_b], col_at[on_g0] = np.arange(on_b.size), np.arange(on_g0.size)
    hit = (r_xx < n_c - k) & (row_at[r_xx] >= 0) & (col_at[c_xx] >= 0) & (r_xx != c_xx)
    hit &= v_xx != 0.0  # the propagated rows only (the charges ride along)
    if np.any(bg[row_at[r_xx[hit]], col_at[c_xx[hit]]]):
        return None
    S_inv = np.linalg.inv(S)
    x0, r0 = y0[keep], y0[alg]
    f_x = f0[keep]
    b_x = f_x - np.bincount(r_xx, v_xx * x0[c_xx], minlength=n_x) - B @ r0
    on_g = np.any(G != 0, axis=0)  # the states the constraints read (node 0)
    near = on_g[r_xx]
    GA = np.array([np.bincount(c_xx[near], G[q, r_xx[near]] * v_xx[near], minlength=n_x)
                   for q in range(k)]).reshape(k, n_x)  # fmt: skip
    R = -S_inv @ GA  # −(G·B)⁻¹·G·A_xx
    rho = -S_inv @ (G @ b_x)
    rb = np.flatnonzero(np.any(B != 0, axis=1))  # the rows B feeds
    cr, cg = np.flatnonzero(np.any(R != 0, axis=0)), np.flatnonzero(on_g)
    BR, BG = B[rb] @ R[:, cr], B[rb] @ G[:, cg]

    def outer(cols, vals):
        """Triplets of the dense block `vals` at rows rb and `cols`."""
        return np.repeat(rb, cols.size), np.tile(cols, rb.size), vals.ravel()

    rr, cc, vv = outer(cr, BR)
    A_red = sparse.csr_matrix((np.r_[v_xx, vv], (np.r_[r_xx, rr], np.r_[c_xx, cc])),
                              shape=(n_x, n_x))  # fmt: skip
    A_red.eliminate_zeros()
    f_red = f_x + B @ (R @ x0 + rho - r0)
    n_red = n_c - k
    rr, cc, vv = outer(cg, BG)
    rp, cp, vp = np.r_[r_xx, rr], np.r_[c_xx, cc], np.r_[v_xx, vv]
    inside = (rp < n_red) & (cp < n_red)
    proxy = sparse.csr_matrix((vp[inside], (rp[inside], cp[inside])), shape=(n_red, n_red))
    return keep, A_red, f_red, proxy, R, rho


def _solve_local(rhs, jac, t0, t1, y, ask, args, rtol, atol, method="Radau", piece=None,
                 **options):  # fmt: skip
    """solve_ivp of one leg in τ = t - t0, its times and dense output mapped back to t.
    `piece` (s): the leg in pieces of at most that span (_age_pieces), each on a fresh
    Jacobian, for an integrator that takes no `jac_max_age`; None: one call."""
    ask_tau = np.clip(ask - t0, 0.0, t1 - t0)
    if piece is not None:
        # the same pieces the leg had in t, here in τ, joined by _solve_leg (the retry
        # without them brings the stale Jacobian back: 7.4 % of i_p on BDF)
        def jac_tau(tau, yy, *a):
            """jac in τ."""
            return jac(tau + t0, yy, *a)

        jac_tau.new_solve = getattr(jac, "new_solve", None)  # _new_solve per piece
        cap = options.pop("max_step", np.inf)
        pieces = _age_pieces([(0.0, t1 - t0, cap)], piece)
        sol = _solve_leg(lambda tau, yy, *a: rhs(tau + t0, yy, *a), jac_tau, pieces, y,
                         ask_tau, args, rtol, atol, method, options or None)  # fmt: skip
    else:
        _new_solve(jac)
        sol = solve_ivp(lambda tau, yy, *a: rhs(tau + t0, yy, *a), (0.0, t1 - t0), y,
                        method=method, t_eval=ask_tau, args=args,
                        jac=lambda tau, yy, *a: jac(tau + t0, yy, *a), rtol=rtol, atol=atol,
                        dense_output=True, **options)  # fmt: skip
    if sol.success:
        dense = sol.sol
        sol.t = ask
        sol.sol = lambda tq: dense(np.asarray(tq) - t0)
        sol.local = (dense, t0)  # for _LeanDense: the pieces in τ and their offset
        hook = options.get("sens")
        if hook is not None:  # s(t) in τ as well
            s_ts, s_ip = [], []
            _sens_record(hook, s_ts, s_ip)
            sol.sens_dense = _SensDense(s_ts, s_ip, hook.s.shape, offset=t0)
    return sol


def _leg_masks(segs, t_out: np.ndarray, out_legs) -> list[np.ndarray]:
    """The output times of each leg: `out_legs` names them (a sample at a leg's end is the
    left limit inside it), else a vertex goes to the leg that starts there."""
    if out_legs is None:
        return _segment_masks(segs, t_out)
    k = np.asarray(out_legs)
    if k.shape != t_out.shape or not np.issubdtype(k.dtype, np.integer):
        raise ValueError("out_legs needs one leg index per output time")
    if np.any(k < 0) or np.any(k >= len(segs)) or np.any(np.diff(k) < 0):
        raise ValueError("out_legs must be leg indices in the programme's order")
    tab = np.array(segs)
    if np.any(t_out < tab[k, 0]) or np.any(t_out > tab[k, 1]):
        raise ValueError("each output time must lie inside the leg out_legs names")
    return [k == j for j in range(len(segs))]


_RADAU_DENSE = (RadauDenseOutput, integrators.RadauDenseOutput)


class _LeanDense:
    """A leg's dense output restricted to a few rows: Radau's pieces keep only
    those rows of their y_old and Q, so the reader holds O(rows) per step, not O(n_y).
    A piece of another kind (a future integrator) is kept whole and read through."""

    def __init__(self, sol, rows: list[int]):
        if isinstance(sol.sol, propagate.AffineLeg):  # a hold propagated exactly
            # not lean: the leg keeps its band and a few states (CACHE_TIMES), O(n_y)
            self.offset, self.ts, self.rows, self.lean = 0.0, sol.sol.ts, rows, False
            self.dense = _RowsOf(sol.sol, rows)
            return
        dense, offset = getattr(sol, "local", (sol.sol, 0.0))
        self.offset = offset  # _solve_local's pieces run in τ = t - t0
        self.ts = np.asarray(dense.ts, float)
        self.rows = rows
        pieces = []
        for ip in dense.interpolants:
            if isinstance(ip, _RADAU_DENSE):  # scipy's or the vendored copy's (same layout)
                pieces.append(type(ip)(ip.t_old, ip.t, ip.y_old[rows].copy(),
                                       ip.Q[rows].copy()))  # fmt: skip
            else:
                pieces.append(_RowsOf(ip, rows))
        self.dense = OdeSolution(self.ts, pieces)
        self.lean = all(isinstance(p, _RADAU_DENSE) for p in pieces)

    def __call__(self, t: np.ndarray) -> np.ndarray:
        """(rows, n) at the times t (s, absolute)."""
        return np.asarray(self.dense(np.asarray(t, float) - self.offset)).reshape(
            len(self.rows), -1
        )


class _RowsOf:
    """A dense-output piece read through, then restricted to rows (not lean)."""

    def __init__(self, piece, rows):
        self.piece, self.rows = piece, rows

    def __call__(self, t):
        """The rows of the piece at t."""
        return np.asarray(self.piece(t))[self.rows]


def _reads_before(tq: np.ndarray, segs, j: int, left: bool, start: bool) -> np.ndarray:
    """Which times of leg j read q(t0⁻), the charge before the leg's start: every time at
    that start with `left`, and with `start` the programme's start (leg 0's t0), where
    q(0⁻) is the rest state, 0 (ChargeReader.charges)."""
    at_t0 = tq == segs[j][0]
    if left:
        return at_t0
    if start and j == 0:
        return at_t0
    return np.zeros(tq.size, bool)


class ChargeReader:
    """The charges of a run: q_F (every transfer and the block), q_B (the block alone) and
    q_C = C_dl·(E_eff − E_start), C, from 0 at rest before t = 0. With a series element C_dl
    is its capacitance (a CPE's C_∞) and q_C adds the element's charge q_S = ∫ i_ser dt, a
    fourth lean row; with R_p it adds q_p = ∫ E_eff/R_p dt likewise (`extra_rows` counts
    those last rows).

    It holds, per leg, the dense output of the observation rows only (q_F, q_B, and E_eff
    behind R_u with C_dl > 0), not the whole state (keeping every leg's whole dense output
    would take ~1.3 GB at 2,500 legs). E_eff is the applied E of the leg without R_u (a jump
    then moves C_dl·ΔE at once), ξ + E0(leg) with C_dl > 0 behind R_u (continuous); at C_dl
    = 0, q_C = 0. Calling it gives 1.x's charge_at: (2, n) [q_F, q_B], each time in the leg
    that starts there.
    """

    def __init__(
        self,
        segs,
        dense: list[_LeanDense],
        E_start: float,
        Cdl_F: float,
        ode: bool,
        extra_rows: int = 0,
    ):
        self.segs = [tuple(s) for s in segs]
        self.dense = dense
        self.starts = np.array([s[0] for s in self.segs])
        self.E_start, self.Cdl_F, self.ode = float(E_start), float(Cdl_F), ode
        self.extra_rows = int(extra_rows)

    def __call__(self, tq: np.ndarray) -> np.ndarray:
        """[q_F, q_B] (C) at the times tq, each from the leg that contains it, the
        programme's start read as q(0⁻) = 0 (`start`: the interval average's reading)."""
        return self.charges(tq, start=True)[:2]

    def leg_of(self, tq: np.ndarray) -> np.ndarray:
        """Leg of each time: a vertex in the leg that starts there."""
        idx = np.searchsorted(self.starts, np.asarray(tq, float), side="right") - 1
        return np.clip(idx, 0, len(self.segs) - 1)

    def charges(self, tq, leg=None, left: bool = False, start: bool = False) -> np.ndarray:
        """(3, n) [q_F, q_B, q_C] (C) at the times tq, inside `leg` (an index, one per
        time, or None: by time). `left`: a time at its leg's start reads q(t0⁻), the end
        of the leg before (the rest state, 0, before the first), so a window from there
        carries the charge of a potential jump. `start`: the programme's start
        alone reads q(0⁻) = 0, so a bin or window from t = 0 carries the charge counted
        there (the t = 0 projection's, `_simulate_once`)."""
        tq = np.atleast_1d(np.asarray(tq, float))
        which = self._legs_checked(tq, leg)
        out = np.zeros((3, tq.size))
        for j in np.unique(which):
            sel = np.flatnonzero(which == j)
            before = _reads_before(tq[sel], self.segs, j, left, start)
            if np.any(before) and j > 0:  # q(t0⁻): the previous leg's end
                end = np.full(int(before.sum()), self.segs[j - 1][1])
                out[:, sel[before]] = self._in_leg(j - 1, end)
            if np.any(~before):  # before the first leg it stays the rest state, 0
                out[:, sel[~before]] = self._in_leg(j, tq[sel[~before]])
        return out

    def _legs_checked(self, tq: np.ndarray, leg) -> np.ndarray:
        """The leg of each time, refusing what `_in_leg`'s clip would hide (an off-by-one
        leg reads both ends of a window at one instant, giving 0 A): a time must be finite,
        and inside the programme (leg None) or the leg it names, to within the round-off of
        the leg times (`programme.time_ulps`)."""
        if not np.all(np.isfinite(tq)):
            raise ValueError("charge times must be finite")
        tab = np.array(self.segs, float)
        if leg is None:
            end = tab[-1, 1]
            if np.any(tq < -time_ulps(end)) or np.any(tq > end + time_ulps(end)):
                raise ValueError(f"charge times must lie inside the programme, [0, {end:g}] s")
            return self.leg_of(tq)
        lg = np.asarray(leg)
        if not np.issubdtype(lg.dtype, np.integer):
            raise ValueError("a leg is named by its integer index")
        which = np.broadcast_to(lg, tq.shape)
        if np.any(which < 0) or np.any(which >= len(self.segs)):
            raise ValueError(f"no such leg: the programme has legs 0 to {len(self.segs) - 1}")
        t0, t1 = tab[which, 0], tab[which, 1]
        tol = TIME_ULPS * np.spacing(np.maximum(np.abs(tq), np.abs(t1)))
        if np.any(tq < t0 - tol) or np.any(tq > t1 + tol):
            raise ValueError("each charge time must lie inside the leg it names")
        return which

    def _in_leg(self, j: int, t: np.ndarray) -> np.ndarray:
        """(3, n) charges at times inside leg j (clipped into it: round-off only, the
        callers check membership)."""
        t0, t1, e0, slope = self.segs[j]
        t = np.clip(t, t0, t1)
        rows = self.dense[j](t)
        if self.ode:
            e_eff = e0 + rows[2]
        else:
            e_eff = e0 + slope * (t - t0)
        q_c = self.Cdl_F * (e_eff - self.E_start) if self.Cdl_F else np.zeros(t.size)
        if self.extra_rows:
            # + q_S, the series element's charge (a state), and q_p = ∫ i_p dt (R_p), the
            # last rows
            q_c = q_c + np.sum(rows[-self.extra_rows :], axis=0)
        return np.vstack([rows[0], rows[1], q_c])


# ---------------------------------------------------------------------- sensitivities
# Forward sensitivities of the current to fit keys. `simulate(..., sens_keys=)` runs the
# vendored Radau with an integrators.SensitivityHook: s = ∂y/∂p rides on the accepted
# steps (s is kept out of step control: the plain run's steps are unchanged), with the
# core's own Jacobian at each stage (the fixed-pattern assembly of `jac`, J_mesh plus the
# blocks' partials: no sparse rebuild) and ∂f/∂p from `_CoreSens.fp`. The current's
# derivative follows the same flux-form reading as the current itself (dense-output
# differences of s at node 0, the vertex rule, the t = 0 convention). The mesh,
# reversible_k0 and the tolerances are held at the run's values: these are the sensitivities
# of the discrete model the run integrates.
#
# Keys (lab units, the value the key holds; mechanism.param_keys, fit.AREA_KEY): D.all,
# D.<sp> (cm²/s), ET<i>.E0 (V), ET<i>.k0 (cm/s), ET<i>.alpha, C<i>.k, C<i>.kb (s⁻¹),
# S.Ru_ohm (Ω), S.c_mM (mM: every bulk species scaled, as the spec's with_value), E.area_mm2
# (planar), Cdl_uF (µF), and every key a caller's block owns. ∂y₀/∂p by rebuilding
# the start state at p ± δ; an index-1 row's s is made consistent by one linear
# solve at every leg's start. A key the core does not own is reported unanswered, never
# guessed; a corrector that failed on any step leaves every key unanswered (the fit then
# differences those columns).
#
# Also covered:
# - jumps: s is continuous through a jump on the ODE E_eff row (the outputs read by
#   Kirchhoff's law take its derivative, −s_ξ/R_u); index-1 rows are re-solved at every
#   leg; node 0 projected onto index-2 rows at a jump without R_u maps s by the projection's
#   derivative (implicit function of g(c₀⁻ + S·ξ/vol₀) = 0: s_ξ = −(Z·S/vol₀)⁻¹(Z·s_c +
#   G_z·s_z + g_p)), its charge F·fe·s_ξ into q_F; index-2 multipliers' s is carried and
#   absorbed by the corrector, as their own value would be without REINIT;
# - exact holds (`_AffineSens`): s' = A·s + F(y), F = ∂f/∂p affine in y on the hold, by the
#   leg's own Talbot rule on one factorisation per node (y's solve, then s's p columns);
#   two rules compared at the leg's end, as for y (SENS_EXACT_TOL); the reduced legs of
#   Nernst rows answer no key;
# - a caller's block: the keys it owns, found by probing its dparams once with every row
#   at 1.0 (a row left at 1.0 is not owned; no interface change); its start state
#   and the electrons' own dependence on p from `sens_block` (the block rebuilt at p ± δ);
#   its sampled current differentiated as read: F·[d/dt(∇electrons·s_z + ∂electrons/
#   ∂p) + flux_electrons·∂flux/∂p], the time derivative by the same dense differences (or
#   the exact hold's derivative); a block with algebraic rows answers no key;
# - the charges (Sensitivities.charge_at, the ChargeReader's layout) and the programme's
#   observations (Sensitivities.observe: windows, points, differences, charges: linear in
#   them).
SENS_REBUILD_STEP = 1e-6  # relative (absolute in V for E0) step of the ∂y₀/∂p rebuild
CDL_KEY = "Cdl_uF"  # fit.CAPACITANCE
SENS_AREA_KEY = "E.area_mm2"  # fit.AREA_KEY
MM2_TO_M2 = 1e-6
UF_TO_F = 1e-6
# relative step of the differences of electrons(z) along s and in p, taken on a
# time difference of the states (the sampled rule's), not before it: exact for an affine
# electrons() (the layers' and films', Γ·N·x), O(step²) otherwise. A step of 1e-6 left the
# round-off of each value, ~1e-10 of the electrons, against a time difference ~1e-7 of them:
# 1.6e-4 of a layer's ∂i/∂Γ (which is i/Γ exactly); at 1e-3 that is ~1e-7
SENS_DIR_STEP = 1e-3
# largest disagreement of the TALBOT_N and TALBOT_CHECK_N rules on s at the exact holds'
# ends, relative to each column's largest |s| at those ends over the run (one hold's own |s|
# is no scale: a layer at equilibrium far from E⁰ holds s ~ 0, where the rules' round-off
# failed 66 of 240 holds against it; up to 3e-8 of a hold's own |s| was seen on a BV
# staircase), 100× below the sensitivities' accuracy bound, 1e-4 of each column's maximum
SENS_EXACT_TOL = 1e-6
# up to this many propagated states, an exact hold's ∂f/∂p is taken as a matrix once (n_c + 1
# evaluations) instead of two evaluations per Talbot node and time (a layer alone: ×9 the
# plain run's time on a 240-step staircase otherwise)
SENS_DENSE_P = 32
# the absolute floor of `_affine_forcing`'s probe, so that a state at 0 is probed too
SENS_PROBE_FLOOR = 1e-12
SENS_PROBE_SEED = 20261215  # the generic probe direction's fixed pseudo-random factors


@dataclass
class Sensitivities:
    """∂current/∂key at the output times (SimResult.sens).

    keys: the answered keys, in the order asked; current (n_t, len(keys)), A per unit of
    each key's value (lab units, module comment above); unanswered: key → reason; stats:
    the corrector's counters (integrators.SensitivityHook) over the run, and the exact
    holds'. faradaic: ∂(the faradaic current)/∂key (n_t, p); boundary: the caller's
    block's (SimResult.current_boundary), None without one; charge_at: with `charge`,
    ∂[q_F, q_B, q_C]/∂key (`charges(tq, leg, left)` → (3, n, p)), else None.
    boundary_states: ∂(SimResult.boundary_states)/∂key (n_t, m, p) with a caller's block
    (a deviation layer's average is read from its states), else None.
    """

    keys: tuple[str, ...]
    current: np.ndarray
    unanswered: dict[str, str]
    stats: dict = field(default_factory=dict)
    faradaic: np.ndarray | None = None
    boundary: np.ndarray | None = None
    charge_at: object | None = None
    boundary_states: np.ndarray | None = None

    def routed(self, current: np.ndarray, counts: dict | None) -> Sensitivities:
        """These sensitivities for a route's own current (a layer's, film's or
        mixed model's average, a staircase's or pulse's data): `current` (n, p) in place of
        the core's, the parts the route has consumed dropped, and the plain run's
        integrator counts (SimResult.metadata["integrator"]) kept in stats["integrator"]
        for the fit's counted cost."""
        stats = {**self.stats, "integrator": dict(counts or {})}
        return Sensitivities(self.keys, np.asarray(current, float), dict(self.unanswered),
                             stats)  # fmt: skip

    def observe(self, sim, rows, quantity: str = "total") -> np.ndarray:
        """∂(programme.observe(sim, rows, quantity))/∂key, (n_rows, p): the observations
        are linear in the charges and the sampled currents, so each column is observed on
        the run's own layout (sim: the SimResult these sensitivities came with)."""
        from . import programme as pg  # programme imports this module lazily too

        out = np.zeros((len(rows), len(self.keys)))
        for j in range(len(self.keys)):
            out[:, j] = pg.observe(_SensView(sim, self, j), rows, quantity)
        return out


class _SensView:
    """One sensitivity column shaped as the SimResult programme.observe reads."""

    def __init__(self, sim, sens: Sensitivities, j: int):
        self.time, self.out_legs = sim.time, sim.out_legs
        self.current = sens.current[:, j]
        self.current_faradaic = None if sens.faradaic is None else sens.faradaic[:, j]
        self.current_boundary = None if sens.boundary is None else sens.boundary[:, j]
        self.charge_at = None if sens.charge_at is None else _ColumnCharges(sens.charge_at, j)


class _ColumnCharges:
    """Column j of a _SensCharges, as a ChargeReader."""

    def __init__(self, sc, j: int):
        self.sc, self.j = sc, j

    def charges(self, tq, leg=None, left: bool = False, start: bool = False) -> np.ndarray:
        """(3, n): ∂[q_F, q_B, q_C]/∂key_j."""
        return self.sc.charges(tq, leg, left, start)[:, :, self.j]

    def __call__(self, tq) -> np.ndarray:
        """∂[q_F, q_B]/∂key_j (the programme's start read as q(0⁻), as ChargeReader's)."""
        return self.charges(tq, start=True)[:2]


class _SensCharges:
    """∂[q_F, q_B, q_C]/∂key of a run with `charge` (Sensitivities.charge_at): the charge
    rows of s per leg, and q_C = C·(E_eff − E_start) differentiated (C·s_ξ behind R_u with
    C > 0; the C_dl key's own (E_eff − E_start)). Times and legs as ChargeReader's."""

    def __init__(self, reader: ChargeReader, legs, iq, ie, ode, c_row, cdl_col):
        self.reader, self.legs = reader, legs
        self.iq, self.ie, self.ode, self.c_row, self.cdl_col = iq, ie, ode, c_row, cdl_col

    def charges(self, tq, leg=None, left: bool = False, start: bool = False) -> np.ndarray:
        """(3, n, p) at the times tq (ChargeReader.charges' `leg`, `left` and `start`)."""
        tq = np.atleast_1d(np.asarray(tq, float))
        which = self.reader._legs_checked(tq, leg)
        p = self.legs[0](np.array([self.reader.segs[0][0]])).shape[1] if self.legs else 0
        out = np.zeros((3, tq.size, p))
        segs = self.reader.segs
        for j in np.unique(which):
            sel = np.flatnonzero(which == j)
            before = _reads_before(tq[sel], segs, j, left, start)
            if np.any(before) and j > 0:
                end = np.full(int(before.sum()), segs[j - 1][1])
                out[:, sel[before]] = self._in_leg(j - 1, end)
            if np.any(~before):
                out[:, sel[~before]] = self._in_leg(j, tq[sel[~before]])
        return out

    def _in_leg(self, j: int, t: np.ndarray) -> np.ndarray:
        """(3, n, p) inside leg j."""
        t0, t1, e0, slope = self.reader.segs[j]
        t = np.clip(t, t0, t1)
        s = self.legs[j](t)  # (n_y, p, n)
        q_f, q_b = s[self.iq].T, s[self.iq + 1].T
        q_c = self.c_row * s[self.ie].T if self.ode else np.zeros_like(q_f)
        if self.cdl_col is not None:
            if self.ode:
                e_eff = e0 + self.reader.dense[j](t)[2]
            else:
                e_eff = e0 + slope * (t - t0)
            q_c[:, self.cdl_col] += UF_TO_F * (e_eff - self.reader.E_start)
        return np.stack([q_f, q_b, q_c])


class _Columns:
    """Some columns of a leg's s(t) (a column dropped after the run)."""

    def __init__(self, leg, keep: np.ndarray):
        self.leg, self.keep = leg, keep

    def __call__(self, t) -> np.ndarray:
        """s (n_y, p_kept, n)."""
        return self.leg(t)[:, self.keep]


class _SensDense:
    """A leg's s(t) from the hook's records: (n_y, p, k) at k times (s, absolute)."""

    def __init__(self, ts, interpolants, shape, offset=0.0):
        self.dense = OdeSolution(np.asarray(ts, float), list(interpolants))
        self.shape, self.offset = shape, offset

    def __call__(self, t) -> np.ndarray:
        """s at the times t (1-D)."""
        t = np.atleast_1d(np.asarray(t, float)) - self.offset
        return np.asarray(self.dense(t)).reshape(self.shape + (t.size,))


class _AffineSens:
    """s on an exact hold (module comment): s' = A·s + F(y) with F = ∂f/∂p, affine
    in y as f is, on the leg's Talbot contour. In the Laplace variable of the leg's rule,
    s̃(z) = (z − τA)⁻¹(s₀ + τ·(P·(ỹ − y₀/z) + F(y₀)/z)), ỹ = (z − τA)⁻¹(y₀ + τb/z) y's
    own node value and P·u = F(y₀ + u) − F(y₀) (real and imaginary parts separately); the
    charge rows ride along as the leg's do. One banded factorisation per node serves y's
    solve and s's p columns."""

    def __init__(self, leg: propagate.AffineLeg, s0: np.ndarray, F: Callable):
        self.leg, self.s0, self.F = leg, np.array(s0, float), F
        self.n_c = leg.n_c
        self.F0 = F(leg.y0)
        self.cache = {leg.t0: self.s0}
        self.P = None
        if self.n_c <= SENS_DENSE_P:  # a few states (a layer alone): P once, by columns
            unit = np.zeros(leg.y0.size)
            cols = []
            for i in range(self.n_c):
                unit[:] = 0.0
                unit[i] = 1.0
                cols.append(F(leg.y0 + unit) - self.F0)
            self.P = np.stack(cols, axis=-1)  # (n_y, p, n_c)

    def _lin(self, u: np.ndarray) -> np.ndarray:
        """P·u for a complex perturbation u of the propagated rows."""
        if self.P is not None:
            return self.P @ u
        n_c = self.n_c
        yr, yi = self.leg.y0.copy(), self.leg.y0.copy()
        yr[:n_c] += u.real
        yi[:n_c] += u.imag
        return (self.F(yr) - self.F0) + 1j * (self.F(yi) - self.F0)

    def _at(self, tau: float, n: int) -> np.ndarray:
        """s (n_y, p) at t0 + τ with the n-point rule."""
        if tau == 0.0:
            return self.s0.copy()
        leg, n_c = self.leg, self.n_c
        z, w = propagate.talbot(n)
        lo, up = leg.bands
        c0 = leg.y0[:n_c]
        sc0, sq0 = self.s0[:n_c], self.s0[n_c:]
        out = np.zeros(self.s0.shape)
        base = np.zeros((2 * lo + up + 1, n_c), complex)
        base[lo:] = -tau * leg.ab
        for zk, wk in zip(z, w):
            ab = base.copy()
            ab[lo + up] += zk
            lu, piv, info = zgbtrf(ab, lo, up)
            if info != 0:
                return np.full(self.s0.shape, np.nan)
            v = zgbtrs(lu, lo, up, (c0 + (tau / zk) * leg.b)[:, None], piv)[0][:, 0]
            g = self._lin(v - c0 / zk) + self.F0 / zk  # L[F(y)] at this node, / τ
            ws = zgbtrs(lu, lo, up, sc0 + tau * g[:n_c], piv)[0]
            we = wk * np.exp(zk)
            out[:n_c] += 2.0 * np.real(we * ws)
            if sq0.size:
                xq = (sq0 + tau * (leg.C @ ws) + tau * g[n_c:]) / zk
                out[n_c:] += 2.0 * np.real(we * xq)
        return out

    def check(self) -> tuple[np.ndarray, np.ndarray]:
        """(s at the leg's end, the two rules' largest disagreement on the propagated rows,
        per column; NaN where a rule failed)."""
        tau = self.leg.t1 - self.leg.t0
        s = self._at(tau, propagate.TALBOT_N)
        s2 = self._at(tau, propagate.TALBOT_CHECK_N)
        n = self.n_c
        err = np.max(np.abs(s[:n] - s2[:n]), axis=0) if n else np.zeros(s.shape[1])
        self.cache[self.leg.t1] = s
        return s, err

    def __call__(self, t) -> np.ndarray:
        """s (n_y, p, n) at times t inside the leg."""
        tt = np.atleast_1d(np.asarray(t, float))
        out = np.empty(self.s0.shape + (tt.size,))
        for k, tk in enumerate(tt):
            tk = min(max(float(tk), self.leg.t0), self.leg.t1)
            hit = self.cache.get(tk)
            if hit is None:
                hit = self._at(tk - self.leg.t0, propagate.TALBOT_N)
                if len(self.cache) >= propagate.CACHE_TIMES:
                    del self.cache[next(k for k in self.cache
                                        if k not in (self.leg.t0, self.leg.t1))]  # fmt: skip
                self.cache[tk] = hit
            out[..., k] = hit
        return out

    def derivative(self, t) -> np.ndarray:
        """ds/dt (n_y, p, n) at times t inside the leg: A·s + F(y), exact."""
        tt = np.atleast_1d(np.asarray(t, float))
        leg, n_c = self.leg, self.n_c
        s = self(tt)
        y = propagate.AffineLeg.__call__(leg, tt)
        out = np.empty_like(s)
        lo, up = leg.bands
        for i in range(tt.size):
            sc = s[:n_c, :, i]
            acc = np.zeros_like(sc)
            for k in range(-lo, up + 1):  # band row up − k holds A[i, i + k]
                row = leg.ab[up - k]
                if k >= 0:
                    acc[: n_c - k] += row[k:, None] * sc[k:]
                else:
                    acc[-k:] += row[: n_c + k, None] * sc[: n_c + k]
            f = (self.F(y[:, i]) if self.P is None
                 else self.F0 + self.P @ (y[:n_c, i] - leg.y0[:n_c]))  # fmt: skip
            out[:n_c, :, i] = acc + f[:n_c]
            out[n_c:, :, i] = leg.C @ sc + f[n_c:]
        return out


class _ReducedSens:
    """s on an exact hold whose node-0 Nernst rows were eliminated (propagate.ReducedLeg).
    The constraint 0 = G·x + γ(p) gives G·s_x + g_p(x) = 0, and on the hold
    G·ṡ_x + G_p·ẋ = 0, so s_r = R·s_x − (G·B)⁻¹(G·f_p,x + G_p·ẋ) and s_x' = (A_xx + B·R)·s_x
    + Φ(x), Φ = f_p,x − B·(G·B)⁻¹(G·f_p,x + G_p·ẋ): the reduced leg's own affine form,
    forced by Φ (affine in x), propagated by _AffineSens; read back with s_r inserted. B, G
    from the hold's Jacobian, as _reduce_index2 takes them."""

    def __init__(self, leg: propagate.ReducedLeg, s0: np.ndarray, F: Callable, A):
        A = sparse.csr_matrix(A)
        keep, alg = leg.keep, leg.alg
        self.leg, self.keep, self.alg = leg, keep, alg
        B = A[keep][:, alg].toarray()
        G = A[alg][:, keep].toarray()
        self.B, self.G = B, G
        self.S_inv = np.linalg.inv(G @ B)
        self.F = F
        self.y0 = leg.lift(leg.y0)
        self.Fa0 = F(self.y0)[alg]
        self.inner = _AffineSens(leg, np.asarray(s0)[keep], self._phi)

    def _xdot(self, x: np.ndarray) -> np.ndarray:
        """ẋ of the reduced leg at x: the band and b on the propagated rows, C·x + d on the
        charges (AffineLeg's own form)."""
        leg = self.leg
        n_c = leg.n_c
        lo, up = leg.bands
        xc = x[:n_c]
        out = np.empty(x.size)
        acc = leg.b.copy()
        for k in range(-lo, up + 1):
            row = leg.ab[up - k]
            if k >= 0:
                acc[: n_c - k] += row[k:] * xc[k:]
            else:
                acc[-k:] += row[: n_c + k] * xc[: n_c + k]
        out[:n_c] = acc
        out[n_c:] = leg.C @ xc + leg.d
        return out

    def _sigma(self, x: np.ndarray):
        """(f_p at y(x) on the kept rows, (G·B)⁻¹(G·f_p,x + G_p·ẋ)) at the reduced state x."""
        f = self.F(self.leg.lift(x))
        fk = f[self.keep]
        u = np.zeros(self.y0.size)
        u[self.keep] = self._xdot(x)
        gp = self.F(self.y0 + u)[self.alg] - self.Fa0  # G_p·ẋ (the constraint rows' p-part)
        return fk, self.S_inv @ (self.G @ fk + gp)

    def _phi(self, x: np.ndarray) -> np.ndarray:
        """The forcing Φ(x) of s_x."""
        fk, sig = self._sigma(x)
        return fk - self.B @ sig

    def _lift(self, sx: np.ndarray, x: np.ndarray) -> np.ndarray:
        """s (n_y, p) from s_x and x."""
        out = np.empty((self.y0.size, sx.shape[1]))
        out[self.keep] = sx
        out[self.alg] = self.leg.R @ sx - self._sigma(x)[1]
        return out

    def check(self) -> tuple[np.ndarray, np.ndarray]:
        """_AffineSens.check on s_x, read back."""
        sx, err = self.inner.check()
        x = propagate.AffineLeg.__call__(self.leg, self.leg.t1)
        return self._lift(sx, x), err

    def __call__(self, t) -> np.ndarray:
        """s (n_y, p, n) at times t inside the leg."""
        tt = np.atleast_1d(np.asarray(t, float))
        sx = self.inner(tt)
        x = propagate.AffineLeg.__call__(self.leg, tt)
        return np.stack([self._lift(sx[..., i], x[:, i]) for i in range(tt.size)], axis=-1)

    def derivative(self, t) -> np.ndarray:
        """ds/dt (n_y, p, n): exact on the kept rows; R·ṡ_x on the multipliers' (which no
        reading takes: the current reads node 0 in flux form)."""
        ds = self.inner.derivative(t)
        out = np.empty((self.y0.size,) + ds.shape[1:])
        out[self.keep] = ds
        out[self.alg] = np.einsum("kx,xpn->kpn", self.leg.R, ds)
        return out


def _same_pattern(a: BlockPattern, b: BlockPattern) -> bool:
    """Two block patterns alike: channels, flux_electrons and every Jacobian pattern."""
    pairs = [(a.species, b.species), (a.flux_electrons, b.flux_electrons)]
    pairs += [(x, y) for key in ("zz", "zc", "fz", "fc")
              for x, y in zip(getattr(a, key), getattr(b, key))]  # fmt: skip
    return all(np.shape(x) == np.shape(y) and np.array_equal(x, y) for x, y in pairs)


def _sens_record(hook, ts: list, interps: list) -> None:
    """Append the hook's last solver run (its steps) to a leg's record."""
    ts.extend(hook.ts if not ts else hook.ts[1:])
    interps.extend(hook.interpolants)


class _CoreSens:
    """The sensitivity side of one `_simulate_once` run (module comment above): which keys
    the core answers, the hook, ∂f/∂p at the stages, s at the outputs and the current's
    derivative. `core` holds the run's arrays and closures (built in `_simulate_once`)."""

    def __init__(self, keys, core: dict):
        keys = tuple(keys)
        if len(set(keys)) != len(keys):
            raise ValueError("sens_keys must not repeat a key")
        self.asked, self.c = keys, core
        self.unanswered: dict[str, str] = {}
        self.hook = None
        self.user_keys: set[str] = set()
        self.exact_legs = self.exact_fail = self.reduced_legs = 0
        why = self._unsupported()
        if why is not None:
            self.unanswered = {k: why for k in keys}
            self.keys: tuple[str, ...] = ()
            return
        user_why = self._probe(keys)
        kinds = {}
        for key in keys:
            kind = self._classify(key, user_why)
            if isinstance(kind, str):
                self.unanswered[key] = kind
            else:
                kinds[key] = kind
        self.keys = tuple(k for k in keys if k in kinds)
        self.kinds = [kinds[k] for k in self.keys]
        if not self.keys:
            return
        c = self.c
        s0 = self._s0()  # drops the keys whose rebuild fails
        self._prepare()  # likewise
        s0 = s0[:, [j for j, k in enumerate(self._s0_keys) if k in self.keys]]
        if not self.keys:
            return
        self.hook = integrators.SensitivityHook(s0, self._no_fp, jac=self._no_fp)
        n_t = c["n_t"]
        p = len(self.keys)
        self.s_out = np.zeros((n_t, c["n_y"], p))
        self.ds_out = np.zeros((n_t, c["n_y"], p))  # dense differences (node 0, E_eff)
        self.de_out = np.zeros((n_t, p))  # d/dt of the block's electrons' derivative
        self.dense = None  # the current leg's s(t)
        self.prev = None  # the previous leg's
        self.legs = []  # every leg's s(t), for the charges
        self.first = True
        self.exact_err = np.zeros(p)  # the exact holds' rules' disagreement on s, per key
        self.exact_size = np.zeros(p)  # ... and the largest |s| at their ends

    # ------------------------------------------------------------------ scope
    def _unsupported(self) -> str | None:
        """Why this run is outside the scope (every key unanswered), or None."""
        c = self.c
        user = c["user"]
        checks = [
            (c["integrator"] == "BDF", "BDF runs no sensitivities (MassMatrixRadau only)"),
            (user is not None and bool(np.any(np.asarray(user.algebraic))),
             "a caller's block with algebraic rows (no sensitivities through its constraints)"),
            (c["series"] is not None, "a series element (no sensitivities)"),
            (c["law"] is not None, "an R_u law (no sensitivities)"),
            (c["g_p"] != 0.0, "R_p (no sensitivities)"),
            (c["n_rho"] > 0, "equilibrium rows (no sensitivities)"),
            (c["root"], "the Kirchhoff root at C = 0 (no sensitivities; the row has them)"),
            (c["ns"] == 0 and user is None, "no dissolved species and no block"),
            (not c["flux_form"], "the transfers' rate form (a cycle whose counts do not close)"),
        ]  # fmt: skip
        for bad, why in checks:
            if bad:
                return why
        return None

    def _probe(self, keys) -> str | None:
        """The keys the caller's block owns: its dparams once at the start, every
        row prefilled with 1.0; a row it changed is owned (a non-finite one is not). Returns
        why it owns none, or None."""
        c = self.c
        user = c["user"]
        if user is None:
            return None
        iz, mu = c["iz"], c["m_user"]
        pt = ParamTerms(keys, mu, len(user.pattern.species))
        pt.dz[:], pt.flux[:], pt.current[:] = 1.0, 1.0, 1.0
        y0 = c["y0"]
        try:
            got = user.dparams(c["t_first"], c["E_start"], y0[: c["ns"]], y0[iz : iz + mu], pt)
        except Exception as err:  # noqa: BLE001 - a probe: the block's error costs its keys
            return f"the caller's block's dparams raised {type(err).__name__}: {err}"
        if not got:
            return "the caller's block's dparams gives none (False)"
        for q, key in enumerate(keys):
            rows = np.concatenate([pt.dz[q], pt.flux[q], [pt.current[q]]])
            if np.all(rows == 1.0):
                continue
            if np.all(np.isfinite(rows)):
                self.user_keys.add(key)
        return None

    def _classify(self, key: str, user_why: str | None):
        """(kind, data) for a key the core or the caller's block answers, else the reason."""
        core = self._classify_core(key)
        if key not in self.user_keys:
            if isinstance(core, str) and self.c["user"] is not None:
                why = user_why or "not owned by the caller's block (its dparams probe)"
                return f"{core}; {why}"
            return core
        if self.c["sens_block"] is None:
            return (f"{key}: the caller's block owns it, but no sens_block rebuilds the block "
                    "at p ± δ (its start state and electrons)")  # fmt: skip
        if isinstance(core, str):
            return ("block", {"core": False, "user": True})
        if core[0] == "block":
            return ("block", {"core": True, "user": True})
        return f"{key}: owned by the core and by the caller's block (not added up)"

    def _classify_core(self, key: str):
        """(kind, data) for a key the core answers, else the reason (a str)."""
        c = self.c
        spec = c["spec"]
        kind, _, attr = key.partition(".")
        if key == CDL_KEY:
            if c["alg_row"]:
                return "C_dl at 0 behind R_u (the algebraic E_eff row): no derivative there"
            return ("cdl", None)
        if key == SENS_AREA_KEY:
            if c["geometry"] != "planar":
                return "the area of a non-planar electrode follows its radius"
            return ("area", None)
        if key == "S.Ru_ohm":
            if c["resistance_given"]:
                return "R_u given as a resistance element, not spec.Ru_ohm (the key's)"
            if not c["erow"]:
                return "R_u = 0: no Kirchhoff row to differentiate"
            return ("ru", None)
        if key == "S.c_mM":
            if c["ns"] == 0:
                return "no dissolved species"
            return ("rebuild", None)
        names = c["names"]
        if kind == "D":
            if attr == "all":
                d = [s.D_cm2_s for s in spec.species]
                if not d:
                    return "no dissolved species"
                if any(v != d[0] for v in d):
                    return "D.all at unequal D (it sets every D to one value)"
                return ("D", np.ones(len(names)))
            if attr in names:
                return ("D", (np.arange(len(names)) == names.index(attr)).astype(float))
            return f"no species {attr!r}"
        if re.fullmatch(r"ET[0-9]{1,9}", kind):  # bounded: int() refuses 4300+ digits
            j = int(kind[2:]) - 1
            if kind != f"ET{j + 1}":  # ET01: the blocks match labels by name
                return f"{key}: not a canonical key (ET{j + 1})"
            if not 0 <= j < len(spec.transfers):
                return f"no transfer {kind}"
            t = spec.transfers[j]
            if attr == "E0":
                return ("block", {"core": True, "user": False})
            if attr == "k0" and t.k0_cm_s is not None:
                return ("block", {"core": True, "user": False})
            if attr == "alpha" and t.k0_cm_s is not None and not t.marcus:
                return ("block", {"core": True, "user": False})
            return f"{key}: not a key the core answers (λ, or a reversible transfer's k0/α)"
        if re.fullmatch(r"C[0-9]{1,9}", kind) and attr in ("k", "kb"):
            j = int(kind[1:]) - 1
            if kind != f"C{j + 1}":
                return f"{key}: not a canonical key (C{j + 1})"
            if not 0 <= j < len(spec.chemistry):
                return f"no chemical step {kind}"
            if attr == "kb" and spec.chemistry[j].kind != "reversible":
                return f"{key}: an irreversible step has no kb"
            return ("chem", None)
        return f"{key}: not a key the core answers"

    # ------------------------------------------------------------------ setup
    def _spec_at(self, key: str, value: float):
        """The spec with `key` at `value`."""
        return self.c["spec"].with_value(key, value)

    def _step(self, key: str, value: float) -> float:
        """The rebuild step of a key: absolute for E0 (V), relative otherwise."""
        if key.endswith(".E0"):
            return SENS_REBUILD_STEP
        return SENS_REBUILD_STEP * abs(value) if value else SENS_REBUILD_STEP

    def _drop(self, key: str, why: str) -> None:
        """Move an answered key to the unanswered ones."""
        j = self.keys.index(key)
        self.keys = self.keys[:j] + self.keys[j + 1 :]
        self.kinds = self.kinds[:j] + self.kinds[j + 1 :]
        self.unanswered[key] = why

    def _prepare(self) -> None:
        """∂K_lin/∂k of the chemistry keys (rebuilt networks; a key whose rebuild fails or
        is not finite is dropped), the blocks' parts."""
        self.dK = {}
        for key, (kind, _) in list(zip(self.keys, self.kinds)):
            if kind != "chem":
                continue
            value = self.c["spec"].get(key)
            h = self._step(key, value)
            try:
                ends = [compile_network(*from_mechanism(self._spec_at(key, v)),
                                        check_cycles=False).K_lin
                        for v in (value + h, value - h)]  # fmt: skip
                if ends[0] is None or ends[1] is None:
                    # second-order chemistry has no constant K: no analytic column
                    self._drop(key, "second-order chemistry: no analytic column (differences)")
                    continue
                dk = (ends[0] - ends[1]) / (2 * h)
            except (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError) as err:
                self._drop(key, f"the chemistry could not be rebuilt at {key} ± δ: {err}")
                continue
            if not np.all(np.isfinite(dk)):
                self._drop(key, f"the chemistry rebuilt at {key} ± δ is not finite")
                continue
            self.dK[key] = dk
        self.any_block = any(kind == "block" for kind, _ in self.kinds)
        c = self.c
        iz, iw, chans = c["iz"], c["iw"], c["chans"]
        # (block, (a, e) of its states in y, its channels' species, owner): the transfers,
        # then the boundary's parts (the caller's, the Nernst rows'), each asked dparams
        self.parts = [(c["transfer"], (iz, iz), chans[0], "core")]
        b = c["boundary"]
        if b is not None:
            if isinstance(b, NodeZeroBlock):
                mu, ku = b.m_user, b.k_user
                if b.user is not None:
                    self.parts.append((b.user, (iz, iz + mu), chans[-1][:ku], "user"))
                self.parts.append((b.nernst, (iz + mu, iw), chans[-1][ku:], "core"))
            else:
                self.parts.append((b, (iz, iw), chans[-1], "user"))

    def _y0_of(self, spec) -> np.ndarray:
        """The start state the core builds (bulk, at rest behind R_u, the caller's block's
        start on that bulk, node 0 projected onto the Nernst rows at E_start), for a spec
        with one key moved."""
        c = self.c
        compiled = compile_network(*from_mechanism(spec), check_cycles=False)
        c_b = compiled.equilibrium_bulk(np.array([s.c_mM for s in spec.species], float))
        if c["ohmic"] and spec.transfers:
            c_b = _at_rest(spec, compiled, c_b, c["E_start"])
        y = c["y0"].copy()
        y[: c["n_c"]] = np.tile(c_b, c["n_x"])
        iz, mu = c["iz"], c["m_user"]
        if c["user"] is not None:
            y[iz : iz + mu] = c["user"].initial(c["E_start"], c_b)
        if c["nernst"] is not None:
            y[iz + mu : c["iw"]] = 0.0
            if np.any(c["declared"] == 2):
                trs = [spec.transfers[j] for j in c["routed"]]
                index = c["index"]
                nb = NernstBlock([(index[t.ox], index[t.red], t.E0, t.n) for t in trs],
                                 c["nernst"].r_atol, labels=c["nernst"].labels,
                                 f=spec.f)  # fmt: skip
                bnd = NodeZeroBlock(c["user"], nb)
                tm = BoundaryTerms(bnd.pattern, bnd.size)
                y, _, q0, q0_user = _project_node0(
                    bnd, tm, c["declared"], y, c["segs"][0][0], c["E_start"], c["ns"], iz,
                    c["iw"], c["vol"][0], c["chans"][-1], parts=np.arange(bnd.size) < mu,
                )  # fmt: skip
                if not c["ohmic"] and c["charge"]:
                    # the core counts this projection's charge without R_u: set, not added,
                    # since y is a copy of the core's y₀, whose q rows hold it already
                    y[c["iq"]] = c["area"] * q0
                    y[c["iq"] + 1] = c["area"] * q0_user
        return y

    def _s0(self) -> np.ndarray:
        """∂y₀/∂p (n_y, p) over the keys as they are on entry (`_s0_keys`): rebuilt at
        p ± δ for the keys that move the start state (the core's by the spec, the caller's
        block's by `sens_block`). A key whose rebuild fails (a moved E⁰ that leaves no
        equilibrium bulk) or is not finite is dropped, and every such key when the rebuild
        at p itself misses the core's start state (a core change)."""
        c = self.c
        self._s0_keys = self.keys
        self.rebuilt = {}  # user key → (block at p + h, block at p − h, h)
        s0 = np.zeros((c["n_y"], len(self.keys)))
        movers = [k for k, (kind, data) in zip(self.keys, self.kinds)
                  if kind in ("rebuild", "chem")
                  or (kind == "block" and data["core"] and k.endswith(".E0"))]  # fmt: skip
        users = [k for k, (kind, data) in zip(self.keys, self.kinds)
                 if kind == "block" and data["user"]]  # fmt: skip
        errors = (ValueError, ArithmeticError, RuntimeError, np.linalg.LinAlgError)
        scale = np.abs(c["y0"]) + c["atol_c"]
        if movers:
            try:
                base = self._y0_of(c["spec"])
            except errors:
                base = None
            if base is None or np.any(~(np.abs(base - c["y0"]) <= 1e-9 * scale)):
                for key in movers:
                    self._drop(key, "the start state could not be rebuilt as the core builds "
                                    "it (∂y₀/∂p)")  # fmt: skip
                movers = []
        for key in movers:
            j = self._s0_keys.index(key)
            value = c["spec"].get(key)
            h = self._step(key, value)
            try:
                up, down = (self._y0_of(self._spec_at(key, v)) for v in (value + h, value - h))
            except errors as err:
                self._drop(key, f"the start state could not be rebuilt at {key} ± δ: {err}")
                continue
            col = (up - down) / (2 * h)
            if not np.all(np.isfinite(col)):
                self._drop(key, f"the start state rebuilt at {key} ± δ is not finite")
                continue
            s0[:, j] = col
        iz, mu = c["iz"], c["m_user"]
        z0 = c["y0"][iz : iz + mu]
        user = c["user"]
        for key in users:
            if key not in self.keys:
                continue
            j = self._s0_keys.index(key)
            try:
                value = self._user_value(key)
                h = self._step(key, value)
                blocks = [c["sens_block"](key, v) for v in (value, value + h, value - h)]
                starts = [np.asarray(b.initial(c["E_start"], c["c_bulk"]), float)
                          for b in blocks]  # fmt: skip
            except Exception as err:  # noqa: BLE001 - the caller's rebuild: its key goes
                self._drop(key, f"sens_block could not rebuild the block at {key} ± δ: {err}")
                continue
            if any(b.size != user.size for b in blocks) or any(z.shape != z0.shape
                                                               for z in starts):  # fmt: skip
                self._drop(key, f"sens_block's block at {key} ± δ changed its size")
                continue
            if not all(_same_pattern(b.pattern, user.pattern) for b in blocks):
                # flux_electrons (or the channels) moving with p would add a term the
                # sampled current's derivative does not carry
                self._drop(key, f"the block's channels or flux_electrons move with {key}")
                continue
            if np.max(np.abs(starts[0] - z0), initial=0.0) > 1e-12 * max(
                    1.0, float(np.max(np.abs(z0), initial=0.0))):  # fmt: skip
                self._drop(key, f"sens_block's block at {key} = its value does not start "
                                "where the caller's does")  # fmt: skip
                continue
            col = (starts[1] - starts[2]) / (2 * h)
            if not np.all(np.isfinite(col)):
                self._drop(key, f"the block's start rebuilt at {key} ± δ is not finite")
                continue
            # the electrons' own dependence on p, read on time differences: a larger step
            # (SENS_DIR_STEP), as along s
            he = SENS_DIR_STEP * (1.0 if key.endswith(".E0") else (abs(value) or 1.0))
            try:
                pair = [c["sens_block"](key, v) for v in (value + he, value - he)]
            except Exception as err:  # noqa: BLE001 - as above
                self._drop(key, f"sens_block could not rebuild the block at {key} ± δ: {err}")
                continue
            s0[iz : iz + mu, j] += col
            self.rebuilt[key] = (pair[0], pair[1], he)
        if c["charge"] and any(c["q_start"]):
            # the t = 0 projection's charge is area × its charge per unit area, which the
            # area does not move: ∂q/∂A (A in mm²) is that charge per mm², as at a jump
            for j, (kind, _) in enumerate(self.kinds):
                if kind == "area" and self.keys[j] in self._s0_keys:
                    k = self._s0_keys.index(self.keys[j])
                    s0[c["iq"], k] += MM2_TO_M2 * c["q_start"][0]
                    s0[c["iq"] + 1, k] += MM2_TO_M2 * c["q_start"][1]
        return s0

    def _user_value(self, key: str) -> float:
        """The value a caller's block key holds, from `sens_block.value(key)` (the block
        interface has no accessor for a parameter's value)."""
        get = getattr(self.c["sens_block"], "value", None)
        if not callable(get):
            raise TypeError("sens_block has no value(key) (simulate's docstring)")
        return float(get(key))

    @staticmethod
    def _no_fp(t, y):
        """Placeholder until a leg binds its arguments (begin_leg)."""
        raise RuntimeError("sensitivity callback called outside a leg")

    # ------------------------------------------------------------------ stages
    def _parts_dparams(self, t, x, y):
        """Each block part's (part, ParamTerms) that gives some key at (t, E_eff = x, y)."""
        c = self.c
        out = []
        if not self.any_block:
            return out
        c0 = y[: c["ns"]]
        for part in self.parts:
            b, (a, e), ch, owner = part
            if owner == "user" and not self.user_keys:
                continue
            pt = ParamTerms(self.keys, b.size, len(ch))
            if b.dparams(t, x, c0, y[a:e], pt):
                out.append((part, pt))
        return out

    def fp(self, t, y, e0, t0, slope) -> np.ndarray:
        """∂f/∂p (n_y, p) at a stage (t, y) of the leg (e0, t0, slope)."""
        c = self.c
        ns, n_x, vol0 = c["ns"], c["n_x"], c["vol"][0]
        ie, iq = c["ie"], c["iq"]
        out = np.zeros((c["n_y"], len(self.keys)))
        e_app = e0 + slope * (t - t0)
        x = e0 + y[ie] if c["erow"] else e_app
        if c["alg_row"]:  # the algebraic row's state is the drop u = E − E_eff
            x = e_app - y[ie]
        i_dens = None
        cur = np.zeros(len(self.keys))
        cur_user = np.zeros(len(self.keys))
        for (b, (a, e), ch, owner), pt in self._parts_dparams(t, x, y):
            if len(ch) and ns:
                for q in range(len(self.keys)):
                    out[:ns, q] += np.bincount(ch, pt.flux[q], minlength=ns) / vol0
            out[a:e] += pt.dz.T
            cur += pt.current
            if owner == "user":
                cur_user += pt.current
        cur = c["area"] * cur  # A per unit of each key
        if c["erow"]:
            out[ie] -= cur / c["c_div"]
        if c["charge"]:
            out[iq] += cur
            if c["user"] is not None:  # q_B: the caller's block alone (not cur's share:
                out[iq + 1] += c["area"] * cur_user  # a shared key's parts may cancel)
        for j, (key, (kind, data)) in enumerate(zip(self.keys, self.kinds)):
            if kind == "D":
                cc = y[: c["n_c"]].reshape(n_x, ns)
                face = (c["gf"][:, None] * data[None, :] * CM2_S_TO_M2_S) * (cc[1:] - cc[:-1])
                dc = np.zeros_like(cc)
                dc[0] = face[0] / vol0
                dc[1:-1] = (face[1:] - face[:-1]) / c["vol"][1:-1, None]
                out[: c["n_c"], j] = dc.ravel()
            elif kind == "chem":
                cc = y[: c["n_c"]].reshape(n_x, ns)
                dc = np.zeros_like(cc)
                dc[:-1] = cc[:-1] @ self.dK[key].T
                out[: c["n_c"], j] = dc.ravel()
            elif kind == "ru":  # ∂(drop/R_u)/∂R_u at a fixed state: the state u, or E − x
                u_drop = y[ie] if c["alg_row"] else e_app - x
                out[ie, j] = -u_drop / c["r_u"] ** 2 / c["c_div"]
            elif kind in ("cdl", "area"):
                if i_dens is None:
                    c0 = y[:ns]
                    i_dens = sum(b.current(t, x, c0, y[a:e])[0]
                                 for b, (a, e) in zip(c["blocks"], c["spans"]))  # fmt: skip
                if kind == "area" and c["erow"]:
                    out[ie, j] = -MM2_TO_M2 * i_dens / c["c_div"]
                if kind == "area" and c["charge"]:
                    out[iq, j] = MM2_TO_M2 * i_dens
                    if c["user"] is not None:  # q_B: the caller's block's current alone
                        iz = c["iz"]
                        zu = y[iz : iz + c["m_user"]]
                        iu = c["user"].current(t, x, y[:ns], zu)[0]
                        out[iq + 1, j] = MM2_TO_M2 * iu
                if kind == "cdl" and c["ode"]:  # C·ξ' = f_E: ∂ξ'/∂C = −ξ'/C
                    f_e = ((e_app - x) / c["r_u"] - c["area"] * i_dens) / c["c_row"]
                    out[ie, j] = -UF_TO_F * f_e / c["c_row"]
        return out

    # ------------------------------------------------------------------ legs
    def begin_leg(self, y, e0, t0, slope, offset=None):
        """Bind the leg's arguments to the hook (`offset`: the leg runs in τ = t − t0,
        `_solve_local`); s on the index-1 rows consistent at every leg's start (a
        jump re-initialises them, as `consistent` does y)."""
        c = self.c
        args = (e0, t0, slope)
        off = 0.0 if offset is None else offset
        self.hook.fp = lambda t, yy: self.fp(t + off, yy, *args)
        self.hook.jac = lambda t, yy: c["stage_jac"](t + off, yy, *args)
        if offset is not None:  # a retry: the leg again from its start
            self.hook.s = self.s_leg.copy()
            self.hook.n_fail = self.fail_leg
            return
        if c["i1_rows"].size:
            rows = c["i1_rows"]
            J = sparse.csr_matrix(c["stage_jac"](t0, y, *args))
            fp = self.fp(t0, y, *args)
            s = self.hook.s
            rest = np.setdiff1d(np.arange(c["n_y"]), rows)
            rhs = J[rows][:, rest] @ s[rest] + fp[rows]
            s[rows] = np.linalg.solve(J[rows][:, rows].toarray(), -rhs)
        self.first = False
        self.s_leg = self.hook.s.copy()
        self.fail_leg = self.hook.n_fail

    def projected(self, y_pre, y, t0, e0) -> None:
        """s through node 0's projection onto the index-2 rows at a jump without R_u
        (module comment): c₀⁺ = c₀⁻ + S·ξ/vol₀ with g(c₀⁺, z; p) = 0, so s_ξ =
        −(Z·S/vol₀)⁻¹(Z·s_c + G_z·s_z + g_p); the jump's charge F·fe·ξ into q_F."""
        c = self.c
        ns, iz, iw, vol0 = c["ns"], c["iz"], c["iw"], c["vol"][0]
        b = c["boundary"]
        rows = np.flatnonzero(c["index_eff"][iz:iw] == 2)
        tm = BoundaryTerms(b.pattern, b.size)
        b.evaluate(t0, e0, y[:ns], y[iz:iw], tm, True)
        pat, chans = b.pattern, c["chans"][-1]
        k, m = rows.size, b.size
        pos = {int(j): a for a, j in enumerate(rows)}
        S = np.zeros((ns, k))
        fe = np.zeros(k)
        Z = np.zeros((k, ns))
        Gz = np.zeros((k, m))
        for a, j in enumerate(rows):
            col = np.zeros(len(pat.species))
            on = pat.fz[1] == j
            np.add.at(col, pat.fz[0][on], tm.fz[on])
            S[:, a] = np.bincount(chans, col, minlength=ns)
            fe[a] = float(pat.flux_electrons @ col)
            on = pat.zc[0] == j
            np.add.at(Z[a], chans[pat.zc[1][on]], tm.zc[on])
        for e_, (i, j) in enumerate(zip(*pat.zz)):
            if int(i) in pos:
                Gz[pos[int(i)], j] += tm.zz[e_]
        gp = np.zeros((m, len(self.keys)))
        for (_, (a, e), _, _), pt in self._parts_dparams(t0, e0, y):
            if a >= iz and e <= iw and e > a:
                gp[a - iz : e - iz] += pt.dz.T
        s = self.hook.s
        A = Z @ S / vol0
        rhs = Z @ s[:ns] + Gz @ s[iz:iw] + gp[rows]
        try:
            s_xi = np.linalg.solve(A, -rhs)
        except np.linalg.LinAlgError:
            s_xi = np.linalg.lstsq(A, -rhs, rcond=None)[0]
        s[:ns] += S @ s_xi / vol0
        if c["charge"]:
            area = c["area"]
            s[c["iq"]] += area * FARADAY * (fe @ s_xi)
            j_area = [j for j, (kind, _) in enumerate(self.kinds) if kind == "area"]
            if j_area:  # the jump's charge per unit area, times the area's own change
                xi = np.linalg.lstsq(S, vol0 * (y[:ns] - y_pre[:ns]), rcond=None)[0]
                s[c["iq"], j_area] += MM2_TO_M2 * FARADAY * float(fe @ xi)
        self.hook.s = s

    def exact_leg(self, sol, y, t0, t1, e0, slope) -> None:
        """s over an exact hold (`_AffineSens`), from the hook's s at its start; the hook
        carries s at its end to the next leg. Two rules that disagree past SENS_EXACT_TOL
        count a failure (every key then unanswered)."""
        leg = sol.sol
        F = lambda yy: self.fp(t0, yy, e0, t0, slope)  # noqa: E731
        affine = self._affine_forcing(y, t0, t1, e0, slope)
        if isinstance(leg, propagate.ReducedLeg):
            self.reduced_legs += 1  # a Nernst row's reduced hold, dearer per solve
            ex = _ReducedSens(leg, self.hook.s, F, self.c["jac"](t0, y, e0, t0, slope))
        else:
            ex = _AffineSens(leg, self.hook.s, F)
        s_end, err = ex.check()
        self.exact_legs += 1
        n = ex.n_c if isinstance(ex, _AffineSens) else ex.inner.n_c
        rows = slice(0, n) if isinstance(ex, _AffineSens) else ex.keep[:n]
        size = np.max(np.abs(s_end[rows]), axis=0, initial=0.0)
        err = np.where(affine & np.isfinite(err), err, np.inf)
        self.exact_err = np.fmax(self.exact_err, err)
        self.exact_size = np.fmax(self.exact_size, size)
        sol.sens_dense = ex
        self.hook.s = np.array(s_end, float)

    def _affine_forcing(self, y, t0, t1, e0, slope) -> np.ndarray:
        """Per key, whether ∂f/∂p is affine in y and constant in t on this hold (bool, p),
        probed as `_solve_affine` probes f: at the hold's start and middle, along two
        directions δ (AFFINE_PROBE of the state, with a floor for a state at 0: the core's
        sign pattern, and a generic one, fixed pseudo-random signs and sizes per state, so
        that no difference of states cancels in both), each with F(y + δ) + F(y − δ) =
        2F(y) and F(y + 2δ) − F(y) = 2·(F(y + δ) − F(y)), and every probe equal at both
        times, to AFFINE_TOL. Finite probes prove no affinity; they catch a forcing that is
        not affine except along measure-zero directions. A key that fails is not trusted on
        this run (a block's z' = −z + p·t, + p·z²,
        + p·(z − ½)³ at z = ½, + p·min(t, 1)·(z − ½), + p·(z₀ − z₃)² with z₀ = z₃ get wrong
        columns without this check)."""
        n = self.c["iq"]  # the propagated rows: the mesh and the block's states
        k = np.arange(y.size)
        size = np.abs(y) + float(np.max(np.abs(y[:n]), initial=0.0)) + SENS_PROBE_FLOOR
        generic = np.random.default_rng(SENS_PROBE_SEED).uniform(-1.5, 1.5, y.size)
        generic += np.where(generic >= 0, 0.5, -0.5)  # |factor| in [0.5, 2]: none at 0
        directions = []
        for factor in (np.where(k % 3 == 1, -1.0, 1.0), generic):
            d = AFFINE_PROBE * factor * size
            d[n:] = 0.0
            directions.append(d)
        ok = np.ones(len(self.keys), bool)
        base = None
        for t in (t0, 0.5 * (t0 + t1)):
            f0 = self.fp(t, y, e0, t0, slope)
            f = {"0": f0}
            for i, d in enumerate(directions):
                fp_, fm, f2 = (self.fp(t, y + c * d, e0, t0, slope) for c in (1.0, -1.0, 2.0))
                f.update({f"+{i}": fp_, f"-{i}": fm, f"2{i}": f2})
                scale = np.abs(fp_) + np.abs(fm) + np.abs(f2) + 2 * np.abs(f0)
                ok &= np.all(np.abs(fp_ + fm - 2 * f0) <= AFFINE_TOL * scale, axis=0)
                ok &= np.all(np.abs(f2 - f0 - 2 * (fp_ - f0)) <= AFFINE_TOL * scale, axis=0)
            if base is None:
                base = f
                continue
            for name in f:  # the same map at the hold's middle, every probe
                scale = np.abs(f[name]) + np.abs(base[name])
                ok &= np.all(np.abs(f[name] - base[name]) <= AFFINE_TOL * scale, axis=0)
        return ok

    def end_leg(self, sol, sel, t_out) -> None:
        """The leg's s(t) (attached by _solve_leg/_solve_local/exact_leg), and s at its
        outputs."""
        self.prev, self.dense = self.dense, sol.sens_dense
        self.legs.append(self.dense)
        if np.any(sel):
            self.s_out[sel] = np.moveaxis(self.dense(t_out[sel]), 2, 0)

    # ------------------------------------------------------------------ the block's electrons
    def _el_diff(self, za, sa, zb, sb) -> np.ndarray:
        """∂/∂p of electrons(z_b) − electrons(z_a) (p,), z the block's states and s their
        sensitivities (m, p) at the two ends: ∇electrons·s by a central difference along
        each column, and the electrons' own dependence on a caller's key (its rebuilt
        blocks), each taken on the two ends' difference (SENS_DIR_STEP)."""
        b = self.c["boundary"]
        p = sa.shape[1]
        out = np.zeros(p)
        zmax = max(float(np.max(np.abs(za), initial=0.0)), float(np.max(np.abs(zb), initial=0.0)))
        for j in range(p):
            size = max(float(np.max(np.abs(sa[:, j]), initial=0.0)),
                       float(np.max(np.abs(sb[:, j]), initial=0.0)))  # fmt: skip
            if not size > 0:
                continue
            h = SENS_DIR_STEP * max(zmax, np.finfo(float).tiny) / size
            el = b.electrons(np.column_stack([zb + h * sb[:, j], za + h * sa[:, j],
                                              zb - h * sb[:, j], za - h * sa[:, j]]))  # fmt: skip
            out[j] = ((el[0] - el[1]) - (el[2] - el[3])) / (2 * h)
        mu = self.c["m_user"]
        for key, (up, down, hk) in self.rebuilt.items():
            j = self.keys.index(key)
            zz = np.column_stack([zb[:mu], za[:mu]])
            eu, ed = up.electrons(zz), down.electrons(zz)
            out[j] += ((eu[0] - eu[1]) - (ed[0] - ed[1])) / (2 * hk)
        return out

    def leg_diffs(self, rows, ta, tb, span, back, vertex, ya, yb) -> None:
        """ds/dt at the outputs `rows` by the core's dense differences (same ta, tb, span;
        `back` the vertex rule's outputs, read on the previous leg over `vertex` = (t_a, t0));
        with a caller's block, the same differences of its electrons' derivative (ya, yb:
        the states the core differenced)."""
        sa, sb = self.dense(ta), self.dense(tb)
        if np.any(back):
            pa, pb = self.prev(np.array([vertex[0]])), self.prev(np.array([vertex[1]]))
            sa[:, :, back] = pa
            sb[:, :, back] = pb
        self.ds_out[rows] = np.moveaxis((sb - sa) / span, 2, 0)
        if self.c["user"] is not None:
            iz, iw = self.c["iz"], self.c["iw"]
            for i, r in enumerate(rows):
                de = self._el_diff(ya[iz:iw, i], sa[iz:iw, :, i], yb[iz:iw, i], sb[iz:iw, :, i])
                self.de_out[r] = de / span[i]

    def exact_diffs(self, rows, current: bool, at, y_at, dy) -> None:
        """ds/dt at the outputs `rows` of an exact hold (this leg's, or the previous one's at
        a vertex): A·s + F(y), exact; the block's electrons' derivative along (ẏ, ṡ) by the
        core's central difference in the state."""
        leg = self.dense if current else self.prev
        ds = leg.derivative(at)
        self.ds_out[rows] = np.moveaxis(ds, 2, 0)
        if self.c["user"] is None:
            return
        iz, iw = self.c["iz"], self.c["iw"]
        s = leg(at)
        for i, r in enumerate(rows):
            z, dz = y_at[iz:iw, i], dy[iz:iw, i]
            sz, dsz = s[iz:iw, :, i], ds[iz:iw, :, i]
            size = float(np.max(np.abs(dz), initial=0.0))
            h = 1e-6 * float(np.max(np.abs(z), initial=0.0)) / size if size > 0 else 1.0
            de = self._el_diff(z - h * dz, sz - h * dsz, z + h * dz, sz + h * dsz)
            self.de_out[r] = de / (2 * h)

    # ------------------------------------------------------------------ outputs
    def _block_current(self, r: dict):
        """(∂i_block/∂p, ∂i_nernst/∂p, ∂(the caller's flux at node 0)/∂p), each per output,
        for a caller's block: its sampled current F·[de + flux_electrons·flux] and the
        flux the solution reading removes, differentiated at the outputs' states."""
        c = self.c
        n_t, ns, iz, iw, ie = c["n_t"], c["ns"], c["iz"], c["iw"], c["ie"]
        b = c["boundary"]
        pat = b.pattern
        nernst = isinstance(b, NodeZeroBlock)
        ku = b.k_user if nernst else len(pat.species)
        chans = c["chans"][-1]
        tm = BoundaryTerms(pat, b.size)
        p = len(self.keys)
        blk, nern = np.zeros((n_t, p)), np.zeros((n_t, p))
        recv = np.zeros((n_t, ns, p))
        area, fe = c["area"], pat.flux_electrons
        for k in range(n_t):
            t = r["t_out"][k]
            if not t > 0:
                continue
            y, x, s = r["states"][k], r["e_eff"][k], self.s_out[k]
            b.evaluate(t, x, y[:ns], y[iz:iw], tm, True)
            sc, sz = s[:ns], s[iz:iw]
            dflux = np.zeros((len(pat.species), p))
            np.add.at(dflux, pat.fc[0], tm.fc[:, None] * sc[pat.species[pat.fc[1]]])
            np.add.at(dflux, pat.fz[0], tm.fz[:, None] * sz[pat.fz[1]])
            if c["erow"]:  # s of E_eff: s_ξ, or −s_u on the algebraic row (E reads no key)
                s_e = -s[ie] if c["alg_row"] else s[ie]
                dflux += tm.dflux_dE[:, None] * s_e[None, :]
            for (part, (a, e), ch, owner), pt in self._parts_dparams(t, x, y):
                if part is c["transfer"]:
                    continue
                off = 0 if (owner == "user" or not nernst) else ku
                dflux[off : off + len(ch)] += pt.flux.T
            blk[k] = area * FARADAY * (self.de_out[k] + fe @ dflux)
            if nernst:
                nern[k] = area * FARADAY * (fe[ku:] @ dflux[ku:])
            if ns and len(chans):
                for q in range(p):
                    recv[k, :, q] = np.bincount(chans[:ku], dflux[:ku, q], minlength=ns)
        return blk, nern, recv

    def _user_rate_current(self, r: dict) -> np.ndarray:
        """∂/∂p of the caller's block's rate current A·i(t = 0) (p,), at the start state:
        its c₀, z, E_eff and parameter partials (the t = 0 reading of the rate current)."""
        c = self.c
        user, ns, iz, mu, ie = c["user"], c["ns"], c["iz"], c["m_user"], c["ie"]
        y, x, s = r["states"][0], r["e_eff"][0], self.s_out[0]
        tm = BoundaryTerms(user.pattern, user.size)
        user.evaluate(r["t_out"][0], x, y[:ns], y[iz : iz + mu], tm, True)
        sp_ = np.asarray(user.pattern.species, int)
        s_e = -s[ie] if c["alg_row"] else s[ie]  # s of E_eff (−s_u on the algebraic row)
        out = tm.dcur_dz @ s[iz : iz + mu] + tm.dcur_dE * s_e
        if sp_.size and ns:
            out = out + tm.dcur_dc @ s[:ns][sp_]
        for (_, _, _, owner), pt in self._parts_dparams(r["t_out"][0], x, y):
            if owner == "user":
                out = out + pt.current
        out = c["area"] * out
        for j, (kind, _) in enumerate(self.kinds):
            if kind == "area":
                out[j] += MM2_TO_M2 * tm.current
        return out

    def result(self, r: dict) -> Sensitivities:
        """∂current/∂key at the outputs from the core's readings `r` (module comment)."""
        c = self.c
        n_t = c["n_t"]
        stats = {}
        if self.hook is not None:
            h = self.hook
            stats = {"steps": h.n_steps, "iterations": h.n_iter, "retries": h.n_retry,
                     "failures": h.n_fail, "stage_jacobians": h.n_jac,
                     "stage_fp": h.n_fp, "exact_legs": self.exact_legs,
                     "exact_failures": self.exact_fail, "outputs": int(n_t),
                     "reduced_legs": self.reduced_legs, "block": int(c["user"] is not None),
                     "block_keys": sum(1 for kind, data in self.kinds
                                       if kind == "block" and data["user"]),
                     }  # fmt: skip
            why = None
            if h.n_fail:
                why = (f"the sensitivity corrector did not converge on {h.n_fail} step(s): "
                       "its columns are not trusted")  # fmt: skip
            if why is None and self.exact_legs:
                bad = ~(self.exact_err <= SENS_EXACT_TOL * self.exact_size)
                self.exact_fail = int(np.sum(bad))
                stats["exact_failures"] = self.exact_fail
                for j in np.flatnonzero(bad)[::-1]:  # only those columns
                    self.s_out = np.delete(self.s_out, j, axis=2)
                    self.ds_out = np.delete(self.ds_out, j, axis=2)
                    self.de_out = np.delete(self.de_out, j, axis=1)
                    self.legs = [_Columns(leg, keep) for leg, keep in
                                 ((leg, np.delete(np.arange(len(self.keys)), j))
                                  for leg in self.legs)]  # fmt: skip
                    self._drop(self.keys[j], "the exact holds' two Talbot rules disagreed on "
                                             "this column's s: not trusted")  # fmt: skip
            if why is not None:
                for key in self.keys:
                    self.unanswered[key] = why
                self.keys, self.kinds = (), []
        unanswered = {k: self.unanswered[k] for k in self.asked if k in self.unanswered}
        if not self.keys:
            return Sensitivities((), np.zeros((n_t, 0)), unanswered, stats)
        ns, vol0, area = c["ns"], c["vol"][0], c["area"]
        p = len(self.keys)
        S, dS = self.s_out, self.ds_out
        at0 = r["at0"]
        user = c["user"]
        blk = nern = None
        if user is not None:
            blk, nern, recv = self._block_current(r)
        i_tr = np.zeros((n_t, p))
        if ns:
            cond = (c["D"] * c["gf"][0])[None, :, None]
            s0, s1 = S[:, :ns], S[:, ns : 2 * ns]
            chem = np.moveaxis(c["chemistry"](np.moveaxis(s0, 2, 1)), 1, 2)
            ds0 = dS[:, :ns].copy()
            ds0[at0] = 0.0
            chem[at0] = 0.0
            received = vol0 * (ds0 - chem) - cond * (s1 - s0)
            if user is not None:
                received -= recv
            c_now = r["c_node"]  # (n_t, 2, n_s): node 0 and node 1
            for j, (key, (kind, data)) in enumerate(zip(self.keys, self.kinds)):
                if kind == "D":
                    received[:, :, j] -= (c["gf"][0] * CM2_S_TO_M2_S * data)[None, :] * (
                        c_now[:, 1] - c_now[:, 0]
                    )
                elif kind == "chem":
                    own = c_now[:, 0] @ self.dK[key].T
                    own[at0] = 0.0
                    received[:, :, j] -= vol0 * own
            tp = r["reader"].pattern
            i_tr = area * FARADAY * np.einsum("tsp,s->tp", received[:, tp.species],
                                              tp.flux_electrons)  # fmt: skip
        faradaic = i_tr
        boundary = None
        if user is not None:
            boundary = blk - nern if isinstance(c["boundary"], NodeZeroBlock) else blk
            faradaic = faradaic + boundary
        for j, (kind, _) in enumerate(self.kinds):
            if kind == "area":  # every current read here is per unit area times A
                faradaic[:, j] += MM2_TO_M2 * r["faradaic"] / area
                if boundary is not None:
                    boundary[:, j] += MM2_TO_M2 * r["i_bnd"] / area
        faradaic[at0] = 0.0
        if boundary is not None:
            boundary[at0] = 0.0
        drop0 = r["drop0"]
        if drop0 is not None and drop0 != 0.0 and at0[0] and c["erow"]:
            # the t = 0 current behind R_u at C = 0, (E_start − E_eff(0))/R_u (a rest
            # start's, held at 0 within E_eff's error scale, has no derivative): s_u/R_u on
            # the algebraic row, whose state is the drop; −s_ξ/R_u otherwise
            s_u = S[0, c["ie"]] if c["alg_row"] else -S[0, c["ie"]]
            faradaic[0] = s_u / c["r_u"]
            for j, (kind, _) in enumerate(self.kinds):
                if kind == "ru":
                    faradaic[0, j] -= drop0 / c["r_u"]
            if boundary is not None:  # the caller's rate current there
                boundary[0] = self._user_rate_current(r)
        cur = faradaic.copy()
        if c["ode"]:
            dxi = dS[:, c["ie"]].copy()
            dxi[at0] = 0.0
            dxi[r["relaxed"]] = 0.0  # dE_eff/dt read as the leg's slope there
            cur += c["c_row"] * dxi
        for j, (kind, _) in enumerate(self.kinds):
            if kind == "cdl":
                cur[:, j] += UF_TO_F * (r["deff"] if c["ode"] else r["slopes"])
        if c["ode"] and np.any(r["kirchhoff_at"]):
            # Kirchhoff's law with the new leg's E after a jump: the current is the drop
            k = r["kirchhoff_at"]
            cur[k] = -S[k, c["ie"]] / c["r_u"]
            for j, (kind, _) in enumerate(self.kinds):
                if kind == "ru":
                    cur[k, j] -= (r["E"][k] - r["e_eff"][k]) / c["r_u"] ** 2
        charges = None
        if r["charge_at"] is not None:
            cdl = [j for j, (kind, _) in enumerate(self.kinds) if kind == "cdl"]
            charges = _SensCharges(r["charge_at"], self.legs, c["iq"], c["ie"], c["ode"],
                                   c["c_row"], cdl[0] if cdl else None)  # fmt: skip
        states = None
        if user is not None:
            states = S[:, c["iz"] : c["iz"] + c["m_user"]]
        return Sensitivities(self.keys, cur, unanswered, stats, faradaic, boundary, charges,
                             states)  # fmt: skip
