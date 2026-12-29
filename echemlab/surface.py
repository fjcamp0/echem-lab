"""
surface.py — voltammetry of redox species confined to the electrode.

Soft Potato only simulates species that diffuse in solution. A drop-cast or adsorbed
redox layer (a mediator Med, ferrocene films, redox polymers, protein films) needs a
different model, and this module is that model: specification and simulator in one place,
pure numpy/scipy, no softpotato import.

Physics, each piece with the paper its equations were read from (page renders checked,
see SURFACE_CITATIONS):

- Diffusionless layer, Butler–Volmer kinetics, Langmuir isotherm: Laviron 1979, eqs.
  (3)-(5). Reversible width 90.6/n mV; irreversible peak potentials eqs. (20)-(21), width
  62.5/(αn) mV as printed (the exact value is 2.45 RT/αnF = 62.9/(αn) mV at 25 °C). The
  reversible peak height n²F²vAΓ/4RT is the standard result for a reversible surface
  couple: Laviron 1979 uses it but does not print it (it comes from the works it cites).
- Lateral interactions (Frumkin): Laviron & Roullier 1980, eq. (3), with the four
  coefficients β, γ, λ, μ already multiplied by the total coverage θ_T. Only
  νGθ_T = λ - γ - μ + β (shape) and sθ_T = λ - γ + μ - β (shift) matter when the
  reaction is reversible (Laviron 1974, eqs. 11-19).
- Dispersion of formal potentials: a Gaussian population of independent sites with
  standard deviation σ(E0') (Clark & Bowden 1997), integrated on a uniform site grid
  (see DISPERSION_SPAN).
- Film of finite thickness d with charge transport by diffusion (D_ct): Aoki, Tokuda &
  Matsuda 1983. With equal D for every redox state (their assumption 3) the total
  concentration stays uniform, so the mean number of electrons removed per site, z,
  obeys one diffusion equation with a Dirichlet value fixed by the Nernst equation at
  the electrode and no flux at the film/solution interface. Only τ = d²/D_ct is
  identifiable from voltammetry; w = nFvτ/RT sets thin-layer (w → 0, i_p ∝ v) versus
  semi-infinite (w → ∞, i_p ∝ √v) behaviour. Charge transport physics: Andrieux &
  Savéant 1980; Daum et al. 1980.
- Film with a rate law at the electrode/film boundary: Butler–Volmer (Andrieux &
  Savéant 1980, R10) or Marcus–Hush–Chidsey, with k_s = k⁰/d in s⁻¹ (the layer's own k_s in
  the thin limit). The boundary is a conductance in series with the first cell, so the
  film carries one field per couple (k fields) and κ = k_s·τ → ∞ is the Nernstian film.
  Limits tested: Aoki (κ → ∞), Laviron (w → 0), Nicholson and Nicholson & Shain (w → ∞).
- Film with state-dependent charge transport (SurfaceModel.tau_ratio ≠ 1): one couple,
  ∂θ/∂t = ∂/∂x(D(θ)∂θ/∂x), D exponential between D_red and D_ox (Crank 1975, ch. 9; the
  law is provisional, TRANSPORT_LAWS), through the Kirchhoff potential on the same grid
  (Crank 1975, §7.2.2, eq. 7.24);
  τ_film is then τ at θ = ½. r = 1 runs the code above unchanged.
- Constant phase element in place of C_dl behind R_u: the Stieltjes
  form Q·s^α = Q(sin πα/π)∫λ^(α−1)·s/(s + λ)dλ as series R–C branches plus a lumped capacitor
  (cpe_ladder), its branch currents carried as states beside the drop on the old R_u paths (only
  the held layer classes reach them; elsewhere the ladder is a series element on the
  core's Kirchhoff row, elements.CPELadderElement); R_u in series with the CPE alone is
  cpe_series_current, checked against the Mittag-Leffler ramp (v/R)·t·E_{α,2}(−t^α/(RQ)) (Allagui et
  al. 2016).
- 1e⁻/1H⁺ square scheme of adsorbed species (SurfaceSquare): Ox/Red and HOx/HRed joined
  by Ox + H⁺ ⇌ HOx and Red + H⁺ ⇌ HRed, all four on the surface, Langmuir. Laviron
  1980, eqs. (10)-(16) (his Q/R is HOx/HRed with k_s1, α; his O/P is Ox/Red with k_s2,
  β). The cycle fixes E0'(HOx/HRed) = E0'(Ox/Red) + (RT ln10/F)(pKa_red - pKa_ox), eq.
  (30). Closed forms with the protonations at equilibrium: apparent potential E_r,
  eqs. (37), (41); apparent rate constant k_s,app for α = β = 1/2, eq. (42a) (eq. (42)
  as printed has +1/2 exponents; (40)-(41) give -1/2, as in (42a)).
- Marcus–Hush–Chidsey kinetics for one-electron couples of a layer (SurfaceCouple.lambda_eV):
  Weber & Creager 1994, eqs. (1A)-(1B), normalised as they do so that k_ox = k_red = k_s
  at E0'. ln(k_red/k_s) by the trapezoid rule on the Fermi-weighted Gaussian
  (marcus_log_kred), tabulated per λ and window; k_ox = k_red·exp(f(E - E0')) exactly.
  λ → ∞ is Butler–Volmer with α = 1/2; at |η| ≳ λ the rate levels off.

Numerics: kinetic layers and films are integrated as deviations from the equilibrium at
the instantaneous potential, and the current is dz/dt with the equilibrium part
analytic, so no rate constant multiplies a solver error (exact Nernst limit at any
overpotential). Solver steps are bounded by the narrowest peak the model can draw
(peak_scale_V); convergence under halving is tested.

Redox chain: species S0 (most reduced) ⇌ S1 ⇌ ... ⇌ Sk; couple j oxidises S(j-1) to Sj
with n_j electrons. One couple is the usual O/R layer; two couples is Med ⇌ Med•+ ⇌ Med²⁺.

Units: lab units in the dataclasses (V, s⁻¹, mol cm⁻², s), SI inside `simulate`. This
module converts its own units because it is its own engine.

Inputs:  SurfaceModel, active area (m²), Waveform (params.py), optional output times.
Outputs: SurfaceResult with time (s), potential (V), current (A, IUPAC: anodic > 0).
"""

from __future__ import annotations

import functools
import math
from dataclasses import dataclass, field, is_dataclass, replace

import numpy as np
from scipy import sparse
from scipy.integrate import solve_ivp
from scipy.interpolate import CubicSpline
from scipy.optimize import brentq
from scipy.special import expi, expit

from . import reference as refel
from .elements import (  # noqa: F401  (re-exported: the old paths and their tests)
    CPE_HISTORY_FACTOR,
    CPE_NODES_PER_DECADE,
    CPE_RESOLUTION_FACTOR,
    ConstantResistance,
    CPELadder,
    CPELadderElement,
    SeriesResistance,
    cpe_ladder,
)
from .params import Waveform

FARADAY = 96485.33212  # C mol⁻¹
GAS_CONSTANT = 8.314462618  # J mol⁻¹ K⁻¹
MOL_CM2_TO_MOL_M2 = 1e4

# νGθ_T > 2 makes E(f) non-monotonic: a first-order phase transition with hysteresis
# (Laviron 1974, p. 400 and eqs. 15, 18: width → 0, height → ∞ as νGθ_T → 2). G_LIMIT = 1.99
# bounds reversible (Nernstian) couples and the deviation path of _kinetic_layer: the
# reversible peak is then already 48 µV wide and Ψ_p = 1/(4 − 2g) = 50, i.e. 200× the
# Langmuir height (Ψ_p = 1/4 at g = 0; Laviron 1974, eq. 15); past it a reversible jump is
# not defined (6.5 % local error at g = 1.999, ks = 1 s⁻¹, former current).
# A couple with finite ks goes past it on the population law (the core's phase law,
# layers.SurfaceLayerBlock): the mean-field phase transition with metastable branches,
# up to G_PHASE_MAX (slow-scan hysteresis 311 mV at 25 °C there, so a Med film's
# g ≈ 7 fits with margin; beyond it the rate at the spinodal, ∝ e^(-g/2), hardly lets
# the layer react).
# G_MAX = 2 is the critical point itself, not a limit on finite-ks couples.
G_MAX = 2.0
G_LIMIT = 1.99
G_PHASE_MAX = 10.0
# Phase law (g > G_LIMIT): tolerances on the fractions themselves (no deviation form there),
# set by step halving (test_surface_phase.py); the core's phase block keeps them
# (SurfaceLayerBlock.rtol/atol).
PHASE_RTOL, PHASE_ATOL = 1e-9, 1e-12
# |a₁|, first zero of the Airy function Ai: the delay of a slow passage through a
# saddle-node (the jump past each spinodal) is a₁·(ε²/(2g²q·Q_s²))^(1/3) in units of
# RT/nF.
AIRY_A1 = 2.338107410459767
# Phase path: the returned current is the average over each output interval; when
# the jump's spike is narrower than this many output spacings the metadata says so.
PHASE_SPIKE_SPACINGS = 3.0
# A g > 2 layer runs staircase and CA legs on the core, flagged in the result (metadata
# "phase_constant_legs"), the CLI output (fit warnings) and the manifest. `breakpoints`
# grades ramps only: inside a hold the jump
# is driven by time, and nothing places the solver's steps on it.
PHASE_CONSTANT_LEG_FLAG = (
    "Frumkin g > 2 on constant legs (a staircase or a step): the phase switch inside a "
    "constant leg is time-driven and is not graded by `breakpoints` (ramps only), so this "
    "result is not validated on constant legs"
)
# Every surface layer (Langmuir, Frumkin at any g, chains, E0' dispersion, the square, the
# finite film; with or without R_u) returns the faradaic current averaged over each output
# interval, Δz/Δt from the state at the interval ends (_interval_average). It was first
# done for Frumkin layers (peaks of 38.2 against 6.0 F·A·Γ across g = 1.99 on a 10 mV
# grid, which a fit saw as a jump) and then extended to every layer, since Langmuir is
# Frumkin at g = 0 and a sampled Langmuir current made the curve jump by 2e-4 of i_p when
# an interaction coefficient left 0 (a fit from β = 0 stayed there). The rule belongs to
# the measurement.
# Narrowest averaging bin, as sweep (V). Inside one solver step χ comes from one smooth
# polynomial, so a difference of χ is limited by rounding (~2e-16), not by the tolerances:
# the error is ~2e-16/(nf·ΔE) of nfv, 5e-7 at 10 pV. Below that a bin is widened
# (1e-12 s apart was 23 % off, an ulp apart 0/0). 1 µV, tried first, smeared the fold
# tests' 0.5 nV grids around a 1 µV delay.
AVERAGE_MIN_BIN_V = 1e-11
# Cap on the common Butler–Volmer prefactor exp(max exponent) (see _rate_factors): at
# e^60 ≈ 1e26 times ks the populations are already at their Nernst ratio, which stays
# exact; a larger prefactor would only add stiffness.
EXP_CAP = 60.0
# E0' dispersion: uniform site grid over ±DISPERSION_SPAN σ, spaced at most RT/(4nF)
# (6.4 mV for n = 1, a quarter of the narrowest peak scale). A fixed 31-node Gauss–Hermite
# rule was 0.6 % off at σ = 100 mV and 67 % at 300 mV: its node
# spacing grows with σ while the peak it smears stays RT/nF wide.
DISPERSION_SPAN = 5.0
MIN_DISPERSION_NODES = 21
# Solver step limit, derived rather than tuned: no step may exceed 1/STEPS_PER_WIDTH of
# the narrowest peak the model can draw (peak_scale_V: RT/n_eff F × width factor), so an
# adaptive step cannot jump a peak it has not seen yet. The scale is RT/F-proportional,
# hence the same in units of the peak at any temperature. FWHM of a totally irreversible
# surface peak exp(y - e^y): 2.45 RT/(α'nF) = 62.9/(α'n) mV at 25 °C (Laviron 1979
# prints 62.5, about 0.6 % low; the constant here is the exact one).
# 4 steps per width already converge a single curve (halving: ≤ 9e-6 of i_p), but the
# step pattern then follows the parameters more erratically: the 4-scan-rate fit took 46
# optimiser rounds with 4 and 39 with 8 (16.4 s), so 8.
IRREVERSIBLE_WIDTH_RT = 2.45
STEPS_PER_WIDTH = 8.0
# A kinetic one-couple layer with interaction coefficients draws peaks narrower than the
# 2.45 RT/nF of a Langmuir layer (_kinetic_width_factor), by two mechanisms:
# - self-acceleration: a rate exponent that grows by c per unit conversion (c_red = 2(β -
#   γ), c_ox = 2(λ - μ)) runs away; the irreversible FWHM W(c)/W(0) is 0.47 at c = 2,
#   0.04 at c = 6 (_autocatalytic_width, exact in the irreversible limit);
# - truncation under repulsion (g < 0): the reverse rate catches up with the broad
#   isotherm on the forward peak's leading edge and cuts it off; FWHM·α'/2.45 measured
#   down to 0.86 at g = -4, 0.62 at -10, 0.52 at -20, 0.46 at -40 (α 0.5-0.99, k_s
#   1e-2-1e4 s⁻¹, 1 V/s), never below the leading edge's ln 2/W(0) = 0.283 (a cut at the
#   foot of an exponential rise). Bound used: 0.283 + 0.717·4/(4 + max(0, -g - 2)),
#   10-25 % below every measured point.
# The factor is floored at KINETIC_WIDTH_FLOOR (≤ 4× the steps for that class); below it
# peak_scale_V no longer bounds the narrowest peak (strong self-acceleration, c ≳ 3.2)
# and ohmic_negligible refuses (_peak_scale_bounds).
KINETIC_WIDTH_FLOOR = 0.25
TRUNCATION_G0, TRUNCATION_G_SCALE = 2.0, 4.0
KINETIC_RTOL, KINETIC_ATOL = 1e-7, 1e-11  # on the deviation d from equilibrium
FILM_RTOL = 1e-7
# Kinetic current from the rates, Σ n·R(d), where the local m = (k_ox + k_red)/(n f |v|)
# is at most this; from dz/dt above it. R(d) turns an absolute state error atol into
# m·atol of nfv (1e-7 here); dz/dt avoids that factor but cancels when x lags far behind
# a steep x_eq (slow couple, near-critical Frumkin).
RATE_FORM_MAX_M = 1e4
# Graded fine steps reach ±FRUMKIN_WINDOW_RT·RT/nF around the Frumkin centre: beyond
# |u| ≈ 3 (|c| ≈ 3 - g·tanh 1.5 ≥ 1.2) the isotherm is no longer critical.
FRUMKIN_WINDOW_RT = 4.0
FRUMKIN_MAX_ITER = 200  # bisection alone halves a ≤ 2(|g| + 1) bracket to 1e-16 in < 60
# Newton iterations before the Frumkin solvers fall back to bisection alone: under strong
# repulsion (g ≤ -10) Newton can fall into a 2-cycle that stays inside the bracket and
# shrinks it by ~1e-5 per step (λ -5, μ 5 at E0' + 0.174 V: u ≈ -2.97 ↔ 6.78), so the
# safeguard never bisects. A converging Newton takes < 10; 100 + 60 < MAX_ITER.
FRUMKIN_NEWTON_ITER = 100
# Marcus–Hush–Chidsey kinetics (Weber & Creager 1994, eqs. 1A-1B). Accepted λ, eV: 0.01 eV
# is ~0.4 kT at 25 °C, below any physical reorganisation energy. For large λ, ln(k_red/k_s)
# = -η/2 - η²/(4λ) + O(η⁴/λ³) (η, λ in kT; tested): at 100 eV that is 0.024 from
# Butler–Volmer α = ½ at ±0.5 V, and larger λ only approaches α = ½ further.
MARCUS_LAMBDA_RANGE_EV = (0.01, 100.0)
# Trapezoid step in x = (ε - ε_F)/kT. The integrand is analytic in |Im x| < π (poles of
# the Fermi function at x = ±iπ), so the rule converges as exp(-2π²/h): 7e-18 at h = 0.5.
MARCUS_QUAD_STEP = 0.5
# The log-integrand is concave with curvature ≥ 1/(2Λ), so beyond ±√(4Λ·TAIL) of its
# mode it is below e^-TAIL of the maximum (e^-45 ≈ 3e-20).
MARCUS_TAIL = 45.0
# ln(k_red/k_s) is tabulated on η in kT units at this spacing and interpolated by a cubic
# spline (error ~h⁴/384·L'''' ≈ 1e-8 in ln k, tested against direct quadrature).
MARCUS_TABLE_STEP = 0.05
MARCUS_ETA_MARGIN = 10.0  # kT beyond the largest |η| a run can reach
MARCUS_ETA_ROUND = 25.0  # table half-ranges rounded up to this, so runs share a table
# Uncompensated resistance (Roullier & Laviron 1983). With R_u > 0 the ohmic drop u = iR_u
# is a state and the double layer is charged through R_u as well. A double layer below
# OHMIC_C_FLOOR × the reversible peak pseudo-capacitance n_eff·f/4 (per FΓ) is raised to
# it: it keeps u an ODE state (with C = 0 a kinetic layer is an algebraic system) at a
# cost of that fraction of the peak current, and only adds stiffness (τ = R_u·C).
OHMIC_C_FLOOR = 1e-9
# Absolute tolerance on u, as a fraction of R_u times the current scale (n_eff f|v|/4 +
# C|v|, per FΓ): the current u/R_u then carries ≤ this × the scale of absolute error.
OHMIC_ATOL = 1e-9
# Negligible R_u (1e-3 Ω with C = 0 gave τ = R_u·C ≈ 1e-16 s,
# stiffer than Radau resolves). When the largest possible drop u_max (ohmic_bound, an
# analytic bound independent of the output times) is ≤ this × the narrowest feature
# width W_s (peak_scale_V, Frumkin narrowing included) and τ ≤ this × W_s/v, the layer
# is simulated at E_eff = E and the double layer as a pure RC circuit (exact charging
# start-up at E_start and every vertex): the potential error is ≤ 1e-6 of any peak width.
OHMIC_NEGLIGIBLE = 1e-6
# Smallest time constant τ = R_u·C kept, as a fraction of the time to sweep one peak width
# (peak_scale_V / v); a smaller C is raised to it (adds a steady charging current of
# OHMIC_TAU_MIN·W_s/R_u: whenever the drop is not negligible, ≤ 1e-6 of the bound on the
# faradaic peak; it does not bound transients, which last ~τ).
OHMIC_TAU_MIN = 1e-12
# Relative tolerance of the film behind R_u (the D(θ) path; numbers from the former
# _ohmic_film). FILM_RTOL (1e-7) left 1.8e-4 of
# i_p when a thin film sits behind a 0.24 V drop (E_eff races through the peak; measured
# against 16× the steps at rtol 1e-10); 1e-9 gives 3.4e-6 there and ≤ 1e-8 at mV drops,
# at about twice the time (0.2-0.4 s per 1.1 V cycle).
OHMIC_FILM_RTOL = 1e-9
# Newton steps of the D(θ) film's kinetic boundary root: Newton converges in a few
# from the linearised root; bisection fallbacks alone halve the [0, u_0] bracket to an ulp
# in ≤ 60.
TRANSPORT_ROOT_ITER = 80
_EPS = float(np.finfo(float).eps)
# Largest max(r, 1/r) accepted behind R_u (rule: < 3× the r = 1 film's evaluations and
# < 20 000 per cycle at the values below). Measured at 1 V/s, R_u 200 Ω,
# film starting in its slow state: 2.25× at r = 1e-2, 3.3× at 3e-3, 4.4× at 1e-3 (all
# < 12 000).
TRANSPORT_OHMIC_RATIO_MAX = 100.0

SURFACE_CITATIONS = {
    "laviron1979": "Laviron, E. J. Electroanal. Chem. 101 (1979) 19-28. "
    "https://doi.org/10.1016/S0022-0728(79)80075-3",
    "laviron1974": "Laviron, E. J. Electroanal. Chem. 52 (1974) 395-402. "
    "https://doi.org/10.1016/S0022-0728(74)80449-3",
    "laviron_roullier1980": "Laviron, E.; Roullier, L. J. Electroanal. Chem. 115 (1980) "
    "65-74. https://doi.org/10.1016/S0022-0728(80)80496-7",
    "clark_bowden1997": "Clark, R. A.; Bowden, E. F. Langmuir 13 (1997) 559-565. "
    "https://doi.org/10.1021/la960650+",
    "aoki1983": "Aoki, K.; Tokuda, K.; Matsuda, H. J. Electroanal. Chem. 146 (1983) "
    "417-424. https://doi.org/10.1016/S0022-0728(83)80601-9",
    "andrieux_saveant1980": "Andrieux, C. P.; Savéant, J.-M. J. Electroanal. Chem. 111 "
    "(1980) 377-381. https://doi.org/10.1016/S0022-0728(80)80058-1",
    "laviron1980_square": "Laviron, E. J. Electroanal. Chem. 109 (1980) 57-67. "
    "https://doi.org/10.1016/S0022-0728(80)80106-9",
    "roullier_laviron1983": "Roullier, L.; Laviron, E. J. Electroanal. Chem. 157 (1983) "
    "193-203. https://doi.org/10.1016/S0022-0728(83)80350-7",
    "weber_creager1994": "Weber, K.; Creager, S. E. Anal. Chem. 66 (1994) 3164-3172. "
    "https://doi.org/10.1021/ac00091a027",
    "scholz2005": "Scholz, F.; Schröder, U.; Gulaboski, R. Electrochemistry of Immobilized "
    "Particles and Droplets, Springer, Berlin (2005), §5.11.6, pp. 171-178. "
    "https://doi.org/10.1007/b137048",
}

# What each regime takes for granted, as data: describe() picks the groups that apply
# and fit.FitOutcome.model carries them into the app record, results.csv and manifests.
SURFACE_ASSUMPTIONS = {
    "no_ohmic": [
        "no uncompensated resistance: iR drop is not modelled, and on a layer it mimics "
        "a slow ks (fitted ks comes out too low)",
        "double-layer charging only as i_c = C_dl·dE/dt, potential-independent C_dl",
    ],
    "ohmic": [
        "uncompensated resistance R_u in series with the faradaic layer and the double "
        "layer (Roullier & Laviron 1983, eq. 4): both are driven by E - i·R_u; R_u and a "
        "slow ks shape a peak almost identically, so fit them together only with care",
        "potential-independent C_dl, one per sweep, charged through R_u; the current "
        "starts at zero at E_start (no charging current before the sweep)",
    ],
    "ohmic_film": [
        "R_u is the cell's uncompensated resistance in series with the film; charge "
        "transport inside the film is diffusion (D_ct) only, with no ohmic drop of its own "
        "(no migration term); the film's electrode boundary is at E - i·R_u",
    ],
    "common": [
        "constant total amount Γ_T: no desorption, decomposition or film loss",
        "populations start at equilibrium at E_start (no preconditioning history); a "
        "film starts uniform at that equilibrium",
    ],
    "layer": ["diffusionless layer: every site exchanges electrons directly with the electrode"],
    "reversible": ["Nernstian equilibrium at every instant"],
    "kinetic": [
        "Butler–Volmer kinetics with potential-independent α (Laviron 1979), no Marcus "
        "curvature at large overpotential",
    ],
    "marcus": [
        "Marcus–Hush–Chidsey kinetics (Weber & Creager 1994, eqs. 1A-1B): nonadiabatic "
        "one-electron transfer, Fermi–Dirac electrode states, density of states and "
        "electronic coupling independent of energy, one potential-independent "
        "reorganisation energy λ per couple",
        "k_s is the rate constant at E0' (k_ox = k_red there), the normalisation of "
        "Weber & Creager; the rate levels off at overpotentials beyond ~λ",
    ],
    "langmuir": ["Langmuir isotherm: no lateral interactions between sites"],
    "frumkin": [
        "Frumkin isotherm with coverage-independent interaction coefficients "
        "(Laviron–Roullier 1980), νGθ_T ≤ 1.99 (one phase; the phase transition at 2 is "
        "modelled only with a finite ks)",
    ],
    "frumkin_phase": [
        "Frumkin isotherm with coverage-independent interaction coefficients "
        "(Laviron–Roullier 1980), 1.99 < νGθ_T ≤ 10: a mean-field phase transition, "
        "two metastable branches and a jump past each spinodal (Laviron 1974; Scholz "
        "2005 §5.11.6, case 2); no nucleation, growth or phase boundary inside the layer",
        "one interaction parameter g sets a gap symmetric about E_c = E0' + "
        "((μ - β) + (λ - γ))·RT/nF; an asymmetric gap or a lattice term (Scholz 2005, "
        "case 3) is not representable",
        "a scan that starts inside the bistable window starts on the reactant-side "
        "branch (reduced before an anodic sweep, oxidised before a cathodic one); a "
        "start there on the product side of E_c is refused",
    ],
    "frumkin_critical": [
        "Frumkin isotherm with coverage-independent interaction coefficients "
        "(Laviron–Roullier 1980), 1.99 < νGθ_T ≤ 2: one phase at (or next to) the "
        "critical point of the phase transition (Laviron 1974), integrated as the "
        "population ODE",
    ],
    "current": [
        "the faradaic current returned is the average over each output interval (the "
        "change of the layer's or film's charge across it, so its charge is exact on any "
        "grid spaced ≥ 10 pV of sweep), not its value at the output time, as a charge- "
        "or current-integrating potentiostat reports it; the two differ by O(Δt²) inside "
        "a sweep and O(Δt) at the ends and vertices, and more where a peak is narrow "
        "against the data spacing (near νGθ_T = 2, and the jump's spike past it); the "
        "double-layer charging current is still its value at the output time; a single "
        "output time gets the instantaneous current, and an interval under 10 pV of "
        "sweep is widened to 10 pV",
    ],
    "dispersion": [
        "Gaussian distribution of E0' over independent sites, one shift per site for "
        "every couple (Clark & Bowden 1997)",
    ],
    "chain": ["consecutive one-site couples S0 ⇌ S1 ⇌ ...; no disproportionation"],
    "square": [
        "1e⁻/1H⁺ square scheme, all four states adsorbed with one Langmuir isotherm (Laviron 1980)",
        "pKa values are those of the adsorbed forms, which can differ from the solution "
        "values (Laviron 1980)",
        "buffered surface: [H⁺] = 10^-pH stays constant during the sweep",
        "protonation by H⁺ only, pseudo-first order: k_f = k_H·10^-pH, k_b = k_H·10^-pKa "
        "(buffer-mediated paths are lumped into k_H)",
    ],
    "film": [
        "equal charge-transport D_ct for every redox state (Aoki 1983, assumption 3)",
        "no flux at the film/solution interface: nothing leaves the film",
        "uniform thickness d; only τ = d²/D_ct is identified, not d or D_ct separately",
        "one-dimensional transport normal to a locally planar electrode",
    ],
    "film_nernst": ["Nernstian electrode/film boundary: no interfacial kinetics"],
    # Replaces the equal-D_ct items of "film" and "film_kinetic" when r ≠ 1
    "film_transport": [
        "charge transport D(θ) that depends on the film's local state θ (oxidised "
        "fraction): exponential between D_red (θ = 0) and D_ox (θ = 1), "
        "D(θ) = D(½)·r^-(θ - ½), r = D_red/D_ox (Crank 1975, ch. 9); the form of D(θ) is "
        "phenomenological, a provisional choice",
        "τ = d²/D(½) (the film at half oxidation); τ_red = τ·r^-½ and τ_ox = τ·r^½",
        "r is phenomenological: its fitted value does not prove a mechanism; r > 1 (reduced "
        "film faster) runs against the electronic conductivity order of Med (neutral Med "
        "insulates), and a state-dependent R_u can give the same branch asymmetry",
    ],
    "film_kinetic": [
        "rate law at the electrode/film boundary only (Andrieux & Savéant 1980); charge "
        "transport inside the film stays diffusion with one D_ct",
        "k_s = k⁰/d in s⁻¹ (the film's Laviron rate constant): k⁰ needs d from outside the "
        "voltammogram; κ = k_s·τ and the label Λ_f = κ/min(w, √w) are reported per sweep",
    ],
}

# (log-scaled, lower, upper) per parameter attribute, used by fit.py.
SURFACE_BOUNDS = {
    "Gamma": (True, 1e-14, 1e-4),  # mol cm⁻²: sub-monolayer to thick drop-cast film
    "E0": (False, -3.0, 3.0),
    "ks": (True, 1e-4, 1e6),  # s⁻¹; above ~1e6 the CV is reversible at any usual v
    "alpha": (False, 0.05, 0.95),
    # eV: outer-sphere couples sit at ~0.3-2 eV; 20 eV is already Butler–Volmer-like
    "lambda_eV": (True, 0.05, 20.0),
    "Ru_ohm": (True, 1e-3, 1e6),  # Ω: from a compensated microelectrode to a resistive film
    # Interaction coefficients × θ_T: g = λ - γ - μ + β can reach 20 by these bounds alone;
    # validate() caps it (G_LIMIT for reversible couples, G_PHASE_MAX with finite ks) and
    # fit trials past the cap get the rejection penalty.
    "beta": (False, -5.0, 5.0),
    "gamma": (False, -5.0, 5.0),
    "lambda": (False, -5.0, 5.0),
    "mu": (False, -5.0, 5.0),
    "sigma_E0": (False, 0.0, 0.15),  # V; ~5 RT/F, already a smeared-out peak
    "tau_film": (True, 1e-6, 1e4),  # s, d²/D_ct
    # τ_ox/τ_red = D_red/D_ox: three decades either way of the single-τ film
    "tau_ratio": (True, 1e-3, 1e3),
    "pKa_ox": (False, -2.0, 16.0),  # surface pKa can leave the aqueous 0-14 range
    "pKa_red": (False, -2.0, 16.0),
    # M⁻¹ s⁻¹: from slow proton transfer to well above diffusion control (~1e10), which
    # buffer-mediated protonation, lumped into k_H, can exceed.
    "kH_ox": (True, 1e-2, 1e14),
    "kH_red": (True, 1e-2, 1e14),
}
# The film_kinetic statement for a film with D(θ): the boundary is the same.
_FILM_KINETIC_TRANSPORT = (
    "rate law at the electrode/film boundary only (Andrieux & Savéant 1980); charge "
    "transport inside the film is diffusion with D(θ)"
)
LN10 = math.log(10.0)
# Accepted pH and pKa of a square: 10**±40 times k_H ≤ 1e14 stays representable (pH =
# -400 passed validation and overflowed).
SQUARE_PH_RANGE = (-20.0, 40.0)


@dataclass(frozen=True)
class SurfaceCouple:
    """One electron transfer S(j-1) ⇌ Sj + n e⁻ between surface-confined states."""

    E0: float = 0.0  # surface formal potential E0', V vs. the experiment's reference
    n: int = 1
    ks_s: float = math.inf  # standard rate constant, s⁻¹; inf = reversible (Nernstian)
    alpha: float = 0.5  # Butler–Volmer only; unused with Marcus kinetics
    # Reorganisation energy, eV: a number selects Marcus–Hush–Chidsey kinetics (Weber &
    # Creager 1994) instead of Butler–Volmer; None keeps Butler–Volmer.
    lambda_eV: float | None = None

    @property
    def reversible(self) -> bool:
        """True when the couple is in Nernstian equilibrium at every instant."""
        return self.ks_s == math.inf

    @property
    def marcus(self) -> bool:
        """True when the couple uses Marcus–Hush–Chidsey kinetics."""
        return self.lambda_eV is not None


@dataclass(frozen=True)
class SurfaceSquare:
    """1e⁻/1H⁺ square scheme on the surface: Ox/Red is couples[0], HOx/HRed is added.

    Ox + H⁺ ⇌ HOx and Red + H⁺ ⇌ HRed (Laviron 1980, Fig. 1). E0' of HOx/HRed is not a
    parameter: the free-energy cycle fixes it from E0'(Ox/Red) and the two pKa (eq. 30).
    A rate constant of +inf means "at equilibrium"; either all of ks (both couples),
    kH_ox and kH_red are infinite (reversible regime) or none is.
    """

    pH: float = 7.0  # at the surface, constant (buffered)
    pKa_ox: float = 5.0  # of HOx (Laviron's K_a1); illustrative default, not literature
    pKa_red: float = 9.0  # of HRed (K_a2)
    ks_s: float = math.inf  # HOx/HRed standard rate constant, s⁻¹ (Laviron's k_s1)
    alpha: float = 0.5
    kH_ox: float = math.inf  # Ox + H⁺ → HOx, M⁻¹ s⁻¹; k_b = kH_ox·10^-pKa_ox
    kH_red: float = math.inf  # Red + H⁺ → HRed, M⁻¹ s⁻¹

    @property
    def rates(self) -> tuple[float, float, float]:
        """ks of HOx/HRed and the two protonation rate constants."""
        return (self.ks_s, self.kH_ox, self.kH_red)


@dataclass(frozen=True)
class SurfaceModel:
    """A redox layer or film: its couples, amount, and non-ideal behaviour."""

    couples: tuple[SurfaceCouple, ...] = (SurfaceCouple(),)
    Gamma_mol_cm2: float = 1e-10  # total electroactive amount Γ_T
    # Laviron–Roullier interaction coefficients × θ_T (dimensionless); one couple only.
    beta: float = 0.0
    gamma: float = 0.0
    lam: float = 0.0
    mu: float = 0.0
    sigma_E0_V: float = 0.0  # Gaussian dispersion of every E0' (same shift for a site)
    tau_film_s: float | None = None  # d²/D_ct; None = diffusionless layer
    T_K: float = 298.15
    notes: dict = field(default_factory=dict, compare=False)
    square: SurfaceSquare | None = None  # 1e⁻/1H⁺ square scheme on couples[0]
    # Uncompensated resistance, Ω (a cell property, kept here so it travels with the model
    # into fits, fit.yaml and manifests); 0 = none.
    Ru_ohm: float = 0.0
    # Reference electrode the potentials are against (reference.py): None = not
    # declared. With RHE and a square scheme, at_pH moves every E0' with the frame.
    reference: str | None = None
    # τ_ox/τ_red = D_red/D_ox of a one-couple finite film whose charge transport
    # depends on its state, D(θ); tau_film_s is then τ at θ = ½. 1 = the plain film
    # (equal D_ct).
    tau_ratio: float = 1.0

    @property
    def reversible(self) -> bool:
        """True when every couple (and every protonation of a square) is at equilibrium."""
        rev = all(c.reversible for c in self.couples)
        if self.square is not None:
            rev = rev and all(r == math.inf for r in self.square.rates)
        return rev

    def at_pH(self, pH: float | None) -> SurfaceModel:
        """Copy at another surface pH (a pH series); unchanged without a square or pH."""
        if pH is None or self.square is None:
            return self
        model = self
        if refel.is_rhe(self.reference):
            # E0' of Ox/Red is pH-independent vs SHE, and the values typed vs RHE refer
            # to this model's own pH; vs RHE at the new pH each E0' moves by the RHE term.
            # Path-independent: at_pH(a).at_pH(b) == at_pH(b), the anchor moves with E0'.
            shift = LN10 * GAS_CONSTANT * self.T_K / FARADAY * (float(pH) - self.square.pH)
            couples = tuple(replace(c, E0=c.E0 + shift) for c in self.couples)
            model = replace(self, couples=couples)
        return replace(model, square=replace(self.square, pH=float(pH)))

    @property
    def g(self) -> float:
        """νGθ_T: > 0 attraction (narrower peak), < 0 repulsion (broader)."""
        return self.lam - self.gamma - self.mu + self.beta

    @property
    def has_interactions(self) -> bool:
        """True when any interaction coefficient is non-zero."""
        return any(v != 0.0 for v in (self.beta, self.gamma, self.lam, self.mu))

    def validate(self) -> None:
        """Raise ValueError for combinations the model does not define."""
        if not self.couples:
            raise ValueError("at least one couple is needed")
        for j, c in enumerate(self.couples, 1):
            if not isinstance(c.n, (int, np.integer)) or isinstance(c.n, bool) or c.n < 1:
                raise ValueError(f"couple {j}: n must be a positive integer")
            if not math.isfinite(c.E0):
                raise ValueError(f"couple {j}: E0 must be finite")
            if not (c.reversible or (math.isfinite(c.ks_s) and c.ks_s > 0)):
                raise ValueError(f"couple {j}: ks must be positive (or +inf for reversible)")
            if not 0 < c.alpha < 1:
                raise ValueError(f"couple {j}: alpha must lie strictly between 0 and 1")
            if c.marcus:
                self._validate_marcus(j, c)
        if len({c.reversible for c in self.couples}) > 1:
            # A mixed chain needs equilibrium constraints for the fast members; not built.
            raise ValueError(
                "mixed reversible and finite-ks couples are not supported: give every "
                "couple a finite ks (1e6 s⁻¹ behaves reversibly at usual scan rates)"
            )
        values = (self.Gamma_mol_cm2, self.sigma_E0_V, self.T_K, self.beta, self.gamma)
        if not all(math.isfinite(v) for v in (*values, self.lam, self.mu)):
            raise ValueError("Gamma, sigma_E0, T and interaction coefficients must be finite")
        if self.tau_film_s is not None and not math.isfinite(self.tau_film_s):
            raise ValueError("tau_film must be finite")
        ru = self.Ru_ohm
        if isinstance(ru, (bool, np.bool_)) or not isinstance(
            ru, (int, float, np.integer, np.floating)
        ):
            raise ValueError("Ru must be a number (Ω)")
        if not (math.isfinite(ru) and ru >= 0):
            raise ValueError("Ru must be finite and ≥ 0 Ω")
        self._validate_tau_ratio()  # after R_u's checks: it compares R_u > 0
        if self.Gamma_mol_cm2 <= 0:
            raise ValueError("Gamma must be positive")
        if self.sigma_E0_V < 0:
            raise ValueError("sigma_E0 cannot be negative")
        if self.T_K <= 0:
            raise ValueError("temperature must be positive")
        if self.has_interactions:
            if len(self.couples) > 1:
                raise ValueError("interactions are defined for a single couple only")
            if self.sigma_E0_V > 0:
                raise ValueError("interactions and E0' dispersion cannot be combined")
            if self.g > G_LIMIT * (1 + 1e-12):  # rounding of λ - γ - μ + β
                self._validate_phase()
        if self.tau_film_s is not None:
            if self.tau_film_s <= 0:
                raise ValueError("tau_film must be positive")
            if self.has_interactions or self.sigma_E0_V > 0:
                raise ValueError("the finite film model has no interactions or dispersion")
            # A finite ks puts Butler–Volmer (or Marcus) kinetics at the electrode/film
            # boundary, k_s = k⁰/d in s⁻¹
        if self.square is not None:
            self._validate_square()

    def _validate_tau_ratio(self) -> None:
        """Raise ValueError for a τ ratio the film model does not define."""
        r = self.tau_ratio
        if isinstance(r, (bool, np.bool_)) or not isinstance(
            r, (int, float, np.integer, np.floating)
        ):
            raise ValueError("tau_ratio must be a number")
        if not (math.isfinite(r) and r > 0):
            raise ValueError("tau_ratio must be finite and positive")
        if r == 1:
            return
        if self.tau_film_s is None:
            raise ValueError("tau_ratio ≠ 1 needs a finite film (tau_film)")
        if len(self.couples) != 1:
            # A chain needs a definition of the state D depends on, and with finite k_s
            # a vector nonlinear boundary; not built
            raise ValueError("tau_ratio ≠ 1 is defined for a one-couple film only")
        if self.Ru_ohm > 0 and max(r, 1.0 / r) > TRANSPORT_OHMIC_RATIO_MAX * (1 + 1e-12):
            # Measured within 3× the r = 1 evaluations only up to here
            raise ValueError(
                f"tau_ratio = {r:.4g} behind R_u > 0: supported for "
                f"{1 / TRANSPORT_OHMIC_RATIO_MAX:g} ≤ tau_ratio ≤ {TRANSPORT_OHMIC_RATIO_MAX:g} "
                "(beyond, a film starting in its slow state costs > 3× the single-τ film)"
            )

    def _validate_phase(self) -> None:
        """Raise ValueError for a layer past G_LIMIT the phase path does not define."""
        g = self.g
        if self.couples[0].reversible:
            # A reversible jump at the spinodal would need event logic of its own.
            raise ValueError(
                f"νGθ_T = {g:.6g} > {G_LIMIT} with a reversible couple: too close to the "
                "phase transition at νGθ_T = 2 (Laviron 1974), or past it. A phase "
                "transition needs finite kinetics: the reversible jump is not defined; "
                "give k_s, e.g. 1e4 s⁻¹"
            )
        if g > G_PHASE_MAX * (1 + 1e-12):
            raise ValueError(
                f"νGθ_T = {g:.6g} > {G_PHASE_MAX}: phase transition beyond the accepted "
                "range (slow-scan hysteresis above 0.31 V·n⁻¹ at 25 °C)"
            )
        # The phase law runs on the core behind R_u,
        # E_eff a smooth function of the states (index 1), the jump in the states

    def _validate_marcus(self, j: int, c: SurfaceCouple) -> None:
        """Raise ValueError for a Marcus couple the model does not define."""
        lo, hi = MARCUS_LAMBDA_RANGE_EV
        lam = c.lambda_eV
        if isinstance(lam, (bool, np.bool_)) or not isinstance(
            lam, (int, float, np.integer, np.floating)
        ):
            raise ValueError(f"couple {j}: lambda_eV must be a number (or None)")
        if not (math.isfinite(lam) and lo <= lam <= hi):
            raise ValueError(f"couple {j}: lambda_eV must lie in [{lo}, {hi}] eV")
        if c.reversible:
            raise ValueError(f"couple {j}: Marcus kinetics needs a finite ks")
        if c.n != 1:
            # Eqs. 1A-1B are for one electron; a concerted n-electron Marcus rate is not
            # what the paper derives.
            raise ValueError(f"couple {j}: Marcus kinetics is defined for n = 1 only")
        if self.has_interactions:
            raise ValueError("Marcus kinetics is not combined with Frumkin interactions")
        if self.square is not None:
            raise ValueError("Marcus kinetics is not built for the square scheme")

    def _validate_square(self) -> None:
        """Raise ValueError for a square scheme the model does not define."""
        sq = self.square
        if len(self.couples) != 1 or self.couples[0].n != 1:
            raise ValueError("the square scheme takes one 1-electron couple (Ox/Red)")
        if self.has_interactions or self.sigma_E0_V > 0 or self.tau_film_s is not None:
            raise ValueError("the square scheme has no interactions, dispersion or film")
        if not all(math.isfinite(v) for v in (sq.pH, sq.pKa_ox, sq.pKa_red)):
            raise ValueError("square: pH and both pKa must be finite")
        if not all(SQUARE_PH_RANGE[0] <= v <= SQUARE_PH_RANGE[1] for v in
                   (sq.pH, sq.pKa_ox, sq.pKa_red)):  # fmt: skip
            raise ValueError(f"square: pH and both pKa must lie in {list(SQUARE_PH_RANGE)}")
        if not 0 < sq.alpha < 1:
            raise ValueError("square: alpha of HOx/HRed must lie strictly between 0 and 1")
        for name, r in zip(("ks of HOx/HRed", "kH_ox", "kH_red"), sq.rates):
            if not (r == math.inf or (math.isfinite(r) and r > 0)):
                raise ValueError(f"square: {name} must be positive (or +inf at equilibrium)")
        flags = {self.couples[0].reversible, *(r == math.inf for r in sq.rates)}
        if len(flags) > 1:
            # Fast members would need equilibrium constraints inside the ODE; not built.
            raise ValueError(
                "square: give either every rate constant (both ks, kH_ox, kH_red) finite "
                "or all infinite; a large finite value (ks 1e6 s⁻¹, kH 1e13 M⁻¹ s⁻¹) "
                "behaves as at equilibrium"
            )

    # ------------------------------------------------------------ fitting interface
    def param_keys(self) -> list[str]:
        """Keys that act in this model's regime: 'S.Gamma', 'ET1.E0', 'ET1.ks'...

        The regime is set by the starting model: ks and alpha only for finite-ks couples
        (start from a finite ks to fit it), tau_film only for a film, interactions only
        for one couple without film or dispersion. Reversible data identify only the
        interaction combinations νGθ_T and sθ_T; adding a constant to all four
        coefficients is absorbed by ks, so fit at most two of them (e.g. beta, lambda).
        """
        film = self.tau_film_s is not None
        keys = ["S.Gamma"]
        if self.square is not None:
            keys.append("ET1.E0")
            if not self.couples[0].reversible:
                keys += ["ET1.ks", "ET1.alpha"]
            keys += ["SQ.pKa_ox", "SQ.pKa_red"]
            if self.square.ks_s != math.inf:
                keys += ["SQ.ks", "SQ.alpha", "SQ.kH_ox", "SQ.kH_red"]
            if self.Ru_ohm > 0:
                keys.append("S.Ru_ohm")
            return keys  # the pH is an input of each sweep, not a fitted parameter
        if not film and not self.has_interactions:
            keys.append("S.sigma_E0")
        for j, c in enumerate(self.couples, 1):
            keys.append(f"ET{j}.E0")
            if not c.reversible:
                # Marcus has no α: its symmetry is fixed and λ sets the curvature
                keys += [f"ET{j}.ks", f"ET{j}.lambda_eV" if c.marcus else f"ET{j}.alpha"]
        if len(self.couples) == 1 and not film and self.sigma_E0_V == 0:
            if not self.couples[0].marcus:  # Marcus with Frumkin is refused by validate()
                keys += ["S.beta", "S.gamma", "S.lambda", "S.mu"]
        if film:
            keys.append("S.tau_film")
            if len(self.couples) == 1:  # fixed unless the user frees it
                keys.append("S.tau_ratio")
        if self.Ru_ohm > 0:  # start from a measured R_u > 0 to fit it
            keys.append("S.Ru_ohm")
        return keys

    def get(self, key: str) -> float | None:
        """Current value of a fittable key, in lab units."""
        kind, _, attr = key.partition(".")
        if kind == "SQ":
            return getattr(self.square, _SQUARE_ATTR[attr])
        if kind == "S":
            return {
                "Gamma": self.Gamma_mol_cm2,
                "beta": self.beta,
                "gamma": self.gamma,
                "lambda": self.lam,
                "mu": self.mu,
                "sigma_E0": self.sigma_E0_V,
                "tau_film": self.tau_film_s,
                "tau_ratio": self.tau_ratio,
                "Ru_ohm": self.Ru_ohm,
            }[attr]
        c = self.couples[int(kind[2:]) - 1]
        return {"E0": c.E0, "ks": c.ks_s, "alpha": c.alpha, "lambda_eV": c.lambda_eV}[attr]

    def with_value(self, key: str, value: float) -> SurfaceModel:
        """Copy with one fittable key changed."""
        kind, _, attr = key.partition(".")
        if kind == "SQ":
            sq = replace(self.square, **{_SQUARE_ATTR[attr]: float(value)})
            return replace(self, square=sq)
        if kind == "S":
            name = {
                "Gamma": "Gamma_mol_cm2",
                "beta": "beta",
                "gamma": "gamma",
                "lambda": "lam",
                "mu": "mu",
                "sigma_E0": "sigma_E0_V",
                "tau_film": "tau_film_s",
                "tau_ratio": "tau_ratio",
                "Ru_ohm": "Ru_ohm",
            }[attr]
            return replace(self, **{name: float(value)})
        j = int(kind[2:]) - 1
        name = {"E0": "E0", "ks": "ks_s", "alpha": "alpha", "lambda_eV": "lambda_eV"}[attr]
        couples = list(self.couples)
        couples[j] = replace(couples[j], **{name: float(value)})
        return replace(self, couples=tuple(couples))


_SQUARE_ATTR = {
    "pKa_ox": "pKa_ox",
    "pKa_red": "pKa_red",
    "ks": "ks_s",
    "alpha": "alpha",
    "kH_ox": "kH_ox",
    "kH_red": "kH_red",
}


def square_E0_H(model: SurfaceModel) -> float:
    """E0' of HOx/HRed fixed by the cycle: E0' + (RT ln10/F)(pKa_red - pKa_ox), V.

    Laviron 1980 eq. (30), γ² = K1/K2 = K_a2/K_a1, with γ = exp[(F/2RT)(E0'_Ox/Red -
    E0'_HOx/HRed)] in this module's naming.
    """
    sq = model.square
    slope = LN10 * GAS_CONSTANT * model.T_K / FARADAY  # 59.16 mV per pH unit at 25 °C
    return model.couples[0].E0 + slope * (sq.pKa_red - sq.pKa_ox)


def _square_K(sq: SurfaceSquare) -> tuple[float, float]:
    """K1 = [HOx]/[Ox] and K2 = [HRed]/[Red] at the surface pH (Laviron eqs. 1-2)."""
    return 10.0 ** (sq.pKa_ox - sq.pH), 10.0 ** (sq.pKa_red - sq.pH)


def square_apparent_E0(model: SurfaceModel) -> float:
    """E_r: the formal potential the square shows with all equilibria fast, V.

    Laviron 1980 eqs. (37), (41): E_r = E0'(Ox/Red) + (RT/F) ln[(1 + K2)/(1 + K1)];
    slope -RT ln10/F per pH between the pKa, flat outside. Computed as log-sum-exp so
    that K up to 10^±16 neither overflows nor rounds to 1.
    """
    sq = model.square
    rt_f = GAS_CONSTANT * model.T_K / FARADAY
    log1p_k = np.logaddexp(0.0, [LN10 * (sq.pKa_red - sq.pH), LN10 * (sq.pKa_ox - sq.pH)])
    return model.couples[0].E0 + rt_f * float(log1p_k[0] - log1p_k[1])


def square_apparent_ks(model: SurfaceModel) -> float:
    """k_s,app of the square with protonations at equilibrium and α = β = 1/2, s⁻¹.

    Laviron 1980 eq. (42a), in K: k_s2·[1 + (k_s1/k_s2)(K1K2)^½]·(1 + K1)^-½·(1 + K2)^-½,
    k_s2 the Ox/Red and k_s1 the HOx/HRed constant. Eq. (42) as printed has +½ on the
    last two factors; eqs. (40)-(41) give -½ (and only -½ gives k_s1 at low pH, Fig. 3).
    """
    sq = model.square
    if model.reversible:  # inf/inf would give NaN; a reversible square is infinitely fast
        return math.inf
    if model.couples[0].alpha != 0.5 or sq.alpha != 0.5:
        raise ValueError("k_s,app is a closed form only for α = β = 1/2 (Laviron 1980)")
    k1, k2 = _square_K(sq)
    ks2, ks1 = model.couples[0].ks_s, sq.ks_s
    return ks2 * (1 + (ks1 / ks2) * math.sqrt(k1 * k2)) / math.sqrt((1 + k1) * (1 + k2))


def bounds_for(key: str) -> tuple[bool, float, float]:
    """(log-scaled, lower, upper) for a SurfaceModel key."""
    return SURFACE_BOUNDS[key.partition(".")[2]]


@dataclass
class SurfaceResult:
    """Output of one surface simulation, SI units."""

    time: np.ndarray
    potential: np.ndarray
    current: np.ndarray
    metadata: dict = field(default_factory=dict)
    charge: np.ndarray | None = None  # chronocoulometry: q(t) − q(0⁻), C
    # with sens_keys: ∂current/∂key (solution.Sensitivities.routed), else None
    sens: object | None = None


# ------------------------------------------------------------------------ waveform
def duration(wave: Waveform) -> float:
    """Length of the CV/LSV programme in s: the end of its last segment.

    Summed leg by leg as _segments does, not travel_V / v: the two roundings differed by
    one ulp (6.000000000000001 against 6.0 s) and left the final point outside every
    segment, so its potential and current came out NaN.
    """
    return _segments(wave)[-1][1]


def _segments(wave: Waveform) -> list[tuple[float, float, float, float]]:
    """(t0, t1, E0, dE/dt) for each linear piece of the programme."""
    if wave.technique not in ("CV", "LSV"):
        raise ValueError("surface models simulate CV or LSV only")
    wave.validate()
    wave.require_ramp("the surface simulator")
    v = wave.scan_rate_V_s
    path = wave.cycle_path()  # two or three legs per CV cycle, one for an LSV
    cycles = wave.n_cycles if wave.technique == "CV" else 1
    out, t0 = [], 0.0
    for _ in range(cycles):
        for a, b in zip(path, path[1:]):
            t1 = t0 + abs(b - a) / v
            out.append((t0, t1, a, math.copysign(v, b - a)))
            t0 = t1
    return out


def _segment_masks(segments: list, t: np.ndarray) -> list[np.ndarray]:
    """Non-overlapping [t0, t1) masks; the last segment also takes its end point.

    Convention: a vertex belongs to the leg that starts there (outgoing sweep rate),
    except the final point of the programme, which belongs to the last leg.
    """
    masks = []
    for k, (t0, t1, _, _) in enumerate(segments):
        last = k == len(segments) - 1
        masks.append((t >= t0) & ((t <= t1) if last else (t < t1)))
    return masks


def potential_at(wave: Waveform, t: np.ndarray) -> np.ndarray:
    """E(t) of a CV or LSV programme; NaN outside it."""
    t = np.asarray(t, float)
    E = np.full_like(t, np.nan)
    segs = _segments(wave)
    for (t0, _, e0, rate), m in zip(segs, _segment_masks(segs, t)):
        E[m] = e0 + rate * (t[m] - t0)
    return E


def _sweep_rate(wave: Waveform, t: np.ndarray) -> np.ndarray:
    """dE/dt(t), with the vertex convention of _segment_masks."""
    out = np.zeros_like(t)
    segs = _segments(wave)
    for (_, _, _, rate), m in zip(segs, _segment_masks(segs, t)):
        out[m] = rate
    return out


# -------------------------------------------------------------- equilibrium pieces
def _cumulative_n(model: SurfaceModel) -> np.ndarray:
    """Electrons removed from S0 to reach each state Sj: [0, n1, n1+n2, ...]."""
    return np.concatenate([[0], np.cumsum([c.n for c in model.couples])]).astype(float)


def _nernst_fractions(model: SurfaceModel, E: np.ndarray, shift=0.0) -> np.ndarray:
    """Langmuir equilibrium fractions of every state, shape E.shape + (k+1,).

    `shift` (V) moves every E0' of a site and broadcasts against E. Log-sum-exp keeps the
    ratio of neighbouring states exactly exp(nf(E - E0' - shift)) at any overpotential.
    """
    f = FARADAY / (GAS_CONSTANT * model.T_K)
    x = np.asarray(E, float) - shift
    logs = [np.zeros_like(x)]
    for c in model.couples:
        logs.append(logs[-1] + c.n * f * (x - c.E0))
    L = np.stack(logs, axis=-1)
    L -= L.max(axis=-1, keepdims=True)
    p = np.exp(L)
    return p / p.sum(axis=-1, keepdims=True)


def _deviation_from_mean(p: np.ndarray, N: np.ndarray) -> np.ndarray:
    """N_j - <N> for every state, as Σ_i p_i (N_j - N_i): no cancellation.

    Written as N_j - p·N it loses everything once one state holds the whole population
    (1 - (1 - 1e-17) = 0), and with it dx_eq/dE and the conservation Σ dx/dt = 0.
    """
    return p @ (N[None, :] - N[:, None])


def _nernst_slope_factor(p: np.ndarray, N: np.ndarray) -> np.ndarray:
    """Var(N) = d<N>/d(fE) of Nernst populations p, accurate in the tails."""
    return np.sum(p * _deviation_from_mean(p, N) ** 2, axis=-1)


def _frumkin_logit(model: SurfaceModel, E: np.ndarray) -> np.ndarray:
    """Reversible u = ln(x_O/x_R) of one couple with interactions, at any E.

    Equilibrium of Laviron–Roullier eq. (3), u + 2(μ - β)x_O + 2(λ - γ)x_R = nf(E - E0'),
    written about its centre: with x_O = (1 + tanh(u/2))/2 it is
    φ(u) = u - g·tanh(u/2) = c, c = nf(E - E0') - (μ - β) - (λ - γ), g = νGθ_T.
    φ' = tanh²(u/2) + (1 - g/2)·sech²(u/2) is a sum of non-negative terms (no
    cancellation as g → 2) and ≥ 1 - g/2 > 0; |φ(u) - u| ≤ |g| brackets the root. At the
    centre c = 0 the start u = c is the exact root and is accepted as such; otherwise
    safeguarded Newton (bisection when a step leaves the bracket, and bisection alone
    after FRUMKIN_NEWTON_ITER: a Newton 2-cycle under strong repulsion) to machine
    precision.
    """
    c = _frumkin_centre_target(model, np.asarray(E, float))
    g = model.g
    lo, hi = c - abs(g) - 1.0, c + abs(g) + 1.0
    u = c.copy()
    for it in range(FRUMKIN_MAX_ITER):
        th = np.tanh(0.5 * u)
        h = u - g * th - c
        done = h == 0
        hi = np.where(h > 0, u, hi)
        lo = np.where(h < 0, u, lo)
        step = u - h / (th**2 + (1 - 0.5 * g) * (1 - th**2))
        bisect = (step <= lo) | (step >= hi) | (it >= FRUMKIN_NEWTON_ITER)
        new = np.where(bisect, 0.5 * (lo + hi), step)
        new = np.where(done, u, new)
        if np.all(done | (np.abs(new - u) <= 4e-16 * (1 + np.abs(u)))):
            return new
        u = new
    raise RuntimeError("Frumkin equilibrium did not converge")


def _frumkin_centre_target(model: SurfaceModel, E):
    """c = nf(E - E0') - (μ - β) - (λ - γ): the target of φ(u) = c."""
    cpl = model.couples[0]
    f = FARADAY / (GAS_CONSTANT * model.T_K)
    return cpl.n * f * (E - cpl.E0) - (model.mu - model.beta) - (model.lam - model.gamma)


def _frumkin_point(model: SurfaceModel, E: float) -> tuple[float, float, float]:
    """(x_R, x_O, dx_O/dE) on the Frumkin isotherm at one potential, in plain floats.

    The same solver as _frumkin_logit without numpy: the kinetic RHS needs it ~10⁴ times
    per sweep, where array overhead on one element dominated the run time.
    """
    c = float(_frumkin_centre_target(model, E))
    g = model.g
    lo, hi = c - abs(g) - 1.0, c + abs(g) + 1.0
    u = c
    for it in range(FRUMKIN_MAX_ITER):
        th = math.tanh(0.5 * u)
        h = u - g * th - c
        if h == 0:
            break
        if h > 0:
            hi = u
        else:
            lo = u
        step = u - h / (th * th + (1 - 0.5 * g) * (1 - th * th))
        inside = lo < step < hi and it < FRUMKIN_NEWTON_ITER
        new = step if inside else 0.5 * (lo + hi)
        if abs(new - u) <= 4e-16 * (1 + abs(u)):
            u = new
            break
        u = new
    else:
        raise RuntimeError("Frumkin equilibrium did not converge")
    x_o, x_r = float(expit(u)), float(expit(-u))
    return x_r, x_o, float(_frumkin_slope(model, np.array(u)))


def _frumkin_fraction(model: SurfaceModel, E: np.ndarray) -> np.ndarray:
    """Reversible oxidised fraction x_O(E) of one couple with interactions."""
    return expit(_frumkin_logit(model, E))


def _frumkin_slope(model: SurfaceModel, u: np.ndarray) -> np.ndarray:
    """dx_O/dE on the Frumkin isotherm at logit u, V⁻¹.

    nf·(dx_O/du)/φ'(u) = nf/(4 sinh²(u/2) + 2(2 - g)) near the centre, where the usual
    nf·q/(1 - 2gq), q = x_O·x_R, cancels as g → 2; that form (q from expit(±u), exact
    in the tails) is used for |u| > 2, where 1 - 2gq ≥ 0.58.
    """
    f = FARADAY / (GAS_CONSTANT * model.T_K)
    nf = model.couples[0].n * f
    u = np.asarray(u, float)
    centre = np.abs(u) <= 2.0
    us = np.where(centre, u, 0.0)
    near = nf / (4 * np.sinh(0.5 * us) ** 2 + 2 * (2 - model.g))
    q = expit(u) * expit(-u)
    return np.where(centre, near, nf * q / (1 - 2 * model.g * q))


def _frumkin_width(g: float) -> float:
    """Full width at half height of a reversible Frumkin peak, in units of RT/nF.

    Laviron 1974 eqs. (18)-(19): 2|ln((1 + b)/(1 - b)) - g·b|, b = √((2 - g)/(4 - g));
    3.53 (90.6 mV/n at 25 °C) for g = 0, → 0 as g → 2. Written as 2|(2 - g)·b +
    2(atanh b - b)| with the series of atanh b - b for small b: the printed form cancels
    as g → 2 (102× too large at 2 - 1e-12; exact to 1e-13 up to g = 1.99 either way).
    """
    b = math.sqrt((2 - g) / (4 - g))
    if b < 0.1:  # b³/3 + b⁵/5 + ...; 12 terms reach b^25 < 1e-25
        rest = sum(b ** (2 * j + 1) / (2 * j + 1) for j in range(1, 13))
    else:
        rest = math.atanh(b) - b
    return 2 * abs((2 - g) * b + 2 * rest)


def effective_n(model: SurfaceModel) -> float:
    """Electrons in the steepest equilibrium step of the chain: 2·√max Var(N).

    One n-electron couple has Var(N) ≤ n²/4, so this is n. When E0' falls along the
    chain the intermediates are never populated and several couples move together:
    E0' = (+0.4, -0.4) V acts as one 2-electron step (FWHM 45 mV, not 90.6), so n_max
    does not bound the narrowest feature. Var(N) is sampled on a grid finer than the
    narrowest possible step, RT/(16·ΣnF), over the whole span of E0'.
    """
    n_max = max(c.n for c in model.couples)
    if len(model.couples) == 1:
        return float(n_max)
    f = FARADAY / (GAS_CONSTANT * model.T_K)
    n_tot = float(sum(c.n for c in model.couples))
    e0s = [c.E0 for c in model.couples]
    margin = 10 / f
    E = np.arange(min(e0s) - margin, max(e0s) + margin, 1 / (16 * n_tot * f))
    var = _nernst_slope_factor(_nernst_fractions(model, E), _cumulative_n(model))
    return float(max(n_max, 2 * math.sqrt(var.max())))


def _dispersion_nodes(model: SurfaceModel) -> tuple[np.ndarray, np.ndarray]:
    """E0' shifts (V) and weights of the Gaussian site population."""
    sigma = model.sigma_E0_V
    if sigma == 0:
        return np.zeros(1), np.ones(1)
    spacing = GAS_CONSTANT * model.T_K / (4 * effective_n(model) * FARADAY)
    half = DISPERSION_SPAN * sigma
    count = max(MIN_DISPERSION_NODES, 2 * math.ceil(half / spacing) + 1)
    shifts = np.linspace(-half, half, count)
    w = np.exp(-0.5 * (shifts / sigma) ** 2)
    return shifts, w / w.sum()


def _ein(x: float) -> float:
    """Ein(x) = Σ x^k/(k·k!) = Ei(x) - γ - ln|x|, by its series near 0 (no cancellation)."""
    if abs(x) < 0.5:  # 24 terms: 0.5^25/(25·25!) < 1e-24
        term, total = 1.0, 0.0
        for k in range(1, 25):
            term *= x / k
            total += term / k
        return total
    return float(expi(x)) - np.euler_gamma - math.log(abs(x))


@functools.lru_cache(maxsize=256)
def _autocatalytic_width(c: float) -> float:
    """FWHM, in units of RT/(α'nF), of a totally irreversible peak whose rate grows as e^{cθ}.

    dθ/dξ = e^{ξ + cθ}(1 - θ), ξ = α'nf·(overpotential swept): with y = 1 - θ it separates
    to e^{ξ} = e^{-c}·D(y), D(y) = ∫_{cy}^{c} eᵗ/t dt = -ln y + Ein(c) - Ein(cy), and the
    current is i(y) = y·e^{c(1-y)}·D(y). Its maximum solves (1 - cy)·D(y) = e^{cy}; the
    half heights on either side give the width ln(D(y_a)/D(y_b)). c = 0 is exp(y - e^y),
    2.4464 (IRREVERSIBLE_WIDTH_RT rounds it up).
    """
    # upper end of the y brackets: i(1 - 1e-9) ~ 1e-9 of the peak, and D there keeps ~7
    # digits (at 1 - eps the Ei difference rounds to 0 or below)
    top = 1.0 - 1e-9

    def big_d(y: float) -> float:
        """D(y) = Ei(c) - Ei(cy), as -ln y plus a smooth difference."""
        return -math.log(y) + _ein(c) - _ein(c * y)

    def ln_i(y: float) -> float:
        """ln of the current at y, up to a constant."""
        return math.log(y) + c * (1 - y) + math.log(big_d(y))

    tiny = 1e-300
    y_p = brentq(
        lambda y: (1 - c * y) * big_d(y) - math.exp(c * y),
        tiny,
        top if c <= 1 else 1 / c,
        xtol=tiny,
        rtol=1e-15,
    )
    half = ln_i(y_p) - math.log(2.0)
    y_a = brentq(lambda y: ln_i(y) - half, tiny, y_p, xtol=tiny, rtol=1e-15)
    y_b = brentq(lambda y: ln_i(y) - half, y_p, top, xtol=tiny, rtol=1e-15)
    return math.log(big_d(y_a) / big_d(y_b))


def _kinetic_width_factor(model: SurfaceModel) -> float:
    """Narrowest FWHM of a kinetic interaction layer over 2.45 RT/nF, ≤ 1 (unfloored).

    1 for a Nernstian layer, one without interaction coefficients, and past G_LIMIT
    (the phase path grades its own jumps). Otherwise, per direction (reduction α' = α,
    c = 2(β - γ); oxidation α' = 1 - α, c = 2(λ - μ)), the repulsive truncation bound
    (see KINETIC_WIDTH_FLOOR) over α' where the rate does not self-accelerate (c ≤ 0),
    and times W(c)/W(0) without the 1/α' where it does: off the irreversible limit the
    reverse rate (exponent ∝ 1 - α') sharpens a self-accelerating peak too (α 0.1,
    k_s 1e2, β = μ = 2: cathodic FWHM 0.87 of 2.45 RT/F, where W(4)/(W(0)·α') is 1.6).
    """
    if model.reversible or not model.has_interactions or model.g > G_LIMIT * (1 + 1e-12):
        return 1.0
    w0 = _autocatalytic_width(0.0)
    cut = math.log(2.0) / w0
    rep = max(0.0, -model.g - TRUNCATION_G0)
    trunc = cut + (1 - cut) * TRUNCATION_G_SCALE / (TRUNCATION_G_SCALE + rep)
    alpha = model.couples[0].alpha
    factor = 1.0
    for c, a_prime in (
        (2 * (model.beta - model.gamma), alpha),
        (2 * (model.lam - model.mu), 1 - alpha),
    ):
        # past c = 8 the width is < 8e-3·W(0), far below the floor: taken as 0 (it must not
        # read as W(8), which a Frumkin ratio < 8e-3 would then "bound")
        if c > 8.0:
            factor = 0.0
        elif c > 0:
            factor = min(factor, _autocatalytic_width(c) / w0 * trunc)
        else:
            factor = min(factor, trunc / a_prime)
    return factor


def _peak_scale_bounds(model: SurfaceModel) -> bool:
    """True when peak_scale_V is at or below the narrowest FWHM the model can draw.

    False only for a kinetic layer whose self-acceleration takes the width below
    KINETIC_WIDTH_FLOOR (and below the Frumkin narrowing): the step limit then stays at
    the floor, and no bound may be built on the scale.
    """
    k = _kinetic_width_factor(model)
    if k >= KINETIC_WIDTH_FLOOR:
        return True
    return 0 < model.g <= G_LIMIT * (1 + 1e-12) and k >= _frumkin_width(model.g) / _frumkin_width(
        0.0
    )


def peak_scale_V(model: SurfaceModel, narrowed: bool = True) -> float:
    """Narrowest potential scale of any current feature the model can produce, V.

    RT/(n_eff F) (effective_n: n_max, or more for an inverted chain) times the narrowest
    width factor: 2.45 for a totally irreversible peak (62.9/(α'n) mV at 25 °C; Laviron
    1979 prints 62.5; α' ≤ 1), narrower than the reversible 3.53; for a kinetic layer
    with interaction coefficients, times _kinetic_width_factor (self-acceleration and
    repulsive truncation: a repulsive kinetic layer can draw peaks narrower than 2.45), floored at
    KINETIC_WIDTH_FLOOR (below it the scale is no bound: _peak_scale_bounds); with
    `narrowed`, at most the Frumkin ratio W(g)/W(0) (Laviron
    1974 eqs. 18-19) under attraction. A Nernstian layer's repulsion and dispersion only
    broaden, so they keep the g = 0 value. Past G_LIMIT (phase path) W(g) is not defined
    and the g = 0 value is returned: _phase_step_pieces grades its own fine region around
    the jumps instead.
    """
    width = IRREVERSIBLE_WIDTH_RT * max(_kinetic_width_factor(model), KINETIC_WIDTH_FLOOR)
    if narrowed and 0 < model.g <= G_LIMIT * (1 + 1e-12):
        width = min(width, IRREVERSIBLE_WIDTH_RT * (_frumkin_width(model.g) / _frumkin_width(0.0)))
    return width * GAS_CONSTANT * model.T_K / (effective_n(model) * FARADAY)


def _step_pieces(model: SurfaceModel, t0: float, t1: float, e0: float, slope: float):
    """Split one leg into (ta, tb, max_step) pieces: fine steps only where they are needed.

    STEPS_PER_WIDTH steps per peak_scale_V everywhere, except near the centre E_c of an
    attractive Frumkin isotherm (E0' + ((μ - β) + (λ - γ))·RT/nF), whose reversible peak
    has width W(g) → 0 as g → 2. Expanding φ(u) = u - g·tanh(u/2) about u = 0, the
    narrow core has width ~W and outside it the isotherm varies on the scale of the
    distance δ from E_c itself (u ∝ δ^⅓). So the step limit is graded geometrically:
    the narrowed scale within ±W, then (scale ∝ δ) on shells δ ∈ [W·2^j, W·2^(j+1)] out
    to FRUMKIN_WINDOW_RT·RT/nF, the base scale beyond. A uniform narrowed limit over the
    whole programme meant ~4.5 million steps at g = 1.999 for one CV; graded, the count
    grows only as log(1/W).
    """
    base_V = peak_scale_V(model, narrowed=False) / STEPS_PER_WIDTH
    core_V = peak_scale_V(model) / STEPS_PER_WIDTH
    v = abs(slope)
    if core_V >= base_V:
        return [(t0, t1, base_V / v)]
    c = model.couples[0]
    f = FARADAY / (GAS_CONSTANT * model.T_K)
    centre = c.E0 + ((model.mu - model.beta) + (model.lam - model.gamma)) / (c.n * f)
    width = core_V * STEPS_PER_WIDTH
    window = FRUMKIN_WINDOW_RT / (c.n * f)
    # (distance from E_c where a shell ends, its step in V), innermost first
    shells, r = [(width, core_V)], width
    while r < window:
        shells.append((min(2 * r, window), min(r / STEPS_PER_WIDTH, base_V)))
        r *= 2
    # potential breakpoints of the leg, each with the step of the region to its right
    edges = sorted({centre + sgn * rr for rr, _ in shells for sgn in (-1.0, 1.0)})

    def step_at(E: float) -> float:
        """Step limit (V) at potential E."""
        dist = abs(E - centre)
        return next((st for rr, st in shells if dist < rr), base_V)

    e1 = e0 + slope * (t1 - t0)
    lo_e, hi_e = min(e0, e1), max(e0, e1)
    cuts = [e for e in edges if lo_e < e < hi_e]
    bounds = [lo_e, *cuts, hi_e]
    pieces = []
    for ea, eb in zip(bounds[:-1], bounds[1:]):
        ta, tb = sorted((t0 + (ea - e0) / slope, t0 + (eb - e0) / slope))
        pieces.append((ta, tb, step_at(0.5 * (ea + eb)) / v))
    pieces.sort()
    # exact leg ends, whatever the rounding of the conversions above
    pieces[0] = (t0, *pieces[0][1:])
    pieces[-1] = (pieces[-1][0], t1, pieces[-1][2])
    for i in range(1, len(pieces)):
        pieces[i] = (pieces[i - 1][1], *pieces[i][1:])
    return [p for p in pieces if p[1] > p[0]]


# ------------------------------------------------------------------- simulators
def _interval_edges(t: np.ndarray, wave: Waveform):
    """(distinct times, inverse index, bin starts, bin ends) of _interval_average's bins
    (its docstring), or None for one distinct time."""
    ts, back = np.unique(t, return_inverse=True)
    if ts.size < 2:
        return None
    mid = 0.5 * (ts[1:] + ts[:-1])
    lo = np.concatenate([ts[:1], mid])
    hi = np.concatenate([mid, ts[-1:]])
    end = duration(wave)
    floor = min(AVERAGE_MIN_BIN_V / wave.scan_rate_V_s, end)  # a shorter programme: all of it
    small = hi - lo < floor
    if small.any():
        lo[small] = np.clip(ts[small] - floor / 2, 0.0, end - floor)
        hi[small] = lo[small] + floor
    return ts, back, lo, hi


def _interval_average(t: np.ndarray, z_at, wave: Waveform) -> np.ndarray | None:
    """Per-FΓ faradaic current Δz/Δt over each output interval; None for one distinct time.

    z is the charge passed per FΓ (electrons removed per site, anodic positive) up to a
    constant, evaluated by `z_at` (times -> z) at the interval ends: the midpoints between
    neighbouring *distinct* output times, the programme's first and last output times
    closing the ends (a repeated time gets one value). `z_at` may
    return one array or several forms (m, nq) of z that differ by constants, each exact
    where one state holds the layer (_z_forms): each bin takes the form smallest in
    magnitude at its ends, so the current on a plateau (past the last wave, or between
    two waves of a chain) is not ulp noise of z ≈ N_m. The sum of current ×
    interval is Δz over the programme exactly on any grid whose intervals are all at least
    AVERAGE_MIN_BIN_V of sweep (widened ones overlap). The average differs from the
    current at the output time by O(Δt²·i'') in an interior bin of a uniform grid, by
    O(Δt·i') in an end bin or a non-uniform one. A bin narrower than
    AVERAGE_MIN_BIN_V of sweep is widened to that, centred on its output time inside the
    programme: Δz there is at the state's precision, and a
    midpoint can round onto a time (0/0).
    """
    edges = _interval_edges(t, wave)
    if edges is None:
        return None
    ts, back, lo, hi = edges
    zs = np.asarray(z_at(np.concatenate([lo, hi])), float)
    z_lo, z_hi = zs[..., : ts.size], zs[..., ts.size :]
    if zs.ndim == 2:  # several forms of z: per bin, the one nearest zero at both ends
        pick = np.argmin(np.abs(z_lo) + np.abs(z_hi), axis=0)[None]
        z_lo = np.take_along_axis(z_lo, pick, axis=0)[0]
        z_hi = np.take_along_axis(z_hi, pick, axis=0)[0]
    return ((z_hi - z_lo) / (hi - lo))[back.ravel()]


def _z_forms(x: np.ndarray, N: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """Site-weighted z = Σ N_j x_j in k+1 forms Σ (N_j - N_m)·x_j, (k+1, nt), from x
    (sites, k+1, nt).

    Form m is exact where state m holds the layer: on a plateau at state m the others lose
    everything to rounding (N_m - (N_m - 1e-17) is 0). Two forms (m = 0, k)
    left a chain's middle plateau at ulp noise (a 2e-14 spike against 1e-16 of nfv). With
    E0' dispersion one form serves all sites, exact where most sites share a state.
    """
    return np.stack([weights @ np.einsum("skt,k->st", x, N - N[m]) for m in range(len(N))])


SINGLE_TIME_NOTE = "one output time: the current is its value at that time"


def _frumkin_chi_eq(model: SurfaceModel, E: np.ndarray) -> np.ndarray:
    """Reversible reduced fraction x_R(E) of one couple with interactions (exact tails)."""
    return expit(-_frumkin_logit(model, np.asarray(E, float)))


def _z_eq(model: SurfaceModel, E: np.ndarray) -> np.ndarray:
    """Equilibrium z(E) of a layer (Langmuir, chain, dispersion, Frumkin) as _z_forms."""
    shifts, weights = _dispersion_nodes(model)
    x_eq = _equilibrium(model, np.asarray(E, float), shifts)[0]
    return _z_forms(x_eq, _cumulative_n(model), weights)


def _reversible_layer(
    model: SurfaceModel, wave: Waveform, t: np.ndarray, average: bool = True
) -> np.ndarray:
    """Current density / (FΓ) of a Nernstian diffusionless layer.

    With `average` (every layer), the interval average of _interval_average
    from z_eq(E) at the interval ends; without it (tests), or for a single distinct
    output time, dz/dt itself, analytic.
    """
    if average:
        out = _interval_average(t, lambda tq: _z_eq(model, potential_at(wave, tq)), wave)
        if out is not None:
            return out
    E = potential_at(wave, t)
    rate = _sweep_rate(wave, t)
    f = FARADAY / (GAS_CONSTANT * model.T_K)
    if model.has_interactions:
        n = model.couples[0].n
        return n * _frumkin_slope(model, _frumkin_logit(model, E)) * rate
    N = _cumulative_n(model)
    shifts, weights = _dispersion_nodes(model)
    p = _nernst_fractions(model, E[None, :], shifts[:, None])  # (sites, nt, k+1)
    # d<N>/dE = f·Var(N): each state's log-population grows as f·N_j with E
    return weights @ (f * _nernst_slope_factor(p, N)) * rate


def _rate_factors(arg, alpha: float, i_ox=0.0, i_red=0.0):
    """Oxidation and reduction factors of Butler–Volmer with an exact ratio.

    k_ox/k_red = exp(arg + i_ox - i_red) holds at any overpotential: only the common
    positive prefactor exp(max exponent) is capped at EXP_CAP, the two factors below it
    are ≤ 1 and never overflow. Capping that prefactor slows relaxation towards a
    Nernst state that is then already reached to < 1e-26; it never moves the state.
    """
    return _capped_factors((1 - alpha) * arg + i_ox, -alpha * arg + i_red)


def _capped_factors(a_ox, a_red):
    """exp(a_ox), exp(a_red) with only their common prefactor capped at e^EXP_CAP."""
    top = np.maximum(a_ox, a_red)
    pref = np.exp(np.minimum(top, EXP_CAP))
    return pref * np.exp(a_ox - top), pref * np.exp(a_red - top)


def marcus_log_kred(eta, lam):
    """ln(k_red(η)/k_s) of Marcus–Hush–Chidsey kinetics, η and λ in units of kT (= RT/F).

    Weber & Creager 1994, eq. (1B), with x = (ε - ε_F)/kT:
        k_red(η) ∝ ∫ exp[-(x - η - λ)²/(4λ)] / (1 + e^x) dx,
    normalised by its value at η = 0, where k_red = k_ox = k_s (their protocol, p. 3167).
    Eq. (1A), ∫ exp[-(x - η + λ)²/(4λ)] e^x/(1 + e^x) dx, is the same integral times e^η:
    completing the square gives -(x - η + λ)²/(4λ) + x = -(x - η - λ)²/(4λ) + η, with
    the Fermi factor untouched. So k_ox/k_red = exp(η) exactly and only k_red is computed. The
    log-integrand g(x) = -(x - c)²/(4λ) - ln(1 + e^x), c = η + λ, is concave; the
    trapezoid rule runs on a grid centred on its mode, out to e^-MARCUS_TAIL of the peak.
    """
    eta = np.atleast_1d(np.asarray(eta, float))
    lam = float(lam)
    log_i = _marcus_log_integral(eta + lam, lam) - _marcus_log_integral(np.array([lam]), lam)
    return log_i


def _marcus_log_integral(c: np.ndarray, lam: float) -> np.ndarray:
    """ln ∫ exp[-(x - c)²/(4λ)] / (1 + e^x) dx for each c, by the trapezoid rule."""
    # Mode: g'(x) = -(x - c)/(2λ) - expit(x) = 0 has its one root in [c - 2λ, c] (expit ∈
    # (0, 1), g'' < 0). It only centres the grid, so bisection is enough: 64 halvings of
    # 2λ ≤ 8000 leave < 1e-15. (Newton cycles between the bracket ends here: g' is a
    # sigmoid when λ is small.)
    lo, hi = c - 2 * lam, c.copy()
    for _ in range(64):
        mid = 0.5 * (lo + hi)
        rising = -(mid - c) / (2 * lam) - expit(mid) > 0
        lo, hi = np.where(rising, mid, lo), np.where(rising, hi, mid)
    x = 0.5 * (lo + hi)
    half = math.ceil(math.sqrt(4 * lam * MARCUS_TAIL) / MARCUS_QUAD_STEP)
    offsets = MARCUS_QUAD_STEP * np.arange(-half, half + 1)
    out = np.empty_like(c)
    chunk = max(1, 2_000_000 // offsets.size)  # bounds the (nodes × points) temporaries
    for a in range(0, c.size, chunk):
        xs = x[a : a + chunk, None] + offsets
        g = -((xs - c[a : a + chunk, None]) ** 2) / (4 * lam) - np.logaddexp(0.0, xs)
        top = g.max(axis=1)
        out[a : a + chunk] = top + np.log(np.exp(g - top[:, None]).sum(axis=1))
    return out + math.log(MARCUS_QUAD_STEP)


@functools.lru_cache(maxsize=64)
def _marcus_spline(lam: float, eta_max: float) -> CubicSpline:
    """Cubic spline of ln(k_red/k_s) on |η| ≤ eta_max (kT units), for the solver's RHS."""
    nodes = np.arange(-eta_max, eta_max + MARCUS_TABLE_STEP / 2, MARCUS_TABLE_STEP)
    return CubicSpline(nodes, marcus_log_kred(nodes, lam))


def _marcus_eta_max(model: SurfaceModel, wave: Waveform, shifts: np.ndarray) -> float:
    """Largest |n f(E - E0' - shift)| a run can reach, plus margin, rounded up (kT)."""
    f = FARADAY / (GAS_CONSTANT * model.T_K)
    ends = wave.cycle_path()
    reach = max(
        c.n * f * (max(abs(e - c.E0) for e in ends) + float(np.max(np.abs(shifts))))
        for c in model.couples
    )
    return MARCUS_ETA_ROUND * math.ceil((reach + MARCUS_ETA_MARGIN) / MARCUS_ETA_ROUND)


def _exponents(c: SurfaceCouple, T_K: float, eta_max: float | None):
    """arg -> (ln k_ox/k_s, ln k_red/k_s) of one couple, arg = n f(E - E0' - shift).

    Butler–Volmer: ((1 - α)·arg, -α·arg). Marcus: (L + arg, L), L the tabulated
    ln(k_red/k_s), so the ratio is exp(arg) to rounding however L is approximated.
    """
    if not c.marcus:
        a = c.alpha
        return lambda arg: ((1 - a) * arg, -a * arg)
    lam = c.lambda_eV * FARADAY / (GAS_CONSTANT * T_K)  # λ/kT: eV over kT in eV
    spline = _marcus_spline(lam, eta_max)

    def marcus(arg):
        """Marcus exponents; refuses a potential outside the table."""
        if np.any(np.abs(arg) > eta_max):
            raise ValueError("overpotential outside the Marcus rate table")
        L = spline(arg)
        return L + arg, L

    return marcus


def _equilibrium(model: SurfaceModel, E: np.ndarray, shifts: np.ndarray):
    """Equilibrium fractions and their dE-derivative, both (sites, k+1, nt)."""
    if model.has_interactions:
        u = _frumkin_logit(model, E)
        x_o, x_r = expit(u), expit(-u)  # separately: 1 - x_O loses x_R beyond u ≈ 37
        dxdE = _frumkin_slope(model, u)
        return np.stack([x_r, x_o])[None], np.stack([-dxdE, dxdE])[None]
    f = FARADAY / (GAS_CONSTANT * model.T_K)
    N = _cumulative_n(model)
    p = _nernst_fractions(model, E[None, :], shifts[:, None])  # (sites, nt, k+1)
    # d ln p_j/dE = f(N_j - <N>)
    dp = f * p * _deviation_from_mean(p, N)
    return np.moveaxis(p, -1, 1), np.moveaxis(dp, -1, 1)


def _kinetic_rhs(model: SurfaceModel, shifts: np.ndarray, eta_max: float | None = None):
    """RHS and Jacobian of the Laviron (and Laviron–Roullier) rate law, deviation form.

    Each couple's rate factors come from _exponents: Butler–Volmer, or Marcus–Hush–
    Chidsey on a table that reaches |η| ≤ eta_max (kT units; needed only for Marcus).

    State: d = x - x_eq(E), every site's fractions minus their equilibrium at the
    instantaneous potential; dd/dt = S·R(x) - dx_eq/dt, S the stoichiometry. A site at
    equilibrium has d = 0 and, without interactions, R(x_eq) = 0 exactly (R is linear
    and _rate_factors keeps the Nernst ratio), so rates are evaluated on d alone and no
    spurious current appears at any overpotential. Only states 0..k-1 are carried, d_k =
    -Σ d_j: with all k+1 the invariant Σ d = 0 drifts by rounding (2e-14 measured), and
    against rate constants up to ks·e^60 that drift stalled Radau. How the current is
    formed from d: see _kinetic_layer.
    """
    f = FARADAY / (GAS_CONSTANT * model.T_K)
    couples = model.couples
    k = len(couples)
    n_sites = len(shifts)
    inter = model.has_interactions
    exps = [_exponents(c, model.T_K, eta_max) for c in couples]

    def factors(E: float, x: np.ndarray | None):
        """(k_ox, k_red) of every couple, each (sites,), in s⁻¹."""
        out = []
        for c, ex in zip(couples, exps):
            arg = c.n * f * (E - c.E0 - shifts)
            if inter:
                xr, xo = x[:, 0], x[:, 1]
                # Laviron–Roullier eq. (3), written as an oxidation rate
                i_ox = -2 * model.lam * xr - 2 * model.mu * xo
                i_red = -2 * model.beta * xo - 2 * model.gamma * xr
                ox, red = _rate_factors(arg, c.alpha, i_ox, i_red)
            else:
                ox, red = _capped_factors(*ex(arg))
            out.append((c.ks_s * ox, c.ks_s * red))
        return out

    def rates_grid(E: np.ndarray, d: np.ndarray):
        """Net rates r and k_ox + k_red, both (sites, k, nt), for full deviations d."""
        x = _equilibrium(model, E, shifts)[0] + d if inter else d  # R(x_eq + d) = R(d)
        r = np.empty((n_sites, k, len(E)))
        K = np.empty_like(r)
        for j, (c, ex) in enumerate(zip(couples, exps)):
            arg = c.n * f * (E[None, :] - c.E0 - shifts[:, None])
            if inter:
                i_ox = -2 * model.lam * x[:, 0] - 2 * model.mu * x[:, 1]
                i_red = -2 * model.beta * x[:, 1] - 2 * model.gamma * x[:, 0]
                ox, red = _rate_factors(arg, c.alpha, i_ox, i_red)
            else:
                ox, red = _capped_factors(*ex(arg))
            r[:, j] = c.ks_s * (ox * x[:, j] - red * x[:, j + 1])
            K[:, j] = c.ks_s * (ox + red)
        return r, K

    def full(y: np.ndarray) -> np.ndarray:
        """All k+1 deviations from the k carried ones: Σ d = 0 fixes the last."""
        d = y.reshape(n_sites, k)
        return np.concatenate([d, -d.sum(axis=1, keepdims=True)], axis=1)

    def rhs(t: float, y: np.ndarray, e0: float, t0: float, slope: float) -> np.ndarray:
        """d(deviation)/dt of states 0..k-1 along one linear leg of the programme."""
        E = e0 + slope * (t - t0)
        d = full(y)
        x_r, x_o, dxdE = _frumkin_point(model, E)
        x = np.array([[x_r, x_o]]) + d
        dd = np.array([[dxdE * slope]])  # x_R falls as x_O rises
        ((ox, red),) = factors(E, x)
        r = ox * x[:, 0] - red * x[:, 1]
        dd[:, 0] -= r
        return dd.ravel()

    # Without interactions everything is vectorised over (sites, couples): the RHS is
    # called ~10⁴ times per sweep, so its Python overhead is the simulation time.
    nf = np.array([c.n for c in couples], float) * f
    e0s = np.array([c.E0 for c in couples])
    alpha = np.array([c.alpha for c in couples])
    ks = np.array([c.ks_s for c in couples])
    n_diff = _cumulative_n(model)[None, :] - _cumulative_n(model)[:, None]
    any_marcus = any(c.marcus for c in couples)

    def linear_factors(arg: np.ndarray):
        """Unscaled (k_ox, k_red)/k_s, each (sites, k), of every couple at once."""
        if not any_marcus:
            return _rate_factors(arg, alpha)
        a = [ex(arg[:, j]) for j, ex in enumerate(exps)]
        return _capped_factors(np.stack([p[0] for p in a], 1), np.stack([p[1] for p in a], 1))

    def rhs_linear(t: float, y: np.ndarray, e0: float, t0: float, slope: float) -> np.ndarray:
        """d(deviation)/dt without interactions: R(x_eq + d) = R(d), all couples at once."""
        arg = nf * (e0 + slope * (t - t0) - e0s - shifts[:, None])  # (sites, k)
        ox, red = linear_factors(arg)
        # Nernst populations and dx_eq/dE = f·p_j·(N_j - <N>), as in _equilibrium
        logs = np.concatenate([np.zeros((n_sites, 1)), np.cumsum(arg, axis=1)], axis=1)
        p = np.exp(logs - logs.max(axis=1, keepdims=True))
        p /= p.sum(axis=1, keepdims=True)
        dxdE = f * p * (p @ n_diff)
        d = full(y)
        r = ks * (ox * d[:, :-1] - red * d[:, 1:])  # couple j: state j → j + 1
        dd = -dxdE[:, :-1] * slope - r
        dd[:, 1:] += r[:, :-1]
        return dd.ravel()

    def rhs_single(t: float, y: np.ndarray, e0: float, t0: float, slope: float) -> np.ndarray:
        """rhs_linear for one site and one couple, in floats: the common fitting case."""
        c = couples[0]
        arg = nf[0] * (e0 + slope * (t - t0) - c.E0 - shifts[0])
        a_ox, a_red = (float(v) for v in exps[0](arg))
        top = max(a_ox, a_red)
        pref = c.ks_s * math.exp(min(top, EXP_CAP))
        k_sum = pref * (math.exp(a_ox - top) + math.exp(a_red - top))
        e = math.exp(-abs(arg))  # p_R·p_O = e/(1 + e)², stable at any arg
        # d_O = -d_R, so R = k_ox·d_R - k_red·d_O = (k_ox + k_red)·d_R; dx_R,eq/dE = -nf·p_R·p_O
        return np.array([nf[0] * e / (1 + e) ** 2 * slope - k_sum * y[0]])

    def reduce(J: np.ndarray) -> np.ndarray:
        """Jacobian in the k carried states, from the (k+1)-state one: ∂d_k/∂d_i = -1."""
        return J[:, :k, :k] - J[:, :k, k:]

    def jac_frumkin(t: float, y: np.ndarray, e0: float, t0: float, slope: float):
        """Analytic Jacobian with interactions: one site, one couple, carried state R.

        r = k_ox(x)·x_R - k_red(x)·x_O with the factors of _rate_factors. Below the cap
        d ln k_ox/dx = (-2λ, -2μ) and d ln k_red/dx = (-2γ, -2β) (Laviron–Roullier eq. 3,
        in (x_R, x_O)); above it the capped prefactor stops following the larger
        exponent, so that exponent's gradient is subtracted from both.
        """
        cpl = couples[0]
        E = e0 + slope * (t - t0)
        x_r, x_o = np.array(_frumkin_point(model, E)[:2]) + full(y)[0]
        arg = nf[0] * (E - cpl.E0)
        g_ox = np.array([-2 * model.lam, -2 * model.mu])
        g_red = np.array([-2 * model.gamma, -2 * model.beta])
        a_ox = (1 - cpl.alpha) * arg + g_ox @ (x_r, x_o)
        a_red = -cpl.alpha * arg + g_red @ (x_r, x_o)
        top = max(a_ox, a_red)
        pref = cpl.ks_s * math.exp(min(top, EXP_CAP))
        ox, red = pref * math.exp(a_ox - top), pref * math.exp(a_red - top)
        if top > EXP_CAP:
            g_top = g_ox if a_ox >= a_red else g_red
            g_ox, g_red = g_ox - g_top, g_red - g_top
        dr_dxr = ox * (1 + x_r * g_ox[0]) - red * x_o * g_red[0]
        dr_dxo = ox * x_r * g_ox[1] - red * (1 + x_o * g_red[1])
        # carried d_R; d_O = -d_R, and dd_R/dt = -r - dx_R,eq/dt
        return np.array([[-(dr_dxr - dr_dxo)]])

    def jac(t: float, y: np.ndarray, e0: float, t0: float, slope: float):
        """Exact Jacobian when there are no interactions (the system is then linear)."""
        E = e0 + slope * (t - t0)
        J = np.zeros((n_sites, k + 1, k + 1))
        for j, (ox, red) in enumerate(factors(E, None)):
            J[:, j, j] -= ox
            J[:, j, j + 1] += red
            J[:, j + 1, j] += ox
            J[:, j + 1, j + 1] -= red
        J = reduce(J)
        return J[0] if n_sites == 1 else _block_diag_csc(J)

    if inter:
        return rhs, jac_frumkin, full, rates_grid
    return (rhs_single if n_sites == 1 and k == 1 else rhs_linear), jac, full, rates_grid


def _block_diag_csc(blocks: np.ndarray) -> sparse.csc_matrix:
    """Block-diagonal CSC matrix of (n, m, m) dense blocks, zeros kept as explicit entries.

    Same matrix, type and sparsity pattern as sparse.block_diag(blocks, format="csc"),
    which warns on dense input that it will switch to a sparse array (scipy ≥ 1.20); the
    pattern is kept so the LU ordering in Radau, and so the numbers, stay as they were.
    """
    n, m, _ = blocks.shape
    rows, cols = np.divmod(np.arange(m * m), m)
    offset = m * np.arange(n)[:, None]
    coords = ((rows + offset).ravel(), (cols + offset).ravel())
    return sparse.coo_matrix((blocks.ravel(), coords), shape=(n * m, n * m)).asformat("csc")


# First collocation node of Radau IIA (order 5), (4 - √6)/10 (Hairer & Wanner, Solving
# ODEs II, Table IV.5.6): before it a step's polynomial slope is an extrapolation.
RADAU_C1 = (4 - math.sqrt(6)) / 10


def _dense_derivative(sol, t: np.ndarray, slope_start: np.ndarray) -> np.ndarray:
    """dy/dt of a Radau dense output at times t inside [ts[0], ts[-1]], analytically.

    Each step's interpolant is y_old + Q·[x, x², x³], x = (t - t_old)/h (scipy's
    RadauDenseOutput), so dy/dt = Q·[1, 2x, 3x²]/h, which is the collocation slope at
    the nodes c1, c2, 1. A time on a step boundary takes the step that ends there. In the
    first step, before c1, the polynomial slope is an extrapolation into the start of a
    stiff transient (4e-4 of the peak off just after a vertex at ks = 1e6 s⁻¹), so there
    it is interpolated linearly from the exact `slope_start` to the slope at c1. Later
    steps keep the polynomial: a linear blend there cost accuracy (8e-5 → 3e-5 of i_p).
    """
    pieces = sol.interpolants
    if all(hasattr(p, "D") and hasattr(p, "t_shift") for p in pieces):
        return _bdf_dense_derivative(sol, t, slope_start)
    if not all(hasattr(p, "Q") and hasattr(p, "h") for p in pieces):
        raise RuntimeError("expected scipy Radau or BDF dense output for the current")
    t_old = np.array([p.t_old for p in pieces])
    h = np.array([p.h for p in pieces])
    Q = np.stack([p.Q for p in pieces])  # (steps, n, order + 1)
    powers = np.arange(1, Q.shape[2] + 1)

    def poly_slope(i, x):
        """Slope of step i's polynomial at fractions x (arrays of equal length)."""
        dp = powers * np.asarray(x, float)[:, None] ** (powers - 1)
        return np.einsum("tnk,tk->nt", Q[i], dp) / h[i]

    idx = np.clip(np.searchsorted(sol.ts, t, side="left") - 1, 0, len(pieces) - 1)
    x = (t - t_old[idx]) / h[idx]
    out = poly_slope(idx, x)
    early = (idx == 0) & (x < RADAU_C1)
    if early.any():
        at_c1 = poly_slope(idx[early], np.full(early.sum(), RADAU_C1))
        out[:, early] = slope_start[:, None] + (at_c1 - slope_start[:, None]) * (
            x[early] / RADAU_C1
        )
    return out


def _bdf_dense_derivative(sol, t: np.ndarray, slope_start: np.ndarray) -> np.ndarray:
    """dy/dt of a BDF dense output at times t inside [ts[0], ts[-1]], analytically.

    Each step's interpolant is D0 + Σ_k D_k·p_k, p_k = Π_{j<k} (t - t_shift_j)/denom_j
    (scipy's BdfDenseOutput, Newton form through the step's backward points), so dp_k/dt
    follows the product rule recursively, dp_k = dp_{k-1}·x_k + p_{k-1}/denom_k. A time on
    a step boundary takes the step that ends there. The first step is order 1, whose slope
    is the secant: there the slope is interpolated linearly from the exact `slope_start`
    at the piece start to the secant at the step's end.
    """
    pieces = sol.interpolants
    idx = np.clip(np.searchsorted(sol.ts, t, side="left") - 1, 0, len(pieces) - 1)
    out = np.empty((pieces[0].D.shape[1], t.size))
    for i in np.unique(idx):
        sel = idx == i
        p_i = pieces[i]
        x = (t[sel][None, :] - p_i.t_shift[:, None]) / p_i.denom[:, None]  # (order, m)
        p = np.ones(sel.sum())
        dp = np.zeros(sel.sum())
        dps = np.empty_like(x)
        for k in range(p_i.order):
            dp = dp * x[k] + p / p_i.denom[k]
            p = p * x[k]
            dps[k] = dp
        out[:, sel] = p_i.D[1 : p_i.order + 1].T @ dps
    first = idx == 0
    if first.any():
        p0 = pieces[0]
        w = (t[first] - p0.t_old) / (p0.t - p0.t_old)
        out[:, first] = slope_start[:, None] + (out[:, first] - slope_start[:, None]) * w
    return out


def _kinetic_layer(
    model: SurfaceModel, wave: Waveform, t: np.ndarray, average: bool = True
) -> np.ndarray:
    """Current density / (FΓ) of a diffusionless layer with finite ks.

    With `average` (every layer) the current is the interval
    average of _interval_average, z from x_eq(E) + d at the interval ends (_z_from_runs);
    without it (tests), or for one distinct output time, the current at each output
    time, as follows.

    Two exact expressions of the same current, chosen per site and time by the local
    m = (k_ox + k_red)/(n f |v|):
    - m ≤ RATE_FORM_MAX_M: Σ n_j·R_j(x_eq + d), the rate law on the interpolated
      deviation. Its error is m·atol of nfv at most (≤ 1e-7). The alternative cancels
      here: for a slow couple behind a steep x_eq (Frumkin near g = 2) dz_eq/dt and
      N·dd/dt are large and opposite (6.5 % error at g = 1.999, ks = 1 s⁻¹).
    - above: dz/dt = N·dx_eq/dE·dE/dt (analytic) + N·dd/dt, the analytic slope of the
      solver's dense-output polynomial (_dense_derivative), because R(d) would multiply
      the state error by ks·exp(|η|) (2.8 % of the charge lost at ±2 V, ks = 1e-3 s⁻¹,
      1 mV/s, in an earlier version). At the programme start that slope is the RHS at
      the exact equilibrium (zero current); at a vertex or step-limit boundary it
      continues the previous piece's end slope (start_slope), so the current is
      continuous through a vertex.
    """
    shifts, weights = _dispersion_nodes(model)
    eta_max = _marcus_eta_max(model, wave, shifts) if any(c.marcus for c in model.couples) else None
    rhs, jac, full, rates_grid = _kinetic_rhs(model, shifts, eta_max)
    n_sites, k = len(shifts), len(model.couples)
    n_el = np.array([c.n for c in model.couples], float)
    f = FARADAY / (GAS_CONSTANT * model.T_K)
    N = _cumulative_n(model)
    y = np.zeros(n_sites * k)  # the programme starts at equilibrium
    out = np.zeros_like(t)
    segs = _segments(wave)
    prev = None  # (slope of d at the end of the last piece, its dE/dt)
    average = average and np.unique(t).size > 1
    runs = []  # (piece start, dense output, e0, t0, slope): z at the interval ends

    def start_slope(ta: float, e_a: float, e0: float, t0: float, slope: float) -> np.ndarray:
        """dd/dt at a piece start: exact at the programme start, continuous elsewhere.

        At t = 0 the state is the exact equilibrium (d = 0), so the RHS is exact. At a
        vertex or step-limit boundary the handed-over state carries solver error, which
        R(d) would multiply by ks·exp(|η|); instead dd/dt = S·R(d) - dx_eq/dE·dE/dt is
        continued from the previous piece's end slope, changing only the sweep term.
        """
        if prev is None:
            return rhs(ta, y, e0, t0, slope)
        end_slope, old_rate = prev
        dxdE = _equilibrium(model, np.array([e_a]), shifts)[1][:, :k, 0].ravel()
        return end_slope - dxdE * (slope - old_rate)

    for (t0, t1, e0, slope), m in zip(segs, _segment_masks(segs, t)):
        pieces = _step_pieces(model, t0, t1, e0, slope)
        starts = np.array([p[0] for p in pieces])
        which = np.clip(np.searchsorted(starts, t[m], side="right") - 1, 0, len(pieces) - 1)
        for j, (ta, tb, max_step) in enumerate(pieces):
            sol = solve_ivp(
                rhs,
                (ta, tb),
                y,
                method="Radau",
                jac=jac,
                args=(e0, t0, slope),
                rtol=KINETIC_RTOL,
                atol=KINETIC_ATOL,
                max_step=max_step,
                dense_output=True,
            )
            if not sol.success:
                raise RuntimeError(f"surface kinetics solver failed: {sol.message}")
            first = start_slope(ta, e0 + slope * (ta - t0), e0, t0, slope)
            tm = t[m][which == j]
            runs.append((ta, sol.sol, e0, t0, slope))
            if tm.size and not average:
                dd = _dense_derivative(sol.sol, tm, first)
                dzdE = np.einsum(
                    "skt,k->st", _equilibrium(model, e0 + slope * (tm - t0), shifts)[1], N
                )
                # z - z_eq = Σ_j<k (N_j - N_k)·d_j, since d_k = -Σ_j<k d_j
                dz_dev = np.einsum("skt,k->st", dd.reshape(n_sites, k, -1), N[:-1] - N[-1])
                by_slope = dzdE * slope + dz_dev
                # Where the couple is slow on the sweep's time scale, Σ n·R(d) is the
                # better current: the slope form is then a near-cancelling sum of two
                # large terms (a narrow Frumkin x_eq at g = 1.99 with ks = 1 s⁻¹ was 1e-4
                # of i_p off), while R carries an error of only m·atol.
                d_k = sol.sol(tm).reshape(n_sites, k, -1)
                d_t = np.concatenate([d_k, -d_k.sum(axis=1, keepdims=True)], axis=1)
                r, K = rates_grid(e0 + slope * (tm - t0), d_t)
                m_loc = np.max(K / (n_el[None, :, None] * f * abs(slope)), axis=1)
                by_rate = np.einsum("skt,k->st", r, n_el)
                current = np.where(m_loc <= RATE_FORM_MAX_M, by_rate, by_slope)
                out[np.flatnonzero(m)[which == j]] = weights @ current
            y = sol.y[:, -1]
            prev = (_dense_derivative(sol.sol, np.array([tb]), first)[:, 0], slope)
    if average:
        return _interval_average(t, lambda tq: _z_from_runs(model, runs, tq), wave)
    return out


def _z_from_runs(model: SurfaceModel, runs: list, tq: np.ndarray) -> np.ndarray:
    """z of a kinetic layer at times tq in the forms of _z_forms: z_eq(E) + Σ_j<k (N_j - N_k)·d_j.

    `runs` holds (start, dense output of the carried deviations, e0, t0, slope) in time
    order; a time on a piece boundary is taken from the piece that starts there (z is
    continuous across it). The deviation term is the same in both forms (Σ d = 0).
    """
    shifts, weights = _dispersion_nodes(model)
    N = _cumulative_n(model)
    k = len(model.couples)
    E = np.empty_like(tq)
    dev = np.empty_like(tq)
    for j, sel in _runs_holding(runs, tq):
        _, dense, e0, t0, slope = runs[j][:5]
        E[sel] = e0 + slope * (tq[sel] - t0)
        d = dense(tq[sel]).reshape(len(shifts), k, -1)
        dev[sel] = weights @ np.einsum("skt,k->st", d, N[:-1] - N[-1])
    return _z_eq(model, E) + dev


def _runs_holding(runs: list, tq: np.ndarray):
    """(run index, mask of tq) for each run holding some of tq; runs start with their start
    time, in time order, and a boundary time belongs to the run that starts there."""
    starts = np.array([r[0] for r in runs])
    idx = np.clip(np.searchsorted(starts, tq, side="right") - 1, 0, len(runs) - 1)
    return [(j, idx == j) for j in np.unique(idx)]


# ------------------------------------------- Frumkin past νGθ_T = 2 (phase path)
# One couple, Butler–Volmer, finite ks: the population law (Laviron–Roullier 1980, eq. 3) in
# χ = x_R, the reduced fraction; history selects the branch. The law runs on the
# core (layers.SurfaceLayerBlock); these helpers give its start, its step grading and the
# closed forms of the window.
def _phase_q(g: float) -> float:
    """q = tanh(u_s/2) = √(1 - 2/g) at the spinodal; 0 for g ≤ 2 (no spinodal)."""
    return math.sqrt(1 - 2 / g) if g > 2 else 0.0


def _phase_spinodal_c(g: float) -> float:
    """|φ(u_s)| = 2(q/(1 - q²) - atanh q): the spinodal in c = nf(E - E_c); 0 for g ≤ 2.

    φ(u) = u - g·tanh(u/2), u_s = 2·atanh q, g = 2/(1 - q²). The two terms cancel as
    g → 2⁺ (|φ_s| ≈ 4q³/3), so below q = 0.1 the series Σ_j≥1 (2j/(2j + 1))·q^(2j+1) is
    summed instead (24 terms reach q^49 < 1e-49).
    """
    q = _phase_q(g)
    if q < 0.1:
        return 2 * sum(2 * j / (2 * j + 1) * q ** (2 * j + 1) for j in range(1, 25))
    return 2 * (q / (1 - q * q) - math.atanh(q))


def _phase_centre_V(model: SurfaceModel) -> float:
    """E_c = E0' + ((μ - β) + (λ - γ))·RT/nF, the centre of the gap (c = 0), V."""
    c = model.couples[0]
    f = FARADAY / (GAS_CONSTANT * model.T_K)
    return c.E0 + ((model.mu - model.beta) + (model.lam - model.gamma)) / (c.n * f)


def phase_spinodals_V(model: SurfaceModel) -> tuple[float, float]:
    """(E_s-, E_s+): ends of the metastable branches, V; equal to E_c for g ≤ 2.

    E_s± = E_c ± |φ(u_s)|·RT/nF; a slow anodic sweep on the reduced branch jumps past
    E_s+, a cathodic one on the oxidised branch past E_s-.
    """
    f = FARADAY / (GAS_CONSTANT * model.T_K)
    half = _phase_spinodal_c(model.g) / (model.couples[0].n * f)
    e_c = _phase_centre_V(model)
    return e_c - half, e_c + half


def phase_hysteresis_V(model: SurfaceModel) -> float:
    """Slow-scan (ks/v → ∞) hysteresis W₀ = 2|φ(u_s)|·RT/nF, V; 0 for g ≤ 2."""
    lo, hi = phase_spinodals_V(model)
    return hi - lo


def _phase_exchange(model: SurfaceModel, chi: float) -> float:
    """Q(χ) = k_ox·χ/ks on the equilibrium through χ (= k_red·(1 - χ)/ks).

    (1 - χ)^(1-α)·χ^α·exp{-2[(1 - α)β + αμ](1 - χ) - 2[(1 - α)γ + αλ]χ}: the rate of
    either one-way flux at a quasi-equilibrium population χ, in units of ks.
    """
    a = model.couples[0].alpha
    expo = -2 * ((1 - a) * model.beta + a * model.mu) * (1 - chi)
    expo -= 2 * ((1 - a) * model.gamma + a * model.lam) * chi
    return (1 - chi) ** (1 - a) * chi**a * math.exp(expo)


def phase_fold_delay_V(model: SurfaceModel, scan_rate_V_s: float, anodic: bool) -> float:
    """Lag of the jump past its spinodal at sweep rate v (ks/v large), V; nan for g ≤ 2.

    Slow passage through a saddle-node (checked by integration to ≤ 3 %
    at m = 1e6): ΔE_s = (RT/nF)·a₁·[ε²/(2g²q·Q_s²)]^(1/3), ε = nFv/(RT·ks), χ_s = (1 ± q)/2
    the spinodal the sweep leaves from (+ anodic, from the reduced branch). An asymptote
    for large ks/v and g clear of 2 (|g - 2| ≫ (ε/Q_c)^(2/5)), not a law at every v.
    """
    g = model.g
    if g <= 2:
        return math.nan
    c = model.couples[0]
    nf = c.n * FARADAY / (GAS_CONSTANT * model.T_K)
    q = _phase_q(g)
    eps = nf * scan_rate_V_s / c.ks_s
    q_s = _phase_exchange(model, (1 + q) / 2 if anodic else (1 - q) / 2)
    return AIRY_A1 * (eps**2 / (2 * g * g * q * q_s * q_s)) ** (1 / 3) / nf


def _phase_start(model: SurfaceModel, E: float, anodic: bool) -> float:
    """Initial χ = x_R at E_start; ValueError on the product side of the gap.

    Outside the bistable window (and for g ≤ 2) the equilibrium is unique. Inside it the
    start is accepted only on the reactant side of E_c (c ≤ 0 before an anodic sweep,
    c ≥ 0 before a cathodic one), on the reactant-rich branch, the one continuous with
    the unique root outside the window, so the start is continuous in every parameter.
    Each bracket below holds one monotone piece of φ(u) = u - g·tanh(u/2) and a sign
    change of φ - c (|φ(u) - u| ≤ g).
    """
    c = float(_frumkin_centre_target(model, E))
    g = model.g
    cpl = model.couples[0]
    # c is a difference of terms of size `scale`: a start exactly at E_c can come out as
    # c = ±1e-15, and the start accepts c = 0 on both sides (c ≤ 0 anodic, c ≥ 0 cathodic)
    scale = abs(c) + abs(model.mu - model.beta) + abs(model.lam - model.gamma)
    scale += cpl.n * FARADAY / (GAS_CONSTANT * model.T_K) * (abs(E) + abs(cpl.E0))
    if abs(c) <= 64 * np.finfo(float).eps * scale:
        c = 0.0
    lo, hi = c - abs(g) - 1.0, c + abs(g) + 1.0
    if g > 2:
        u_s = 2 * math.atanh(_phase_q(g))
        phi_s = _phase_spinodal_c(g)
        reactant = c <= 0 if anodic else c >= 0
        outside = abs(c) > phi_s
        if not (reactant or outside):
            e_lo, e_hi = phase_spinodals_V(model)
            raise ValueError(
                f"the scan starts inside the bistable window ({e_lo:.4g} to {e_hi:.4g} V) "
                f"on the product side of its centre E_c = {_phase_centre_V(model):.4g} V: "
                "start the scan further on the reactant side, or outside the window"
            )
        reduced_branch = c < 0 if outside else anodic
        if reduced_branch:
            hi = -u_s
        else:
            lo = u_s
    u = brentq(lambda x: x - g * math.tanh(0.5 * x) - c, lo, hi, xtol=1e-15)
    return float(expit(-u))


def _graded_pieces(t0, t1, e0, slope, centres, base_V, window_V):
    """Split one leg into (ta, tb, max_step) pieces graded around each (centre, width).

    The scheme of _step_pieces with several centres: width/STEPS_PER_WIDTH within ±width
    of a centre, then a step ∝ the distance δ on shells δ ∈ [w·2^j, w·2^(j+1)] out to
    window_V, base_V beyond; every step capped at base_V. The smallest limit wins.
    """
    shell_sets = []
    for centre, width in centres:
        shells, r = [(width, min(width / STEPS_PER_WIDTH, base_V))], width
        while r < window_V:
            shells.append((min(2 * r, window_V), min(r / STEPS_PER_WIDTH, base_V)))
            r *= 2
        shell_sets.append((centre, shells))
    edges = sorted({c + s * rr for c, shells in shell_sets for rr, _ in shells for s in (-1, 1)})

    def step_at(E: float) -> float:
        """Step limit (V) at potential E."""
        out = base_V
        for centre, shells in shell_sets:
            dist = abs(E - centre)
            out = min(out, next((st for rr, st in shells if dist < rr), base_V))
        return out

    v = abs(slope)
    e1 = e0 + slope * (t1 - t0)
    lo_e, hi_e = min(e0, e1), max(e0, e1)
    bounds = [lo_e, *(e for e in edges if lo_e < e < hi_e), hi_e]
    pieces = []
    for ea, eb in zip(bounds[:-1], bounds[1:]):
        ta, tb = sorted((t0 + (ea - e0) / slope, t0 + (eb - e0) / slope))
        pieces.append((ta, tb, step_at(0.5 * (ea + eb)) / v))
    pieces.sort()
    pieces[0] = (t0, *pieces[0][1:])
    pieces[-1] = (pieces[-1][0], t1, pieces[-1][2])
    for i in range(1, len(pieces)):
        pieces[i] = (pieces[i - 1][1], *pieces[i][1:])
    return [p for p in pieces if p[1] > p[0]]


def _phase_step_pieces(model: SurfaceModel, t0: float, t1: float, e0: float, slope: float):
    """Step pieces of one leg on the phase path (two regimes of g).

    ε = nFv/(RT·ks), Q_c = Q(½), g_x = (ε/Q_c)^(2/5) the cusp crossover.
    Near-critical, g < 2 + g_x: one graded region about E_c, its core W(g) (g < 2)
    floored at (ε/Q_c)^(3/5)·RT/nF, the kinetic width of a passage through the cusp.
    Beyond: one region about the jump the sweep runs into, E_s± ± ΔE_s, core ΔE_s (the
    bottleneck scale); the spike inside the jump, narrower still, is left to Radau's
    error control: the grading only keeps a step from crossing the fold unseen.
    """
    cpl = model.couples[0]
    nf = cpl.n * FARADAY / (GAS_CONSTANT * model.T_K)
    base_V = peak_scale_V(model, narrowed=False) / STEPS_PER_WIDTH
    window = FRUMKIN_WINDOW_RT / nf
    g = model.g
    v = abs(slope)
    ratio = nf * v / cpl.ks_s / _phase_exchange(model, 0.5)  # ε/Q_c
    if g < 2 + ratio**0.4:
        core = ratio**0.6 / nf
        if g < 2:
            core = max(core, _frumkin_width(g) / nf)
        centres = [(_phase_centre_V(model), core)]
    else:
        anodic = slope > 0
        delay = phase_fold_delay_V(model, v, anodic)
        e_lo, e_hi = phase_spinodals_V(model)
        centres = [((e_hi + delay) if anodic else (e_lo - delay), delay)]
    return _graded_pieces(t0, t1, e0, slope, centres, base_V, max(window, 4 * centres[0][1]))


def _spike_fwhm_V(E: np.ndarray, i: np.ndarray) -> float:
    """FWHM (V) of the largest |i| feature of one leg sampled at the solver's own steps."""
    k = int(np.argmax(np.abs(i)))
    if i[k] == 0:
        return math.inf
    above = np.abs(i) >= 0.5 * abs(i[k])
    lo = hi = k
    while lo > 0 and above[lo - 1]:
        lo -= 1
    while hi < len(i) - 1 and above[hi + 1]:
        hi += 1
    return float(abs(E[hi] - E[lo]))


# Square-scheme state order: Red, Ox, HRed, HOx; electrons removed from Red, as in N.
SQUARE_N = np.array([0.0, 1.0, 0.0, 1.0])


def _square_parts(model: SurfaceModel):
    """Equilibrium, rate matrix and current of the 4-state square, as functions of E.

    Laviron 1980 eqs. (10)-(15) on fractions x = (Red, Ox, HRed, HOx), Σx = 1 (eq. 19),
    with Butler–Volmer factors from _rate_factors (exact Nernst ratio at any η) and
    protonations k_f = k_H·10^-pH, k_b = k_H·10^-pKa. Every step satisfies detailed
    balance at x_eq(E) because E0'(HOx/HRed) comes from the cycle (square_E0_H).
    """
    sq = model.square
    cpl = model.couples[0]
    f = FARADAY / (GAS_CONSTANT * model.T_K)
    e0, e0h = cpl.E0, square_E0_H(model)
    ln_k2 = LN10 * (sq.pKa_red - sq.pH)
    # (from, to, forward, backward) for the two protonations, constant in E
    kf1, kb1 = sq.kH_ox * 10.0**-sq.pH, sq.kH_ox * 10.0**-sq.pKa_ox  # Ox ⇌ HOx
    kf2, kb2 = sq.kH_red * 10.0**-sq.pH, sq.kH_red * 10.0**-sq.pKa_red  # Red ⇌ HRed
    base = np.zeros((4, 4))
    for i, j, kf, kb in ((1, 3, kf1, kb1), (0, 2, kf2, kb2)):
        base[i, i] -= kf
        base[j, i] += kf
        base[j, j] -= kb
        base[i, j] += kb

    def equilibrium(E: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """x_eq (4, nt) and dx_eq/dE (4, nt): log p = (0, a1, ln K2, ln K2 + a2)."""
        E = np.atleast_1d(np.asarray(E, float))
        logs = np.stack([0 * E, f * (E - e0), ln_k2 + 0 * E, ln_k2 + f * (E - e0h)])
        q = np.exp(logs - logs.max(axis=0))
        q /= q.sum(axis=0)
        # d ln p_j/dE = f(N_j - <N>), as for a chain; Σ_i p_i(N_j - N_i) has no cancellation
        dev = (SQUARE_N[:, None, None] - SQUARE_N[None, :, None]) * q[None, :, :]
        return q, f * q * dev.sum(axis=1)

    def et_factors(E: float) -> tuple[float, float, float, float]:
        """k_ox, k_red of Ox/Red and of HOx/HRed at E, s⁻¹."""
        ox1, red1 = _rate_factors(f * (E - e0), cpl.alpha)
        ox2, red2 = _rate_factors(f * (E - e0h), sq.alpha)
        return cpl.ks_s * ox1, cpl.ks_s * red1, sq.ks_s * ox2, sq.ks_s * red2

    def matrix(E: float) -> np.ndarray:
        """dx/dt = M(E)·x; also the exact map for deviations, since M·x_eq = 0."""
        ox1, red1, ox2, red2 = et_factors(E)
        M = base.copy()
        for i, j, kf, kb in ((0, 1, ox1, red1), (2, 3, ox2, red2)):  # oxidations i → j
            M[i, i] -= kf
            M[j, i] += kf
            M[j, j] -= kb
            M[i, j] += kb
        return M

    def current(E: np.ndarray, d: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Anodic flux per FΓ, Σ over both couples of k_ox·d_red - k_red·d_ox, and the
        larger k_ox + k_red of the two couples (for the local m), both (nt,)."""
        out, k_sum = np.empty(len(E)), np.empty(len(E))
        for i, e in enumerate(E):
            ox1, red1, ox2, red2 = et_factors(float(e))
            out[i] = ox1 * d[0, i] - red1 * d[1, i] + ox2 * d[2, i] - red2 * d[3, i]
            k_sum[i] = max(ox1 + red1, ox2 + red2)
        return out, k_sum

    return equilibrium, matrix, current


def _equilibrium_slope(model: SurfaceModel):
    """E -> dz_eq/dE (V⁻¹, per FΓ) of a reversible layer: its pseudo-capacitance."""
    f = FARADAY / (GAS_CONSTANT * model.T_K)
    if model.has_interactions:
        n = model.couples[0].n
        return lambda E: n * _frumkin_slope(model, _frumkin_logit(model, np.atleast_1d(E)))
    N = _cumulative_n(model)
    shifts, weights = _dispersion_nodes(model)

    def slope(E):
        """Site-averaged f·Var(N) at each E."""
        p = _nernst_fractions(model, np.atleast_1d(E)[None, :], shifts[:, None])
        return weights @ (f * _nernst_slope_factor(p, N))

    return slope


# Relative tolerance of a kinetic layer behind R_u in absolute fractions (_LayerLaw).
# rtol acts on x itself there, not on the small deviation x - x_eq of _kinetic_rhs, so
# KINETIC_RTOL left ~1.5e-6 of i_p on such a layer; 1e-9 gives ~5e-8, inside the 1.5e-7
# that the deviation form reached, at ~10⁴ RHS per cycle.
OHMIC_LAYER_RTOL = 1e-9
_NO_SPECIES = np.zeros(0)  # a surface layer exchanges nothing with a solution


class _LayerLaw:
    """A kinetic layer as a rate law in absolute fractions, per FΓ.

    Every finite-rate layer that _ohmic_layer integrates (Langmuir or Frumkin couple, chain,
    E0' dispersion, Butler–Volmer or Marcus, the 4-state square) is written as T electron
    transfers src → dst between the states of a site, R = k_ox·x_src - k_red·x_dst, plus a
    constant chemical rate matrix (the square's protonations). The states z are the absolute
    fractions of every state of every site (n_sites·(k+1), or 4 for the square; each site
    sums to 1), not the deviations d = x - x_eq(E_eff) of _kinetic_rhs. Behind R_u those
    carry -x_eq'(E_eff)·dE_eff/dt, so the fast Kirchhoff term (u/r - i_F)/c reaches every
    row: Radau then refreshed its Jacobian every step and took 40-90 k steps per cycle
    (33-79 s and more). In (z, u) the fast variable sits in u's row alone and the
    same model, floor and integrator take ~10³ steps (Hairer & Wanner
    VI.1, VI.3).

    `terms` has the signature of solution.BoundaryBlock.terms with no solution species, so
    the echem-lab 2.0 core can take this law as a boundary block; its units
    are per FΓ (fractions, s⁻¹) rather than SI. `rates` is its cheap part, for the RHS.
    """

    def __init__(self, model: SurfaceModel, wave: Waveform):
        f = FARADAY / (GAS_CONSTANT * model.T_K)
        src, dst, ks, nf, e0, cw, groups = [], [], [], [], [], [], []
        self.K0 = None  # constant chemical rate matrix (the square's protonations)
        self.inter = None
        if model.square is not None:
            sq, cpl = model.square, model.couples[0]
            self.n_sites, self.n_states = 1, 4
            self.N, self.weights = SQUARE_N, np.ones(1)
            # Ox/Red (Red 0 → Ox 1) and HOx/HRed (HRed 2 → HOx 3), Laviron 1980 as _square_parts
            pairs = ((0, 1, cpl.ks_s, cpl.alpha, cpl.E0), (2, 3, sq.ks_s, sq.alpha,
                                                           square_E0_H(model)))  # fmt: skip
            for j, (i0, i1, k_s, a, ee0) in enumerate(pairs):
                src.append(i0), dst.append(i1), ks.append(k_s), nf.append(f), e0.append(ee0)
                cw.append(1.0)
                groups.append((slice(j, j + 1), self._bv(a)))
            K0 = np.zeros((4, 4))
            for i, j, kf, kb in (
                (1, 3, sq.kH_ox * 10.0**-sq.pH, sq.kH_ox * 10.0**-sq.pKa_ox),  # Ox ⇌ HOx
                (0, 2, sq.kH_red * 10.0**-sq.pH, sq.kH_red * 10.0**-sq.pKa_red),  # Red ⇌ HRed
            ):
                K0[i, i] -= kf
                K0[j, i] += kf
                K0[j, j] -= kb
                K0[i, j] += kb
            self.K0 = K0
            self.x0 = lambda E: _square_parts(model)[0](E)[0]
        else:
            shifts, weights = _dispersion_nodes(model)
            eta_max = None
            if any(c_.marcus for c_ in model.couples):
                # E_eff stays between the vertices: the same table serves (as _ohmic_layer)
                eta_max = _marcus_eta_max(model, wave, shifts) + MARCUS_ETA_ROUND
            k = len(model.couples)
            self.n_sites, self.n_states = len(shifts), k + 1
            self.N, self.weights = _cumulative_n(model), weights
            for j, c_ in enumerate(model.couples):  # transitions grouped by couple
                start = len(src)
                for s, (shift, w) in enumerate(zip(shifts, weights)):
                    src.append(s * (k + 1) + j), dst.append(s * (k + 1) + j + 1)
                    ks.append(c_.ks_s), nf.append(c_.n * f), e0.append(c_.E0 + shift)
                    cw.append(w * c_.n)
                exps = self._marcus(c_, model.T_K, eta_max) if c_.marcus else self._bv(c_.alpha)
                groups.append((slice(start, len(src)), exps))
            if model.has_interactions:  # one couple, one site (validate): Laviron–Roullier
                self.inter = (
                    np.array([-2 * model.lam, -2 * model.mu]),  # ∂ ln k_ox/∂(x_R, x_O)
                    np.array([-2 * model.gamma, -2 * model.beta]),  # ∂ ln k_red/∂(x_R, x_O)
                )
            self.x0 = lambda E: _equilibrium(model, np.atleast_1d(E), shifts)[0][..., 0]
        self.size = m = self.n_sites * self.n_states
        self.names = tuple(f"x{j}" for j in range(m))
        # cap on ln(common prefactor / ks), per transition or one for all: EXP_CAP here;
        # the core's layer blocks lower it to a rate cap (layers.RATE_CAP_T)
        self.cap = np.full(len(src), EXP_CAP)
        self.src, self.dst = np.array(src), np.array(dst)
        self.ks, self.nf, self.e0 = np.array(ks, float), np.array(nf), np.array(e0)
        self.cw = np.array(cw, float)  # electrons × site weight: current per unit rate
        self.groups = groups
        n_t = len(src)
        self.P_src = np.zeros((n_t, m))
        self.P_src[np.arange(n_t), self.src] = 1.0
        self.P_dst = np.zeros((n_t, m))
        self.P_dst[np.arange(n_t), self.dst] = 1.0
        self.B = (self.P_dst - self.P_src).T  # (m, T): R leaves src, enters dst
        # one Butler–Volmer couple on one site, no interactions: the common fitting case,
        # whose RHS runs ~10⁴ times per sweep in plain floats (array overhead dominated)
        self.single = None
        if model.square is None and n_t == 1 and not model.has_interactions:
            c_ = model.couples[0]
            if not c_.marcus:
                self.single = (c_.ks_s, c_.n * f, c_.E0, c_.alpha, float(c_.n))

    def _rates_single(self, E: float, z: np.ndarray):
        """rates() for self.single: k_ox·x_R - k_red·x_O with the capped prefactor."""
        ks, nf, e0, a, n = self.single
        arg = nf * (E - e0)
        a_ox, a_red = (1 - a) * arg, -a * arg
        top = max(a_ox, a_red)
        pref = ks * math.exp(min(top, float(self.cap[0])))
        R = pref * (math.exp(a_ox - top) * z[0] - math.exp(a_red - top) * z[1])
        return np.array([-R, R]), n * R

    @staticmethod
    def _bv(a: float):
        """Butler–Volmer exponents (ln k_ox/k_s, ln k_red/k_s) and their arg-slopes."""
        return lambda arg: ((1 - a) * arg, -a * arg, 1 - a + 0 * arg, -a + 0 * arg)

    @staticmethod
    def _marcus(c_: SurfaceCouple, T_K: float, eta_max: float):
        """Marcus exponents as _exponents (which refuses arg outside the table), and slopes."""
        exps = _exponents(c_, T_K, eta_max)
        lam = c_.lambda_eV * FARADAY / (GAS_CONSTANT * T_K)
        dL = _marcus_spline(lam, eta_max).derivative()

        def marcus(arg):
            """(L + arg, L, L' + 1, L')."""
            a_ox, a_red = exps(arg)
            d = dL(arg)
            return a_ox, a_red, d + 1.0, d

        return marcus

    def initial(self, E_start: float, c_bulk: np.ndarray | None = None) -> np.ndarray:
        """Equilibrium fractions at E_start (Nernst, Frumkin or the square's), flat."""
        return np.asarray(self.x0(np.array([float(E_start)])), float).reshape(self.size)

    def atol(self) -> np.ndarray:
        """KINETIC_ATOL on every fraction."""
        return np.full(self.size, KINETIC_ATOL)

    def _factors(self, E, z):
        """k_ox, k_red (T, nt) and their slopes d ln k/dE, and the Frumkin x-gradients."""
        E = np.atleast_1d(np.asarray(E, float))
        arg = self.nf[:, None] * (E[None, :] - self.e0[:, None])
        a_ox, a_red = np.empty_like(arg), np.empty_like(arg)
        s_ox, s_red = np.empty_like(arg), np.empty_like(arg)
        for sl, exps in self.groups:
            a_ox[sl], a_red[sl], s_ox[sl], s_red[sl] = exps(arg[sl])
        g_ox = g_red = None
        if self.inter is not None:  # Laviron–Roullier eq. (3) on the absolute x_R, x_O
            g_ox, g_red = self.inter
            x2 = z.reshape(2, -1)
            a_ox = a_ox + g_ox @ x2
            a_red = a_red + g_red @ x2
        top = np.maximum(a_ox, a_red)
        cap = self.cap[:, None]
        pref = self.ks[:, None] * np.exp(np.minimum(top, cap))
        ox, red = pref * np.exp(a_ox - top), pref * np.exp(a_red - top)
        # above the cap the common prefactor stops following the larger exponent, so its
        # slope (in E and, with interactions, in x) is taken off both (as _KineticFilm)
        over = top > cap
        pick_ox = a_ox >= a_red
        s_top = np.where(over, np.where(pick_ox, s_ox, s_red), 0.0)
        d_ox = ox * self.nf[:, None] * (s_ox - s_top)
        d_red = red * self.nf[:, None] * (s_red - s_top)
        if g_ox is not None:
            g_top = np.where(pick_ox[0], g_ox[:, None], g_red[:, None]) * over[0]  # (2, nt)
            g_ox, g_red = g_ox[:, None] - g_top, g_red[:, None] - g_top
        return ox, red, d_ox, d_red, g_ox, g_red

    def rates(self, E, z: np.ndarray):
        """dz/dt and the faradaic current per FΓ (anodic > 0) at E_eff, z of shape (m,) or
        (m, nt) with E of shape () or (nt,)."""
        if self.single is not None and z.ndim == 1:
            return self._rates_single(float(E), z)
        z2 = z.reshape(self.size, -1)
        ox, red = self._factors(E, z2)[:2]
        R = ox * z2[self.src] - red * z2[self.dst]
        dz = self.B @ R
        if self.K0 is not None:
            dz = dz + self.K0 @ z2
        cur = self.cw @ R
        if z.ndim == 1:
            return dz[:, 0], float(cur[0])
        return dz, cur

    def terms(self, t: float, E: float, c0: np.ndarray, z: np.ndarray):
        """solution.DenseTerms at (t, E_eff, no species, z), per FΓ: dz/dt, the current
        and their exact Jacobian blocks in z and E_eff (empty flux blocks)."""
        from .solution import DenseTerms  # solution imports this module

        m = self.size
        z2 = z.reshape(m, 1)
        ox, red, d_ox, d_red, g_ox, g_red = self._factors(E, z2)
        ox, red, d_ox, d_red = ox[:, 0], red[:, 0], d_ox[:, 0], d_red[:, 0]
        xs, xd = z[self.src], z[self.dst]
        R = ox * xs - red * xd
        dR_dz = ox[:, None] * self.P_src - red[:, None] * self.P_dst
        if g_ox is not None:  # rate factors depend on (x_R, x_O) = z[0], z[1]
            dR_dz[0, :2] += ox[0] * xs[0] * g_ox[:, 0] - red[0] * xd[0] * g_red[:, 0]
        dR_dE = d_ox * xs - d_red * xd
        dz = self.B @ R
        dz_dz = self.B @ dR_dz
        if self.K0 is not None:
            dz = dz + self.K0 @ z
            dz_dz = dz_dz + self.K0
        none = np.zeros(0)
        return DenseTerms(
            dz=dz, flux=none, current=float(self.cw @ R), dz_dz=dz_dz,
            dz_dc=np.zeros((m, 0)), dz_dE=self.B @ dR_dE, dflux_dz=np.zeros((0, m)),
            dflux_dc=np.zeros((0, 0)), dflux_dE=none, dcur_dz=self.cw @ dR_dz,
            dcur_dc=none, dcur_dE=float(self.cw @ dR_dE),
        )  # fmt: skip

    def charge(self, z: np.ndarray) -> np.ndarray:
        """z = Σ N_j x_j over sites in the k+1 forms of _z_forms, for _interval_average."""
        x = z.reshape(self.n_sites, self.n_states, -1)
        return _z_forms(x, self.N, self.weights)


def _ohmic_layer(
    model: SurfaceModel,
    wave: Waveform,
    t: np.ndarray,
    r: float,
    c: float,
    average: bool = True,
    ladder: CPELadder | None = None,
) -> np.ndarray:
    """Current / (FΓ) of a layer behind an uncompensated resistance, charging included.

    Roullier & Laviron 1983, eq. (4), generalised to every layer regime. In units of FΓ
    (r = R_u·FAΓ in V s, c = C_dl/(FAΓ) in V⁻¹), with the ohmic drop u = i·r as a state:
    E_eff = E(t) - u and i = u/r = c·dE_eff/dt + i_F, so
        du/dt = dE/dt - (u/r - i_F)/c.
    A reversible layer has i_F = z_eq'(E_eff)·dE_eff/dt, which gives eq. (4) itself,
    du/dt = dE/dt - u/(r·(c + z_eq')). A finite-rate layer (Langmuir, Frumkin, chain,
    dispersion, Marcus, square) carries its absolute fractions x (_LayerLaw), never the
    deviations from x_eq(E_eff), which would put the fast term into every row, with
    i_F = Σ n·R(x, E_eff) and an exact Jacobian. The current is read from u.
    With `average` every layer returns its faradaic part averaged
    over each output interval (_interval_average, z from the state at E_eff) and its
    charging part c·dE_eff/dt + Σ i_b at the output time, as the R_u = 0 path adds
    C_dl·dE/dt sampled; for a finite-rate layer dE_eff/dt comes
    from u's dense-output slope, Radau's or (with a CPE) BDF's; for the
    reversible one as (u/r - Σ i_b)/(c + z_eq').
    Printed eqs. (1) and (4) are di/dE (their "d/dt" carries a 1/v), and (1) has R_u where
    (4) with C = 0 gives v; (4) is the one derived here.
    A CPE in place of C_dl (`ladder` in per-FΓ units, c its lumped C_∞) adds its
    branch currents i_b as states after u: i = u/r = c·dE_eff/dt + i_F + Σ i_b.
    """
    f = FARADAY / (GAS_CONSTANT * model.T_K)
    n_eff = effective_n(model)
    v = wave.scan_rate_V_s
    tau_min = OHMIC_TAU_MIN * peak_scale_V(model, narrowed=False) / v
    c = max(c, OHMIC_C_FLOOR * n_eff * f / 4, tau_min / r)
    segs = _segments(wave)
    i_scale = n_eff * f * v / 4 + c * v + _ladder_scale(ladder, v)
    atol_u = OHMIC_ATOL * r * i_scale
    nb = ladder.n if ladder is not None else 0

    if model.square is not None and model.reversible:
        model = replace(
            model,
            couples=(replace(model.couples[0], E0=square_apparent_E0(model)),),
            square=None,
        )
    if all(c_.reversible for c_ in model.couples) and model.square is None:
        zp = _equilibrium_slope(model)
        n_d = 0

        def core(tt, y, e0, t0, slope):
            """Eq. (4) in u: dE_eff/dt = (u/r - Σ i_b)/(c + z_eq'(E - u))."""
            u = y[0]
            zq = float(zp(e0 + slope * (tt - t0) - u)[0])
            return np.empty(0), (u / r - y[1:].sum()) / (c + zq)

    else:  # finite rates: absolute fractions, never deviations behind R_u (_LayerLaw)
        law = _LayerLaw(model, wave)
        n_d = law.size

        def core(tt, y, e0, t0, slope):
            """The fractions' rates at E_eff, and dE_eff/dt from Kirchhoff's law."""
            dz, i_f = law.rates(e0 + slope * (tt - t0) - y[n_d], y[:n_d])
            return dz, (y[n_d] / r - i_f - y[n_d + 1 :].sum()) / c

    # Reversible: eq. (4) in u alone, Radau at KINETIC_RTOL. Finite rates:
    # OHMIC_LAYER_RTOL on the absolute fractions, exact Jacobian. With a CPE, BDF at the
    # film's rtol (measured at α = 0.5, R_u 500 Ω, 0.01-1 V/s on the deviation form:
    # Radau took 3-7× the C_dl run's evaluations, BDF at KINETIC_RTOL was 10× off).
    method = "BDF" if nb else "Radau"
    rtol = OHMIC_FILM_RTOL if nb else (OHMIC_LAYER_RTOL if n_d else KINETIC_RTOL)

    def rhs(tt, y, e0, t0, slope):
        """Fractions, the ohmic drop u (du/dt = dE/dt - dE_eff/dt) and the CPE branches."""
        dy, dee = core(tt, y, e0, t0, slope)
        tail = [ladder.rhs(dee, y[n_d + 1 :])] if nb else []
        return np.concatenate([dy, [slope - dee], *tail])

    def jac(tt, y, e0, t0, slope):
        """Exact Jacobian from the law's blocks: dE_eff/dt = (u/r - i_F - Σ i_b)/c with
        i_F(z, E - u), so ∂(dE_eff/dt)/∂z = -∂i_F/∂z/c and ∂/∂u = (1/r + ∂i_F/∂E)/c; the
        branches by _ladder_jac (they enter only through Σ i_b: -1/c)."""
        tm = law.terms(tt, e0 + slope * (tt - t0) - y[n_d], _NO_SPECIES, y[:n_d])
        J = np.empty((n_d + 1, n_d + 1))
        J[:n_d, :n_d] = tm.dz_dz
        J[:n_d, n_d] = -tm.dz_dE
        J[n_d, :n_d] = tm.dcur_dz / c  # the u row is dE/dt - dE_eff/dt
        J[n_d, n_d] = -(1.0 / r + tm.dcur_dE) / c
        if not nb:
            return J
        col = np.zeros(n_d + 1)
        col[n_d] = 1.0 / c
        return _ladder_jac(J, col, ladder)

    def ladder_jac(tt, y, e0, t0, slope):
        """Reversible layer with a CPE: forward differences of u's row on u and on one
        branch (every branch enters only through Σ i_b, so one column serves all), the
        branch rows analytic (_ladder_jac)."""
        base = rhs(tt, y, e0, t0, slope)[:1]
        cols = np.empty((1, 2))
        for j in range(2):
            h = LADDER_FD_STEP * max(abs(y[j]), atol[j] / OHMIC_FILM_RTOL)
            yj = y.copy()
            yj[j] += h
            cols[:, j] = (rhs(tt, yj, e0, t0, slope)[:1] - base) / h
        return _ladder_jac(cols[:, :1], cols[:, 1], ladder).toarray()

    runs = []  # (piece start, dense output, e0, t0, slope, start slope): the average
    prev, first = None, None  # (end slope, dE/dt) of the last piece; start slope
    # the layer at equilibrium at E_start, no current yet, branches at rest
    y = np.zeros(n_d + 1 + nb)
    atol = np.full(n_d + 1 + nb, KINETIC_ATOL)
    if n_d:
        y[:n_d] = law.initial(wave.E_start)
        atol[:n_d] = law.atol()
    atol[n_d] = atol_u
    atol[n_d + 1 :] = atol_u / r
    out = np.zeros_like(t)
    for (t0, t1, e0, slope), sel in zip(segs, _segment_masks(segs, t)):
        for ta, tb, max_step in _step_pieces(model, t0, t1, e0, slope):
            sol = solve_ivp(
                rhs,
                (ta, tb),
                y,
                method=method,
                jac=jac if n_d else (ladder_jac if nb else None),
                args=(e0, t0, slope),
                rtol=rtol,
                atol=atol,
                max_step=max_step,
                dense_output=True,
            )
            if not sol.success:
                raise RuntimeError(f"ohmic-drop solver failed: {sol.message}")
            inside = sel & (t >= ta) & (t <= tb)
            if inside.any():
                out[inside] = sol.sol(t[inside])[n_d] / r
            if n_d:  # dy/dt at the piece start, for _dense_derivative
                if prev is None:  # rest: no current, so dE_eff/dt = 0 and du/dt = dE/dt
                    first = np.zeros_like(y)
                    first[n_d] = slope
                else:  # z, i_b and dE_eff/dt run on through a vertex; du/dt takes the jump
                    first = prev[0].copy()
                    first[n_d] += slope - prev[1]
                prev = (_dense_derivative(sol.sol, np.array([tb]), first)[:, 0], slope)
            runs.append((ta, sol.sol, e0, t0, slope, first))
            y = sol.y[:, -1]
    if average and np.unique(t).size > 1:
        st = _state_at(runs, t)
        E_eff = potential_at(wave, t) - st[n_d]
        # reversible: z = z_eq(E_eff), i_F = z_eq'·dE_eff/dt = (u/r - Σ i_b)·z'/(c + z')
        if n_d == 0:

            def z_at(tq):
                """z_eq at E_eff = E - u."""
                return _z_eq(model, potential_at(wave, tq) - _state_at(runs, tq)[0])

            zp = _equilibrium_slope(model)(E_eff)
            i_f = (st[0] / r - st[1:].sum(axis=0)) * zp / (c + zp)
        else:  # finite rates: z = Σ N_j x_j from the fractions, i_F from the law at E_eff

            def z_at(tq):
                """z of the fractions at tq, in the forms of _z_forms."""
                return law.charge(_state_at(runs, tq)[:n_d])

            # Charging c·dE_eff/dt + Σ i_b, with dE_eff/dt = dE/dt - du/dt from the slope of
            # u's dense-output polynomial, Radau or BDF (a CPE). u/r - i_F evaluates the rate
            # law on interpolated fractions, whose error it multiplies by k_ox + k_red (2e-5
            # of i_p at k_s 1e3 s⁻¹, 0.01 V/s, where c·dE_eff/dt is 1e-9 of it; with a CPE
            # 0.73 of i_max at k_s 1e6 s⁻¹, 3e12 s⁻¹ at the window's end).
            charging = c * _ohmic_sweep_rate(runs, t, n_d) + st[n_d + 1 :].sum(axis=0)
            i_f = st[n_d] / r - charging  # out is u/r: out - i_f is the charging
        out = out - i_f + _interval_average(t, z_at, wave)
    return out


def _ohmic_sweep_rate(runs: list, tq: np.ndarray, n_d: int) -> np.ndarray:
    """dE_eff/dt = dE/dt - du/dt at times tq from Radau or BDF pieces (start, dense output,
    e0, t0, slope, start slope), u the state at index n_d; pieces chosen as _state_at does."""
    starts = np.array([r_[0] for r_ in runs])
    idx = np.clip(np.searchsorted(starts, tq, side="right") - 1, 0, len(runs) - 1)
    out = np.empty(tq.size)
    for j in np.unique(idx):
        sel = idx == j
        _, sol, _, _, slope, first = runs[j]
        out[sel] = slope - _dense_derivative(sol, tq[sel], first)[n_d]
    return out


def _state_at(runs: list, tq: np.ndarray) -> np.ndarray:
    """State vectors (rows) at times tq from pieces (start, dense output, ...) in time order."""
    starts = np.array([r_[0] for r_ in runs])
    idx = np.clip(np.searchsorted(starts, tq, side="right") - 1, 0, len(runs) - 1)
    out = None
    for j in np.unique(idx):
        sel = idx == j
        val = runs[j][1](tq[sel])
        if out is None:
            out = np.empty((val.shape[0], tq.size))
        out[:, sel] = val
    return out


OHMIC_NEGLIGIBLE_NOTE = (
    "negligible: layer simulated at E_eff = E (drop ≤ 1e-6 of the narrowest peak width), "
    "double layer as an R_u·C_dl circuit"
)


def ohmic_bound(model: SurfaceModel, area_m2: float, wave: Waveform, Cdl_F: float) -> float:
    """Upper bound on the ohmic drop u = i·R_u anywhere in the programme, V.

    Faradaic: no peak of a layer is higher than N_total·FAΓ·v/W_s, W_s = peak_scale_V
    (the narrowest width the model can draw, below every actual FWHM): height × FWHM is
    ~0.9·v per electron for reversible (n f v/4 × 3.53/nf), irreversible (0.368 n f v ×
    2.45/nf) and Frumkin peaks alike, and dispersion or Marcus kinetics only broaden.
    A finite film's current is the reversible layer's convolved with Aoki's θ2 kernel
    (positive, unit integral), so it never exceeds the layer's bound. Charging: C·v.
    """
    n_total = float(_cumulative_n(model)[-1])
    fag = FARADAY * area_m2 * model.Gamma_mol_cm2 * MOL_CM2_TO_MOL_M2
    v = wave.scan_rate_V_s
    return model.Ru_ohm * (fag * n_total * v / peak_scale_V(model) + Cdl_F * v)


def ohmic_negligible(model: SurfaceModel, area_m2: float, wave: Waveform, Cdl_F: float) -> bool:
    """True when R_u moves E_eff by ≤ OHMIC_NEGLIGIBLE of the narrowest peak width and the
    R_u·C_dl time constant is ≤ OHMIC_NEGLIGIBLE of the time to sweep that width. Never
    for the phase law: peak_scale_V is the broad Langmuir scale there,
    which does not bound the jump's spike (g 3, k_s 1e6 s⁻¹, v 1e-5 V/s, R_u 1 kΩ: 15 nV
    "negligible" against an iR of volts at the spinodal), nor where peak_scale_V does not
    bound the narrowest peak (_peak_scale_bounds: strong self-acceleration)."""
    if _on_phase_path(model) or not _peak_scale_bounds(model):
        return False
    w_s = peak_scale_V(model)
    tau = model.Ru_ohm * Cdl_F
    return (
        ohmic_bound(model, area_m2, wave, Cdl_F) <= OHMIC_NEGLIGIBLE * w_s
        and tau * wave.scan_rate_V_s <= OHMIC_NEGLIGIBLE * w_s
    )


# Below this (τ/Δt)^α a negligible R_u in series with a CPE is the CPE alone (Q·ψ_α): the
# circuit's ODE is then too stiff for BDF (it failed at R_u·C_∞ ≈ 2.6e-8·Δt, R_u = 0.1 Ω,
# Q = 10 nF, α = 0.8), and here R_u·C_∞ ≥ 6e-7·Δt (α = 0.5; 0.37 → 0.95 of (τ/Δt)^α·Δt
# for α = 0.8 → 0.99), a 25× margin (measured).
CPE_SERIES_LIMIT = 1e-5
CPE_NEGLIGIBLE_NOTE = (
    "negligible: layer simulated at E_eff = E (drop ≤ 1e-6 of the narrowest peak width), "
    "CPE as an R_u–CPE circuit (its R–C ladder)"
)


def _cpe_column(wave: Waveform, t: np.ndarray, alpha: float) -> np.ndarray:
    """ψ_α of background.cpe_column (imported here: background imports this module)."""
    from .background import cpe_column

    return cpe_column(wave, t, alpha)


def _cpe_negligible(
    model: SurfaceModel, area_m2: float, wave: Waveform, t: np.ndarray, Q: float, alpha: float
) -> bool:
    """ohmic_negligible for a CPE (Q, α) in place of C_dl: the largest drop, with the CPE's
    largest current at R_u = 0 (Q·max|ψ_α| over the output times and the knots) in place of
    C_dl·v, is ≤ OHMIC_NEGLIGIBLE of the narrowest width. No time-constant condition: the
    charging is then the R_u–CPE circuit itself (_cpe_negligible_charging), not a limit."""
    from .background import cpe_knots

    # no bound on the jump's spike (ohmic_negligible) or a runaway peak
    if _on_phase_path(model) or not _peak_scale_bounds(model):
        return False
    probe = np.union1d(t, np.nextafter(cpe_knots(wave)[0][1:], 0.0))
    i_cpe = Q * float(np.max(np.abs(_cpe_column(wave, probe, alpha))))
    drop = ohmic_bound(model, area_m2, wave, 0.0) + model.Ru_ohm * i_cpe
    return drop <= OHMIC_NEGLIGIBLE * peak_scale_V(model)


def _cpe_negligible_charging(
    wave: Waveform, t: np.ndarray, Ru_ohm: float, Q: float, alpha: float
) -> np.ndarray:
    """CPE current through a negligible R_u: the R_u–CPE circuit (cpe_series_current), or
    Q·ψ_α when its time constant τ = (R_u·Q)^(1/α) is so short that (τ/Δt)^α ≤
    CPE_SERIES_LIMIT, Δt the shortest output interval. (τ/t)^α·Γ(2−α)/Γ(2−2α) is the leading
    relative correction of the circuit to Q·ψ_α (the expansion of Qs^α/(1 + R_uQs^α)), so
    the first sample after a knot is off by ≤ 1e-5 and later ones by less."""
    tau = (Ru_ohm * Q) ** (1.0 / alpha)
    if (tau / _output_dt(t, wave)) ** alpha <= CPE_SERIES_LIMIT:
        return Q * _cpe_column(wave, t, alpha)
    return cpe_series_current(wave, t, Ru_ohm, Q, alpha)


def _rc_sweep_rate(wave: Waveform, t: np.ndarray, tau: float) -> np.ndarray:
    """dE_eff/dt of a pure R·C circuit driven by the sweep, starting from rest at E_start.

    Each change Δv of the sweep rate at time t_k (the start, every vertex) relaxes in as
    Δv·(1 - exp(-(t - t_k)/τ)); τ = 0 gives the plain sweep rate.
    """
    if tau <= 0:
        return _sweep_rate(wave, t)
    out = np.zeros_like(t)
    prev = 0.0
    for t0, _, _, rate in _segments(wave):
        on = t >= t0
        out[on] += (rate - prev) * -np.expm1(-(t[on] - t0) / tau)
        prev = rate
    return out


# ------------------------------------------------ CPE behind R_u: an R–C ladder
# The ladder (CPELadder, cpe_ladder and their constants) lives in elements.py, imported
# above.
# Forward-difference step of the layer rows' Jacobian behind R_u with a CPE (_ohmic_layer),
# relative to max(|y|, atol/rtol): √(machine ε), the usual choice for one-sided differences.
LADDER_FD_STEP = 1.5e-8


def _ladder_jac(J, col: np.ndarray, ladder: CPELadder) -> sparse.csc_matrix:
    """Jacobian of a state (y, q) behind R_u with the ladder's branch currents appended.

    J: Jacobian of (y, q), q last, branches held. col: ∂(rhs of y and q)/∂i_b, the same for
    every branch, since branches enter only through Σ i_b in Kirchhoff's law (−g/c, g the
    rows' ∂/∂(dE_eff/dt), when dE_eff/dt = (q/r − i_F − Σ i_b)/c). As dq/dt = dE/dt −
    dE_eff/dt, ∂(dE_eff/dt)/∂(y, q, i_b) is minus the q row of (J, col): the branch rows
    di_b/dt = w·dE_eff/dt − λ·i_b follow.
    """
    J = sparse.csc_matrix(J)
    row = -J[J.shape[0] - 1].toarray().ravel()
    ones = np.ones(ladder.n)
    top_right = sparse.csc_matrix(np.outer(col, ones))
    bottom_left = sparse.csc_matrix(np.outer(ladder.w, row))
    bottom_right = sparse.csc_matrix(np.outer(ladder.w, -col[-1] * ones) - np.diag(ladder.lam))
    return sparse.bmat([[J, top_right], [bottom_left, bottom_right]], format="csc")


def _ladder_scale(ladder: CPELadder | None, v: float) -> float:
    """Current scale of the CPE at sweep rate v (per FΓ), 0 without one: for tolerances."""
    return 0.0 if ladder is None else ladder.scale * abs(v)


def _output_dt(t: np.ndarray, wave: Waveform) -> float:
    """Shortest output interval (the CPE ladder's resolution), or 1/1000 of the programme."""
    steps = np.diff(np.unique(t))
    return float(steps.min()) if steps.size else duration(wave) / 1000.0


def cpe_series_current(
    wave: Waveform, t: np.ndarray, Ru_ohm: float, Q: float, alpha: float, dt: float | None = None
) -> np.ndarray:
    """Current (A) of R_u in series with a CPE (Q in F s^(α−1)) under the programme, from rest.

    The ladder alone, a linear ODE in (u = i·R_u, branch currents), no faradaic part: the
    charging of a negligible-drop run (simulate) and the closed forms that
    tests/test_cpe_ru.py checks.
    α = 1 is the exact R·C circuit. dt defaults to the shortest output interval.
    """
    t = np.asarray(t, float)
    if alpha >= 1.0:
        return Q * _rc_sweep_rate(wave, t, Ru_ohm * Q)
    lad = cpe_ladder(Q, alpha, duration(wave), dt or _output_dt(t, wave))
    r, c, nb = Ru_ohm, lad.c_inf, lad.n
    # x = (u, i_b): dE_eff/dt = (u/r − Σ i_b)/c, du/dt = v − dE_eff/dt,
    # di_b/dt = w·dE_eff/dt − λ·i_b
    dee = np.concatenate([[1.0 / (r * c)], np.full(nb, -1.0 / c)])
    A = np.zeros((nb + 1, nb + 1))
    A[0] = -dee
    A[1:] = np.outer(lad.w, dee)
    A[1:, 1:] -= np.diag(lad.lam)
    atol = np.full(nb + 1, OHMIC_ATOL * lad.scale * wave.scan_rate_V_s)
    atol[0] *= r
    out = np.zeros_like(t)
    x = np.zeros(nb + 1)
    segs = _segments(wave)
    for (t0, t1, _, slope), sel in zip(segs, _segment_masks(segs, t)):
        drive = np.zeros(nb + 1)
        drive[0] = slope
        sol = solve_ivp(
            lambda _t, y, d=drive: A @ y + d,
            (t0, t1),
            x,
            method="BDF",
            jac=A,
            rtol=OHMIC_FILM_RTOL,
            atol=atol,
            dense_output=True,
        )
        if not sol.success:
            raise RuntimeError(f"R–CPE solver failed: {sol.message}")
        if sel.any():
            out[sel] = sol.sol(t[sel])[0] / r
        x = sol.sol(t1)
    return out


def _film_grid(w_max: float, outer: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Finite-volume cell widths and centres on ξ = x/d ∈ [0, 1], fine at the electrode.

    `outer` grades the cells toward ξ = 1 as well (mirrored about ξ = ½), for a film that
    exchanges material through its outer face; the films built so far keep it off.
    """
    # Diffusion length relative to d is w^-1/2; resolve it with ≥ 50 cells near ξ = 0.
    h0 = min(5e-3, 0.02 / math.sqrt(max(w_max, 1e-12)))
    end = 0.5 if outer else 1.0
    widths = []
    pos, h = 0.0, h0
    while pos + h < end:
        widths.append(h)
        pos += h
        h *= 1.05
    widths.append(end - pos)
    if outer:
        widths += widths[::-1]
    h = np.array(widths)
    centres = np.cumsum(h) - h / 2
    return h, centres


def _film_atol(model: SurfaceModel, w_max: float, g0: float) -> float:
    """Absolute tolerance on a film deviation: a few % of FILM_RTOL relative to i_p."""
    # An absolute error δ in u_0 is a current error g0·δ/τ (per FΓ). With this atol that is
    # ≤ FILM_RTOL·nfv·min(1, 1/w)/100, against a peak of nfv/4 (thin) or 0.446·nfv/√w
    # (thick, Randles–Ševčík): a few % of FILM_RTOL relative to i_p in both limits.
    return FILM_RTOL * min(1.0, w_max) / g0 * 1e-2


def _film_z(model: SurfaceModel, h: np.ndarray, u: np.ndarray, E: np.ndarray) -> np.ndarray:
    """Film z = Σ h_i·z_i = h·u + z_b(E) in the forms of _z_forms (u: (cells, nq), E: (nq,)).

    The film's charge is the integral of its profile; the flux at ξ = 0,
    -g0·u_0/τ, is its time derivative, since the finite-volume operator conserves Σ h·u.
    """
    p = _nernst_fractions(model, E)  # (nq, k+1)
    N = _cumulative_n(model)
    return np.stack([p @ (N - N[m]) for m in range(len(N))]) + h @ u


# ------------------------------------------- film with interfacial kinetics
def _film_noflux_operator(h: np.ndarray, xc: np.ndarray, tau: float) -> sparse.csc_matrix:
    """Finite-volume diffusion operator of one film field with no flux through either face.

    Both faces enter as injection terms added by the caller (the electrode at ξ = 0 here, an
    outer-face flux at ξ = 1 for a dissolving film), so the operator itself carries no
    boundary physics. Cells and conductances come from the film grid (_film_grid), s⁻¹.
    """
    g_in = 1.0 / np.diff(xc)
    main = np.zeros(len(h))
    main[:-1] -= g_in
    main[1:] -= g_in
    A = sparse.diags([main, g_in, g_in], [0, 1, -1], format="csc") / tau
    return (sparse.diags(1.0 / h) @ A).tocsc()


class _KineticFilm:
    """A finite film whose electrode/film boundary obeys a rate law: pure functions of the
    boundary potential E, its rate dE/dt and the state y, with no solver inside.

    Fields: the fractions of the k + 1 states in every cell, as deviations D = x - p(E) from
    the Nernst populations at the instantaneous potential. With equal D_ct the total stays
    uniform, so only k fields are carried (`fields` = k) and the last state is -Σ of the
    others; `fields` = k + 1 carries all of them (what a film losing material through its
    outer face needs). State layout: field-major, y = [D_0 over the m cells, D_1, ...].

    Boundary (Andrieux & Savéant 1980, R10): diffusion flux of each state into the film at
    ξ = 0 = its net production by the couples' rates at the boundary values x_s; the
    boundary values solve
    (g0·I - Q)·x_s = g0·x_1, Q the rate matrix (κ = k_s·τ times the k_ox/k_s, k_red/k_s
    factors), x_1 the first cell. Eliminating x_s, the flux into the film per Γ/τ is
    F = G_eff·D_1 with G_eff = g0·(g0·I - Q)⁻¹·Q (G_eff·p = 0 since Q·p = 0): the interfacial
    and first-cell resistances in series. One couple: the reduced-state flux is -g_eff·d_R,
    g_eff = g0·κB/(g0 + κB), B = (k_ox + k_red)/k_s; κ → ∞ is the Dirichlet film,
    and g_eff ≤ g0 always, so a fast boundary adds no stiffness.

    The current is the electrode-side flux Σ_j N_j·F_j/τ (per FΓ), never d(content)/dt.
    """

    def __init__(self, model: SurfaceModel, wave: Waveform, fields: int | None = None,
                 eta_margin: float = 0.0, grid=None):  # fmt: skip
        couples = model.couples
        k = len(couples)
        self.k = k
        self.fields = k if fields is None else int(fields)
        if self.fields not in (k, k + 1):
            raise ValueError("a kinetic film carries k or k + 1 fields")
        self.reduced = self.fields == k
        self.tau = tau = float(model.tau_film_s)
        self.f = f = FARADAY / (GAS_CONSTANT * model.T_K)
        n_max = max(c.n for c in couples)
        self.w_max = n_max * f * wave.scan_rate_V_s * tau
        # `grid` (h, xc): the core's film blocks pass their own grid (films.film_grid)
        h, xc = _film_grid(self.w_max) if grid is None else grid
        self.h = h  # cell widths: the film's charge is Σ h·x (interval average)
        self.m = m = len(h)
        self.g0 = 1.0 / xc[0]  # conductance (1/distance) electrode → first centre
        self.inject = 1.0 / (tau * h[0])  # boundary flux (per Γ/τ) → d(cell 0)/dt
        A = _film_noflux_operator(h, xc, tau)
        self.A_all = sparse.block_diag([A] * self.fields, format="csc")
        self.rows0 = np.arange(self.fields) * m  # cell 0 of each field
        self.N = _cumulative_n(model)
        self.n_diff = self.N[None, :] - self.N[:, None]
        self.nf = np.array([c.n for c in couples], float) * f
        self.e0s = np.array([c.E0 for c in couples])
        self.kappa = np.array([c.ks_s * tau for c in couples])
        # exponent cap per couple: EXP_CAP here; the core's film blocks lower it to their
        # rate cap (films.RATE_CAP_T, as layers.RATE_CAP_T)
        self.cap = np.full(k, EXP_CAP)
        eta_max = None
        if any(c.marcus for c in couples):
            eta_max = _marcus_eta_max(model, wave, np.zeros(1)) + eta_margin
        self.exps = [_exponents(c, model.T_K, eta_max) for c in couples]
        self.exp_slopes = []
        for c in couples:
            if c.marcus:
                lam = c.lambda_eV * FARADAY / (GAS_CONSTANT * model.T_K)
                dL = _marcus_spline(lam, eta_max).derivative()
                self.exp_slopes.append(lambda arg, dL=dL: (dL(arg) + 1.0, dL(arg)))
            else:
                a = c.alpha
                self.exp_slopes.append(lambda arg, a=a: (1.0 - a + 0 * arg, -a + 0 * arg))

    # ----- boundary pieces
    def factors(self, E):
        """κ·k_ox/k_s and κ·k_red/k_s of every couple and their E-derivatives, each (k, nt)."""
        E = np.atleast_1d(np.asarray(E, float))
        ox = np.empty((self.k, E.size))
        red, dox, dred = np.empty_like(ox), np.empty_like(ox), np.empty_like(ox)
        for j, (ex, sl) in enumerate(zip(self.exps, self.exp_slopes)):
            arg = self.nf[j] * (E - self.e0s[j])
            a_ox, a_red = ex(arg)
            s_ox, s_red = sl(arg)
            top = np.maximum(a_ox, a_red)
            cap = self.cap[j]
            pref = self.kappa[j] * np.exp(np.minimum(top, cap))
            ox[j] = pref * np.exp(a_ox - top)
            red[j] = pref * np.exp(a_red - top)
            # above the cap the common prefactor stops following the larger exponent
            s_top = np.where(top > cap, np.where(a_ox >= a_red, s_ox, s_red), 0.0)
            dox[j] = ox[j] * self.nf[j] * (s_ox - s_top)
            dred[j] = red[j] * self.nf[j] * (s_red - s_top)
        return ox, red, dox, dred

    def _rate_matrix(self, ox, red):
        """Q (nt, k+1, k+1): dx/dt = Q·x of the boundary states for factors (k, nt)."""
        Q = np.zeros((ox.shape[1], self.k + 1, self.k + 1))
        for j in range(self.k):  # couple j: state j → j + 1
            Q[:, j, j] -= ox[j]
            Q[:, j, j + 1] += red[j]
            Q[:, j + 1, j] += ox[j]
            Q[:, j + 1, j + 1] -= red[j]
        return Q

    def coupling(self, E, derivative: bool = False):
        """G_eff(E) (nt, k+1, k+1), and dG_eff/dE with `derivative` (else None)."""
        ox, red, dox, dred = self.factors(E)
        g0 = self.g0
        if self.k == 1:
            B = ox[0] + red[0]
            s = g0 / (g0 + B)  # G_eff = s·Q: closed form, no solve
            Q = self._rate_matrix(ox, red)
            G = s[:, None, None] * Q
            if not derivative:
                return G, None
            dB = dox[0] + dred[0]
            ds = -g0 * dB / (g0 + B) ** 2
            dQ = self._rate_matrix(dox, dred)
            return G, s[:, None, None] * dQ + ds[:, None, None] * Q
        return self._coupling_general(ox, red, dox, dred, derivative)

    def _coupling_general(self, ox, red, dox, dred, derivative: bool):
        """G_eff and dG_eff/dE of a chain from N = M⁻¹, M = g0·I - Q, without cancellation.

        M is a tridiagonal M-matrix (diagonal g0 + outflows, off-diagonals -k_ox, -k_red,
        column sums g0), so N ≥ 0 and each column of N solves M·x = e_j with additions
        only: the forward multipliers and back-substitution terms are non-negative, and the
        pivots are written as positive sums (the Grassmann–Taksar–Heyman idea):
        p_j = s_j + k_ox,j, s_j = g0 + k_red,(j-1)·s_(j-1)/p_(j-1), s_0 = g0. Then
        G_eff = g0·(g0·N - I) has off-diagonal entries g0²·N_ij ≥ 0 and its diagonal is
        fixed by conservation (every column of G_eff sums to 0). dG_eff/dE is the forward-mode
        derivative of the same recurrences, its diagonal also from conservation (Jacobian
        only). Two simpler forms fail: an LU of
        M loses g0 against k_ox ~ 1e30 beyond the exponent cap, and a net-rate Thomas solve
        cancels in its right-hand side when an intermediate state drains both ways.
        """
        k, g0 = self.k, self.g0
        nt = ox.shape[1]
        n_st = k + 1
        zero = np.zeros((1, nt))
        out_ox, d_out = np.concatenate([ox, zero]), np.concatenate([dox, zero])  # none from k
        # forward-mode derivative carried beside every value: dG = g0²·N·dQ·N cancelled for
        # fast/slow chains (k_s = (1e18, 1) s⁻¹ gave di/dE 127 for 388)
        piv, dpiv = np.empty((n_st, nt)), np.empty((n_st, nt))
        s, ds = np.full(nt, g0), np.zeros(nt)
        piv[0], dpiv[0] = s + out_ox[0], d_out[0]
        for j in range(1, n_st):
            q = s / piv[j - 1]
            dq = ds / piv[j - 1] - q * dpiv[j - 1] / piv[j - 1]
            s, ds = g0 + red[j - 1] * q, dred[j - 1] * q + red[j - 1] * dq
            piv[j], dpiv[j] = s + out_ox[j], ds + d_out[j]
        # columns of N: M·x = e_j, forward then back substitution, all value terms ≥ 0
        z = np.broadcast_to(np.eye(n_st)[:, :, None], (n_st, n_st, nt)).copy()
        dz = np.zeros_like(z)
        for j in range(1, n_st):
            mult = ox[j - 1] / piv[j - 1]
            dmult = dox[j - 1] / piv[j - 1] - mult * dpiv[j - 1] / piv[j - 1]
            dz[j] += dmult[None] * z[j - 1] + mult[None] * dz[j - 1]
            z[j] += mult[None] * z[j - 1]
        N, dN = np.empty_like(z), np.empty_like(z)
        N[k] = z[k] / piv[k]
        dN[k] = (dz[k] - N[k] * dpiv[k][None]) / piv[k]
        for j in range(k - 1, -1, -1):
            N[j] = (z[j] + red[j][None] * N[j + 1]) / piv[j]
            dN[j] = (
                dz[j] + dred[j][None] * N[j + 1] + red[j][None] * dN[j + 1] - N[j] * dpiv[j][None]
            ) / piv[j]
        idx = np.arange(n_st)

        def from_n(X: np.ndarray) -> np.ndarray:
            """g0²·X off the diagonal, the diagonal from zero column sums, (nt, row, col)."""
            Gx = g0 * g0 * np.moveaxis(X, -1, 0)
            Gx[:, idx, idx] = 0.0
            Gx[:, idx, idx] = -Gx.sum(axis=1)
            return Gx

        return from_n(N), (from_n(dN) if derivative else None)

    def reduce(self, G: np.ndarray) -> np.ndarray:
        """Columns of G (…, k+1, k+1) on the carried fields: ∂D_k/∂D_i = -1 when reduced."""
        if not self.reduced:
            return G
        return G[..., : self.k, : self.k] - G[..., : self.k, self.k :]

    def full(self, Y0: np.ndarray) -> np.ndarray:
        """All k + 1 boundary-cell deviations (k+1, …) from the carried ones."""
        if not self.reduced:
            return Y0
        return np.concatenate([Y0, -Y0.sum(axis=0, keepdims=True)], axis=0)

    def equilibrium(self, E: float):
        """Nernst fractions p, dp/dE and d²p/dE² of the k + 1 states at one potential."""
        arg = self.nf * (E - self.e0s)
        logs = np.concatenate([[0.0], np.cumsum(arg)])
        p = np.exp(logs - logs.max())
        p /= p.sum()
        dev = p @ self.n_diff  # N_j - <N>, without cancellation (_deviation_from_mean)
        var = float(np.sum(p * dev**2))
        f = self.f
        return p, f * p * dev, f * f * p * (dev**2 - var)

    # ----- the film as functions of (E, dE/dt, y)
    def rhs(self, E: float, Edot: float, y: np.ndarray) -> np.ndarray:
        """dy/dt: diffusion, boundary flux into cell 0, and the moving Nernst reference."""
        G, _ = self.coupling(E)
        F = G[0] @ self.full(y[self.rows0])
        dy = self.A_all @ y
        dy[self.rows0] += self.inject * F[: self.fields]
        _, dp, _ = self.equilibrium(E)
        dy -= np.repeat(dp[: self.fields] * Edot, self.m)
        return dy

    def boundary_jac(self, E: float) -> sparse.csc_matrix:
        """∂(dy/dt)/∂y at fixed E (the system is linear in y): A plus the cell-0 coupling."""
        G, _ = self.coupling(E)
        Gr = self.reduce(G[0]) * self.inject
        r, c = np.meshgrid(self.rows0, self.rows0, indexing="ij")
        n = self.fields * self.m
        return self.A_all + sparse.csc_matrix((Gr.ravel(), (r.ravel(), c.ravel())), shape=(n, n))

    def current(self, E: np.ndarray, Y0: np.ndarray) -> np.ndarray:
        """Current density / (FΓ) at potentials E (nt,) from cell-0 deviations Y0 (fields, nt)."""
        G, _ = self.coupling(E)
        F = np.einsum("tij,jt->it", G, self.full(Y0))
        return self.N @ F / self.tau

    def z(self, E: np.ndarray, Y: np.ndarray) -> np.ndarray:
        """Film z = Σ_j N_j·Σ_i h_i·x_j,i in the k+1 forms of _z_forms, (k+1, nq), at
        boundary-reference potentials E (nq,) from states Y (fields·m, nq).

        x = p(E) + D and Σ h = 1, so z = Σ_j N_j·p_j(E) + Σ_j N_j·(h·D_j): the profile's
        integral (_film_z). The finite-volume operator conserves Σ h·x and the
        boundary injection adds F_j/τ to it, so dz/dt is the electrode-side current exactly
        and the interval average Δz/Δt is the faradaic charge over the interval.
        """
        E = np.atleast_1d(np.asarray(E, float))
        arg = self.nf[:, None] * (E[None, :] - self.e0s[:, None])
        logs = np.concatenate([np.zeros((1, E.size)), np.cumsum(arg, axis=0)])
        p = np.exp(logs - logs.max(axis=0))
        p /= p.sum(axis=0)
        hD = self.full(np.stack([self.h @ Y[j * self.m : (j + 1) * self.m]
                                 for j in range(self.fields)]))  # fmt: skip
        x = p + hD  # (k+1, nq): the film's mean fraction of each state
        N = self.N
        return np.stack([(N - N[m]) @ x for m in range(len(N))])

    def faradaic(self, E: float, y0: np.ndarray, derivative: bool = False):
        """Current / (FΓ) at one potential from the carried cell-0 values, with its gradient
        in those values and its E-derivative when asked."""
        G, dG = self.coupling(E, derivative)
        nG = self.N @ G[0] / self.tau
        D0 = self.full(y0)
        i_f = float(nG @ D0)
        if not derivative:
            return i_f, None, None, None
        grad = nG[: self.k] - nG[self.k] if self.reduced else nG
        dGD = dG[0] @ D0
        return i_f, grad, float(self.N @ dGD / self.tau), dGD


def film_groups(model: SurfaceModel, wave: Waveform) -> dict | None:
    """Dimensionless groups of a kinetic film on one sweep: w, κ and Λ_f per couple.

    w = n f v τ (Aoki 1983), κ = k_s·τ (interfacial over film-diffusion rate) and the
    reversibility label Λ_f = κ/min(w, √w) (Laviron's m when w < 1, Matsuda–Ayabe's Λ when
    w > 1; a heuristic, the zone map keeps both coordinates). A film with D(θ)
    also gives r = τ_ox/τ_red, τ_red and τ_ox (κ and Λ_f infinite on a Nernstian boundary).
    None for a Nernstian film with r = 1 or a layer.
    """
    transport = model.tau_film_s is not None and model.tau_ratio != 1
    if model.tau_film_s is None or (all(c.reversible for c in model.couples) and not transport):
        return None
    f = FARADAY / (GAS_CONSTANT * model.T_K)
    out = {"w": [], "kappa": [], "Lambda_f": []}
    for c in model.couples:
        w = c.n * f * wave.scan_rate_V_s * model.tau_film_s
        kappa = c.ks_s * model.tau_film_s
        out["w"].append(w)
        out["kappa"].append(kappa)
        out["Lambda_f"].append(kappa / min(w, math.sqrt(w)))
    if transport:
        tau_red, tau_ox = tau_red_ox(model)
        out.update(tau_ratio=float(model.tau_ratio), tau_red_s=tau_red, tau_ox_s=tau_ox)
    return out


# ------------------------------- film with state-dependent charge transport
class _ExponentialLaw:
    """D(θ)/D(½) = r^-(θ - ½), r = D_red/D_ox: log-linear in the oxidised fraction θ.

    Provisional, phenomenological choice: another law replaces this class by one with the
    same three methods. The Kirchhoff
    potential Φ(θ) = ∫ D(s) ds / D(½) carries the flux, J = -D(½)·∂Φ/∂x (Crank 1975,
    §7.2.2, eq. 7.24, p. 107, after Kirchhoff 1894; ch. 9 has the exponential-D results).
    """

    name = "exponential"

    def __init__(self, r: float):
        self.r = float(r)
        self.L = math.log(self.r)  # ≠ 0: r = 1 never reaches this law (it runs on the core)

    def d(self, theta):
        """D(θ)/D(½)."""
        return np.exp(-self.L * (np.asarray(theta, float) - 0.5))

    def psi(self, theta, v):
        """Φ(θ + v) - Φ(θ), without cancellation for small v: D(θ)·(1 - r^-v)/ln r."""
        return self.d(theta) * (-np.expm1(-self.L * np.asarray(v, float))) / self.L

    def d_step(self, theta, v):
        """D(θ + v) - D(θ), relative to D(½), without cancellation."""
        return self.d(theta) * np.expm1(-self.L * np.asarray(v, float))


TRANSPORT_LAWS = {"exponential": _ExponentialLaw}
TRANSPORT_LAW = "exponential"  # provisional


def tau_red_ox(model: SurfaceModel) -> tuple[float, float]:
    """τ of the fully reduced and fully oxidised film, s: τ(½)·r^∓½ (exponential law)."""
    tau, r = float(model.tau_film_s), float(model.tau_ratio)
    return tau / math.sqrt(r), tau * math.sqrt(r)


class _TransportFilm:
    """A one-couple finite film whose charge transport depends on its state.

    ∂θ/∂t = ∂/∂x(D(θ)∂θ/∂x), θ the oxidised fraction, discretised through the Kirchhoff
    potential on _film_grid: the flux between cells i and i + 1 is g_i·[Φ(θ_i) - Φ(θ_i+1)]
    per Γ/τ(½), so Σ h·θ is conserved and r = 1 is the Dirichlet film's operator entry for
    entry. The state is the deviation u = θ - θ_N(E) from the Nernst fraction at the boundary
    potential E (as in the Dirichlet film), and the operator is the no-flux one
    (_film_noflux_operator) with the electrode flux F injected into cell 0, as _KineticFilm
    does:

        du/dt = A·ψ(u) + e_0·F/(τh_0) - θ_N'(E)·dE/dt,  ψ_i = Φ(θ_N + u_i) - Φ(θ_N).

    Boundary, F = flux of the oxidised state into the film per Γ/τ(½):
    - Nernst: θ_s = θ_N, F = -g0·ψ(u_0).
    - Butler–Volmer or Marcus (_KineticFilm's factors, κ = k_s·τ(½)): with a = θ_s - θ_N, flux
      continuity g0·[ψ(a) - ψ(u_0)] = -B·a, B = (k_ox + k_red)/k_s·κ, is monotone in a
      (one root between 0 and u_0), solved by safeguarded Newton; F = -B·a. At
      r = 1 the root is _KineticFilm's a = g0·u_0/(g0 + B).
    The current per FΓ is n·F/τ(½); dF/du_0 and dF/dE follow from the implicit-function
    theorem (Jacobian, and the q column behind R_u).
    """

    def __init__(self, model: SurfaceModel, wave: Waveform, eta_margin: float = 0.0):
        c = model.couples[0]
        self.n = c.n
        self.E0 = c.E0
        self.f = FARADAY / (GAS_CONSTANT * model.T_K)
        self.nf = c.n * self.f
        self.tau = tau = float(model.tau_film_s)  # τ(½)
        self.law = TRANSPORT_LAWS[TRANSPORT_LAW](model.tau_ratio)
        r = float(model.tau_ratio)
        # the slowest state has the thinnest diffusion layer: size the grid by its τ
        self.w_max = self.nf * wave.scan_rate_V_s * tau * math.sqrt(max(r, 1.0 / r))
        self.h, xc = _film_grid(self.w_max)
        self.m = len(self.h)
        self.g0 = 1.0 / xc[0]
        self.inject = 1.0 / (tau * self.h[0])
        self.A = _film_noflux_operator(self.h, xc, tau)
        self.kin = None if c.reversible else _KineticFilm(model, wave, eta_margin=eta_margin)

    def equilibrium(self, E):
        """θ_N(E), dθ_N/dE and d²θ_N/dE² of the Nernst boundary value (V⁻¹, V⁻²)."""
        x = self.nf * (np.asarray(E, float) - self.E0)
        th, rest = expit(x), expit(-x)
        d1 = self.nf * th * rest
        return th, d1, self.nf * d1 * (rest - th)

    def boundary(self, E, u0, derivative: bool = False):
        """Flux F into the film per Γ/τ(½) at potentials E from cell-0 deviations u0;
        with `derivative`, also ∂F/∂u0 and ∂F/∂E (else None, None)."""
        E = np.atleast_1d(np.asarray(E, float))
        u0 = np.atleast_1d(np.asarray(u0, float))
        th, d1, _ = self.equilibrium(E)
        law, g0 = self.law, self.g0
        if self.kin is None:
            F = -g0 * law.psi(th, u0)
            if not derivative:
                return F, None, None
            return F, -g0 * law.d(th + u0), -g0 * law.d_step(th, u0) * d1
        ox, red, dox, dred = self.kin.factors(E)
        B, dB = ox[0] + red[0], dox[0] + dred[0]
        a = self._root(th, u0, B)
        F = -B * a
        if not derivative:
            return F, None, None
        den = g0 * law.d(th + a) + B
        da_du0 = g0 * law.d(th + u0) / den
        # ∂ψ(v)/∂θ_N = D(θ_N + v) - D(θ_N): the u0 and a terms differ by D(θ+u0) - D(θ+a)
        da_dE = (g0 * (law.d(th + u0) - law.d(th + a)) * d1 - a * dB) / den
        return F, -B * da_du0, -dB * a - B * da_dE

    def _root(self, th, u0, B):
        """a = θ_s - θ_N solving g0·ψ(a) + B·a = g0·ψ(u0), bracketed between 0 and u0."""
        law, g0 = self.law, self.g0
        if u0.size == 1:  # the solver's path: scalars avoid numpy's per-call overhead
            return np.array([self._root_one(float(th[0]), float(u0[0]), float(B[0]))])
        target = g0 * law.psi(th, u0)
        lo, hi = np.minimum(0.0, u0), np.maximum(0.0, u0)
        a = np.clip(target / (g0 * law.d(th) + B), lo, hi)  # the linearised root
        for _ in range(TRANSPORT_ROOT_ITER):
            res = g0 * law.psi(th, a) + B * a - target
            lo = np.where(res < 0, a, lo)
            hi = np.where(res > 0, a, hi)
            step = res / (g0 * law.d(th + a) + B)
            new = a - step
            out = (new < lo) | (new > hi)
            new = np.where(out, 0.5 * (lo + hi), new)
            done = np.abs(new - a) <= 4 * np.finfo(float).eps * np.abs(new) + 1e-300
            a = new
            if done.all():
                break
        return a

    def _root_one(self, th: float, u0: float, B: float) -> float:
        """_root for one potential, on Python floats (same iteration)."""
        law, g0 = self.law, self.g0
        target = g0 * float(law.psi(th, u0))
        lo, hi = min(0.0, u0), max(0.0, u0)
        a = min(max(target / (g0 * float(law.d(th)) + B), lo), hi)
        for _ in range(TRANSPORT_ROOT_ITER):
            res = g0 * float(law.psi(th, a)) + B * a - target
            if res == 0.0:
                break
            if res < 0:
                lo = a
            else:
                hi = a
            new = a - res / (g0 * float(law.d(th + a)) + B)
            if not lo <= new <= hi:
                new = 0.5 * (lo + hi)
            done = abs(new - a) <= 4 * _EPS * abs(new)
            a = new
            if done:
                break
        return a

    def rhs(self, E: float, Edot: float, u: np.ndarray) -> np.ndarray:
        """du/dt at boundary potential E moving at dE/dt = Edot."""
        th, d1, _ = self.equilibrium(E)
        F, _, _ = self.boundary(E, u[0])
        du = self.A @ self.law.psi(th, u)
        du[0] += self.inject * F[0]
        return du - d1 * Edot

    def jac_u(self, E: float, u: np.ndarray, dF_du0: float) -> sparse.csc_matrix:
        """∂(du/dt)/∂u at fixed E and dE/dt: A·diag(D(θ)) plus the boundary's cell-0 term."""
        th, _, _ = self.equilibrium(E)
        corner = sparse.csc_matrix(([self.inject * dF_du0], ([0], [0])), shape=self.A.shape)
        return (self.A @ sparse.diags(self.law.d(th + u)) + corner).tocsc()

    def current(self, E, u0) -> np.ndarray:
        """Current density / (FΓ) at potentials E from cell-0 deviations u0."""
        return self.n * self.boundary(E, u0)[0] / self.tau

    def z(self, E, U) -> np.ndarray:
        """Film z = n·(θ_N(E) + h·u) in the two forms of _z_forms, (2, nq) (as _film_z)."""
        x = self.nf * (np.atleast_1d(np.asarray(E, float)) - self.E0)
        hu = self.h @ U
        return self.n * np.stack([expit(x) + hu, -expit(-x) + hu])


def _transport_film(
    model: SurfaceModel, wave: Waveform, t: np.ndarray, average: bool = True
) -> np.ndarray:
    """Current density / (FΓ) of a one-couple film with D(θ) (_TransportFilm), R_u = 0.

    One BDF solve per leg with the analytic Jacobian, the tolerances and step limit of
    the Dirichlet film (atol per θ, so its per-z value / n). With `average`, the
    interval average of the film's z; without it, the electrode-side flux at each output time.
    """
    film = _TransportFilm(model, wave)
    atol = _film_atol(model, film.w_max, film.g0) / film.n

    def rhs(tt, u, e0, t0, slope):
        """The film along one linear leg."""
        return film.rhs(e0 + slope * (tt - t0), slope, u)

    def jac(tt, u, e0, t0, slope):
        """Analytic Jacobian along one linear leg."""
        E = e0 + slope * (tt - t0)
        _, dF_du0, _ = film.boundary(E, u[0], derivative=True)
        return film.jac_u(E, u, dF_du0[0])

    u = np.zeros(film.m)  # the programme starts at equilibrium
    out = np.zeros_like(t)
    segs = _segments(wave)
    runs = []  # (leg start, dense output, e0, t0, slope)
    for (t0, t1, e0, slope), sel in zip(segs, _segment_masks(segs, t)):
        sol = solve_ivp(
            rhs,
            (t0, t1),
            u,
            method="BDF",
            jac=jac,
            args=(e0, t0, slope),
            rtol=FILM_RTOL,
            atol=atol,
            max_step=peak_scale_V(model) / (STEPS_PER_WIDTH * abs(slope)),
            dense_output=True,
        )
        if not sol.success:
            raise RuntimeError(f"film solver (D(θ)) failed: {sol.message}")
        runs.append((t0, sol.sol, e0, t0, slope))
        if sel.any():
            ts = t[sel]
            out[sel] = film.current(e0 + slope * (ts - t0), sol.sol(ts)[0])
        u = sol.sol(t1)
    if average and np.unique(t).size > 1:
        return _interval_average(
            t, lambda tq: film.z(potential_at(wave, tq), _state_at(runs, tq)), wave
        )
    return out


def _ohmic_transport_film(
    model: SurfaceModel,
    wave: Waveform,
    t: np.ndarray,
    r: float,
    c: float,
    average: bool = True,
    ladder: CPELadder | None = None,
) -> np.ndarray:
    """Current / (FΓ) of a D(θ) film behind R_u, charging included.

    State (u, q): the film deviation at E_eff = E(t) - q and the ohmic drop q = i·r.
    Kirchhoff's i = q/r = c·dE_eff/dt + i_F(E_eff, u_0) gives dE_eff/dt explicitly;
    dq/dt = dE/dt - dE_eff/dt. The current is read from q. Analytic Jacobian: the q column
    carries ψ's dependence on θ_N(E_eff) and the boundary's ∂F/∂E. A CPE (`ladder`, c its
    C_∞) adds its branch currents after q.
    """
    f = FARADAY / (GAS_CONSTANT * model.T_K)
    n_eff = effective_n(model)
    v = wave.scan_rate_V_s
    tau_min = OHMIC_TAU_MIN * peak_scale_V(model, narrowed=False) / v
    c = max(c, OHMIC_C_FLOOR * n_eff * f / 4, tau_min / r)
    film = _TransportFilm(model, wave, eta_margin=MARCUS_ETA_ROUND)
    m, law, k_i = film.m, film.law, film.n / film.tau  # i_F = k_i·F

    nb = ladder.n if ladder is not None else 0

    def rhs(tt, y, e0, t0, slope):
        """Film at the E_eff boundary, plus the ohmic drop q (and CPE branches)."""
        u, q = y[:m], y[m]
        ee = e0 + slope * (tt - t0) - q
        F, _, _ = film.boundary(ee, u[0])
        dee = (q / r - k_i * F[0] - y[m + 1 :].sum()) / c
        tail = [ladder.rhs(dee, y[m + 1 :])] if nb else []
        return np.concatenate([film.rhs(ee, dee, u), [slope - dee], *tail])

    def jac(tt, y, e0, t0, slope):
        """Analytic Jacobian: the film at E_eff, the q row, and q's column through E_eff."""
        u, q = y[:m], y[m]
        ee = e0 + slope * (tt - t0) - q
        F, Fu, FE = film.boundary(ee, u[0], derivative=True)
        F, Fu, FE = F[0], Fu[0], FE[0]
        th, d1, d2 = film.equilibrium(ee)
        dee = (q / r - k_i * F - y[m + 1 :].sum()) / c
        ddee_du0 = -k_i * Fu / c
        ddee_dq = 1.0 / (r * c) + k_i * FE / c  # ∂E_eff/∂q = -1
        rows = np.arange(m)
        J_uu = film.jac_u(ee, u, Fu) + sparse.csc_matrix(
            (np.full(m, -d1 * ddee_du0), (rows, np.zeros(m, int))), shape=(m, m)
        )  # every row carries -θ_N'·dE_eff/dt, which depends on u_0
        col = -(film.A @ (law.d_step(th, u) * d1))  # ∂ψ_i/∂q = -(D(θ+u_i) - D(θ))·θ_N'
        col[0] -= film.inject * FE
        col += d2 * dee - d1 * ddee_dq
        J_qu = sparse.csc_matrix(([-ddee_du0], ([0], [0])), shape=(1, m))
        J = sparse.bmat(
            [[J_uu, sparse.csc_matrix(col[:, None])], [J_qu, sparse.csc_matrix([[-ddee_dq]])]],
            format="csc",
        )
        if not nb:
            return J
        return _ladder_jac(J, np.concatenate([np.full(m, d1), [1.0]]) / c, ladder)

    y = np.zeros(m + 1 + nb)  # equilibrium at E_start, no current yet, branches at rest
    atol = np.full(m + 1 + nb, _film_atol(model, film.w_max, film.g0) / film.n)
    atol[m] = OHMIC_ATOL * r * (n_eff * f * v / 4 + c * v + _ladder_scale(ladder, v))
    atol[m + 1 :] = atol[m] / r
    out = np.zeros_like(t)
    segs = _segments(wave)
    runs = []  # (leg start, dense output, e0, t0, slope)
    for (t0, t1, e0, slope), sel in zip(segs, _segment_masks(segs, t)):
        sol = solve_ivp(
            rhs,
            (t0, t1),
            y,
            method="BDF",
            jac=jac,
            args=(e0, t0, slope),
            rtol=OHMIC_FILM_RTOL,
            atol=atol,
            max_step=peak_scale_V(model) / (STEPS_PER_WIDTH * abs(slope)),
            dense_output=True,
        )
        if not sol.success:
            raise RuntimeError(f"ohmic-drop film solver (D(θ)) failed: {sol.message}")
        runs.append((t0, sol.sol, e0, t0, slope))
        if sel.any():
            out[sel] = sol.sol(t[sel])[m] / r
        y = sol.sol(t1)
    if average and np.unique(t).size > 1:

        def z_at(tq):
            """Film z with its boundary reference at E_eff = E - q."""
            st = _state_at(runs, tq)
            return film.z(potential_at(wave, tq) - st[m], st[:m])

        st = _state_at(runs, t)
        i_f = film.current(potential_at(wave, t) - st[m], st[0])
        out = out - i_f + _interval_average(t, z_at, wave)
    return out


def simulate(
    model: SurfaceModel,
    area_m2: float,
    wave: Waveform,
    t_eval: np.ndarray | None = None,
    points_per_volt: int = 2000,
    Cdl_F: float = 0.0,
    cpe: tuple[float, float] | None = None,
    resistance: SeriesResistance | None = None,
    R_p_ohm: float = math.inf,
    *,
    sens_keys: tuple[str, ...] | None = None,
) -> SurfaceResult:
    """Run one CV/LSV of a surface-confined model; t_eval pins the output times. A
    staircase CV/LSV, a CA or chronocoulometry runs as `_simulate_programme` says,
    and so does an NPV, DPV or SWV.

    The current includes the double-layer current Cdl_F·dE_eff/dt (0 by default: then it
    is faradaic only, as fits that project C_dl expect). With model.Ru_ohm > 0 both flow
    through R_u (the core, or a held class's old path); otherwise E_eff = E.
    `cpe` = (Q in F s^(α−1), α) puts a constant phase element in place of C_dl
    (then Cdl_F must be 0): Q·ψ_α added at R_u = 0, behind R_u its R–C ladder
    (cpe_ladder): on the native core as a series element on the Kirchhoff row wherever the
    layer or film is routed (elements.CPELadderElement, its current sampled), on
    the old paths' per-FΓ ladder for the held classes. α = 1 is the capacitor C_dl = Q
    exactly.

    `resistance` (elements.SeriesResistance): an R_u law R(θ, E_eff) in place
    of model.Ru_ohm (then 0), θ the block content it `reads` ("S1" on a film reads the
    film's mean, "mean.S1" or "mean.theta"). `R_p_ohm`: a parallel resistance from E_eff
    to ground (inf = none), its current E_eff/R_p sampled. Without R_u, R_p is E/R_p added
    to the run (exact). Behind R_u either runs on the native core only: the layer or film
    goes there whatever its hold (a reversible or slow layer), and a layer the
    core cannot take (g < 0; C_dl = 0 above layers.DEVIATION_MAX_K_CDL0) or a film with no
    core block is refused by name (CELL_REFUSALS). A staircase, step or pulse takes them
    too (`_simulate_programme`: the core, judged at the law's R_max; R_p without R_u
    on a Nernstian layer's closed form adds a blank core run's R_p data). A
    ConstantResistance(R) is model.Ru_ohm = R.

    `sens_keys` (the fit's Jacobian): the result's `sens` holds ∂current/∂key
    where the run goes to the native core as a layer or film block, or to a programme on
    it, without an R_u law, R_p or a CPE; elsewhere (an old path, a shortcut, the closed
    forms) `sens` stays None and the fit differences. The core answers the blocks' own
    keys (layers: SurfaceLayerBlock.dparams) and its own (S.Ru_ohm, Cdl_uF).
    """
    model.validate()
    if not (math.isfinite(area_m2) and area_m2 > 0):  # NaN and inf passed `<= 0`
        raise ValueError("area must be finite and positive")
    if not (math.isfinite(Cdl_F) and Cdl_F >= 0):
        raise ValueError("C_dl must be finite and ≥ 0")
    model, law, R_p = _cell_parts(model, resistance, R_p_ohm)
    cell = law is not None or R_p < math.inf  # a law or R_p: the core or a refusal
    programme = wave.technique == "CA" or not wave.is_ramp
    if cell and law is None and model.Ru_ohm == 0 and not programme:
        # R_p without R_u: E_eff = E, so i_p = E/R_p exactly on every path
        res = simulate(model, area_m2, wave, t_eval, points_per_volt, Cdl_F, cpe)
        return _with_parallel(res, R_p)
    if cpe is not None:
        Q, alpha = (float(x) for x in cpe)
        if not (math.isfinite(Q) and Q >= 0 and 0.5 <= alpha <= 1.0):
            raise ValueError("a CPE needs a finite Q ≥ 0 and 0.5 ≤ α ≤ 1")
        if Cdl_F > 0:
            raise ValueError("a CPE replaces C_dl: give one or the other")
        if alpha == 1.0 or Q == 0.0:  # the capacitor C = Q (or nothing): the C_dl path
            return simulate(model, area_m2, wave, t_eval, points_per_volt, Cdl_F=Q,
                            resistance=law, R_p_ohm=R_p)  # fmt: skip
    # sensitivities only where nothing is added to the core's current but C_dl
    sens_keys = sens_keys if (sens_keys and not cell and cpe is None) else None
    if programme:
        # a staircase, a step or chronocoulometry: the core, or a refusal by name
        return _simulate_programme(model, area_m2, wave, t_eval, Cdl_F, cpe, law, R_p,
                                   sens_keys=sens_keys)  # fmt: skip
    if t_eval is None:
        n_pts = int(points_per_volt * wave.travel_V)
        t = np.linspace(0.0, duration(wave), max(n_pts, 50) + 1)
    else:
        t = np.asarray(t_eval, float)
        end = duration(wave) * (1 + 1e-9)
        if (t.ndim != 1 or t.size == 0 or not np.all(np.isfinite(t))
                or t.min() < 0 or t.max() > end):  # fmt: skip
            raise ValueError("t_eval must be 1-D, non-empty, finite and inside the programme")
        # Times rebuilt from a potential column (fit.reconstruct_time) can overshoot the
        # end by rounding (2e-13 s seen); potential_at puts such a point outside every
        # leg and the current became NaN. Inside the accepted tolerance, pin it to the end.
        t = np.minimum(t, duration(wave))
    phase_notes = {}
    gamma_si = model.Gamma_mol_cm2 * MOL_CM2_TO_MOL_M2
    fag = FARADAY * area_m2 * gamma_si  # C per unit fraction: the current scale
    if cell:
        # the negligible shortcut of a plain layer (a drop bound) is not taken with a law or
        # R_p behind R_u: it missed R_p's E/(R_u + R_p) and a small sweep's kinetic
        # transient (6.6× off in one case); _cell_shortcut bounds the current instead
        card = model  # what the run is (its regime and assumptions): no R_u, the law, R_p
        if law is not None:
            # the blocks, forms and holds see R_u's bound R_max (feedback K, routing); the
            # core reads the law in its place (layers/films pass `resistance`)
            model = replace(model, Ru_ohm=float(law.r_max))
        # the R_u → 0 limit where an a-priori current bound keeps it within
        # CELL_SHORTCUT_TOL; else the core, or a refusal
        short = None if cpe is not None else _cell_shortcut(card, law, R_p, model.Ru_ohm,
                                                          area_m2, wave, t, Cdl_F)  # fmt: skip
        if short is not None:
            return short
    ohmic = model.Ru_ohm > 0
    # with a law or R_p only _cell_shortcut (above)
    if (
        not cell
        and ohmic
        and cpe is not None
        and _cpe_negligible(model, area_m2, wave, t, Q, alpha)
    ):
        # faradaic at E_eff = E; the CPE still charges through R_u: the R_u–CPE circuit
        plain = simulate(replace(model, Ru_ohm=0.0), area_m2, wave, t, points_per_volt)
        plain.current = plain.current + _cpe_negligible_charging(wave, t, model.Ru_ohm, Q, alpha)
        plain.metadata = {**plain.metadata, **describe(model), "ohmic_drop": CPE_NEGLIGIBLE_NOTE}
        return plain
    if not cell and ohmic and cpe is None and ohmic_negligible(model, area_m2, wave, Cdl_F):
        plain = simulate(replace(model, Ru_ohm=0.0), area_m2, wave, t, points_per_volt)
        plain.current = plain.current + Cdl_F * _rc_sweep_rate(wave, t, model.Ru_ohm * Cdl_F)
        # keep the film groups of the plain run
        plain.metadata = {
            **plain.metadata,
            **describe(model),
            "ohmic_drop": OHMIC_NEGLIGIBLE_NOTE,
        }
        return plain
    # behind R_u a CPE is its ladder, with its lumped C_∞ in C_dl's place: on the
    # core a series element in absolute units, on an old path per FΓ
    ladder = series = None
    cap = Cdl_F / fag
    c_row = Cdl_F if ohmic else 0.0  # the Kirchhoff row's capacitance (F): routing and form
    if ohmic and cpe is not None:
        lad_abs = cpe_ladder(Q, alpha, duration(wave), _output_dt(t, wave))
        series = CPELadderElement(lad_abs)
        ladder = lad_abs.scaled(fag)
        cap = ladder.c_inf
        c_row = lad_abs.c_inf  # the holds and block forms judged with C_∞
    ohm = (wave, t, model.Ru_ohm * fag, cap)
    # a law or R_p behind R_u: the core whatever the hold, or a refusal
    route, held = (_cell_route(model, cpe, area_m2, wave, c_row, R_p_ohm=R_p, law=law)
                   if cell else (None, None))  # fmt: skip
    core_meta = {}
    sens = res = None
    if route == "layer" or (route is None and _on_core(model, cpe, area_m2, wave, c_row)):
        # layers on the native core. Without R_u the core returns the
        # faradaic part and C_dl or the CPE is added below, as for every path here
        from . import layers

        ts, back = np.unique(t, return_inverse=True)  # the core takes increasing times
        res, i_far = layers._simulate_parts(
            model, area_m2, wave, t_eval=ts, Cdl_F=Cdl_F if ohmic else 0.0, series=series,
            resistance=law, R_p_ohm=R_p, sens_keys=sens_keys,
        )  # fmt: skip
        core_meta = res.metadata
        per_fg = res.current[back.ravel()] / fag
        phase_notes = {"surface_path": CORE_PATH_NOTE}
        if core_meta.get("layer_form") == layers.REVERSIBLE_NOTE:
            phase_notes["layer_form"] = layers.REVERSIBLE_NOTE
        if model.has_interactions and model.g > G_MAX:
            # judged on the faradaic part: behind R_u a C_dl·dE_eff/dt background above
            # half the spike's height would hide it
            phase_notes |= _phase_spike_note(wave, t, i_far[back.ravel()] / fag)
    elif route == "film" or (route is None and _film_on_core(model, cpe, area_m2, wave, c_row)):
        # films on the native core, the D(θ) films too (transport_films' blocks through
        # films.simulate); a CPE behind R_u as the series element
        from . import films

        ts, back = np.unique(t, return_inverse=True)
        res = films.simulate(model, area_m2, wave, t_eval=ts, Cdl_F=Cdl_F if ohmic else 0.0,
                             series=series, resistance=_film_reads(model, law),
                             R_p_ohm=R_p, sens_keys=sens_keys)  # fmt: skip
        core_meta = res.metadata
        per_fg = res.current[back.ravel()] / fag
        phase_notes = {"surface_path": _film_core_note(model),
                       "film_form": res.metadata["film_form"]}  # fmt: skip
    else:
        per_fg, phase_notes = _old_path(model, wave, t, ohmic, ohm, ladder)
    if res is not None and res.sens is not None:  # the core's columns at the output times
        sens = res.sens.routed(res.sens.current[back.ravel()],
                               res.sens.stats.get("integrator"))  # fmt: skip
    if model.Ru_ohm == 0 and Cdl_F > 0:
        per_fg = per_fg + Cdl_F / fag * _sweep_rate(wave, t)
    if model.Ru_ohm == 0 and cpe is not None:
        per_fg = per_fg + Q / fag * _cpe_column(wave, t, alpha)
    if np.unique(t).size < 2:
        # every layer returns the interval average; with one time there is none
        phase_notes["surface_current"] = SINGLE_TIME_NOTE
    meta = {**describe(model), **phase_notes}
    if cell:
        meta |= _cell_describe(card, law, R_p)
        for key in ("resistance", "R_p_ohm"):  # the core's record of the law and R_p
            if key in core_meta:
                meta[key] = core_meta[key]
        if held is not None:
            meta["surface_path_held"] = CELL_HELD_NOTES[held]
    groups = film_groups(model, wave)
    if groups is not None:
        meta["film_groups"] = groups
    return SurfaceResult(
        time=t,
        potential=potential_at(wave, t),
        current=fag * per_fg,
        metadata=meta,
        sens=sens,
    )


# Recorded in the metadata of a run surface.simulate sends to the core.
CORE_PATH_NOTE = "native core (layer block)"
# The routing switches. ROUTE_LAYERS_TO_CORE (on): surface.simulate sends _core_eligible
# layers to layers.simulate; False puts every layer back on its old path. Frumkin layers
# without R_u are routed with their rows at layers.FRUMKIN_LAYER_RTOL, except a repulsive
# one (g < 0: λ −1 at k_s 1e4 and 10 mV/s still 5.7e-6 of i_p off at that rtol, against a
# 3e-6 target). A layer behind R_u runs in deviation form (layers.DEVIATION_BEHIND_RU) at
# any ohmic feedback when C_dl > 0, and at C_dl = 0 while K = Λ·k_s·t_scale ≤
# layers.DEVIATION_MAX_K_CDL0 (above it neither core form finishes in reasonable time).
# It is held on _ohmic_layer where k_s,max·t_scale < layers.DEVIATION_MIN_KT (the absolute
# block would run: slower than _ohmic_layer, no more accurate). Frumkin g ≥ 0 behind R_u
# (absolute block at layers.FRUMKIN_LAYER_RTOL) follows the same k_s·t_scale rule.
# ROUTE_HELD_LAYERS_TO_CORE adds what is still held back (_held_back) and ships off: a
# repulsive Frumkin layer, a layer behind R_u below DEVIATION_MIN_KT or at C_dl = 0 above
# that K, and a reversible couple behind R_u (Butler–Volmer at layers.REVERSIBLE_KS_S is
# 0.9–1.1e-4 of i_p off Nernst at 10 V/s, against a 1e-5 target). Tests and benchmarks of
# the held classes set it True. A CPE behind R_u routes like C_dl, judged with its C_∞
# (> 0, so the C_dl = 0 K-hold never applies); the held classes keep _ohmic_layer's
# ladder.
ROUTE_LAYERS_TO_CORE = True
ROUTE_HELD_LAYERS_TO_CORE = False


def _held_back(model: SurfaceModel, area_m2: float, wave, Cdl_F: float) -> bool:
    """True for the eligible layers kept on their old paths unless
    ROUTE_HELD_LAYERS_TO_CORE: a repulsive Frumkin layer (g < 0) and, behind R_u,
    a layer with any reversible step, one whose fastest
    k_s·t_scale is below layers.DEVIATION_MIN_KT (Frumkin included), or one at Cdl_F = 0
    whose layers.feedback_K exceeds layers.DEVIATION_MAX_K_CDL0. Call only on
    _core_eligible layers (k_s·t_scale and K need a layer block). Never the phase law:
    it has no old path to be held on. With a CPE behind R_u, Cdl_F is its C_∞.
    The class by name: _hold_reason."""
    return _hold_reason(model, area_m2, wave, Cdl_F)[0] is not None


def _hold_reason(
    model: SurfaceModel, area_m2: float, wave, Cdl_F: float, constraints: bool = True
) -> tuple[str | None, float]:
    """(class, K) of _held_back's hold: "repulsive", "reversible", "slow" or "feedback"
    (K = layers.feedback_K, judged only for that class; nan otherwise), or (None, nan).
    With an R_u law or R_p the class decides: some classes go to the core, the others are
    refused (_cell_route). `constraints` False: without the Nernst constraints (a reversible
    layer is the "reversible" class), for an E_eff-reading law at C = 0."""
    if _on_phase_path(model):
        return None, math.nan
    from . import layers

    if constraints and layers.REVERSIBLE_AS_CONSTRAINTS and model.reversible:
        # every step reversible, Nernst constraints (layers.ReversibleLayerBlock):
        # no rate to be slow, no K to collapse the step, Frumkin of either sign
        return None, math.nan
    if model.has_interactions and model.g < 0:
        return "repulsive", math.nan
    if model.Ru_ohm <= 0:
        return None, math.nan
    rates = [c.ks_s for c in model.couples]
    if model.square is not None:
        rates += list(model.square.rates)
    if any(r == math.inf for r in rates):
        return "reversible", math.nan
    block = layers.SurfaceLayerBlock(model, area_m2, wave)
    # below DEVIATION_MIN_KT the core would run the absolute block behind R_u, ~13 % slower
    # than _ohmic_layer on a case with k_s·t_scale 0.41 and no more accurate, so the layer
    # stays on its old path.
    if float(block.law.ks.max()) * block.t_scale < layers.DEVIATION_MIN_KT:
        return "slow", math.nan
    if Cdl_F > 0:
        return None, math.nan
    K = layers.feedback_K(block)
    return ("feedback", K) if K > layers.DEVIATION_MAX_K_CDL0 else (None, K)


# ------------------------------------------- R_u laws and R_p on layers and films
# R_u laws and R_p live on the Kirchhoff row of the core. The old paths take neither, so
# behind R_u a law or R_p runs on the native core only. The layer classes _held_back keeps
# on _ohmic_layer go to the core with a law or R_p where the core runs them (a reversible
# step, at layers.REVERSIBLE_KS_S: up to 1.1e-4 of i_p off Nernst at 10 V/s against a 1e-5
# target; a slow layer, cost only), and are refused where it does not (g < 0; C_dl = 0
# above DEVIATION_MAX_K_CDL0).
CELL_REFUSALS = {
    "repulsive": "an R_u law or R_p on a repulsive Frumkin layer (g < 0): the core misses "
    "the accuracy target there (~6e-6 of i_p) and the old path takes no law or R_p; not yet "
    "planned",
    "feedback": "an R_u law or R_p behind R_u at C_dl = 0 with K = R_max·k_s·C_ads = "
    "{K:.4g} > {K_max:g}: the core's step collapses there and the old path takes "
    "no law or R_p; give C_dl > 0",
    "old_path": "an R_u law or R_p on this {what}: it has no native-core path ({why}) and "
    "the old paths take no law or R_p",
    "dispersion": "an R_u law that reads the layer's state on a dispersed layer (σ > 0): "
    "its block holds per-site fractions and Γ-weighted amounts, no mean fraction to read",
    "amount": "an R_u law reads a fraction: {key!r} is an amount (Γ·x, mol m⁻²); read the "
    "fraction ('S1')",
}
CELL_HELD_NOTES = {
    "reversible": "native core with an R_u law or R_p: a reversible step runs as "
    "Butler–Volmer at k_s = 1e6 s⁻¹, up to 1.1e-4 of i_p off Nernst at 10 V/s (target 1e-5)",
    "slow": "native core with an R_u law or R_p: k_s·t_scale below "
    "layers.DEVIATION_MIN_KT, held on _ohmic_layer without one for speed only",
}
PARALLEL_NOTE = "R_p without R_u: E_eff = E, its current E/R_p added exactly (sampled)"


def _cell_parts(model: SurfaceModel, resistance, R_p_ohm) -> tuple:
    """(model, law, R_p) of surface.simulate's `resistance` and `R_p_ohm`, validated: a
    law and model.Ru_ohm > 0 are exclusive (one R_u, as solution.simulate); a
    ConstantResistance(R) becomes model.Ru_ohm = R (law None); R_p > 0 (inf: none)."""
    R_p = float(R_p_ohm)
    if not R_p > 0:  # NaN too
        raise ValueError(f"R_p must be > 0 Ω (inf: none), got {R_p_ohm}")
    if resistance is None:
        return model, None, R_p
    if model.Ru_ohm > 0:
        raise ValueError("an R_u law replaces model.Ru_ohm: give one or the other")
    if isinstance(resistance, ConstantResistance):
        model = replace(model, Ru_ohm=float(resistance.R))
        model.validate()  # as model.Ru_ohm = R would be
        return model, None, R_p
    lo, hi = float(resistance.r_min), float(resistance.r_max)
    if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo <= hi):
        raise ValueError(f"an R_u law needs 0 < R_min ≤ R_max < inf, got {lo}, {hi}")
    # behind R_u's bound the model's own rules hold (e.g. the tau_ratio range behind R_u)
    replace(model, Ru_ohm=hi).validate()
    key = resistance.reads
    if key is not None:
        if model.sigma_E0_V > 0:
            raise ValueError(CELL_REFUSALS["dispersion"])
        if key.startswith("Gamma."):
            raise ValueError(CELL_REFUSALS["amount"].format(key=key))
    return model, resistance, R_p


def _film_reads(model: SurfaceModel, law):
    """The law a film's run reads: "S1" (MixingResistance's default, a layer's oxidised
    fraction) becomes the film's mean oxidised fraction, "mean.S1" (films) or "mean.theta"
    (a D(θ) film, transport_films); a film's content has no plain "S1"."""
    if law is None or getattr(law, "reads", None) != "S1" or not is_dataclass(law):
        return law  # another key, or a law that is not a dataclass: as given
    return replace(law, reads="mean.S1" if model.tau_ratio == 1 else "mean.theta")


def _with_parallel(res: SurfaceResult, R_p: float) -> SurfaceResult:
    """res with R_p's current E/R_p added (no R_u: E_eff = E exactly), sampled at its
    output times, and noted."""
    res.current = res.current + np.asarray(res.potential, float) / R_p
    res.metadata = {**res.metadata, "R_p_ohm": R_p, "parallel": PARALLEL_NOTE}
    if "regime" in res.metadata:
        res.metadata["regime"] += f", R_p = {R_p:.4g} Ω"
    return res


def cell_describe(model: SurfaceModel, law=None, R_p: float = math.inf) -> dict:
    """describe(model), or _cell_describe's card with a law or R_p: the record layers, films
    and transport_films give a run called directly with them (else the
    regime would say "R_u = R_max Ω")."""
    R_p = float(R_p)  # as solution.simulate takes it
    if law is None and not R_p < math.inf:
        return describe(model)
    return _cell_describe(model, law, R_p)


def _cell_describe(model: SurfaceModel, law, R_p: float) -> dict:
    """describe() of a run with a law or R_p: behind R_u's bound for the assumptions, the
    regime naming the law and R_p."""
    if law is None:
        card = describe(model)
    else:
        card = describe(replace(model, Ru_ohm=float(law.r_max)))
        fixed = f", R_u = {float(law.r_max):.4g} Ω (Roullier & Laviron 1983)"
        what = (f", R_u law {type(law).__name__} ({float(law.r_min):.4g}–"
                f"{float(law.r_max):.4g} Ω)")  # fmt: skip
        card["regime"] = card["regime"].replace(fixed, what)
    if R_p < math.inf:
        card["regime"] += f", R_p = {R_p:.4g} Ω"
    return card


# The R_u → 0 limit of a law or R_p behind R_u, taken where it stays within a controlled
# error. Its error bound, in units of the R_u = 0 run's faradaic peak, is 1e-5 of i_p.
CELL_SHORTCUT_TOL = 1e-5
CELL_SHORTCUT_NOTE = (
    "R_u → 0 limit: layer at E_eff = E, double layer as an R_u·C_dl circuit, R_p's current "
    "E/R_p; error bound {bound:.3g} of the faradaic peak ≤ {tol:g}"
)


def cell_shortcut_bound(
    model: SurfaceModel,
    law,
    R_p: float,
    r_max: float,
    area_m2: float,
    wave,
    t,
    Cdl_F: float,
    i_far0: np.ndarray | None = None,
) -> float:
    """Upper bound on |i − i₀|/P of the R_u → 0 limit i₀ (the R_u = 0 run at E_eff = E,
    C_dl through an R_max·C_dl circuit, E/R_p) for a law or R_p behind R_u ≤ r_max; inf
    where no bound holds (the phase path, an unknown law, a sigmoid whose Kirchhoff root
    may not be unique, one distinct output time: a sampled current, not an interval mean;
    a kinetic layer with interaction coefficients, whose peak
    i_b and W_s do not bound). P = the R_u = 0 run's faradaic peak (`i_far0`, its current at `t`,
    A), the 1e-5 scale. With η = r_max·(i_b + C_dl·v + E_max/R_p) the largest drop
    (ohmic_bound: i_b = FAΓ·n·v/W_s bounds every faradaic peak), W_s = peak_scale_V
    (4w for a steeper sigmoid), a = η/W_s, ρ = r_max/R_p, τ = r_max·C_dl, Δt the narrowest
    averaging bin (_interval_edges: an end bin is half a spacing) and Δ the shortest time
    from a sweep corner (start, vertex) to the first output time after it (a sample at the
    corner holds the state before it):

    - faradaic, an interval average: the static shift |∂i/∂E|·η ≤ 2·i_b·a (the narrowest
      peak's slope ≤ i_b/W_s, a factor 2 kept); E_eff's rate off E's by η'/v ≤ 3a + ρ
      (R·di/dt and dR/dt·i), a factor 2 kept for the kinetic lag; and the corners, where
      η moves by r_max·(C_dl·|Δv| + J) inside one interval: (i_b/v)·r_max·(C_dl·|Δv| +
      J)/Δt, J the R_u = 0 run's largest jump in faradaic current across a corner
      (_corner_jump; a kinetic layer's start-up transient, which put the
      shortcut 6.6× off in one case; from rest at the start, so a sample at t = 0 does not hide it);
    - charging, sampled at the output times (C_dl > 0 only on a layer at equilibrium,
      _equilibrium_layer; else inf): C_dl·v·(3a + ρ) + τ·J/Δt +
      J·exp(−Δ/τ) (R·i_F's jump relaxing through τ), and with a
      law C_dl·|Δv|·exp(−Δ/τ) (R at the corner is not R_max);
    - leak: η/R_p, and C_dl·E_max/R_p·exp(−Δ/τ) (the start transient, E_start/R_p).
    """
    from .elements import MixingResistance, SigmoidResistance

    if _on_phase_path(model) or not (math.isfinite(r_max) and r_max > 0):
        return math.inf
    if not model.reversible and any((model.beta, model.gamma, model.lam, model.mu)):
        # a kinetic layer whose rates read its state (Laviron–Roullier coefficients) can
        # peak far narrower than peak_scale_V and above i_b (λ = γ = 5, k_s e⁵, 1 V/s: a
        # peak ~31·i_b, 1.5e-4 to 5e-3 against bounds ≤ 3.8e-6)
        return math.inf
    v = abs(float(wave.scan_rate_V_s))
    w_s = peak_scale_V(model)
    fag = FARADAY * area_m2 * model.Gamma_mol_cm2 * MOL_CM2_TO_MOL_M2
    n_total = float(_cumulative_n(model)[-1])
    i_b = fag * n_total * v / w_s
    e_max = max(abs(e) for e in wave.cycle_path())
    leak = e_max / R_p if R_p < math.inf else 0.0
    eta = r_max * (i_b + Cdl_F * v + leak)
    w_eff, dr = w_s, 0.0
    if law is not None:
        lo, hi = float(law.r_min), float(law.r_max)
        dr = hi - lo
        if isinstance(law, SigmoidResistance):
            w_eff = min(w_s, 4.0 * float(law.w))
            # global uniqueness test on every bracket: one Kirchhoff root (else the core's check)
            if eta * dr / (4.0 * float(law.w) * lo) >= 0.5:
                return math.inf
        elif isinstance(law, MixingResistance):
            w_eff = w_s / max(n_total, 1.0)  # dθ/dt ≤ n·v/W_s of the fraction it reads
        else:
            return math.inf  # no bound on an unknown law's dR/dt
    a = eta / w_eff
    rho = r_max / R_p if R_p < math.inf else 0.0
    tau = r_max * Cdl_F
    t_in = np.asarray(t, float)
    edges = _interval_edges(t_in, wave)
    if edges is None:
        # one distinct output time: its current is a sample (SINGLE_TIME_NOTE), not an
        # interval mean, and the faradaic terms bound means (k_s 1e5
        # at t = 5 µs, 7.8e-5 of the peak against a bound of 1.1e-6)
        return math.inf
    if tau > 0 and not _equilibrium_layer(model):
        # the charging is sampled and carries −τ·di_F/dt: a kinetic layer's (or a film's)
        # transient after a corner has no a-priori bound on di_F/dt, and the faradaic
        # averaging bins hide it (k_s 1e5, C_dl 1e-4 F, t = [5 µs,
        # 1 s]: 9.5e-5 of the peak against a bound of 3.6e-7, ∝ R_u)
        return math.inf
    t, _, lo, hi = edges
    dt = float(np.min(hi - lo))  # the narrowest averaging bin (an end bin is half a spacing)
    corners, prev, dv = [], 0.0, 0.0
    for t0, _, _, rate in _segments(wave):
        corners.append(t0)
        dv = max(dv, abs(rate - prev))
        prev = rate
    # Δ counts from a corner to the first output after it: a sample at the corner holds
    # the state before it (the R·C charging, the leak and E_eff are continuous there)
    after = [t[t > c] for c in corners]
    gap = min((float(x[0] - c) for c, x in zip(corners, after) if x.size), default=math.inf)
    jump, peak = 0.0, 0.0
    if i_far0 is not None and np.size(i_far0):
        # one value per distinct time, in time order (t_eval may be unsorted or repeat)
        f = np.asarray(i_far0, float)[np.unique(t_in, return_index=True)[1]]
        peak = float(np.max(np.abs(f)))
        jump = max((_corner_jump(f, t, c, c == corners[0], 2.0 * i_b) for c in corners),
                   default=0.0)  # fmt: skip
    if not peak > 0:
        return math.inf  # no faradaic scale to bound against
    decay = math.exp(-gap / tau) if tau > 0 and math.isfinite(gap) else 0.0
    far = 2 * i_b * a + 2 * i_b * (3 * a + rho) + i_b / v * r_max * (Cdl_F * dv + jump) / dt
    # the charging is sampled: R·i_F's jump relaxes as J·exp(−s/τ) at s after the corner
    chg = Cdl_F * v * (3 * a + rho)
    if tau > 0:
        chg += tau * jump / dt + jump * decay
    if law is not None and dr > 0:
        chg += Cdl_F * dv * decay
    lk = eta / R_p + leak * decay if R_p < math.inf else 0.0
    return float((far + chg + lk) / peak)


def _equilibrium_layer(model: SurfaceModel) -> bool:
    """True when the R_u = 0 faradaic current is a function of E and the sweep's sign (every
    step at equilibrium, no film): between corners its rate is the sweep's, bounded by
    cell_shortcut_bound's 3a term; a kinetic layer or a film relaxes on its own clock."""
    return model.tau_film_s is None and model.reversible


def _corner_jump(f: np.ndarray, t: np.ndarray, c: float, start: bool, cap: float) -> float:
    """Largest jump of the R_u = 0 run's faradaic current f (one value per distinct time t)
    across corner c: any bin of the two before c against any of the two after (a corner
    inside a bin splits its jump over two differences). Before the start the layer is at
    rest (0); a corner after the last output touches none (0); one before the first output
    (the start included, when no output is at t = 0) gets `cap`, 2·i_b (a reversible
    layer's current reverses there, |i_F| ≤ i_b)."""
    k = int(np.searchsorted(t, c, side="right"))
    post = f[k : k + 2]
    if not post.size:
        return 0.0
    if start and t[0] > c:
        return cap  # the first bin starts after the start: its mean need not show the jump
    pre = f[max(k - 2, 0) : k]
    if start:
        # from rest (0): a sample at t = 0 (bin [0, Δt/2]) is already after the start
        post = np.concatenate([pre, post])
        pre = np.concatenate([np.zeros(1), pre])
    elif not pre.size:
        return cap
    return float(np.max(np.abs(post[:, None] - pre[None, :])))


def _cell_shortcut(
    card: SurfaceModel, law, R_p: float, r_max: float, area_m2: float, wave, t, Cdl_F: float
):
    """surface.simulate's R_u → 0 limit of a law or R_p behind R_u, or None where
    cell_shortcut_bound exceeds CELL_SHORTCUT_TOL (the core then runs it, or refuses).
    The R_u = 0 run (whatever its path: a repulsive or K > 300 layer included), C_dl
    through an R·C_dl circuit (exact start-up at E_start and every vertex, R the constant
    R_u or the law's R_max), E/R_p and, at C_dl > 0, R_p's start transient
    −(E_start/R_p)·exp(−t/τ) (the core starts at rest: no current at t = 0). A key the
    block does not hold is refused as the core would."""
    if law is not None and law.reads is not None and not _cell_key_held(card, law, area_m2,
                                                                         wave, Cdl_F):  # fmt: skip
        return None  # the core names the missing key
    if _on_phase_path(card):
        return None
    plain = simulate(replace(card, Ru_ohm=0.0), area_m2, wave, t)
    bound = cell_shortcut_bound(card, law, R_p, r_max, area_m2, wave, t, Cdl_F, plain.current)
    if not bound <= CELL_SHORTCUT_TOL:
        return None
    tau = r_max * Cdl_F
    cur = plain.current + Cdl_F * _rc_sweep_rate(wave, t, tau)
    if R_p < math.inf:
        cur = cur + np.asarray(plain.potential, float) / R_p
        if tau > 0:
            cur = cur - wave.E_start / R_p * np.exp(-np.asarray(t, float) / tau)
    plain.current = cur
    meta = {**plain.metadata, **_cell_describe(card, law, R_p)}
    meta["ohmic_drop"] = CELL_SHORTCUT_NOTE.format(bound=bound, tol=CELL_SHORTCUT_TOL)
    meta["cell_route"] = {"route": "R_u → 0 limit", "bound": bound, "tol": CELL_SHORTCUT_TOL}
    if R_p < math.inf:
        meta["R_p_ohm"] = R_p
    if law is not None:
        meta["resistance"] = {"law": type(law).__name__, "reads": law.reads,
                              "r_min": float(law.r_min), "r_max": float(law.r_max)}  # fmt: skip
    plain.metadata = meta
    return plain


def _cell_key_held(card: SurfaceModel, law, area_m2: float, wave, Cdl_F: float) -> bool:
    """True when the block the core would build holds the law's key (a film reads
    _film_reads's); False where no block can be built (the core decides then)."""
    try:
        model = replace(card, Ru_ohm=float(law.r_max))
        if model.tau_film_s is not None:
            from . import films

            blk = films.make_film_block(model, area_m2, wave, Cdl_F)
            key = _film_reads(model, law).reads
        else:
            from . import layers

            blk = layers.SurfaceLayerBlock(model, area_m2, wave)
            key = law.reads
        return key in blk.content(blk.initial(wave.E_start, np.zeros(0)))
    except Exception:  # noqa: BLE001  (no block: the core path decides, or refuses)
        return False


def _cell_route(model: SurfaceModel, cpe, area_m2: float, wave, Cdl_F: float,
                R_p_ohm: float = math.inf, law=None):  # fmt: skip
    """("layer" or "film", the forced hold class or None) of a run with a law or R_p behind
    R_u (model.Ru_ohm its bound), or ValueError (CELL_REFUSALS): the core whatever the
    hold for the classes it runs, a refusal for the others. A film goes to the
    core whenever a block takes it (no film class is held)."""
    if model.tau_film_s is not None:
        if _film_core_eligible(model, cpe):
            return "film", None
        why = ("routed off: ROUTE_TRANSPORT_FILMS_TO_CORE" if not ROUTE_TRANSPORT_FILMS_TO_CORE
               else "D(θ) outside the blocks' law or ratio range")  # fmt: skip
        raise ValueError(CELL_REFUSALS["old_path"].format(what="film", why=why))
    if not (ROUTE_LAYERS_TO_CORE and _core_eligible(model, cpe)):
        why = "routed off: ROUTE_LAYERS_TO_CORE"
        raise ValueError(CELL_REFUSALS["old_path"].format(what="layer", why=why))
    kind, K = _hold_reason(model, area_m2, wave, Cdl_F)
    from . import layers

    if model.reversible and not layers.constraints_apply(R_p_ohm, law, Cdl_F):
        # with a law that reads E_eff at C = 0 (refused beside algebraic rows) a
        # reversible layer keeps its Butler–Volmer stand-in and its classes (repulsive
        # refused, reversible held); R_p runs on the constraint block
        kind, K = _hold_reason(model, area_m2, wave, Cdl_F, constraints=False)
    if kind in ("reversible", "slow") and Cdl_F == 0:
        # _hold_reason stops at the first class; the core's C_dl = 0 limit holds for these
        # too (a reversible layer at K ≈ 2e5 would otherwise be routed)
        K = layers.feedback_K(layers.SurfaceLayerBlock(model, area_m2, wave))
        if K > layers.DEVIATION_MAX_K_CDL0:
            kind = "feedback"
    if kind in ("repulsive", "feedback") and not ROUTE_HELD_LAYERS_TO_CORE:
        raise ValueError(CELL_REFUSALS[kind].format(K=K, K_max=layers.DEVIATION_MAX_K_CDL0))
    return "layer", kind if kind in CELL_HELD_NOTES else None


def _on_core(model: SurfaceModel, cpe, area_m2: float, wave, Cdl_F: float) -> bool:
    """True when ROUTE_LAYERS_TO_CORE is on and _core_eligible(model, cpe), and the layer is
    not _held_back (at this area, programme and C_dl) or ROUTE_HELD_LAYERS_TO_CORE is on
    too."""
    if not (ROUTE_LAYERS_TO_CORE and _core_eligible(model, cpe)):
        return False
    return ROUTE_HELD_LAYERS_TO_CORE or not _held_back(model, area_m2, wave, Cdl_F)


# Film routing. Every one-coefficient film runs on the core; it has no other path
# (RETIRED_PATH).
FILM_CORE_PATH_NOTE = "native core (film block)"
# A one-couple film with D(θ) (tau_ratio ≠ 1) goes to transport_films' blocks too (through
# films.simulate), on ramps and programmes, when this is on; False puts D(θ) films back on
# the old D(θ) path (ramps only). Kept on the old path whatever the switch: a ratio beyond
# transport_films.TRANSPORT_FILM_RATIO_MAX (1e±6; SurfaceModel accepts any r at R_u 0), or a
# transport law other than the exponential one the blocks carry. A CPE behind R_u routes
# too (its ladder a series element on the core).
ROUTE_TRANSPORT_FILMS_TO_CORE = True
TRANSPORT_FILM_CORE_PATH_NOTE = "native core (D(θ) film block)"


def _film_core_note(model: SurfaceModel) -> str:
    """The surface_path note of a film run on the core: D(θ) or one coefficient."""
    return FILM_CORE_PATH_NOTE if model.tau_ratio == 1 else TRANSPORT_FILM_CORE_PATH_NOTE


def _transport_film_routable(model: SurfaceModel) -> bool:
    """True for a D(θ) film the transport_films blocks take: one couple, the exponential law,
    and 1e-6 ≤ tau_ratio ≤ 1e6 (transport_films.TRANSPORT_FILM_RATIO_MAX)."""
    from . import transport_films

    r = float(model.tau_ratio)
    if TRANSPORT_LAW != "exponential" or len(model.couples) != 1 or not r > 0:
        return False
    bound = math.log(transport_films.TRANSPORT_FILM_RATIO_MAX) * (1 + 1e-12)
    return abs(math.log(r)) <= bound


def _film_core_eligible(model: SurfaceModel, cpe) -> bool:
    """True for the films the core takes once routed: a finite film with one
    charge-transport coefficient (tau_ratio = 1), or with D(θ) when
    ROUTE_TRANSPORT_FILMS_TO_CORE is on and _transport_film_routable; with or
    without a CPE behind R_u (its ladder a series element; `cpe` does not
    decide; kept for the callers)."""
    if model.tau_film_s is None:
        return False
    if model.tau_ratio == 1:
        return True
    return ROUTE_TRANSPORT_FILMS_TO_CORE and _transport_film_routable(model)


def _film_on_core(model: SurfaceModel, cpe, area_m2: float, wave, Cdl_F: float) -> bool:
    """True when the film is _film_core_eligible (no film class is held and
    no switch sends one back); area, programme and C_dl kept for the callers."""
    return _film_core_eligible(model, cpe)


def _core_eligible(model: SurfaceModel, cpe) -> bool:
    """True for the layers surface.simulate runs on the native core once routed:
    every diffusionless layer with finite rates, with or without R_u, and
    a reversible one behind R_u (BV at layers.REVERSIBLE_KS_S). Kept on their old paths:
    a reversible layer without R_u (the closed form) and every film.
    The phase law (Frumkin past G_LIMIT) is eligible, with or without R_u; so is a CPE
    behind R_u (its ladder a series element; `cpe` does not decide; kept for
    the callers)."""
    if model.tau_film_s is not None:
        return False
    return model.Ru_ohm > 0 or not model.reversible


# The surface paths that were retired: the one-coefficient film integrators and the kinetic
# square at R_u = 0. Every such film and square runs on the core; their curves are frozen
# fixtures (tests/_retired_fixtures.py).
RETIRED_PATH = "{what} has no old path (its integrator was retired; the native core runs it)"


def _old_path(
    model: SurfaceModel, wave: Waveform, t: np.ndarray, ohmic: bool, ohm: tuple, ladder
) -> tuple[np.ndarray, dict]:
    """(per-FΓ current, notes) of the surface paths not on the core (_on_core): the D(θ)
    films the blocks do not take (_transport_film, _ohmic_transport_film), the reversible
    closed form, and the layers still held back (_held_back, a CPE's per-FΓ ladder behind
    R_u): behind R_u _ohmic_layer, and a repulsive Frumkin layer without R_u _kinetic_layer.
    A one-coefficient film or a kinetic square at R_u = 0 reaches here only when routing is
    bypassed (ROUTE_LAYERS_TO_CORE off, _on_core patched): RETIRED_PATH, by name."""
    if model.tau_film_s is not None and model.tau_ratio == 1:
        raise ValueError(RETIRED_PATH.format(what="a film with one transport coefficient"))
    if ohmic and model.tau_film_s is not None:
        per_fg = _ohmic_transport_film(model, *ohm, ladder=ladder)
    elif model.tau_film_s is not None:
        per_fg = _transport_film(model, wave, t)
    elif ohmic:
        per_fg = _ohmic_layer(model, *ohm, ladder=ladder)
    elif model.square is not None and model.reversible:
        # All equilibria fast: one Langmuir couple at E_r (Laviron 1980 eqs. 43-47), since
        # (Ox + HOx)/(Red + HRed) = exp[f(E - E_r)] exactly.
        apparent = replace(model.couples[0], E0=square_apparent_E0(model))
        per_fg = _reversible_layer(replace(model, couples=(apparent,), square=None), wave, t)
    elif model.square is not None:
        raise ValueError(RETIRED_PATH.format(what="a kinetic square scheme without R_u"))
    elif all(c.reversible for c in model.couples):
        per_fg = _reversible_layer(model, wave, t)
    else:
        per_fg = _kinetic_layer(model, wave, t)
    return per_fg, {}


def _phase_spike_note(wave: Waveform, t: np.ndarray, per_fg: np.ndarray) -> dict:
    """{"phase_spike": ...} when a sweep's jump is resolved by fewer than
    PHASE_SPIKE_SPACINGS output spacings (its averaged current above half its height on
    fewer samples), else {}: the height is then not resolved on this grid, the charge is.
    The core's solver steps are not returned, so the spike is judged on the averaged
    current on the output grid itself."""
    ts, first = np.unique(t, return_index=True)
    if ts.size < 3:
        return {}
    i = per_fg[first]
    E = potential_at(wave, ts)
    spacing = float(np.median(np.diff(ts))) * wave.scan_rate_V_s
    for t0, t1, _, slope in _segments(wave):
        sel = (ts >= t0) & (ts <= t1)
        if slope == 0 or sel.sum() < 3:
            continue
        fwhm = _spike_fwhm_V(E[sel], i[sel])
        if fwhm < PHASE_SPIKE_SPACINGS * spacing:
            return {"phase_spike": (
                f"the jump's current spike is under {PHASE_SPIKE_SPACINGS:g} output spacings "
                f"({spacing * 1e3:.3g} mV) wide (FWHM {fwhm * 1e3:.3g} mV on the output grid):"
                " its height is not resolved on this grid, its charge is")}  # fmt: skip
    return {}


def _on_phase_path(model: SurfaceModel) -> bool:
    """True for a kinetic one-couple layer past G_LIMIT (only there)."""
    return (
        model.has_interactions
        and model.g > G_LIMIT * (1 + 1e-12)
        and not model.couples[0].reversible
    )


def describe(model: SurfaceModel) -> dict:
    """Regime, assumptions and citations of a model: JSON-ready, travels with every fit.

    Assumptions come from SURFACE_ASSUMPTIONS, chosen by which pieces the model uses;
    nothing here is computed, so the record states what the simulation took for granted.
    """
    film = model.tau_film_s is not None
    if model.square is not None:
        kind = "reversible" if model.reversible else "kinetic"
        regime = f"1e⁻/1H⁺ square scheme, {kind} (Laviron 1980)"
        parts = ["common", "layer", kind, "square"]
    elif film and model.reversible:
        regime, parts = "finite film (Aoki 1983)", ["common", "film", "film_nernst"]
    elif film:
        marcus = any(c.marcus for c in model.couples)
        law = "Marcus–Hush–Chidsey" if marcus else "Butler–Volmer"
        regime = f"finite film (Aoki 1983), {law} boundary (Andrieux & Savéant 1980)"
        parts = ["common", "film", "film_kinetic", "marcus" if marcus else "kinetic"]
        if marcus and not all(c.marcus for c in model.couples):
            parts.append("kinetic")
    elif all(c.reversible for c in model.couples):
        regime, parts = "reversible layer", ["common", "layer", "reversible"]
    elif any(c.marcus for c in model.couples):
        regime = "kinetic layer, Marcus–Hush–Chidsey (Weber & Creager 1994)"
        parts = ["common", "layer", "marcus"]
        if not all(c.marcus for c in model.couples):  # a chain may mix the two rate laws
            parts.append("kinetic")
    elif _on_phase_path(model) and model.g > G_MAX:
        regime = (
            "phase transition (mean field, metastable branches; Laviron–Roullier 1980, "
            "Laviron 1974, Scholz 2005)"
        )
        parts = ["common", "layer", "kinetic"]
    elif _on_phase_path(model):
        regime = "kinetic layer at the critical point (Laviron–Roullier 1980, Laviron 1974)"
        parts = ["common", "layer", "kinetic"]
    else:
        regime = "kinetic layer (Laviron 1979 / Laviron–Roullier 1980)"
        parts = ["common", "layer", "kinetic"]
    parts.insert(1, "ohmic" if model.Ru_ohm > 0 else "no_ohmic")
    if _on_phase_path(model):
        parts.append("frumkin_phase" if model.g > G_MAX else "frumkin_critical")
    elif model.has_interactions:
        parts.append("frumkin")
    else:
        parts.append("langmuir")
    parts.append("current")
    if model.sigma_E0_V > 0:
        parts.append("dispersion")
    if len(model.couples) > 1:
        parts.append("chain")
    if film and model.Ru_ohm > 0:
        parts.append("ohmic_film")
    assumptions = [a for part in parts for a in SURFACE_ASSUMPTIONS[part]]
    if film and model.tau_ratio != 1:
        # the equal-D_ct statements of Aoki's film give way to D(θ)
        regime += (
            f", charge transport D(θ) {TRANSPORT_LAW} between D_red and D_ox (Crank 1975, "
            f"ch. 9), r = τ_ox/τ_red = {model.tau_ratio:.4g}"
        )
        equal_d = {SURFACE_ASSUMPTIONS["film"][0], SURFACE_ASSUMPTIONS["film_kinetic"][0]}
        assumptions = [a for a in assumptions if a not in equal_d]
        if not model.reversible:
            assumptions.append(_FILM_KINETIC_TRANSPORT)
        assumptions += SURFACE_ASSUMPTIONS["film_transport"]
    if model.Ru_ohm > 0:
        regime += f", R_u = {model.Ru_ohm:.4g} Ω (Roullier & Laviron 1983)"
    return {
        "model": "surface",
        "regime": regime,
        "assumptions": assumptions,
        "cite": list(SURFACE_CITATIONS),  # identifiers, as before
        "references": dict(SURFACE_CITATIONS),
    }


# ------------------------------------------------------- staircase, step, chronocoulometry
# The old surface paths integrate ramps only; a programme of holds (a staircase CV or LSV,
# a CA, chronocoulometry) runs on the core for every layer `_core_eligible` admits and
# programme_refusal does not refuse: the core is the only path that runs them, and
# Montella III eq. 30/35 (behind R_u with C_dl) is its reference. Behind R_u and with
# Frumkin interactions (_programme_tight) the run takes PROGRAMME_HELD_RTOL: the core was
# within the accuracy target at rtol 1e-10 where it missed at 1e-8 (Frumkin 3.4e-8 against
# 2.1e-5 of i_p; behind R_u part of the miss). ROUTE_LAYERS_TO_CORE does not apply: there
# is no old path here. The classes surface._held_back holds on ramps because the core
# misses the target or blows up there are refused by name (programme_refusal,
# PROGRAMME_REFUSALS); a class held on ramps only for speed (k_s·t_scale below
# layers.DEVIATION_MIN_KT behind R_u) runs on the core.
PROGRAMME_HELD_RTOL = 1e-10
# The block on a programme of holds is the absolute SurfaceLayerBlock, also where
# layers.make_block takes the deviation form on a ramp: on Montella's staircase (160
# steps) the absolute block is affine on each hold and runs on exact holds,
# 0.2-0.4 s per run within 4e-12 of |ψ|max at Λ = 100 and 1000, where the deviation block
# (its e_r relaxing after every jump, never affine) took 16-33 s and read 1e-7 at γ = 0.25.
# The deviation form's gain is on a sweep (the solver's rtol on the lag); a hold has none.
# The fast couples were measured too (k_s 1e4-1e6 s⁻¹, Montella's 160-step CV,
# averaged and sampled at γ = 0.25, against the absolute block at rtol 1e-12):
# without R_u the absolute block is exact (exact holds, 0.5-0.9 s; Frumkin g = 0.5 within
# 4e-13, ≤ 14 s), the deviation block 4e-12-1e-9 in 24-53 s; behind R_u (K 1-300, C_dl 0
# and 1e-7 F) the absolute block is within 1.3e-6 of the reversible peak (target 1e-5) in
# 5-26 s, the deviation block within 5.7e-6 in 15-86 s, and at C_dl 0, K 1e3-1e4 (run
# here since STAIRCASE_MAX_K_CDL0) the absolute block still ran (≤ 4.5e-7, ≤ 5.2 s) where the
# deviation block took 119 s and then passed a 300 s guard. So the absolute block runs
# every programme: no case favours the deviation form.
PROGRAMME_HELD_NOTE = (
    "native core at rtol {rtol:g}{rows}: behind R_u, with Frumkin interactions or for a "
    "D(θ) film a programme of holds runs at this tolerance (within the accuracy target at "
    "1e-10, not at 1e-8)"
)
# Behind R_u the layer's own rows keep OHMIC_LAYER_RTOL (SurfaceLayerBlock.rtol): only the
# E_eff row and the charges take PROGRAMME_HELD_RTOL.
PROGRAMME_HELD_ROWS = " (the layer's rows at OHMIC_LAYER_RTOL = {rtol:g} behind R_u)"
REVERSIBLE_PROGRAMME_NOTE = (
    "Nernstian layer without R_u, closed form: the layer is at equilibrium with E at every "
    "instant, so each jump passes FAΓ·Δz_eq at once (a whole-step average or a window from "
    "the step's start holds it, a point sample on a hold reads 0) and the charge is "
    "FAΓ·[z_eq(E) − z_eq(E_start)]; C_dl·ΔE the same way"
)


# The layer classes where the core is known to miss the accuracy target or to blow up,
# refused on a staircase, a step or chronocoulometry (not yet planned). On ramps they stay
# on their old paths (surface._held_back), which read ramps only. Each names its measurement:
PROGRAMME_REFUSALS = {
    # the core is ~6e-6 of i_p off on a repulsive Frumkin layer, at any R_u
    "repulsive": "a repulsive Frumkin layer (g < 0): the core misses the accuracy target "
    "there (~6e-6 of i_p)",
    # a reversible step runs as Butler–Volmer at REVERSIBLE_KS_S behind R_u, ~1e-4
    "reversible": "a Nernstian (reversible) step behind R_u: the core runs it as "
    "Butler–Volmer at k_s = 1e6 s⁻¹, ~1e-4 of i_p off",
    # at C_dl = 0 the elimination of E_eff amplifies the u rows' noise ~(1+K); on a
    # ramp the absolute block slows (179 k RHS calls at K 5.1e3) and blows up by K 2.6e4. On
    # a programme it was measured to K = 1e4 (STAIRCASE_MAX_K_CDL0)
    "feedback": "behind R_u with C_dl = 0 at K = R_u·k_s·C_ads = {K:.4g} > {K_max:g}: past "
    "the measured range of the core on a programme (K ≤ 1e4)",
}
K_ROUNDOFF = 1e-9  # relative margin on the feedback K threshold (_programme_class)
# On a staircase, a CA or chronocoulometry the feedback refusal starts past the largest K
# measured, not at layers.DEVIATION_MAX_K_CDL0 (300, which still routes ramps): at C_dl 0,
# K 1e3 and 1e4, k_s 1e4 and 1e6 s⁻¹, the absolute block ran Montella's 160-step CV within
# 4.5e-7 of i_rev in ≤ 5.2 s.
STAIRCASE_MAX_K_CDL0 = 1e4
PROGRAMME_ADVICE = {
    "repulsive": "simulate or fit it as a CV/LSV (its own path)",
    "reversible": "simulate or fit it as a CV/LSV, give a finite k_s, or set R_u = 0",
    "feedback": "simulate or fit it as a CV/LSV, or give C_dl > 0",
}


def programme_refusal(
    model: SurfaceModel,
    cpe=None,
    area_m2: float | None = None,
    Cdl_F: float | None = None,
    wave=None,
    t_eval=None,
) -> str | None:
    """Why surface.simulate cannot run this layer or film on a staircase, a step or
    chronocoulometry; None if it can. `cpe` = (Q, α), a CPE
    in C_dl's place. The feedback refusal (PROGRAMME_REFUSALS) needs `area_m2` and
    `Cdl_F`: it is judged only when both are given (the app's per-model checks know
    neither). `t_eval`: a step's
    output times, which set a film's grid there (films.grid_for). A CPE runs
    staircases and steps; under a pulse it is refused (needs `wave`)."""
    # `wave` may be a bare programme.Programme (film checks): only a Waveform is a pulse
    # (anything else has no `is_pulse`)
    if cpe is not None and getattr(wave, "is_pulse", False):
        if not (float(cpe[1]) == 1.0 or float(cpe[0]) == 0.0):
            from .engine import CPE_PULSE_REFUSAL

            return CPE_PULSE_REFUSAL
    if cpe is not None and Cdl_F is not None:
        # α = 1 (or Q = 0) is the capacitor C_dl = Q, as simulate runs it (else the
        # C_dl = 0 classes would be judged at 0); α < 1 puts C_∞ > 0 on
        # the row behind R_u (Q·ψ_α at R_u = 0): only C_dl > 0 or not is read
        Cdl_F = float(Cdl_F) + float(cpe[0])
    if model.tau_film_s is not None:
        return _film_programme_refusal(model, area_m2, Cdl_F, wave, t_eval)
    kind, K = _programme_class(model, area_m2, Cdl_F)
    if kind is None:
        return None
    why = PROGRAMME_REFUSALS[kind].format(K=K, K_max=STAIRCASE_MAX_K_CDL0)
    return f"{why}; not yet planned: {PROGRAMME_ADVICE[kind]}"


FILM_RAMPS_ONLY = "a finite film runs ramps only {why}: simulate or fit it as a CV/LSV"
# Films on programmes run on the core (absolute block) only with this switch on. On a single
# film grid (first cell from the programme's shortest leg) the samples nearest a step missed
# the accuracy target (sampled staircase 1.2e-5 / 1.8e-5 of i_p at w 1, γ 1 / 0.25;
# chronocoulometry 4.3e-4 relative at 1 ms). Programmes therefore get their own grid
# (films.programme_grid: a step's δ from its first output time, a staircase refined ×2),
# and with it every routed class is within the target, measured against the slab series
# and Richardson references. D(θ) films run there too (transport_films' absolute block, the
# same grid) unless routed off or beyond the blocks' ratio range, and so do the thin and
# feedback classes (k-field blocks). Still refused: a step behind R_u sampled early
# (FILM_STEP_MIN_FIRST).
FILM_PROGRAMMES_ON_CORE = True
# the refusal with the switch off (kept for measurements: the single-grid numbers)
FILM_PROGRAMME_HELD = (
    "with films on programmes switched off (on the one film grid the samples nearest a "
    "step miss the accuracy target: sampled staircases up to 1.8e-5 of i_p, chronocoulometry "
    "4e-4 relative at 1 ms); not yet planned"
)


def _film_programme_refusal(model: SurfaceModel, area_m2, Cdl_F, wave, t_eval=None) -> str | None:
    """programme_refusal for a finite film: with FILM_PROGRAMMES_ON_CORE
    (on by default; when off, refused with FILM_PROGRAMME_HELD) the films routed to the
    core run programmes in
    absolute form (films.KFilmLawBlock, on films.programme_grid's grid); a D(θ)
    film in transport_films' absolute block; refused by name: a D(θ) film with
    ROUTE_TRANSPORT_FILMS_TO_CORE off or that the blocks do not take (_transport_film_routable:
    a ratio beyond 1e±6), every film while FILM_PROGRAMMES_ON_CORE is off, and, given `wave`,
    a step behind R_u first sampled earlier than FILM_STEP_MIN_FIRST of its duration.
    `area_m2` and `Cdl_F` are kept for the callers (no film class is held)."""
    if model.tau_ratio != 1 and not ROUTE_TRANSPORT_FILMS_TO_CORE:
        return FILM_RAMPS_ONLY.format(
            why="with D(θ) film routing off (tau_ratio ≠ 1; its old paths read ramps)"
        )
    if model.tau_ratio != 1 and TRANSPORT_LAW != "exponential":
        return FILM_RAMPS_ONLY.format(
            why=f"with the D(θ) law {TRANSPORT_LAW!r} (the film blocks carry the exponential "
            "one; its old path reads ramps)"
        )
    if model.tau_ratio != 1 and not _transport_film_routable(model):
        from . import transport_films

        rmax = transport_films.TRANSPORT_FILM_RATIO_MAX
        return FILM_RAMPS_ONLY.format(
            why=f"when tau_ratio = {float(model.tau_ratio):.4g} lies beyond {1 / rmax:g} … "
            f"{rmax:g} (the D(θ) film blocks' range; its old path reads ramps)"
        )
    if not FILM_PROGRAMMES_ON_CORE:
        return FILM_RAMPS_ONLY.format(why=f"for now ({FILM_PROGRAMME_HELD})")
    if wave is None:
        return None
    from . import films
    from . import programme as pg

    prog = wave if isinstance(wave, pg.Programme) else _compiled(wave)
    # the grid that runs: a step sizes it from its first output time (films.grid_for)
    refine, t_grid = films.grid_for(wave, t_eval)
    if (model.Ru_ohm > 0 and t_grid is not None
            and t_grid < FILM_STEP_MIN_FIRST * prog.duration):  # fmt: skip
        frac, dur = FILM_STEP_MIN_FIRST, prog.duration
        why = FILM_STEP_EARLY_HELD.format(t1=t_grid, frac=frac)
        return f"{why}; {FILM_STEP_EARLY_ADVICE.format(t_min=frac * dur, frac=frac, dur=dur)}"
    return None


# Behind R_u the first-output grid of a step stiffens the face (g0 ∝ 1/δ) against
# the R_u coupling: a CA of 1 s (τ 0.2 s, 200 Ω) whose first output is 0.1 ms after the step
# ran in 44 s (C_dl 0; 51-132 s over the classes probed), at 10 µs in 392 s (C_dl 1e-7 F)
# and past 10 min (C_dl 0, k_s 10 and 1e3 s⁻¹); at R_u 0 the cost does not grow so. A step
# behind R_u whose first output comes earlier than this fraction of its duration is refused
# (such a run would take tens of minutes). Re-measured on the
# core with the algebraic E_eff row at C_dl 0: at 200 Ω, τ 0.02-5 s, steps of
# 0.1-10 s, a first output 1e-5 of the duration ran 25-271 s at C_dl 1e-7 F and 755 s to
# past 15 min at C_dl 0 (only τ 5 s ran in 51 s); at 1e-4 of it 3-80 s. The bound stays.
FILM_STEP_MIN_FIRST = 1e-4
FILM_STEP_EARLY_HELD = (
    "a film CA behind R_u first sampled {t1:.3g} s after its step is refused (earlier than "
    "{frac:g} of the step's duration): its grid there makes the run take past 10 min "
    "(measured)"
)
FILM_STEP_EARLY_ADVICE = (
    "start sampling at {t_min:.3g} s or later after the step ({frac:g} of its {dur:.3g} s), "
    "or set R_u = 0"
)


# A film's staircase runs on Radau restarted per step (the exact holds take no film leg: 0
# of 240 measured), 17-50 times a ramp of the same window per simulation at 200 steps of
# 5 mV (1,600 steps would be ~8 times more). A fit needs a staircase simulation ≤ 20× a
# ramp, so a film staircase is held out of fits (refused before the fit) and stays a
# simulation.
FILM_STAIRCASE_FIT_REFUSAL = (
    "a staircase fit of a finite film is held: its staircase costs 17-50 times a ramp per "
    "simulation (no exact holds for a film yet; a fit allows 20×). Fit it as a "
    "CV/LSV, or simulate the staircase"
)


# A pulse is constant legs restarted one by one, as a staircase (no exact holds for
# a film); its fit cost is not measured, so it is held with the staircase's rule.
FILM_PULSE_FIT_REFUSAL = (
    "a {technique} fit of a finite film is held: its legs run as a staircase's do (no exact "
    "holds for a film yet; a film staircase costs 17-50 times a ramp per simulation, a "
    "fit allows 20×). Fit it as a CV/LSV, or simulate the {technique}"
)


def staircase_fit_refusal(model: SurfaceModel, wave) -> str | None:
    """FILM_STAIRCASE_FIT_REFUSAL for a finite film fitted on a staircase, or
    FILM_PULSE_FIT_REFUSAL on a pulse; None otherwise (a CA or chronocoulometry
    of a film costs about a ramp, and is fitted)."""
    if model.tau_film_s is None or wave.technique == "CA" or wave.is_ramp:
        return None
    if wave.is_pulse:
        return FILM_PULSE_FIT_REFUSAL.format(technique=wave.technique)
    return FILM_STAIRCASE_FIT_REFUSAL


def _compiled(wave):
    """The programme.Programme of a staircase, CA or pulse Waveform (as _simulate_programme)."""
    from . import programme as pg

    if wave.technique == "CA" or wave.is_pulse:
        return pg.from_waveform(wave)
    return pg.compile_waveform(wave)[0]


def _programme_class(model: SurfaceModel, area_m2, Cdl_F) -> tuple[str | None, float]:
    """(key of PROGRAMME_REFUSALS or None, K): the classes surface._held_back holds on
    ramps for accuracy or a blow-up, not for speed. K = layers.feedback_K, which on a
    programme of holds is the same R_u·k_s,max·C_ads as on a ramp (Λ ∝ 1/t_scale and
    k_s·t_scale ∝ t_scale: the programme's time scale cancels), judged against
    STAIRCASE_MAX_K_CDL0; computed only behind R_u at Cdl_F = 0."""
    if model.has_interactions and model.g < 0:
        return "repulsive", math.nan
    if model.Ru_ohm <= 0:
        return None, math.nan
    rates = [c.ks_s for c in model.couples]
    if model.square is not None:
        rates += list(model.square.rates)
    if any(r == math.inf for r in rates):
        return "reversible", math.nan
    if area_m2 is None or Cdl_F is None or Cdl_F > 0:
        return None, math.nan
    from . import layers
    from . import programme as pg

    # any programme: K does not depend on it (docstring); a one-leg hold at E⁰ is cheapest
    E = float(model.couples[0].E0)
    hold = pg.Programme(legs=((0.0, 1.0, E, 0.0),), E_start=E)
    K = layers.feedback_K(layers.SurfaceLayerBlock(model, area_m2, hold))
    # the cancellation of t_scale is exact only to round-off (a
    # staircase at K = 300.0 read 300.00000000000006 on the hold): a margin of K_ROUNDOFF
    refused = K > STAIRCASE_MAX_K_CDL0 * (1 + K_ROUNDOFF)
    return ("feedback", K) if refused else (None, K)


def _programme_tight(model: SurfaceModel, wave=None) -> bool:
    """True for the layers a programme of holds runs at PROGRAMME_HELD_RTOL: behind R_u or
    with Frumkin interactions (the section comment's measurement); and a D(θ) film
    on a staircase at any R_u: the absolute block's θ ~ 1 carries the core's rtol,
    and a kinetic staircase (k_s 10 s⁻¹, w 1, r 0.1, γ 0.25) read its first sample 1.9e-4 of
    i_p off at the core's rtol and 4e-6 at 1e-10. Not on a step (`wave` a CA, or a bare
    programme that films.is_step calls one) at R_u 0: a CA of τ 5 s at r 0.1 equalled the
    1e-10 run to 1.5e-11 in 30 s against 431 s."""
    if model.Ru_ohm > 0 or model.has_interactions:
        return True
    if model.tau_film_s is None or model.tau_ratio == 1:
        return False
    if wave is None:
        return True
    from . import films
    from . import programme as pg

    step = films.step_rule(wave)
    if step is None:
        step = films.is_step(wave if isinstance(wave, pg.Programme) else pg.as_programme(wave))
    return not step


def check_programme_times(wave: Waveform, t_eval) -> None:
    """Raise ValueError unless the output times of a staircase are 1-D, non-empty, finite
    and inside its programme (as surface.simulate checks a ramp's; a CA's are checked by
    solution._output_times). Without it NaN, negative and late times read the
    rest or the last step."""
    if t_eval is None or wave.technique == "CA" or wave.is_pulse:
        return  # a pulse's are checked where they are read (pulse.datum_index)
    from . import programme as pg

    t = np.asarray(t_eval, float)
    end = pg.compile_waveform(wave)[0].duration * (1 + 1e-9)
    if t.ndim != 1 or t.size == 0 or not np.all(np.isfinite(t)) or t.min() < 0 or t.max() > end:
        raise ValueError("t_eval must be 1-D, non-empty, finite and inside the programme")


def _simulate_programme(model, area_m2, wave, t_eval, Cdl_F, cpe, law=None,
                        R_p=math.inf, sens_keys=None) -> SurfaceResult:  # fmt: skip
    """A staircase CV/LSV, a CA or chronocoulometry of a layer, or an NPV, DPV or
    SWV (a film's pulse grid is a staircase's, films.grid_for): refused by name
    (programme_refusal), the closed form for a Nernstian layer without R_u
    (_reversible_programme), else the core through layers.make_block and
    engine._run_programme's rows ("total": C_dl as a charge, its jumps included; a pulse's
    through engine._run_pulse). A Frumkin layer past g = 2 on these constant legs carries
    the flag "phase_constant_legs" (pulses too).

    `law` and `R_p`: an R_u law (model.Ru_ohm then 0) and R_p, on the core; the
    refusals, holds, blocks and grids read the law's R_max as R_u (as the sweeps' routed
    model). R_p without R_u on the Nernstian closed form: a blank core run's data
    with R_p alone are added (E_eff = E: exact). `sens_keys`: the core run's
    data sensitivities (engine._run_programme) as the result's `sens`; None on the closed
    form."""
    from . import engine, layers
    from .mechanism import MechanismSpec
    from .params import Electrode, Numerics

    film = model.tau_film_s is not None
    card = model  # the run as recorded: no R_u with a law, which the card names
    if law is not None:
        model = replace(model, Ru_ohm=float(law.r_max))
    refusal = programme_refusal(model, cpe, area_m2, Cdl_F, wave, t_eval)
    if refusal:
        what = "film" if film else "layer"
        raise ValueError(f"{engine.technique_label(wave)} of this {what}: {refusal}")
    check_programme_times(wave, t_eval)
    if model.Ru_ohm == 0 and model.reversible and not film:
        res = _reversible_programme(model, area_m2, wave, t_eval, Cdl_F, cpe)
        return res if R_p == math.inf else _programme_parallel(res, area_m2, wave, t_eval, R_p)
    prog = _compiled(wave)
    c_film = Cdl_F  # the row's capacitance a film's grid reads: a CPE's C_∞ behind R_u
    if cpe is not None and model.Ru_ohm > 0 and film:
        c_film = _programme_c_inf(wave, t_eval, cpe)
    if film:
        # the absolute film block on holds (films.form gives "abs" on a programme)
        from . import films

        # a CA's δ from its first output time, a staircase refined ×2
        refine, t_grid = films.grid_for(wave, t_eval)
        block = films.make_film_block(model, area_m2, prog, c_film, refine=refine,
                                      t_grid=t_grid)  # fmt: skip
    else:
        # The absolute block on holds (the section comment), not make_block's deviation form
        block = layers.SurfaceLayerBlock(model, area_m2, prog)
    held = _programme_tight(model, wave)
    numerics = Numerics(rtol=PROGRAMME_HELD_RTOL) if held else Numerics()
    spec = MechanismSpec("surface layer", (), (), Ru_ohm=float(card.Ru_ohm), T_K=float(model.T_K))
    el = Electrode(area_mm2=area_m2 * 1e6)
    sens = layers.sens_kwargs(block, sens_keys)
    sim = engine._run_programme(spec, el, wave, t_eval, Cdl_F, numerics, boundary=block,
                                cpe=cpe, resistance=_film_reads(model, law) if film else law,
                                R_p_ohm=R_p, **sens)  # fmt: skip
    meta = {**cell_describe(card, law, R_p),
            "surface_path": _film_core_note(model) if film else CORE_PATH_NOTE,
            "technique": engine.technique_label(wave)}  # fmt: skip
    if film:
        meta["film_form"] = films.form_note(block)[0]
    for key in ("solution_current", "observation", "cpe", "resistance", "R_p_ohm"):
        if key in sim.metadata:
            meta[key] = sim.metadata[key]
    flat = any(leg.slope == 0 for leg in prog.legs)
    if flat and model.has_interactions and model.g > G_MAX:  # a hold's jump
        meta["phase_constant_legs"] = PHASE_CONSTANT_LEG_FLAG
    if held:
        rows = PROGRAMME_HELD_ROWS.format(rtol=block.rtol()) if block.rtol() else ""
        meta["programme_path"] = PROGRAMME_HELD_NOTE.format(rtol=PROGRAMME_HELD_RTOL, rows=rows)
    return SurfaceResult(time=np.asarray(sim.time, float), potential=np.asarray(sim.potential),
                         current=np.asarray(sim.current), metadata=meta,
                         charge=sim.charge, sens=sim.sens)  # fmt: skip


def _programme_parallel(res: SurfaceResult, area_m2, wave, t_eval, R_p) -> SurfaceResult:
    """A closed-form programme run (no R_u) with R_p's data added: a blank core run with R_p
    alone, observed as the run is (staircase windows, a step's charge, pulse differences;
    E_eff = E, so its i_p = E/R_p is exact), and noted."""
    from . import engine
    from .mechanism import MechanismSpec
    from .params import Electrode, Numerics

    blank = MechanismSpec("blank", (), (), Ru_ohm=0.0)
    el = Electrode(area_mm2=area_m2 * 1e6)
    sim = engine._run_programme(blank, el, wave, t_eval, 0.0, Numerics(), R_p_ohm=R_p)
    res.current = np.asarray(res.current, float) + np.asarray(sim.current, float)
    if res.charge is not None and sim.charge is not None:
        res.charge = np.asarray(res.charge, float) + np.asarray(sim.charge, float)
    res.metadata = {**res.metadata, "R_p_ohm": R_p, "parallel": PROGRAMME_PARALLEL_NOTE}
    if "regime" in res.metadata:
        res.metadata["regime"] += f", R_p = {R_p:.4g} Ω"
    return res


PROGRAMME_PARALLEL_NOTE = (
    "R_p without R_u: E_eff = E, its data E/R_p from a blank core run with R_p alone, "
    "observed as the technique's"
)


def _programme_c_inf(wave, t_eval, cpe) -> float:
    """C_∞ (F) of the ladder engine._run_programme builds for this programme: a
    film's grid reads the row's capacitance before the run."""
    from . import engine, solution
    from . import programme as pg

    if wave.technique == "CA":
        prog, rows, _ = pg.compile_waveform(
            wave, solution._output_times(wave, solution._programme(wave), t_eval)
        )
    else:
        prog, rows, _ = pg.compile_waveform(wave)
    return engine.programme_cpe_ladder(prog, rows, float(cpe[0]), float(cpe[1])).c_inf


def _reversible_programme(model, area_m2, wave, t_eval, Cdl_F, cpe=None) -> SurfaceResult:
    """A Nernstian layer without R_u on a staircase, a step or a pulse, exactly
    (REVERSIBLE_PROGRAMME_NOTE). A CA of currents is refused: its current is a Dirac at
    the step. `cpe` = (Q, α < 1) adds its closed form (programme.cpe_rows); pulses
    never bring one here (refused before)."""
    from . import engine, solution
    from . import programme as pg

    if model.square is not None:  # all equilibria fast: one couple at E_r, as _old_path
        apparent = replace(model.couples[0], E0=square_apparent_E0(model))
        model_eq = replace(model, couples=(apparent,), square=None)
    else:
        model_eq = model
    fag = FARADAY * area_m2 * model.Gamma_mol_cm2 * MOL_CM2_TO_MOL_M2

    def jumps(E_from, E_to):
        """Charge (C) each jump E_from → E_to passes, the layer's and the double layer's;
        of z's forms (_z_forms) the one nearest zero at both ends, as _interval_average."""
        a, b = np.asarray(E_from, float), np.asarray(E_to, float)
        za, zb = _z_eq(model_eq, a), _z_eq(model_eq, b)  # (forms, n)
        pick = np.argmin(np.abs(za) + np.abs(zb), axis=0)[None]
        dz = np.take_along_axis(zb, pick, axis=0)[0] - np.take_along_axis(za, pick, axis=0)[0]
        return fag * dz + Cdl_F * (b - a)

    meta = {**describe(model), "surface_path": REVERSIBLE_PROGRAMME_NOTE,
            "technique": engine.technique_label(wave)}  # fmt: skip
    if wave.technique == "CA":
        if wave.observation != "charge":
            raise ValueError(
                "CA of a Nernstian layer without R_u: its current is a Dirac at the step "
                "(the layer converts at once); use chronocoulometry, a finite k_s or R_u > 0"
            )
        t = solution._output_times(wave, solution._programme(wave), t_eval)
        q = np.full(t.shape, jumps([wave.E_start], [wave.E_step])[0])
        i = np.zeros(t.shape)  # the layer's current is a Dirac at the step: 0 after it
        if cpe is not None:
            prog_ca, rows_ca, _ = pg.compile_waveform(wave, t)
            q = q + cpe[0] * pg.cpe_rows(prog_ca, rows_ca, cpe[1])
            # the sampled current (CHARGE_OBSERVATION) carries the CPE's τ^−α tail
            # (it would read 0)
            i = i + cpe[0] * pg.cpe_current(prog_ca, t, np.zeros(t.size, int), cpe[1])
            meta["cpe"] = {"Q": cpe[0], "alpha": cpe[1], "form": engine.CPE_STEP_NOTE}
        meta["observation"] = engine.CHARGE_OBSERVATION
        return SurfaceResult(time=t, potential=np.full(t.shape, wave.E_step),
                             current=i, metadata=meta, charge=q)  # fmt: skip
    if wave.is_pulse:
        return _reversible_pulse(wave, t_eval, jumps, meta)
    prog, rows, x = pg.compile_waveform(wave)
    dq = jumps(np.concatenate([[prog.E_start], x[:-1]]), x)  # each step's jump
    values = np.zeros(len(rows))
    for k, (row, leg) in enumerate(zip(rows, prog.legs)):
        if isinstance(row, pg.Window) and row.start == leg.t0:
            values[k] = dq[k] / (row.end - row.start)
    if cpe is not None:
        values = values + cpe[0] * pg.cpe_rows(prog, rows, cpe[1])
        meta["cpe"] = {"Q": cpe[0], "alpha": cpe[1], "form": engine.CPE_STEP_NOTE}
    meta["solution_current"] = engine.STAIRCASE_CURRENT.format(
        sampling="averaged over the whole step" if wave.acquisition.sampling == "averaged"
        else f"sampled at γ = {wave.acquisition.gamma:g} of the step"
    )  # fmt: skip
    if t_eval is None:
        when = np.array([r.end if isinstance(r, pg.Window) else r.t for r in rows])
        return SurfaceResult(time=when, potential=x, current=values, metadata=meta)
    t = np.asarray(t_eval, float)
    n = engine.staircase_index(prog, t)
    rest = n < 0
    k = np.maximum(n, 0)
    return SurfaceResult(time=t, potential=np.where(rest, prog.E_start, x[k]),
                         current=np.where(rest, 0.0, values[k]), metadata=meta)  # fmt: skip


def _reversible_pulse(wave, t_eval, jumps, meta) -> SurfaceResult:
    """An NPV, DPV or SWV of a Nernstian layer without R_u, exactly: the layer and
    the double layer move all their charge at each jump (`jumps`), so a point sample reads
    0 A and so does a window inside its leg; a window that starts at its leg's start
    (pulse.sample snaps it there) reads that leg's jump charge over its width. Samples are
    taken per leaf row, never by pairing row k with leg k (a pulse samples some legs only)."""
    from . import engine, pulse
    from . import programme as pg

    prog, rows, x = pulse.compile_pulse(wave)
    E = np.array([leg.E0 for leg in prog.legs])
    dq = jumps(np.concatenate([[prog.E_start], E[:-1]]), E)  # each leg's jump (C)

    def value(r) -> float:
        """One leaf row: its leg's jump over the window when the window holds it."""
        if isinstance(r, pg.Window) and r.start == prog.legs[r.leg].t0:
            return float(dq[r.leg]) / (r.end - r.start)
        return 0.0

    times, cur, x = pulse.arrange(wave, rows, x, [value(r) for r in pg.leaves(rows)])
    meta["solution_current"] = engine.pulse_note(wave)
    if t_eval is not None:
        k = pulse.datum_index(times, t_eval)
        times, cur, x = np.asarray(t_eval, float), cur[k], x[k]
    return SurfaceResult(time=times, potential=x, current=cur, metadata=meta)


__all__ = [
    "SURFACE_ASSUMPTIONS",
    "SURFACE_BOUNDS",
    "SURFACE_CITATIONS",
    "SurfaceCouple",
    "SurfaceModel",
    "SurfaceResult",
    "SurfaceSquare",
    "bounds_for",
    "cpe_ladder",
    "cpe_series_current",
    "describe",
    "duration",
    "film_groups",
    "marcus_log_kred",
    "ohmic_bound",
    "ohmic_negligible",
    "phase_fold_delay_V",
    "phase_hysteresis_V",
    "phase_spinodals_V",
    "potential_at",
    "simulate",
    "square_E0_H",
    "square_apparent_E0",
    "square_apparent_ks",
    "tau_red_ox",
]
