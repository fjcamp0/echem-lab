"""
integral_equation.py — fixed-step integral-equation solution of an E couple, planar or sphere.

The reference stepper of echem-lab 2.0: the test oracle of the core (`tests/oracle_ie.py`,
whose acceptance cases are planar CVs, one behind R_u, the ΔE_p working curve, and a
quasi-reversible CV with unequal D on a sphere and a hemisphere) and the generator of the
ΔE_p working curve (`deltaep.solution_curve`). It is not a second production engine: one
couple O + n e⁻ ⇌ R with Butler–Volmer or Marcus kinetics, optionally behind an
uncompensated resistance R_u (no C_dl), on a plane, a sphere or a hemisphere, nothing else.
Every other model runs on the core.

Physics (Nicholson 1965, eqs. 1–7 and 13, read on the rendered PDF, Anal. Chem. 37, 1352):
semi-infinite planar diffusion of both species, so the surface concentrations are the
semi-integral of the flux J = D_O ∂c_O/∂x at x = 0 (reduction positive, mol cm⁻² s⁻¹),

    c_O(0, t) = c_O* − I(t)/√D_O,   c_R(0, t) = c_R* + I(t)/√D_R,
    I(t) = (1/√π) ∫₀ᵗ J(τ) (t − τ)^(−1/2) dτ,

and J = k_f c_O(0) − k_b c_R(0), k_f = k⁰ e^(−α n f η), k_b = k⁰ e^((1−α) n f η), η = E − E⁰
(f = F/RT); Marcus: k_f, k_b from the core's `rates.MarcusTable` (the oracle checks the
transport and the stepping, not the table). Behind R_u the potential is E_eff = E − i R_u
with i = −nFAJ (IUPAC).

Sphere, radius r₀, outside it: u = r(c − c*) obeys planar diffusion in r, so in
Laplace space Δc̄(r) = Δc̄(r₀)(r₀/r)e^(−√(s/D)(r − r₀)) and J̄ = D ∂Δc̄/∂r(r₀) =
−Δc̄(r₀)(√(sD) + D/r₀) (J of O, reduction positive, as the planar D_O ∂c_O/∂x). The
concentration–flux kernel is therefore 1/(√(sD) + D/r₀), in time (with a = √D/r₀,
erfcx(x) = e^(x²) erfc x)

    c(r₀, t) = c* ∓ ∫₀ᵗ K(t − τ) J(τ) dτ,   K(s) = (1/√D)[(πs)^(−1/2) − a·erfcx(a√s)],

derived here, not taken from the literature. Checks:
a = 0 gives the planar kernel; a step to the diffusion limit gives J = c*D(1/√(πDt) + 1/r₀),
Compton, Laborda & Ward 2014 eq. 4.71 (p. 94, read on the rendered PDF); the potential-
step solution at constant k_f, k_b is closed (tests/test_oracle_ie.py). Each species has
its own a. The hemisphere has the sphere's flux density on half the area.

Discretisation: N uniform steps h, J piecewise linear in τ, the kernel integrated exactly on
each step (product integration, Huber-type weights `weights`; the sphere's smooth term by
Gauss–Legendre in √s, `sphere_weights`). Each step is one scalar equation in J_n: linear at
R_u = 0, a scalar Newton with R_u. The history is one NumPy dot per step and species (one
when planar), so the cost grows as N² (measured on a planar CV: 5 ms at N = 2000, 0.65 s at
N = 32 000). The current is reported as the core reports a sweep: the charge passed over
each output interval divided by its length (`surface._interval_average`; the charge of a
piecewise-linear J is exact; the test oracle builds its bins apart, `tests/oracle_ie.py`).
Convergence is second order in h for a start in equilibrium with E_start (the working
curve's). A start out of equilibrium gives J a √t cusp at t = 0 (J' ~ t^(−1/2); finite J(0)
under Butler–Volmer, the t^(−1/2) of J itself only in the Nernstian limit), which the
piecewise-linear J resolves poorly (measured on a planar CV started out of equilibrium:
1.5·10⁻⁴ of i_p in the first output bin at N = 2000), and its error stays in the convolution
history: the order is then 1.5 everywhere, even at t = T (ratios 2.83 per halving;
test_oracle_ie.py). Callers that need the first bin either refine N or leave the bin out,
and extrapolate with order 1.5; the tests say which.

Inputs:  Chemistry (E⁰, n, D_O, D_R, c_O*, c_R*, k⁰, α or λ, R_u), Electrode (planar area,
         or sphere/hemisphere radius),
         Waveform (CV or LSV), output times; or a dimensionless working-curve request.
Outputs: current (A) at the output times; n·ΔE_p (V) against log10 ψ.
"""

from __future__ import annotations

import math
from collections.abc import Callable

import numpy as np
import pandas as pd
from scipy.special import erfcx

from . import surface
from .params import Chemistry, Electrode, Waveform
from .rates import MarcusTable
from .surface import MARCUS_ETA_MARGIN, MARCUS_ETA_ROUND

FARADAY = surface.FARADAY
GAS_CONSTANT = surface.GAS_CONSTANT
T_K = 298.15  # the dimensionless working curves' reference T (deltaep rescales to a run's)
F_RT = FARADAY / (GAS_CONSTANT * T_K)  # 1/V, as solution.F_RT
MM2_TO_CM2 = 1e-2
M2_TO_CM2 = 1e4
UM_TO_CM = 1e-4
# Gauss–Legendre nodes per σ-panel (σ = √s) for the sphere's smooth kernel term: 12 hold
# it to ~10⁻¹⁵ relative once the panels are cut at σ = 2^k/a (`sphere_weights`).
SPHERE_GAUSS = 12
MM_TO_MOL_CM3 = 1e-6  # mM = mol m⁻³ = 10⁻⁶ mol cm⁻³
# Newton on one step behind R_u (`_newton`): relative step of the quadratic phase, residual
# relative to the size of the equation's terms (rounding is ~1e-16 of it), and the cap on
# iterations (3–6 per step measured from the previous step's J; a bracket search from a
# poor start adds ~log2 of the distance, bisection ~50).
NEWTON_RTOL = 1e-12
NEWTON_RES = 1e-13
NEWTON_MAX = 200
# Before a bracket exists, a Newton step is taken only if the previous one cut |g| tenfold;
# else the step doubles (a creeping Newton, |g| ÷ e per step at η = −400, spent the cap).
NEWTON_PROGRESS = 0.1
EPS = np.finfo(float).eps
# Cap on the Butler–Volmer exponents (|α n f η| > 700, |η| ≳ 36 V): k⁰e^700 ≈ 10³⁰⁴ k⁰ acts as
# an infinite rate at any concentration, and the cap keeps the step residual finite while
# Newton brackets far from the root behind R_u.
BV_EXP_CAP = 700.0


def weights(N: int, h: float) -> tuple[np.ndarray, np.ndarray]:
    """Product-integration weights (a_m, L_m), m = 0..N, already divided by √π.

    I_n = Σ_{j=1..n} a_{n−j} J_j + L_n J_0 for J piecewise linear on the uniform grid.
    On the step whose left end lies m·h before t_n, A = ∫(t_n − τ)^(−1/2) dτ and
    B = ∫(τ − t_left)(t_n − τ)^(−1/2) dτ; the left node takes A − B/h, the right B/h,
    so a_m = L(m) + R(m + 1) with L(0) = 0.
    """
    m = np.arange(N + 2, dtype=float)
    a = m * h
    b = np.maximum(m - 1, 0) * h
    A = 2 * (np.sqrt(a) - np.sqrt(b))
    B = a * A - (2 / 3) * (a**1.5 - b**1.5)
    left = np.where(m >= 1, A - B / h, 0.0)
    right = np.where(m >= 1, B / h, 0.0)
    am = left[: N + 1] + right[1 : N + 2]
    return am / math.sqrt(math.pi), left[: N + 1] / math.sqrt(math.pi)


def sphere_weights(N: int, h: float, a: float) -> tuple[np.ndarray, np.ndarray]:
    """Product-integration weights (c_m, Lc_m), m = 0..N, of g(s) = a·erfcx(a√s) (s⁻¹ᐟ²).

    g is the term the sphere subtracts from the planar kernel (module docstring): the
    weights are built as `weights`' (c_m = left(m) + right(m + 1), Lc_m = left(m)) on the
    same piecewise-linear J. On step m, s ∈ [(m−1)h, mh]; with s = σ², g(σ²)·2σ is analytic
    in σ (g alone has a √s term at 0) but turns over at σ ≈ 1/a, from 2aσ to 2/√π. A step
    that spans that turn on a scale ≪ its width (the first, once a√h ≫ 1) is cut at
    σ = 2^k/a, k ≥ −2 (one 12-point rule lost 10 % of the current-node
    weight at a√h = 100); every panel then spans σ_hi/σ_lo ≤ 2 or lies below 1/(4a), and
    SPHERE_GAUSS nodes per panel hold the weights to ~10⁻¹⁵ relative against adaptive
    quadrature over a√h = 10⁻³ … 10⁶ (tests/test_oracle_ie.py). Not divided by √π.
    """
    m = np.arange(1, N + 2, dtype=float)
    lo, hi = np.sqrt((m - 1) * h), np.sqrt(m * h)
    left_, right_ = _g_panel(lo, hi, m, h, a)
    # steps with a breakpoint inside: at most ~log2(a√(Nh)) + 3 of them, redone graded
    k_lo = -2
    k_hi = math.ceil(math.log2(max(a * hi[-1], 1.0))) if a > 0 else k_lo - 1
    marks = np.ldexp(1.0, np.arange(k_lo, k_hi + 1)) / a if k_hi >= k_lo else np.empty(0)
    for i in np.unique(np.searchsorted(hi, marks, side="left")):
        if i > N or not np.any((marks > lo[i]) & (marks < hi[i])):
            continue
        cuts = np.concatenate([[lo[i]], marks[(marks > lo[i]) & (marks < hi[i])], [hi[i]]])
        n_p = cuts.size - 1
        pl, pr = _g_panel(cuts[:-1], cuts[1:], np.full(n_p, m[i]), h, a)
        left_[i], right_[i] = pl.sum(), pr.sum()
    left_ = np.concatenate([[0.0], left_])
    right_ = np.concatenate([[0.0], right_])
    return left_[: N + 1] + right_[1 : N + 2], left_[: N + 1]


def _g_panel(lo, hi, m, h, a):
    """(left, right) shares of ∫g(s)·hat ds on σ-panels [lo, hi] of step m (Gauss–Legendre)."""
    x, w = np.polynomial.legendre.leggauss(SPHERE_GAUSS)
    lo, hi, m = lo[:, None], hi[:, None], m[:, None]
    sig = 0.5 * (hi - lo) * x + 0.5 * (hi + lo)
    s = sig**2
    base = a * erfcx(a * sig) * 2 * sig * (0.5 * (hi - lo)) * w  # g(s) ds at the nodes
    return np.sum(base * (s - (m - 1) * h) / h, axis=1), np.sum(base * (m * h - s) / h, axis=1)


def butler_volmer_law(alpha: float) -> Callable[[float], tuple[float, float, float, float]]:
    """e = n f η ↦ (k_f/k⁰, k_b/k⁰, d/de, d/de) of Butler–Volmer."""

    def law(e: float) -> tuple[float, float, float, float]:
        """Butler–Volmer factors and their e-derivatives (exponents capped at BV_EXP_CAP)."""
        uf, ub = -alpha * e, (1 - alpha) * e
        kf, kb = math.exp(min(uf, BV_EXP_CAP)), math.exp(min(ub, BV_EXP_CAP))
        dkf = -alpha * kf if uf < BV_EXP_CAP else 0.0
        dkb = (1 - alpha) * kb if ub < BV_EXP_CAP else 0.0
        return kf, kb, dkf, dkb

    return law


def marcus_law(table: MarcusTable) -> Callable[[float], tuple[float, float, float, float]]:
    """e = n f η ↦ (k_f/k⁰, k_b/k⁰, d/de, d/de) of the core's Marcus–Hush–Chidsey table."""

    def law(e: float) -> tuple[float, float, float, float]:
        """The table's factors at η = e (E⁰ = 0, n f = 1: e is already n f η)."""
        f_ox, f_red, d_ox, d_red = table.factors(e, 0.0, 1.0)
        return f_red, f_ox, d_red, d_ox

    return law


def flux(
    eta: np.ndarray,
    h: float,
    *,
    k0: float,
    alpha: float,
    c_ox: float,
    c_red: float,
    D_ox: float,
    D_red: float,
    gain: float = 0.0,
    r0: float | None = None,
    law: Callable[[float], tuple[float, float, float, float]] | None = None,
) -> np.ndarray:
    """J_n (mol cm⁻² s⁻¹, reduction positive) at t_n = n·h for the dimensionless n f η_n.

    eta: n·f·(E_n − E⁰) at the N + 1 nodes. gain: shift of n f η per unit J from R_u
    (n f · nFA·R_u; 0 without R_u). Concentrations in mol cm⁻³, D in cm² s⁻¹, k⁰ in cm s⁻¹.
    r0: sphere radius (cm), None for planar; law: rate factors (`butler_volmer_law`, the
    default with alpha, or `marcus_law`). J_0 is the flux on the bulk concentrations
    (nothing has diffused yet).
    """
    eta = np.asarray(eta, float)
    N = eta.size - 1
    a, L = weights(N, h)
    s_ox, s_red = 1 / math.sqrt(D_ox), 1 / math.sqrt(D_red)
    if r0 is None:
        (a_ox, L_ox), (a_red, L_red) = (a, L), (a, L)
    else:  # each species its own kernel: a = √D/r₀ in g
        c, cL = sphere_weights(N, h, math.sqrt(D_ox) / r0)
        a_ox, L_ox = a - c, L - cL
        c, cL = sphere_weights(N, h, math.sqrt(D_red) / r0)
        a_red, L_red = a - c, L - cL
    law = law or butler_volmer_law(alpha)
    J = np.zeros(N + 1)
    J[0] = _newton(law, eta[0], 0.0, c_ox, c_red, 0.0, 0.0, s_ox, s_red, gain, k0)
    r_ox, r_red = a_ox[::-1], a_red[::-1]  # history of step n is r[N − n + 1 : N] · J[1:n]
    a0_ox, a0_red = a_ox[0], a_red[0]
    for n in range(1, N + 1):
        H_ox = L_ox[n] * J[0] + (r_ox[N - n + 1 : N] @ J[1:n] if n > 1 else 0.0)
        H_red = H_ox if r0 is None else L_red[n] * J[0] + (r_red[N - n + 1 : N] @ J[1:n]
                                                          if n > 1 else 0.0)  # fmt: skip
        b_ox = c_ox - s_ox * H_ox
        b_red = c_red + s_red * H_red
        if gain == 0.0:
            kf, kb, _, _ = law(eta[n])
            num = _prod(k0, kf, b_ox) - _prod(k0, kb, b_red)
            den = 1 + _prod(a0_ox, k0, kf, s_ox) + _prod(a0_red, k0, kb, s_red)
            J[n] = _finite_step(num / den)
        else:
            J[n] = _newton(law, eta[n], J[n - 1], b_ox, b_red, a0_ox, a0_red, s_ox, s_red,
                           gain, k0)  # fmt: skip
    return J


def _prod(*xs: float) -> float:
    """Product kept near 1 on the way: a large partial meets the smallest factor left, a
    small one the largest (k⁰·k_f at the BV cap overflowed before a
    small concentration could reduce it)."""
    xs = sorted(xs, key=abs)
    p = 1.0
    while xs:
        p *= xs.pop(0) if abs(p) > 1.0 else xs.pop()
    return p


def _finite_step(J: float) -> float:
    """J of a linear (R_u = 0) step, or a clear error where the float cannot hold it."""
    if not math.isfinite(J):
        raise RuntimeError(f"integral equation: step flux {J} is not representable")
    return J


def _newton(law, eta, x, b_ox, b_red, a0_ox, a0_red, s_ox, s_red, gain, k0) -> float:
    """Root of J = k_f(η + gain·J)·c_O(J) − k_b(η + gain·J)·c_R(J) for one step, from x.

    c_O(J) = b_O − a_0 J/√D_O and c_R(J) = b_R + a_0 J/√D_R: the step's own share of the
    semi-integral (a_0 = 0 at t = 0; per species on a sphere). Without R_u (gain 0) the
    equation is linear and the first iterate is the root.

    Behind R_u, a safeguarded Newton (the plain one spent its 50
    iterations at t = 0 for Marcus behind 1 GΩ, jumping between the table's clamped
    branches, where the derivative is 0). The residual g(J) is positive as J → −∞ and
    negative as J → +∞ (gain ≥ 0: k_f grows and k_b falls as J falls, and −J dominates where
    the rates saturate), so a sign-changing bracket exists: it is grown by doubling from x
    until found (Newton steps only while each cuts |g| by NEWTON_PROGRESS), Newton
    steps that leave it or stall are replaced by bisection, Butler–Volmer exponents are
    capped (BV_EXP_CAP) so g stays finite, and a rate term that still overflows gives g its
    sign. Converged only on a finite residual: |g| ≤ NEWTON_RES of the size of its terms,
    or a Newton step ≤ NEWTON_RTOL·|J| with |g| ≤ √NEWTON_RES of it (the quadratic phase);
    or when the bracket has shrunk to rounding.
    """

    def resid(xx):
        """(g, dg/dJ, size of g's terms) at J = xx; dg NaN where it is not finite."""
        c_o, c_r = b_ox - s_ox * a0_ox * xx, b_red + s_red * a0_red * xx
        kf, kb, dkf, dkb = law(eta + gain * xx)
        t_f, t_b = _prod(k0, kf, c_o), _prod(k0, kb, c_r)
        g = t_f - t_b - xx
        if not math.isfinite(g):  # one rate term dominates: g takes its sign
            if math.isinf(t_f) and not math.isinf(t_b):
                g = math.copysign(math.inf, t_f)
            elif math.isinf(t_b) and not math.isinf(t_f):
                g = -math.copysign(math.inf, t_b)
            else:
                raise RuntimeError("integral equation: step residual is not finite")
        dg = (_prod(k0, dkf, c_o, gain) - _prod(k0, dkb, c_r, gain)
              - _prod(k0, a0_ox, kf, s_ox) - _prod(k0, a0_red, kb, s_red) - 1)  # fmt: skip
        return g, (dg if math.isfinite(dg) else math.nan), abs(t_f) + abs(t_b) + abs(xx)

    if gain == 0.0:
        g, dg, _ = resid(x)
        return _finite_step(x - g / dg)
    lo = hi = None  # J with g > 0 (root above) and with g < 0 (root below)
    step = None
    g_prev = math.inf
    for _ in range(NEWTON_MAX):
        g, dg, size = resid(x)
        finite = math.isfinite(g) and math.isfinite(size)
        if g == 0.0 or (finite and abs(g) <= NEWTON_RES * size):
            return x
        quadratic = step is not None and abs(step) <= NEWTON_RTOL * abs(x)
        if finite and quadratic and abs(g) <= NEWTON_RES**0.5 * size:
            return x
        if g > 0:
            lo = x if lo is None else max(lo, x)
        else:
            hi = x if hi is None else min(hi, x)
        if lo is not None and hi is not None and hi - lo <= 4 * EPS * max(abs(lo), abs(hi)):
            return 0.5 * (lo + hi)
        cand = x - g / dg if math.isfinite(g) and math.isfinite(dg) and dg != 0.0 else math.nan
        if lo is not None and hi is not None:
            if not (lo < cand < hi) or (step is not None and abs(cand - x) > 0.5 * abs(step)):
                cand = 0.5 * (lo + hi)  # out of the bracket, or not contracting: bisect
        else:  # no bracket yet: Newton toward the root while it cuts |g| tenfold, else doubling
            grow = 2 * abs(step) if step else max(abs(x), k0 * (abs(b_ox) + abs(b_red)), 1e-300)
            toward = cand > x if g > 0 else cand < x
            if not (math.isfinite(cand) and toward and abs(g) <= NEWTON_PROGRESS * g_prev):
                cand = x + grow if g > 0 else x - grow
        g_prev = abs(g)
        step, x = cand - x, cand
    raise RuntimeError("integral equation: Newton behind R_u did not converge")


def _potential(wave: Waveform, t: np.ndarray) -> np.ndarray:
    """E(t) (V) of a CV or LSV programme at times t."""
    E = np.empty_like(t)
    segs = surface._segments(wave)
    for k, (t0, t1, e0, slope) in enumerate(segs):
        m = (t >= t0) & ((t <= t1) if k < len(segs) - 1 else True)
        E[m] = e0 + slope * (t[m] - t0)
    return E


def _check(chem: Chemistry, electrode: Electrode, wave: Waveform) -> None:
    """Refuse what the integral equation does not model, rather than answer wrongly."""
    chem.validate()
    if chem.kinetics not in ("butler_volmer", "marcus") or chem.mechanism != "E":
        raise ValueError("the integral equation models a Butler–Volmer or Marcus E couple only")
    if electrode.geometry not in ("planar", "sphere", "hemisphere"):
        raise ValueError("the integral equation models planar and spherical diffusion only")
    if wave.technique not in ("CV", "LSV"):
        raise ValueError("the integral equation runs CV or LSV only")


def _marcus_table(chem: Chemistry, wave: Waveform) -> MarcusTable:
    """The table the core builds for this run (solution._marcus_eta_max's half-range)."""
    f_rt = FARADAY / (GAS_CONSTANT * chem.T_K)  # at the couple's temperature, as the core
    reach = f_rt * max(abs(e - chem.E0) for e in wave.cycle_path())
    eta = MARCUS_ETA_ROUND * math.ceil((reach + MARCUS_ETA_MARGIN) / MARCUS_ETA_ROUND)
    eta += MARCUS_ETA_ROUND if chem.Ru_ohm > 0 else 0.0
    return MarcusTable(chem.lambda_eV * f_rt, eta)


def node_flux(
    chem: Chemistry, electrode: Electrode, wave: Waveform, n_steps: int = 2000
) -> tuple[np.ndarray, np.ndarray, float]:
    """(node times t (s), flux J at them (mol cm⁻² s⁻¹, reduction positive), area (cm²)) on
    n_steps uniform steps of the programme; `current` and the test oracle observe it.

    Planar, sphere or hemisphere (the hemisphere is the sphere's flux density on half the
    area); Butler–Volmer or Marcus (the core's table), optionally behind R_u.
    """
    _check(chem, electrode, wave)
    f = chem.n * FARADAY / (GAS_CONSTANT * chem.T_K)  # the couple's T, not the curves'
    planar = electrode.geometry == "planar"
    area = electrode.area_mm2 * MM2_TO_CM2 if planar else electrode.area_m2 * M2_TO_CM2
    r0 = None if planar else electrode.radius_um * UM_TO_CM
    law = marcus_law(_marcus_table(chem, wave)) if chem.kinetics == "marcus" else None
    T = surface.duration(wave)
    t = np.linspace(0.0, T, n_steps + 1)
    gain = f * chem.n * FARADAY * area * chem.Ru_ohm
    J = flux(f * (_potential(wave, t) - chem.E0), T / n_steps, k0=chem.k0_cm_s,
             alpha=chem.alpha, c_ox=chem.c_ox_mM * MM_TO_MOL_CM3,
             c_red=chem.c_red_mM * MM_TO_MOL_CM3, D_ox=chem.D_ox_cm2_s,
             D_red=chem.D_red_cm2_s, gain=gain, r0=r0, law=law)  # fmt: skip
    return t, J, area


def current(
    chem: Chemistry,
    electrode: Electrode,
    wave: Waveform,
    t_out: np.ndarray,
    n_steps: int = 2000,
    average: bool = True,
) -> np.ndarray:
    """Current (A, anodic positive) at t_out on n_steps uniform steps of the programme.

    The flux of `node_flux` (geometry, kinetics, R_u as it states).
    average=True: charge per output interval / interval (the core's sweep observation);
    False: the flux sampled at t_out (linear between nodes).
    """
    t, J, area = node_flux(chem, electrode, wave, n_steps)
    h = t[1] - t[0]
    t_out = np.asarray(t_out, float)
    if average:
        out = surface._interval_average(t_out, charge_of(J, h), wave)
        if out is not None:
            return -chem.n * FARADAY * area * out
    return -chem.n * FARADAY * area * np.interp(t_out, t, J)


def charge_of(J: np.ndarray, h: float):
    """q(t) = ∫₀ᵗ J dτ (mol cm⁻²) of the piecewise-linear J, exact (quadratic per step)."""
    N = J.size - 1
    q = np.concatenate([[0.0], np.cumsum(0.5 * h * (J[1:] + J[:-1]))])

    def q_at(tq):
        tq = np.asarray(tq, float)
        k = np.clip((tq / h).astype(int), 0, N - 1)
        tau = tq - k * h
        return q[k] + J[k] * tau + (J[k + 1] - J[k]) * tau**2 / (2 * h)

    return q_at


# ---------------------------------------------------------------- ΔE_p working curve
# Steps per working-curve run: one per CURVE_STEP_V of n·E travel, never fewer than
# CURVE_MIN_STEPS. Nicholson's window (0.31 V each way) then takes 2 480 steps; N = 2000 was
# found within 0.015 mV of Soft Potato and N = 1000 losing a peak near ψ = 20.
CURVE_STEP_V = 0.25e-3
CURVE_MIN_STEPS = 2000
# Fixed scales of the dimensionless runs (as deltaep's): only ψ matters.
_D_CM2_S = 1.0e-5
_V_S = 1.0
_AREA_MM2 = 1.0


def start_equilibrium(n_start: float, f: float) -> tuple[float, float]:
    """(c_O*, c_R*) of the working curve (mM, the larger 1): in Nernstian equilibrium with
    n_start, as Nicholson 1965 assumes (p. 1352: "System I is assumed to be initially in
    equilibrium"; E_i "the initial equilibrium potential"): c_O*/c_R* = exp(f·n_start).

    Which species is major follows from the sign of n_start alone, not from the sweep
    direction: a start on the far side of E_1/2 (e.g. reducing from n_start = −0.05 V) is
    R-rich, and is equilibrated as such (before, the
    species were swapped there, a start in equilibrium with neither E_start nor O only)."""
    e = f * n_start  # ln(c_O*/c_R*); the exponent is never positive, so no overflow
    return (1.0, math.exp(-e)) if e >= 0 else (math.exp(e), 1.0)


def working_curve(
    alpha: float,
    n_start: float,
    n_vertex: float,
    n_vertex2: float | None,
    psi_log10: np.ndarray,
    t_out: np.ndarray | None = None,
    equilibrium: bool = True,
) -> pd.DataFrame:
    """n·ΔE_p (V) against log10 ψ for a Butler–Volmer E couple, D_O = D_R, at T_K.

    n_start, n_vertex (n_vertex2): n·(E − E_1/2) of the window, V. The current is read on
    t_out (default: 1.x's default CV grid, solution.legacy_time_grid) with series'
    Nicholson baseline, as the simulated curve it replaces. equilibrium=True starts the
    bulk in Nernstian equilibrium with n_start (`start_equilibrium`), so there is no start
    transient: with the minor species absent the first bin's unresolved spike hides
    the forward peak at ψ ≥ 50 (measured: the two highest grid ψ lost). The equilibrium
    start moves ΔE_p by ≤ 0.021 mV at Nicholson's window (largest at the irreversible end).
    """
    from . import series, solution

    f = FARADAY / (GAS_CONSTANT * T_K)
    scale = math.sqrt(math.pi * _D_CM2_S * f * _V_S)  # k⁰ (cm/s) per unit ψ
    el = Electrode(area_mm2=_AREA_MM2)
    wave = Waveform(E_start=n_start, E_vertex=n_vertex, E_vertex2=n_vertex2, scan_rate_V_s=_V_S)
    if t_out is None:
        t_out = solution.legacy_time_grid(wave)
    travel = surface.duration(wave) * _V_S
    n_steps = max(CURVE_MIN_STEPS, math.ceil(travel / CURVE_STEP_V))
    E = _potential(wave, np.asarray(t_out, float))
    c_ox, c_red = start_equilibrium(n_start, f) if equilibrium else (
        (0.0, 1.0) if n_vertex > n_start else (1.0, 0.0))  # fmt: skip
    rows = []
    for lp in psi_log10:
        chem = Chemistry(E0=0.0, D_ox_cm2_s=_D_CM2_S, D_red_cm2_s=_D_CM2_S,
                         c_ox_mM=c_ox, c_red_mM=c_red,
                         kinetics="butler_volmer", k0_cm_s=10**lp * scale,
                         alpha=alpha)  # fmt: skip
        i = current(chem, el, wave, t_out, n_steps)
        p = series.peaks(t_out, E, i, wave, "nicholson")
        rows.append({"log10_param": float(lp), "n_dEp_V": p["dEp_V"]})
    return pd.DataFrame(rows)
