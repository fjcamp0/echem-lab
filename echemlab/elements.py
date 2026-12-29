"""
elements.py — series elements and R_u laws on the core's Kirchhoff row (echem-lab 2.0).

A series element sits between E_eff and the solution side of the double layer: it adds a
current to the Kirchhoff row and states of its own, and it is not a BoundaryBlock (the
frozen block interface stays as it is). The protocol here is unfrozen. R_u(z, E_eff) and
R_p are not series elements: R_u is the row's coefficient (the laws below) and R_p a
conductance of the core call.

The one element built so far is the constant phase element as an R–C ladder (moved
here from surface.py, which re-exports `CPELadder` and `cpe_ladder` so they stay importable
from there): n_b series R–C branches (conductance w_k, capacitance C_k = w_k/λ_k) in
parallel with a lumped capacitor C_∞, which takes C_dl's place on the row. On the core the
branch states are the capacitor potentials, shifted like the row's ξ = E_eff − E0(leg):
v_k = V_k − E0(leg). Then

    dv_k/dt = λ_k·(ξ − v_k),        i_k = w_k·(ξ − v_k),
    C_∞·dξ/dt = (E − E_eff)/R_u − i_F − Σ_k i_k,

so no row reads dE_eff/dt, unlike the branch currents of surface.py's paths,
di_b/dt = w·dE_eff/dt − λ·i_b, the same physics.

R_u laws: R_u(θ, E_eff) is the row's own coefficient, not a series element.
`ConstantResistance`, `MixingResistance` (R_red·(1 − θ) + R_ox·θ, θ a block content by
name) and `SigmoidResistance` (R_red → R_ox across E_s in E_eff) give R and its
derivatives; a law that reads E_eff also gives the analytic tiers and the sample points of
the C = 0 root's uniqueness check.

Inputs:  Q (F s^(α−1)), α, the run's length and its shortest resolved interval (s); the
         laws' R_red, R_ox (Ω), E_s (V), w (V) and content key.
Outputs: CPELadder (w, λ, C_∞, scale) and CPELadderElement (the protocol for
         solution.simulate's `series`); the laws (solution.simulate's `resistance`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Protocol

import numpy as np

# ------------------------------------------------ CPE behind R_u: an R–C ladder
# From the Stieltjes form
#     Q·s^α = Q·(sin πα/π)·∫₀^∞ λ^(α−1)·s/(s + λ) dλ
# a constant phase element is a continuum of series R–C branches, each of admittance
# w·s/(s + λ) (conductance w, capacitance w/λ), so its branch current obeys
# di_b/dt = w·dE_eff/dt − λ·i_b. Trapezoid in ln λ over [λ_min, λ_max] at
# CPE_NODES_PER_DECADE; the upper tail is lumped into the capacitor
# C_∞ = Q(sin πα/π)·λ_max^(α−1)/(1 − α), which also keeps E_eff an ODE state as C_dl does.
# No lower-tail conductance G₀: it would be a DC leak a true CPE does not have;
# λ_min ≤ 1e-6/T_history instead (the missing slow branches cost
# ≤ 6e-4 of the CPE current at α = 0.5, less above), and λ_max ≥ 100/Δt, Δt the shortest
# time resolved. Measured: ramp within 5.7e-4 of t^(1−α)/Γ(2 − α) over 1 ms–100 s.
CPE_NODES_PER_DECADE = 4
CPE_HISTORY_FACTOR = 1e-6  # λ_min = this / T_history
CPE_RESOLUTION_FACTOR = 100.0  # λ_max = this / Δt
# Absolute tolerance of a branch on the core, as a fraction of the CPE's current scale
# (ladder.scale·|v|) carried by that branch: atol_k = BRANCH_ATOL·i_CPE/w_k (V). The level of
# surface.py's paths (surface.OHMIC_ATOL); 1e-11 moved the layer results by < 3e-7 of i_p for
# +13 % RHS.
BRANCH_ATOL = 1e-9
# On a staircase or a step each jump restarts the integrator, which then crosses
# every decade of the ladder: at BRANCH_ATOL the branches steered the steps and a staircase
# CV behind 200 Ω cost 2.15× (3.2× sampled in a 2 ms window) the C_∞ run's RHS. ×100 cut it
# to 1.16× and moved the data by 2e-9 of i_max: the branch currents
# are still good to 1e-7 of the CPE's scale, far below the
# 1e-5 of i_p the validation tolerances ask for
PROGRAMME_BRANCH_ATOL_FACTOR = 100.0


@dataclass(frozen=True)
class CPELadder:
    """A CPE as R–C branches plus a lumped capacitor: w (S), λ (s⁻¹), C_∞ (F), and `scale`,
    the ramp current per unit sweep rate after the whole history (F), for tolerances."""

    w: np.ndarray
    lam: np.ndarray
    c_inf: float
    scale: float = 0.0

    @property
    def n(self) -> int:
        """Number of R–C branches."""
        return len(self.lam)

    def scaled(self, k: float) -> CPELadder:
        """The same ladder with every admittance divided by k (k = FAΓ: per-FΓ units)."""
        return CPELadder(self.w / k, self.lam, self.c_inf / k, self.scale / k)

    def rhs(self, dee: float, ib: np.ndarray) -> np.ndarray:
        """di_b/dt = w·dE_eff/dt − λ·i_b (the branch-current form of surface.py's paths)."""
        return self.w * dee - self.lam * ib


def cpe_ladder(Q: float, alpha: float, t_history: float, dt: float) -> CPELadder:
    """R–C ladder of a CPE (Q in F s^(α−1), 0.5 ≤ α < 1) for a run of length t_history
    resolved down to dt (s). α = 1 is a plain capacitor C = Q and takes no ladder."""
    if not (0.5 <= alpha < 1.0):
        raise ValueError("a CPE ladder needs 0.5 ≤ α < 1 (α = 1 is the capacitor C = Q)")
    if not (math.isfinite(Q) and Q >= 0 and t_history > 0 and dt > 0):
        raise ValueError("a CPE ladder needs Q ≥ 0 and positive times")
    lo = math.log(CPE_HISTORY_FACTOR / t_history)
    hi = math.log(CPE_RESOLUTION_FACTOR / dt)
    n = max(int(math.ceil((hi - lo) / math.log(10.0) * CPE_NODES_PER_DECADE)) + 1, 2)
    ln_lam = np.linspace(lo, hi, n)
    lam = np.exp(ln_lam)
    k = Q * math.sin(math.pi * alpha) / math.pi
    trap = np.full(n, ln_lam[1] - ln_lam[0])
    trap[[0, -1]] *= 0.5
    w = k * lam**alpha * trap  # ∫ λ^(α−1)·s/(s+λ) dλ = ∫ λ^α·s/(s+λ) d ln λ
    c_inf = k * lam[-1] ** (alpha - 1.0) / (1.0 - alpha)
    # The trapezoid's Euler–Maclaurin end term at the top node: in ln λ the admittance
    # k·λ^α·s/(s + λ) is not small there, so the trapezoid misses h²/12·|g'(top)| =
    # C_∞·h²·(1 − α)²/12 of it (h the node spacing). The correction applies to programmes and
    # sweeps alike.
    h = ln_lam[1] - ln_lam[0]
    c_inf *= 1.0 + h * h * (1.0 - alpha) ** 2 / 12.0
    # a ramp from rest gives Q·v·t^(1−α)/Γ(2−α) (Allagui, Freeborn, Elwakil, Maundy,
    # Sci. Rep. 6 (2016) 38568, eq. 22): per v, at t = T
    scale = Q * t_history ** (1.0 - alpha) / math.gamma(2.0 - alpha)
    return CPELadder(w, lam, c_inf, scale)


# ------------------------------------------------ the series-element protocol (unfrozen)
class SeriesElement(Protocol):
    """A series element on the Kirchhoff row (solution.simulate's `series`).

    Its `size` states d follow the block states in the state vector. Potentials are
    shifted like the row's ξ = E_eff − E0(leg): the core adds the same constant to ξ and
    to every state at a leg's start, so an element's states must be potentials (V)
    measured like ξ. The element reads ξ − state differences only, never dE_eff/dt.
    """

    size: int

    def capacitance(self) -> float:
        """The capacitance in C_dl's place on the row (F, > 0: the ODE form)."""
        ...

    def initial(self, xi0: float) -> np.ndarray:
        """States at rest, with ξ(0) = xi0 (V)."""
        ...

    def atol(self, rate: float) -> np.ndarray:
        """Absolute tolerances of the states (V) at a sweep rate `rate` (V/s)."""
        ...

    def scale(self, rate: float) -> float:
        """The element's current scale (A) at a sweep rate `rate` (V/s): behind R_u the
        core needs one, from the solution, a block or this."""
        ...

    def rates(self, xi: float, v: np.ndarray) -> tuple[np.ndarray, float]:
        """(dv/dt, i): the states' rates and the element's current (A, from E_eff into
        the solution side, anodic > 0)."""
        ...

    def current(self, xi: np.ndarray, v: np.ndarray) -> np.ndarray:
        """The element's current (A) at n times, ξ (n,) and states v (size, n): the
        reported current reads it from the states."""
        ...

    def jacobian(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(∂(dv/dt)/∂ξ, diagonal ∂(dv/dt)/∂v, ∂i/∂v); ∂i/∂ξ = −Σ ∂i/∂v (the current
        reads ξ − v only). Constant for a linear element."""
        ...

    def charge(self, V: np.ndarray, E_start: float) -> np.ndarray:
        """Charge stored in the element since rest at E_start (C), from the unshifted
        states V (V, shape (size, n)) at n times."""
        ...


@dataclass(frozen=True)
class CPELadderElement:
    """The CPE ladder as a series element: branch states v_k = V_k − E0(leg) (V).

    `atol_factor` multiplies BRANCH_ATOL: 1 on sweeps, PROGRAMME_BRANCH_ATOL_FACTOR
    on staircases and steps, where every jump restarts the integrator through the
    ladder's decades and the sweep's tolerance cost ×2.2–3.2 the C_∞ run's RHS."""

    ladder: CPELadder
    atol_factor: float = 1.0

    @property
    def size(self) -> int:
        """Number of branches."""
        return self.ladder.n

    def capacitance(self) -> float:
        """C_∞, the lumped upper tail (F)."""
        return float(self.ladder.c_inf)

    def initial(self, xi0: float) -> np.ndarray:
        """At rest every capacitor sits at E_start: v_k = ξ(0)."""
        return np.full(self.size, float(xi0))

    def atol(self, rate: float) -> np.ndarray:
        """BRANCH_ATOL of the CPE's current scale at `rate`, per branch conductance: the
        branch current w_k·(ξ − v_k) is then good to that fraction."""
        return self.atol_factor * BRANCH_ATOL * self.scale(rate) / self.ladder.w

    def scale(self, rate: float) -> float:
        """The ramp current after the whole history, ladder.scale·|rate| (A)."""
        return float(self.ladder.scale * abs(rate))

    def rates(self, xi: float, v: np.ndarray) -> tuple[np.ndarray, float]:
        """dv_k/dt = λ_k·(ξ − v_k) and i = Σ w_k·(ξ − v_k)."""
        d = xi - v
        return self.ladder.lam * d, float(self.ladder.w @ d)

    def jacobian(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(λ, −λ, −w)."""
        lad = self.ladder
        return lad.lam, -lad.lam, -lad.w

    def current(self, xi: np.ndarray, v: np.ndarray) -> np.ndarray:
        """Σ w_k·(ξ − v_k) at n times (ξ (n,), v (size, n)): the rate form, read from the
        states (20–50× better than C_k·dV_k/dt by dense difference)."""
        return self.ladder.w @ (np.asarray(xi)[None, :] - v)

    def charge(self, V: np.ndarray, E_start: float) -> np.ndarray:
        """Σ C_k·(V_k − E_start), C_k = w_k/λ_k (V unshifted, shape (size, n))."""
        return (self.ladder.w / self.ladder.lam) @ (np.asarray(V) - E_start)


# ------------------------------------------------ R_u laws on the Kirchhoff row
# R_u is the row's own coefficient, not a
# series element: the core reads R(θ, E_eff) and its two derivatives at every evaluation,
# θ a block's content by name (`reads`), E_eff absolute. A law that reads E_eff can make the
# Kirchhoff residual h(x) = (E − x)/R(x) − i(x) non-monotone; the C = 0 root then checks
# uniqueness over its bracket: first `proves_unique`'s analytic tiers,
# which evaluate no current, and only when they fail h on `sample_points`.
# The suspect grid: points of the bracket where 1 + (E − x)·R'(x)/R(x) ≤ 0 may hold are
# found on SUSPECT_GRID points of the law alone (no current); h is then sampled there at
# SAMPLE_STEP_W·w. Sampling the suspect sub-interval, not the whole bracket, made the check
# ×1.10 of a thick-film run instead of ×12.5. Two roots closer than the step
# (a fold) can go unseen (known limitation).
SUSPECT_GRID = 257
SAMPLE_STEP_W = 0.125
# The grid flags 1 + (E − x)·R'/R ≤ this, a margin over the exact condition (≤ 0): h' > 0
# needs it ≤ 0, but where it dips below 0 only between grid points h is nearly flat over
# a wider stretch, and that stretch is what must be sampled.
SUSPECT_MARGIN = 0.5


class SeriesResistance(Protocol):
    """An R_u law on the Kirchhoff row (solution.simulate's `resistance`).

    `reads` names the block content θ the law reads ("S1", "mean.S1"), or None; `r_min`
    and `r_max` bound R over every θ and E_eff (r_min > 0 keeps (E − E_eff)/R finite; r_max sets the
    root's bracket); `reads_e_eff` marks a law whose R depends on E_eff, which the
    root form checks for several roots.
    """

    reads: str | None
    r_min: float
    r_max: float
    reads_e_eff: bool

    def resistance(self, theta: float, x: float) -> tuple[float, float, float]:
        """(R, ∂R/∂θ, ∂R/∂E_eff) at θ and E_eff = x (Ω, Ω, Ω/V)."""
        ...

    def proves_unique(self, E: float, lo: float, hi: float, i_E: float) -> str | None:
        """The analytic tier that proves h strictly decreasing on [lo, hi] (the root's
        bracket, on one side of E), i_E the current at E (A); None if none does."""
        ...

    def sample_points(self, E: float, lo: float, hi: float) -> np.ndarray:
        """Sorted points of [lo, hi], its ends included, at which counting the sign changes
        of h counts its roots (h strictly decreasing between the points left out)."""
        ...


def _positive(name: str, value: float) -> float:
    """value as a float, refused unless finite and > 0 (a resistance must be positive)."""
    value = float(value)
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"{name} must be finite and > 0, got {value!r}")
    return value


@dataclass(frozen=True)
class ConstantResistance:
    """R_u constant (spec.Ru_ohm's law): the core takes it on its constant path."""

    R: float
    reads = None
    reads_e_eff = False

    def __post_init__(self):
        """R > 0, finite."""
        object.__setattr__(self, "R", _positive("R_u", self.R))

    @property
    def r_min(self) -> float:
        """R."""
        return self.R

    @property
    def r_max(self) -> float:
        """R."""
        return self.R

    def resistance(self, theta: float, x: float) -> tuple[float, float, float]:
        """(R, 0, 0)."""
        return self.R, 0.0, 0.0

    def proves_unique(self, E: float, lo: float, hi: float, i_E: float) -> str | None:
        """Always: h is strictly decreasing."""
        return "const"

    def sample_points(self, E: float, lo: float, hi: float) -> np.ndarray:
        """The ends."""
        return np.array([lo, hi])


@dataclass(frozen=True)
class MixingResistance:
    """The two-state mixing R_u(θ) = R_red·(1 − θ) + R_ox·θ, θ a block's content `reads`
    (the oxidised fraction, "S1" of a one-couple layer). θ is clipped to [0, 1], so a Newton
    iterate a hair outside cannot make R ≤ 0; ∂R/∂θ = 0 outside. R does not read E_eff, so
    h stays strictly decreasing and needs no uniqueness check."""

    R_red: float
    R_ox: float
    reads: str = "S1"
    reads_e_eff = False

    def __post_init__(self):
        """R_red, R_ox > 0, finite; `reads` a name."""
        object.__setattr__(self, "R_red", _positive("R_red", self.R_red))
        object.__setattr__(self, "R_ox", _positive("R_ox", self.R_ox))
        if not (isinstance(self.reads, str) and self.reads):
            raise ValueError("a mixing R_u law reads a block content by name, e.g. 'S1'")

    @property
    def r_min(self) -> float:
        """min(R_red, R_ox)."""
        return min(self.R_red, self.R_ox)

    @property
    def r_max(self) -> float:
        """max(R_red, R_ox)."""
        return max(self.R_red, self.R_ox)

    def resistance(self, theta: float, x: float) -> tuple[float, float, float]:
        """(R(θ), R_ox − R_red inside [0, 1] else 0, 0)."""
        # R_red·(1 − θ) + R_ox·θ, not R_red + ΔR·θ: the latter cancels to 0 at θ = 1 when
        # R_red ≫ R_ox (1e16 → 1 Ω read 0)
        if self.R_red == self.R_ox:  # exactly the constant R (the convex form rounds)
            return self.R_red, 0.0, 0.0
        if 0.0 <= theta <= 1.0:
            return self.R_red * (1.0 - theta) + self.R_ox * theta, self.R_ox - self.R_red, 0.0
        th = 1.0 if theta > 1.0 else 0.0  # NaN falls here too and reads R_red
        return self.R_red * (1.0 - th) + self.R_ox * th, 0.0, 0.0

    def proves_unique(self, E: float, lo: float, hi: float, i_E: float) -> str | None:
        """Always: R does not read E_eff."""
        return "const"

    def sample_points(self, E: float, lo: float, hi: float) -> np.ndarray:
        """The ends."""
        return np.array([lo, hi])


@dataclass(frozen=True)
class SigmoidResistance:
    """The sigmoid in E_eff, R = R_red + (R_ox − R_red)·σ((E_eff − E_s)/w), σ the
    logistic: R_red below E_s, R_ox above (the film's resistance follows the interface
    potential). Reads no block content."""

    R_red: float
    R_ox: float
    E_s: float
    w: float
    reads = None
    reads_e_eff = True

    def __post_init__(self):
        """R_red, R_ox, w > 0 and E_s finite."""
        object.__setattr__(self, "R_red", _positive("R_red", self.R_red))
        object.__setattr__(self, "R_ox", _positive("R_ox", self.R_ox))
        object.__setattr__(self, "w", _positive("the sigmoid's width w", self.w))
        if not math.isfinite(float(self.E_s)):
            raise ValueError(f"E_s must be finite, got {self.E_s!r}")
        object.__setattr__(self, "E_s", float(self.E_s))

    @property
    def r_min(self) -> float:
        """min(R_red, R_ox)."""
        return min(self.R_red, self.R_ox)

    @property
    def r_max(self) -> float:
        """max(R_red, R_ox)."""
        return max(self.R_red, self.R_ox)

    def _sigma(self, x):
        """(σ, σ·(1 − σ)) at (x − E_s)/w, without overflow (scalar or array)."""
        s, _, ds = self._parts(x)
        return s, ds

    def _parts(self, x):
        """(σ, 1 − σ, σ·(1 − σ)) at (x − E_s)/w, each without cancellation."""
        u = (np.asarray(x, float) - self.E_s) / self.w
        e = np.exp(-np.abs(u))  # ≤ 1
        s = np.where(u >= 0, 1.0 / (1.0 + e), e / (1.0 + e))
        c = np.where(u >= 0, e / (1.0 + e), 1.0 / (1.0 + e))
        return s, c, e / (1.0 + e) ** 2

    def _r(self, x):
        """R = R_red·(1 − σ) + R_ox·σ and R' (scalar or array). Not R_red + ΔR·σ, which
        cancels to 0 above E_s when R_red ≫ R_ox."""
        s, c, ds = self._parts(x)
        return self.R_red * c + self.R_ox * s, (self.R_ox - self.R_red) * ds / self.w

    def resistance(self, theta: float, x: float) -> tuple[float, float, float]:
        """(R(x), 0, (R_ox − R_red)·σ'/w)."""
        r, dr = self._r(x)
        return float(r), 0.0, float(dr)

    def proves_unique(self, E: float, lo: float, hi: float, i_E: float) -> str | None:
        """The analytic tiers of the uniqueness check, none of which evaluates the current.
        With i' ≥ 0 dropped, h' < 0 on [lo, hi] if 1 + (E − x)·R'(x)/R(x) > 0 there; E − x
        has the sign of i_E on the bracket and |E − x| ≤ hi − lo."""
        dr = self.R_ox - self.R_red
        if dr == 0.0 or i_E == 0.0:
            return "const"
        if math.copysign(1.0, i_E) * dr > 0:  # (E − x)·R' ≥ 0 over the whole bracket
            return "sign"
        span = hi - lo
        if span * abs(dr) / (4.0 * self.w * self.r_min) < 1.0:  # |σ'| ≤ 1/4
            return "global"
        # sup |R'| on [lo, hi] where σ' peaks (at E_s, clamped), over inf R at an end (R
        # monotone)
        xc = min(max(self.E_s, lo), hi)
        d_max = abs(self.resistance(0.0, xc)[2])
        r_inf = min(self.resistance(0.0, lo)[0], self.resistance(0.0, hi)[0])
        if span * d_max / r_inf < 1.0:
            return "bracket"
        return None

    def sample_points(self, E: float, lo: float, hi: float) -> np.ndarray:
        """The ends, plus the suspect sub-interval (where 1 + (E − x)·R'/R ≤ 0, found on
        SUSPECT_GRID points of the law alone, widened one grid step each side) at
        SAMPLE_STEP_W·w: outside it h is strictly decreasing.

        The grid spans only the window around E_s where that can hold: with
        σ(1 − σ) ≤ e^(−|u|), u = (x − E_s)/w, and |E − x| ≤ hi − lo, it needs
        |u| ≤ ln(span·|ΔR|/(w·R_min·(1 − SUSPECT_MARGIN))). A grid over the whole bracket
        missed it: a bracket
        of 10 V put 39 mV between points, wider than the sigmoid (w 5 mV)."""
        dr = self.R_ox - self.R_red
        # flagged points need |E − x|·|R'|/R ≥ 1 − SUSPECT_MARGIN, so c·e^(−|u|) ≥ that
        c = (hi - lo) * abs(dr) / (self.w * self.r_min) / (1.0 - SUSPECT_MARGIN)
        if not c > 1.0:  # then nothing is flagged
            return np.array([lo, hi])
        reach = self.w * math.log(c)
        a0, b0 = max(lo, self.E_s - reach), min(hi, self.E_s + reach)
        if not a0 < b0:
            return np.array([lo, hi])
        # at least SUSPECT_GRID points, and no wider apart than the sampling step; flagged
        # where 1 + (E − x)·R'/R ≤ SUSPECT_MARGIN, not only ≤ 0: a set where it barely
        # dips below 0 can fall between grid points while h, nearly flat around it, has
        # roots further apart than the step
        n_grid = max(SUSPECT_GRID, int(math.ceil((b0 - a0) / (SAMPLE_STEP_W * self.w))) + 1)
        x = np.linspace(a0, b0, n_grid)
        r, r_x = self._r(x)
        bad = np.flatnonzero(1.0 + (E - x) * r_x / r <= SUSPECT_MARGIN)
        if not bad.size:
            return np.array([lo, hi])
        a, b = x[max(bad[0] - 1, 0)], x[min(bad[-1] + 1, n_grid - 1)]
        n = max(2, int(math.ceil((b - a) / (SAMPLE_STEP_W * self.w))) + 1)
        return np.unique(np.concatenate([[lo], np.linspace(a, b, n), [hi]]))


# ------------------------------------- the cell's R_u law and R_p as saved
# They live beside the model, as the CPE does (fit.yaml `capacitance:`), never inside
# SurfaceModel / MixedModel / MechanismSpec. A law and R_p are properties of the cell (the
# film's contact, the leak), not of the chemistry, and every simulate takes them as arguments;
# fit.yaml / a session carry them as one optional top-level `resistance:` block (config.py),
# a fit as its keys below.
# A constant R_u stays model.Ru_ohm (an existing field, unchanged); a law needs it 0.
RU_LAWS = ("mixing", "sigmoid")
# Fit keys of the record: (field, log-scaled, lower, upper). R as model.Ru_ohm's table
# (mechanism.BOUNDS: 1 mΩ–1 MΩ); E_s as an E0; w from 0.1 mV to 1 V; R_p from 1 Ω (a short)
# to 1 TΩ (no leak at all at µA).
CELL_KEYS = {
    "Ru.R_red": ("R_red_ohm", True, 1e-3, 1e6),
    "Ru.R_ox": ("R_ox_ohm", True, 1e-3, 1e6),
    "Ru.E_s": ("E_s_V", False, -3.0, 3.0),
    "Ru.w": ("w_V", True, 1e-4, 1.0),
    "R_p": ("R_p_ohm", True, 1.0, 1e12),
}
# The keys each law has (R_p is every record's when R_p is finite)
LAW_KEYS = {
    None: (),
    "mixing": ("Ru.R_red", "Ru.R_ox"),
    "sigmoid": ("Ru.R_red", "Ru.R_ox", "Ru.E_s", "Ru.w"),
}


@dataclass(frozen=True, eq=False)
class CellResistance:
    """An R_u law and a parallel R_p of the cell, as fit.yaml and the fit hold them:
    `law` None (no law: the model's constant Ru_ohm), "mixing" (MixingResistance: R_red_ohm,
    R_ox_ohm, `reads`) or "sigmoid" (SigmoidResistance: R_red_ohm, R_ox_ohm, E_s_V, w_V);
    R_p_ohm inf = no R_p."""

    law: str | None = None
    R_red_ohm: float = math.nan
    R_ox_ohm: float = math.nan
    reads: str = "S1"
    E_s_V: float = math.nan
    w_V: float = math.nan
    R_p_ohm: float = math.inf

    def _key(self) -> tuple:
        """The fields with NaN (an unset value) as None, so that equal records compare
        equal: the generated __eq__ would call two unset fields different (NaN != NaN)."""
        return tuple(
            None if isinstance(v, float) and math.isnan(v) else v
            for v in (self.law, self.R_red_ohm, self.R_ox_ohm, self.reads, self.E_s_V,
                      self.w_V, self.R_p_ohm)
        )  # fmt: skip

    def __eq__(self, other) -> bool:
        """Field-wise equality with unset (NaN) fields equal."""
        if not isinstance(other, CellResistance):
            return NotImplemented
        return self._key() == other._key()

    def __hash__(self) -> int:
        """Hash of the NaN-free key."""
        return hash(self._key())

    def validate(self) -> None:
        """Refuse an unknown law, a law's missing value and a field another law owns."""
        if self.law not in (None, *RU_LAWS):
            raise ValueError(f"unknown R_u law {self.law!r}: choose from {', '.join(RU_LAWS)}")
        R_p = float(self.R_p_ohm)
        if not R_p > 0:  # NaN too
            raise ValueError(f"R_p must be > 0 Ω (inf: none), got {self.R_p_ohm}")
        own = {CELL_KEYS[k][0] for k in LAW_KEYS[self.law]}
        for key, (name, *_) in CELL_KEYS.items():
            if name == "R_p_ohm":
                continue
            value = float(getattr(self, name))
            if name not in own and not math.isnan(value):
                raise ValueError(f"{name} belongs to another R_u law than {self.law!r}")
        if self.law != "mixing" and self.reads != "S1":  # record() would drop it
            raise ValueError("`reads` belongs to the mixing R_u law")
        self.resistance()  # the law's own checks (R > 0, w > 0, E_s finite)

    def resistance(self) -> MixingResistance | SigmoidResistance | None:
        """The law as solution.simulate's `resistance` (None without a law)."""
        if self.law == "mixing":
            return MixingResistance(self.R_red_ohm, self.R_ox_ohm, self.reads)
        if self.law == "sigmoid":
            return SigmoidResistance(self.R_red_ohm, self.R_ox_ohm, self.E_s_V, self.w_V)
        return None

    @property
    def active(self) -> bool:
        """A law or a finite R_p: something the simulate calls must be given."""
        return self.law is not None or math.isfinite(self.R_p_ohm)

    def kwargs(self) -> dict:
        """The simulate keywords (`resistance`, `R_p_ohm`) of this record."""
        return {"resistance": self.resistance(), "R_p_ohm": float(self.R_p_ohm)}

    def param_keys(self) -> list[str]:
        """The fit keys of this record: its law's, then R_p's when R_p is finite."""
        return [*LAW_KEYS[self.law], *(["R_p"] if math.isfinite(self.R_p_ohm) else [])]

    def get(self, key: str) -> float:
        """The value of a fit key."""
        return float(getattr(self, CELL_KEYS[key][0]))

    def with_value(self, key: str, value: float) -> CellResistance:
        """A copy with one fit key set."""
        from dataclasses import replace

        return replace(self, **{CELL_KEYS[key][0]: float(value)})

    def record(self) -> dict:
        """The fit.yaml block: the law's own fields and R_p when finite, nothing else."""
        out: dict = {} if self.law is None else {"law": self.law}
        for key in LAW_KEYS[self.law]:
            out[CELL_KEYS[key][0]] = self.get(key)
        if self.law == "mixing":
            out["reads"] = self.reads
        if math.isfinite(self.R_p_ohm):
            out["R_p_ohm"] = float(self.R_p_ohm)
        return out


def cell_from_record(body) -> CellResistance:
    """A fit.yaml `resistance:` block → CellResistance, validated; unknown keys refused."""
    if not isinstance(body, dict):
        raise ValueError("`resistance` must be a mapping (law, R_red_ohm, ..., R_p_ohm)")
    known = {"law", "reads", *(name for name, *_ in CELL_KEYS.values())}
    unknown = set(body) - known
    if unknown:
        raise ValueError(f"unknown resistance keys: {sorted(unknown)}")
    vals = {k: (v if k in ("law", "reads") else float(v)) for k, v in body.items()}
    cell = CellResistance(**vals)
    cell.validate()
    return cell


def cell_parts(Ru_ohm: float, resistance, R_p_ohm) -> tuple[float, object, float]:
    """(R_u, law, R_p) of a simulate's model.Ru_ohm, `resistance` and `R_p_ohm`, checked as
    solution.simulate checks them: a law and Ru_ohm > 0 are exclusive (one R_u); a
    ConstantResistance(R) is Ru_ohm = R (law None); R_p > 0 (inf: none)."""
    R_p = float(R_p_ohm)
    if not R_p > 0:  # NaN too
        raise ValueError(f"R_p must be > 0 Ω (inf: none), got {R_p_ohm}")
    if resistance is None:
        return float(Ru_ohm), None, R_p
    if Ru_ohm > 0:
        raise ValueError("an R_u law replaces the model's Ru_ohm: give one or the other")
    if isinstance(resistance, ConstantResistance):
        return float(resistance.R), None, R_p
    lo, hi = float(resistance.r_min), float(resistance.r_max)
    if not (math.isfinite(lo) and math.isfinite(hi) and 0 < lo <= hi):
        raise ValueError(f"an R_u law needs 0 < R_min ≤ R_max < inf, got {lo}, {hi}")
    return 0.0, resistance, R_p
