"""Independent reference solver for mixed models: species in solution coupled
to a surface layer, by integral equations for the solution and ODEs for the layer.

Test-only. It shares no code with echem-lab's simulators: no import of `echemlab` at all
(NumPy and SciPy only); the cylinder's Duhamel weights come from the test-side cylinder kernel
(`oracle_ie.cylinder_weights`, imported lazily and only for the cylinder; that function uses
no package code). Every law is written out here from its source. test_oracle_mixed.py and
test_mixed_laws.py compare `echemlab.mixed` against it.

Physics
-------
Solution: species i diffuses (D_i) from its bulk c_i* with no homogeneous chemistry. With
J_i the flux of i *out of the solution into the electrode* (mol m⁻² s⁻¹; consumption > 0),
semi-infinite diffusion gives the surface concentration as a Volterra integral of J_i:

- plane (Nicholson 1965, eqs. 1–7; Bard & Faulkner 3rd ed. §7.2):
  c_i(0, t) = c_i* − (1/√D_i)(1/√π) ∫₀ᵗ J_i(τ)(t − τ)^(−1/2) dτ;
- sphere of radius r₀, outside it: u = r(c − c*) obeys planar diffusion in r, so
  c̄(r₀) − c*/s = −J̄/(√(sD) + D/r₀) and, with a = √D/r₀, erfcx(z) = e^(z²) erfc z,
  K(t) = (1/√D)[(πt)^(−1/2) − a·erfcx(a√t)] (L⁻¹[1/(√s + a)] = (πt)^(−1/2) − a·erfcx(a√t),
  Abramowitz–Stegun 29.3.43); a → 0 is the plane, a diffusion-limited step gives
  J = c*D(1/√(πDt) + 1/r₀) (Compton, Laborda & Ward 2014 eq. 4.71); the hemisphere has the
  sphere's flux density on 2πr₀²;
- cylinder of radius r₀ (ends neglected): the flux form J(t) = ∫₀ᵗ φ(t − τ) u'(τ) dτ,
  u = c* − c(r₀), φ(t) = (D/r₀) f(Dt/r₀²), f of Klymenko 2012 eq. 7 (tests/oracle_ie.py).

Surface layer: fractions x_{s,j} = Γ_{s,j}/(w_s Γ_T) of the layer's initial amount Γ_T, site
s (weight w_s, Σ w_s = 1) and state j (the interaction exponents act on these
fractions, so a layer without exchanges is the layer alone for any Γ_max). Each electron
transfer src → dst (oxidation) runs at R = k_ox·x_src − k_red·x_dst (s⁻¹) with

- Butler–Volmer: ln(k_ox/k_s) = (1 − α)nf(E − E⁰′), ln(k_red/k_s) = −α nf(E − E⁰′)
  (Laviron 1979, eqs. 3–5);
- Frumkin (one couple, one site): ln k_ox += −2λx_R − 2μx_O, ln k_red += −2γx_R − 2βx_O
  (Laviron & Roullier 1980, eq. 3, coefficients already × θ_T), whose equilibrium is
  ln(x_O/x_R) = nf(E − E⁰′) − 2(λ − γ)x_R − 2(μ − β)x_O, g = νGθ_T = λ − γ − μ + β; the
  reversible peak is i_p = n²F²vAΓ_T/(RT(4 − 2g)) (Laviron 1974, eq. 15: Ψ_p = (4 − 2νGθ_T)⁻¹);
- Marcus–Hush–Chidsey (n = 1): k_red/k_s = I(η + λ)/I(λ), I(c) = ∫ exp[−(x − c)²/(4λ)]
  /(1 + eˣ) dx, η = f(E − E⁰′), λ in kT; k_ox = k_red·e^η (Weber & Creager 1994, eqs.
  1A–1B, normalised so k_ox = k_red = k_s at E⁰′). I is computed here by adaptive quadrature
  (scipy.integrate.quad) on a table and a cubic spline in η;
- E⁰′ dispersion (Clark & Bowden 1997): a Gaussian of σ_E0 by Gauss–Hermite nodes
  (probabilists', `n_hermite` sites; each site shifts every E⁰′ of the layer);
- 1e⁻/1H⁺ square (Laviron 1980): states Red, Ox, HRed, HOx (0..3), N = [0, 1, 0, 1];
  Ox/Red at E⁰′, HOx/HRed at E⁰′ + (RT ln10/F)(pKa_red − pKa_ox) (eq. 30); Ox + H⁺ ⇌ HOx at
  k_H,ox·10^(−pH) forward and k_H,ox·10^(−pKa_ox) back, Red + H⁺ ⇌ HRed likewise. Finite
  rates only (a reversible square is a lumped couple at the apparent E⁰′: the caller's).

Exchanges and dissolution, per site (the law of the mixed model's exchange
block), with ρ = Γ_max/Γ_T (free = 1 for Henry, Γ_max None):

    dx_{s,j}/dt|ex  = k_ads·c_i(0)·(ρ − Σ_j x_{s,j})·A_s − k_des·x_{s,j}·D_s
    dx_{s,j}/dt|dis = −k_dis·(S₀ − c_i(0))·g(Γ_T x_{s,j}/Γ_ε)/Γ_T

A_s, D_s activity factors (1 by default; an `Exchange.activity` callable puts in, e.g.,
Laviron 1974 eqs. 1–2's Frumkin factors), g the C¹ smoothstep 3u² − 2u³ on [0, 1],
Γ_ε = gate·(Γ_max or Γ_T); without reprecipitation the drive is max(S₀ − c, 0). Uptake
consumes species i (J_i += Γ_T Σ w_s up_s), dissolution feeds it (J_i −= Σ w_s r_s).

Cell: i_F = F A₀ [Σ_sol n·r_ox + Γ_T Σ_t w_s n_t R_t] (IUPAC, anodic > 0). R_u = 0: E_eff = E
and C_dl·dE/dt is added to the total. R_u > 0, C_dl = 0: E_eff = E − i_F R_u. R_u > 0,
C_dl > 0: C_dl dE_eff/dt = (E − E_eff)/R_u − i_F, the cell at rest at t = 0 (E_eff = E(0)).

Discretisation
--------------
N uniform steps h. Plane and sphere: J piecewise linear in τ and the kernel integrated
exactly on each step (product integration; the sphere's erfcx term by Gauss–Legendre in
σ = √s with panels cut at σ = 2^k/a), so c_i,n = c_i* − W_0 J_i,n − H_i,n, H the history:
second order for a start in equilibrium, 1.5 for a start out of equilibrium (the √t cusp
stays in the history). Cylinder: u piecewise linear in the flux form (the cylinder weights), order
1.5 in equilibrium and 1 out of it. The layer (and the Kirchhoff row with C_dl) by the
trapezoid rule, so the trapezoid charge of the node rates equals the change of the states
exactly. Each step is one Newton solve of the dense system (c, x, E_eff) with the analytic
Jacobian, to ~1e-13. Non-uniform nodes (`graded_nodes`: refined around phase jumps or
spikes, which uniform steps do not resolve) are built for the plane, whose product weights
have a closed form on any grid (`nonuniform_planar_weights`, rebuilt each step). Trapezoid
traps: A-stable, not L-stable, so a layer with k_s·h ≫ 1 carries an alternating mode in its
node rates (the bin averages are exact charges and stay clean), and a kink in E(t) behind
R_u with C_dl excites an R_u·C_dl transient resolved only for h ≪ R_u·C_dl. The current is
reported as the charge over each output bin divided by
its length (`bin_average`: the piecewise-linear node current integrated exactly), as the
core reports a sweep; the first bin carries the start transient and is excluded from errors
(oracle_ie's FIRST_BIN rule).

Inputs:  Species, SolutionCouple, Layer (Couple, Square), Exchange, Dissolution, Cell (all in
         lab units, defined here); a potential programme E(t) (`cv`, `lsv`, `step`).
Outputs: Result: node times, E, E_eff, i_F, the layer's and the solution's faradaic currents,
         the total current, surface concentrations, layer fractions; `bin_average` on bins.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import numpy as np
from scipy import integrate
from scipy.interpolate import CubicSpline
from scipy.special import erfcx

FARADAY = 96485.33212  # C mol⁻¹ (CODATA 2018, exact)
GAS_CONSTANT = 8.314462618  # J mol⁻¹ K⁻¹ (CODATA 2018, exact)
LN10 = math.log(10.0)
REFERENCE_STEPS = 32_000  # steps of the reference runs
FIRST_BIN = 1  # output bins before this carry the start transient: left out of errors
MOL_CM2 = 1e4  # mol m⁻² per mol cm⁻²
CM = 1e-2  # m per cm
M_PER_MOL_M3 = 1e-3  # k_ads is per M; c is mol m⁻³
SPHERE_GAUSS = 12  # Gauss–Legendre nodes per σ-panel of the sphere's erfcx term
EXP_CAP = 700.0  # cap on a rate exponent: e^700 acts as an infinite rate, keeps floats finite
NEWTON_TOL = 1e-13  # Newton stops when every scaled update is below this
NEWTON_MAX = 60
MARCUS_STEP = 0.02  # kT: spacing of the Marcus table (cubic spline error ~1e-12 there)
MARCUS_MARGIN = 20.0  # kT beyond the programme's reach covered by the table


# ----------------------------------------------------------------------- inputs (lab units)
@dataclass(frozen=True)
class Species:
    """A dissolved species: name, D (cm² s⁻¹), bulk concentration (mM = mol m⁻³)."""

    name: str
    D_cm2_s: float = 1e-5
    c_mM: float = 0.0


@dataclass(frozen=True)
class SolutionCouple:
    """ox + n e⁻ ⇌ red at the electrode, Butler–Volmer (k⁰ cm s⁻¹)."""

    ox: str
    red: str
    E0: float = 0.0
    n: int = 1
    k0_cm_s: float = 1.0
    alpha: float = 0.5


@dataclass(frozen=True)
class Couple:
    """One surface couple S(j) → S(j+1) + n e⁻: E⁰′ (V), k_s (s⁻¹), α or Marcus λ (eV)."""

    E0: float = 0.0
    n: int = 1
    ks_s: float = 10.0
    alpha: float = 0.5
    lambda_eV: float | None = None


@dataclass(frozen=True)
class Square:
    """1e⁻/1H⁺ square on couples[0] (Laviron 1980), every rate finite (M⁻¹ s⁻¹ for k_H)."""

    pH: float = 7.0
    pKa_ox: float = 5.0
    pKa_red: float = 9.0
    ks_s: float = 10.0  # HOx/HRed
    alpha: float = 0.5
    kH_ox: float = 1e9
    kH_red: float = 1e9


@dataclass(frozen=True)
class Layer:
    """A surface layer: a chain of couples (or a square), Γ_T, Frumkin coefficients
    (× θ_T, Laviron & Roullier 1980), Gaussian E⁰′ dispersion by `n_hermite` sites."""

    couples: tuple[Couple, ...] = (Couple(),)
    Gamma_mol_cm2: float = 1e-10
    beta: float = 0.0
    gamma: float = 0.0
    lam: float = 0.0
    mu: float = 0.0
    sigma_E0_V: float = 0.0
    square: Square | None = None
    n_hermite: int = 24

    @property
    def g(self) -> float:
        """νGθ_T = λ − γ − μ + β (> 0 attraction)."""
        return self.lam - self.gamma - self.mu + self.beta

    @property
    def interacting(self) -> bool:
        """True when any Frumkin coefficient is non-zero."""
        return any(v != 0.0 for v in (self.beta, self.gamma, self.lam, self.mu))


@dataclass(frozen=True)
class Exchange:
    """Surface state `state` ⇌ dissolved `species`: uptake k_ads (M⁻¹ s⁻¹) onto free sites,
    release k_des (s⁻¹). `activity(x_site)` → (A, D, dA/dx, dD/dx) per site (shapes (ns,),
    (ns,), (ns, nst), (ns, nst)) multiplies the uptake and release terms; None = 1."""

    state: int
    species: str
    k_ads_M_s: float = 0.0
    k_des_s: float = 1.0
    activity: Callable | None = field(default=None, compare=False)


@dataclass(frozen=True)
class Dissolution:
    """Solid state `state` dissolving into `species` at k_dis (cm s⁻¹), solubility S₀ (mM)."""

    state: int
    species: str
    k_dis_cm_s: float
    S0_mM: float
    reprecipitate: bool = False


@dataclass(frozen=True)
class Cell:
    """Electrode and cell: geometry ('planar' with area_m2; 'sphere', 'hemisphere' with r0_m;
    'cylinder' with r0_m and length_m), R_u (Ω), C_dl (F), temperature (K)."""

    geometry: str = "planar"
    area_m2: float | None = 1e-6
    r0_m: float | None = None
    length_m: float | None = None
    Ru_ohm: float = 0.0
    Cdl_F: float = 0.0
    T_K: float = 298.15

    def area(self) -> float:
        """Electrode area A₀ (m²)."""
        g = self.geometry
        if g == "planar":
            return float(self.area_m2)
        if g == "sphere":
            return 4 * math.pi * self.r0_m**2
        if g == "hemisphere":
            return 2 * math.pi * self.r0_m**2
        if g == "cylinder":
            return 2 * math.pi * self.r0_m * self.length_m
        raise ValueError(f"unknown geometry {g!r}")


# ----------------------------------------------------------------------- potential programmes
def cv(E_start: float, E_vertex: float, v: float, cycles: int = 1):
    """(E(t) vectorised, duration T) of a triangular CV E_start → E_vertex → E_start."""
    leg = abs(E_vertex - E_start) / v
    sgn = math.copysign(1.0, E_vertex - E_start)

    def E(t):
        """Potential (V) at t (s)."""
        tau = np.mod(np.asarray(t, float), 2 * leg)
        tri = np.where(tau <= leg, tau, 2 * leg - tau)
        return E_start + sgn * v * tri

    return E, 2 * leg * cycles


def lsv(E_start: float, E_end: float, v: float):
    """(E(t), T) of a linear sweep E_start → E_end."""
    sgn = math.copysign(1.0, E_end - E_start)
    return (lambda t: E_start + sgn * v * np.asarray(t, float)), abs(E_end - E_start) / v


def step(E_step: float, T: float):
    """(E(t), T) of a potential held at E_step from t = 0 (the start state is the caller's)."""
    return (lambda t: np.full_like(np.asarray(t, float), E_step)), T


# ----------------------------------------------------------------------- transport weights
def planar_weights(N: int, h: float) -> tuple[np.ndarray, np.ndarray]:
    """(W_k, L_k), k = 0..N, of (1/√π)∫₀^(t_n) J(τ)(t_n − τ)^(−1/2) dτ for J piecewise linear:
    I_n = Σ_(k=0..n−1) W_k J_(n−k) + L_n J_0.

    On the step at lag s ∈ [(k−1)h, kh] from t_n, J is linear between its two nodes; with
    A_k = ∫ s^(−1/2) ds = 2(√(kh) − √((k−1)h)) and B_k = ∫ (s − (k−1)h) s^(−1/2) ds, the node
    nearer t_n (lag (k−1)h) takes A_k − B_k/h, the farther (lag kh) B_k/h. So
    W_k = (A_(k+1) − B_(k+1)/h) + B_k/h (B_0 = 0) and L_n = B_n/h (J_0 is only ever a far node).
    """
    k = np.arange(N + 2, dtype=float)
    s_hi, s_lo = k * h, np.maximum(k - 1, 0) * h
    A = 2 * (np.sqrt(s_hi) - np.sqrt(s_lo))
    B = (2 / 3) * (s_hi**1.5 - s_lo**1.5) - s_lo * A
    near = np.where(k >= 1, A - B / h, 0.0)  # weight of the step's node at lag (k−1)h
    far = np.where(k >= 1, B / h, 0.0)  # weight of its node at lag kh
    W = near[1 : N + 2] + far[: N + 1]
    return W / math.sqrt(math.pi), far[: N + 1] / math.sqrt(math.pi)


def nonuniform_planar_weights(t: np.ndarray) -> np.ndarray:
    """w_j, j = 0..n, with ∫₀^(t_n) J(τ)(t_n − τ)^(−1/2) dτ = Σ w_j J_j for J piecewise linear
    on the nodes t (any spacing; not divided by √π).

    Interval j spans lags s ∈ [s_lo, s_hi] = [t_n − t_j, t_n − t_(j−1)], width h_j; as in
    `planar_weights` its near node takes A − B/h_j and its far node B/h_j, written without
    the cancellation of large lags: A = 2h/(√s_hi + √s_lo), B = ∫₀^h u(s_lo + u)^(−1/2) du =
    (2/3)h·(h + s_lo h/(√(s_lo s_hi) + s_lo))/(√s_hi + √s_lo).
    """
    s = t[-1] - t
    s_hi, s_lo = s[:-1], s[1:]
    h = np.diff(t)  # from the nodes, not s_hi − s_lo (lost to rounding at large lags)
    root = np.sqrt(s_hi) + np.sqrt(s_lo)
    A = 2 * h / root
    near = np.sqrt(s_lo * s_hi) + s_lo
    corr = np.divide(s_lo * h, near, out=np.zeros_like(h), where=near > 0)  # 0 at s_lo = 0
    B = (2 / 3) * h * (h + corr) / root
    w = np.zeros(t.size)
    w[1:] += A - B / h
    w[:-1] += B / h
    return w


def graded_nodes(T: float, h_max: float, windows=()) -> np.ndarray:
    """Nodes on [0, T] with step h_max, refined to h_min inside each window (t_c, half, h_min)
    (a spike, a phase jump): the step grows geometrically (ratio ≤ 1.2) from h_min to h_max
    away from each window, so the trapezoid rule and the product weights stay smooth. The
    last step may reach 1.25 times its predecessor (a short end step is merged into it)."""

    def h_at(t):
        """Local step: the smallest permitted by any window at t."""
        h = h_max
        for tc, half, h_min in windows:
            d = max(abs(t - tc) - half, 0.0)
            h = min(h, h_min + 0.2 * d)  # a step grows by ≤ 20 % of the distance gained
        return h

    out = [0.0]
    while out[-1] + h_at(out[-1]) < T:
        out.append(out[-1] + h_at(out[-1]))
    # close at T without moving any node (a global stretch would shift the refined windows):
    # a last step under a quarter of its predecessor is merged into it
    if len(out) > 1 and T - out[-1] < 0.25 * (out[-1] - out[-2]):
        out.pop()
    out.append(T)
    return np.array(out)


def sphere_weights(N: int, h: float, a: float) -> tuple[np.ndarray, np.ndarray]:
    """(W_k, L_k) as `planar_weights` for the sphere's subtracted term g(s) = a·erfcx(a√s).

    In σ = √s, g(σ²)·2σ is analytic (g alone has a √s term at 0) but turns over at σ ≈ 1/a
    from 2aσ to 2/√π; steps are integrated by SPHERE_GAUSS-node Gauss–Legendre in σ, and a step
    containing a mark σ = 2^k/a (k ≥ −2) is cut there, so that every panel spans a ratio ≤ 2
    in σ or lies below 1/(4a), where the integrand is a low-order polynomial in σ.
    """
    if a == 0:
        z = np.zeros(N + 1)
        return z, z.copy()
    xg, wg = np.polynomial.legendre.leggauss(SPHERE_GAUSS)
    k = np.arange(1, N + 2, dtype=float)
    lo, hi = np.sqrt((k - 1) * h), np.sqrt(k * h)

    def panel(p_lo, p_hi, kk):
        """(near, far) shares of ∫ g(s)·hat ds over σ-panels [p_lo, p_hi] of step kk."""
        p_lo, p_hi, kk = p_lo[:, None], p_hi[:, None], kk[:, None]
        sig = 0.5 * (p_hi - p_lo) * xg + 0.5 * (p_hi + p_lo)
        s = sig**2
        gs = a * erfcx(a * sig) * 2 * sig * 0.5 * (p_hi - p_lo) * wg  # g(s) ds at the nodes
        # hat of the near node (lag (k−1)h) is (kh − s)/h, of the far node (s − (k−1)h)/h
        return (np.sum(gs * (kk * h - s) / h, axis=1), np.sum(gs * (s - (kk - 1) * h) / h, axis=1))

    near, far = panel(lo, hi, k)
    k_hi = math.ceil(math.log2(max(a * hi[-1], 1.0)))
    marks = np.ldexp(1.0, np.arange(-2, k_hi + 1)) / a
    for i in np.unique(np.searchsorted(hi, marks)):
        if i > N:
            continue
        inside = marks[(marks > lo[i]) & (marks < hi[i])]
        if inside.size == 0:
            continue
        cuts = np.concatenate([[lo[i]], inside, [hi[i]]])
        pn, pf = panel(cuts[:-1], cuts[1:], np.full(cuts.size - 1, k[i]))
        near[i], far[i] = pn.sum(), pf.sum()
    near = np.concatenate([[0.0], near])  # index = k (step k = 0 does not exist)
    far = np.concatenate([[0.0], far])
    return near[1 : N + 2] + far[: N + 1], far[: N + 1]


class _Transport:
    """Per species the step relation c_i,n = b_i − a_i J_i,n and its history update."""

    def __init__(
        self,
        cell: Cell,
        D: np.ndarray,
        c_bulk: np.ndarray,
        N: int,
        h: float,
        t: np.ndarray | None = None,
    ):
        self.cyl = cell.geometry == "cylinder"
        self.N, self.cb = N, c_bulk
        n_sp = D.size
        self.t = t  # non-uniform nodes (plane only), else None
        if t is not None:
            if cell.geometry != "planar":
                raise ValueError("non-uniform nodes are built for the plane only")
            self.scale = 1 / np.sqrt(math.pi * D)  # (1/√(πD_i)) of the planar kernel
            self.cyl = False
            return
        if self.cyl:
            # the cylinder kernel: test-side code, no package import (oracle_ie imports the package
            # at module level, so it is imported only here, for the cylinder)
            from oracle_ie import cylinder_weights

            w = np.array([cylinder_weights(N, h, d, cell.r0_m)[0] for d in D])  # m s⁻¹
            self.w0 = w[:, 0]
            self.rev = w[:, ::-1].copy()  # Σ_(j<n) Δu_j w_(n−j) = rev[N−n+1 : N]·Δu[1:n]
            self.du = np.zeros((n_sp, N + 1))
            self.a = 1.0 / self.w0
        else:
            Wp, Lp = planar_weights(N, h)
            W, L = np.empty((n_sp, N + 1)), np.empty((n_sp, N + 1))
            for i, d in enumerate(D):
                r0 = cell.r0_m if cell.geometry in ("sphere", "hemisphere") else math.inf
                Ws, Ls = sphere_weights(N, h, math.sqrt(d) / r0)
                W[i] = (Wp - Ws) / math.sqrt(d)
                L[i] = (Lp - Ls) / math.sqrt(d)
            self.W0, self.L = W[:, 0], L
            self.rev = W[:, ::-1].copy()
            self.a = self.W0

    def b(self, n: int, J: np.ndarray, c_prev: np.ndarray) -> np.ndarray:
        """b_i at step n from the history (J[:, :n] the past fluxes)."""
        N = self.N
        if self.t is not None:
            w = nonuniform_planar_weights(self.t[: n + 1])
            self.a = self.scale * w[-1]
            return self.cb - self.scale * (J[:, :n] @ w[:-1])
        if self.cyl:
            H = np.einsum("ij,ij->i", self.rev[:, N - n + 1 : N], self.du[:, 1:n]) if n > 1 else 0.0
            self._H = H
            return c_prev + H / self.w0
        H = self.L[:, n] * J[:, 0]
        if n > 1:
            H = H + np.einsum("ij,ij->i", self.rev[:, N - n + 1 : N], J[:, 1:n])
        return self.cb - H

    def commit(self, n: int, J_n: np.ndarray) -> None:
        """Store the step's depletion increment (cylinder: Δu_n = (J_n − H_n)/w_0)."""
        if self.cyl:
            self.du[:, n] = (J_n - self._H) / self.w0


# ----------------------------------------------------------------------- Marcus table
class _Marcus:
    """L(η) = ln(k_red/k_s) of Marcus–Hush–Chidsey on |η| ≤ eta_max (kT), cubic spline of
    adaptive-quadrature values (Weber & Creager 1994 eqs. 1A–1B; module docstring)."""

    def __init__(self, lam_kT: float, eta_max: float):
        self.lam, self.eta_max = lam_kT, eta_max
        nodes = np.arange(-eta_max, eta_max + MARCUS_STEP / 2, MARCUS_STEP)
        ref = self.log_integral(lam_kT)
        vals = np.array([self.log_integral(e + lam_kT) - ref for e in nodes])
        self.spline = CubicSpline(nodes, vals)
        self.dspline = self.spline.derivative()

    def log_integral(self, c: float) -> float:
        """ln ∫ exp[−(x − c)²/(4λ)]/(1 + eˣ) dx by adaptive quadrature around the mode."""
        lam = self.lam

        def g(x):
            """Log-integrand, concave in x."""
            return -((x - c) ** 2) / (4 * lam) - np.logaddexp(0.0, x)

        lo, hi = c - 2 * lam - 1.0, c + 1.0  # g' = −(x − c)/(2λ) − expit(x): root in here
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            if -(mid - c) / (2 * lam) - 1 / (1 + math.exp(-mid)) > 0:
                lo = mid
            else:
                hi = mid
        x0 = 0.5 * (lo + hi)
        g0 = float(g(x0))
        half = math.sqrt(4 * lam * 60.0) + 60.0  # g − g0 < −60 beyond (g'' ≤ −1/(2λ))
        val, _ = integrate.quad(
            lambda x: math.exp(float(g(x)) - g0),
            x0 - half,
            x0 + half,
            points=[x0],
            epsabs=0.0,
            epsrel=1e-13,
            limit=400,
        )
        return g0 + math.log(val)

    def __call__(self, eta: np.ndarray):
        """(L, dL/dη) at η (kT); refuses η outside the table (no clamping in an oracle)."""
        if np.any(np.abs(eta) > self.eta_max):
            raise ValueError("Marcus argument outside the oracle's table: widen eta_max")
        return self.spline(eta), self.dspline(eta)


# ----------------------------------------------------------------------- the model
def _hermite_sites(layer: Layer) -> tuple[np.ndarray, np.ndarray]:
    """E⁰′ shifts (V) and weights of the dispersion's sites (Gauss–Hermite, probabilists')."""
    if layer.sigma_E0_V == 0:
        return np.zeros(1), np.ones(1)
    z, w = np.polynomial.hermite_e.hermegauss(layer.n_hermite)  # ∫ e^(−z²/2) f dz
    return layer.sigma_E0_V * z, w / w.sum()


class _Model:
    """The rate laws written out: fluxes J (consumption), layer rates f, electron rate q, and
    their partial derivatives at (E, c, x)."""

    def __init__(self, species, sol_couples, layer, exchanges, gamma_max, gate, cell, E_range):
        self.f = FARADAY / (GAS_CONSTANT * cell.T_K)
        self.names = [s.name for s in species]
        self.n_sp = len(species)
        idx = self.names.index
        self.sol = [
            (idx(c.ox), idx(c.red), c.n, c.n * self.f, c.E0, c.k0_cm_s * CM, c.alpha)
            for c in sol_couples
        ]
        self.layer = layer
        if layer is None:
            self.m, self.ns, self.nst, self.GT = 0, 0, 0, 0.0
            self.w = np.zeros(0)
            self.T = 0
            self.K0 = None
            self.ex, self.dis = [], []
            return
        self.GT = layer.Gamma_mol_cm2 * MOL_CM2
        f = self.f
        src, dst, ks, nf, e0, al, lam, n_e, cw = [], [], [], [], [], [], [], [], []
        self.K0 = None
        if layer.square is not None:
            if layer.interacting or layer.sigma_E0_V > 0 or len(layer.couples) != 1:
                raise ValueError("the square takes one couple, no interactions or dispersion")
            sq, c = layer.square, layer.couples[0]
            self.ns, self.nst = 1, 4
            self.N = np.array([0.0, 1.0, 0.0, 1.0])
            self.w = np.ones(1)
            e0_h = c.E0 + LN10 / f * (sq.pKa_red - sq.pKa_ox)  # Laviron 1980 eq. (30)
            for i0, i1, k_s, a, ee in (
                (0, 1, c.ks_s, c.alpha, c.E0),
                (2, 3, sq.ks_s, sq.alpha, e0_h),
            ):
                src.append(i0), dst.append(i1), ks.append(k_s), nf.append(f), e0.append(ee)
                al.append(a), lam.append(None), n_e.append(1.0), cw.append(1.0)
            K0 = np.zeros((4, 4))
            for i, j, kf, kb in (
                (1, 3, sq.kH_ox * 10.0**-sq.pH, sq.kH_ox * 10.0**-sq.pKa_ox),
                (0, 2, sq.kH_red * 10.0**-sq.pH, sq.kH_red * 10.0**-sq.pKa_red),
            ):
                # i + H⁺ → j at kf (pseudo-first order at the fixed pH), j → i + H⁺ at kb
                K0[i, i] -= kf
                K0[j, i] += kf
                K0[j, j] -= kb
                K0[i, j] += kb
            self.K0 = K0
        else:
            if layer.interacting and (len(layer.couples) != 1 or layer.sigma_E0_V > 0):
                raise ValueError("interactions take one couple and no dispersion")
            shifts, w = _hermite_sites(layer)
            k = len(layer.couples)
            self.ns, self.nst, self.w = shifts.size, k + 1, w
            self.N = np.concatenate([[0.0], np.cumsum([c.n for c in layer.couples])])
            for s, (sh, ws) in enumerate(zip(shifts, w, strict=True)):
                for j, c in enumerate(layer.couples):
                    if c.lambda_eV is not None and c.n != 1:
                        raise ValueError("Marcus couples are one-electron")
                    src.append(s * (k + 1) + j), dst.append(s * (k + 1) + j + 1)
                    ks.append(c.ks_s), nf.append(c.n * f), e0.append(c.E0 + sh)
                    al.append(c.alpha), lam.append(c.lambda_eV), n_e.append(float(c.n))
                    cw.append(ws * c.n)
        self.m = self.ns * self.nst
        self.T = len(src)
        self.src, self.dst = np.array(src), np.array(dst)
        self.ks, self.nf, self.e0 = np.array(ks, float), np.array(nf), np.array(e0)
        self.alpha = np.array(al, float)
        self.cw = np.array(cw)  # electrons × site weight per unit rate (per Γ_T)
        # Marcus: one table per λ, wide enough for every E_eff the run can reach
        self.marcus = {}
        for lv in {v for v in lam if v is not None}:
            # the reach of every transition sharing this λ (the first one's alone
            # left a second couple's E⁰′ outside the table)
            reach = max(
                max(abs(E_range[0] - e0[t]), abs(E_range[1] - e0[t])) * f
                for t, v in enumerate(lam)
                if v == lv
            )
            # λ in kT: λ_eV·e/(k_B T) = λ_eV·F/(RT)
            self.marcus[lv] = _Marcus(lv * f, reach + MARCUS_MARGIN)
        self.lam_of = lam
        # Frumkin slopes of (ln k_ox, ln k_red) on (x_src, x_dst)
        self.fr = (
            np.array([-2 * layer.lam, -2 * layer.mu]),
            np.array([-2 * layer.gamma, -2 * layer.beta]),
        )
        self.rho = None if gamma_max is None else gamma_max * MOL_CM2 / self.GT
        self.g_eps = gate * (gamma_max * MOL_CM2 if gamma_max is not None else self.GT)
        self.ex = [
            (e.state, idx(e.species), e.k_ads_M_s * M_PER_MOL_M3, e.k_des_s, e.activity)
            for e in exchanges
            if isinstance(e, Exchange)
        ]
        self.dis = [
            (d.state, idx(d.species), d.k_dis_cm_s * CM, d.S0_mM, d.reprecipitate)
            for d in exchanges
            if isinstance(d, Dissolution)
        ]
        self.base = np.arange(self.ns) * self.nst

    # ------------------------------------------------------------- evaluation
    def evaluate(self, E: float, c: np.ndarray, x: np.ndarray):
        """(J, q, f) and the Jacobian blocks at (E, c, x): J (n_sp) consumption fluxes
        (mol m⁻² s⁻¹), q electrons per area (mol m⁻² s⁻¹; i_F = F A q), f = dx/dt (m)."""
        n_sp, m = self.n_sp, self.m
        J = np.zeros(n_sp)
        Jc, Jx, JE = np.zeros((n_sp, n_sp)), np.zeros((n_sp, m)), np.zeros(n_sp)
        q, qc, qx, qE = 0.0, np.zeros(n_sp), np.zeros(m), 0.0
        fx_ = np.zeros(m)
        fc, fx, fE = np.zeros((m, n_sp)), np.zeros((m, m)), np.zeros(m)
        for io, ir, n, nf, e0, k0, a in self.sol:
            arg = nf * (E - e0)
            eo = k0 * math.exp(min((1 - a) * arg, EXP_CAP))
            er = k0 * math.exp(min(-a * arg, EXP_CAP))
            # a capped exponent no longer moves with E
            so = (1 - a) if (1 - a) * arg < EXP_CAP else 0.0
            sr = a if -a * arg < EXP_CAP else 0.0
            r = eo * c[ir] - er * c[io]  # oxidation rate of red, mol m⁻² s⁻¹
            dr = np.zeros(n_sp)
            dr[ir] += eo
            dr[io] -= er
            drE = nf * (so * eo * c[ir] + sr * er * c[io])
            J[ir] += r
            J[io] -= r
            Jc[ir] += dr
            Jc[io] -= dr
            JE[ir] += drE
            JE[io] -= drE
            q += n * r
            qc += n * dr
            qE += n * drE
        self.q_layer = 0.0
        if m == 0:
            return J, q, fx_, (Jc, Jx, JE, qc, qx, qE, fc, fx, fE)
        GT = self.GT
        # electron transfers src → dst
        src, dst = self.src, self.dst
        arg = self.nf * (E - self.e0)
        lox = (1 - self.alpha) * arg
        lred = -self.alpha * arg
        sox = (1 - self.alpha) * self.nf  # d ln k/dE
        sred = -self.alpha * self.nf
        if self.marcus:
            lox, lred, sox, sred = lox.copy(), lred.copy(), sox.copy(), sred.copy()
            for lv, tab in self.marcus.items():
                sel = np.array([lt == lv for lt in self.lam_of])
                L, dL = tab(arg[sel])
                lox[sel], lred[sel] = L + arg[sel], L
                sox[sel], sred[sel] = (dL + 1) * self.nf[sel], dL * self.nf[sel]
        xs, xd = x[src], x[dst]
        if self.layer.interacting:
            (ao_s, ao_d), (ar_s, ar_d) = self.fr
            lox = lox + ao_s * xs + ao_d * xd
            lred = lred + ar_s * xs + ar_d * xd
        kox = self.ks * np.exp(np.minimum(lox, EXP_CAP))
        kred = self.ks * np.exp(np.minimum(lred, EXP_CAP))
        # a capped exponent is constant: its partials are dropped
        on_o, on_r = (lox < EXP_CAP).astype(float), (lred < EXP_CAP).astype(float)
        R = kox * xs - kred * xd
        dR_dE = kox * sox * on_o * xs - kred * sred * on_r * xd
        dR_ds, dR_dd = kox, -kred  # ∂R/∂x_src, ∂R/∂x_dst (Langmuir)
        if self.layer.interacting:
            (ao_s, ao_d), (ar_s, ar_d) = self.fr
            dR_ds = kox * (1 + ao_s * on_o * xs) - kred * xd * ar_s * on_r
            dR_dd = kox * xs * ao_d * on_o - kred * (1 + ar_d * on_r * xd)
        np.add.at(fx_, src, -R)
        np.add.at(fx_, dst, R)
        np.add.at(fE, src, -dR_dE)
        np.add.at(fE, dst, dR_dE)
        np.add.at(fx, (src, src), -dR_ds)
        np.add.at(fx, (src, dst), -dR_dd)
        np.add.at(fx, (dst, src), dR_ds)
        np.add.at(fx, (dst, dst), dR_dd)
        self.q_layer = GT * float(self.cw @ R)  # the layer's part of q, for i_layer
        q += self.q_layer
        qE += GT * float(self.cw @ dR_dE)
        np.add.at(qx, src, GT * self.cw * dR_ds)
        np.add.at(qx, dst, GT * self.cw * dR_dd)
        if self.K0 is not None:
            fx_ += self.K0 @ x
            fx += self.K0
        # exchanges, per site
        ns, nst, w = self.ns, self.nst, self.w
        X = x.reshape(ns, nst)
        free = np.ones(ns) if self.rho is None else self.rho - X.sum(axis=1)
        for s, i, kads, kdes, act in self.ex:
            rows = self.base + s
            if act is None:
                A, D, dA, dD = np.ones(ns), np.ones(ns), np.zeros((ns, nst)), np.zeros((ns, nst))
            else:
                A, D, dA, dD = act(X)
            up = kads * c[i] * free * A - kdes * X[:, s] * D  # fraction s⁻¹ into the surface
            fx_[rows] += up
            J[i] += GT * float(w @ up)
            d = kads * c[i] * free[:, None] * dA - kdes * X[:, s][:, None] * dD  # (ns, nst)
            if self.rho is not None:
                d -= kads * c[i] * A[:, None]
            d[:, s] -= kdes * D
            cols = self.base[:, None] + np.arange(nst)[None, :]
            for site in range(ns):
                fx[rows[site], cols[site]] += d[site]
            Jx[i, cols.ravel()] += GT * (w[:, None] * d).ravel()
            dup_dc = kads * free * A
            fc[rows, i] += dup_dc
            Jc[i, i] += GT * float(w @ dup_dc)
        for s, i, kd, S0, rep in self.dis:
            rows = self.base + s
            u = GT * X[:, s] / self.g_eps
            gate = np.where(u >= 1, 1.0, np.where(u <= 0, 0.0, u * u * (3 - 2 * u)))
            dgate = np.where((u > 0) & (u < 1), 6 * u * (1 - u), 0.0) * GT / self.g_eps  # d/dx
            drive, ddrive = S0 - c[i], -1.0
            if drive < 0 and not rep:
                drive, ddrive = 0.0, 0.0
            r = kd * drive * gate  # mol m⁻² s⁻¹ leaving the site's solid
            fx_[rows] -= r / GT
            fx[rows, rows] -= kd * drive * dgate / GT
            fc[rows, i] -= kd * ddrive * gate / GT
            J[i] -= float(w @ r)
            Jx[i, rows] -= w * kd * drive * dgate
            Jc[i, i] -= float(w @ (kd * ddrive * gate))
        return J, q, fx_, (Jc, Jx, JE, qc, qx, qE, fc, fx, fE)


# ----------------------------------------------------------------------- start states
def equilibrium_start(layer: Layer, E: float, T_K: float = 298.15) -> np.ndarray:
    """The layer's fractions (sites × states, flattened, each site summing to 1) at
    equilibrium with E: Nernst chain per site, Frumkin isotherm (one couple; for g > 2 the
    branch on E's side of the centre), or the square with every equilibrium satisfied."""
    f = FARADAY / (GAS_CONSTANT * T_K)
    if layer.square is not None:
        sq, c = layer.square, layer.couples[0]
        lg = np.array(
            [
                0.0,
                f * (E - c.E0),
                LN10 * (sq.pKa_red - sq.pH),
                LN10 * (sq.pKa_ox - sq.pH) + f * (E - c.E0),
            ]
        )
        p = np.exp(lg - lg.max())
        return p / p.sum()
    if layer.interacting:
        c = layer.couples[0]
        t = c.n * f * (E - c.E0)

        def phi(u):
            """ln(x_O/x_R) − nf(E − E⁰′) + 2(λ − γ)x_R + 2(μ − β)x_O at logit u."""
            xo = 1 / (1 + np.exp(-u))
            return (
                u - t + 2 * (layer.lam - layer.gamma) * (1 - xo) + 2 * (layer.mu - layer.beta) * xo
            )

        span = abs(t) + 2 * (abs(layer.lam - layer.gamma) + abs(layer.mu - layer.beta)) + 5
        grid = np.linspace(-span, span, 20001)
        v = phi(grid)
        roots = np.nonzero(np.sign(v[:-1]) != np.sign(v[1:]))[0]
        from scipy.optimize import brentq

        us = [brentq(phi, grid[k], grid[k + 1], xtol=1e-15, rtol=1e-15) for k in roots]
        centre = c.E0 + ((layer.mu - layer.beta) + (layer.lam - layer.gamma)) / (c.n * f)
        u = min(us) if E < centre else max(us)
        xo = 1 / (1 + math.exp(-u))
        return np.array([1 - xo, xo])
    shifts, _ = _hermite_sites(layer)
    out = []
    for sh in shifts:
        lg = np.concatenate([[0.0], np.cumsum([c.n * f * (E - c.E0 - sh) for c in layer.couples])])
        p = np.exp(lg - lg.max())
        out.append(p / p.sum())
    return np.concatenate(out)


# ----------------------------------------------------------------------- the solver
@dataclass
class Result:
    """Node values of an oracle run (SI; currents in A, anodic > 0)."""

    t: np.ndarray
    E: np.ndarray
    E_eff: np.ndarray
    i_F: np.ndarray  # faradaic current, layer + solution
    i_layer: np.ndarray  # the layer's electron transfers alone
    c0: np.ndarray  # (N + 1, n_sp) surface concentrations, mol m⁻³
    x: np.ndarray  # (N + 1, m) layer fractions (of Γ_T), site-major
    gamma: np.ndarray  # (N + 1, n_states) Γ_j summed over sites, mol m⁻²
    flux: np.ndarray  # (N + 1, n_sp) consumption fluxes J_i, mol m⁻² s⁻¹
    Cdl_F: float
    Ru_ohm: float

    def faradaic(self, t_out) -> np.ndarray:
        """Faradaic current averaged over each output bin (`bin_average`)."""
        return bin_average(t_out, self.t, self.i_F)

    def layer(self, t_out) -> np.ndarray:
        """The layer's current averaged over each output bin."""
        return bin_average(t_out, self.t, self.i_layer)

    def total(self, t_out) -> np.ndarray:
        """Cell current averaged over each output bin: faradaic + C_dl·ΔE_eff/Δt (exact for
        the trapezoid Kirchhoff row; with R_u = 0, E_eff = E)."""
        i = self.faradaic(t_out)
        if self.Cdl_F == 0:
            return i
        t_out = np.asarray(t_out, float)
        ts = np.unique(t_out)
        if ts.size == 0:
            return i
        if ts.size < 2:  # one distinct time, sampled as bin_average does: the node slope
            slope = np.diff(self.E_eff) / np.diff(self.t)
            k = np.clip(np.searchsorted(self.t, ts[0], side="right") - 1, 0, slope.size - 1)
            return i + self.Cdl_F * slope[k]
        lo, hi = _bin_edges(t_out)
        e_lo, e_hi = np.interp(lo, self.t, self.E_eff), np.interp(hi, self.t, self.E_eff)
        ch = self.Cdl_F * (e_hi - e_lo) / (hi - lo)
        return i + ch[np.searchsorted(ts, np.asarray(t_out, float))]


def _bin_edges(t_out: np.ndarray):
    """Bin edges: midpoints of neighbouring distinct output times, the ends closing them."""
    ts = np.unique(t_out)
    mid = 0.5 * (ts[1:] + ts[:-1])
    return np.concatenate([ts[:1], mid]), np.concatenate([mid, ts[-1:]])


def bin_average(t_out, t_nodes, y) -> np.ndarray:
    """Average over each output bin of the piecewise-linear y on t_nodes (exact trapezoid
    over every node and bin edge merged); one distinct time gives the sampled value."""
    t_out = np.asarray(t_out, float)
    ts = np.unique(t_out)
    if ts.size < 2:
        return np.interp(t_out, t_nodes, y)
    lo, hi = _bin_edges(t_out)
    pts = np.union1d(t_nodes, np.concatenate([lo, hi]))
    yp = np.interp(pts, t_nodes, y)
    q = np.concatenate([[0.0], np.cumsum(0.5 * np.diff(pts) * (yp[1:] + yp[:-1]))])
    q_lo, q_hi = q[np.searchsorted(pts, lo)], q[np.searchsorted(pts, hi)]
    return ((q_hi - q_lo) / (hi - lo))[np.searchsorted(ts, t_out)]


def error(i, i_ref) -> tuple[float, float]:
    """(max |i − i_ref|/|i_p| over bins ≥ FIRST_BIN, the same in bin 0), i_p = max|i_ref|."""
    i, i_ref = np.asarray(i, float), np.asarray(i_ref, float)
    d = np.abs(i - i_ref) / np.max(np.abs(i_ref))
    return float(np.max(d[FIRST_BIN:])), float(np.max(d[:FIRST_BIN]))


def solve(
    potential: Callable,
    T: float,
    *,
    species: Sequence[Species] = (),
    couples: Sequence[SolutionCouple] = (),
    layer: Layer | None = None,
    exchanges: Sequence[Exchange | Dissolution] = (),
    Gamma_max_mol_cm2: float | None = None,
    cell: Cell = Cell(),
    n_steps: int = REFERENCE_STEPS,
    x0: np.ndarray | None = None,
    E_start: float | None = None,
    gate: float = 1e-6,
    t_nodes: np.ndarray | None = None,
) -> Result:
    """Run the oracle over [0, T] on n_steps uniform steps (module docstring).

    potential: E(t) (V, vectorised); x0: the layer's start fractions (default
    `equilibrium_start` at E_start, itself E(0) by default). t_nodes: non-uniform nodes from
    0 to T (`graded_nodes`) instead of n_steps uniform steps; with dissolved species, the
    plane only (its weights are rebuilt every step: O(N²) work, closed form). The solution
    starts at its bulk, the cell at rest at E(0) when C_dl > 0 behind R_u. Gamma_max None =
    Henry (free = 1).
    """
    if t_nodes is None:
        N, h = int(n_steps), T / n_steps
        t = np.linspace(0.0, T, N + 1)
    else:
        t = np.asarray(t_nodes, float)
        if t[0] != 0.0 or abs(t[-1] - T) > 1e-12 * T or np.any(np.diff(t) <= 0):
            raise ValueError("t_nodes must rise strictly from 0 to T")
        N, h = t.size - 1, float(np.min(np.diff(t)))
    E = np.asarray(potential(t), float)
    D = np.array([s.D_cm2_s * CM * CM for s in species])
    cb = np.array([s.c_mM for s in species], float)
    e_lo, e_hi = float(E.min()), float(E.max())
    if E_start is None:
        E_start = float(E[0])
    e_lo, e_hi = min(e_lo, E_start), max(e_hi, E_start)
    if layer is not None and layer.sigma_E0_V > 0:
        e_lo, e_hi = e_lo - 8 * layer.sigma_E0_V, e_hi + 8 * layer.sigma_E0_V
    model = _Model(species, couples, layer, exchanges, Gamma_max_mol_cm2, gate, cell, (e_lo, e_hi))
    n_sp, m = model.n_sp, model.m
    A0 = cell.area()
    FA = FARADAY * A0
    Ru, C = float(cell.Ru_ohm), float(cell.Cdl_F)
    tr = _Transport(cell, D, cb, N, h, None if t_nodes is None else t) if n_sp else None
    if m:
        x_start = (
            equilibrium_start(layer, E_start, cell.T_K) if x0 is None else np.asarray(x0, float)
        )
        if x_start.size != m:
            raise ValueError(f"x0 must have {m} entries (sites × states)")
    else:
        x_start = np.zeros(0)
    J = np.zeros((n_sp, N + 1))
    C0 = np.zeros((N + 1, n_sp))
    X = np.zeros((N + 1, m))
    Ee = np.zeros(N + 1)
    iF = np.zeros(N + 1)
    iL = np.zeros(N + 1)
    # ---- node 0: c = c*, x = x0, E_eff at rest (C_dl > 0) or the algebraic drop (C_dl = 0)
    C0[0], X[0] = cb, x_start
    ee = float(E[0])
    if Ru > 0 and C == 0:
        for _ in range(NEWTON_MAX):
            _, qq, _, jac = model.evaluate(ee, cb, x_start)
            res = ee - E[0] + Ru * FA * qq
            d = -res / (1 + Ru * FA * jac[5])
            ee += d
            if abs(d) < NEWTON_TOL:
                break
        else:
            raise RuntimeError("oracle: no convergence at node 0")
    Ee[0] = ee
    Jn, q, fn, _ = model.evaluate(ee, cb, x_start)
    J[:, 0], iF[0] = Jn, FA * q
    iL[0] = FA * model.q_layer
    f_prev, q_prev = fn, q
    k_e = 1 if Ru > 0 else 0
    size = n_sp + m + k_e
    c_scale = max(float(cb.max()) if n_sp else 0.0, 1e-30)
    if m and n_sp:
        c_scale = max(c_scale, model.GT / math.sqrt(float(D.min()) * max(T, h)))
    for n in range(1, N + 1):
        hh = 0.5 * (t[n] - t[n - 1])  # half the step (trapezoid)
        b = tr.b(n, J, C0[n - 1]) if n_sp else np.zeros(0)
        a = tr.a if n_sp else np.zeros(0)
        c, x, ee = C0[n - 1].copy(), X[n - 1].copy(), (Ee[n - 1] if Ru > 0 else float(E[n]))
        for it in range(NEWTON_MAX):
            Jn, q, fn, (Jc, Jx, JE, qc, qx, qE, fc, fx, fE) = model.evaluate(ee, c, x)
            res = np.empty(size)
            M = np.zeros((size, size))
            res[:n_sp] = c - b + a * Jn
            M[:n_sp, :n_sp] = np.eye(n_sp) + a[:, None] * Jc
            M[:n_sp, n_sp : n_sp + m] = a[:, None] * Jx
            res[n_sp : n_sp + m] = x - X[n - 1] - hh * (fn + f_prev)
            M[n_sp : n_sp + m, :n_sp] = -hh * fc
            M[n_sp : n_sp + m, n_sp : n_sp + m] = np.eye(m) - hh * fx
            if k_e:
                M[:n_sp, -1] = a * JE
                M[n_sp : n_sp + m, -1] = -hh * fE
                if C > 0:
                    prev = (E[n - 1] - Ee[n - 1]) / Ru - FA * q_prev
                    res[-1] = C * (ee - Ee[n - 1]) - hh * ((E[n] - ee) / Ru - FA * q + prev)
                    M[-1, :n_sp] = hh * FA * qc
                    M[-1, n_sp : n_sp + m] = hh * FA * qx
                    M[-1, -1] = C + hh * (1 / Ru + FA * qE)
                else:
                    res[-1] = ee - E[n] + Ru * FA * q
                    M[-1, :n_sp] = Ru * FA * qc
                    M[-1, n_sp : n_sp + m] = Ru * FA * qx
                    M[-1, -1] = 1 + Ru * FA * qE
            d = np.linalg.solve(M, -res)
            c += d[:n_sp]
            x += d[n_sp : n_sp + m]
            if k_e:
                ee += d[-1]
            sc = np.concatenate([np.full(n_sp, c_scale), np.ones(m), np.ones(k_e)])
            if np.max(np.abs(d) / sc, initial=0.0) < NEWTON_TOL:
                break
        else:
            raise RuntimeError(f"oracle: Newton did not converge at step {n}")
        Jn, q, fn, _ = model.evaluate(ee, c, x)
        J[:, n] = Jn
        if n_sp:
            tr.commit(n, Jn)
        C0[n], X[n], Ee[n] = c, x, ee
        iF[n] = FA * q
        iL[n] = FA * model.q_layer
        f_prev, q_prev = fn, q
    gam = np.zeros((N + 1, model.nst))
    if m:
        gam = model.GT * np.einsum("s,nsj->nj", model.w, X.reshape(N + 1, model.ns, model.nst))
    return Result(t, E, Ee, iF, iL, C0, X, gam, J.T.copy(), C, Ru)
