"""The integral-equation oracle: reference currents for the core's CV, LSV and CA runs.

Test-only. The stepper is the package's (`echemlab.integral_equation`, shared with the ΔE_p
working-curve generator); this module fixes how the tests use it as a reference:

- REFERENCE_STEPS = 32 000 uniform steps over the programme (16 000 against 32 000 differ
  by 1.7·10⁻⁷ of i_p away from the first output bin; re-measured in test_oracle_ie.py).
- **First output bin: excluded.** The surface starts out of equilibrium with E_start and
  the first step's piecewise-linear J resolves the t^(−1/2) start transient poorly
  (1.5·10⁻⁴ at N = 2000). Every error here is taken over bins 1… (`FIRST_BIN = 1`), on
  the oracle and on the core alike; the bin-0 error is reported beside it, never asserted.
  The graded first step / analytic start term was not built: the core's own first bin is
  the start transient too, so it would not be a cleaner test.
- **Order 1.5, not 2, for a start out of equilibrium**: the start
  error stays in the convolution history, so leaving bin 0 out does not restore second
  order; Richardson extrapolation on such runs must use 1.5
  (test_oracle_ie.py::test_start_transient_lowers_the_order_to_one_and_a_half).
- **The observation is the oracle's own**: the flux comes from the package stepper, but the
  bins and the charge over them are built here (`bin_average`), sharing no code with the
  core's acquisition (`surface._interval_average`), so an error in the core's bins cannot
  cancel.
- **Cylinder: this module's own stepper** (`cylinder_node_flux`, below; the package's
  has no cylinder). Klymenko 2012 eq. 7 as the Duhamel kernel, surface depletion piecewise
  linear: order 1.5 on a CV that starts near equilibrium (32 000 steps: 1.5·10⁻⁶ of i_p on
  `cylinder_cv`), first bin excluded as above. **A start out of equilibrium at a finite
  rate is order 1 here, not 1.5**: the flux form takes the semi-derivative
  of u's √t start, which a piecewise-linear u misses at O(h) everywhere after; refine N,
  or start in equilibrium. Checks: tests/test_cylinder_oracle.py.
"""

import math
from fractions import Fraction

import numpy as np
from scipy import special

from echemlab import integral_equation
from echemlab.surface import AVERAGE_MIN_BIN_V

REFERENCE_STEPS = 32_000
FIRST_BIN = 1  # output bins before this carry the start transient: left out of every error

# nodes of the fixed Talbot rule: ~1e-12 relative on the cylinder kernel (32: 1e-10, roundoff);
# shared with test_cylinder_oracle.py and test_mixed_radial.py, which invert their Laplace
# solutions with it too
TALBOT_M = 24


def talbot(F, t: float, M: int = TALBOT_M) -> float:
    """f(t) from its Laplace transform F (vectorised over complex s): fixed Talbot, Abate &
    Valkó 2004 (Int. J. Numer. Meth. Eng. 60, 979), r = 2M/(5t). Measured against eq. 7:
    M = 24 agrees to ≤ 4·10⁻¹² over θ = 3·10⁻³ … 10¹⁰; M = 32, 40 lose to round-off."""
    th = np.arange(1, M) * math.pi / M
    cot = 1 / np.tan(th)
    r = 2 * M / (5 * t)
    s = r * th * (cot + 1j)
    sigma = th + (th * cot - 1) * cot
    total = 0.5 * F(np.array([r + 0j]))[0].real * math.exp(r * t)
    total += np.sum((np.exp(t * s) * F(s) * (1 + 1j * sigma)).real)
    return r / M * total


def bin_average(t_out, t_nodes, J, floor=0.0):
    """Average over each output bin of the piecewise-linear J on t_nodes.

    Bins as the acquisition rule states them (surface._interval_average): edges at the midpoints
    of neighbouring distinct output times, the first and last output time closing the ends,
    one value per repeated time; a single distinct time is sampled. The integral is a
    trapezoid over every node and bin edge merged, exact for a piecewise-linear J. A bin
    narrower than `floor` (s; the core widens bins under AVERAGE_MIN_BIN_V of sweep) is
    refused here, not imitated: no test grid has one.
    """
    t_out = np.asarray(t_out, float)
    ts = np.unique(t_out)
    if ts.size < 2:  # one distinct time: no interval, the sampled value (as the core)
        return np.interp(t_out, t_nodes, J)
    mid = 0.5 * (ts[1:] + ts[:-1])
    lo = np.concatenate([ts[:1], mid])
    hi = np.concatenate([mid, ts[-1:]])
    if np.any(hi - lo < floor):
        raise ValueError("oracle bins narrower than the core's floor are not modelled")
    pts = np.union1d(t_nodes, np.concatenate([lo, hi]))
    jp = np.interp(pts, t_nodes, J)
    q = np.concatenate([[0.0], np.cumsum(0.5 * np.diff(pts) * (jp[1:] + jp[:-1]))])
    q_lo, q_hi = q[np.searchsorted(pts, lo)], q[np.searchsorted(pts, hi)]
    return ((q_hi - q_lo) / (hi - lo))[np.searchsorted(ts, t_out)]


def reference(chem, electrode, wave, t_out, n_steps=REFERENCE_STEPS):
    """Oracle current (A, anodic positive) at t_out: charge per output bin over its length,
    as the core reports a sweep, on the oracle's own bins (`bin_average`)."""
    ie = integral_equation
    # the stepper's flux (geometry, kinetics, R_u: `node_flux`), observed on our own bins;
    # the cylinder's stepper is this module's, the package's has no cylinder
    node_flux = cylinder_node_flux if electrode.geometry == "cylinder" else ie.node_flux
    t, J, area = node_flux(chem, electrode, wave, n_steps)
    floor = AVERAGE_MIN_BIN_V / wave.scan_rate_V_s
    return -chem.n * ie.FARADAY * area * bin_average(t_out, t, J, floor)


def error(i, i_ref):
    """(max |i − i_ref| / |i_p| over bins ≥ FIRST_BIN, the same in bin 0): i_p of i_ref."""
    i, i_ref = np.asarray(i, float), np.asarray(i_ref, float)
    ip = np.max(np.abs(i_ref))
    d = np.abs(i - i_ref) / ip
    return float(np.max(d[FIRST_BIN:])), float(np.max(d[:FIRST_BIN]))


def ca_behind_ru(chem, electrode, E_start, E_step, T, Cdl_F, n_steps=REFERENCE_STEPS):
    """(t nodes (s), current (A, anodic positive)) of a potential step E_start → E_step
    behind R_u with a double layer C_dl (F), planar, Butler–Volmer: the reference of
    test_oracle_ie's CA-behind-R_u cases.

    The cell is at rest at E_start before the step, as the core's CA behind R_u
    (solution._at_rest): the bulk at its Nernst split there, total c_O* + c_R* kept, and
    E_eff(0) = E_start. Kirchhoff C_dl·dE_eff/dt = (E − E_eff)/R_u − i_F, i_F = −nFA·J, is
    stepped by the trapezoid rule beside the semi-integral (the package's product weights,
    `integral_equation.weights`), so E_eff,n = a + b·J_n with a, b known from step n − 1
    and each step stays the stepper's scalar Newton (`integral_equation._newton`) at
    n f η = f(a − E⁰) and gain f·b. Both are second order; the trapezoid needs h ≪ R_u·C
    (A-stable, not L-stable). C_dl = 0: E_eff = E − i_F·R_u (the form of test_oracle_ie's
    behind-R_u comparison), the first node the jump's E_eff at bulk concentrations, as
    `integral_equation.flux`. The current is the drop (E − E_eff)/R_u, i_F + C_dl·dE_eff/dt;
    at t = 0 the cell is at rest (0 A).
    Not the package's: this is the test's own Kirchhoff, sharing only the weights and the
    one-step Newton with the core's oracle stepper.
    """
    ie = integral_equation
    f = chem.n * ie.FARADAY / (ie.GAS_CONSTANT * ie.T_K)
    area = electrode.area_mm2 * ie.MM2_TO_CM2
    nfa = chem.n * ie.FARADAY * area
    ru = chem.Ru_ohm
    total = (chem.c_ox_mM + chem.c_red_mM) * ie.MM_TO_MOL_CM3
    theta = math.exp(-f * (E_start - chem.E0))  # c_R/c_O at rest
    c_ox, c_red = total / (1 + theta), total * theta / (1 + theta)
    law = ie.butler_volmer_law(chem.alpha)
    h = T / n_steps
    t = np.linspace(0.0, T, n_steps + 1)
    a, L = ie.weights(n_steps, h)
    r, a0 = a[::-1], a[0]
    s_ox, s_red = 1 / math.sqrt(chem.D_ox_cm2_s), 1 / math.sqrt(chem.D_red_cm2_s)
    J = np.zeros(n_steps + 1)
    e_eff = np.empty(n_steps + 1)
    k0 = chem.k0_cm_s
    if Cdl_F > 0:
        e_eff[0] = E_start  # at rest: J_0 = 0 at the Nernst split
        beta = h / (2 * Cdl_F)
        b = beta * nfa / (1 + beta / ru)
    else:
        b = nfa * ru
        e_eff[0] = E_step  # immediate drop: J_0 on the bulk at the jump's E_eff
        J[0] = ie._newton(law, f * (E_step - chem.E0), 0.0, c_ox, c_red, 0.0, 0.0, s_ox,
                          s_red, f * b, k0)  # fmt: skip
        e_eff[0] = E_step + b * J[0]
    for n in range(1, n_steps + 1):
        hist = L[n] * J[0] + (r[n_steps - n + 1 : n_steps] @ J[1:n] if n > 1 else 0.0)
        if Cdl_F > 0:
            prev = (E_step - e_eff[n - 1]) / ru + nfa * J[n - 1]  # C·dE_eff/dt at n − 1
            a_n = (e_eff[n - 1] + beta * (E_step / ru + prev)) / (1 + beta / ru)
        else:
            a_n = E_step
        J[n] = ie._newton(law, f * (a_n - chem.E0), J[n - 1], c_ox - s_ox * hist,
                          c_red + s_red * hist, a0, a0, s_ox, s_red, f * b, k0)  # fmt: skip
        e_eff[n] = a_n + b * J[n]
    i = (E_step - e_eff) / ru
    i[0] = 0.0 if Cdl_F > 0 else i[0]
    return t, i


# ---------------------------------------------------------------------- cylinder
# Cylinder of radius r₀, ends neglected (L ≫ r₀), outside it. The kernel is the flux response
# to a unit step of surface concentration, Carslaw–Jaeger's f(θ) (Klymenko 2012 eq. 7, read
# on the rendered PDF, p. 595): J_step = (D c*/r₀) f(θ), θ = D t/r₀²,
#
#     f(θ) = (4/π²) ∫₀^∞ e^(−θx²) dx / (x [J₀(x)² + Y₀(x)²]).
#
# Duhamel, with u the surface depletion of a species (u_O = c_O* − c_O(r₀), u_R = c_R(r₀) −
# c_R*; J reduction positive, as the planar stepper's):
#
#     J(t) = φ(t) u(0⁺) + ∫₀ᵗ φ(t − τ) u'(τ) dτ,   φ(t) = (D/r₀) f(D t/r₀²).
#
# u piecewise linear on the step grid makes this exact: J_n = φ(t_n) u(0⁺) + Σ_j Δu_j w_(n−j),
# w_m = (1/h)∫_(mh)^((m+1)h) φ = (r₀/h)[F(θ_(m+1)) − F(θ_m)], F(θ) = ∫₀^θ f, so the t^(−1/2)
# singularity of φ is integrated analytically (in F). Each step is then one scalar equation
# in J_n, of the planar stepper's form (`integral_equation._newton`) with c_O = b_O − J/w_0.
CYL_THETA_SERIES = 0.01  # below: short-time series of f and F (≤ 2e-13 there, measured)
CYL_SERIES_TERMS = 16  # term 15 at θ = 0.01 is ~3e-12 of f
CYL_TAIL_S = 40.0  # x = e^(−s) < 4e-18 beyond: J₀ = 1, Y₀ = (2/π)(ln(x/2) + γ) to double
CYL_GAUSS = 20  # Gauss–Legendre nodes per panel of the fixed rule (`_cyl_rule`)
# Above θ = 10¹² the fixed rule's log panels no longer resolve the e^(−θx²) cut-off and the
# s > CYL_TAIL_S tail's e^(−θx²) = 1 fails (9e-9 at 1.8e13, 4 % at 1e36): refused.
# Talbot agrees to 2e-10 at 10¹² (tests/test_cylinder_oracle.py).
CYL_THETA_MAX = 1e12
CYL_CHUNK = 2048  # rows of θ per block of the quadrature matrix (memory, not accuracy)
_EULER = 0.5772156649015329


def cyl_series_coefficients(n_terms: int = CYL_SERIES_TERMS) -> list[float]:
    """r_k of K₁(z)/K₀(z) ~ Σ r_k z^(−k) (z → ∞), exact rationals rounded once.

    From Hankel's expansion K_ν(z) ~ √(π/2z) e^(−z) Σ a_k(ν) z^(−k), a_k(ν) =
    Π_(j=1..k)(4ν² − (2j − 1)²)/(k! 8^k) (Abramowitz–Stegun 9.7.2), by series division:
    1, 1/2, −1/8, 1/8, −25/128, … The Laplace transform of f is K₁(√p)/(√p K₀(√p)) (module
    docstring of the cylinder tests), so f(θ) ~ Σ r_k θ^((k−1)/2)/Γ((k+1)/2).
    """

    def a(nu2: int, k: int) -> Fraction:
        p = Fraction(1)
        for j in range(1, k + 1):
            p *= 4 * nu2 - (2 * j - 1) ** 2
        return p / (math.factorial(k) * 8**k)

    num = [a(1, k) for k in range(n_terms)]
    den = [a(0, k) for k in range(n_terms)]
    r: list[Fraction] = []
    for k in range(n_terms):
        r.append(num[k] - sum(r[j] * den[k - j] for j in range(k)))  # den[0] = 1
    return [float(x) for x in r]


_CYL_R = cyl_series_coefficients()


def cyl_f_series(theta):
    """Short-time series of f(θ) (asymptotic; used below CYL_THETA_SERIES)."""
    th = np.asarray(theta, float)
    return sum(r * th ** ((k - 1) / 2) / math.gamma((k + 1) / 2) for k, r in enumerate(_CYL_R))


def cyl_F_series(theta):
    """Short-time series of F(θ) = ∫₀^θ f, termwise from `cyl_f_series`."""
    th = np.asarray(theta, float)
    return sum(r * th ** ((k + 1) / 2) / math.gamma((k + 3) / 2) for k, r in enumerate(_CYL_R))


def _cyl_rule():
    """(x, dx weights, J₀² + Y₀²) of a fixed rule on (0, ∞) minus the far-left tail.

    x ≤ 1 as x = e^(−s), s ∈ [0, CYL_TAIL_S] (the integrand decays only as 1/s² there, the log
    of Y₀); x ≥ 1 on quarter-octave panels to x = 256, where e^(−θx²) < 10⁻²⁸⁴ for every
    θ ≥ CYL_THETA_SERIES the rule is used at.
    """
    xg, wg = np.polynomial.legendre.leggauss(CYL_GAUSS)
    xs, ws = [], []
    edges = np.concatenate([np.arange(0.0, 8.0, 0.5), [8, 10, 12, 16, 20, 26, 32, CYL_TAIL_S]])
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        x = np.exp(-(0.5 * (hi - lo) * xg + 0.5 * (hi + lo)))
        xs.append(x)
        ws.append(0.5 * (hi - lo) * wg * x)  # dx = x ds
    edges = 2.0 ** np.arange(0.0, 8.0 + 1e-9, 0.25)
    for lo, hi in zip(edges[:-1], edges[1:], strict=True):
        xs.append(0.5 * (hi - lo) * xg + 0.5 * (hi + lo))
        ws.append(0.5 * (hi - lo) * wg)
    x, w = np.concatenate(xs), np.concatenate(ws)
    return x, w, special.j0(x) ** 2 + special.y0(x) ** 2


_CYL_X, _CYL_W, _CYL_G = _cyl_rule()
_K2PI = 2.0 / math.pi
# ∫ over s > CYL_TAIL_S of ds/(1 + ((2/π)(s + ln 2 − γ))²), the small-x tail in closed form
_CYL_TAIL = (math.pi / 2 - math.atan(_K2PI * (CYL_TAIL_S + math.log(2.0) - _EULER))) / _K2PI


def _cyl_range(theta) -> None:
    """Refuse θ above CYL_THETA_MAX, where the fixed rule is not validated."""
    if np.any(np.asarray(theta) > CYL_THETA_MAX):
        raise ValueError(f"cylinder kernel validated for θ ≤ CYL_THETA_MAX = {CYL_THETA_MAX:g}")


def cyl_f(theta):
    """f(θ) of Klymenko 2012 eq. 7 (array in, array out): series below CYL_THETA_SERIES,
    the fixed rule above (agrees with test_core_radial.cylinder_f to ~1e-15)."""
    th = np.atleast_1d(np.asarray(theta, float))
    _cyl_range(th)
    out = np.empty_like(th)
    low = th < CYL_THETA_SERIES
    out[low] = cyl_f_series(th[low])
    hi = th[~low]
    q = _CYL_W / (_CYL_X * _CYL_G)
    vals = [np.exp(-np.outer(hi[i : i + CYL_CHUNK], _CYL_X**2)) @ q
            for i in range(0, hi.size, CYL_CHUNK)]  # fmt: skip
    out[~low] = 4 / math.pi**2 * (np.concatenate(vals) + _CYL_TAIL) if hi.size else []
    return out


def cyl_F_increment(theta, d_theta):
    """F(θ + Δθ) − F(θ) for θ ≥ CYL_THETA_SERIES, without cancellation:
    (4/π²) ∫ e^(−θx²)(1 − e^(−Δθx²)) dx / (x³[J₀² + Y₀²]), e^(−θx²) bounding the rule's x."""
    th = np.atleast_1d(np.asarray(theta, float))
    d = np.broadcast_to(np.asarray(d_theta, float), th.shape)
    if np.any(th < CYL_THETA_SERIES):
        raise ValueError("cyl_F_increment is for θ ≥ CYL_THETA_SERIES")
    _cyl_range(th + d)
    q = _CYL_W / (_CYL_X**3 * _CYL_G)
    x2 = _CYL_X**2
    vals = []
    for i in range(0, th.size, CYL_CHUNK):
        a, b = th[i : i + CYL_CHUNK, None], d[i : i + CYL_CHUNK, None]
        vals.append((np.exp(-a * x2) * -np.expm1(-b * x2)) @ q)
    # x < e^(−CYL_TAIL_S): the integrand is Δθ/(x [J₀² + Y₀²]) to double precision
    return 4 / math.pi**2 * (np.concatenate(vals) + d * _CYL_TAIL) if th.size else th


def cylinder_weights(N: int, h: float, D: float, r0: float) -> tuple[np.ndarray, np.ndarray]:
    """(w_m (cm s⁻¹), m = 0..N; φ(t_n) (cm s⁻¹), n = 0..N) of the cylinder's Duhamel form.

    w_m = (r₀/h)[F(θ_(m+1)) − F(θ_m)], θ_m = m D h/r₀²: the series below CYL_THETA_SERIES,
    `cyl_F_increment` above, the two joined at θ_c on the straddling step. φ_0 = inf.
    """
    dth = D * h / r0**2
    m = np.arange(N + 1, dtype=float)
    lo, hi = m * dth, (m + 1) * dth
    th_c = CYL_THETA_SERIES
    inc = np.empty(N + 1)
    s = hi <= th_c
    inc[s] = cyl_F_series(hi[s]) - cyl_F_series(lo[s])
    q = lo >= th_c
    inc[q] = cyl_F_increment(lo[q], dth)
    x = ~(s | q)  # θ_c inside the step: at most one
    if np.any(x):
        inc[x] = cyl_F_series(th_c) - cyl_F_series(lo[x]) + cyl_F_increment(th_c, hi[x] - th_c)
    phi = np.full(N + 1, math.inf)
    phi[1:] = D / r0 * cyl_f(m[1:] * dth)
    return r0 / h * inc, phi


def cylinder_flux(eta, h, *, k0, c_ox, c_red, D_ox, D_red, r0, law, gain=0.0, jump=0.0):
    """J_n (mol cm⁻² s⁻¹, reduction positive) at t_n = n·h at a cylinder of radius r0 (cm).

    eta: n f (E_n − E⁰) at the N + 1 nodes; law: rate factors (`integral_equation.
    butler_volmer_law` or `marcus_law`); gain as the package stepper's (R_u). Each species
    has its own weights (its D). Per step, u_n = u_(n−1) + (J_n − H_n)/w_0 (H_n the
    history), so c_O = b_O − J/w_0,O and c_R = b_R + J/w_0,R: the package's one-step Newton
    with a_0 = 1/w_0 and 1/√D → 1.

    jump: the O depletion at t = 0⁺ (mol cm⁻³; 0 for any finite-rate start, where u is
    continuous). A jump (a Nernstian step, the CA own-check) carries the R accumulation
    jump·√(D_O/D_R), which cancels the two t^(−1/2) singular fluxes at 0⁺, enters H_n as
    φ(t_n)·u(0⁺), and leaves J_0 infinite: J_0 is returned as NaN.
    """
    eta = np.asarray(eta, float)
    N = eta.size - 1
    w_ox, phi_ox = cylinder_weights(N, h, D_ox, r0)
    w_red, phi_red = cylinder_weights(N, h, D_red, r0)
    jump_red = jump * math.sqrt(D_ox / D_red)
    ie = integral_equation
    u_ox, u_red, J = np.zeros(N + 1), np.zeros(N + 1), np.zeros(N + 1)
    if jump:
        u_ox[0], u_red[0], J[0] = jump, jump_red, math.nan
    else:
        J[0] = ie._newton(law, eta[0], 0.0, c_ox, c_red, 0.0, 0.0, 1.0, 1.0, gain, k0)
    r_ox, r_red = w_ox[::-1], w_red[::-1]  # Σ_(j<n) Δu_j w_(n−j) = r[N − n + 1 : N] · Δu[1:n]
    du_ox, du_red = np.zeros(N + 1), np.zeros(N + 1)
    for n in range(1, N + 1):
        H_ox = r_ox[N - n + 1 : N] @ du_ox[1:n] if n > 1 else 0.0
        H_red = r_red[N - n + 1 : N] @ du_red[1:n] if n > 1 else 0.0
        if jump:
            H_ox += phi_ox[n] * jump
            H_red += phi_red[n] * jump_red
        b_ox = c_ox - u_ox[n - 1] + H_ox / w_ox[0]
        b_red = c_red + u_red[n - 1] - H_red / w_red[0]
        x0 = J[n - 1] if n > 1 or not jump else 0.0
        J[n] = ie._newton(law, eta[n], x0, b_ox, b_red, 1 / w_ox[0], 1 / w_red[0], 1.0, 1.0,
                          gain, k0)  # fmt: skip
        du_ox[n] = (J[n] - H_ox) / w_ox[0]
        du_red[n] = (J[n] - H_red) / w_red[0]
        u_ox[n] = u_ox[n - 1] + du_ox[n]
        u_red[n] = u_red[n - 1] + du_red[n]
    return J


def cylinder_node_flux(chem, electrode, wave, n_steps=REFERENCE_STEPS):
    """(t nodes (s), J (mol cm⁻² s⁻¹), area (cm²)) of a CV or LSV at a cylinder, as
    `integral_equation.node_flux` does for the plane and the sphere (same kinetics, R_u)."""
    ie = integral_equation
    chem.validate()
    if chem.kinetics not in ("butler_volmer", "marcus") or chem.mechanism != "E":
        raise ValueError("the cylinder oracle models a Butler–Volmer or Marcus E couple only")
    if electrode.geometry != "cylinder":
        raise ValueError("cylinder_node_flux is for the cylinder")
    f = chem.n * ie.FARADAY / (ie.GAS_CONSTANT * ie.T_K)
    area = electrode.area_m2 * ie.M2_TO_CM2
    law = (ie.marcus_law(ie._marcus_table(chem, wave)) if chem.kinetics == "marcus"
           else ie.butler_volmer_law(chem.alpha))  # fmt: skip
    T = ie.surface.duration(wave)
    t = np.linspace(0.0, T, n_steps + 1)
    J = cylinder_flux(f * (ie._potential(wave, t) - chem.E0), T / n_steps, k0=chem.k0_cm_s,
                      c_ox=chem.c_ox_mM * ie.MM_TO_MOL_CM3,
                      c_red=chem.c_red_mM * ie.MM_TO_MOL_CM3, D_ox=chem.D_ox_cm2_s,
                      D_red=chem.D_red_cm2_s, r0=electrode.radius_um * ie.UM_TO_CM, law=law,
                      gain=f * chem.n * ie.FARADAY * area * chem.Ru_ohm)  # fmt: skip
    return t, J, area
