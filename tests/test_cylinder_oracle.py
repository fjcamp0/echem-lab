"""The cylinder integral-equation oracle (Klymenko 2012 eq. 7 as the Duhamel kernel).

The oracle (`oracle_ie.cylinder_node_flux`, test-only) steps a CV at a cylinder (ends
neglected) by Duhamel's superposition of Carslaw–Jaeger's step response f(θ), Klymenko,
Oleinick, Svir & Amatore 2012 eq. 7 (Russ. J. Electrochem. 48, 593, p. 595, read on the
rendered PDF). What is checked here:

- the kernel: f(θ) against the evaluation of test_core_radial's cylinder Cottrell check
  (`test_core_radial.cylinder_f`, adaptive quadrature) to < 10⁻⁹; its short-time series
  (Hankel coefficients of K₁/K₀) and its long-time asymptote 2/L − 2γ/L², L = ln 4θ − 2γ;
- the kernel against an independent route: the Laplace transform of the cylinder's
  surface concentration–flux relation, derived here, inverted numerically (fixed Talbot).
  Outside the cylinder u = c* − c obeys u_t = D(u_rr + u_r/r), so ū(r, s) = A K₀(qr),
  q = √(s/D), and J = −D ∂u/∂r(r₀) = D q A K₁(qr₀) (reduction positive, as the planar
  stepper's): ū(r₀) = K̄(s) J̄, K̄(s) = K₀(qr₀)/(√(sD) K₁(qr₀)), which tends to the plane's
  1/√(sD) as r₀ → ∞. A unit surface step gives J̄ = 1/(s K̄), i.e. (D/r₀) f(θ) with
  f̂(p) = K₁(√p)/(√p K₀(√p)), p = s r₀²/D;
- the oracle's own limits: a Nernstian potential step reproduces eq. 7 (≤ 2·10⁻⁶ of i),
  a large cylinder tends to the planar integral-equation oracle as 1/r₀;
- the primary check of `cylinder_cv`: the core at the strict preset against the oracle,
  ≤ 2·10⁻⁵ of i_p, first output bin excluded (oracle_ie.FIRST_BIN); the frozen Soft Potato
  curve as a cross-check at 3·10⁻⁴ of i_p plus its own error.
"""

import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, special

from echemlab import engine, integral_equation
from echemlab.params import Chemistry, Electrode, Numerics, Waveform

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle_ie  # noqa: E402
import test_softpotato_fixtures as fixtures  # noqa: E402
from oracle_ie import talbot  # noqa: E402
from test_core_radial import EULER, cylinder_f  # noqa: E402

STRICT = Numerics(engine="native", rtol=1e-10, mesh_refine=4.0)  # the strict preset
DEFAULT = Numerics(engine="native")
GOLDEN_TOL = 3e-4  # of i_p: 2.0 against a Soft Potato fixture, plus its own error


def _ratio(z):
    """K₁(z)/K₀(z) for complex z, scaled Bessel functions (no overflow either way)."""
    return special.kve(1, z) / special.kve(0, z)


def _f_hat(p):
    """Laplace transform of f(θ): K₁(√p)/(√p K₀(√p)) (module docstring)."""
    return _ratio(np.sqrt(p)) / np.sqrt(p)


# ---------------------------------------------------------------- kernel


def test_series_coefficients_are_hankels():
    """K₁/K₀ ~ 1 + 1/(2z) − 1/(8z²) + 1/(8z³) − 25/(128z⁴) + 13/(32z⁵): f's short-time
    series begins (πθ)^(−1/2) + 1/2 − (1/4)√(θ/π) + θ/8, as test_core_radial's check."""
    r = oracle_ie.cyl_series_coefficients(6)
    assert r == [1.0, 0.5, -0.125, 0.125, -25 / 128, 13 / 32]
    for theta in (1e-6, 1e-4):
        lead = (math.pi * theta) ** -0.5 + 0.5 - 0.25 * math.sqrt(theta / math.pi) + theta / 8
        assert oracle_ie.cyl_f_series(theta) == pytest.approx(lead, rel=theta**1.5, abs=0)


THETAS = [1e-3, 5e-3, 0.0099, 0.0101, 0.05, 1.0, 30.0, 200.0, 1e4, 1e6]


@pytest.mark.parametrize("theta", THETAS)
def test_cyl_f_matches_the_b3_evaluation_of_eq_7(theta):
    """f(θ) (series below θ_c = 0.01, fixed rule above) against test_core_radial's adaptive
    quadrature of eq. 7, < 10⁻⁹ relative (measured ≤ 2·10⁻¹³ at 0.01, ~10⁻¹⁵ above)."""
    assert oracle_ie.cyl_f(theta)[0] == pytest.approx(cylinder_f(theta), rel=1e-9, abs=0)


@pytest.mark.parametrize("theta, d", [(0.01, 0.00625), (1.0, 0.00625), (100.0, 0.00625),
                                      (0.02, 10.0)])  # fmt: skip
def test_F_increment_is_the_integral_of_f(theta, d):
    """F(θ + Δθ) − F(θ) by the fixed rule against ∫f dθ by adaptive quadrature, < 10⁻⁹."""
    exact = integrate.quad(cylinder_f, theta, theta + d, epsabs=0, epsrel=1e-13)[0]
    assert oracle_ie.cyl_F_increment(theta, d)[0] == pytest.approx(exact, rel=1e-9, abs=0)


def test_series_and_rule_join_at_theta_c():
    """At θ_c the series and the rule are the same function (f, and F's increment)."""
    th_c = oracle_ie.CYL_THETA_SERIES
    rule = oracle_ie.cyl_f(th_c * (1 + 1e-12))[0]
    assert float(oracle_ie.cyl_f_series(th_c)) == pytest.approx(rule, rel=1e-12, abs=0)
    d = 1e-3
    series = oracle_ie.cyl_F_series(th_c + d) - oracle_ie.cyl_F_series(th_c)
    assert float(series) == pytest.approx(oracle_ie.cyl_F_increment(th_c, d)[0], rel=1e-10, abs=0)


def test_long_time_asymptote():
    """f ~ 2/L − 2γ/L², L = ln 4θ − 2γ (θ → ∞, from f̂ ~ 1/(p(ln 2 − γ − ½ ln p))): the
    relative remainder × L² stays 1.0–1.6 over θ = 10⁴…10¹² (measured 1.33–1.34), i.e. the
    next term is O(L⁻³), and the two-term form beats the one-term one."""
    for theta in (1e4, 1e6, 1e8, 1e10, 1e12):
        f = oracle_ie.cyl_f(theta)[0]
        L = math.log(4 * theta) - 2 * EULER
        two = 2 / L - 2 * EULER / L**2
        assert 1.0 <= abs(two / f - 1) * L**2 <= 1.6, theta
        assert abs(two / f - 1) < abs(2 / L / f - 1)


@pytest.mark.parametrize("theta", [3e-3, 0.02, 1.0, 100.0, 1e4, 1e6, 1e10])
def test_eq_7_is_the_inverse_of_the_laplace_kernel(theta):
    """Eq. 7 against Talbot's inversion of K₁(√p)/(√p K₀(√p)): ≤ 10⁻⁹ (measured ≤ 4·10⁻¹²)."""
    assert talbot(_f_hat, theta) == pytest.approx(oracle_ie.cyl_f(theta)[0], rel=1e-9, abs=0)


@pytest.mark.parametrize("r_um, T", [(10.0, 20.0), (1.0, 1.0), (100.0, 0.5)])
def test_duhamel_weights_against_the_inverted_laplace_kernel(r_um, T):
    """Kernel cross-check (tolerance ≤ 10⁻⁶ relative).

    w_m is the flux at t_(m+1) of a unit-slope ramp of depletion held from t_m on, per unit
    slope: w_m = [R(t_(m+1)) − R(t_m)]/h with R the ramp response, R̄(s) = 1/(s² K̄(s)),
    K̄ = K₀(qr₀)/(√(sD) K₁(qr₀)) the concentration–flux kernel (module docstring). R by
    Talbot (~10⁻¹² relative), so its differences carry ~m·10⁻¹², ≤ 10⁻⁸ at m ≤ 10⁴; the
    tolerance leaves two decades for it. Measured ≤ 1·10⁻⁹ (1.4·10⁻¹⁰, 3.2·10⁻¹⁰,
    9.8·10⁻¹⁰). Steps m = 0 (the singular
    current-node weight), the one across θ_c (m = 0 when Δθ > θ_c), and late ones.
    """
    D, r0, N = 1e-5, r_um * 1e-4, 4000
    h = T / N
    w, _ = oracle_ie.cylinder_weights(N, h, D, r0)

    def R_bar(s):
        return np.sqrt(s * D) * _ratio(np.sqrt(s / D) * r0) / s**2

    def R(t):
        return 0.0 if t == 0 else talbot(R_bar, t)

    m_c = int(oracle_ie.CYL_THETA_SERIES / (D * h / r0**2))  # step holding θ_c
    for m in sorted({0, 1, m_c, 10, 100, 1000, N - 1}):
        ref = (R((m + 1) * h) - R(m * h)) / h
        assert w[m] == pytest.approx(ref, rel=1e-6, abs=0), m


# ---------------------------------------------------------------- oracle own-checks


@pytest.mark.parametrize("r_um", [10.0, 1.0])
def test_ca_limit_reproduces_eq_7(r_um):
    """Potential step 0 → −0.5 V vs E⁰ (fast Butler–Volmer, k⁰ = 100 cm/s, O only, equal
    D): the stepper started on its Nernstian jump gives J = (D c*/r₀) f(θ) within 2·10⁻⁶ of
    i at every node t > 0 (θ to 10 and 10³). The jump is u(0⁺) =
    c*/(1 + e^(fη)), the BV lag (D/(πt))^½/(k⁰k_f) ≤ 5·10⁻⁸ at t ≥ h. Measured 1.0·10⁻⁷ (10 µm),
    1.3·10⁻⁷ (1 µm)."""
    D, c, r0, T, N = 1e-5, 1e-6, r_um * 1e-4, 1.0, 2000
    eta = -0.5 * integral_equation.F_RT
    t = np.linspace(0.0, T, N + 1)
    J = oracle_ie.cylinder_flux(np.full(N + 1, eta), T / N, k0=100.0, c_ox=c, c_red=0.0,
                                D_ox=D, D_red=D, r0=r0,
                                law=integral_equation.butler_volmer_law(0.5),
                                jump=c / (1 + math.exp(eta)))  # fmt: skip
    exact = D * c / r0 * oracle_ie.cyl_f(D * t[1:] / r0**2)
    assert math.isnan(J[0])
    assert np.max(np.abs(J[1:] / exact - 1)) <= 2e-6


def test_a_large_cylinder_tends_to_the_plane_as_one_over_r0():
    """Unequal D, quasi-reversible CV (2 s), against r₀ = 10⁴ m (curvature term ~10⁻⁸):

    - r₀ = 1 and 10 m: the gap to the 10⁴ m cylinder (same scheme, same N) is the
      curvature term, ≤ √(DT)/r₀ of i_p and ∝ 1/r₀ (scaled gaps agree to 3·10⁻³; measured
      0.1650 and 0.1649·√(DT)/r₀, 9·10⁻⁴ apart; half the sphere's 0.33, as the series'
      1/(2z) term against the sphere's 1/z says);
    - r₀ = 10⁴ m against the planar oracle (echemlab.integral_equation) on the same area:
      the two schemes' own discretisation, which falls at order ~1.5 (the flux form's;
      measured 1.44·10⁻⁴ at N = 2000, 1.88·10⁻⁵ at 8000, 2.4·10⁻⁶ at 32 000, at the forward
      peak). This is the oracle's own error per N, stated: ~1.4·10⁻⁴ at 2000, not a
      planar-limit defect.
    """
    chem = Chemistry(kinetics="butler_volmer", k0_cm_s=3e-3, D_ox_cm2_s=1e-5, D_red_cm2_s=0.5e-5)
    wave = Waveform(scan_rate_V_s=1.0)
    T = integral_equation.surface.duration(wave)
    t = np.linspace(0, T, 201)

    def cyl(r_um, n):
        el = Electrode(geometry="cylinder", radius_um=r_um, length_mm=1.0)
        return oracle_ie.reference(chem, el, wave, t, n), el

    far, el = cyl(1e10, 2000)
    scaled = []
    for r_um in (1e6, 1e7):
        i_c, el_c = cyl(r_um, 2000)
        # same length, so the areas differ by r₀: compare current densities
        gap = oracle_ie.error(i_c / el_c.area_m2, far / el.area_m2)[0]
        scaled.append(gap * r_um * 1e-4 / math.sqrt(1e-5 * T))
    plane = Electrode(geometry="planar", area_mm2=el.area_m2 * 1e6)
    scheme = []
    for n in (2000, 8000):
        i_c = far if n == 2000 else cyl(1e10, n)[0]
        scheme.append(oracle_ie.error(i_c, oracle_ie.reference(chem, plane, wave, t, n))[0])
    print(f"cylinder vs plane: curvature {scaled} sqrt(DT)/r0; scheme gap {scheme}")
    assert max(scaled) <= 1.0
    assert scaled[1] == pytest.approx(scaled[0], rel=3e-3)
    assert scheme[0] <= 2e-4
    assert scheme[0] / scheme[1] >= 6.0  # order ≥ 1.3 (order 1.5: 8; 2: 16)


def test_refuses_what_it_does_not_model():
    """Planar or sphere electrodes, mechanisms other than E, θ below θ_c in the rule."""
    wave = Waveform(scan_rate_V_s=1.0)
    bv = Chemistry(kinetics="butler_volmer")  # the default, Nernst, is refused first
    with pytest.raises(ValueError, match="is for the cylinder"):
        oracle_ie.cylinder_node_flux(bv, Electrode(geometry="sphere"), wave, 10)
    with pytest.raises(ValueError, match="E couple"):
        oracle_ie.cylinder_node_flux(Chemistry(kinetics="butler_volmer", mechanism="EC"),
                                     Electrode(geometry="cylinder"), wave, 10)  # fmt: skip
    with pytest.raises(ValueError, match="E couple"):
        oracle_ie.cylinder_node_flux(Chemistry(), Electrode(geometry="cylinder"), wave, 10)
    with pytest.raises(ValueError, match="CYL_THETA_SERIES"):
        oracle_ie.cyl_F_increment(1e-3, 1e-3)


def test_kernel_refuses_theta_beyond_its_validated_range():
    """Past θ ≈ 10¹³ the fixed rule drifts (4 % at 10³⁶, f plateaus
    instead of → 0): f and F's increment refuse θ > CYL_THETA_MAX = 10¹², where Talbot still
    agrees to ≤ 10⁻⁹ (measured 1.9·10⁻¹⁰)."""
    top = oracle_ie.CYL_THETA_MAX
    assert talbot(_f_hat, top) == pytest.approx(oracle_ie.cyl_f(top)[0], rel=1e-9, abs=0)
    with pytest.raises(ValueError, match="CYL_THETA_MAX"):
        oracle_ie.cyl_f(10 * top)
    with pytest.raises(ValueError, match="CYL_THETA_MAX"):
        oracle_ie.cyl_F_increment(1.0, top)


def test_out_of_equilibrium_start_converges_at_first_order():
    """A finite-rate start out of equilibrium (η = 0, k⁰ = 10⁻³ cm/s,
    O only, equal D, r₀ = 10 µm) against the Robin problem's Laplace solution, J̄ = k⁰c*/(s(1
    + 2k⁰K̄)) (c_O = c* − K̄J, c_R = K̄J), by Talbot: J(T = 1 s) converges at order 1, not
    1.5 (measured 1.31·10⁻⁴, 6.52·10⁻⁵, 3.25·10⁻⁵, 1.62·10⁻⁵ for N = 256…2048, ratios
    2.01). J(0) = k⁰c* exactly. A guard on what the oracle's docstring promises."""
    D, c, r0, k0, T = 1e-5, 1e-6, 1e-3, 1e-3, 1.0

    def k_bar(s):
        return 1 / (np.sqrt(s * D) * _ratio(np.sqrt(s / D) * r0))

    exact = talbot(lambda s: k0 * c / (s * (1 + 2 * k0 * k_bar(s))), T)
    errs = []
    for N in (256, 512, 1024, 2048):
        J = oracle_ie.cylinder_flux(np.zeros(N + 1), T / N, k0=k0, c_ox=c, c_red=0.0, D_ox=D,
                                    D_red=D, r0=r0,
                                    law=integral_equation.butler_volmer_law(0.5))  # fmt: skip
        assert J[0] == pytest.approx(k0 * c, rel=1e-14, abs=0)
        errs.append(abs(J[-1] / exact - 1))
    ratios = np.array(errs[:-1]) / np.array(errs[1:])
    assert np.all((ratios > 1.8) & (ratios < 2.3)), ratios
    assert errs[-1] <= 2e-5


# ---------------------------------------------------------------- cylinder_cv


def _case():
    """The `cylinder_cv` golden case (parameters from the Soft Potato capture table) and its
    grid."""
    case = fixtures.cap.CASES["cylinder_cv"]
    return case, fixtures.cap.output_times(case)


@pytest.mark.slow
def test_cylinder_oracle_self_convergence():
    """On `cylinder_cv`: N = 8 000, 16 000, 32 000 converge at order 1.5 (ratio 2.83 per
    halving; the semi-derivative of the piecewise-linear u's O(h²) error is O(h^1.5)), and
    32 000 is within 1·10⁻⁵ of 16 000 past the first bin (measured 7.4·10⁻⁶ and 2.7·10⁻⁶,
    ratio 2.76; the 32 000-step oracle's own error is 1.5·10⁻⁶ of i_p against the Richardson
    extrapolation of 32 000 and 64 000 steps)."""
    case, t = _case()
    ref = {n: oracle_ie.reference(case.model, case.electrode, case.wave, t, n)
           for n in (8_000, 16_000, 32_000)}  # fmt: skip
    d1 = oracle_ie.error(ref[8_000], ref[16_000])[0]
    d2 = oracle_ie.error(ref[16_000], ref[32_000])[0]
    assert d2 <= 1e-5
    assert 2.5 <= d1 / d2 <= 3.2


@pytest.mark.slow
def test_cylinder_cv_core_against_the_oracle_fixture_cross_check():
    """Primary check, oracle first.

    Primary: core at the strict preset against the cylinder oracle ≤ 2·10⁻⁵ of i_p,
    sweep-averaged, first bin excluded (measured 2.0·10⁻⁶; default 1.1·10⁻⁵ ≤ 5·10⁻⁵).
    Cross-check: the sampled core against the frozen Soft Potato curve ≤ 3·10⁻⁴ of i_p plus
    the fixture's own error, read from its header (measured 4.8·10⁻⁴ against 7.6·10⁻⁴).
    Printed: the sampled oracle against the fixture (informational).
    """
    case, t = _case()
    ref = oracle_ie.reference(case.model, case.electrode, case.wave, t)
    strict, _ = oracle_ie.error(engine.run(case.model, case.electrode, case.wave, t_eval=t,
                                           numerics=STRICT).current, ref)  # fmt: skip
    default, _ = oracle_ie.error(engine.run(case.model, case.electrode, case.wave, t_eval=t,
                                            numerics=DEFAULT).current, ref)  # fmt: skip
    header, frozen = fixtures.read_fixture("cylinder_cv")
    own = float(header["own_error_max_rel_ip"])
    fx = frozen["current_A"].to_numpy()
    sampled = engine.run(case.model, case.electrode, case.wave, t_eval=t, numerics=STRICT,
                         Cdl_F=case.Cdl_F, average=False).current  # fmt: skip
    dev = float(np.max(np.abs(sampled - fx)) / np.max(np.abs(fx)))
    tn, J, area = oracle_ie.cylinder_node_flux(case.model, case.electrode, case.wave)
    i_or = -case.model.n * integral_equation.FARADAY * area * np.interp(t, tn, J)
    dev_or = float(np.max(np.abs(i_or - fx)) / np.max(np.abs(fx)))
    print(f"cylinder_cv: core vs oracle {strict:.2e} (default {default:.2e}); core vs fixture "
          f"{dev:.2e} <= {GOLDEN_TOL:g} + own_error_max_rel_ip {own:.2e}; oracle vs fixture "
          f"{dev_or:.2e}")  # fmt: skip
    assert strict <= 2e-5
    assert default <= 5e-5
    assert dev <= GOLDEN_TOL + own
