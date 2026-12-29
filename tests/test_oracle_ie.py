"""Integral-equation oracle: self-tests, then the cases H1–H3 and B9/H4 (labels used in the
test names).

Self-tests (closed forms): the product-integration weights are exact on constant and linear
J; a potential step under Butler–Volmer has J = (k_f c_O* − k_b c_R*)·erfcx(H√t),
H = k_f/√D_O + k_b/√D_R (the Laplace solution of the semi-integral relation at constant k_f,
k_b), whose fast-kinetics limit is Cottrell's c*√(D/(πt)); Nicholson 1965 Table I (read on
the rendered PDF, p. 1353) through the working-curve generator.

H cases ("strict" = rtol 1e-10, mesh_refine 4, not the Strict preset): every error is
max |Δi|/|i_p| over output bins ≥ oracle_ie.FIRST_BIN, i.e. **the first output bin is
excluded** on both sides; its error is reported, not asserted.

Sphere: the kernel's smooth term is exact on piecewise-linear J; a potential step
at constant k_f, k_b (equal D) meets its Laplace closed form, whose diffusion limit is
Compton 2014 eq. 4.71; a 1 m sphere is the plane. B9/H4 and the two radial golden
cases (`radial_marcus`, `radial_ru`): oracle first, the frozen fixture as a cross-check.
"""

import math
import os
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.special import erfcx

from echemlab import deltaep, engine, fit, integral_equation, io, series
from echemlab.params import Chemistry, Electrode, Numerics, Waveform

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle_ie  # noqa: E402
import test_softpotato_fixtures as fixtures  # noqa: E402
from test_deltaep import NICHOLSON_TABLE_I  # noqa: E402

STRICT = Numerics(engine="native", rtol=1e-10, mesh_refine=4.0)  # "strict" (not the Strict preset)
DEFAULT = Numerics(engine="native")
PLANAR = Electrode(geometry="planar", area_mm2=7.07)
SERIES = Path(__file__).resolve().parents[1] / "examples" / "synthetic_scan_rate_series"


# ---------------------------------------------------------------- self-tests
def test_weights_are_exact_on_piecewise_linear_flux():
    """Σ weights·J reproduces (1/√π)∫J(τ)(t−τ)^(−1/2)dτ exactly for J = 1 and J = τ."""
    N, h = 200, 0.01
    a, L = integral_equation.weights(N, h)
    t = np.arange(N + 1) * h
    for J, exact in ((np.ones(N + 1), 2 * np.sqrt(t)), (t, (4 / 3) * t**1.5)):
        semi = [L[n] * J[0] + a[n - 1 :: -1][:n] @ J[1 : n + 1] for n in range(1, N + 1)]
        assert np.allclose(semi, exact[1:] / math.sqrt(math.pi), rtol=1e-12, atol=0)


def _step(k0, eta, c_ox, c_red, D_ox, D_red, N, T=1.0):
    """IE flux and the closed form at a constant n f η (cm, s, mol units)."""
    t = np.linspace(0.0, T, N + 1)
    J = integral_equation.flux(np.full(N + 1, eta), T / N, k0=k0, alpha=0.5, c_ox=c_ox,
                               c_red=c_red, D_ox=D_ox, D_red=D_red)  # fmt: skip
    kf, kb = k0 * math.exp(-0.5 * eta), k0 * math.exp(0.5 * eta)
    H = kf / math.sqrt(D_ox) + kb / math.sqrt(D_red)
    return t, J, (kf * c_ox - kb * c_red) * erfcx(H * np.sqrt(t))


def test_potential_step_matches_butler_volmer_closed_form():
    """Quasi-reversible step, unequal D, both species in the bulk: J within 2·10⁻⁶ of J(0)
    away from the start (t ≥ 0.1 T; measured 3.6·10⁻⁷ at N = 4000)."""
    t, J, exact = _step(1e-3, 0.0, 1e-6, 0.3e-6, 1e-5, 2e-5, 4000)
    late = t >= 0.1
    assert np.max(np.abs(J - exact)[late]) <= 2e-6 * abs(exact[0])


def test_cottrell_normalisation():
    """Fast kinetics (H√T = 173): J·√(πt)/(c*√D) = 1 within 1·10⁻³ for t ≥ 0.1 s (the
    closed form sits 5·10⁻⁴ from Cottrell there; the IE 1·10⁻⁴ from the closed form)."""
    c, D = 1e-6, 1e-5
    t, J, exact = _step(1e-2, -8.0, c, 0.0, D, D, 16000)
    late = t >= 0.1
    assert np.max(np.abs(J / exact - 1)[late]) <= 2e-4
    assert np.max(np.abs(J * np.sqrt(np.pi * t) / (c * math.sqrt(D)) - 1)[late]) <= 1e-3


def test_working_curve_reproduces_nicholson_table_i():
    """The IE generator in Nicholson's conditions: every printed pair within 1.6 mV (as the
    simulated curve before it, 0–1.55 mV below the print). Its wall time is
    test_working_curve_is_fast's, selected apart."""
    curve = integral_equation.working_curve(0.5, 6.5 / deltaep.f_over(), -0.141, None,
                                            deltaep.PSI_LOG10)  # fmt: skip
    for psi, mv in NICHOLSON_TABLE_I.items():
        sim = np.interp(math.log10(psi), curve["log10_param"], curve["n_dEp_V"])
        assert sim * 1e3 == pytest.approx(mv, abs=1.6), psi
        assert sim * 1e3 < mv, psi  # below the print, as every converged solver found


@pytest.mark.skipif(not os.environ.get("ECHEMLAB_PERF"), reason="set ECHEMLAB_PERF=1 to time")
def test_working_curve_is_fast():
    """Nicholson's working curve in ≤ 1 s (target 0.5 s; measured 0.23 s). A wall-clock
    bound, so it runs only when selected (ECHEMLAB_PERF=1, an unloaded machine), never as
    a correctness test inside a parallel suite."""
    t0 = time.perf_counter()
    integral_equation.working_curve(0.5, 6.5 / deltaep.f_over(), -0.141, None, deltaep.PSI_LOG10)
    assert time.perf_counter() - t0 <= 1.0


def test_start_transient_lowers_the_order_to_one_and_a_half():
    """With the surface out of equilibrium at t = 0 the
    start error stays in the convolution history, so even at t = T the error falls as
    h^1.5, not h²: the unequal-D step of test_potential_step_matches_butler_volmer_closed_form
    at N = 500…4000 gives ratios → 2^1.5 = 2.83 (measured 2.84, 2.83, 2.83; a second-order
    method would give 4). Callers that extrapolate must use 1.5 for such starts."""
    errs = []
    for N in (500, 1000, 2000, 4000):
        _, J, exact = _step(1e-3, 0.0, 1e-6, 0.3e-6, 1e-5, 2e-5, N)
        errs.append(abs(J[-1] - exact[-1]) / abs(exact[0]))
    ratios = np.array(errs[:-1]) / np.array(errs[1:])
    assert np.all((ratios > 2.6) & (ratios < 3.1)), ratios


def test_oracle_bins_are_built_apart_from_the_engine(monkeypatch):
    """The oracle's bins and averages share no code with
    the core's acquisition (surface._interval_average): with it disabled the oracle still
    answers, and the same as before."""
    chem, el, wave, t = _truth_case()
    before = oracle_ie.reference(chem, el, wave, t, 2000)

    def boom(*args, **kwargs):
        raise AssertionError("the oracle used the engine's bins")

    monkeypatch.setattr(integral_equation.surface, "_interval_average", boom)
    after = oracle_ie.reference(chem, el, wave, t, 2000)
    assert np.array_equal(before, after)


def _irregular(wave, n=400, seed=7):
    """Sorted output times on [0, T], irregular, none on the vertex: bins cross it."""
    T = integral_equation.surface.duration(wave)
    rng = np.random.default_rng(seed)
    inner = np.sort(rng.uniform(0.0, T, n - 2))
    return np.concatenate([[0.0], inner, [T]])


def test_oracle_bin_average_is_exact_on_irregular_bins_across_a_vertex():
    """The oracle's bins on an irregular grid: edges at the midpoints of neighbouring
    distinct times, the first and last time closing the ends, a repeated time one value;
    the average of a piecewise-linear J = |t − t_v| (kink on a node, inside a bin) equals
    its closed-form integral over each bin to 1e-12."""
    t_nodes = np.linspace(0.0, 2.0, 2001)
    tv = 1.0  # a node
    J = np.abs(t_nodes - tv)
    t_out = np.array([0.0, 0.13, 0.5, 0.97, 1.0137, 1.0137, 1.4, 2.0])

    def prim(x):
        return np.where(x < tv, tv * x - x**2 / 2, tv**2 / 2 + (x - tv) ** 2 / 2)

    ts = np.unique(t_out)
    mid = 0.5 * (ts[1:] + ts[:-1])
    lo, hi = np.concatenate([[ts[0]], mid]), np.concatenate([mid, [ts[-1]]])
    exact = (prim(hi) - prim(lo)) / (hi - lo)
    exact = exact[np.searchsorted(ts, t_out)]
    assert lo[4] < tv < hi[4]  # one bin straddles the kink
    got = oracle_ie.bin_average(t_out, t_nodes, J)
    assert np.allclose(got, exact, rtol=0, atol=1e-12)


def test_oracle_single_output_time_is_sampled():
    """One distinct output time (once or repeated) has no interval; the
    oracle samples J there, as the core does, instead of returning NaN."""
    t_nodes = np.linspace(0.0, 1.0, 11)
    J = 2.0 * t_nodes
    for t_out in ([0.55], [0.55, 0.55]):
        assert np.allclose(oracle_ie.bin_average(t_out, t_nodes, J), 1.1, rtol=1e-12)
    chem, el, wave, _ = _truth_case()
    i = oracle_ie.reference(chem, el, wave, [5.0, 5.0], 500)
    assert np.all(np.isfinite(i)) and i[0] == i[1] and i[0] != 0.0


def test_core_against_oracle_on_irregular_bins_across_the_vertex():
    """The TRUTH couple on an irregular 400-point grid (no time on the vertex, so bins straddle
    it): the core at the default preset within 5·10⁻⁵ of i_p of the oracle past the first
    bin (measured 2.0·10⁻⁵), the bins now built independently on each side."""
    chem, el, wave, _ = _truth_case()
    t = _irregular(wave)
    ref = oracle_ie.reference(chem, el, wave, t)
    err, _ = oracle_ie.error(engine.run(chem, el, wave, t_eval=t, numerics=DEFAULT).current, ref)
    assert err <= 5e-5


def test_deltaep_solution_curve_is_the_generator():
    """deltaep's solution curve is the IE generator's, not a simulation."""
    deltaep.solution_curve.cache_clear()
    args = (0.5, 0.3, -0.3)
    a = deltaep.solution_curve(*args)
    b = integral_equation.working_curve(*args, None, deltaep.PSI_LOG10)
    assert np.array_equal(a.to_numpy(), b.to_numpy(), equal_nan=True)


def test_refuses_what_it_does_not_model():
    """Nernst, EC, a cylinder and a step are refused, not answered wrongly (the sphere and
    hemisphere are modelled)."""
    chem = Chemistry(kinetics="butler_volmer")
    wave = Waveform()
    t = np.linspace(0, 1, 11)
    bad = [
        (replace(chem, kinetics="nernst"), PLANAR, wave),
        (replace(chem, mechanism="EC"), PLANAR, wave),
        (chem, Electrode(geometry="cylinder"), wave),
        (chem, PLANAR, Waveform(technique="CA")),
    ]
    for c, el, w in bad:
        with pytest.raises(ValueError):
            integral_equation.current(c, el, w, t, 100)


@pytest.mark.parametrize("n_start, n_vertex", [(0.15, -0.3), (-0.05, -0.4), (-0.15, 0.3),
                                               (0.05, 0.4), (0.0, -0.3)])  # fmt: skip
def test_start_equilibrium_is_nernstian_on_either_side_of_e_half(n_start, n_vertex):
    """The working curve's start is in Nernstian
    equilibrium with n_start, c_O*/c_R* = exp(f·n_start), the larger 1, on either side of
    E_1/2 and for either sweep direction. (A reducing start past E_1/2
    (n_start = −0.05 V → −0.4 V) once gave c_O = 1, c_R = 0.143: the species swapped.)"""
    f = deltaep.f_over()
    c_ox, c_red = integral_equation.start_equilibrium(n_start, f)
    assert max(c_ox, c_red) == 1.0
    assert c_ox / c_red == pytest.approx(math.exp(f * n_start), rel=1e-12)


def test_far_side_start_has_no_start_transient():
    """A reducing sweep from n_start = −0.05 V (past E_1/2), fast
    Butler–Volmer, bulk from start_equilibrium: the current starts at zero (|i| at the first
    flux node ≤ 1e-6 of the peak; measured 0). With a swapped bulk the start would be
    a cathodic spike larger than the peak."""
    f = deltaep.f_over()
    n_start, n_vertex = -0.05, -0.4
    c_ox, c_red = integral_equation.start_equilibrium(n_start, f)
    chem = Chemistry(E0=0.0, D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5, c_ox_mM=c_ox, c_red_mM=c_red,
                     kinetics="butler_volmer", k0_cm_s=1.0)  # fmt: skip
    wave = Waveform(E_start=n_start, E_vertex=n_vertex, scan_rate_V_s=1.0)
    t = np.linspace(0.0, 0.7, 701)
    i = integral_equation.current(chem, PLANAR, wave, t, 2000, average=False)
    assert abs(i[0]) <= 1e-6 * np.max(np.abs(i))


@pytest.mark.parametrize("el, kinetics", [(PLANAR, "butler_volmer"),
                                           (Electrode(geometry="sphere"), "butler_volmer"),
                                           (Electrode(geometry="sphere"), "marcus")])  # fmt: skip
def test_vanishing_ru_is_the_ru_free_solution(el, kinetics):
    """R_u = 1 nΩ through the Newton branch equals the linear R_u = 0 branch (plane; sphere
    with Butler–Volmer and with the Marcus table)."""
    chem = Chemistry(kinetics=kinetics, k0_cm_s=3e-3, lambda_eV=0.5)
    wave = Waveform()
    t = np.linspace(0, 2 / wave.scan_rate_V_s * abs(wave.E_vertex - wave.E_start), 201)
    i0 = integral_equation.current(chem, el, wave, t, 1000)
    i1 = integral_equation.current(replace(chem, Ru_ohm=1e-9), el, wave, t, 1000)
    assert np.max(np.abs(i1 - i0)) <= 1e-9 * np.max(np.abs(i0))


@pytest.mark.parametrize("kinetics", ["marcus", "butler_volmer"])
def test_newton_behind_a_large_ru_converges_from_the_first_node(kinetics):
    """5 µm sphere, λ = 0.1 eV, R_u = 1 GΩ, E_start = −0.5 V, k⁰ = 0.01
    cm/s, bulk O only. The plain Newton jumped between the clamped branches of the Marcus
    table and spent its 50 iterations at t = 0; the safeguarded one keeps a sign-changing
    bracket. Marcus J₀ = 1.88656993005·10⁻⁹ mol cm⁻² s⁻¹ (from a bracketed solve); the
    residual of the step equation ≤ 1·10⁻¹² of J₀ for both laws; the whole CV runs."""
    chem = Chemistry(kinetics=kinetics, lambda_eV=0.1, Ru_ohm=1e9, k0_cm_s=0.01)
    el = Electrode(geometry="sphere", radius_um=5.0)
    wave = Waveform(E_start=-0.5, E_vertex=0.5)
    f = chem.n * integral_equation.F_RT
    gain = f * chem.n * integral_equation.FARADAY * el.area_m2 * 1e4 * chem.Ru_ohm
    if kinetics == "marcus":
        law = integral_equation.marcus_law(integral_equation._marcus_table(chem, wave))
    else:
        law = integral_equation.butler_volmer_law(chem.alpha)
    e0 = f * (wave.E_start - chem.E0)
    J = integral_equation.flux(np.full(2, e0), 1e-3, k0=chem.k0_cm_s, alpha=chem.alpha,
                               c_ox=1e-6, c_red=0.0, D_ox=chem.D_ox_cm2_s,
                               D_red=chem.D_red_cm2_s, gain=gain, r0=5e-4, law=law)  # fmt: skip
    kf, kb, _, _ = law(e0 + gain * J[0])
    assert abs(chem.k0_cm_s * (kf * 1e-6 - kb * 0.0) - J[0]) <= 1e-12 * abs(J[0])
    if kinetics == "marcus":
        assert J[0] == pytest.approx(1.88656993005e-9, rel=1e-10, abs=0)
    t = np.linspace(0, integral_equation.surface.duration(wave), 101)
    i = integral_equation.current(chem, el, wave, t, 400)
    assert np.all(np.isfinite(i))


def test_newton_never_accepts_an_overflowed_residual():
    """Butler–Volmer, planar, R_u = 1 GΩ, CV +0.5 → −0.5 V, 400
    steps. With e^(αnfη) overflowing, inf ≤ NEWTON_RES·inf passed as converged on 399 of
    401 nodes: peak 6.8e-5 A, where the drop i·R_u cannot exceed the 0.5 V window. Now
    |i|·R_u ≤ 1 V and the peak is 7.38763e-10 A to 1e-5 (N = 1600 and 6400 give 7.38762e-10;
    a patched earlier code gave 7.3503e-10, through its own sign fallback)."""
    chem = Chemistry(kinetics="butler_volmer", Ru_ohm=1e9, k0_cm_s=0.01)
    wave = Waveform(E_start=0.5, E_vertex=-0.5)
    t = np.linspace(0, integral_equation.surface.duration(wave), 401)
    i = integral_equation.current(chem, PLANAR, wave, t, 400)
    assert np.all(np.isfinite(i)) and np.max(np.abs(i)) * chem.Ru_ohm <= 1.0
    assert np.max(np.abs(i)) == pytest.approx(7.38762e-10, rel=1e-5, abs=0)


@pytest.mark.parametrize("eta, x0", [(1600.0, -1e-8), (-400.0, 0.0)])
def test_newton_from_far_starts_returns_a_root(eta, x0):
    """Bulk-only first node (a₀ = 0), Butler–Volmer α = 0.5, gain
    1e10, k⁰ = 0.01 cm/s, c_O* = 1e-6 mol cm⁻³. η = 1600 from J = −1e-8: an overflowing
    k_b at c_R = 0 was taken as g < 0 (a false bracket, returned −1.8e-8); η = −400 from
    0: Newton crept toward the root and spent the 200 iterations. The returned J must
    satisfy the step equation to 1e-12 of its terms."""
    law = integral_equation.butler_volmer_law(0.5)
    k0, c, gain = 0.01, 1e-6, 1e10
    J = integral_equation._newton(law, eta, x0, c, 0.0, 0.0, 0.0, 1.0, 1.0, gain, k0)
    kf, kb, _, _ = law(eta + gain * J)
    assert math.isfinite(J)
    assert abs(k0 * kf * c - J) <= 1e-12 * (abs(k0 * kf * c) + abs(J)) or J == k0 * kf * c


def test_linear_step_survives_an_intermediate_overflow():
    """Butler–Volmer α = 0.5, η = −1400 (k_f = e⁷⁰⁰ at the cap),
    k⁰ = 1e6, b_O = 1e-6, b_R = 0, a₀ = 0, no R_u. k⁰·k_f overflowed before b_O reduced
    it and the linear shortcut returned inf (an earlier code gave 1.0142320547350045e304)."""
    law = integral_equation.butler_volmer_law(0.5)
    J = integral_equation._newton(law, -1400.0, 0.0, 1e-6, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1e6)
    assert J == pytest.approx(1.0142320547350045e304, rel=1e-14, abs=0)


def test_linear_step_that_is_not_representable_raises():
    """The same step with b_O = 1e10: J ≈ 1e320 has no float, so the shortcut raises
    instead of returning inf (the caller would carry it into every later node)."""
    law = integral_equation.butler_volmer_law(0.5)
    with pytest.raises(RuntimeError, match="not representable"):
        integral_equation._newton(law, -1400.0, 0.0, 1e10, 0.0, 0.0, 0.0, 1.0, 1.0, 0.0, 1e6)


# ---------------------------------------------------------------- H1–H3 cases
def _ferro_series_case(name):
    """The validation-fit model on one of its two example series."""
    chem = Chemistry(E0=0.22, kinetics="butler_volmer", k0_cm_s=3e-3, D_ox_cm2_s=6.5e-6,
                     D_red_cm2_s=6.5e-6)  # fmt: skip
    raw = (SERIES / name).read_bytes()
    df = io.read_numeric_table(raw)
    E = df.iloc[:, 0].to_numpy(float)
    rate, _ = io.detect_scan_rate(raw, name, None, E)
    wave = Waveform(technique="CV", E_start=0.6, E_vertex=-0.2, scan_rate_V_s=rate)
    p = fit._prepare(fit.Sweep(name, E, df.iloc[:, 1].to_numpy(float) * 1e-6, wave))
    return chem, PLANAR, wave, p.t


def _truth_case():
    """The TRUTH couple on its CV (0.5 → −0.5 → 0.5 V at 0.1 V/s), 1001 points."""
    chem = Chemistry(kinetics="butler_volmer", k0_cm_s=2e-3, D_ox_cm2_s=7e-6, D_red_cm2_s=7e-6)
    wave = Waveform(technique="CV", scan_rate_V_s=0.1)
    return chem, PLANAR, wave, np.linspace(0.0, integral_equation.surface.duration(wave), 1001)


H1_CASES = {
    "ferro 50 mV/s": lambda: _ferro_series_case("ferro_50mVs.txt"),
    "ferro 500 mV/s": lambda: _ferro_series_case("ferro_500mVs.txt"),
    "TRUTH": _truth_case,
}


def test_oracle_self_convergence():
    """N = 16 000 against 32 000 on the TRUTH couple: ≤ 1·10⁻⁶ of i_p past the first bin
    (measured 9.3·10⁻⁸; 8.8·10⁻⁷ on the 50 mV/s series)."""
    chem, el, wave, t = _truth_case()
    ref = oracle_ie.reference(chem, el, wave, t)
    err, _ = oracle_ie.error(oracle_ie.reference(chem, el, wave, t, 16_000), ref)
    assert err <= 1e-6


@pytest.mark.slow
@pytest.mark.parametrize("name", list(H1_CASES))
def test_h1_core_against_oracle(name):
    """H1: native core at strict ≤ 2·10⁻⁵ of i_p (measured 1.3·10⁻⁶); at the default preset
    ≤ 5·10⁻⁵, the default accuracy (measured 2.0–2.1·10⁻⁵ on box1Y with the sweep's
    first-step cap; 4.1–4.6·10⁻⁵ without it). First output
    bin excluded (oracle_ie.FIRST_BIN); its error, 1·10⁻⁷–2·10⁻⁶, is not asserted."""
    chem, el, wave, t = H1_CASES[name]()
    ref = oracle_ie.reference(chem, el, wave, t)
    strict, _ = oracle_ie.error(engine.run(chem, el, wave, t_eval=t, numerics=STRICT).current,
                                ref)  # fmt: skip
    default, _ = oracle_ie.error(engine.run(chem, el, wave, t_eval=t, numerics=DEFAULT).current,
                                 ref)  # fmt: skip
    assert strict <= 2e-5
    assert default <= 5e-5


@pytest.mark.slow
def test_h2_core_behind_ru_against_oracle():
    """H2: the 50 mV/s series behind R_u = 50 Ω (C_dl = 0), core strict ≤ 2·10⁻⁵ of i_p against the
    IE with a scalar Newton per step (measured 1.3·10⁻⁶; default 2.1·10⁻⁵ ≤ 5·10⁻⁵). First
    output bin excluded."""
    chem, el, wave, t = _ferro_series_case("ferro_50mVs.txt")
    chem = replace(chem, Ru_ohm=50.0)
    ref = oracle_ie.reference(chem, el, wave, t)
    strict, _ = oracle_ie.error(engine.run(chem, el, wave, t_eval=t, numerics=STRICT).current,
                                ref)  # fmt: skip
    default, _ = oracle_ie.error(engine.run(chem, el, wave, t_eval=t, numerics=DEFAULT).current,
                                 ref)  # fmt: skip
    assert strict <= 2e-5
    assert default <= 5e-5


# ---------------------------------------------------------------- CA behind R_u (F7)
F7_T = 0.05  # s: the oracle's uniform step (1.6 µs at 32 000) resolves R_u·C = 0.5 ms
F7_RU, F7_CDL = 50.0, 1e-5  # H2's R_u; τ = R_u·C_dl = 0.5 ms
F7_CASES = {  # E_step (V; E_start 0.6, E⁰ 0.22) and C_dl (F)
    "limiting, C_dl 0": (-0.2, 0.0),
    "limiting, C_dl 10 µF": (-0.2, F7_CDL),
    "kinetic, C_dl 0": (0.15, 0.0),
    "kinetic, C_dl 10 µF": (0.15, F7_CDL),
}


def test_f7_oracle_without_faradaic_current_is_an_rc_circuit():
    """The oracle's Kirchhoff part alone: a step 0.9 → 0.8 V far from E⁰ = 0.22 V (i_F ~
    1e-7 of ΔE/R_u) behind 50 Ω with 10 µF is i = (ΔE/R_u)·e^(−t/τ) from rest, within 1e-6
    of ΔE/R_u over 10 τ (the trapezoid's (h/τ)²/12 per τ; h = τ/400)."""
    chem = replace(_ferro_series_case("ferro_50mVs.txt")[0], Ru_ohm=F7_RU)
    tau = F7_RU * F7_CDL
    t, i = oracle_ie.ca_behind_ru(chem, PLANAR, 0.9, 0.8, 10 * tau, F7_CDL, 4000)
    rc = (-0.1 / F7_RU) * np.exp(-t / tau)
    assert i[0] == 0.0
    assert np.max(np.abs(i[1:] - rc[1:])) <= 1e-6 * 0.1 / F7_RU


@pytest.mark.slow
@pytest.mark.parametrize("name", list(F7_CASES))
def test_f7_core_ca_behind_ru_against_oracle(name):
    """F7: CA behind R_u (the 50 mV/s series' couple behind H2's 50 Ω, E_start 0.6 V, 50 ms) against
    the IE oracle with its own Kirchhoff row (`oracle_ie.ca_behind_ru`), 2e-5 of i(t) after
    5 R_u·C_dl (C_dl 0: from 1 ms, past the first samples). The oracle: with C_dl = 0 the
    jump starts it out of equilibrium (order 1.5), so the reference is Richardson
    of 16 000 and 32 000 steps at order 1.5; with C_dl > 0 the start is at rest and smooth,
    32 000 steps, 16 000 within 1e-5 of them (measured 3.9e-6, 5.9e-6). Core at strict
    ≤ 2e-5 on Radau and BDF (measured 2.1e-7–1.8e-6, BDF alike); at the default
    preset ≤ 5e-5, the default accuracy (measured 1.0e-5–2.2e-5: the limiting step with
    C_dl misses 2e-5 at default only: strict passes, default stated)."""
    from echemlab import solution

    E_step, cdl = F7_CASES[name]
    chem = replace(_ferro_series_case("ferro_50mVs.txt")[0], Ru_ohm=F7_RU)
    t32, i32 = oracle_ie.ca_behind_ru(chem, PLANAR, 0.6, E_step, F7_T, cdl)
    t16, i16 = oracle_ie.ca_behind_ru(chem, PLANAR, 0.6, E_step, F7_T, cdl, 16_000)
    h = t32[1]
    start = max(5 * F7_RU * cdl, 1e-3)
    k32 = np.unique(np.round(np.geomspace(start, F7_T, 40) / (2 * h)).astype(int) * 2)
    tq, a, b = t32[k32], i32[k32], i16[k32 // 2]
    if cdl == 0:
        # the reference's own check: Richardson of (8k, 16k) agrees
        # with that of (16k, 32k) within 1e-6 (measured 1.0e-7, 1e-9), the observed order
        # 1.48–1.50
        ref = a + (a - b) / (2**1.5 - 1)
        _, i8 = oracle_ie.ca_behind_ru(chem, PLANAR, 0.6, E_step, F7_T, cdl, 8_000)
        k8 = k32[k32 % 4 == 0]
        a8, b8, c8 = i32[k8], i16[k8 // 2], i8[k8 // 4]
        coarse = b8 + (b8 - c8) / (2**1.5 - 1)
        assert np.max(np.abs(coarse / (a8 + (a8 - b8) / (2**1.5 - 1)) - 1)) <= 1e-6
    else:
        assert np.max(np.abs(b / a - 1)) <= 1e-5
        ref = a
    spec = engine.as_spec(chem)
    wave = Waveform("CA", E_start=0.6, E_step=E_step, duration_s=F7_T)
    times = np.concatenate([[0.0], tq])
    for integ in ("Radau", "BDF"):
        for num, bound in ((STRICT, 2e-5), (DEFAULT, 5e-5)):
            sim = solution.simulate(spec, PLANAR, wave, times, cdl, num, _integrator=integ)
            assert np.max(np.abs(sim.current[1:] / ref - 1)) <= bound, (integ, num)


@pytest.mark.slow
def test_h3_working_curve_against_core_strict():
    """H3: the IE working curve (28 ψ, Nicholson's conditions) against the core at strict on
    the same output grid: ΔE_p within 0.015 mV wherever either has both peaks (measured
    0.0025 mV), and the same ψ without a reverse peak on both (the 9 lowest: no reverse
    peak in this window). Both start in equilibrium with E_start (the generator's
    choice), so there is no start transient and no first-bin question."""
    f = deltaep.f_over()
    n_start, n_vertex = 6.5 / f, -0.141
    curve = integral_equation.working_curve(0.5, n_start, n_vertex, None, deltaep.PSI_LOG10)
    wave = Waveform(E_start=n_start, E_vertex=n_vertex, scan_rate_V_s=1.0)
    scale = math.sqrt(math.pi * 1e-5 * f)  # k⁰ (cm/s) per unit ψ at D = 1e-5, v = 1
    c_ox, c_red = integral_equation.start_equilibrium(n_start, f)  # as the curve
    core = []
    for lp in deltaep.PSI_LOG10:
        chem = Chemistry(D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5, c_ox_mM=c_ox, c_red_mM=c_red,
                         kinetics="butler_volmer", k0_cm_s=10**lp * scale)  # fmt: skip
        sim = engine.run(chem, Electrode(area_mm2=1.0), wave, numerics=STRICT)
        core.append(series.peaks(sim.time, sim.potential, sim.current, wave, "nicholson")["dEp_V"])
    ie_dep = curve["n_dEp_V"].to_numpy(float)
    core = np.array(core)
    assert np.array_equal(np.isnan(core), np.isnan(ie_dep))
    assert np.isfinite(core).sum() == 19
    assert np.nanmax(np.abs(core - ie_dep)) <= 0.015e-3


# ---------------------------------------------------------------- sphere
GOLDEN_TOL = 3e-4  # of i_p: 2.0 against a Soft Potato fixture, plus its own error


@pytest.mark.parametrize("a", [0.3, 3.0, 30.0])
def test_sphere_weights_are_exact_on_piecewise_linear_flux(a):
    """The weights of g(s) = a·erfcx(a√s) reproduce ∫g(t − τ)J(τ)dτ to rounding for J = 1
    (closed form (erfcx(a√t) − 1)/a + 2√(t/π)) and J = τ (quadrature in √s)."""
    N, h = 300, 1e-3
    c, cL = integral_equation.sphere_weights(N, h, a)
    t = np.arange(N + 1) * h
    ones = np.array([cL[n] + c[:n].sum() for n in range(1, N + 1)])
    g0 = (erfcx(a * np.sqrt(t[1:])) - 1) / a + 2 * np.sqrt(t[1:] / math.pi)
    assert np.max(np.abs(ones - g0)) <= 1e-13 * np.max(g0)  # g0 cancels to ~3e-14 at a = 0.3
    lin = np.array([c[n - 1 :: -1][:n] @ t[1 : n + 1] for n in range(1, N + 1)])
    exact = [quad(lambda q, tn=tn: a * erfcx(a * q) * (tn - q * q) * 2 * q, 0, math.sqrt(tn),
                  epsabs=1e-16, epsrel=1e-14)[0] for tn in t[1:]]  # fmt: skip
    assert np.max(np.abs(lin - exact)) <= 1e-14 * np.max(exact)


def _sphere_step_weights_by_quad(m, h, a):
    """(left, right) weight of g on step m by adaptive quadrature in σ = √s (reference)."""
    lo, hi = math.sqrt((m - 1) * h), math.sqrt(m * h)
    pts = [p / a for p in (0.25, 0.5, 1.0, 2.0, 4.0, 8.0) if lo < p / a < hi] or None
    out = []
    for hat in (lambda q: (q * q - (m - 1) * h) / h, lambda q: (m * h - q * q) / h):
        out.append(quad(lambda q, hat=hat: a * erfcx(a * q) * 2 * q * hat(q), lo, hi,
                        points=pts, epsabs=0, epsrel=1e-13, limit=500)[0])  # fmt: skip
    return out


@pytest.mark.parametrize("a_sqrt_h", [1e-3, 0.1, 1.0, 10.0, 31.6, 100.0, 1e3, 1e4, 1e6])
def test_sphere_weights_hold_over_a_broad_range_of_a_sqrt_h(a_sqrt_h):
    """The sphere's g weights, and the combined current-node weight
    a₀ − c₀ the step solves with, against adaptive quadrature over a√h = 10⁻³ … 10⁶ (h =
    10 ms; a√h = √(Dh)/r₀ is 30 at D = 10⁻⁵ cm²/s, r₀ = 0.1 µm). One fixed 12-point rule
    on the first step lost 1.7·10⁻³ of a₀ − c₀ at a√h = 31.6 and 10 % at 100: the narrow
    transition at √s ≈ 1/a. Bounds: c 1·10⁻¹² relative; a₀ − c₀, which cancels as a√h
    grows (it tends to a₀/(a√h)·const), 1·10⁻¹³·max(1, a√h) relative."""
    N, h = 6, 1e-2
    a = a_sqrt_h / math.sqrt(h)
    c, cL = integral_equation.sphere_weights(N, h, a)
    pa, pL = integral_equation.weights(N, h)
    left, right = zip(*[(0.0, 0.0)] + [_sphere_step_weights_by_quad(m, h, a)
                                       for m in range(1, N + 2)])  # fmt: skip
    left, right = np.array(left), np.array(right)
    c_ref, cL_ref = left[: N + 1] + right[1 : N + 2], left[: N + 1]
    assert np.all(np.abs(c / c_ref - 1) <= 1e-12)
    assert np.all(np.abs(cL[1:] / cL_ref[1:] - 1) <= 1e-12)
    w0, w0_ref = pa[0] - c[0], pa[0] - c_ref[0]
    assert w0 > 0
    assert abs(w0 / w0_ref - 1) <= 1e-13 * max(1.0, a_sqrt_h)


def _sphere_step(k0, eta, r0, N, D=1e-5, c_ox=1e-6, c_red=0.3e-6):
    """IE flux and the closed form of a potential step at a sphere, equal D (cm, s, mol).

    J̄ = (Q/s)/(1 + (k_f + k_b)K̄), K̄ = 1/(√(sD) + D/r₀), Q = k_f c_O* − k_b c_R*, inverts to
    J = Q·(a + H·erfcx((a + H)√t))/(a + H), a = √D/r₀, H = (k_f + k_b)/√D (a = 0: planar).
    """
    t = np.linspace(0.0, 1.0, N + 1)
    J = integral_equation.flux(np.full(N + 1, eta), 1 / N, k0=k0, alpha=0.5, c_ox=c_ox,
                               c_red=c_red, D_ox=D, D_red=D, r0=r0)  # fmt: skip
    kf, kb = k0 * math.exp(-0.5 * eta), k0 * math.exp(0.5 * eta)
    a, H = math.sqrt(D) / r0, (kf + kb) / math.sqrt(D)
    return t, J, _step_closed_form(kf * c_ox - kb * c_red, a, H, t)


def _step_closed_form(Q, a, H, t):
    """J(t) of the sphere step (see _sphere_step)."""
    return Q * (a + H * erfcx((a + H) * np.sqrt(t))) / (a + H)


@pytest.mark.parametrize("r0", [5e-4, 1e-4])
def test_sphere_step_matches_its_closed_form(r0):
    """Sphere step, r₀ = 5 and 1 µm, past t = 0.1 s, relative to J: quasi-reversible at
    E⁰ (N = 4000) ≤ 1·10⁻⁶ (measured 5.7·10⁻⁸ / 2.7·10⁻⁹); fast, n f η = −8 (H√T = 173,
    N = 16 000) ≤ 5·10⁻⁵ (measured 2.1·10⁻⁵ / 4.2·10⁻⁶: the start transient of a fast
    step, as the planar Cottrell test)."""
    for k0, eta, N, tol in ((1e-3, 0.0, 4000, 1e-6), (1e-2, -8.0, 16000, 5e-5)):
        t, J, exact = _sphere_step(k0, eta, r0, N)
        late = t >= 0.1
        assert np.max(np.abs(J / exact - 1)[late]) <= tol, (k0, eta)


@pytest.mark.parametrize("r0", [1e-6, 1e-7, 1e-8])
def test_small_sphere_step_matches_its_closed_form_at_large_a_sqrt_h(r0):
    """End to end: steps at r₀ = 10, 1 and 0.1 nm on N = 1000 (a√h = 100,
    10³, 10⁴), past t = 0.1 s, relative to J, ≤ 1·10⁻⁷ (measured ≤ 4·10⁻⁹; 5.4·10⁻³ with
    the single 12-point rule). The history weights a_m − c_m cancel to ~ε·a²h relative,
    but they multiply a flux whose planar semi-integral is ~c*·a√t, so the surface
    concentration carries only ~ε·a√T·c*: no stable combined kernel is needed here."""
    for k0, eta in ((1e-3, 0.0), (1e-2, -8.0)):
        t, J, exact = _sphere_step(k0, eta, r0, 1000)
        late = t >= 0.1
        assert np.max(np.abs(J / exact - 1)[late]) <= 1e-7, (k0, eta)


def test_sphere_step_closed_form_tends_to_eq_4_71():
    """As H → ∞ the closed form is Compton 2014 eq. 4.71 (p. 94, rendered PDF),
    J = c*D(1/√(πDt) + 1/r₀): within 1·10⁻⁶ at H = 10⁹ (the gap is a/H)."""
    D, r0, c = 1e-5, 5e-4, 1e-6
    t = np.linspace(0.01, 1.0, 100)
    H = 1e9
    cf = _step_closed_form(H * math.sqrt(D) * c, math.sqrt(D) / r0, H, t)
    assert np.max(np.abs(cf / (c * D * (1 / np.sqrt(math.pi * D * t) + 1 / r0)) - 1)) <= 1e-6


def test_a_large_sphere_tends_to_the_plane_as_one_over_r0():
    """Unequal D (each species its own kernel), quasi-reversible CV, r₀ = 1 and 10 m: the
    sphere IE minus the planar IE on the same area is the first-order curvature term,
    ≤ √(DT)/r₀ of i_p and ∝ 1/r₀ (the two scaled gaps agree to 1·10⁻⁵; measured
    0.33·√(DT)/r₀ at both, agreeing to 5·10⁻⁷)."""
    chem = Chemistry(kinetics="butler_volmer", k0_cm_s=3e-3, D_ox_cm2_s=1e-5, D_red_cm2_s=0.5e-5)
    wave = Waveform(scan_rate_V_s=1.0)
    T = integral_equation.surface.duration(wave)
    t = np.linspace(0, T, 201)
    scaled = []
    for r_um in (1e6, 1e7):
        sphere = Electrode(geometry="sphere", radius_um=r_um)
        plane = Electrode(geometry="planar", area_mm2=sphere.area_m2 * 1e6)
        i_s = integral_equation.current(chem, sphere, wave, t, 2000)
        i_p = integral_equation.current(chem, plane, wave, t, 2000)
        gap = np.max(np.abs(i_s - i_p)) / np.max(np.abs(i_p))
        scaled.append(gap * r_um * 1e-4 / math.sqrt(1e-5 * T))  # gap in units of √(DT)/r₀
    assert max(scaled) <= 1.0
    assert scaled[1] == pytest.approx(scaled[0], rel=1e-5)


# B9/H4: a quasi-reversible couple with unequal D (each species its own kernel), 801 points.
B9_CHEM = Chemistry(kinetics="butler_volmer", k0_cm_s=1e-2, D_ox_cm2_s=1e-5, D_red_cm2_s=0.7e-5)
B9_WAVE = Waveform(technique="CV", E_start=0.4, E_vertex=-0.4, scan_rate_V_s=0.1)


def test_sphere_oracle_self_convergence():
    """N = 16 000 against 32 000 on the B9 sphere (5 µm): ≤ 1·10⁻⁶ of i_p past the first
    bin (measured 1.1·10⁻⁷)."""
    el = Electrode(geometry="sphere", radius_um=5.0)
    t = np.linspace(0, integral_equation.surface.duration(B9_WAVE), 801)
    ref = oracle_ie.reference(B9_CHEM, el, B9_WAVE, t)
    err, _ = oracle_ie.error(oracle_ie.reference(B9_CHEM, el, B9_WAVE, t, 16_000), ref)
    assert err <= 1e-6


def _core_vs_oracle(chem, el, wave, t):
    """(strict error, default error, oracle current, strict run) against the oracle."""
    ref = oracle_ie.reference(chem, el, wave, t)
    sim = engine.run(chem, el, wave, t_eval=t, numerics=STRICT)
    strict, _ = oracle_ie.error(sim.current, ref)
    default, _ = oracle_ie.error(engine.run(chem, el, wave, t_eval=t, numerics=DEFAULT).current,
                                 ref)  # fmt: skip
    return strict, default, ref, sim


@pytest.mark.slow
@pytest.mark.parametrize("geometry, r_um", [("sphere", 5.0), ("hemisphere", 10.0)])
def test_b9_h4_core_against_the_sphere_oracle(geometry, r_um):
    """B9/H4: CV, Butler–Volmer, unequal D, core at strict ≤ 2·10⁻⁵ of i_p (measured
    9.8·10⁻⁷ sphere 5 µm, 2.3·10⁻⁷ hemisphere 10 µm); default ≤ 5·10⁻⁵ (measured 1.6·10⁻⁵,
    3.8·10⁻⁶). First output bin excluded (oracle_ie.FIRST_BIN; measured ≤ 8·10⁻⁷ there)."""
    el = Electrode(geometry=geometry, radius_um=r_um)
    t = np.linspace(0, integral_equation.surface.duration(B9_WAVE), 801)
    strict, default, _, _ = _core_vs_oracle(B9_CHEM, el, B9_WAVE, t)
    assert strict <= 2e-5
    assert default <= 5e-5


@pytest.mark.slow
@pytest.mark.parametrize("name", ["radial_marcus", "radial_ru"])
def test_golden_radial_case_oracle_first_fixture_cross_check(name):
    """The golden cases of the radial geometries, oracle first.

    Primary: core at strict against the sphere IE (Marcus through the core's table; BV
    behind R_u = 10⁷ Ω by a scalar Newton per step) ≤ 2·10⁻⁵ of i_p, sweep-averaged, first
    bin excluded (measured 7.8·10⁻⁷ / 9.9·10⁻⁷; default 1.3·10⁻⁵ / 1.5·10⁻⁵ ≤ 5·10⁻⁵).
    Cross-check: the sampled core current against the frozen Soft Potato curve ≤ 3·10⁻⁴ of
    i_p plus the fixture's own error (measured 1.64·10⁻³ against 1.88·10⁻³; 8.4·10⁻⁴
    against 1.1·10⁻³: the gap is Soft Potato's own error, the oracle and the core agree).
    """
    case = fixtures.cap.CASES[name]
    t = fixtures.cap.output_times(case)
    strict, default, _, _ = _core_vs_oracle(case.model, case.electrode, case.wave, t)
    header, frozen = fixtures.read_fixture(name)
    own = float(header["own_error_max_rel_ip"])
    sampled = engine.run(case.model, case.electrode, case.wave, t_eval=t, numerics=STRICT,
                         Cdl_F=case.Cdl_F, average=False).current  # fmt: skip
    fx = frozen["current_A"].to_numpy()
    dev = float(np.max(np.abs(sampled - fx)) / np.max(np.abs(fx)))
    print(f"{name}: oracle {strict:.2e} (default {default:.2e}); fixture {dev:.2e} "
          f"<= {GOLDEN_TOL:g} + own_error_max_rel_ip {own:.2e}")  # fmt: skip
    assert strict <= 2e-5
    assert default <= 5e-5
    assert dev <= GOLDEN_TOL + own
