"""Self-tests of the mixed-model oracle (`tests/oracle_mixed.py`).

Each check is a closed form or an independent route, none of them echem-lab's simulators:

- the product-integration weights against adaptive quadrature of the kernels;
- the oracle imports no echemlab module (its independence is structural);
- plane, solution alone, reversible LSV: Randles–Ševčík π^(1/2)χ_max = 0.4463 and the
  Nicholson–Shain peak position and half-width (Bard, Faulkner & White 3rd ed. eqs. 7.2.20,
  7.2.22, 7.2.24 and Table 7.2.1, read on the PDF, printed pp. 372–373);
- surface alone, Langmuir, Nernstian: i_p = n²F²vAΓ_T/4RT and FWHM 90.6/n mV (B&F 3rd ed.
  eqs. 17.2.14, 17.2.15);
- Frumkin, Nernstian: the whole reversible curve dx_O/dE = nf·x_O x_R/(1 − 2g x_O x_R)
  (Laviron 1974 eqs. 11, 13–14, read on the PDF text), so Ψ_p = (4 − 2g)⁻¹ (eq. 15); the
  kinetic law is Laviron & Roullier 1980 eq. 3 (read on the rendered page);
- E⁰′ dispersion against the Gaussian convolution of Laviron's curve (adaptive quadrature);
- the square with every step fast: one Nernstian couple at Laviron 1980's E_r (eqs. 37, 41);
- Marcus: the table against direct quadrature, the symmetry L(η) − L(−η) = −η, and a fast
  Marcus layer is Laviron's peak;
- sphere and plane, potential step at fixed k_f, k_b: J = k_f c*[γ/β + (1 − γ/β)erfcx(β√t)]
  (derived in `_sphere_step`), whose limits are the steady state and Cottrell;
- coupled linear CA (layer couple, release, partner oxidised) on plane, sphere and cylinder
  against the Laplace-domain closed form inverted by fixed Talbot (the G1 case of
  test_mixed_radial);
- behind R_u (C_dl 0 and > 0): a Nernstian layer against the scalar ODE
  dE_eff/dt = (E − E_eff)/(R_u(Q nf x_O x_R + C_dl)) by solve_ivp;
- mass balance of exchange and dissolution; pure release Γ = Γ₀e^(−k_des t);
- convergence in the step (Richardson) on a coupled nonlinear CV (Frumkin + uptake).
"""

import ast
import math
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, special
from scipy.optimize import brentq

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle_mixed as om  # noqa: E402

F, R, TK = om.FARADAY, om.GAS_CONSTANT, 298.15
NF = F / (R * TK)
A = 1e-6  # m², the planar area of every test (1 mm²)
GT = 1e-10  # mol cm⁻²


def _peak(x, y, sign=1.0):
    """(x, y) at the extremum of y by a parabola through the extreme node and its neighbours."""
    k = int(np.argmax(sign * y))
    y0, y1, y2 = y[k - 1], y[k], y[k + 1]
    d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return x[k] + d * (x[k + 1] - x[k]), y1 - 0.25 * (y0 - y2) * d


def _bins(r, k, t_end=None):
    """(lo, hi, bin averages of i_F) on output times every k nodes up to t_end (the bins
    `bin_average` builds: edges at midpoints, so interior bins span k steps)."""
    t_out = r.t[::k]
    lo, hi = om._bin_edges(t_out)
    avg = r.faradaic(t_out)
    keep = slice(None) if t_end is None else t_out <= t_end
    return lo[keep], hi[keep], avg[keep]


def _cross(x, y, level):
    """The x values where y crosses level (linear interpolation)."""
    s = np.sign(y - level)
    k = np.nonzero(s[:-1] != s[1:])[0]
    return x[k] + (level - y[k]) * (x[k + 1] - x[k]) / (y[k + 1] - y[k])


# ------------------------------------------------------------------ weights, independence


def test_planar_weights_against_quadrature():
    """W_k, L_n of the plane reproduce ∫ hat(τ)(t_n − τ)^(−1/2) dτ/√π for every node."""
    N, h = 12, 0.37
    W, L = om.planar_weights(N, h)
    n = N
    for j in range(n + 1):  # weight on node j at t_n: ∫ of its hat function times the kernel

        def hat(tau, j=j):
            """Hat of node j."""
            return max(0.0, 1 - abs(tau - j * h) / h)

        lo, hi = max(0, j - 1) * h, min(n, j + 1) * h
        val = integrate.quad(
            lambda tau: hat(tau) / math.sqrt(n * h - tau),
            lo,
            hi,
            points=[j * h],
            epsabs=1e-14,
            limit=200,
        )[0] / math.sqrt(math.pi)
        want = L[n] if j == 0 else W[n - j]
        assert abs(want - val) < 1e-11 * max(1.0, abs(val))


def test_nonuniform_planar_weights_against_quadrature():
    """On an irregular grid, w_j reproduce ∫ hat_j(τ)(t_n − τ)^(−1/2) dτ for every node j."""
    rng = np.random.default_rng(3)
    t = np.concatenate([[0.0], np.cumsum(rng.uniform(0.01, 1.0, 15))])
    w = om.nonuniform_planar_weights(t)
    tn = t[-1]
    for j in range(t.size):
        lo = t[j - 1] if j > 0 else t[0]
        hi = t[j + 1] if j < t.size - 1 else t[-1]

        def hat(tau, j=j):
            """Hat of node j on the irregular grid."""
            if tau <= t[j]:
                return 1.0 if j == 0 else (tau - t[j - 1]) / (t[j] - t[j - 1])
            return (t[j + 1] - tau) / (t[j + 1] - t[j])

        val = integrate.quad(
            lambda tau: hat(tau) / math.sqrt(tn - tau),
            lo,
            hi,
            points=[t[j]],
            epsabs=1e-14,
            limit=200,
        )[0]
        assert abs(w[j] - val) < 1e-11 * max(1.0, abs(val))
    # uniform nodes give planar_weights (× √π)
    W, L = om.planar_weights(8, 0.3)
    wu = om.nonuniform_planar_weights(np.linspace(0, 2.4, 9)) / math.sqrt(math.pi)
    assert np.allclose(wu[1:][::-1], W[:8], rtol=1e-12) and wu[0] == pytest.approx(L[8], 1e-12)


def test_graded_nodes_keep_their_windows_and_large_lag_weights():
    """graded_nodes puts h_min where asked (no global stretch); the
    non-uniform weights take h from the nodes, finite at a lag 1e17 times the step; total([])
    is empty."""
    t = om.graded_nodes(1.0, 0.1, [(0.5, 1e-4, 1e-5)])
    k = np.searchsorted(t, 0.5)
    assert t[k] - t[k - 1] <= 1.0001e-5 and t[0] == 0.0 and t[-1] == 1.0
    assert np.all(np.diff(t) > 0) and np.max(np.diff(t)) <= 0.1 * 1.25
    assert np.all(np.isfinite(om.nonuniform_planar_weights(np.array([0.0, 1e-8, 1e9]))))
    r = om.Result(t[:2], t[:2], t[:2], np.zeros(2), np.zeros(2), *(np.zeros((2, 0)),) * 4, 1.0, 1.0)
    assert r.total([]).size == 0


def test_graded_nodes_reproduce_the_uniform_run():
    """A reversible LSV on graded nodes (`graded_nodes`, refined around the peak) equals the
    uniform run on bins to the uniform run's own error (both second order)."""
    v, D, c = 0.1, 1e-5, 1.0
    E, T = om.lsv(0.4, -0.3, v)
    sp = [om.Species("O", D, c), om.Species("R", D, c * math.exp(-NF * 0.4))]
    cp = [om.SolutionCouple("O", "R", 0.0, 1, 1e3, 0.5)]
    r = om.solve(E, T, species=sp, couples=cp, n_steps=8000)
    tn = om.graded_nodes(T, T / 4000, [(0.6 * T, 0.2, T / 16000)])
    assert tn[0] == 0.0 and tn[-1] == pytest.approx(T) and np.all(np.diff(tn) > 0)
    r2 = om.solve(E, T, species=sp, couples=cp, t_nodes=tn)
    t_out = np.linspace(0, T, 701)
    assert om.error(r2.faradaic(t_out), r.faradaic(t_out))[0] < 3e-7  # measured 6.5e-8
    with pytest.raises(ValueError, match="plane only"):
        om.solve(
            E,
            T,
            species=sp,
            couples=cp,
            t_nodes=tn,
            cell=om.Cell(geometry="sphere", area_m2=None, r0_m=1e-5),
        )


@pytest.mark.slow
def test_phase_jump_converges_on_graded_nodes():
    """Phase law (g 4, k_s 100 s⁻¹, 10 mV/s): the jumps are spikes a uniform grid does not
    resolve (16k vs 32k steps differ by 23 % of i_p, measured); nodes refined to h_min around
    the jumps (found on a coarse run) converge at second order: the bin averages move by
    6e-4, then 1.5e-4 of i_p as h_min halves (measured). The recipe the R7 case of
    test_mixed_laws uses."""
    E, T = om.cv(-0.35, 0.35, 0.01)
    lay = om.Layer((om.Couple(0.0, 1, 100.0, 0.5),), GT, beta=4.0)
    coarse = om.solve(E, T, layer=lay, n_steps=4000)
    i = np.abs(coarse.i_F)
    k = np.nonzero((i[1:-1] > i[:-2]) & (i[1:-1] >= i[2:]) & (i[1:-1] > 0.2 * i.max()))[0] + 1
    assert k.size == 2  # one jump per sweep direction
    t_out = np.linspace(0, T, 1401)
    runs = []
    for h_min in (T / 32000, T / 64000, T / 128000):
        tn = om.graded_nodes(T, T / 8000, [(coarse.t[j], 1.0, h_min) for j in k])
        runs.append(om.solve(E, T, layer=lay, t_nodes=tn).faradaic(t_out))
    ip = np.max(np.abs(runs[-1]))
    d1, d2 = (np.max(np.abs(runs[m + 1] - runs[m])[1:]) / ip for m in (0, 1))
    assert d1 / d2 > 3.0 and d2 < 5e-4


@pytest.mark.parametrize("a", [1e-3, 0.3, 5.0, 200.0])
def test_sphere_weights_against_quadrature(a):
    """The erfcx term's weights equal adaptive quadrature over each hat, for a√h ≪ 1 to ≫ 1."""
    N, h = 10, 0.01
    W, L = om.sphere_weights(N, h, a)
    n = N
    for j in range(n + 1):

        def f(tau, j=j):
            """Hat of node j times a·erfcx(a√(t_n − τ))."""
            return (
                max(0.0, 1 - abs(tau - j * h) / h) * a * special.erfcx(a * math.sqrt(n * h - tau))
            )

        lo, hi = max(0, j - 1) * h, min(n, j + 1) * h
        val = integrate.quad(f, lo, hi, points=[j * h], epsabs=0, epsrel=1e-13, limit=200)[0]
        want = L[n] if j == 0 else W[n - j]
        assert abs(want - val) <= 1e-12 * max(abs(val), 1e-300) + 1e-16


def test_total_current_bins_and_single_time():
    """Result.total: faradaic bin average plus C_dl·ΔE_eff/Δt; one distinct output time is
    sampled (the slope of E_eff there), not 0/0."""
    t = np.array([0.0, 1.0, 2.0])
    r = om.Result(
        t,
        t,
        np.array([0.0, 1.0, 3.0]),
        np.zeros(3),
        np.zeros(3),
        np.zeros((3, 0)),
        np.zeros((3, 0)),
        np.zeros((3, 0)),
        np.zeros((3, 0)),
        2.0,
        1.0,
    )
    assert r.total([0.5]) == pytest.approx([2.0])
    assert r.total([1.5, 1.5]) == pytest.approx([4.0, 4.0])
    # bins [0, 1] and [1, 2]: C·ΔE_eff/Δt = 2·1 and 2·2
    assert r.total([0.0, 2.0]) == pytest.approx([2.0, 4.0])


def test_marcus_table_covers_every_couple_sharing_lambda():
    """Two Marcus couples with one λ and E⁰′ 1 V apart: the shared table spans both
    (it must not be sized from the first couple only)."""
    lay = om.Layer(
        (om.Couple(0.0, 1, 10.0, lambda_eV=0.3), om.Couple(1.0, 1, 10.0, lambda_eV=0.3)), GT
    )
    E, T = om.step(0.0, 0.01)
    r = om.solve(E, T, layer=lay, n_steps=2)
    assert np.all(np.isfinite(r.i_F))


def test_capped_exponent_has_zero_partials():
    """Past EXP_CAP a rate factor is frozen, so its E-partial is 0:
    checked against a finite difference on a solution couple at E = 40 V."""
    m = om._Model(
        [om.Species("O", 1e-5, 0.0), om.Species("R", 1e-5, 1.0)],
        [om.SolutionCouple("O", "R", 0.0, 1, 1e-300, 0.5)],
        None,
        (),
        None,
        1e-6,
        om.Cell(),
        (0.0, 0.0),
    )
    c = np.array([0.0, 1.0])
    J, _, _, jac = m.evaluate(40.0, c, np.zeros(0))
    J2, _, _, _ = m.evaluate(40.0 + 1e-6, c, np.zeros(0))
    assert np.allclose(jac[2], (J2 - J) / 1e-6, atol=1e-12) and np.all(jac[2] == 0)


def test_oracle_imports_no_echemlab():
    """Module-level imports are the standard library, NumPy and SciPy; the only deferred
    import is the test-side cylinder kernel (oracle_ie.cylinder_weights), for the cylinder
    only. oracle_ie itself imports echemlab at its module level; cylinder_weights and the
    functions it calls use none of it (read: oracle_ie.py, cylinder section)."""
    for geo, want in (("sphere", 4 * math.pi * 4e-12), ("hemisphere", 2 * math.pi * 4e-12)):
        assert om.Cell(geometry=geo, area_m2=None, r0_m=2e-6).area() == pytest.approx(want)
    assert om.Cell(geometry="cylinder", area_m2=None, r0_m=2e-6, length_m=1e-3).area() == (
        pytest.approx(2 * math.pi * 2e-6 * 1e-3)
    )
    tree = ast.parse(Path(om.__file__).read_text(encoding="utf-8"))
    allowed = {"__future__", "math", "collections", "dataclasses", "numpy", "scipy"}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            mods = [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom):
            mods = [(node.module or "").split(".")[0]]
        else:
            continue
        for mod in mods:
            assert mod != "echemlab"
            if node.col_offset == 0:
                assert mod in allowed, mod
            else:
                assert mod in allowed | {"oracle_ie"}, mod


# ------------------------------------------------------------------ plane, solution alone


def test_randles_sevcik_and_nicholson_shain_reversible_lsv():
    """Reversible LSV at a plane: i_p = 0.4463 nFAc*(nfvD)^(1/2) (B&F 3rd ed. eq. 7.2.20),
    E_p = E_1/2 − 1.109 RT/nF (eq. 7.2.22), |E_p − E_p/2| = 2.20 RT/nF (eq. 7.2.24). The
    start is in equilibrium (R at its Nernst share), so the first bin is clean."""
    v, D, c = 0.1, 1e-5, 1.0
    E_start = 0.4
    for n in (1, 2):
        E, T = om.lsv(E_start, -0.3, v)
        cr = c * math.exp(-n * NF * E_start)
        r = om.solve(
            E,
            T,
            species=[om.Species("O", D, c), om.Species("R", D, cr)],
            couples=[om.SolutionCouple("O", "R", 0.0, n, 1e3, 0.5)],
            n_steps=8000,
        )
        Ep, ip = _peak(r.E, r.i_F, -1.0)
        rs = n * F * A * c * math.sqrt(n * NF * v * D * 1e-4)
        # 0.4463 is π^(1/2)χ_max rounded to 4 digits (0.44629…): 1e-4 covers the rounding
        assert abs(-ip / rs / 0.4463 - 1) < 1e-4
        assert abs(Ep + 1.109 / (n * NF)) < 0.05e-3  # E_1/2 = E⁰′ at equal D
        half = _cross(r.E, r.i_F, 0.5 * ip)
        assert abs((half.max() - Ep) - 2.20 / (n * NF)) < 0.1e-3  # 2.20 printed to 3 digits


# ------------------------------------------------------------------ surface alone
# Nernstian layers are run at k_s ≫ nfv (1e8 s⁻¹, kh ~ 10⁴): the trapezoid rule is A-stable,
# not L-stable, so node rates carry an undamped alternating mode, but the trapezoid charge
# of the node rates is the change of the states exactly; the observation is the bin average
# (as the core reports a sweep), and the references below are exact bin averages,
# Q·Δx_O(E)/Δt for a Nernstian layer (i = Q dx_O/dt). Kinetic lag ~ nfv/k_s: ≤ 1e-6 here.
KS_FAST = 1e8


def _nernst_xo(E, n=1, E0=0.0):
    """Oxidised fraction of a Langmuir couple at equilibrium with E."""
    return 1 / (1 + np.exp(-n * NF * (np.asarray(E, float) - E0)))


def _exact_bins(r, k, x_of_E, Q, t_end):
    """(oracle bin averages, exact Q·Δx_O/Δt on the same bins), bins every k nodes up to
    t_end, the first bin dropped (FIRST_BIN)."""
    lo, hi, avg = _bins(r, k, t_end)
    E_of = lambda tt: np.interp(tt, r.t, r.E)  # noqa: E731 — the programme is linear in t
    ref = Q * (x_of_E(E_of(hi)) - x_of_E(E_of(lo))) / (hi - lo)
    return avg[om.FIRST_BIN :], ref[om.FIRST_BIN :], 0.5 * (lo + hi)[om.FIRST_BIN :]


@pytest.mark.parametrize("n", [1, 2])
def test_laviron_langmuir_nernstian_peak(n):
    """Langmuir layer, k_s ≫ nfv: the reversible curve Q nf v x_O x_R, so i_p =
    n²F²vAΓ_T/4RT at E⁰′ and FWHM 2 ln(3 + 2√2)RT/nF = 90.6/n mV (B&F eqs. 17.2.14–15)."""
    v = 0.1
    E, T = om.cv(-0.3, 0.3, v)
    lay = om.Layer((om.Couple(0.05, n, KS_FAST, 0.5),), GT)
    r = om.solve(E, T, layer=lay, n_steps=16000)
    Q = n * F * A * GT * 1e4
    avg, ref, tm = _exact_bins(r, 2, lambda e: _nernst_xo(e, n, 0.05), Q, T / 2)
    ipth = n * n * F * F * v * A * GT * 1e4 / (4 * R * TK)
    assert np.max(np.abs(avg - ref)) / ipth < 1e-6
    Em = np.interp(tm, r.t, r.E)
    Ep, ip = _peak(Em, avg)
    assert abs(ip / ipth - 1) < 5e-6  # parabola through 3 bins of 2 steps (n 2: 2.8e-6)
    assert abs(Ep - 0.05) < 0.01e-3
    x = _cross(Em, avg, 0.5 * ip)
    assert abs((x.max() - x.min()) - 2 * math.log(3 + 2 * math.sqrt(2)) / (n * NF)) < 0.01e-3
    assert abs((x.max() - x.min()) * n * 1e3 - 90.6) < 0.05  # 90.6 printed to 3 digits


def _frumkin_xo(E, g, E0=0.0):
    """x_O on the Frumkin isotherm with β = λ = g/2 (Laviron–Roullier eq. 3,
    ln(x_O/x_R) = nf(E − E⁰′) − 2(λ − γ)x_R − 2(μ − β)x_O), by brentq; E array or float."""
    out = []
    for e in np.atleast_1d(E):
        t = NF * (float(e) - E0)

        def phi(u, t=t):
            """ln(x_O/x_R) − nf(E − E⁰′) + g·x_R − g·x_O."""
            xo = 1 / (1 + math.exp(-u))
            return u - t + g * (1 - xo) - g * xo

        u = brentq(phi, t - abs(g) - 5, t + abs(g) + 5, xtol=1e-15)
        out.append(1 / (1 + math.exp(-u)))
    return np.array(out)


@pytest.mark.slow
@pytest.mark.parametrize("g", [-1.0, 0.5, 1.0, 1.5])
def test_frumkin_nernstian_curve_and_laviron_1974_eq15(g):
    """Frumkin layer near reversibility: the bin averages are Q·Δx_O/Δt on the isotherm, whose
    derivative dx_O/dE = nf x_O x_R/(1 − 2g x_O x_R) gives Ψ_p = (4 − 2g)⁻¹ at E⁰′ (Laviron 1974
    eq. 15; shift λ − γ + μ − β = 0 with β = λ = g/2)."""
    v = 0.1
    E, T = om.cv(-0.3, 0.3, v)
    lay = om.Layer((om.Couple(0.0, 1, KS_FAST, 0.5),), GT, beta=g / 2, lam=g / 2)
    r = om.solve(E, T, layer=lay, n_steps=16000)
    Q = F * A * GT * 1e4
    avg, ref, tm = _exact_bins(r, 2, lambda e: _frumkin_xo(e, g), Q, T / 2)
    ipth = F * F * v * A * GT * 1e4 / (R * TK * (4 - 2 * g))
    assert np.max(np.abs(avg - ref)) / ipth < 2e-6
    Ep, ip = _peak(np.interp(tm, r.t, r.E), avg)
    # parabola through 3 bins (0.15 mV) of a 15 mV-wide peak at g 1.5: 4.5e-5 measured; the
    # curve check above is the tight one
    assert abs(ip / ipth - 1) < 1e-4
    assert abs(Ep) < 0.01e-3
    xo = 0.5  # the closed form itself at the peak: nf/(4 − 2g)
    assert math.isclose(NF * xo * xo / (1 - 2 * g * xo * xo), NF / (4 - 2 * g), rel_tol=1e-14)


def test_dispersion_is_the_gaussian_convolution_of_laviron():
    """σ_E0 = 30 mV, Nernstian: the charge is Q ∫ N(s; σ) x_O(E − s) ds (Clark & Bowden 1997's
    population), by adaptive quadrature, against the oracle's 40 Gauss–Hermite sites."""
    v, sig = 0.1, 0.03
    E, T = om.cv(-0.35, 0.35, v)
    lay = om.Layer((om.Couple(0.0, 1, KS_FAST, 0.5),), GT, sigma_E0_V=sig, n_hermite=40)
    r = om.solve(E, T, layer=lay, n_steps=8000)
    Q = F * A * GT * 1e4

    def xo_mix(e):
        """The Gaussian average of x_O at each E."""

        def one(ee):
            """Population density times x_O at the shifted E⁰′."""
            dens = lambda s: math.exp(-0.5 * (s / sig) ** 2) / (sig * math.sqrt(2 * math.pi))  # noqa: E731
            return integrate.quad(
                lambda s: dens(s) / (1 + math.exp(-NF * (ee - s))),
                -12 * sig,
                12 * sig,
                points=[ee],
                epsabs=0,
                epsrel=1e-13,
                limit=400,
            )[0]

        return np.array([one(float(x)) for x in np.atleast_1d(e)])

    lo, hi, avg = _bins(r, 100, T / 2)
    E_of = lambda tt: np.interp(tt, r.t, r.E)  # noqa: E731
    ref = Q * (xo_mix(E_of(hi)) - xo_mix(E_of(lo))) / (hi - lo)
    assert np.max(np.abs(avg - ref)[1:]) / np.max(ref) < 2e-6


def test_fast_square_is_one_nernstian_couple_at_laviron_E_r():
    """Square with fast transfers and protonations: one Nernstian couple at E_r = E⁰′ +
    (RT/F) ln[(1 + K2)/(1 + K1)] (Laviron 1980 eqs. 37, 41), peak F²vAΓ_T/4RT. The oxidised
    share x_Ox + x_HOx follows that couple's Nernst curve; protonations at 1e6 s⁻¹ (k_H·10^−pH)
    lag by ~nfv/k_H."""
    v = 0.05
    sq = om.Square(pH=7.0, pKa_ox=6.0, pKa_red=8.0, ks_s=KS_FAST, kH_ox=1e13, kH_red=1e13)
    lay = om.Layer((om.Couple(0.0, 1, KS_FAST, 0.5),), GT, square=sq)
    E, T = om.cv(-0.3, 0.4, v)
    r = om.solve(E, T, layer=lay, n_steps=16000)
    K1, K2 = 10.0 ** (sq.pKa_ox - sq.pH), 10.0 ** (sq.pKa_red - sq.pH)
    Er = math.log((1 + K2) / (1 + K1)) / NF
    Q = F * A * GT * 1e4
    avg, ref, tm = _exact_bins(r, 2, lambda e: _nernst_xo(e, 1, Er), Q, T / 2)
    ipth = F * F * v * A * GT * 1e4 / (4 * R * TK)
    assert np.max(np.abs(avg - ref)) / ipth < 2e-5
    Ep, ip = _peak(np.interp(tm, r.t, r.E), avg)
    assert abs(Ep - Er) < 0.02e-3
    assert abs(ip / ipth - 1) < 2e-5


@pytest.mark.slow
def test_marcus_table_symmetry_and_fast_layer():
    """The table equals direct quadrature off its nodes; L(η) − L(−η) = −η (k_ox(η) = k_red(−η)
    and k_ox/k_red = e^η); a fast Marcus layer (λ 0.8 eV) follows Laviron's Nernstian curve."""
    lam = 0.8 * NF
    tab = om._Marcus(lam, 40.0)
    eta = np.array([-31.37, -7.01, -0.013, 0.5, 9.99, 33.3])
    L, _ = tab(eta)
    ref = np.array([tab.log_integral(e + lam) - tab.log_integral(lam) for e in eta])
    assert np.max(np.abs(L - ref)) < 1e-9
    Lm, _ = tab(-eta)
    assert np.max(np.abs(L - Lm + eta)) < 1e-9
    with pytest.raises(ValueError, match="outside"):
        tab(np.array([41.0]))
    v = 0.1
    E, T = om.cv(-0.3, 0.3, v)
    lay = om.Layer((om.Couple(0.0, 1, KS_FAST, lambda_eV=0.8),), GT)
    r = om.solve(E, T, layer=lay, n_steps=8000)
    Q = F * A * GT * 1e4
    avg, ref, _ = _exact_bins(r, 2, lambda e: _nernst_xo(e), Q, T / 2)
    assert np.max(np.abs(avg - ref)) / (F * F * v * A * GT * 1e4 / (4 * R * TK)) < 2e-6


@pytest.mark.slow
def _mhc_log_kred(eta, lam):
    """ln(k_red(η)/k_s) of Weber & Creager 1994 eq. 1B, written here apart from the oracle:
    ∫ exp[−(x − η − λ)²/(4λ)]·expit(−x) dx by scipy quad on the raw integrand (split at the
    Fermi level x = 0 and at the Gaussian's centre), over its value at η = 0 (η, λ in kT)."""

    def integral(c):
        """The Gaussian–Fermi convolution with the Gaussian centred at c."""
        half = 12 * math.sqrt(4 * lam) + 40
        f = lambda x: math.exp(-((x - c) ** 2) / (4 * lam)) * special.expit(-x)  # noqa: E731
        pts = sorted({0.0, c})
        return integrate.quad(f, c - half, c + half, points=pts, epsabs=0, epsrel=1e-12, limit=500)[
            0
        ]

    return math.log(integral(eta + lam) / integral(lam))


@pytest.mark.slow
def test_marcus_rates_against_independent_quadrature_and_zeng():
    """The oracle's Marcus table against `_mhc_log_kred` (an independent quadrature) to 1e-8,
    and against the closed-form approximation of Zeng et al. (2014, J. Electroanal. Chem.
    735, 77, eq. 17 with a = 1 + √λ, p. 80: k_red ∝ √(πλ)/(1 + e^(−η))·erfc[(λ −
    √(1 + √λ + η²))/(2√λ)]) to its stated few-% accuracy: a Butler–Volmer law in disguise
    (L = −η/2) fails both by orders of magnitude at |η| ~ λ."""
    lam = 0.3 * NF
    tab = om._Marcus(lam, 30.0)
    eta = np.array([-25.0, -11.7, -3.0, 0.7, 8.0, 20.0])
    L, _ = tab(eta)
    ref = np.array([_mhc_log_kred(e, lam) for e in eta])
    assert np.max(np.abs(L - ref)) < 1e-8

    def zeng(e):
        """Zeng et al. (2014, eq. 17, p. 80), reduction, unnormalised."""
        return (
            math.sqrt(math.pi * lam)
            / (1 + math.exp(-e))
            * special.erfc((lam - math.sqrt(1 + math.sqrt(lam) + e * e)) / (2 * math.sqrt(lam)))
        )

    z = np.array([math.log(zeng(-e) / zeng(0.0)) for e in eta])  # its η is the reduction's
    assert np.max(np.abs(L - z)) < 0.05
    assert np.max(np.abs(-eta / 2 - ref)) > 1.0  # BV differs: the test can tell them apart


@pytest.mark.slow
def test_marcus_kinetic_layer_against_scalar_ode():
    """A slow Marcus layer (k_s 5 s⁻¹, λ 0.3 eV) on a CV: dx_O/dt = k_ox(1 − x_O) − k_red x_O
    with k from `_mhc_log_kred` (independent of the oracle's quadrature and table), by
    solve_ivp; the oracle's bin averages against Q·Δx_O/Δt from the ODE's dense output."""
    lam_kT = 0.3 * NF
    v = 0.5
    E, T = om.cv(-0.4, 0.4, v)
    lay = om.Layer((om.Couple(0.0, 1, 5.0, lambda_eV=0.3),), GT)
    r = om.solve(E, T, layer=lay, n_steps=8000)
    eg = np.linspace(-0.45, 0.45, 1801) * NF  # η grid for the reference (0.5 mV): a spline
    from scipy.interpolate import CubicSpline

    Lref = CubicSpline(eg, [_mhc_log_kred(e, lam_kT) for e in eg])

    def rhs(t, y):
        """dx_O/dt of the Marcus couple at η = f(E(t) − E⁰′)."""
        eta = NF * float(E(t))
        kred = 5.0 * math.exp(float(Lref(eta)))
        return [kred * math.exp(eta) * (1 - y[0]) - kred * y[0]]

    leg = T / 2
    kw = dict(method="LSODA", rtol=1e-11, atol=1e-14, dense_output=True)
    s1 = integrate.solve_ivp(rhs, (0, leg), [float(_nernst_xo(-0.4))], **kw)
    s2 = integrate.solve_ivp(rhs, (leg, T), [s1.y[0, -1]], **kw)

    def xo(tt):
        """The reference x_O at times tt."""
        tt = np.asarray(tt, float)
        return np.where(tt <= leg, s1.sol(np.minimum(tt, leg))[0], s2.sol(np.maximum(tt, leg))[0])

    lo, hi, avg = _bins(r, 20)
    Q = F * A * GT * 1e4
    ref = Q * (xo(hi) - xo(lo)) / (hi - lo)
    assert np.max(np.abs(avg - ref)[om.FIRST_BIN :]) / np.max(np.abs(ref)) < 2e-6


# ------------------------------------------------------------------ sphere, plane: steps


def _sphere_step(t, kf, kb, c, D, r0):
    """J(t) (mol m⁻² s⁻¹) after a step at fixed k_f, k_b (m s⁻¹), O only in the bulk, D_O = D_R.

    Laplace: J̄ = k_f c*/s − (k_f + k_b)K̄J̄, K̄ = 1/(√(sD) + D/r₀) (the oracle's module
    docstring), so with p = √s, γ = √D/r₀, β = (D/r₀ + k_f + k_b)/√D: J̄ = k_f c*(p + γ)/
    (p²(p + β)) = k_f c*[(γ/β)/s + (1 − γ/β)/(p(p + β))], and L⁻¹[1/(√s(√s + β))] =
    erfcx(β√t) (A–S 29.3.43): J = k_f c*[γ/β + (1 − γ/β)erfcx(β√t)].
    """
    g = math.sqrt(D) / r0
    b = (D / r0 + kf + kb) / math.sqrt(D)
    return kf * c * (g / b + (1 - g / b) * special.erfcx(b * np.sqrt(t)))


def test_sphere_step_reference_limits():
    """`_sphere_step` itself: k_f c* at t = 0; the plane's k_f c* erfcx(k_f√t/√D) at r₀ → ∞;
    c*(√(D/πt) + D/r₀) (Cottrell plus the steady state; Compton, Laborda & Ward 2014 eq. 4.71)
    as k_f → ∞."""
    D, c, r0 = 1e-9, 1.0, 5e-6
    t = np.array([1e-3, 0.1, 10.0])
    assert _sphere_step(np.array([0.0]), 2e-5, 1e-6, c, D, r0)[0] == pytest.approx(2e-5 * c)
    assert np.allclose(
        _sphere_step(t, 2e-5, 0.0, c, D, math.inf),
        2e-5 * c * special.erfcx(2e-5 * np.sqrt(t / D)),
        rtol=1e-14,
        atol=0,
    )
    big = _sphere_step(t, 1e6, 0.0, c, D, r0)
    assert np.allclose(big, c * (np.sqrt(D / (math.pi * t)) + D / r0), rtol=1e-6, atol=0)


@pytest.mark.parametrize("geo", ["planar", "sphere", "hemisphere"])
def test_step_at_fixed_rates_closed_form(geo):
    """CA at a fixed potential: J against `_sphere_step` (r₀ = ∞ for the plane); the
    hemisphere has the sphere's flux density. The start is out of equilibrium (order 1.5,
    the √t cusp): t ≥ 10 ms, and the order checked by halving."""
    D, c, r0 = 1e-9, 1.0, 10e-6
    # k⁰ 1e-3 cm/s: β√h ≈ 0.01 at 4000 steps (β = (k_f + k_b + D/r₀)/√D); at 1e-2 cm/s the
    # start cusp costs 3e-5 at 10 ms (order 1.5 either way)
    E0, k0, Es = 0.0, 1e-5, -0.05
    cell = om.Cell(
        geometry=geo, area_m2=A if geo == "planar" else None, r0_m=None if geo == "planar" else r0
    )
    E, T = om.step(Es, 0.5)
    kf, kb = k0 * math.exp(-0.5 * NF * (Es - E0)), k0 * math.exp(0.5 * NF * (Es - E0))
    errs = []
    for N in (2000, 4000):
        r = om.solve(
            E,
            T,
            species=[om.Species("O", D * 1e4, c), om.Species("R", D * 1e4, 0.0)],
            couples=[om.SolutionCouple("O", "R", E0, 1, k0 * 100, 0.5)],
            cell=cell,
            n_steps=N,
        )
        J = _sphere_step(r.t, kf, kb, c, D, math.inf if geo == "planar" else r0)
        J_or = -r.i_F / (F * cell.area())  # i_F = −F A J_O (reduction)
        late = r.t >= 0.01
        errs.append(np.max(np.abs(J_or - J)[late]) / J[0])
    assert errs[1] < 2e-6  # measured 8.8e-7 (sphere)
    assert errs[0] / errs[1] > 2.6  # order 1.5: 2^1.5 = 2.83 (measured 2.84)


# ------------------------------------------------------------------ coupled linear CA


D_SI = 1e-9
KS, E0S, KDES = 10.0, 0.0, 5.0
K0P, E0P = 1e-5, -0.1
E1, E2, TEND = -0.3, 0.1, 2.0


def _kernel(geo, r0):
    """K(s): Laplace surface concentration per unit flux into the solution (r0 m)."""

    def K(s):
        q = np.sqrt(s / D_SI)
        if geo == "planar":
            return 1 / np.sqrt(s * D_SI)
        if geo in ("sphere", "hemisphere"):
            return 1 / (D_SI * (q + 1 / r0))
        return special.kve(0, q * r0) / (np.sqrt(s * D_SI) * special.kve(1, q * r0))

    return K


def _current_bar(geo, r0):
    """Ī(s)/(F A) after the step to E2: the layer dG0/dt = −kf G0 + kb G1, dG1/dt = kf G0 −
    (kb + k_des)G1 (G1(0) = 0: S1 starts empty), P fed by the release and oxidised to Q,
    c̄_P = K(k_des Ḡ1 − kp c̄_P + kq c̄_Q), c̄_Q = K(kp c̄_P − kq c̄_Q). The G1 case of
    test_mixed_radial."""
    gt = GT * 1e4
    kf, kb = KS * math.exp(0.5 * NF * (E2 - E0S)), KS * math.exp(-0.5 * NF * (E2 - E0S))
    kp, kq = K0P * math.exp(0.5 * NF * (E2 - E0P)), K0P * math.exp(-0.5 * NF * (E2 - E0P))
    K = _kernel(geo, r0)

    def Ib(s):
        det = (s + kf) * (s + kb + KDES) - kf * kb
        G0, G1 = gt * (s + kb + KDES) / det, gt * kf / det
        k = K(s)
        x, y = k * kp, k * kq
        cP = k * KDES * G1 / (1 + x - y * x / (1 + y))
        cQ = x * cP / (1 + y)
        return (kf * G0 - kb * G1) + (kp * cP - kq * cQ)

    return Ib


# Gate (of max|i_ref|, t ≥ 10 ms, 16 000 steps): the layer's trapezoid error (k_f h)²/12 at
# k_f = 70 s⁻¹ is ~7e-6 of the transient (measured 4.7e-6 plane and sphere, < 1e-5 cylinder,
# whose out-of-equilibrium start is order 1: see oracle_ie).
LINEAR_CA_GATE = 1e-5


@pytest.mark.slow
@pytest.mark.parametrize(
    "geo,r0",
    [
        ("planar", 0.0),
        ("sphere", 10e-6),
        ("hemisphere", 10e-6),
        ("cylinder", 10e-6),
        ("cylinder", 1e-6),
    ],
)
def test_coupled_linear_ca_against_laplace(geo, r0):
    """Layer couple + release + dissolved partner, held potential: every piece is linear, so
    the Laplace closed form with the geometry's kernel (fixed Talbot, oracle_ie.talbot,
    ~1e-12) is exact. Node currents (no stiff mode here: k h ≪ 1)."""
    from oracle_ie import talbot

    sp = [om.Species("Q", D_SI * 1e4, 0.0), om.Species("P", D_SI * 1e4, 0.0)]
    cpl = [om.SolutionCouple("Q", "P", E0P, 1, K0P * 100, 0.5)]
    lay = om.Layer((om.Couple(E0S, 1, KS, 0.5),), GT)
    cell = (
        om.Cell()
        if geo == "planar"
        else om.Cell(geometry=geo, area_m2=None, r0_m=r0, length_m=1e-3)
    )
    E, T = om.step(E2, TEND)
    r = om.solve(
        E,
        T,
        species=sp,
        couples=cpl,
        layer=lay,
        exchanges=[om.Exchange(1, "P", 0.0, KDES)],
        cell=cell,
        n_steps=16000,
        x0=np.array([1.0, 0.0]),
    )
    sel = np.nonzero(r.t >= 0.01)[0][::200]
    Ib = _current_bar(geo, r0)
    ref = np.array([talbot(Ib, float(t)) for t in r.t[sel]]) * F * cell.area()
    assert np.max(np.abs(r.i_F[sel] - ref)) / np.max(np.abs(ref)) < LINEAR_CA_GATE


# ------------------------------------------------------------------ behind R_u


@pytest.mark.slow
@pytest.mark.parametrize("Cdl", [0.0, 2e-6])
def test_nernstian_layer_behind_ru_against_ode(Cdl):
    """Nernstian layer behind R_u: i = (Q nf x_O x_R + C_dl)·dE_eff/dt = (E − E_eff)/R_u, a
    scalar ODE for E_eff (solve_ivp, Radau, rtol 1e-12) from rest at t = 0; the charge over a
    bin is then Q·Δx_O(E_eff) + C_dl·ΔE_eff exactly. R_u·Q·nf·v/4 ≈ 0.1: the peak moves and
    broadens well beyond the gate. The faradaic part is checked everywhere; the total is
    checked away from the start and the vertex, where the kink in E(t) excites an R_u·C_dl
    transient (τ = 2 ms here, h = 0.75 ms) that the trapezoid rule resolves only to
    ~(h/τ)²/12 (1.7e-6 V in E_eff measured there; 3e-11 V elsewhere)."""
    v, Ru = 0.1, 1000.0
    E, T = om.cv(-0.3, 0.3, v)
    lay = om.Layer((om.Couple(0.0, 1, KS_FAST, 0.5),), GT)
    cell = om.Cell(Ru_ohm=Ru, Cdl_F=Cdl)
    r = om.solve(E, T, layer=lay, cell=cell, n_steps=16000)
    Q = F * A * GT * 1e4

    def rhs(t, y):
        """dE_eff/dt."""
        u = NF * y[0]
        return [(float(E(t)) - y[0]) / (Ru * (Q * NF / (4 * math.cosh(0.5 * u) ** 2) + Cdl))]

    t_out = r.t[::8]
    lo, hi = om._bin_edges(t_out)
    edges = np.union1d(lo, hi)
    leg = T / 2  # the vertex is a kink in E(t): integrate each leg on its own
    s1 = integrate.solve_ivp(
        rhs, (0, leg), [-0.3], method="Radau", rtol=1e-12, atol=1e-15, dense_output=True
    )
    s2 = integrate.solve_ivp(
        rhs, (leg, T), [s1.sol(leg)[0]], method="Radau", rtol=1e-12, atol=1e-15, dense_output=True
    )
    ee = np.where(
        edges <= leg, s1.sol(np.minimum(edges, leg))[0], s2.sol(np.maximum(edges, leg))[0]
    )
    e_lo, e_hi = np.interp(lo, edges, ee), np.interp(hi, edges, ee)
    ref_f = Q * (_nernst_xo(e_hi) - _nernst_xo(e_lo)) / (hi - lo)
    ref = ref_f + Cdl * (e_hi - e_lo) / (hi - lo)
    ipf = np.max(np.abs(ref_f))
    assert np.max(np.abs(r.faradaic(t_out) - ref_f)[om.FIRST_BIN :]) / ipf < 1e-6
    away = (lo > 0.05) & (np.abs(0.5 * (lo + hi) - leg) > 0.05)  # 25 τ from the kinks
    got = r.total(t_out)
    assert np.max(np.abs(got - ref)[away]) / np.max(np.abs(ref)) < 1e-6
    if Cdl == 0:  # the drop E − E_eff = i_F·R_u at every node, to the Newton tolerance
        assert np.max(np.abs((r.E - r.E_eff) / Ru - r.i_F)) < 1e-7 * ipf
    assert np.array_equal(r.i_F, r.i_layer)  # no solution: the same sum


# ------------------------------------------------------------------ exchange, dissolution


def test_exchange_and_dissolution_mass_balance():
    """Uptake of P onto free sites (Γ_max 2Γ_T) and dissolution of S0 into Q over a CV:
    Γ_total(t) − Γ_total(0) = +∫ Σ J_exchange dt (J consumption-positive: uptake adds to the
    surface; trapezoid, as the scheme), to rounding."""
    sp = [om.Species("P", 1e-5, 0.05), om.Species("Q", 1e-5, 0.0)]
    lay = om.Layer((om.Couple(0.0, 1, 50.0, 0.5),), GT)
    ex = [om.Exchange(1, "P", 1e4, 0.1), om.Dissolution(0, "Q", 1e-4, 0.01)]
    E, T = om.cv(-0.3, 0.3, 0.1)
    r = om.solve(E, T, species=sp, layer=lay, exchanges=ex, Gamma_max_mol_cm2=2 * GT, n_steps=4000)
    tot = r.gamma.sum(axis=1)
    into_surface = -np.concatenate(
        [
            [0.0],
            np.cumsum(0.5 * np.diff(r.t)[:, None] * (r.flux[1:] + r.flux[:-1]), axis=0).sum(axis=1),
        ]
    )
    # J_i > 0 consumes species i (uptake), J_Q < 0 is the dissolved solid
    assert np.max(np.abs((tot - tot[0]) + into_surface)) < 1e-12 * GT * 1e4
    assert tot[-1] != pytest.approx(tot[0])  # the exchanges did move material


def test_pure_release_is_exponential():
    """Release of S1 (held fully oxidised, no uptake): Γ_1 = Γ_T e^(−k_des t)."""
    sp = [om.Species("P", 1e-5, 0.0)]
    lay = om.Layer((om.Couple(-0.5, 1, 1e3, 0.5),), GT)
    E, T = om.step(0.0, 2.0)
    r = om.solve(
        E,
        T,
        species=sp,
        layer=lay,
        exchanges=[om.Exchange(1, "P", 0.0, 1.5)],
        n_steps=4000,
        x0=np.array([0.0, 1.0]),
    )
    want = GT * 1e4 * np.exp(-1.5 * r.t)
    # trapezoid on y' = −k y: relative error (kh)²/12 per unit time ~ 1e-7
    assert np.max(np.abs(r.gamma[:, 1] - want)) / (GT * 1e4) < 1e-6


# ------------------------------------------------------------------ convergence


@pytest.mark.slow
def test_richardson_convergence_coupled_nonlinear_cv():
    """Frumkin layer (g 1) with uptake from solution and a solution couple, CV, R_u 0: bin
    averages at N, 2N, 4N (8k, 16k, 32k) give the observed order p ≈ 2 (start in
    equilibrium) and the 32k error estimate |i_32k − i_16k|/(2^p − 1) ≤ 1e-6 of i_p."""
    # O at its Nernst share with P at −0.3 V: the start is at rest, so order 2 is expected
    sp = [om.Species("P", 1e-5, 0.1), om.Species("O", 1e-5, 0.1 * math.exp(NF * (-0.3 - 0.1)))]
    cpl = [om.SolutionCouple("O", "P", 0.1, 1, 1e-2, 0.5)]
    lay = om.Layer((om.Couple(0.0, 1, 50.0, 0.5),), GT, beta=0.5, lam=0.5)
    ex = [om.Exchange(0, "P", 1e3, 0.1)]
    E, T = om.cv(-0.3, 0.4, 0.1)
    # start: P and the layer at rest with each other, so nothing jumps at t = 0
    t_out = np.linspace(0, T, 701)
    runs = []
    for N in (8000, 16000, 32000):
        r = om.solve(
            E,
            T,
            species=sp,
            couples=cpl,
            layer=lay,
            exchanges=ex,
            Gamma_max_mol_cm2=1.5 * GT,
            n_steps=N,
            x0=_rest_start(),
        )
        runs.append(r.faradaic(t_out))
    ip = np.max(np.abs(runs[-1]))
    d1 = np.max(np.abs(runs[1] - runs[0])[om.FIRST_BIN :])
    d2 = np.max(np.abs(runs[2] - runs[1])[om.FIRST_BIN :])
    p = math.log2(d1 / d2)
    assert p > 1.8  # second order (a start out of rest would give 1.5)
    assert d2 / (2**p - 1) / ip < 1e-6


def _rest_start():
    """Layer fractions at rest at E = −0.3 V with P at 0.1 mM: x_O = 0 (deep reduction), x_R
    at the Langmuir uptake equilibrium k_ads c (ρ − x_R) = k_des x_R."""
    kads, kdes, c, rho = 1e3 * 1e-3, 0.1, 0.1, 1.5
    t = NF * (-0.3)
    xr, xo = 1.0, 0.0
    for _ in range(200):  # both equilibria at once, by fixed point (contracts fast here)
        xr = kads * c * (rho - xo) / (kdes + kads * c)  # k_ads c (ρ − x_R − x_O) = k_des x_R
        xo = xr * math.exp(t - 1.0 * xr + 1.0 * xo)  # ln(x_O/x_R) = t − 2λx_R + 2βx_O, β = λ = ½
    return np.array([xr, xo])
