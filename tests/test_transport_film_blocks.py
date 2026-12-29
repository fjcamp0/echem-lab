"""The D(θ) film as blocks of the native core (surface.simulate routes to them).

Validation logic (the test names carry the labels j2, j3 and e11 of the comparisons).
Checked here:

a. the face root (ExponentialTransportLaw.face_root) on 20 000 samples
   (r 10^±(0.5…3) and 1 ± 1e-9, E − E0 ±2.1 V, θ0 incl. 0 and 1, B 1e-10…1e30 past the
   exponent cap, g0 50…5e4): ≤ 12 iterations, residual ≤ 1e-14 of its terms, inside the
   bracket; and the region where the old stop rule ran to its 80-iteration cap;
b. the frozen interface (solution.check_block) of both forms, Nernst, Butler–Volmer and
   Marcus faces, r 0.01, 10, 1 + 1e-9, planar and spherical: Jacobian = central
   differences, nothing outside the pattern, the electrons identity, current() = evaluate;
c. j2 (R_u 0, 3e-6 of i_p) and j3 (behind R_u, 1e-5) on the worst rows of a survey of the
   parameter space, against the old paths (surface._transport_film at R_u 0,
   surface._ohmic_transport_film behind R_u) on the same grid (surface._film_grid patched
   to films.film_grid) at FILM_RTOL 1e-9 / OHMIC_FILM_RTOL 1e-10 (1e-10 takes > 100 s at
   w 1e-3; the 1e-9/1e-8 spread is 1.5e-7), each row in the form `form` picks;
d. e11 on a D(θ) slow face: the averaged current is smooth (≤ 5e-5 of i_p) and equals the
   block's own sampled current within that;
e. charge per interval: each averaged current × interval is the Simpson charge of the
   electrode-side flux block.current() evaluated on the run's states (not the core's
   sampled current, the derivative of the same states' charge) on a refined
   bin grid;
f. the route table (`form`) and what the blocks refuse; with
   surface.ROUTE_TRANSPORT_FILMS_TO_CORE off surface.simulate never reaches this module
   (routed: test_transport_film_routing.py).
The closed forms of test_film_transport through the blocks are in
test_transport_film_e9.py; the wide windows (slow) in test_transport_film_wide.py.
"""

import math

import numpy as np
import pytest
from scipy.integrate import simpson
from scipy.optimize import brentq
from scipy.special import expit

from echemlab import films, solution, surface
from echemlab import transport_films as tf
from echemlab.mechanism import MechanismSpec
from echemlab.params import Electrode, Waveform
from echemlab.programme import Programme
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel

AREA = 1e-6  # m², 1 mm²
GAMMA = 1e-9  # mol cm⁻²
V = 0.1
f = FARADAY / (GAS_CONSTANT * 298.15)
CV = Waveform("CV", E_start=-0.4, E_vertex=0.4, scan_rate_V_s=V)
J2_BOUND = 3e-6
J3_BOUND = 1e-5


def _film(kts, w, r, Ru=0.0, n=1, alpha=0.5, v=V, lam=None):
    """One-couple D(θ) film at w = n·f·v·τ(½), ratio r, k_s·t_scale = kts ('nernst')."""
    tau = w / (n * f * v)
    ks = math.inf if kts == "nernst" else kts * f * v
    return SurfaceModel(couples=(SurfaceCouple(ks_s=ks, alpha=alpha, n=n, lambda_eV=lam),),
                        Gamma_mol_cm2=GAMMA, tau_film_s=tau, tau_ratio=r, Ru_ohm=Ru)  # fmt: skip


def _old(monkeypatch, model, wave, **kw):
    """surface.simulate on the old D(θ) path (_transport_film, or _ohmic_transport_film behind
    R_u) on films.film_grid at FILM_RTOL 1e-9 / OHMIC_FILM_RTOL 1e-10: the reference of the
    j2 and j3 tests."""
    with monkeypatch.context() as mp:
        mp.setattr(surface, "_film_grid", lambda w, outer=False: films.film_grid(w))
        mp.setattr(surface, "FILM_RTOL", 1e-9)
        mp.setattr(surface, "OHMIC_FILM_RTOL", 1e-10)
        mp.setattr(surface, "ROUTE_TRANSPORT_FILMS_TO_CORE", False, raising=False)
        res = surface.simulate(model, AREA, wave, **kw)
    assert "surface_path" not in res.metadata  # the old path, not a core block
    return res


# ------------------------------------------------------------------ a. the face root
def _root_samples(n=20000, seed=0):
    """(d_n, r, g0, u0, B) sampled as in the module docstring."""
    rng = np.random.default_rng(seed)
    out = []
    for _ in range(n):
        if rng.random() < 0.9:
            r = 10 ** rng.choice([-3, -2, -1, -0.5, 0.5, 1, 2, 3])
        else:
            r = 1 + rng.choice([-1, 1]) * 1e-9
        th_n = float(expit(rng.choice([1, 2]) * f * rng.uniform(-2.1, 2.1)))
        th0 = float(rng.choice([rng.random(), 0.0, 1.0, th_n + rng.normal() * 1e-6]))
        u0 = min(max(th0, 0.0), 1.0) - th_n
        d_n = math.exp(-math.log(r) * (th_n - 0.5))
        out.append((d_n, r, 10 ** rng.uniform(1.7, 4.7), u0, 10 ** rng.uniform(-10, 30)))
    return out


def test_face_root_converges_in_few_iterations_inside_its_bracket():
    """The 20 000 samples: ≤ 12 iterations (measured max 12, mean 1.9), residual ≤ 1e-14 of
    |T| + B·|a| (measured 3.5e-15), every root between 0 and u0, D(θ_N + a) returned
    consistent with a."""
    laws, its, worst = {}, [], 0.0
    for d_n, r, g0, u0, B in _root_samples():
        law = laws.setdefault(r, tf.ExponentialTransportLaw(r))
        a, d_a = law.face_root(d_n, g0, u0, B)
        its.append(law.iterations)
        assert min(0.0, u0) <= a <= max(0.0, u0)
        T = g0 * law.psi_at(d_n, u0)
        res = g0 * law.psi_at(d_n, a) + B * a - T
        worst = max(worst, abs(res) / (abs(T) + B * abs(a) + 1e-300))
        assert d_a == pytest.approx(d_n * math.exp(-law.L * a), rel=1e-15)
    assert max(its) <= 12, max(its)
    assert worst <= 1e-14, worst


@pytest.mark.parametrize("r", [1e-2, 1e2, 1e3])
def test_face_root_where_the_old_stop_rule_hits_its_cap(r):
    """Slow faces with |ln r| ≥ 4.6 and |u0| ~ 1, where surface._TransportFilm._root_one
    ran to TRANSPORT_ROOT_ITER (80) iterations, oscillating at the ulp: the new stop rule
    ends within 12, at the same root; the exponent-cap region (B 1e30) and u0 = 0 too."""
    law = tf.ExponentialTransportLaw(r)
    for th_n in (1e-6, 0.3, 0.999):
        d_n = law.d_at(th_n)
        for u0 in (1.0 - th_n, -th_n, 0.0):
            for B in (1e-8, 1.0, 1e3, 1e30):
                a, _ = law.face_root(d_n, 500.0, u0, B)
                assert law.iterations <= 12
                assert min(0.0, u0) <= a <= max(0.0, u0)
                if u0 == 0.0:
                    assert a == 0.0
                T = 500.0 * law.psi_at(d_n, u0)
                res = 500.0 * law.psi_at(d_n, a) + B * a - T
                assert abs(res) <= 1e-14 * (abs(T) + B * abs(a)) + 1e-300


@pytest.mark.parametrize("r", [1e-6, 1e6])
def test_face_root_at_the_widest_ratio(r):
    """The 20 000 samples stop at r 1e±3; at the blocks' limit
    TRANSPORT_FILM_RATIO_MAX (1e±6) the root took up to 23 iterations (measured over
    5000 samples and the corners below), still at round-off and inside its bracket."""
    law = tf.ExponentialTransportLaw(r)
    for th_n in (1e-30, 1e-6, 0.3, 0.999, 1.0):
        d_n = law.d_at(th_n)
        for u0 in (1.0 - th_n, -th_n):
            for B in (1e-10, 1e-8, 1.0, 1e3, 1e30):
                for g0 in (50.0, 500.0, 5e4):
                    a, _ = law.face_root(d_n, g0, u0, B)
                    assert law.iterations <= 24
                    assert min(0.0, u0) <= a <= max(0.0, u0)
                    T = g0 * law.psi_at(d_n, u0)
                    res = g0 * law.psi_at(d_n, a) + B * a - T
                    assert abs(res) <= 1e-14 * (abs(T) + B * abs(a)) + 1e-300


def test_law_refuses_ratio_one_and_matches_surface_law():
    """r = 1 is films.FilmLawBlock's; the helpers are surface._ExponentialLaw's values."""
    with pytest.raises(ValueError, match="tau_ratio ≠ 1"):
        tf.ExponentialTransportLaw(1.0)
    law, ref = tf.ExponentialTransportLaw(10.0), surface._ExponentialLaw(10.0)
    th, v = 0.3, np.array([-0.2, 1e-9, 0.5])
    psi, d = law.cells(law.d_at(th), v)
    np.testing.assert_allclose(psi, ref.psi(th, v), rtol=1e-14)
    np.testing.assert_allclose(d, ref.d(th + v), rtol=1e-14)
    assert law.psi_at(law.d_at(th), 0.5) == pytest.approx(float(ref.psi(th, 0.5)), rel=1e-14)


# ------------------------------------------------------------------ b. contract
FACES = {"nernst": "nernst", "bv": 30.0, "bv-fast": 1e6, "marcus": ("m", 30.0)}


@pytest.mark.parametrize("face", sorted(FACES))
@pytest.mark.parametrize("r", [0.01, 10.0, 1 + 1e-9])
@pytest.mark.parametrize("cls", [tf.TransportFilmBlock, tf.DeviationTransportFilmBlock],
                         ids=["abs", "dev"])  # fmt: skip
@pytest.mark.parametrize("geom", [None, films.FilmGeometry("sphere", 0.3)], ids=["planar", "sph"])
def test_blocks_meet_the_frozen_interface(face, r, cls, geom):
    """check_block on a non-equilibrium state at E 0.05 V (and 1.9 V, far past E0): the
    Jacobian = central differences (measured ≤ 2.2e-8), nothing outside the pattern, the
    electrons identity (≤ 2.2e-12), current() = evaluate exactly."""
    kts, lam = FACES[face], None
    if isinstance(kts, tuple):
        kts, lam = kts[1], 0.8
    model = _film(kts, 1.0, r, lam=lam)
    blk = cls(model, AREA, Waveform("CV", -0.6, 0.6, V), geom)
    blk.breakpoints(0.0, 12.0 / V * 0.1, -0.6, V)
    rng = np.random.default_rng(1)
    th = 0.2 + 0.6 * rng.random(blk.cells)
    for E in (0.05, 1.9):
        z = blk.initial(-0.1, None)
        if cls is tf.DeviationTransportFilmBlock:
            z[:-1] = th - blk.theta_N(0.02)[0]
            z[-1] = 0.02
        else:
            z[:] = th
        err = solution.check_block(blk, 1.0, E, np.zeros(0), z)
        assert err["jacobian"] < 1e-6, err
        assert err["outside"] < 1e-8, err
        assert err["identity"] < 1e-10, err
        assert err["current"] == 0.0, err
        assert err["dcur_dE"] == 0.0, err


def test_deviation_theta_and_charge_forms_match_the_absolute_block():
    """The same film profile in both forms: θ, charge forms, electrons and the current agree
    (θ = u + θ_N(e_r), with z of one column and of several)."""
    model = _film(30.0, 1.0, 10.0)
    a = tf.TransportFilmBlock(model, AREA, CV)
    d = tf.DeviationTransportFilmBlock(model, AREA, CV)
    rng = np.random.default_rng(4)
    th = rng.random((a.cells, 3))
    e = np.array([-0.05, 0.0, 0.07])
    zd = np.vstack([th - expit(f * e)[None, :], e[None, :]])
    np.testing.assert_allclose(d.theta(zd), th, atol=1e-15)
    np.testing.assert_allclose(d.charge_forms(zd), a.charge_forms(th), rtol=1e-13)
    np.testing.assert_allclose(d.electrons(zd), a.electrons(th), rtol=1e-13)
    ia = a.current(0.0, 0.03, None, th[:, 1])
    idv = d.current(0.0, 0.03, None, zd[:, 1])
    assert idv[0] == pytest.approx(ia[0], rel=1e-12)
    assert idv[1] == pytest.approx(ia[1], rel=1e-9)


# ------------------------------------------------------------------ c. j2 / j3
# (w, r, k_s·t) rows: the absolute block's worst rows (thin fast films), the slow faces
# that run absolute, and thick films
J2_CASES = [
    (1e-3, 0.01, 1e4), (1e-3, 10.0, "nernst"), (1e-3, 10.0, 1e6), (1e-3, 0.01, 1e2),
    (1e-2, 0.01, "nernst"), (1e-2, 1000.0, 1e4), (1e-2, 10.0, 1e-2), (0.1, 0.01, "nernst"),
    (1.0, 10.0, "nernst"), (1.0, 1000.0, 1e2), (10.0, 1000.0, 1e-2), (10.0, 0.01, 1e6),
]  # fmt: skip


@pytest.mark.parametrize("w, r, kts", J2_CASES)
def test_j2_d_theta_film_at_ru0(monkeypatch, w, r, kts):
    """j2: R_u 0, within 3e-6 of i_p of _transport_film on the same grid (surveyed: deviation
    ≤ 9.4e-7 over 90 rows; absolute, where `form` takes it, ≤ 1.1e-6 at slow faces)."""
    model = _film(kts, w, r)
    want = "abs" if kts != "nernst" and kts < films.DEVIATION_MIN_KT else "dev"
    assert tf.form(model, CV) == want
    ref = _old(monkeypatch, model, CV)
    got = tf.simulate(model, AREA, CV, t_eval=ref.time)
    assert got.metadata["film_form"] == tf.FORM_NOTE[want]
    ip = np.max(np.abs(ref.current))
    assert np.max(np.abs(got.current - ref.current)) < J2_BOUND * ip


# (R_u, C_dl, w, r, k_s·t) rows: the absolute block's worst rows, the dev block's costliest
# (2000 Ω, C_dl 0, thin, r 0.01), Nernst faces at C_dl 0 and > 0, a slow face (absolute)
J3_CASES = [
    (200.0, 1e-9, 1e-2, 0.01, "nernst"), (200.0, 0.0, 1e-2, 0.01, "nernst"),
    (200.0, 1e-9, 1e-2, 100.0, 1e6), (200.0, 0.0, 1.0, 100.0, 1e2),
    (2000.0, 1e-9, 1.0, 0.01, 1e6), (2000.0, 0.0, 1e-2, 100.0, "nernst"),
    (200.0, 1e-9, 1.0, 10.0, 1e-2),
]  # fmt: skip
J3_SLOW = [(2000.0, 0.0, 1e-2, 0.01, 1e6), (2000.0, 0.0, 1e-2, 0.01, "nernst")]


def _j3(monkeypatch, Ru, Cdl, w, r, kts):
    """j3: one row against _ohmic_transport_film (old path's C floor: ≤ 5e-8 apart at C_dl 0)."""
    model = _film(kts, w, r, Ru=Ru)
    want = "abs" if kts != "nernst" and kts < films.DEVIATION_MIN_KT else "dev"
    assert tf.form(model, CV) == want
    ref = _old(monkeypatch, model, CV, Cdl_F=Cdl)
    got = tf.simulate(model, AREA, CV, t_eval=ref.time, Cdl_F=Cdl)
    assert got.metadata["film_form"] == tf.FORM_NOTE[want]
    ip = np.max(np.abs(ref.current))
    assert np.max(np.abs(got.current - ref.current)) < J3_BOUND * ip


@pytest.mark.parametrize("Ru, Cdl, w, r, kts", J3_CASES)
def test_j3_d_theta_film_behind_ru(monkeypatch, Ru, Cdl, w, r, kts):
    """j3: behind R_u, within 1e-5 of i_p of _ohmic_transport_film on the same grid (surveyed:
    deviation ≤ 5.1e-8 over 48 rows; absolute up to 1.2e-5, hence deviation for every fast
    and Nernst face)."""
    _j3(monkeypatch, Ru, Cdl, w, r, kts)


@pytest.mark.slow
@pytest.mark.parametrize("Ru, Cdl, w, r, kts", J3_SLOW)
def test_j3_d_theta_film_behind_ru_costliest_rows(monkeypatch, Ru, Cdl, w, r, kts):
    """j3 on the costliest deviation rows (23–36 k RHS, 11–21 s)."""
    _j3(monkeypatch, Ru, Cdl, w, r, kts)


# ------------------------------------------------------------------ d. e11
@pytest.mark.slow
@pytest.mark.parametrize("r", [10.0, 0.1])
def test_e11_d_theta_slow_face_average_is_smooth_and_its_own_sample(r):
    """e11 on a D(θ) film: κ 1e-4, w 25, k_s 1.6e-5 s⁻¹, 0.25 mV bins. The
    averaged current's bin roughness ≤ 5e-5 of i_p and it equals the block's own sampled
    current within 5e-5 of i_p away from the ends and the vertex; `form` takes the
    absolute block (k_s·t below DEVIATION_MIN_KT)."""
    w, kappa = 25.0, 1e-4
    tau = w / (f * V)
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=kappa / tau),), Gamma_mol_cm2=GAMMA,
                         tau_film_s=tau, tau_ratio=r)  # fmt: skip
    wave = Waveform("CV", -0.15, 0.15, V)
    assert tf.form(model, wave) == "abs"
    t = np.linspace(0, surface.duration(wave), 2401)
    avg = tf.simulate(model, AREA, wave, t_eval=t).current
    smp = tf.simulate(model, AREA, wave, t_eval=t, average=False).current
    ip = np.max(np.abs(smp))
    keep = np.ones(t.size, bool)
    keep[[0, 1, 1199, 1200, 1201, -2, -1]] = False
    rough = np.abs(avg[1:-1] - 0.5 * (avg[:-2] + avg[2:]))[keep[1:-1]]
    assert np.max(rough) < 5e-5 * ip
    assert np.max(np.abs(avg - smp)[keep]) < 5e-5 * ip


# ------------------------------------------------------------------ e. charge per interval
def _state_flux(model, wave, t):
    """Faradaic current (A) at times t from block.current() on the core run's states, at the
    applied E (R_u 0) or at E_eff solving i = A·j(E − i·R_u) (C_dl 0; brentq between 0 and
    A·j(E), where the monotone residual changes sign: Newton from A·j(E) overshoots at the
    peak): independent of the core's sampled current, which differentiates the charge of
    the same states."""
    block = tf.make_transport_film_block(model, AREA, wave)
    spec = MechanismSpec("finite film", (), (), Ru_ohm=float(model.Ru_ohm))
    el = Electrode(area_mm2=AREA * 1e6)
    sim = solution.simulate(spec, el, wave, t_eval=t, boundary=block)
    out = np.empty(t.size)
    for k, (tk, E, z) in enumerate(zip(sim.time, sim.potential, sim.boundary_states)):
        i = AREA * block.current(tk, E, None, z)[0]
        if model.Ru_ohm > 0 and i != 0.0:

            def res(x, tk=tk, E=E, z=z):
                """i − A·j(E − i·R_u)."""
                return x - AREA * block.current(tk, E - x * model.Ru_ohm, None, z)[0]

            i = brentq(res, 0.0, i, xtol=1e-30, rtol=4 * np.finfo(float).eps)
        out[k] = i
    return out


@pytest.mark.parametrize("kts, r, Ru", [(1.0, 10.0, 0.0), ("nernst", 0.1, 0.0),
                                        pytest.param(1e2, 10.0, 2e4, marks=pytest.mark.slow),
                                        (0.01, 100.0, 0.0)])  # fmt: skip
def test_d_theta_film_charge_per_interval(kts, r, Ru):
    """On a coarse, non-uniform CV grid (vertex on a bin edge) each averaged current ×
    interval is the Simpson charge (400 panels) of the electrode-side flux on the run's
    states (_state_flux), to 2e-6 of the largest interval charge; the sampled current misses
    by > 1 %; the cycle's net charge is the Simpson total."""
    model = _film(kts, 2.0, r, Ru=Ru)
    wave = CV
    vertex = surface.duration(wave) / 2
    left = np.array([0.0, 0.4, 1.1, 2.3, 3.0, 3.5, 3.8, 4.3, 5.0, 5.6, 6.4, 7.2, 7.75]) * (
        vertex / 8.0
    )
    times = np.concatenate([left, 2 * vertex - left[::-1]])
    mid = 0.5 * (times[1:] + times[:-1])
    lo, hi = np.concatenate([times[:1], mid]), np.concatenate([mid, times[-1:]])
    got = tf.simulate(model, AREA, wave, t_eval=times).current
    grid = np.linspace(lo, hi, 401, axis=1)
    t_fine = np.unique(grid.ravel())
    flux = np.interp(grid.ravel(), t_fine, _state_flux(model, wave, t_fine)).reshape(grid.shape)
    charge = simpson(flux, x=grid, axis=1)
    scale = np.max(np.abs(charge))
    # every bin, start and vertex bins behind R_u included: against the state flux they
    # pass at ~1e-11 (the old exclusion was for the sampled current)
    assert np.max(np.abs(got * (hi - lo) - charge)) < 2e-6 * scale
    sampled = tf.simulate(model, AREA, wave, t_eval=times, average=False).current
    assert np.max(np.abs(sampled * (hi - lo) - charge)) > 1e-2 * scale
    # the net charge is what the film keeps at the end (a slow state need not return in
    # one cycle: 0.2 % of the peak bin at r 0.1, Nernst), so the cycle total is compared
    # with the flux's Simpson total, not with zero, at one bin's bound (not N bins': the
    # per-bin errors must not add up; measured 5e-11 behind R_u)
    assert abs(np.sum(got * (hi - lo)) - np.sum(charge)) < 2e-6 * scale


# ------------------------------------------------------------------ f. route table
HOLD = Programme(legs=((0.0, 2.0, -0.4, 0.2), (2.0, 3.0, 0.0, 0.0)), E_start=-0.4)


@pytest.mark.parametrize(
    "kts, w, r, Ru, wave, want",
    [
        ("nernst", 1e-3, 10.0, 0.0, CV, "dev"),  # sweep, R_u 0, Nernst: deviation
        (1e4, 1e-3, 0.01, 0.0, CV, "dev"),  # fast face
        (0.01, 1.0, 10.0, 0.0, CV, "abs"),  # slow face (< DEVIATION_MIN_KT)
        ("nernst", 1e-2, 0.01, 200.0, CV, "dev"),  # Nernst behind R_u: deviation (not r = 1's abs)
        (1e6, 1e-2, 100.0, 2000.0, CV, "dev"),
        (0.01, 1.0, 10.0, 200.0, CV, "abs"),  # slow face behind R_u
        (1e4, 1.0, 10.0, 0.0, HOLD, "abs"),  # programme with a hold: absolute
        ("nernst", 1.0, 10.0, 200.0, HOLD, "abs"),
    ],
)
def test_route_table(kts, w, r, Ru, wave, want):
    """One row per class of the route table: `form`, and make_transport_film_block's
    class; no D(θ) class is held (every surveyed case finished, ≤ 36 k RHS)."""
    model = _film(kts, w, r, Ru=Ru)
    assert tf.form(model, wave) == want
    blk = tf.make_transport_film_block(model, AREA, wave)
    assert isinstance(blk, tf.DeviationTransportFilmBlock) is (want == "dev")


def test_blocks_refuse_what_they_do_not_take():
    """r = 1 (films.FilmLawBlock's), no finite film."""
    with pytest.raises(ValueError, match="tau_ratio ≠ 1"):
        tf.TransportFilmBlock(_film("nernst", 1.0, 1.0), AREA, CV)
    with pytest.raises(ValueError, match="finite film"):
        tf.TransportFilmBlock(SurfaceModel(Gamma_mol_cm2=GAMMA), AREA, CV)


def test_ratio_beyond_six_decades_is_refused():
    """r 1e-310 passes SurfaceModel at R_u 0, overflowed 1/r and
    hung films.film_grid; the blocks (the law) take 1e-6 ≤ r ≤ 1e6."""
    for r in (1e-310, 1e-7, 1e7, 1e300):
        with pytest.raises(ValueError, match="tau_ratio ≤"):
            tf.TransportFilmBlock(_film("nernst", 1.0, r), AREA, CV)
    for r in (1e-6, 1e6):
        blk = tf.TransportFilmBlock(_film("nernst", 1e-3, r), AREA, CV)
        assert blk.w_max == pytest.approx(1e-3 * 1e3, rel=1e-12)


def test_cell_diffusivity_keeps_its_digits_at_the_widest_ratio():
    """D(θ + v) as d_ref·(1 + expm1) lost its digits where expm1 → −1
    (D → 0 at r 1e20); at r 1e6 it lost ~1e-10. Now exp to round-off, ψ unchanged."""
    for r, v in ((1e6, 1.0), (1e-6, -1.0), (1e6, -0.3), (10.0, 0.4)):
        law = tf.ExponentialTransportLaw(r)
        vv = np.array([v, 0.5 * v, 1e-12])
        phi, d = law.cells(0.7, vv)
        want = 0.7 * np.array([math.exp(-law.L * x) for x in vv])
        np.testing.assert_allclose(d, want, rtol=4 * np.finfo(float).eps)
        np.testing.assert_allclose(phi, [law.psi_at(0.7, x) for x in vv], rtol=1e-15)


def test_grid_follows_the_slowest_state_and_the_cap_is_an_array():
    """w_max = n·τ(½)/t_scale·√max(r, 1/r) sizes films.film_grid; the kinetic
    face's rate cap is an array on a sweep, EXP_CAP-free on a jump."""
    model = _film(1e8, 1.0, 100.0)
    blk = tf.TransportFilmBlock(model, AREA, CV)
    assert blk.w_max == pytest.approx(10.0, rel=1e-12)
    assert blk.cells == films.film_grid(10.0)[0].size
    assert np.ndim(blk.kin.cap) == 1 and blk.kin.cap[0] < surface.EXP_CAP
    jump = Programme(legs=((0.0, 1.0, -0.4, 0.0), (1.0, 2.0, 0.3, 0.0)), E_start=-0.4)
    assert tf.TransportFilmBlock(model, AREA, jump).kin.cap[0] == surface.EXP_CAP


def test_routing_switch_off_keeps_the_old_path(monkeypatch):
    """With surface.ROUTE_TRANSPORT_FILMS_TO_CORE off (routed:
    test_transport_film_routing.py) surface.simulate does not reach this module."""

    def boom(*a, **k):
        raise AssertionError("a D(θ) film reached transport_films")

    monkeypatch.setattr(surface, "ROUTE_TRANSPORT_FILMS_TO_CORE", False)
    monkeypatch.setattr(tf.TransportFilmBlock, "__init__", boom)
    res = surface.simulate(_film("nernst", 1.0, 10.0), AREA, CV, points_per_volt=200)
    assert "surface_path" not in res.metadata
