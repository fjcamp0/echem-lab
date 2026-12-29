"""A CPE behind R_u: the R–C ladder of surface.cpe_ladder on every surface R_u path.

The ladder is a series element on the native core's Kirchhoff row wherever a layer or film
is routed (elements.CPELadderElement, in absolute units); the held layer class (k_s·t_scale
< DEVIATION_MIN_KT; a reversible couple runs on the core as Nernst constraints) keeps the
old paths' per-FΓ ladder. The per-path tests run twice: on the old path (routing off) and on
the core.

Closed forms for the constant phase element (Allagui, Freeborn, Elwakil and Maundy, Sci.
Rep. 2016): the series R–CPE ramp i = (v/R)·t·E_{α,2}(−t^α/(RQ)) (here by Talbot inversion
of its Laplace transform, written below: no new dependency), its small-t (v·t/R) and large-t
(Q·v·t^(1−α)/Γ(2−α)) limits, α → 1 (the R·C circuit and today's C_dl behind R_u), and
R_u → 0 (exact column ψ_α, on a single ramp and a multi-vertex CV).
"""

from dataclasses import replace
from math import gamma

import numpy as np
import pytest

from echemlab import background as bgm
from echemlab import config, films, fit, layers, solution, surface
from echemlab.config import FitConfig, ReadSpec
from echemlab.elements import CPELadderElement
from echemlab.params import Chemistry, Electrode, Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel

f = FARADAY / (GAS_CONSTANT * 298.15)
PLANAR = Electrode(geometry="planar", area_mm2=7.07)
AREA_M2 = 7.07e-6
LAYER = SurfaceModel(couples=(SurfaceCouple(E0=0.05),), Gamma_mol_cm2=2e-10)
START = replace(LAYER, couples=(SurfaceCouple(E0=0.07),), Gamma_mol_cm2=1.5e-10)
TAU = 25 / (f * 0.1)  # a typical film: w = 25 at 0.1 V/s
PATHS = {  # every surface R_u path, the function simulate sends it to
    "reversible layer": (SurfaceModel(Gamma_mol_cm2=1e-8), "_ohmic_layer"),
    "kinetic layer": (
        SurfaceModel(couples=(SurfaceCouple(ks_s=1.0),), Gamma_mol_cm2=1e-8),
        "_ohmic_layer",
    ),
    # the one-coefficient films' old paths (_ohmic_film, _ohmic_kinetic_film) are retired:
    # they run on the core only (None)
    "film": (SurfaceModel(Gamma_mol_cm2=1e-8, tau_film_s=TAU), None),
    "kinetic film": (
        SurfaceModel(couples=(SurfaceCouple(ks_s=0.1),), Gamma_mol_cm2=1e-8, tau_film_s=TAU),
        None,
    ),
    "D(θ) film": (
        SurfaceModel(Gamma_mol_cm2=1e-8, tau_film_s=TAU, tau_ratio=10.0),
        "_ohmic_transport_film",
    ),
}


def _talbot(F, t: float, M: int = 32) -> float:
    """Inverse Laplace transform of F at t > 0, fixed Talbot contour (Abate & Valkó 2004)."""
    r = 2.0 * M / (5.0 * t)
    k = np.arange(1, M)
    th = k * np.pi / M
    cot = 1.0 / np.tan(th)
    s = r * th * (cot + 1j)
    sigma = th + (th * cot - 1.0) * cot
    terms = np.exp(t * s) * F(s) * (1.0 + 1j * sigma)
    return float(r / M * (0.5 * np.exp(r * t) * F(r).real + terms.real.sum()))


def _ramp_exact(t: np.ndarray, v: float, R: float, Q: float, alpha: float) -> np.ndarray:
    """i(t) of R in series with a CPE under E = v·t from rest: Laplace (v/s²)·Qs^α/(1 + RQs^α),
    which is (v/R)·t·E_{α,2}(−t^α/(RQ)) (Allagui et al. 2016)."""

    def F(s):
        return v / s**2 * Q * s**alpha / (1.0 + R * Q * s**alpha)

    return np.array([_talbot(F, float(x)) for x in t])


def _lsv(v: float, travel: float = 1.0) -> Waveform:
    """One ramp E = v·t from 0 V."""
    return Waveform("LSV", E_start=0.0, E_vertex=travel, scan_rate_V_s=v)


# ---- the ladder alone -------------------------------------------------------------------


def test_talbot_inversion_reproduces_a_known_transform():
    """The helper itself: the ramp of a plain capacitor through R (α = 1) is v·C·(1 − e^(−t/RC))."""
    R, C, v = 500.0, 2e-5, 0.1
    t = np.array([1e-4, 1e-3, 1e-2, 0.1, 1.0])
    exact = v * C * -np.expm1(-t / (R * C))
    got = np.array([_talbot(lambda s: v / s**2 * C * s / (1 + R * C * s), x) for x in t])
    assert got == pytest.approx(exact, rel=1e-8)


@pytest.mark.parametrize("alpha", [0.5, 0.7, 0.9])
def test_series_ramp_equals_the_mittag_leffler_current(alpha):
    """The R–CPE ramp equals (v/R)·t·E_{α,2}(−t^α/(RQ)) over 1 ms–10 s, to 1e-4 of the
    largest current where the ladder's band reaches (λ_min = 1e-6/T). At α = 0.5 the missing
    slow branches cost up to 6e-4 at t = T: there the bound is 1e-3 (measured 5.7e-4; 1e-4
    at α ≥ 0.7, measured ≤ 6e-5 normalised)."""
    v, R, Q = 0.1, 500.0, 2e-5
    t = np.linspace(0.0, 10.0, 10001)
    got = surface.cpe_series_current(_lsv(v), t, R, Q, alpha)
    pick = np.unique(np.geomspace(1, 10000, 25).astype(int))
    exact = _ramp_exact(t[pick], v, R, Q, alpha)
    err = np.max(np.abs(got[pick] - exact)) / np.max(np.abs(exact))
    assert err < (1e-3 if alpha == 0.5 else 1e-4), err


def test_series_ramp_limits_small_and_large_t():
    """Small t (≪ τ = (RQ)^(1/α)): the resistor alone, v·t/R. Large t (≫ τ): the CPE alone,
    Q·v·t^(1−α)/Γ(2−α) (Allagui et al. 2016, eq. 22); the next term of the expansion of
    (v/s²)·Qs^α/(1 + RQs^α) is −(τ/t)^α·Γ(2−α)/Γ(2−2α) of it (0.6·(τ/t)^α at α = 0.7)."""
    v, R, Q, alpha = 0.1, 500.0, 2e-5, 0.7
    tau = (R * Q) ** (1 / alpha)  # 1.4 ms
    t = np.concatenate([[0.0], np.geomspace(1e-7, 10.0, 400)])
    got = surface.cpe_series_current(_lsv(v), t, R, Q, alpha, dt=1e-8)
    small = (t > 0) & (t < 1e-3 * tau)
    assert got[small] / (v * t[small] / R) == pytest.approx(1.0, abs=2e-2)
    large = t > 1e3 * tau
    cpe_only = Q * v * t[large] ** (1 - alpha) / gamma(2 - alpha)
    rel = np.abs(got[large] / cpe_only - 1.0)
    assert np.all(rel < 2 * (tau / t[large]) ** alpha + 1e-3)


def test_alpha_near_one_is_the_rc_circuit():
    """α → 1: the ladder (α = 1 − 1e-6) is the R·C charging current v·C·(1 − e^(−t/RC)),
    started again at each vertex (Britz, Digital Simulation in Electrochemistry, 2005,
    ch. 11); α = 1 itself is that circuit exactly."""
    R, Q = 500.0, 2e-5
    w = Waveform("CV", E_start=0.0, E_vertex=0.2, E_vertex2=-0.1, scan_rate_V_s=0.1, n_cycles=2)
    t = np.linspace(0.0, surface.duration(w), 6001)
    rc = Q * surface._rc_sweep_rate(w, t, R * Q)
    near = surface.cpe_series_current(w, t, R, Q, 1 - 1e-6)
    assert np.max(np.abs(near - rc)) < 1e-5 * np.max(np.abs(rc))
    assert np.array_equal(surface.cpe_series_current(w, t, R, Q, 1.0), rc)


@pytest.mark.parametrize("alpha", [0.5, 0.75, 0.95])
def test_vanishing_ru_is_the_exact_column_on_a_ramp_and_a_cv(alpha):
    """R_u → 0: the ladder equals ψ_α (bgm.cpe_column) to 1e-3, on a single ramp and on
    a three-segment, two-cycle CV, normalised by the scale (ψ_α crosses zero after every
    vertex, where a ladder error shows). Measured ≤ 5.7e-4 (α = 0.5), ≤ 6e-5 above."""
    Q = 2e-5
    for w in (
        _lsv(0.1),
        Waveform("CV", E_start=0.0, E_vertex=0.2, E_vertex2=-0.2, scan_rate_V_s=0.1, n_cycles=2),
    ):
        t = np.linspace(0.0, surface.duration(w), 8001)
        exact = Q * bgm.cpe_column(w, t, alpha)
        got = surface.cpe_series_current(w, t, 1e-3, Q, alpha)
        assert np.max(np.abs(got - exact)[2:]) < 1e-3 * np.max(np.abs(exact))


def test_ladder_nodes_cover_the_band_the_design_sets():
    """λ_min ≤ 1e-6/T, λ_max ≥ 100/Δt, 4 nodes per decade, no lower-tail conductance; the
    lumped C_∞ → Q and the branches → 0 as α → 1."""
    lad = surface.cpe_ladder(1e-5, 0.8, 100.0, 1e-3)
    assert lad.lam[0] <= 1e-6 / 100.0 * (1 + 1e-12) and lad.lam[-1] >= 100 / 1e-3 * (1 - 1e-12)
    decades = np.log10(lad.lam[-1] / lad.lam[0])
    assert lad.n >= 4 * decades
    assert np.all(lad.w > 0)
    near = surface.cpe_ladder(1e-5, 1 - 1e-9, 100.0, 1e-3)
    assert near.c_inf == pytest.approx(1e-5, rel=1e-7)
    assert (near.w / near.lam).sum() < 1e-7 * 1e-5  # the branches' capacitance
    for bad in (0.4, 1.0):
        with pytest.raises(ValueError, match="0.5 ≤ α < 1"):
            surface.cpe_ladder(1e-5, bad, 100.0, 1e-3)


# ---- the ladder on the surface R_u paths ------------------------------------------------------


def _core_run(model, area, w, t, ladder=None):
    """The core's run of a layer or film (films.simulate / layers.simulate), at its own
    R_u, with `ladder` (absolute units) as the series element: what surface.simulate
    routes, called directly to pass the negligible-drop shortcut."""
    series = None if ladder is None else CPELadderElement(ladder)
    mod = films if model.tau_film_s is not None else layers
    return mod.simulate(model, area, w, t_eval=t, series=series).current


# (name, routed) of every path still there: the core for all, the old path where it lives
PATH_ROUTES = [
    pytest.param(name, routed, id=f"{name}-{'core' if routed else 'old path'}")
    for name in PATHS
    for routed in (False, True)
    if routed or PATHS[name][1] is not None
]


@pytest.mark.parametrize("name, routed", PATH_ROUTES)
def test_vanishing_ru_on_every_path_is_the_plain_model_plus_q_psi(name, routed, monkeypatch):
    """R_u → 0 (0.01 Ω, the path forced past the negligible-drop shortcut): the model's
    current at R_u = 0 plus Q·ψ_α, to 1e-4 of the largest (measured ≤ 3.5e-5, α = 0.5). Old
    path: the plain film pinned there too (routing would put it on the core's grid: a grid
    difference, not R_u's). Core: the ladder as a series element in absolute units against
    the core's own R_u = 0 run (the reversible layer at layers.REVERSIBLE_KS_S, as the core
    takes it behind R_u)."""
    monkeypatch.setattr(surface, "ROUTE_TRANSPORT_FILMS_TO_CORE", False)
    model, fn = PATHS[name]
    w = Waveform("CV", -0.4, 0.6, 0.1, n_cycles=2)
    area = 1e-5
    t = surface.simulate(model, area, w).time
    fag = FARADAY * area * model.Gamma_mol_cm2 * 1e4
    plain = _core_run(model, area, w, t) if routed else surface.simulate(model, area, w).current
    for alpha in (0.5, 0.8):
        exact = plain + 1e-5 * bgm.cpe_column(w, t, alpha)
        lad = surface.cpe_ladder(1e-5, alpha, surface.duration(w), t[1] - t[0])
        behind = replace(model, Ru_ohm=0.01)
        if routed:
            got = _core_run(behind, area, w, t, lad)
        else:
            lad = lad.scaled(fag)
            got = fag * getattr(surface, fn)(behind, w, t, 0.01 * fag, lad.c_inf, ladder=lad)
        assert np.max(np.abs(got - exact)) < 1e-4 * np.max(np.abs(exact)), (name, alpha)


@pytest.mark.parametrize("name, routed", PATH_ROUTES)
def test_alpha_near_one_behind_ru_is_todays_c_dl_behind_ru(name, routed, monkeypatch):
    """α = 1 − 1e-6 behind R_u (the ladder) equals C_dl = Q behind R_u on the same path to
    2e-5 of the largest current. Old path (`_on_core` bypassed, films unrouted): solver
    tolerances tightened so their own error does not hide the comparison (at the default
    rtol the layer paths differ by ≤ 1.4e-4, the C_dl run's own error being ~2e-5). Core
    (the held classes too, ROUTE_HELD_LAYERS_TO_CORE): ladder and C_dl on the same
    integrator at its shipped tolerances. α = 1 exactly runs the C_dl path: identical
    currents. The dispatch itself is test_alpha_one_behind_ru_dispatch_rule."""
    model, _ = PATHS[name]
    model = replace(model, Ru_ohm=500.0)
    w = Waveform("CV", -0.4, 0.6, 1.0)
    if routed:
        monkeypatch.setattr(surface, "ROUTE_HELD_LAYERS_TO_CORE", True)
    else:
        monkeypatch.setattr(surface, "KINETIC_RTOL", 1e-10)
        monkeypatch.setattr(surface, "OHMIC_FILM_RTOL", 1e-11)
        monkeypatch.setattr(surface, "_on_core", lambda *a: False)
        monkeypatch.setattr(surface, "ROUTE_TRANSPORT_FILMS_TO_CORE", False)  # D(θ)
    cdl = surface.simulate(model, 1e-5, w, Cdl_F=1e-5)
    one = surface.simulate(model, 1e-5, w, cpe=(1e-5, 1.0))
    assert np.array_equal(one.current, cdl.current)
    near = surface.simulate(model, 1e-5, w, cpe=(1e-5, 1 - 1e-6))
    assert ("surface_path" in near.metadata) is routed
    assert ("surface_path" in cdl.metadata) is routed
    big = np.max(np.abs(cdl.current))
    assert np.max(np.abs(near.current - cdl.current)) < 2e-5 * big


@pytest.mark.parametrize("name", ["reversible layer", "kinetic layer", "fast kinetic layer"])
def test_alpha_one_behind_ru_dispatch_rule(name, monkeypatch):
    """The dispatch at α → 1 behind R_u. α = 1 exactly (or Q = 0) is the capacitor
    C_dl = Q, so a finite-rate layer with k_s·t_scale ≥ DEVIATION_MIN_KT (k_s 1e3 at 1 V/s:
    26) runs on the native core as shipped; a slower one (k_s 1: 0.026) only with
    ROUTE_HELD_LAYERS_TO_CORE; a reversible one runs on the core as Nernst constraints. Any
    α < 1 is a CPE: it follows the same rule, judged with its C_∞, its ladder a series
    element on the core (the held ones keep the old path's ladder). Across α = 1 the current
    moves by at most the ladder's own 2e-5 (test above), plus for the held ones the
    behind-R_u gate (1e-5 of i_p) between core and old path: measured 2.6e-5 of the largest
    current at α = 1 − 1e-6."""
    if name == "fast kinetic layer":
        model = SurfaceModel(couples=(SurfaceCouple(ks_s=1e3),), Gamma_mol_cm2=1e-8)
    else:
        model = PATHS[name][0]
    model = replace(model, Ru_ohm=500.0)
    w = Waveform("CV", -0.4, 0.6, 1.0)
    on = lambda cpe: surface._on_core(model, cpe, 1e-5, w, 1e-5)  # noqa: E731
    # a reversible layer runs as Nernst constraints behind R_u (not held)
    fast = name in ("fast kinetic layer", "reversible layer")
    assert on(None) == fast
    assert on((1e-5, 1 - 1e-6)) == fast
    monkeypatch.setattr(surface, "ROUTE_HELD_LAYERS_TO_CORE", True)
    assert on(None)
    assert on((1e-5, 1 - 1e-6))
    monkeypatch.setattr(surface, "KINETIC_RTOL", 1e-10)
    monkeypatch.setattr(surface, "OHMIC_FILM_RTOL", 1e-11)
    one = surface.simulate(model, 1e-5, w, cpe=(1e-5, 1.0))
    monkeypatch.setattr(surface, "ROUTE_HELD_LAYERS_TO_CORE", False)
    near = surface.simulate(model, 1e-5, w, cpe=(1e-5, 1 - 1e-6))
    assert one.metadata["surface_path"] == surface.CORE_PATH_NOTE
    assert ("surface_path" in near.metadata) == fast
    big = np.max(np.abs(one.current))
    assert np.max(np.abs(near.current - one.current)) < (2e-5 + 1e-5) * big


@pytest.mark.parametrize("name", ["D(θ) film"])  # the one-coefficient paths retired
def test_film_jacobians_with_the_ladder_match_finite_differences(name, monkeypatch):
    """The analytic Jacobian handed to BDF, with the ladder's rows and columns (_ladder_jac),
    equals central differences at a state off equilibrium, branches carrying current."""
    model, _ = PATHS[name]
    captured = {}
    real = surface.solve_ivp
    # the C_dl run sizes the old path's state (the core is used otherwise)
    monkeypatch.setattr(surface, "ROUTE_TRANSPORT_FILMS_TO_CORE", False)

    def spy(fun, span, y0, **kw):
        captured.setdefault("call", (fun, kw["jac"], kw["args"], span, len(y0)))
        return real(fun, span, y0, **kw)

    monkeypatch.setattr(surface, "solve_ivp", spy)
    surface.simulate(replace(model, Ru_ohm=500.0), 1e-5, Waveform("CV", -0.4, 0.6, 1.0),
                     cpe=(1e-5, 0.7))  # fmt: skip
    fun, jac, args, (t0, t1), n = captured.pop("call")
    surface.simulate(replace(model, Ru_ohm=500.0), 1e-5, Waveform("CV", -0.4, 0.6, 1.0),
                     Cdl_F=1e-5)  # fmt: skip
    nb = n - captured["call"][4]  # the branches: the same run with C_dl has none
    rng = np.random.default_rng(1)
    y = 1e-3 * rng.standard_normal(n)  # deviations, a 1 mV drop, branch currents
    tt = 0.5 * (t0 + t1)
    analytic = jac(tt, y, *args).toarray()
    numeric = np.empty((n, n))
    for j in range(n):
        h = 1e-7 * max(abs(y[j]), 1e-3)
        yp, ym = y.copy(), y.copy()
        yp[j] += h
        ym[j] -= h
        numeric[:, j] = (fun(tt, yp, *args) - fun(tt, ym, *args)) / (2 * h)
    assert nb > 40
    assert np.max(np.abs(analytic - numeric)) < 1e-6 * np.abs(numeric).max()


def test_negligible_drop_with_a_cpe_is_the_plain_model_plus_the_series_circuit():
    """A drop ≤ 1e-6 of the narrowest width: the layer at E_eff = E plus the R_u–CPE circuit
    (the ladder alone), noted in the metadata; with an even shorter τ = (R_u·Q)^(1/α), where
    (τ/Δt)^α ≤ CPE_SERIES_LIMIT, the circuit's R_u → 0 limit Q·ψ_α."""
    w = Waveform("CV", -0.4, 0.6, 0.1)
    model = SurfaceModel(Gamma_mol_cm2=1e-11, Ru_ohm=0.3)
    sim = surface.simulate(model, 1e-6, w, cpe=(1e-6, 0.8))
    assert sim.metadata["ohmic_drop"] == surface.CPE_NEGLIGIBLE_NOTE
    plain = surface.simulate(replace(model, Ru_ohm=0.0), 1e-6, w)
    series = surface.cpe_series_current(w, plain.time, 0.3, 1e-6, 0.8)
    assert np.array_equal(sim.current, plain.current + series)
    psi = 1e-6 * bgm.cpe_column(w, plain.time, 0.8)
    assert np.max(np.abs(series - psi)) < 1e-3 * np.max(np.abs(psi))
    tiny = surface.simulate(replace(model, Ru_ohm=1e-9), 1e-6, w, cpe=(1e-6, 0.8))
    assert np.array_equal(tiny.current, plain.current + psi)


def test_negligible_drop_counts_the_cpes_own_drop():
    """A thin layer under a large CPE: the faradaic bound alone is below OHMIC_NEGLIGIBLE of
    the width, the CPE's R_u·Q·max|ψ_α| is not, so R_u is not negligible and the layer runs
    behind it (a version that dropped that term passed the other tests)."""
    w = Waveform("CV", -0.4, 0.6, 0.1)
    model = SurfaceModel(Gamma_mol_cm2=1e-11, Ru_ohm=1.0)
    w_s = surface.peak_scale_V(model)
    assert surface.ohmic_bound(model, 1e-6, w, 0.0) < 0.5 * surface.OHMIC_NEGLIGIBLE * w_s
    t = np.linspace(0.0, 10.0, 201)
    assert not surface._cpe_negligible(model, 1e-6, w, t, 1e-4, 0.8)
    assert surface._cpe_negligible(replace(model, Ru_ohm=1e-6), 1e-6, w, t, 1e-4, 0.8)
    sim = surface.simulate(model, 1e-6, w, cpe=(1e-4, 0.8))
    assert sim.metadata.get("ohmic_drop") != surface.CPE_NEGLIGIBLE_NOTE


def test_simulate_refuses_what_a_cpe_cannot_be():
    """A CPE replaces C_dl, α in [0.5, 1], Q finite ≥ 0; at R_u = 0 it adds Q·ψ_α."""
    w = Waveform("CV", -0.2, 0.3, 0.1)
    with pytest.raises(ValueError, match="replaces C_dl"):
        surface.simulate(LAYER, AREA_M2, w, Cdl_F=1e-6, cpe=(1e-6, 0.8))
    for bad in ((1e-6, 0.4), (-1e-6, 0.8), (float("nan"), 0.8)):
        with pytest.raises(ValueError, match="0.5 ≤ α ≤ 1"):
            surface.simulate(LAYER, AREA_M2, w, cpe=bad)
    plain = surface.simulate(LAYER, AREA_M2, w)
    with_cpe = surface.simulate(LAYER, AREA_M2, w, cpe=(3e-6, 0.8))
    np.testing.assert_allclose(
        with_cpe.current, plain.current + 3e-6 * bgm.cpe_column(w, plain.time, 0.8), rtol=1e-12
    )


@pytest.mark.slow
def test_cpe_behind_ru_stays_bounded_at_typical_film_values(monkeypatch):
    """The cost rule (it replaced an earlier rule against 1.x's timings): at typical film
    values (Γ = 1e-8 mol/cm² on 10 mm², R_u 0.2–1 kΩ, 0.01–1 V/s, Q = 10 µF s^(α−1), α = 0.5
    and 0.8) a CPE run on the native core takes ≤ 1.5× the RHS evaluations of the core's run
    with C_dl = Q and ≤ 20,000 per cycle; a run still on an old path (the held layer class
    k_s·t_scale < DEVIATION_MIN_KT; the reversible couple runs on the core as Nernst
    constraints, ≤ 1.08× measured) keeps < 3× its old path's C_dl run. Both runs take the
    same path: the holds are judged with C_∞ > 0 as with C_dl > 0. Counted, not timed: the
    RHS counts are deterministic; the wall times are not asserted."""
    count = [0]
    real_ivp, real_core = surface.solve_ivp, solution.simulate

    def spy_ivp(*a, **kws):
        sol = real_ivp(*a, **kws)
        count[0] += sol.nfev
        return sol

    def spy_core(*a, **kws):
        sim = real_core(*a, **kws)
        count[0] += sim.metadata["integrator"]["nfev"]
        return sim

    monkeypatch.setattr(surface, "solve_ivp", spy_ivp)
    monkeypatch.setattr(solution, "simulate", spy_core)

    def nfev(model, wave, **cap):
        count[0] = 0
        res = surface.simulate(model, 1e-5, wave, **cap)
        return count[0], "surface_path" in res.metadata

    for name, (base, _) in PATHS.items():
        for v in (0.01, 1.0):
            wave = Waveform("CV", -0.4, 0.6, v)
            for ru in (200.0, 1000.0):
                model = replace(base, Ru_ohm=ru)
                n1, core1 = nfev(model, wave, Cdl_F=1e-5)
                # held: k_s 1 at 1 V/s (k_s·t_scale 0.026). The reversible couple runs on
                # the core as Nernst constraints (no longer held)
                want = ("film" in name or name == "reversible layer"
                        or (name == "kinetic layer" and v == 0.01))  # fmt: skip
                assert n1 > 0 and core1 is want, (name, v, ru)
                for alpha in (0.5, 0.8):
                    n, core = nfev(model, wave, cpe=(1e-5, alpha))
                    assert n > 0 and core is want, (name, v, ru, alpha)
                    rule = 1.5 if core else 3.0
                    assert n <= rule * n1 and n <= 20_000, (name, v, ru, alpha, n, n1)


# ---- the fit -------------------------------------------------------------------------------


def _sweeps(model, alpha, q_of_rate):
    """Synthetic sweeps of `model` (behind its R_u) with a CPE, two cycles, noise-free."""
    out = []
    for v, q in q_of_rate.items():
        w = Waveform("CV", E_start=-0.2, E_vertex=0.3, scan_rate_V_s=v, n_cycles=2)
        s = surface.simulate(model, AREA_M2, w, cpe=(q, alpha))
        out.append(fit.Sweep(f"{v:g} V/s", s.potential, s.current, w, s.time))
    return out


@pytest.mark.slow
def test_fit_round_trip_behind_ru_per_sweep_and_shared_q():
    """The CPE fit behind R_u = 2 kΩ: layer + CPE (α = 0.75) at two rates, noise-free, from
    0.1 off in α: E0', Γ, α within 1e-3 and each Q within 1e-3 (Q per sweep); with share_Q
    one Q for both. The record says the CPE was simulated behind R_u, C_dl is NaN."""
    truth = replace(LAYER, Ru_ohm=2000.0)
    start = replace(START, Ru_ohm=2000.0)
    names = ["ET1.E0", "S.Gamma", "Cdl_uF", "CPE.alpha"]
    qs = {0.1: 3e-6, 1.0: 2.7e-6}
    out = fit.fit_sweeps(_sweeps(truth, 0.75, qs), start, PLANAR, names, workers=1,
                         capacitance=bgm.CPE(0.85))  # fmt: skip
    assert out.values["CPE.alpha"] == pytest.approx(0.75, abs=1e-3)
    assert out.values["S.Gamma"] == pytest.approx(2e-10, rel=1e-3)
    assert out.values["ET1.E0"] == pytest.approx(0.05, abs=1e-4)
    for sf, q in zip(out.sweeps, qs.values()):
        assert sf.cpe_Q_uF == pytest.approx(q * 1e6, rel=1e-3)
        assert np.isnan(sf.cdl_uF)
    assert out.capacitance["alpha_fitted"] is True
    assert "behind R_u" in out.capacitance["column"]
    same = _sweeps(truth, 0.75, dict.fromkeys(qs, 3e-6))
    shared = fit.fit_sweeps(same, start, PLANAR, names, workers=1,
                            capacitance=bgm.CPE(0.85, share_Q=True))  # fmt: skip
    got = [sf.cpe_Q_uF for sf in shared.sweeps]
    assert got == pytest.approx([3.0, 3.0], rel=1e-3) and len(set(got)) == 1
    assert shared.values["CPE.alpha"] == pytest.approx(0.75, abs=1e-3)


@pytest.mark.slow
def test_fit_with_alpha_held_at_one_behind_ru_is_the_c_dl_fit():
    """α held at 1 behind R_u is the capacitor C = Q: the same fit as with C_dl (same
    values, same curves), Q reported in C_dl's place."""
    truth = replace(LAYER, Ru_ohm=2000.0)
    w = Waveform("CV", E_start=-0.2, E_vertex=0.3, scan_rate_V_s=0.5)
    s = surface.simulate(truth, AREA_M2, w, Cdl_F=3e-6)
    sweeps = [fit.Sweep("a", s.potential, s.current, w, s.time)]
    start = replace(START, Ru_ohm=2000.0)
    a = fit.fit_sweeps(sweeps, start, PLANAR, ["ET1.E0", "Cdl_uF"], workers=1)
    b = fit.fit_sweeps(sweeps, start, PLANAR, ["ET1.E0", "Cdl_uF"], workers=1,
                       capacitance=bgm.CPE(1.0))  # fmt: skip
    assert b.values["ET1.E0"] == a.values["ET1.E0"]
    assert b.sweeps[0].cpe_Q_uF == a.sweeps[0].cdl_uF
    assert np.array_equal(b.sweeps[0].simulated_A, a.sweeps[0].simulated_A)
    assert "C = Q" in b.capacitance["column"]


def test_fit_takes_a_cpe_behind_ru_on_every_model_but_not_a_cut_cycle():
    """A solution model behind R_u fits a CPE (its ladder on the
    native core; tests/test_mixed_cpe.py has the round trips). A cut cycle behind R_u
    stays refused on every model kind, its earlier cycles' memory not being simulated
    through R_u."""
    w = Waveform("CV", E_start=-0.2, E_vertex=0.3, scan_rate_V_s=0.1)
    s = surface.simulate(LAYER, AREA_M2, w)
    t = np.linspace(0.0, s.time[-1], 81)
    i = np.interp(t, s.time, s.current)
    sweeps = [fit.Sweep("a", np.interp(t, s.time, s.potential), i, w, t)]
    out = fit.fit_sweeps(sweeps, Chemistry(Ru_ohm=100.0), PLANAR, ["Cdl_uF"], workers=1,
                         max_evaluations=2, capacitance=bgm.CPE(0.8))  # fmt: skip
    assert out.sweeps[0].cpe_Q_uF > 0 and "native core" in out.capacitance["column"]
    # the model card names the engine that ran, not numerics' Soft Potato
    assert "native engine" in out.model["regime"] and "cite" not in out.model
    cut = [fit.Sweep("a", s.potential, s.current, w, s.time, cycles_before=2)]
    for model in (replace(LAYER, Ru_ohm=100.0), Chemistry(Ru_ohm=100.0)):
        with pytest.raises(ValueError, match="earlier cycles"):
            fit.fit_sweeps(cut, model, PLANAR, ["Cdl_uF"], workers=1,
                           capacitance=bgm.CPE(0.8))  # fmt: skip


def test_fit_yaml_accepts_a_cpe_behind_ru_on_surface_and_solution_models():
    """fit.yaml: a surface model behind R_u loads with a CPE, and a solution
    model too (mixed: tests/test_mixed_cpe.py)."""
    cfg = FitConfig(
        chemistry=replace(START, Ru_ohm=100.0),
        electrode=PLANAR,
        waveform=Waveform(technique="CV"),
        fit=["ET1.E0", "Cdl_uF", "CPE.alpha"],
        read=ReadSpec(potential=0, current=1, time=2, current_unit="A", pattern="*.txt"),
        capacitance=bgm.CPE(0.85),
    )
    assert config.from_yaml(config.to_yaml(cfg)) == cfg
    solution = replace(cfg, chemistry=Chemistry(Ru_ohm=100.0), fit=["Cdl_uF"])
    assert config.from_yaml(config.to_yaml(solution)) == solution
