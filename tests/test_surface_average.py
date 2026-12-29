"""Interval-averaged current for every surface layer.

Langmuir is Frumkin at g = 0, so the returned current cannot change definition when an
interaction coefficient leaves 0: every layer (Langmuir, chains, E0' dispersion, Marcus,
the 1e⁻/1H⁺ square, the finite film; with and without R_u) returns the faradaic current
averaged over each output interval, Δz/Δt from the state at the bin ends.
Checks: the average equals Simpson's rule on each path's own sampled current (validated
against the closed forms in test_surface.py); the curve is continuous as β leaves 0; the
film's z is the integral of its profile (charge = Γ_T over a full oxidation); behind R_u
the faradaic part is averaged and the charging part sampled, as for Frumkin layers.
"""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import simpson

from echemlab import films, layers, surface
from echemlab.params import Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel, SurfaceSquare

T = 298.15
f = FARADAY / (GAS_CONSTANT * T)
AREA = 1e-6  # m²
GAMMA = 1e-10  # mol cm⁻²
QFG = FARADAY * AREA * GAMMA * 1e4  # C: the charge of a whole n = 1 layer
J2_BOUND = 3e-6  # of i_p: native core against the old path, R_u = 0

MODELS = {
    "langmuir-rev": SurfaceModel(Gamma_mol_cm2=GAMMA),
    "langmuir-kin": SurfaceModel(couples=(SurfaceCouple(ks_s=1.0),), Gamma_mol_cm2=GAMMA),
    "chain-kin": SurfaceModel(
        couples=(SurfaceCouple(E0=-0.1, ks_s=5.0), SurfaceCouple(E0=0.1, n=2, ks_s=50.0)),
        Gamma_mol_cm2=GAMMA,
    ),
    "dispersion-rev": SurfaceModel(Gamma_mol_cm2=GAMMA, sigma_E0_V=0.04),
    "dispersion-kin": SurfaceModel(
        couples=(SurfaceCouple(ks_s=5.0),), Gamma_mol_cm2=GAMMA, sigma_E0_V=0.04
    ),
    "marcus": SurfaceModel(couples=(SurfaceCouple(ks_s=2.0, lambda_eV=0.3),), Gamma_mol_cm2=GAMMA),
    "square-kin": SurfaceModel(
        couples=(SurfaceCouple(ks_s=20.0),),
        Gamma_mol_cm2=GAMMA,
        square=SurfaceSquare(pH=7.0, ks_s=20.0, kH_ox=1e9, kH_red=1e9),
    ),
    "film-thin": SurfaceModel(Gamma_mol_cm2=GAMMA, tau_film_s=0.05),
    "film-thick": SurfaceModel(Gamma_mol_cm2=GAMMA, tau_film_s=5.0),
    # kinetic films: κ = k_s·τ = 1, w ≈ 2 at 0.1 V/s
    "film-bv": SurfaceModel(
        couples=(SurfaceCouple(ks_s=2.0),), Gamma_mol_cm2=GAMMA, tau_film_s=0.5
    ),
    "film-marcus": SurfaceModel(
        couples=(SurfaceCouple(ks_s=2.0, lambda_eV=0.3),), Gamma_mol_cm2=GAMMA, tau_film_s=0.5
    ),
}


def _routed(model, wave, cdl=0.0) -> bool:
    """True when surface.simulate sends this film to the core."""
    return surface._film_on_core(model, None, AREA, wave, cdl)


def _core_sampled(model, wave, times, cdl=0.0):
    """The core film's own sampled current per FΓ (films.simulate, average=False; behind
    R_u the total, C_dl's current included) at any array of times."""
    times = np.asarray(times, float)
    ts, back = np.unique(times, return_inverse=True)
    res = films.simulate(model, AREA, wave, t_eval=ts, Cdl_F=cdl, average=False)
    return res.current[back.ravel()].reshape(times.shape) / QFG


def _sampled(model, wave, times):
    """The path's own sampled current per FΓ (average=False), as simulate routes it: a
    film and a kinetic square at R_u = 0 by the core (their old paths were retired), the
    rest by their old path."""
    if model.tau_film_s is not None:
        assert _routed(model, wave)
        return _core_sampled(model, wave, times)
    if model.square is not None and not model.reversible:
        times = np.asarray(times, float)
        ts, back = np.unique(times, return_inverse=True)
        res = layers.simulate(model, AREA, wave, t_eval=ts, average=False)
        return res.current[back.ravel()].reshape(times.shape) / QFG
    if model.square is not None:
        apparent = replace(model.couples[0], E0=surface.square_apparent_E0(model))
        rev = replace(model, couples=(apparent,), square=None)
        return surface._reversible_layer(rev, wave, times, average=False)
    if all(c.reversible for c in model.couples):
        return surface._reversible_layer(model, wave, times, average=False)
    return surface._kinetic_layer(model, wave, times, average=False)


def _bin_average_of_sampled(model, wave, times, sub=200):
    """Simpson average (sub panels) of the sampled current over each output interval."""
    mid = 0.5 * (times[1:] + times[:-1])
    lo, hi = np.concatenate([times[:1], mid]), np.concatenate([mid, times[-1:]])
    grid = np.linspace(lo, hi, sub + 1, axis=1)
    i = _sampled(model, wave, grid.ravel()).reshape(grid.shape)
    return simpson(i, x=grid, axis=1) / (hi - lo)


@pytest.mark.parametrize("name", list(MODELS))
def test_every_layer_returns_the_interval_average(name):
    """The returned current is the bin average of the sampled one, to 1e-6 of i_p.

    Two-cycle CV on a 10 mV grid (vertices inside bins); the sampled currents are those
    test_surface.py validates against Laviron 1979, Clark & Bowden, Weber & Creager,
    Laviron 1980 and Aoki 1983. The two differ by far more than the tolerance here.
    The film's two observables of one solution, the flux at ξ = 0 and the change of
    ∫ z dξ, differ by the solver's state error (FILM_RTOL = 1e-7 on u): measured 1.8e-6
    of i_p for the thick film, so 1e-5 there, well inside the film's 3e-4 accuracy
    against Aoki's convolution (test_surface.py).
    """
    model = MODELS[name]
    wave = Waveform("CV", -0.4, 0.4, 0.1, n_cycles=2)
    times = np.linspace(0, surface.duration(wave), 321)
    got = surface.simulate(model, AREA, wave, t_eval=times).current / QFG
    ref = _bin_average_of_sampled(model, wave, times)
    ip = np.max(np.abs(ref))
    tol = 1e-5 if model.tau_film_s is not None else 1e-6
    assert np.max(np.abs(got - ref)) < tol * ip
    assert np.max(np.abs(_sampled(model, wave, times) - ref)) > 1e-4 * ip


def test_reversible_langmuir_average_is_the_closed_form_difference():
    """n·Δx_O/Δt of the Nernst fractions, x_O = 1/(1 + exp(-f(E - E0'))), on an uneven grid."""
    model = SurfaceModel(couples=(SurfaceCouple(E0=0.02, n=2),), Gamma_mol_cm2=GAMMA)
    wave = Waveform("LSV", -0.2, 0.2, 0.1)
    times = np.array([0.0, 0.5, 1.7, 2.0, 2.05, 4.0])
    got = surface.simulate(model, AREA, wave, t_eval=times).current / QFG
    edges = np.array([0.0, 0.25, 1.1, 1.85, 2.025, 3.025, 4.0])
    x_o = 1 / (1 + np.exp(-2 * f * (-0.2 + 0.1 * edges - 0.02)))
    assert got == pytest.approx(2 * np.diff(x_o) / np.diff(edges), rel=1e-9, abs=1e-12)


@pytest.mark.parametrize("ks", [math.inf, 1.0], ids=["reversible", "kinetic"])
@pytest.mark.parametrize("ru", [0.0, 1.0], ids=["no-Ru", "Ru"])
def test_the_curve_is_continuous_as_beta_leaves_zero(ks, ru):
    """β = 0 (Langmuir) and β = 1e-12 (Frumkin) give the same curve on a 2.5 mV grid.

    Before the averaged rule they differed by 2e-4 of i_p (Langmuir sampled, Frumkin averaged). The
    kinetic paths solve the same ODE in two forms (R(d) for Langmuir, the Laviron–Roullier
    rate on x for Frumkin), so they agree to the solver tolerance (KINETIC_RTOL = 1e-7;
    measured 4e-7 of i_p), the reversible ones to rounding.
    """
    lang = SurfaceModel(couples=(SurfaceCouple(E0=0.05, ks_s=ks),), Gamma_mol_cm2=GAMMA)
    lang = replace(lang, Ru_ohm=ru)
    tol = 1e-8 if math.isinf(ks) else 2e-6
    wave = Waveform("CV", -0.3, 0.3, 0.05)
    times = np.linspace(0, surface.duration(wave), 481)
    if ru:
        assert not surface.ohmic_negligible(lang, AREA, wave, 1e-10)
    cdl = 1e-10 if ru else 0.0  # C_dl = 0 behind R_u is slow for a kinetic layer
    a = surface.simulate(lang, AREA, wave, t_eval=times, Cdl_F=cdl).current
    b = surface.simulate(replace(lang, beta=1e-12), AREA, wave, t_eval=times, Cdl_F=cdl)
    b = b.current
    assert np.max(np.abs(a - b)) < tol * np.max(np.abs(a))


@pytest.mark.parametrize("tau", [0.05, 5.0], ids=["thin", "thick"])
def test_film_charge_is_the_integral_of_its_profile(tau):
    """The film's z is ∫ z(ξ) dξ: an LSV far through the wave passes the whole Γ_T.

    Σ current × bin = z(end) - z(start); at the end the thick film is not fully oxidised,
    so the reference is the integral of the profile the solver holds there (h·u + z_b).
    """
    model = SurfaceModel(Gamma_mol_cm2=GAMMA, tau_film_s=tau)
    wave = Waveform("LSV", -0.4, 0.6, 0.1)
    times = np.linspace(0, surface.duration(wave), 101)
    got = surface.simulate(model, AREA, wave, t_eval=times).current / QFG
    bins = np.diff(np.concatenate([times[:1], 0.5 * (times[1:] + times[:-1]), times[-1:]]))
    charge = float(np.sum(got * bins))
    if tau < 1:
        assert charge == pytest.approx(1.0, rel=1e-6)
    else:
        assert 0.1 < charge < 1.0  # thick: not all of it oxidised in 10 s
    # The sampled flux integrated finely agrees (the average telescopes, the flux does not)
    fine = np.linspace(0, surface.duration(wave), 20001)
    flux = _sampled(model, wave, fine)
    assert charge == pytest.approx(simpson(flux, x=fine), rel=1e-5)


@pytest.mark.parametrize("name", ["langmuir-rev", "langmuir-kin", "dispersion-kin", "square-kin"])
def test_layer_behind_r_u_averages_its_faradaic_current(name):
    """R_u > 0: averaged faradaic + sampled charging; a small R_u joins R_u = 0.

    10 mV grid, R_u = 1 Ω (not negligible), C_dl = 2 µF (C_dl·v a quarter of i_p or
    more, R_u·C_dl = 1e-7 s): within 2e-3 of i_p of the R_u = 0 curve except at the
    programme start and the vertex, where the RC current is still turning; at the vertex
    the charging current is the incoming +C_dl·v (an averaged one would be ~0).
    """
    model = MODELS[name]
    wave = Waveform("CV", -0.3, 0.3, 0.1)
    times = np.linspace(0, surface.duration(wave), 121)
    cdl = 2e-6
    plain = surface.simulate(model, AREA, wave, t_eval=times, Cdl_F=cdl).current
    behind = replace(model, Ru_ohm=1.0)
    assert not surface.ohmic_negligible(behind, AREA, wave, cdl)
    got = surface.simulate(behind, AREA, wave, t_eval=times, Cdl_F=cdl).current
    keep = np.ones(times.size, bool)
    keep[[0, 60]] = False
    ip = np.max(np.abs(plain))
    assert np.max(np.abs(got - plain)[keep]) < 2e-3 * ip
    assert got[60] == pytest.approx(plain[60] + 2 * cdl * 0.1, abs=2e-3 * ip)


def test_film_behind_r_u_averages_its_faradaic_current():
    """Finite film behind R_u: the same rule, z = h·u + z_b(E_eff)."""
    model = SurfaceModel(Gamma_mol_cm2=GAMMA, tau_film_s=0.05)
    wave = Waveform("CV", -0.3, 0.3, 0.1)
    times = np.linspace(0, surface.duration(wave), 121)
    cdl = 2e-6
    plain = surface.simulate(model, AREA, wave, t_eval=times, Cdl_F=cdl).current
    behind = replace(model, Ru_ohm=1.0)
    assert not surface.ohmic_negligible(behind, AREA, wave, cdl)
    got = surface.simulate(behind, AREA, wave, t_eval=times, Cdl_F=cdl).current
    keep = np.ones(times.size, bool)
    keep[[0, 60]] = False
    ip = np.max(np.abs(plain))
    assert np.max(np.abs(got - plain)[keep]) < 2e-3 * ip
    assert got[60] == pytest.approx(plain[60] + 2 * cdl * 0.1, abs=2e-3 * ip)


@pytest.mark.parametrize("name", ["langmuir-rev", "langmuir-kin", "square-kin", "film-thin"])
def test_one_output_time_is_the_instantaneous_current_with_a_note(name):
    """A single output time has no interval: the sampled value, and the metadata says so.

    The reference is the old path's own sampled current (_sampled). A layer routed to the
    native core (langmuir-kin, square-kin) is a different integrator, so it meets the
    3e-6 of i_p bound (measured 9e-8 relative), not the old path's 1e-9 against itself;
    so does a film routed there, against its own sampler run on other output times."""
    model = MODELS[name]
    wave = Waveform("LSV", -0.3, 0.3, 0.1)
    one = np.array([3.0])
    res = surface.simulate(model, AREA, wave, t_eval=one)
    ref = _sampled(model, wave, one)[0]
    core_film = model.tau_film_s is not None and _routed(model, wave)
    if surface._on_core(model, None, AREA, wave, 0.0) or core_film:
        ip = np.max(np.abs(_sampled(model, wave, np.linspace(0, surface.duration(wave), 601))))
        assert res.current[0] / QFG == pytest.approx(ref, abs=J2_BOUND * ip)
    else:
        assert res.current[0] / QFG == pytest.approx(ref, rel=1e-9)
    assert res.metadata["surface_current"].startswith("one output time")
    many = surface.simulate(model, AREA, wave, t_eval=np.array([1.0, 3.0]))
    assert "surface_current" not in many.metadata


def test_tail_current_is_not_rounding_noise():
    """Far past the wave z ≈ N_k: the pair form keeps the averaged tail at its true size.

    At E - E0' = +0.6 V the reversible current is ~exp(-23) of nfv; Σ N_j x_j alone
    would leave ulp noise of N_k (≈ 1e-14 of nfv per mV bin) there.
    """
    model = SurfaceModel(Gamma_mol_cm2=GAMMA)
    wave = Waveform("LSV", 0.55, 0.65, 0.1)
    times = np.linspace(0, surface.duration(wave), 101)
    got = surface.simulate(model, AREA, wave, t_eval=times).current / QFG
    ref = _bin_average_of_sampled(model, wave, times)
    assert got == pytest.approx(ref, rel=1e-6, abs=0)  # the default abs hid 7e-4


def test_chain_middle_plateau_is_not_rounding_noise():
    """Between two waves z ≈ N_1; with only the forms about N_0 and N_k
    the bins were 0 or a 2e-14 spike against an analytic 1e-16-3e-16 of nfv.

    Couples at ±1 V, reversible, LSV -0.05 to 0.05 V: the closed form is
    Δ⟨N⟩/Δt with ⟨N⟩ - 1 = x_2 - x_0, each tiny and computed without cancellation.
    """
    model = SurfaceModel(
        couples=(SurfaceCouple(E0=-1.0), SurfaceCouple(E0=1.0)), Gamma_mol_cm2=GAMMA
    )
    wave = Waveform("LSV", -0.05, 0.05, 0.1)
    times = np.linspace(0, surface.duration(wave), 101)
    got = surface.simulate(model, AREA, wave, t_eval=times).current / QFG
    edges = np.concatenate([times[:1], 0.5 * (times[1:] + times[:-1]), times[-1:]])
    E = -0.05 + 0.1 * edges
    logs = np.stack([np.zeros_like(E), f * (E + 1.0), f * (E + 1.0) + f * (E - 1.0)])
    x = np.exp(logs - logs.max(axis=0))
    x /= x.sum(axis=0)
    ref = np.diff(x[2] - x[0]) / np.diff(edges)
    assert np.all(ref > 0)
    assert got == pytest.approx(ref, rel=1e-6, abs=0)


OHMIC_MODELS = {
    **{k: MODELS[k] for k in ("langmuir-rev", "langmuir-kin", "chain-kin", "dispersion-kin")},
    "marcus": MODELS["marcus"],
    "square-kin": MODELS["square-kin"],
    "square-rev": SurfaceModel(Gamma_mol_cm2=GAMMA, square=SurfaceSquare(pH=7.0)),
    "film-thin": MODELS["film-thin"],
    "film-bv": MODELS["film-bv"],
    "film-marcus": MODELS["film-marcus"],
}


@pytest.mark.slow
@pytest.mark.parametrize("name", list(OHMIC_MODELS))
def test_r_u_paths_average_the_faradaic_current(name):
    """Behind an R_u that moves the curve by ~3 %, the returned current is
    Simpson's rule (200 panels per bin) on the path's own sampled total to 1e-6 of i_p.

    C_dl = 0.1 nF (R_u·C_dl = 2 µs) keeps the charging current C_dl·v at 1e-4 of i_p and
    smooth: sampled in the returned current and averaged in the reference, it differs by
    ~3e-8 of i_p inside the sweep, by up to 2·C_dl·v only in the start and vertex bins,
    which are left out. The check cannot be passed by a sampled faradaic current, which
    differs from the reference by > 1e-4 of i_p on this 10 mV grid. (C_dl = 0 exactly runs
    too, but its floored c makes R_u·c ~1e-11 s: a kinetic layer took 120 s, a chain over
    10 min.)
    """
    model = replace(OHMIC_MODELS[name], Ru_ohm=2e4)
    wave = Waveform("CV", -0.4, 0.4, 0.1)
    times = np.linspace(0, surface.duration(wave), 161)
    cdl = 1e-10
    assert not surface.ohmic_negligible(model, AREA, wave, cdl)
    r = model.Ru_ohm * QFG

    def sampled(tq):
        """The path's own sampled total per FΓ (the core's for a film)."""
        if model.tau_film_s is not None:
            assert _routed(model, wave, cdl)
            return _core_sampled(model, wave, tq, cdl)
        return surface._ohmic_layer(model, wave, tq, r, cdl / QFG, average=False)

    mid = 0.5 * (times[1:] + times[:-1])
    lo, hi = np.concatenate([times[:1], mid]), np.concatenate([mid, times[-1:]])
    grid = np.linspace(lo, hi, 201, axis=1)
    ref = simpson(sampled(grid.ravel()).reshape(grid.shape), x=grid, axis=1) / (hi - lo)
    got = surface.simulate(model, AREA, wave, t_eval=times, Cdl_F=cdl).current / QFG
    ip = np.max(np.abs(ref))
    keep = np.ones(times.size, bool)
    keep[[0, 80]] = False  # programme start and vertex
    assert np.max(np.abs(got - ref)[keep]) < 1e-6 * ip
    assert np.max(np.abs(sampled(times) - ref)) > 1e-4 * ip
    plain = surface.simulate(replace(model, Ru_ohm=0.0), AREA, wave, t_eval=times, Cdl_F=cdl)
    plain = plain.current
    assert np.max(np.abs(got * QFG - plain)) > 0.01 * np.max(np.abs(plain))  # R_u matters


@pytest.mark.parametrize("name", ["film-bv", "film-marcus"])
def test_kinetic_film_charge_per_interval(name):
    """The averaged rule on a kinetic film: on a coarse, non-uniform grid each
    returned current × its interval is the charge the film took up over that interval.

    The reference is the electrode-side flux (the boundary rate law, an observable
    independent of the profile integral the average differences) integrated by Simpson
    over each interval (400 panels); the vertex sits on an interval edge, so no panel
    straddles the kink. Spacings 30-120 mV: the flux at the output time misses the
    interval charge by ~6 % of the largest one (measured), the average matches it to the
    solver's state error (measured 3-4e-7). Over the full CV the film returns to its
    start: the charges sum to zero.
    """
    model = MODELS[name]
    wave = Waveform("CV", -0.4, 0.4, 0.1)
    vertex = surface.duration(wave) / 2
    left = np.array([0.0, 0.4, 1.1, 2.3, 3.0, 3.5, 3.8, 4.3, 5.0, 5.6, 6.4, 7.2, 7.75])
    times = np.concatenate([left, 2 * vertex - left[::-1]])  # midpoint 8.0 s = vertex
    got = surface.simulate(model, AREA, wave, t_eval=times).current / QFG
    mid = 0.5 * (times[1:] + times[:-1])
    lo, hi = np.concatenate([times[:1], mid]), np.concatenate([mid, times[-1:]])
    assert np.any(np.isclose(hi, vertex, rtol=0, atol=1e-12))
    grid = np.linspace(lo, hi, 401, axis=1)
    flux = _sampled(model, wave, grid.ravel()).reshape(grid.shape)
    charge = simpson(flux, x=grid, axis=1)  # per FΓ: electrons taken from the film
    scale = np.max(np.abs(charge))
    assert np.max(np.abs(got * (hi - lo) - charge)) < 2e-6 * scale
    sampled = _sampled(model, wave, times)
    assert np.max(np.abs(sampled * (hi - lo) - charge)) > 1e-2 * scale  # measurable
    assert abs(np.sum(got * (hi - lo))) < 2e-6 * scale


@pytest.mark.parametrize("name", ["film-bv", "film-marcus"])
def test_kinetic_film_behind_r_u_charge_per_interval(name):
    """Behind R_u the kinetic film's faradaic part is averaged too. On the core (the run
    surface.simulate makes, its own sampled total).

    Same coarse grid, R_u = 2e4 Ω (not negligible), C_dl = 0.1 nF: the charging current
    c·dE_eff/dt is ~1e-4 of i_p and smooth, so its sample and its average agree except in
    the start bin and the two bins at the vertex (left out). Elsewhere the returned
    current × interval is the Simpson charge of the path's own sampled total, and the
    sampled total misses it by more than 1 %.
    """
    model = replace(MODELS[name], Ru_ohm=2e4)
    wave = Waveform("CV", -0.4, 0.4, 0.1)
    vertex = surface.duration(wave) / 2
    left = np.array([0.0, 0.4, 1.1, 2.3, 3.0, 3.5, 3.8, 4.3, 5.0, 5.6, 6.4, 7.2, 7.75])
    times = np.concatenate([left, 2 * vertex - left[::-1]])
    cdl = 1e-10
    assert not surface.ohmic_negligible(model, AREA, wave, cdl)
    got = surface.simulate(model, AREA, wave, t_eval=times, Cdl_F=cdl).current / QFG
    total = _core_sampled(model, wave, times, cdl)
    mid = 0.5 * (times[1:] + times[:-1])
    lo, hi = np.concatenate([times[:1], mid]), np.concatenate([mid, times[-1:]])
    grid = np.linspace(lo, hi, 401, axis=1)
    fine = _core_sampled(model, wave, grid.ravel(), cdl)
    charge = simpson(fine.reshape(grid.shape), x=grid, axis=1)
    scale = np.max(np.abs(charge))
    keep = np.ones(times.size, bool)
    keep[[0, left.size - 1, left.size]] = False
    assert np.max(np.abs(got * (hi - lo) - charge)[keep]) < 2e-6 * scale  # measured 5e-7
    assert np.max(np.abs(total * (hi - lo) - charge)[keep]) > 1e-2 * scale
