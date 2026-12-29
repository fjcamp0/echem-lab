"""The fit's Jacobian from sensitivities through the layers, films, mixed and
programme routes.

What is checked: each route's sensitivity run returns the plain run's current bit for bit
and ∂current/∂key of its own current (averaged from charges or from a deviation layer's or a
film's states, observed per step or pulse, picked at the fit's times), against central
differences of the plain fit run; keys a route cannot answer (a surface's area, a mixed
model's D and bulk, a layer on an old path; a film's and a mixed layer's own keys are
answered) stay NaN, so the fit differences them; the core counts its exact holds' solves
apart (hold_nlu) and the counted cost weighs them by that count; at the fit's start the
mixed Jacobian agrees with the differences within their DIFF_STEP noise on one fit per route
(surface, film, mixed, staircase) and the fitted values agree both ways.
"""

from dataclasses import replace

import numpy as np
import pytest
from scipy.optimize._numdiff import approx_derivative
from test_equilibrium_rows import _refused

from echemlab import engine, fit, lumping, mixed, surface
from echemlab.params import Acquisition, Chemistry, Electrode, Numerics, Pulse, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

NATIVE = Numerics(engine="native")
EL = Electrode(geometry="planar", area_mm2=1.0)
AREA = 1e-6
LAYER_CV = Waveform("CV", -0.2, 0.3, 0.1)
STAIR = replace(Waveform("CV", 0.2, -0.1, 0.1),
                acquisition=Acquisition("staircase", "averaged", step_V=0.005))  # fmt: skip
SWV = Waveform("SWV", E_start=0.2, pulse=Pulse(E_end=-0.1, step_V=0.01, t_pulse_s=0.02,
                                                 amplitude_V=0.025))  # fmt: skip
LAYER_KEYS = ["ET1.E0", "ET1.ks", "ET1.alpha", "S.Gamma"]
CA = Waveform("CA", E_start=0.2, E_step=-0.1, duration_s=0.5)


def _layer(ks=5.0, ru=0.0, gamma=1e-10, **kw):
    """A Langmuir BV layer (k_s 5 s⁻¹: k_s·t_scale 1.3 on LAYER_CV, the deviation form;
    1 s⁻¹: the absolute form); Γ 1e-9 behind R_u, so its column is above the noise."""
    cpl = SurfaceCouple(E0=0.05, ks_s=ks, alpha=0.45)
    return SurfaceModel(couples=(cpl,), Gamma_mol_cm2=gamma, Ru_ohm=ru, **kw)


def _bv(ru=0.0):
    """A BV solution couple, k⁰ 5e-3 cm/s (the programmes' synthetic case)."""
    chem = Chemistry(E0=0.05, kinetics="butler_volmer", k0_cm_s=5e-3, Ru_ohm=ru)
    return lumping.reduce(engine.resolve(chem, None)).spec


def _mixed(ru=0.0):
    """The Med model (mixed.med_model): a layer releasing Med⁺, oxidised again in solution
    (ET1 there)."""
    return mixed.med_model(0.2, 1e-10, 2e-10, E0_2=0.5, Ru_ohm=ru)


MIXED_CV = Waveform("CV", -0.1, 0.7, 0.1)
# name -> (model, wave, C_dl (F; None: a plain job, R_u = 0), keys, which stay NaN)
ROUTES = {
    "deviation layer": (_layer(), LAYER_CV, None, LAYER_KEYS + ["E.area_mm2"],
                        {"E.area_mm2"}),
    "absolute layer": (_layer(1.0), LAYER_CV, None, LAYER_KEYS, set()),
    "layer behind R_u": (_layer(5.0, 200.0, 1e-9), LAYER_CV, 1e-6,
                         LAYER_KEYS + ["S.Ru_ohm", "Cdl_uF"], set()),
    "film behind R_u": (replace(_layer(5.0, 200.0, 1e-9), tau_film_s=0.05), LAYER_CV, 1e-6,
                        ["ET1.E0", "S.tau_film", "S.Ru_ohm", "Cdl_uF"], set()),
    "mixed": (_mixed(), MIXED_CV, None,
              ["sol.ET1.E0", "sol.ET1.k0", "sol.D.all", "ads.ET1.E0", "X1.k_des"],
              {"sol.D.all"}),
    "solution staircase": (_bv(), STAIR, None, ["ET1.E0", "ET1.k0", "E.area_mm2"], set()),
    "solution SWV": (_bv(), SWV, None, ["ET1.E0", "ET1.k0"], set()),
    # a CA of currents is engine.run's sampled run, not a programme's
    "solution CA": (_bv(), CA, None, ["ET1.E0", "ET1.k0", "D.all"], set()),
    "solution CA behind R_u": (_bv(200.0), CA, 1e-6, ["ET1.k0", "S.Ru_ohm", "Cdl_uF"], set()),
    "layer staircase": (_layer(), replace(LAYER_CV, acquisition=STAIR.acquisition), None,
                        LAYER_KEYS, set()),
}  # fmt: skip
SLOW_ROUTES = {"layer behind R_u", "film behind R_u", "mixed"}


def _times(model, wave):
    """The output times a plain run gives (a fit's data times)."""
    if isinstance(model, SurfaceModel):
        return surface.simulate(model, AREA, wave).time
    if isinstance(model, mixed.MixedModel):
        return mixed.simulate(model, EL, wave).time
    return engine.run(model, EL, wave, numerics=NATIVE).time


def _job(model, wave, cdl, t, el=EL):
    """(the fit's job tuple, coupled)."""
    if cdl is None:
        return (model, el, wave, t, None, NATIVE), False
    return (model, el, wave, t, None, cdl, None, NATIVE), True


def _plain(job, coupled):
    """The plain fit run's current."""
    return fit._current_of(fit._simulate_coupled(job) if coupled else fit._simulate(job))


def _moved(model, cdl, key, value):
    """(model, C_dl, electrode) with one key at `value`."""
    if key == "Cdl_uF":
        return model, value * 1e-6, EL
    if key == "E.area_mm2":
        return model, cdl, replace(EL, area_mm2=value)
    return model.with_value(key, value), cdl, EL


def _value(model, cdl, key):
    if key == "Cdl_uF":
        return cdl * 1e6
    return EL.area_mm2 if key == "E.area_mm2" else model.get(key)


def _central(model, wave, cdl, t, coupled, key):
    """∂current/∂key by central differences of plain fit runs, Richardson over h, h/2
    (h 1e-3 of the value, 1 mV for E⁰)."""
    v = _value(model, cdl, key)
    h = 1e-3 if key.endswith("E0") else 1e-3 * abs(v)
    cols = []
    for hh in (h, h / 2):
        runs = []
        for x in (v + hh, v - hh):
            m, c, el = _moved(model, cdl, key, x)
            runs.append(_plain(_job(m, wave, c, t, el)[0], coupled))
        cols.append((runs[0] - runs[1]) / (2 * hh))
    return (4 * cols[1] - cols[0]) / 3, np.abs(cols[1] - cols[0]).max()


ROUTE_PARAMS = [pytest.param(name, marks=pytest.mark.slow) if name in SLOW_ROUTES else name
                for name in ROUTES]  # fmt: skip


@pytest.mark.usefixtures("mmr_fit")
@pytest.mark.parametrize("name", ROUTE_PARAMS)
def test_route_sensitivities_match_the_plain_runs_differences(name):
    """Every route: the sensitivity run's current is the plain run's bit for bit, its work
    is counted, each answered column agrees with central differences of plain fit runs
    within 2e-3 of the column's maximum or 3× the references' own noise (h vs h/2), and
    the keys the route cannot answer stay NaN (the fit differences them)."""
    model, wave, cdl, keys, unanswered = ROUTES[name]
    t = _times(model, wave)
    job, coupled = _job(model, wave, cdl, t)
    res, d, work = fit._simulate_sens((job, coupled, tuple(keys)))
    assert np.array_equal(fit._current_of(res), _plain(job, coupled))
    assert work is not None and work[0] > 0 and work[1] > 0
    for j, key in enumerate(keys):
        if key in unanswered:
            assert np.isnan(d[:, j]).all(), key
            continue
        assert np.isfinite(d[:, j]).all(), key
        ref, noise = _central(model, wave, cdl, t, coupled, key)
        top = np.abs(ref).max()
        err = np.abs(d[:, j] - ref).max()
        print(f"{name} {key}: {err / top:.2e} (reference noise {noise / top:.1e})")
        assert err <= max(2e-3 * top, 3 * noise), (key, err / top, noise / top)


def test_a_held_layer_answers_nothing_and_is_refused_before_a_probe():
    """A slow layer behind R_u (k_s·t_scale 0.41 < layers.DEVIATION_MIN_KT) is held on its old
    path: _sens_refusal names it, so the fit differences without a probe; its sensitivity
    run returns the plain current, no column and no work."""
    model = SurfaceModel(couples=(SurfaceCouple(E0=0.05, ks_s=8.0),), Gamma_mol_cm2=2e-11,
                         Ru_ohm=400.0)  # fmt: skip
    wave = Waveform("CV", -0.6, 0.6, 0.5)
    t = np.linspace(0.0, 4.8, 201)
    job, coupled = _job(model, wave, 3e-8, t)
    assert "old surface path" in fit._sens_refusal(job, coupled)
    res, d, work = fit._simulate_sens((job, coupled, ("S.Gamma", "ET1.E0", "Cdl_uF")))
    assert np.array_equal(fit._current_of(res), _plain(job, coupled))
    assert np.isnan(d).all() and work is None


@pytest.mark.parametrize(
    ("model", "why"),
    [
        (SurfaceModel(couples=(SurfaceCouple(E0=0.05),)), "closed form"),
        (_layer(5.0, 1.0, 1e-12), "negligible-drop"),
    ],
)
def test_surface_runs_without_a_core_are_refused(model, why):
    """A Nernstian layer's closed form (a staircase at R_u = 0) and the negligible-drop
    shortcut behind R_u run no core: refused by name, no probe."""
    wave = replace(LAYER_CV, acquisition=STAIR.acquisition) if why == "closed form" else LAYER_CV
    job, coupled = _job(model, wave, None if why == "closed form" else 1e-12, np.ones(3))
    assert why in fit._sens_refusal(job, coupled)


def test_cell_cpe_and_charge_fits_are_refused():
    """An R_u law or R_p, a CPE behind R_u and chronocoulometry (charge data) keep
    differences, on every route."""
    t = np.ones(3)
    job = (_layer(), EL, LAYER_CV, t, None, NATIVE, {"R_p_ohm": 1e3})
    assert "R_u law" in fit._sens_refusal(job, False)
    job = (_layer(ru=100.0), EL, LAYER_CV, t, None, (1e-6, 0.9), None, NATIVE)
    assert "CPE" in fit._sens_refusal(job, True)
    cc = Waveform("CA", E_step=-0.1, duration_s=0.5, observation="charge")
    assert "charge" in fit._sens_refusal((_bv(), EL, cc, t, None, NATIVE), False)


@pytest.mark.parametrize("which", ["deviation layer", "absolute layer", "film", "mixed",
                                   "mixed CA", "layer CA"])  # fmt: skip
def test_the_area_is_never_answered_through_a_block(which):
    """A deviation layer's and a film's average from the states, and every
    block's scales, carry the electrode area the core's own derivative does not see (the
    area column read 0 against 9.2e-8 A/mm² by differences): the routes never ask the core
    for it, so the fit differences it."""
    wave, keys = LAYER_CV, ("E.area_mm2", "S.Ru_ohm")
    if which == "mixed":
        res = mixed.simulate(_mixed(), EL, MIXED_CV, sens_keys=("E.area_mm2", "ET1.E0"))
    elif which == "mixed CA":  # the programme routes too
        ca = Waveform("CA", E_start=-0.1, E_step=0.6, duration_s=0.5)
        res = mixed.simulate(_mixed(), EL, ca, sens_keys=("E.area_mm2", "ET1.E0"))
    elif which == "layer CA":
        ca = Waveform("CA", E_start=-0.2, E_step=0.3, duration_s=0.5)
        res = surface.simulate(_layer(), AREA, ca, sens_keys=("E.area_mm2", "ET1.E0"))
    else:
        model = {"deviation layer": _layer(), "absolute layer": _layer(1.0),
                 "film": replace(_layer(), tau_film_s=0.05)}[which]  # fmt: skip
        res = surface.simulate(model, AREA, wave, t_eval=np.linspace(0.0, 10.0, 101),
                               sens_keys=keys)  # fmt: skip
    assert res.sens is not None and "E.area_mm2" not in res.sens.keys


def test_a_mixed_model_maps_its_solution_keys_to_the_core():
    """_core_key: sol.<transfer or rate key> → the core's own; D and the bulk → None (the
    layer's rate cap reads them, and the core cannot add the block's share to its own);
    the layer's and the exchanges' keys → themselves (LawLayerBlock's dparams),
    and a film's (its FilmBlock's); a surface's keys, a film's included, are its
    block's, its area none."""
    m = _mixed()
    assert fit._core_key(m, "sol.ET1.E0") == "ET1.E0"
    assert fit._core_key(m, "sol.ET1.alpha") == "ET1.alpha"
    assert fit._core_key(m, "S.Ru_ohm") == "S.Ru_ohm"
    for key in ("sol.D.all", "sol.S.c_mM"):
        assert fit._core_key(m, key) is None, key
    for key in ("ads.ET1.E0", "X1.k_des", "S.Gamma_max"):
        assert fit._core_key(m, key) == key
    film = replace(m, surface=replace(m.surface, tau_film_s=0.05))
    assert fit._core_key(film, "ads.ET1.E0") == "ads.ET1.E0"  # FilmBlock's
    assert fit._core_key(film, "sol.D.all") is None
    behind = replace(film, Ru_ohm=300.0)  # behind R_u too
    assert fit._core_key(behind, "ads.S.tau_film") == "ads.S.tau_film"
    # a kinetic square's law owns no key (its protonations, K0): no probe that answers
    # nothing (see test_mixed_square_per_file_ph_reaches_the_pool)
    sq = _mixed_laws_model("square_kinetic")
    for key in sq.param_keys():
        if not key.startswith("sol.") and key != "S.Ru_ohm":
            assert fit._core_key(sq, key) is None, key
    assert fit._core_key(_layer(), "ET1.ks") == "ET1.ks"
    assert fit._core_key(_layer(), "E.area_mm2") is None
    assert fit._core_key(replace(_layer(), tau_film_s=0.05), "S.tau_film") == "S.tau_film"


def _mixed_laws_model(name):
    """test_mixed_laws' mixed model of one of its layer laws."""
    from test_mixed_laws import LAWS, _model

    return _model(LAWS[name])


def _owns_cases():
    """(name, model, wave, C_dl) for layer_owns_key against whole runs: every layer law of
    test_mixed_laws, the mixed cases of test_mixed_law_block (_R4_CASES) and a finite film;
    the runs past ~4 s slow."""
    from test_mixed_law_block import _R4_CASES
    from test_mixed_laws import GT, LAWS, _bv, _cv, _model

    slow = {"law:phase_g4", "law:dispersion", "r4:reprecipitation", "r4:chain-release-ru"}
    cases = {f"law:{k}": (_model(v), _cv(), 0.0) for k, v in LAWS.items()}
    cases.update({f"r4:{k}": v for k, v in _R4_CASES.items()})
    cases["film"] = (_model(SurfaceModel((_bv(),), GT, tau_film_s=0.05)), _cv(), 0.0)
    # films with loss to solution, both forms: release and dissolution, Ksp
    from test_mixed_film_dparams import MODELS as FILMS
    from test_mixed_film_dparams import W as FW

    cases.update({f"film:{k}": (v, FW, 0.0) for k, v in FILMS.items()})
    ru = replace(FILMS["Nernst chain"], Ru_ohm=300.0)  # behind R_u: owned
    cases.update({"film:behind R_u": (ru, FW, 0.0), "film:behind R_u, C_dl": (ru, FW, 1e-6)})
    slow |= {k for k in cases if k.startswith("film:")}
    return [pytest.param(*v, id=k, marks=[pytest.mark.slow] if k in slow else [])
            for k, v in cases.items()]  # fmt: skip


@pytest.mark.parametrize("model, wave, cdl", _owns_cases())
def test_layer_owns_key_is_what_the_run_answers(model, wave, cdl):
    """mixed.layer_owns_key (fit._core_key's layer keys) names exactly the layer and
    exchange keys a mixed run answers: a key claimed and not answered sends a serial fit to
    a probe that answers nothing, two counted rounds;
    one not claimed loses an analytic column."""
    from test_mixed_laws import EL as MEL

    keys = tuple(k for k in model.param_keys() if not k.startswith("sol.") and k != "S.Ru_ohm")
    res = mixed.simulate(model, MEL, wave, Cdl_F=cdl, sens_keys=keys)
    got = set(res.sens.keys) if res.sens is not None else set()
    assert got == {k for k in keys if mixed.layer_owns_key(model, k)}


def test_hold_solves_are_counted_apart():
    """The core counts its exact holds' solves apart (hold_nlu; a Nernst row's reduced
    holds also as reduced_nlu): all of nlu on a staircase of holds, none on a ramp. The
    counted cost weighs affine and reduced holds by their own counts; counts without the
    split fall back to the legs' share at the reduced holds' (envelope) cost."""
    stair = engine.run(_bv(), EL, STAIR, numerics=NATIVE).metadata["integrator"]
    assert stair["hold_nlu"] == stair["nlu"] > 0 and stair["reduced_nlu"] == 0
    ramp = engine.run(_bv(), EL, Waveform("CV", 0.2, -0.1, 0.1),
                      numerics=NATIVE).metadata["integrator"]  # fmt: skip
    assert ramp["hold_nlu"] == 0 and ramp["nlu"] > 0
    nernst = lumping.reduce(engine.resolve(Chemistry(E0=0.05), None)).spec
    red = engine.run(nernst, EL, STAIR, numerics=NATIVE).metadata["integrator"]
    assert red["reduced_nlu"] == red["hold_nlu"] == red["nlu"] > 0
    stats = {"stage_jacobians": 30, "iterations": 20, "steps": 10, "exact_legs": 10}
    counts = {"nfev": 200, "nlu": 120, "steps": 10, "hold_nlu": 100, "reduced_nlu": 40}
    ode = 30 * fit.SENS_COST_STAGE + 2 * 20 * fit.SENS_COST_ITERATION
    holds = ((fit.SENS_COST_HOLD + 2 * fit.SENS_COST_HOLD_KEY) * 40
             + (fit.SENS_COST_AFFINE_HOLD + 2 * fit.SENS_COST_AFFINE_HOLD_KEY) * 60)  # fmt: skip
    assert fit._sens_work_of(counts, stats, 2)[1] == pytest.approx(ode + holds)
    # without the split: the legs' share, 10 / (10 + 10) of nlu, at the envelope
    old = {k: v for k, v in counts.items() if not k.endswith("_nlu") or k == "nlu"}
    share = (fit.SENS_COST_HOLD + 2 * fit.SENS_COST_HOLD_KEY) * 60
    assert fit._sens_work_of(old, stats, 2)[1] == pytest.approx(ode + share)


def test_a_callers_block_adds_its_counted_work():
    """_block_work: every output time of a caller's block, and with keys it owns their
    dparams at each stage and their terms at each output (the layer CVs
    measured 4.4–6.8 against 2.1–3.0 counted without it)."""
    stats = {"stage_fp": 300, "outputs": 50, "block": 1, "block_keys": 2}
    want = (fit.SENS_COST_CALLER_OUT * 50 + fit.SENS_COST_BLOCK_FP * 2 * 300
            + fit.SENS_COST_BLOCK_OUT * 50)  # fmt: skip
    assert fit._block_work(stats, 3) == pytest.approx(want)
    assert fit._block_work({**stats, "block_keys": 0}, 3) == fit.SENS_COST_CALLER_OUT * 50
    assert fit._block_work({"stage_fp": 300, "outputs": 50}, 3) == 0.0


# ------------------------------------------------------------ fits at the start point
LEAST_SQUARES = fit._least_squares


class _Stop(Exception):
    """Raised by the spy once the start Jacobians are taken."""


def _start_jacobians(monkeypatch, sweeps, model, names, el=EL, **kw):
    """(J by sensitivities, J by scipy's differences, a central reference (Richardson,
    steps 100× and 50× DIFF_STEP), choice record) at the fit's start point, mode "on"."""
    got, notes = {}, []

    def spy(residual, x0, bounds, max_nfev, columns, jac=None):
        f0 = residual(x0)
        got["sens"] = None if jac is None else jac(x0)
        extra = {"workers": columns} if fit.SCIPY_COLUMN_MAP else {}
        got["fd"] = approx_derivative(residual, x0, "2-point", rel_step=fit.DIFF_STEP, f0=f0,
                                      bounds=bounds, **extra)  # fmt: skip
        cen = np.empty_like(got["fd"])
        for j in range(x0.size):
            h = 100 * fit.DIFF_STEP * max(1.0, abs(x0[j]))
            e = np.zeros_like(x0)
            e[j] = h
            p1, m1, p2, m2 = list(columns(residual, [x0 + e, x0 - e, x0 + e / 2, x0 - e / 2]))
            cen[:, j] = (4 * (p2 - m2) / h - (p1 - m1) / (2 * h)) / 3
        got["central"] = cen
        raise _Stop

    monkeypatch.setattr(fit, "_least_squares", spy)
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", "on")
    monkeypatch.setattr(fit, "_note_choice", notes.append)
    with pytest.raises(_Stop):
        fit.fit_sweeps(sweeps, model, el, names, workers=1, numerics=NATIVE, **kw)
    return got["sens"], got["fd"], got["central"], notes[-1]


def _within_difference_noise(J, Jfd, Jc):
    """Per column: the sensitivity column is at least as close to the central reference as
    the forward differences (or within 2e-3 of the column maximum, the reference's own
    noise), never further than 5e-3 (test_fit_sensitivity's rule)."""
    for j in range(J.shape[1]):
        top = np.abs(Jc[:, j]).max()
        err_s = np.abs(J[:, j] - Jc[:, j]).max() / top
        err_fd = np.abs(Jfd[:, j] - Jc[:, j]).max() / top
        print(f"column {j}: sens {err_s:.1e}, differences {err_fd:.1e}")
        assert err_s <= min(max(err_fd, 2e-3), 5e-3), (j, err_s, err_fd)


def _surface_sweep(model, wave, cdl=0.0, name="cv"):
    """A noiseless sweep of a surface model (the fit's own route)."""
    sim = surface.simulate(model, AREA, wave, Cdl_F=cdl)
    return fit.Sweep(name, sim.potential, sim.current, wave, time_s=sim.time)


def _fit_both_ways(monkeypatch, sweeps, model, names, el=EL, **kw):
    """(values with sensitivities, values with differences, choice records)."""
    out, notes = {}, []
    monkeypatch.setattr(fit, "_least_squares", LEAST_SQUARES)  # _start_jacobians' spy off
    monkeypatch.setattr(fit, "_note_choice", notes.append)
    for mode in ("on", "off"):
        monkeypatch.setattr(fit, "FIT_SENSITIVITIES", mode)
        r = fit.fit_sweeps(sweeps, model, el, names, workers=1, numerics=NATIVE, **kw)
        assert r.success, r.message
        out[mode] = r.values
    return out["on"], out["off"], notes


SURFACE_TRUTH = _layer(5.0)
SURFACE_START = replace(_layer(8.0, gamma=1.5e-10),
                        couples=(SurfaceCouple(E0=0.02, ks_s=8.0, alpha=0.45),))  # fmt: skip
SURFACE_NAMES = ["S.Gamma", "ET1.E0", "ET1.ks"]


@pytest.mark.slow
def test_surface_fit_jacobian_and_values_both_ways(monkeypatch):
    """A deviation-form layer fit (Γ, E⁰, k_s; C_dl projected): the start Jacobian by
    sensitivities is within the differences' noise of the reference, and the fit lands on
    the same values both ways."""
    sweeps = [_surface_sweep(SURFACE_TRUTH, LAYER_CV)]
    J, Jfd, Jc, record = _start_jacobians(monkeypatch, sweeps, SURFACE_START, SURFACE_NAMES)
    assert J is not None and record["answered"] == 3
    _within_difference_noise(J, Jfd, Jc)
    on, off, _ = _fit_both_ways(monkeypatch, sweeps, SURFACE_START, SURFACE_NAMES)
    for key, want in (("S.Gamma", 1e-10), ("ET1.E0", 0.05), ("ET1.ks", 5.0)):
        assert on[key] == pytest.approx(want, rel=1e-4, abs=1e-6)
        assert on[key] == pytest.approx(off[key], rel=1e-5, abs=1e-7)


FILM_TRUTH = replace(_layer(5.0, 200.0, 1e-9), tau_film_s=0.05)


@pytest.mark.slow
def test_film_fit_behind_ru_jacobian_both_ways(monkeypatch):
    """A film behind R_u (R_u and each sweep's C_dl from the core; the film's E⁰ and τ from
    its block's dparams): a Jacobian within the differences' noise of the
    reference."""
    sweeps = [_surface_sweep(FILM_TRUTH, LAYER_CV, 1e-6)]
    start = replace(FILM_TRUTH, Ru_ohm=250.0, tau_film_s=0.04)
    names = ["ET1.E0", "S.tau_film", "S.Ru_ohm", "Cdl_uF"]
    J, Jfd, Jc, record = _start_jacobians(monkeypatch, sweeps, start, names)
    assert J is not None and record["answered"] == 4  # the film's own keys too
    _within_difference_noise(J, Jfd, Jc)


@pytest.mark.slow
def test_mixed_fit_jacobian_and_values_both_ways(monkeypatch):
    """The Med mixed model (the solution couple's E⁰ and k⁰ from the core, the layer's E⁰
    from its LawLayerBlock): start Jacobian within the differences' noise,
    the same values both ways."""
    truth = _mixed()
    sim = mixed.simulate(truth, EL, MIXED_CV)
    sweeps = [fit.Sweep("cv", sim.potential, sim.current, MIXED_CV, time_s=sim.time)]
    start = truth.with_value("sol.ET1.E0", 0.48).with_value("sol.ET1.k0", 8e-3)
    start = start.with_value("ads.ET1.E0", 0.21)
    names = ["sol.ET1.E0", "sol.ET1.k0", "ads.ET1.E0"]
    J, Jfd, Jc, record = _start_jacobians(monkeypatch, sweeps, start, names)
    assert J is not None and record["answered"] == 3
    _within_difference_noise(J, Jfd, Jc)
    on, off, _ = _fit_both_ways(monkeypatch, sweeps, start, names)
    for key in names:
        assert on[key] == pytest.approx(truth.get(key), rel=1e-3)
        assert on[key] == pytest.approx(off[key], rel=1e-5)


@pytest.mark.slow
def test_staircase_fit_jacobian_and_values_both_ways(monkeypatch):
    """A BV staircase (E⁰, k⁰; the staircase's C_dl column projected): start Jacobian
    within the differences' noise, the same values both ways."""
    truth = _bv()
    sim = engine.run(truth, EL, STAIR, numerics=NATIVE)
    sweeps = [fit.Sweep("stair", sim.potential, sim.current, STAIR)]
    start = truth.with_value("ET1.E0", 0.03).with_value("ET1.k0", 1e-2)
    names = ["ET1.E0", "ET1.k0"]
    J, Jfd, Jc, record = _start_jacobians(monkeypatch, sweeps, start, names)
    assert J is not None and record["answered"] == 2
    _within_difference_noise(J, Jfd, Jc)
    on, off, _ = _fit_both_ways(monkeypatch, sweeps, start, names)
    for key in names:
        assert on[key] == pytest.approx(truth.get(key), rel=1e-4, abs=1e-6)
        assert on[key] == pytest.approx(off[key], rel=1e-5, abs=1e-7)


# ------------------------------------------- Numerics.equilibrium
ROWS = Numerics(engine="native", equilibrium="algebraic")
ROWS_CV = Waveform("CV", 0.25, -0.45, 0.1)
ROWS_STAIR = replace(ROWS_CV, acquisition=STAIR.acquisition)


@pytest.mark.parametrize("wave", [ROWS_CV, ROWS_STAIR, SWV, CA],
                         ids=["cv", "staircase", "swv", "ca"])  # fmt: skip
@pytest.mark.parametrize("numerics", [ROWS], ids=["native"])
def test_fast_steps_on_the_rows_are_refused_on_every_programme_route(wave, numerics):
    """A fast step on the equilibrium rows (Marcus on a form, which lumping
    refuses) is refused by name on sweeps, staircases, pulses and CA alike, plain and
    coupled, on the native core, and without resolving the spec for lumping (which would raise)."""
    spec = _refused("Marcus on a lumped form", 1e7, True)
    t = np.ones(3)
    assert "equilibrium rows" in fit._sens_refusal((spec, EL, wave, t, None, numerics), False)
    coupled = (spec, EL, wave, t, None, 1e-6, None, numerics)
    assert "equilibrium rows" in fit._sens_refusal(coupled, True)


@pytest.mark.parametrize("which", ["layer", "film", "mixed", "staircase"])
def test_the_rows_option_changes_nothing_without_a_fast_step(which):
    """Surface layers and films have no chemistry steps and mixed models refuse fast ones,
    so numerics.equilibrium "algebraic" leaves their refusal (None: the core) unchanged; a
    solution staircase without a fast step likewise."""
    model, wave, cdl = {
        "layer": (_layer(), LAYER_CV, None),
        "film": (replace(_layer(5.0, 200.0, 1e-9), tau_film_s=0.05), LAYER_CV, 1e-6),
        "mixed": (_mixed(), MIXED_CV, None),
        "staircase": (_bv(), STAIR, None),
    }[which]
    t = np.ones(3)
    job, coupled = _job(model, wave, cdl, t)
    rows = (*job[:7], ROWS) if coupled else (*job[:5], ROWS)
    assert fit._sens_refusal(rows, coupled) is None
    assert fit._sens_refusal(job, coupled) is None


@pytest.mark.slow
@pytest.mark.parametrize("mode", ["auto", "on"])
def test_a_staircase_fit_on_the_rows_keeps_differences_and_recovers(monkeypatch, mode):
    """A staircase fit of Marcus on a form, on the rows, sensitivities asked for: the choice
    records the rows' refusal (no crash in the programme route) and the differenced fit
    recovers E⁰ and k⁰."""
    truth = _refused("Marcus on a lumped form", 1e7, True)
    sim = engine.run(truth, EL, ROWS_STAIR, numerics=ROWS)
    sweeps = [fit.Sweep("stair", sim.potential, sim.current, ROWS_STAIR)]
    start = truth.with_value("ET1.E0", 0.02).with_value("ET1.k0", truth.get("ET1.k0") / 3)
    notes = []
    monkeypatch.setattr(fit, "_note_choice", notes.append)
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", mode)
    out = fit.fit_sweeps(sweeps, start, EL, ["ET1.E0", "ET1.k0"], workers=1, numerics=ROWS,
                         max_evaluations=60)  # fmt: skip
    assert notes and not notes[0]["use"] and "equilibrium rows" in notes[0]["reason"]
    assert out.values["ET1.E0"] == pytest.approx(0.0, abs=2e-4)
    assert out.values["ET1.k0"] == pytest.approx(1e-2, rel=2e-2)
