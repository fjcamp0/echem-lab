"""Numerics.equilibrium: the algebraic equilibrium rows reached from engine.run, validation,
fits, fit.yaml, manifests and the app.

Numerics(equilibrium="algebraic") runs the steps marked fast as equilibrium rows
(solution.simulate(equilibrium="algebraic")) on the native core whatever numerics.engine;
"lumped" (the default) keeps lumping.py. Checked here:
a. engine.run with the option is the core run to the bit (the CE CV and a case
   lumping refuses), the lumping screen and an engine note recorded; a spec without a fast step
   is untouched by the option;
b. what lumping refuses: validate() on the default path names the option; on the rows
   path it runs and is the fast-kinetic limit (k_f + k_b = 1e7 s⁻¹) to 1e-3 of i_p;
c. param_keys, fit_keys, fit.yaml (written only when not lumped; legacy files read lumped),
   the manifest;
d. a CV fit of a case lumping refuses recovers its parameters (slow);
e. the app: the Numerics radio, a Simulate run on it, a session round trip (slow).
"""

from __future__ import annotations

import json
import math
from dataclasses import replace

import numpy as np
import pytest
from test_equilibrium_rows import PLANAR, _ce, _cv, _gap, _refused

from echemlab import config, engine, fit, lumping, provenance, solution
from echemlab.mechanism import (
    ALGEBRAIC_HINT,
    ChemicalStep,
    ElectronTransfer,
    MechanismSpec,
    SpeciesSpec,
)
from echemlab.params import Acquisition, Electrode, Numerics, Waveform, numerics_record

ROWS = Numerics(equilibrium="algebraic")
# native named (Soft Potato was once named here: the rows ran native and said so,
# EQUILIBRIUM_NATIVE_NOTE; one engine, no note)
ROWS_SP = Numerics(engine="native", equilibrium="algebraic")
REFUSED = [
    "Marcus on a lumped form",
    "parallel transfers, unequal alpha",
    "slow step inside a group",
]
WAVE = Waveform("CV", 0.25, -0.45, 0.1)
T = np.linspace(0, 14.0, 2801)


# ------------------------------------------------------------------ a. engine.run = core
def test_numerics_carries_the_choice_lumped_by_default():
    """Default lumped; an unknown form refused; refined() and the record keep it."""
    assert Numerics().equilibrium == "lumped"
    with pytest.raises(ValueError, match="equilibrium must be one of lumped, algebraic"):
        Numerics(equilibrium="rows").validate()
    assert ROWS.refined().equilibrium == "algebraic"
    assert numerics_record(ROWS)["equilibrium"] == "algebraic"
    assert "equilibrium" not in numerics_record(Numerics())  # lumped records as before


@pytest.mark.parametrize("case", ["C6", "Marcus on a lumped form"])
def test_engine_run_on_rows_is_the_core_run_to_the_bit(case):
    """engine.run(numerics=ROWS) = solution.simulate(equilibrium="algebraic") on the
    resolved spec, bitwise (sampled current, every profile), with Rudolph's screen and no
    engine note (one engine)."""
    if case == "C6":
        spec, (wave, t) = _ce(1.0, 1e9), _cv(1.0)
    else:
        spec, wave, t = _refused(case, 1e7, True), WAVE, T
    out = engine.run(spec, PLANAR, wave, t_eval=t, numerics=ROWS_SP, average=False)
    core = solution.simulate(spec.at_pH(), PLANAR, wave, t_eval=t,
                             numerics=Numerics(engine="native"),
                             equilibrium="algebraic")  # fmt: skip
    np.testing.assert_array_equal(out.current, core.current)
    for name, c in core.profiles.items():
        np.testing.assert_array_equal(out.profiles[name], c)
    meta = out.metadata
    assert meta["equilibrium_rows"]["steps"] == ["C1"]
    assert meta["lumping_screen"]["screened"] is True
    assert "engine_note" not in meta
    assert "lumped" not in meta
    # numerics.engine native: the same run, no note
    for eng in ("native", "auto"):  # the same run, no note
        native = engine.run(spec, PLANAR, wave, t_eval=t, average=False,
                            numerics=replace(ROWS, engine=eng))  # fmt: skip
        np.testing.assert_array_equal(native.current, out.current)
        assert "engine_note" not in native.metadata


def test_the_default_still_lumps_a_lumpable_spec():
    """The CE case on the default numerics: lumped (on the native core), as before."""
    wave, t = _cv(1.0)
    out = engine.run(_ce(1.0, 1e9), PLANAR, wave, t_eval=t)
    assert out.metadata["lumped"] and "equilibrium_rows" not in out.metadata


def test_a_spec_without_a_fast_step_ignores_the_option():
    """No step marked fast: the option changes nothing (the engine stays, no note)."""
    spec = _ce(1.0, 1e3, fast=False)
    wave, t = _cv(1.0)
    a = engine.run(spec, PLANAR, wave, t_eval=t)
    b = engine.run(spec, PLANAR, wave, t_eval=t, numerics=ROWS)
    np.testing.assert_array_equal(a.current, b.current)
    assert "engine_note" not in b.metadata and "equilibrium_rows" not in b.metadata


def test_rows_on_a_staircase_and_with_r_p_take_the_option_too():
    """Every engine path hands its Numerics to the core: a staircase CV (programme rows)
    and R_p without R_u (the recursive run) both hold the step as rows, noted."""
    spec = _refused("Marcus on a lumped form", 1e7, True)
    stair = replace(WAVE, acquisition=Acquisition(mode="staircase", step_V=0.005))
    out = engine.run(spec, PLANAR, stair, numerics=ROWS_SP)
    assert out.metadata["equilibrium_rows"]["steps"] == ["C1"]
    assert "engine_note" not in out.metadata
    par = engine.run(spec, PLANAR, WAVE, t_eval=T, numerics=ROWS_SP, R_p_ohm=1e6)
    assert par.metadata["equilibrium_rows"]["steps"] == ["C1"]
    assert "engine_note" not in par.metadata


def test_rows_on_a_sphere_run_and_agree_with_lumping():
    """A sphere was once refused for the rows; the core now runs it. The CE case (K = 1,
    k = 1e9 s⁻¹) on a 10 µm sphere: rows against the lumped run on the same core, ≤ 1e-5 of i_p
    (measured 3.7e-6; planar 1.6e-6). The rows are local constraints at each node, so the
    geometry enters only through the transport."""
    sphere = Electrode(geometry="sphere", radius_um=10.0)
    wave, t = _cv(1.0)
    rows = engine.run(_ce(1.0, 1e9), sphere, wave, t_eval=t, numerics=ROWS)
    lumped = engine.run(_ce(1.0, 1e9), sphere, wave, t_eval=t)
    assert rows.metadata["equilibrium_rows"]["steps"] == ["C1"] and lumped.metadata["lumped"]
    ip = np.max(np.abs(lumped.current))
    assert np.max(np.abs(rows.current - lumped.current)) <= 1e-5 * ip


# --------------------------------------------- b. what lumping refuses, now reachable
@pytest.mark.parametrize("name", REFUSED)
def test_the_default_path_refuses_naming_the_option(name):
    """validate() and engine.run on the default path: lumping's refusal plus the option
    that runs it; problems() on the rows path: none."""
    spec = _refused(name, 1e7, True)
    with pytest.raises(ValueError, match="numerics.equilibrium 'algebraic'"):
        spec.validate()
    with pytest.raises(ValueError, match="numerics.equilibrium 'algebraic'"):
        engine.run(spec, PLANAR, WAVE, t_eval=T)
    assert spec.problems(equilibrium="algebraic") == []
    spec.validate(equilibrium="algebraic")


def test_what_neither_form_runs_is_refused_without_the_hint():
    """A transfer between two forms of one fast group: lumping and the rows both refuse;
    the default path does not point at an option that would fail too."""
    from echemlab.mechanism import ElectronTransfer

    inside = (ElectronTransfer("B", "R", 0.0), ElectronTransfer("A", "B", 0.1))
    spec = _ce(1.0, 1e9, transfers=inside)
    assert not any(ALGEBRAIC_HINT in p for p in spec.problems())
    rows = spec.problems(equilibrium="algebraic")
    assert rows and "ET2: a transfer between two forms of one fast" in rows[0]
    with pytest.raises(ValueError, match="equilibrium must be one of"):
        spec.problems(equilibrium="rows")


@pytest.mark.parametrize("name", REFUSED)
def test_the_rows_path_is_the_fast_kinetic_limit(name):
    """engine.run on the rows vs the same model unmarked at k_f + k_b = 1e7 s⁻¹ on the core
    (Λ ≈ 1600): within 1e-3 of i_p (core-level: 2.1–3.1e-4)."""
    rows = engine.run(_refused(name, 1e7, True), PLANAR, WAVE, t_eval=T, numerics=ROWS,
                      average=False)  # fmt: skip
    kin = solution.simulate(_refused(name, 1e7, False).at_pH(), PLANAR, WAVE, t_eval=T)
    assert _gap(kin, rows) <= 1e-3


# ------------------------------------------------- c. keys, fit.yaml, manifest
def test_param_keys_free_what_only_lumping_merges():
    """Parallel transfers with unequal α: lumping locks the merged couples' E0 and α (they
    cannot merge); on the rows nothing merges, so they are fit keys."""
    spec = _refused("parallel transfers, unequal alpha", 1e7, True)
    assert "ET2.alpha" not in spec.param_keys()
    assert {"ET1.alpha", "ET2.alpha"} <= set(spec.param_keys("algebraic"))
    assert "ET2.alpha" in fit.fit_keys(spec, "algebraic")
    assert "ET2.alpha" not in fit.fit_keys(spec)


def _cfg(numerics: Numerics, spec=None, electrode=PLANAR) -> config.FitConfig:
    """A fit.yaml configuration of the Marcus-on-a-form case."""
    spec = spec if spec is not None else _refused("Marcus on a lumped form", 1e7, True)
    return config.FitConfig(spec, electrode, WAVE, fit=["ET1.k0"], read=config.ReadSpec(),
                            numerics=numerics)  # fmt: skip


def test_fit_yaml_writes_the_option_only_when_not_lumped():
    """algebraic round-trips; lumped is not written (files as before the option), and a
    file without it reads lumped; a sphere loads (radial runs native)."""
    text = config.to_yaml(_cfg(ROWS))
    assert "equilibrium: algebraic" in text
    assert "native solver" in text  # the rows ran native: the header says so
    assert config.from_yaml(text).numerics.equilibrium == "algebraic"
    lumped = config.to_yaml(_cfg(Numerics()))
    assert "equilibrium" not in lumped
    assert config.from_yaml(lumped).numerics.equilibrium == "lumped"
    sphere = _cfg(ROWS, electrode=Electrode(geometry="sphere", radius_um=10.0))
    assert config.from_yaml(config.to_yaml(sphere)).electrode.geometry == "sphere"


def test_the_manifest_names_native_and_the_rows_assumptions():
    """A rows run records engine native and the rows' assumptions, not lumping's."""
    spec = _refused("Marcus on a lumped form", 1e7, True)
    man = provenance.manifest(spec, PLANAR, WAVE, kind="simulation", numerics=ROWS)
    assert man["numerics"]["engine"] == "native"
    assert man["numerics"]["equilibrium"] == "algebraic"
    assert man["fast_equilibria"] == lumping.ROWS_ASSUMPTIONS
    plain = provenance.manifest(_ce(1.0, 1e9), PLANAR, WAVE, kind="simulation",
                                numerics=Numerics())  # fmt: skip
    assert plain["fast_equilibria"] == lumping.ASSUMPTIONS
    assert plain["numerics"]["engine"] == "native"  # "auto" resolved
    assert plain["numerics"]["engine_requested"] == "auto"


def test_rows_numerics_say_native_only_for_fast_steps():
    """engine.rows_numerics: native for a MechanismSpec with a fast step on the rows."""
    assert engine.rows_numerics(_ce(1.0, 1e9), ROWS).engine == "native"
    assert engine.rows_numerics(_ce(1.0, 1e9, fast=False), ROWS_SP).engine == "native"
    assert engine.rows_numerics(_ce(1.0, 1e9), Numerics()).engine == "native"  # auto


# ------------------------------------------------------------------ d. a fit on the rows
@pytest.mark.slow
def test_a_cv_fit_of_a_case_lumping_refuses_recovers_its_parameters():
    """Marcus on a lumped form (lumping refuses it), synthetic CV on the rows; fitted from
    E0 + 20 mV and k0 ÷ 3 with numerics ROWS: both recovered (noise-free data)."""
    truth = _refused("Marcus on a lumped form", 1e7, True)
    sim = engine.run(truth, PLANAR, WAVE, t_eval=T, numerics=ROWS)
    sweep = fit.Sweep("cv", sim.potential, sim.current, WAVE, time_s=T)
    start = truth.with_value("ET1.E0", 0.02).with_value("ET1.k0", truth.get("ET1.k0") / 3)
    with pytest.raises(ValueError, match="numerics.equilibrium 'algebraic'"):
        fit.fit_sweeps([sweep], start, PLANAR, ["ET1.E0", "ET1.k0"], workers=1)
    out = fit.fit_sweeps([sweep], start, PLANAR, ["ET1.E0", "ET1.k0"], workers=1,
                         numerics=ROWS, max_evaluations=60)  # fmt: skip
    assert out.values["ET1.E0"] == pytest.approx(0.0, abs=2e-4)
    assert out.values["ET1.k0"] == pytest.approx(1e-2, rel=2e-2)
    assert out.r2 > 0.9999
    assert not any("lumped" in w for w in out.warnings)


# ------------------------------------------------------------------ e. the app
@pytest.mark.slow
def test_the_app_runs_a_simulate_on_the_rows_and_a_session_keeps_the_choice(monkeypatch):
    """Builder with the Marcus-on-a-form mechanism: the default (lumped) names the option
    and does not simulate; Numerics → Fast equilibria → Algebraic rows runs it on the native
    solver (manifest: engine native, equilibrium algebraic, the rows); a saved session
    restores the choice, and a session without the key reads lumped."""
    import yaml
    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT, capture_downloads

    from echemlab.config import mechanism_to_yaml

    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox[0].set_value("Custom (builder)").run()
    spec = _refused("Marcus on a lumped form", 1e7, True)
    at.file_uploader(key="mech_upload").set_value(
        [("marcus_form.yaml", mechanism_to_yaml(spec).encode(), "application/x-yaml")]
    ).run()
    assert not at.exception
    assert any("numerics.equilibrium 'algebraic'" in w.value for w in at.warning)
    assert at.sidebar.radio(key="solver_equilibrium").value == "lumped"
    at.sidebar.radio(key="solver_equilibrium").set_value("algebraic").run()
    assert not at.exception and not at.error
    assert not any("numerics.equilibrium" in w.value for w in at.warning)
    man = json.loads(downloads["Manifest (JSON)"])
    assert man["numerics"]["equilibrium"] == "algebraic"
    assert man["numerics"]["engine"] == "native"
    assert man["equilibrium_rows"]["steps"] == ["C1"]
    # the app's Numerics already name native for the rows (engine.rows_numerics): no note
    assert "engine_note" not in man
    saved = downloads["Save session (.yaml)"]
    assert yaml.safe_load(saved)["app"]["widgets"]["solver_equilibrium"] == "algebraic"
    # into a fresh app: the choice comes back and the run with it
    fresh = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    fresh.sidebar.file_uploader(key="session_upload").set_value(
        [("session.yaml", saved.encode(), "application/x-yaml")]
    ).run()
    assert not fresh.exception and not fresh.error
    assert fresh.sidebar.radio(key="solver_equilibrium").value == "algebraic"
    assert json.loads(downloads["Manifest (JSON)"])["numerics"]["equilibrium"] == "algebraic"
    # a session saved before the option (no key): lumped, and the default's refusal
    body = yaml.safe_load(saved)
    del body["app"]["widgets"]["solver_equilibrium"]
    old = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    old.sidebar.radio(key="solver_equilibrium").set_value("algebraic").run()
    old.sidebar.file_uploader(key="session_upload").set_value(
        [("old.yaml", yaml.safe_dump(body, allow_unicode=True).encode(), "application/x-yaml")]
    ).run()
    assert not old.exception
    assert old.sidebar.radio(key="solver_equilibrium").value == "lumped"
    assert any("numerics.equilibrium 'algebraic'" in w.value for w in old.warning)


def test_marcus_case_values_are_the_ones_the_fit_starts_from():
    """Guard for d.: the truth's E0 and k0 are those the fit test asserts."""
    truth = _refused("Marcus on a lumped form", 1e7, True)
    assert truth.get("ET1.E0") == 0.0 and math.isclose(truth.get("ET1.k0"), 1e-2)


# ------------------------------------------------- regressions, 1
def test_nernst_transfers_whose_electrons_do_not_close_are_refused_on_the_rows():
    """A ⇌ B fast, A/R n = 1 and B/R n = 2 both at Nernst: no electron weights close over
    the fast step, and the core refuses its Nernst rows; validation on the rows says so
    too (it passed, and the lumped path's message pointed at the rows)."""
    from echemlab.mechanism import ElectronTransfer

    pair = (ElectronTransfer("A", "R", 0.0), ElectronTransfer("B", "R", 0.0, n=2))
    spec = _ce(1.0, 1e9, transfers=pair)
    rows = spec.problems(equilibrium="algebraic")
    assert rows and "electron counts do not close" in rows[0]
    assert not any(ALGEBRAIC_HINT in p for p in spec.problems())
    wave, t = _cv(1.0)
    with pytest.raises(ValueError, match="electron counts do not close"):
        solution.simulate(spec.at_pH(), PLANAR, wave, t_eval=t, equilibrium="algebraic")


def test_a_series_varies_what_only_the_rows_leave_free():
    """Unequal-α parallel transfers: ET2.alpha is a series key on the rows (it was refused
    before the run, on lumping's merge locks) and the run takes it."""
    from echemlab import series

    spec = _refused("parallel transfers, unequal alpha", 1e7, True)
    assert "ET2.alpha" not in series.variable_keys(spec, "CV")
    assert "ET2.alpha" in series.variable_keys(spec, "CV", "algebraic")
    assert "ET2.alpha" in series.variable_keys(spec, "CA", "algebraic")
    out = series.run(spec, PLANAR, WAVE, "ET2.alpha", [0.35],
                     lambda m, e, w: engine.run(m, e, w, numerics=ROWS),
                     equilibrium="algebraic")  # fmt: skip
    assert out.table["status"].iloc[0] == "ok", out.table["status"].iloc[0]


def test_a_screen_that_cannot_be_formed_does_not_discard_a_fit():
    """Rates at the float's edge (k_f = k_b = 1e-320): the run records
    lumping_screen_error; the fit's warnings now say the screen was not formed instead of
    raising OverflowError after the fit."""
    from types import SimpleNamespace

    tiny = _ce(1.0, 2e-320)
    wave = _cv(1.0)[0]
    found = fit._lumping_warnings(tiny, [SimpleNamespace(name="cv", pH=None, wave=wave)],
                                  "algebraic")  # fmt: skip
    assert found == ["cv: Λ screen of the fast equilibria not formed (math range error)"]


# ------------------------------------------------- regressions, 2
def _limits_script():
    """Fit data's search-range check (fit_cv.search_limits) alone, on the mechanism in
    session state, with the Numerics choice the test sets."""
    import streamlit as st

    from app_parts.fit_cv import search_limits
    from echemlab.config import mechanism_from_yaml
    from echemlab.params import Electrode

    spec = mechanism_from_yaml(st.session_state["spec_yaml"])
    _, error = search_limits(spec, ["ET2.alpha"], False, Electrode(area_mm2=7.07))
    st.text(f"error: {error}")


@pytest.mark.parametrize("form", ["lumped", "algebraic"])
def test_fit_data_takes_the_search_range_of_a_key_only_the_rows_free(form):
    """Unequal-α parallel transfers: ET2.alpha, offered on the rows, was refused by Fit
    data's search-range check (it judged the keys as lumped), which disabled Fit."""
    from streamlit.testing.v1 import AppTest
    from test_app import APP_TIMEOUT

    from echemlab.config import mechanism_to_yaml

    spec = _refused("parallel transfers, unequal alpha", 1e7, True)
    at = AppTest.from_function(_limits_script, default_timeout=APP_TIMEOUT)
    at.session_state["spec_yaml"] = mechanism_to_yaml(spec)
    at.session_state["solver_equilibrium"] = form
    at.run()
    assert not at.exception
    shown = at.text[0].value
    if form == "algebraic":
        assert shown == "error: None"
    else:
        assert "ET2.alpha" in shown


@pytest.mark.slow
def test_rows_stay_on_a_sphere_since_the_radial_lift():
    """Marcus on a form on the rows, then a sphere: the radio once went back to lumped
    (native_refused radial); the core runs a sphere, so the rows stay, enabled, with no
    warning and no error."""
    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT

    from echemlab.config import mechanism_to_yaml

    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox[0].set_value("Custom (builder)").run()
    spec = _refused("Marcus on a lumped form", 1e7, True)
    at.file_uploader(key="mech_upload").set_value(
        [("marcus_form.yaml", mechanism_to_yaml(spec).encode(), "application/x-yaml")]
    ).run()
    at.sidebar.radio(key="solver_equilibrium").set_value("algebraic").run()
    assert not any("numerics.equilibrium" in w.value for w in at.warning)
    at.sidebar.selectbox(key="sol_geometry").set_value("sphere").run()
    assert not at.exception
    radio = at.sidebar.radio(key="solver_equilibrium")
    assert radio.value == "algebraic" and not radio.disabled
    assert not any("numerics.equilibrium 'algebraic'" in w.value for w in at.warning)
    assert not any("algebraic rows run on the native engine only" in e.value for e in at.error)


# -------------------------------------- f. exact holds and sensitivities
def _stair_ce():
    """CE (A ⇌ B fast, K = 1; B/R at Nernst) on a staircase CV without R_u, mid-step t."""
    e0 = math.log(0.5) / solution.F_RT
    wave = replace(Waveform("CV", e0 + 0.2, e0 - 0.3, 0.1),
                   acquisition=Acquisition("staircase", "sampled", step_V=0.02))  # fmt: skip
    return _ce(1.0, 1e9), wave, np.r_[0.0, (np.arange(50) + 0.5) * 0.2]


def test_option_routes_a_staircase_through_the_keyword_rule():
    """Numerics(equilibrium="algebraic"), with no keyword, reaches the same
    staircase handling as the keyword does: the Nernst row beside the ρ rows, no leg held
    exactly, the same current to the bit; engine.run on the option likewise, and its lumped
    run (every leg exact) to 1e-6 of i_p."""
    spec, wave, t = _stair_ce()
    nat = Numerics(engine="native")
    kw = solution.simulate(spec, PLANAR, wave, t_eval=t, numerics=nat, equilibrium="algebraic")
    opt = solution.simulate(spec, PLANAR, wave, t_eval=t, numerics=replace(ROWS, engine="native"))
    assert opt.metadata["equilibrium_rows"]["steps"] == ["C1"]
    assert opt.metadata.get("nernst_rows") == [{"ox": "B", "red": "R"}]
    assert opt.metadata.get("exact_holds", {"legs": 0})["legs"] == 0
    np.testing.assert_array_equal(opt.current, kw.current)
    # engine.run samples the staircase at its own times: checked against its lumped run
    run = engine.run(spec, PLANAR, wave, t_eval=t, numerics=ROWS, average=False)
    lumped = engine.run(spec, PLANAR, wave, t_eval=t, numerics=nat, average=False)
    assert run.metadata.get("nernst_rows") == [{"ox": "B", "red": "R"}]
    assert run.metadata.get("exact_holds", {"legs": 0})["legs"] == 0
    assert lumped.metadata["exact_holds"]["legs"] == lumped.metadata["exact_holds"]["of"]
    assert _gap(run, lumped) <= 1e-6


def test_option_keeps_the_stand_in_beside_rate_form_rows_on_a_staircase():
    """Rate-form rows (no exact electron weights): on the option a staircase without R_u
    keeps the BV stand-in (no Nernst row), the keyword run to the bit (keep_bv)."""
    from test_staircase_nernst_rows import EL

    kb = 1e9 / 2
    spec = MechanismSpec(
        "CE+",
        tuple(SpeciesSpec(n, 7e-6, c) for n, c in (("A", 0.5), ("B", 0.5), ("R", 0.0), ("S", 0.0))),
        (
            ElectronTransfer("B", "R", 0.0),
            ElectronTransfer("R", "S", 0.0, k0_cm_s=0.01),
            ElectronTransfer("A", "S", 0.0, k0_cm_s=0.01),
        ),
        (ChemicalStep("reversible", ("A",), ("B",), kb, kb=kb, fast=True),),
    )
    stair = replace(Waveform("CV", 0.15, -0.15, 1.0),
                    acquisition=Acquisition("staircase", "sampled", step_V=0.05))  # fmt: skip
    t = np.arange(0.025, 0.6, 0.05)
    opt = solution.simulate(spec, EL, stair, t_eval=t, numerics=ROWS)
    kw = solution.simulate(spec, EL, stair, t_eval=t, equilibrium="algebraic")
    assert opt.metadata.get("nernst_rows") is None
    assert opt.metadata["equilibrium_rows"]["steps"] == ["C1"]
    np.testing.assert_array_equal(opt.current, kw.current)


def test_sens_keys_on_the_option_are_refused_with_the_reason():
    """sens_keys with Numerics(equilibrium="algebraic") and a fast step: every key
    unanswered, the reason naming the equilibrium rows, the current as without keys. The
    same spec on the lumped default (the lumped model) answers them."""
    spec, (wave, t) = _ce(1.0, 1e9), _cv(1.0)
    keys = ("ET1.E0", "D.all")
    nat_rows = replace(ROWS, engine="native")
    res = solution.simulate(spec, PLANAR, wave, t_eval=t, numerics=nat_rows, sens_keys=keys)
    plain = solution.simulate(spec, PLANAR, wave, t_eval=t, numerics=nat_rows)
    assert res.sens.keys == () and set(res.sens.unanswered) == set(keys)
    assert all("equilibrium rows" in why for why in res.sens.unanswered.values())
    np.testing.assert_array_equal(res.current, plain.current)
    lumped = solution.simulate(lumping.reduce(spec).spec, PLANAR, wave, t_eval=t,
                               numerics=Numerics(engine="native"), sens_keys=keys)  # fmt: skip
    assert lumped.sens.keys == keys and lumped.sens.unanswered == {}
