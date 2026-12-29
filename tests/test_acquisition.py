"""The saved acquisition block, legacy waveform files, the PalmSens end-of-step flag, and
the app's run on request behind R_u at C_dl = 0.

a. the block: ramp (the default) | staircase, averaged | sampled, ΔE, γ, window; what does
   not apply is refused; the import default is PalmSens's alone, Autolab and BioLogic are
   refused rather than guessed;
b. compile_waveform maps the block onto the compilers; every simulator that reads ramps
   only refuses a staircase instead of reading it as a ramp;
c. every legacy waveform file in the repository reads as a ramp with the interval-averaged
   bins, the same Waveform as 1.x's fields build, and its compiled rows are the bin
   windows; its curve is the 1.x Waveform's to the bit. The 1.x → 2.0 curve changes per
   file are listed in CHANGELOG.md;
d. an old PalmSens-origin session (or fit.yaml read from .pssession files) loads with an
   unchanged curve and the flag set, and is written back with it; a PSTrace CSV export
   cannot be flagged;
e. the app (slow): the flag is shown on load and saved again; a native model behind R_u
   (C_dl = 0 in Simulate) is simulated on request only; CA's E_rest is exposed.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml

from echemlab import engine, mixed, surface
from echemlab import programme as pg
from echemlab.config import (
    END_OF_STEP_NOTE,
    flag_end_of_step,
    from_yaml,
    read_session,
    session_to_yaml,
    to_yaml,
)
from echemlab.mixed import MixedModel
from echemlab.params import (
    Acquisition,
    Chemistry,
    Electrode,
    Numerics,
    Waveform,
    import_acquisition,
)
from echemlab.surface import SurfaceModel

ROOT = Path(__file__).resolve().parents[1]
# a pulse file (e.g. examples/synthetic_swv) has no 1.x ramp to read as: not legacy
LEGACY = sorted(
    p
    for p in [
        *(ROOT / "tests" / "fixtures" / "v1_0").glob("fit_*.yaml"),
        *(ROOT / "examples").rglob("fit.yaml"),
    ]
    if "pulse" not in (yaml.safe_load(p.read_text(encoding="utf-8")).get("waveform") or {})
)
SIMPLE_EC = ROOT / "tests" / "fixtures" / "v1_0" / "fit_simple_ec.yaml"
CV = Waveform("CV", E_start=0.3, E_vertex=-0.3, scan_rate_V_s=0.1)
STAIR = replace(CV, acquisition=Acquisition("staircase", "sampled", step_V=0.005))
WAVE_FIELDS = ("technique", "E_start", "E_vertex", "scan_rate_V_s", "n_cycles", "E_step",
               "duration_s", "E_vertex2")  # fmt: skip


# ------------------------------------------------------------------ a. the block
def test_the_default_is_1x_ramp_and_what_does_not_apply_is_refused():
    """Ramp + averaged bins by default; a staircase needs ΔE; γ and the window belong to a sampled
    staircase; a CA takes no block; the flag marks ramp-read data only."""
    assert CV.acquisition == Acquisition() and CV.is_ramp
    STAIR.validate()
    replace(CV, acquisition=Acquisition("staircase", "averaged", step_V=0.01)).validate()
    replace(CV, acquisition=Acquisition("staircase", "sampled", 0.005, 0.5, 1e-3)).validate()
    replace(CV, acquisition=Acquisition(end_of_step_sampling=True)).validate()
    bad = {
        "acquisition mode": Acquisition(mode="pulse"),
        "sampling must": Acquisition(sampling="integrated"),
        "bin averages": Acquisition(sampling="sampled"),
        "no sampling or step": Acquisition(step_V=0.005),
        "γ and the window": Acquisition(gamma=0.5),
        "needs its step": Acquisition("staircase"),
        "whole steps": Acquisition("staircase", "averaged", step_V=0.01, gamma=0.5),
        r"γ must lie": Acquisition("staircase", "sampled", step_V=0.01, gamma=0.0),
        "finite time": Acquisition("staircase", "sampled", step_V=0.01, window_s=-1.0),
        "not a staircase": Acquisition("staircase", "sampled", 0.01, end_of_step_sampling=True),
        "true or false": Acquisition(end_of_step_sampling="yes"),
    }
    for match, acq in bad.items():
        with pytest.raises(ValueError, match=match):
            replace(CV, acquisition=acq).validate()
    with pytest.raises(ValueError, match="a CA is sampled at its times"):
        Waveform("CA", acquisition=Acquisition(end_of_step_sampling=True)).validate()
    Waveform("CA").validate()
    with pytest.raises(ValueError, match="unknown acquisition keys"):
        Waveform(acquisition={"mode": "ramp", "w": 0.1})
    assert Waveform(acquisition={"mode": "staircase", "step_V": 0.01}).acquisition.step_V == 0.01
    assert Waveform(acquisition=None).acquisition == Acquisition()


def test_the_import_default_is_palmsens_alone():
    """PalmSens = staircase sampled at the end of each step; Autolab and BioLogic
    are refused (modes unconfirmed), never given a guessed default."""
    acq = import_acquisition("PalmSens", 0.005)
    assert acq == Acquisition("staircase", "sampled", step_V=0.005, gamma=1.0, window_s=0.0)
    for name in ("Autolab", "biologic"):
        with pytest.raises(ValueError, match="not known yet"):
            import_acquisition(name, 0.005)
    with pytest.raises(ValueError, match="no acquisition default"):
        import_acquisition("Gamry", 0.005)


# ------------------------------------------------------------------ b. compile and guards
def test_compile_waveform_follows_the_block():
    """Ramp → compile_ramp's bin windows; staircase → compile_staircase with the block's
    ΔE, sampling, γ and window; CA → compile_ca, or chronocoulometry with charge."""
    t = np.linspace(0.0, 6.0, 61)
    prog, rows, x = pg.compile_waveform(CV, t)
    ref = pg.compile_ramp(CV, t)
    assert prog == ref[0] and rows == ref[1] and np.array_equal(x, ref[2])
    prog, rows, x = pg.compile_waveform(STAIR)
    ref = pg.compile_staircase(CV, 0.005, "sampled", 1.0, 0.0)
    assert prog == ref[0] and rows == ref[1] and np.array_equal(x, ref[2])
    assert len(rows) == 240 and all(isinstance(r, pg.Point) for r in rows)
    assert pg.from_waveform(STAIR) == pg.staircase(CV, 0.005)  # the true programme
    win = replace(CV, acquisition=Acquisition("staircase", "sampled", 0.005, 0.5, 0.01))
    assert pg.compile_waveform(win)[1] == pg.staircase_rows(prog, "sampled", 0.5, 0.01)
    ca = Waveform("CA", E_start=0.5, E_step=-0.5, duration_s=1.0)
    tc = np.array([0.1, 0.5, 1.0])
    assert pg.compile_waveform(ca, tc)[1] == pg.compile_ca(ca, tc)[1]
    assert pg.compile_waveform(ca, tc, charge=True)[1] == pg.compile_chronocoulometry(ca, tc)[1]
    with pytest.raises(ValueError, match="output times"):
        pg.compile_waveform(CV)
    with pytest.raises(ValueError, match="compiled from a CA"):
        pg.compile_waveform(CV, t, charge=True)
    with pytest.raises(ValueError, match="reads a ramp only"):
        pg.compile_ramp(STAIR, t)


def test_every_simulator_runs_a_staircase_as_one_datum_per_step():
    """A staircase is never read as a ramp: engine.run runs it on the native core whatever
    engine is chosen, and surface.simulate and mixed.simulate run it on the core
    too: one datum per step at the step potentials. What they cannot run (a
    film) is refused by name (test_staircase_layers.py)."""
    el = Electrode(area_mm2=1.0)
    steps = pg.from_waveform(STAIR).ends()[::2]
    for numerics in (Numerics(), Numerics(engine="native")):  # Numerics() once named Soft Potato
        r = engine.run(Chemistry(), el, STAIR, numerics=numerics)
        np.testing.assert_array_equal(r.potential, steps)
    np.testing.assert_array_equal(surface.simulate(SurfaceModel(), 1e-6, STAIR).potential, steps)
    model = from_yaml(
        (ROOT / "tests/fixtures/v1_0/fit_mixed.yaml").read_text(encoding="utf-8")
    ).chemistry
    assert isinstance(model, MixedModel)
    if mixed.programme_refusal(model):
        with pytest.raises(ValueError, match="of this mixed model"):
            mixed.simulate(model, el, STAIR, numerics=Numerics(engine="native"))
    else:
        r = mixed.simulate(model, el, STAIR, numerics=Numerics(engine="native"))
        np.testing.assert_array_equal(r.potential, steps)


# ------------------------------------------------------------------ c. legacy files
@pytest.mark.parametrize("path", LEGACY, ids=lambda p: f"{p.parent.name}/{p.name}")
def test_a_legacy_waveform_file_reads_as_a_ramp_with_interval_averaged_bins(path):
    """A file without the block (all of them, 1.x and 2.0-written) reads as 1.x's
    ramp; its Waveform is the one 1.x's fields build; written again, no block appears."""
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    assert "acquisition" not in data["waveform"]
    cfg = from_yaml(path.read_text(encoding="utf-8"))
    assert cfg.waveform.acquisition == Acquisition()
    fields_1x = {k: v for k, v in data["waveform"].items() if k in WAVE_FIELDS}
    assert cfg.waveform == Waveform(**fields_1x)
    assert "acquisition" not in yaml.safe_load(to_yaml(cfg))["waveform"]
    if cfg.waveform.technique != "CA":  # the rows are the bin windows
        t = np.linspace(0.0, pg.from_waveform(cfg.waveform).duration, 41)
        prog, rows, _ = pg.compile_waveform(cfg.waveform, t)
        assert rows == pg.ramp_windows(prog, t)


@pytest.mark.parametrize("name", ["fit_simple_ec.yaml", "fit_builder_ece.yaml"])
def test_a_legacy_file_gives_the_1x_waveforms_curve_to_the_bit(name):
    """The translator changes no curve: the file's run equals the run of the Waveform built
    from 1.x's fields alone (Soft Potato behind R_u, and the native engine)."""
    path = ROOT / "tests" / "fixtures" / "v1_0" / name
    cfg = from_yaml(path.read_text(encoding="utf-8"))
    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    wave_1x = Waveform(**{k: v for k, v in data["waveform"].items() if k in WAVE_FIELDS})
    numerics = replace(cfg.numerics, rtol=1e-8, mesh_refine=1.0)  # a quicker run will do
    got = engine.run(cfg.chemistry, cfg.electrode, cfg.waveform, numerics=numerics).current
    want = engine.run(cfg.chemistry, cfg.electrode, wave_1x, numerics=numerics).current
    assert np.array_equal(got, want)


# ------------------------------------------------------------------ d. the PalmSens flag
def _palmsens_fit_yaml() -> str:
    """fit_simple_ec.yaml as echem-lab 1.0 wrote it, read from .pssession files."""
    return SIMPLE_EC.read_text(encoding="utf-8").replace(
        "pattern: '*.txt'", "pattern: '*.pssession'"
    )


def _old_palmsens_session(fit_text: str, data: str = "cv_50mVs.pssession") -> str:
    """A 1.x session (schema 1, session 1) over `fit_text`, listing one data file."""
    extra = {"session": 1, "app": {"model_kind": "Solution"},
             "files": {"data": [{"name": data, "sha256": "0" * 64, "size_bytes": 10}],
                       "blanks": []}}  # fmt: skip
    return fit_text + yaml.safe_dump(extra, sort_keys=False)


def test_an_old_palmsens_session_loads_flagged_with_an_unchanged_curve():
    """The session's data are .pssession files → still a ramp with the averaged bins (the
    same curve to the bit), `end_of_step_sampling` set, and written back with it."""
    text = _old_palmsens_session(SIMPLE_EC.read_text(encoding="utf-8"))
    assert yaml.safe_load(text)["schema"] == 1
    sf = read_session(text)
    assert sf.kind == "session" and sf.end_of_step
    assert sf.config["waveform"]["acquisition"] == {"end_of_step_sampling": True}
    cfg = from_yaml(text)  # fit_folder.py's reading of the same session
    assert cfg.waveform.acquisition == Acquisition(end_of_step_sampling=True)
    plain = from_yaml(SIMPLE_EC.read_text(encoding="utf-8"))
    assert plain.waveform.acquisition == Acquisition()
    assert replace(cfg.waveform, acquisition=Acquisition()) == plain.waveform
    numerics = replace(cfg.numerics, rtol=1e-8, mesh_refine=1.0)
    got = engine.run(cfg.chemistry, cfg.electrode, cfg.waveform, numerics=numerics).current
    want = engine.run(plain.chemistry, plain.electrode, plain.waveform, numerics=numerics).current
    assert np.array_equal(got, want)
    # written back (as a 2.0 session) with the flag only, and read back the same
    again = session_to_yaml({"model_kind": "Solution"}, sf.files, cfg)
    assert yaml.safe_load(again)["waveform"]["acquisition"] == {"end_of_step_sampling": True}
    assert from_yaml(again) == cfg and read_session(again).end_of_step


def test_a_fit_yaml_of_pssession_files_inherits_the_flag_and_a_csv_export_cannot():
    """A fit.yaml whose read pattern is .pssession is flagged; a CSV export (no instrument
    recorded), a CA, and a file that states its block are left as they are."""
    cfg = from_yaml(_palmsens_fit_yaml())
    assert cfg.waveform.acquisition.end_of_step_sampling
    assert yaml.safe_load(to_yaml(cfg))["waveform"]["acquisition"] == {"end_of_step_sampling": True}
    assert read_session(_palmsens_fit_yaml()).end_of_step
    csv = SIMPLE_EC.read_text(encoding="utf-8").replace("pattern: '*.txt'", "pattern: '*.csv'")
    assert not from_yaml(csv).waveform.acquisition.end_of_step_sampling
    assert not read_session(_old_palmsens_session(csv, "cv_50mVs.csv")).end_of_step
    data = yaml.safe_load(_palmsens_fit_yaml())
    data["waveform"]["technique"] = "CA"
    assert not flag_end_of_step(data) and "acquisition" not in data["waveform"]
    data = yaml.safe_load(_palmsens_fit_yaml())
    data["waveform"]["acquisition"] = {"mode": "ramp"}  # stated: not re-flagged
    assert not flag_end_of_step(data)
    assert "never automatic" in END_OF_STEP_NOTE and "CSV export" in END_OF_STEP_NOTE


def test_a_staircase_block_round_trips_through_fit_yaml():
    """A non-default block is written (only the keys that differ) and read back equal."""
    cfg = replace(from_yaml(SIMPLE_EC.read_text(encoding="utf-8")), waveform=STAIR)
    body = yaml.safe_load(to_yaml(cfg))
    assert body["waveform"]["acquisition"] == {"mode": "staircase", "sampling": "sampled",
                                                "step_V": 0.005}  # fmt: skip
    assert from_yaml(to_yaml(cfg)).waveform == STAIR


# ------------------------------------------------------------------ e. the app
@pytest.mark.slow
def test_the_app_shows_the_flag_on_load_and_saves_it_again(monkeypatch):
    """In the app: an old PalmSens-origin session loads with the flag shown (an info,
    not a warning: nothing failed to carry over), and Save session writes it back."""
    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT, capture_downloads

    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.file_uploader(key="session_upload").set_value(
        [("fit.yaml", _palmsens_fit_yaml().encode(), "application/x-yaml")]
    ).run()
    assert not at.exception and not at.error
    assert not at.sidebar.warning, [w.value for w in at.sidebar.warning]
    assert any(i.value == END_OF_STEP_NOTE for i in at.sidebar.info)
    saved = yaml.safe_load(downloads["Save session (.yaml)"])
    assert saved["waveform"]["acquisition"] == {"end_of_step_sampling": True}
    # the saved session loads back flagged, still with nothing reported
    session = downloads["Save session (.yaml)"]
    at.sidebar.file_uploader(key="session_upload").set_value(
        [("session.yaml", session.encode(), "application/x-yaml")]
    ).run()
    assert not at.exception and not at.sidebar.warning
    assert any(i.value == END_OF_STEP_NOTE for i in at.sidebar.info)


@pytest.mark.slow
def test_a_native_model_behind_ru_simulates_on_request_only():
    """Behind R_u on the native engine (Simulate adds no C_dl: the Kirchhoff root)
    nothing runs until the button; it then runs for those inputs, and a change of inputs
    asks again. The native engine without R_u runs at once.
    CA's E_rest says what it does behind R_u."""
    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT

    from app_parts.simulate_tab import ON_REQUEST_NOTE

    def charts(at):
        return len(at.get("arrow_vega_lite_chart")) + len(at.get("vega_lite_chart"))

    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    assert not any(i.value == ON_REQUEST_NOTE for i in at.info)  # R_u = 0: at once
    at.sidebar.number_input(key="sol_Ru").set_value(50.0).run()  # native behind R_u
    assert not at.exception
    assert any(i.value == ON_REQUEST_NOTE for i in at.info)
    assert charts(at) == 0
    at.button(key="sim_request_solution").click().run()
    assert not at.exception and not at.error
    assert not any(i.value == ON_REQUEST_NOTE for i in at.info) and charts(at) > 0
    at.run()  # same inputs: still shown
    assert not any(i.value == ON_REQUEST_NOTE for i in at.info)
    at.sidebar.number_input(key="sol_Ru").set_value(60.0).run()
    assert any(i.value == ON_REQUEST_NOTE for i in at.info)
    at.sidebar.number_input(key="sol_Ru").set_value(0.0).run()
    assert not any(i.value == ON_REQUEST_NOTE for i in at.info)  # no R_u: at once
    next(s for s in at.sidebar.selectbox if s.label == "Technique").set_value("CA").run()
    e_rest = at.sidebar.number_input(key="sol_Erest")
    assert "equilibrium with E_rest" in e_rest.help


# ------------------------------------------------------------------ f. edge cases
def test_a_files_row_waveform_keeps_the_acquisition_block():
    """The per-file waveform of Fit data (row_waveform) keeps the block,
    so a staircase is not fitted as a ramp and the PalmSens flag reaches the manifest."""
    import pandas as pd

    from app_parts.fit_cv import row_waveform

    row = pd.Series({"E_start (V)": 0.4, "E_vertex (V)": -0.2, "scan rate (V/s)": 0.05})
    flagged = replace(CV, acquisition=Acquisition(end_of_step_sampling=True))
    for wave in (STAIR, flagged):
        got = row_waveform(row, wave)
        assert got.acquisition == wave.acquisition
        assert (got.E_start, got.E_vertex, got.scan_rate_V_s) == (0.4, -0.2, 0.05)
        assert Waveform(**dataclass_asdict(got)) == got  # the manifest's record reads back


def dataclass_asdict(obj):
    """dataclasses.asdict, as fit_cv records a waveform."""
    from dataclasses import asdict

    return asdict(obj)


@pytest.mark.parametrize("waveform", ["omitted", None])
def test_a_legacy_palmsens_fit_yaml_without_a_waveform_is_flagged(waveform):
    """A fit.yaml read from .pssession files with no waveform (or a null
    one) loads as the default CV with the flag, and is written back with it."""
    data = yaml.safe_load(_palmsens_fit_yaml())
    if waveform == "omitted":
        del data["waveform"]
    else:
        data["waveform"] = None
    text = yaml.safe_dump(data, sort_keys=False)
    cfg = from_yaml(text)
    assert cfg.waveform == Waveform(acquisition=Acquisition(end_of_step_sampling=True))
    assert read_session(text).end_of_step
    again = from_yaml(to_yaml(cfg))
    assert again.waveform == cfg.waveform
    csv = yaml.safe_dump({**data, "read": {**data["read"], "pattern": "*.csv"}})
    assert from_yaml(csv).waveform == Waveform()


def _solver_spy(monkeypatch, armed: list | None = None) -> list[str]:
    """Record every call of the solvers the app reaches (engine.run, solution.simulate,
    mixed.simulate), still running them: a load that simulates shows up here. With
    `armed`, only the calls made while it is non-empty."""
    from echemlab import solution

    calls: list[str] = []
    for mod, name in ((engine, "run"), (solution, "simulate"), (mixed, "simulate")):
        real = getattr(mod, name)

        def spy(*a, _real=real, _name=f"{mod.__name__}.{name}", **k):
            if armed is None or armed:
                calls.append(_name)
            return _real(*a, **k)

        monkeypatch.setattr(mod, name, spy)
    return calls


def _reload_waits_for_the_button(at, tab: str, downloads: dict, monkeypatch) -> None:
    """After Simulate was pressed, the session saved and loaded again with
    the simulation cache empty shows the button again and calls no solver."""
    import streamlit as st

    from app_parts.simulate_tab import ON_REQUEST_NOTE

    at.button(key=f"sim_request_{tab}").click().run()
    assert not at.exception and not at.error
    assert not any(i.value == ON_REQUEST_NOTE for i in at.info)
    from app_parts import session as sess

    session = downloads["Save session (.yaml)"]
    # The upload's own run still draws the inputs before the load (already asked for, and
    # cached in the app): the spy and an emptied cache start where the load is applied
    armed: list[bool] = []
    real_apply = sess.apply_pending

    def applying():
        if sess.PENDING in st.session_state:
            st.cache_data.clear()
            armed.append(True)
        real_apply()

    monkeypatch.setattr(sess, "apply_pending", applying)
    calls = _solver_spy(monkeypatch, armed)
    at.sidebar.file_uploader(key="session_upload").set_value(
        [("session.yaml", session.encode(), "application/x-yaml")]
    ).run()
    assert not at.exception
    assert armed and any(i.value == ON_REQUEST_NOTE for i in at.info)
    assert calls == []


@pytest.mark.slow
def test_a_reloaded_session_behind_ru_waits_for_the_button(monkeypatch):
    """Through a load, solution model: no solver runs before the button, and a reload
    of the same session (cache emptied) asks again instead of reusing the old press."""
    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT, capture_downloads

    from app_parts.simulate_tab import ON_REQUEST_NOTE

    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    calls = _solver_spy(monkeypatch)
    at.sidebar.number_input(key="sol_Ru").set_value(50.0).run()  # native behind R_u
    assert any(i.value == ON_REQUEST_NOTE for i in at.info)
    assert calls == []  # nothing ran behind the note
    monkeypatch.undo()  # the spies only; capture_downloads again below
    downloads = capture_downloads(monkeypatch)
    _reload_waits_for_the_button(at, "solution", downloads, monkeypatch)


@pytest.mark.slow
def test_a_reloaded_mixed_session_behind_ru_waits_for_the_button(monkeypatch):
    """Through a load, mixed model behind R_u: the same as the solution model. The spy
    is armed once the app's first page (a solution E at R_u = 0, native, so it
    runs solution.simulate) is drawn, and emptied once the mixed template is drawn (also
    at R_u = 0): only the calls after the load count."""
    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT, MIXED_KIND, capture_downloads, mixed_model

    from app_parts.simulate_tab import ON_REQUEST_NOTE
    from echemlab.config import mixed_to_yaml

    downloads = capture_downloads(monkeypatch)
    armed: list = []
    calls = _solver_spy(monkeypatch, armed)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    armed.append(True)
    at.segmented_control(key="model_kind").set_value(MIXED_KIND).run()
    calls.clear()  # the mixed template has values now and draws at R_u = 0: only the load counts
    text = mixed_to_yaml(replace(mixed_model(), Ru_ohm=50.0))
    up = next(u for u in at.file_uploader if u.key == "mixed_upload")
    up.set_value([("model.yaml", text.encode(), "application/x-yaml")]).run()
    assert not at.exception
    assert any(i.value == ON_REQUEST_NOTE for i in at.info)
    assert "echemlab.mixed.simulate" not in calls and "echemlab.solution.simulate" not in calls
    monkeypatch.undo()
    downloads = capture_downloads(monkeypatch)
    _reload_waits_for_the_button(at, "mixed", downloads, monkeypatch)


@pytest.mark.slow
@pytest.mark.parametrize("block", [{"end_of_step_sampling": True},
                                   {"mode": "staircase", "step_V": 0.005}])  # fmt: skip
def test_fit_data_keeps_the_loaded_acquisition_block(monkeypatch, block):
    """Through the app's own fit preparation: a session whose waveform has
    a block, a file attached, Fit pressed. The PalmSens flag reaches the per-file record;
    a staircase is refused (the fit reads ramps only) instead of being fitted as a ramp."""
    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT, capture_downloads

    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.radio(key="sol_kinetics").set_value("butler_volmer").run()
    session = yaml.safe_load(downloads["Save session (.yaml)"])
    session["waveform"]["acquisition"] = block
    at.sidebar.file_uploader(key="session_upload").set_value(
        [("session.yaml", yaml.safe_dump(session).encode(), "application/x-yaml")]
    ).run()
    assert not at.exception
    raw = (ROOT / "examples" / "synthetic_scan_rate_series" / "ferro_200mVs.txt").read_bytes()
    at.file_uploader[0].set_value([("ferro_200mVs.txt", raw, "text/plain")]).run()
    next(n for n in at.number_input if n.label == "Max. iterations").set_value(2).run()
    next(b for b in at.button if b.label == "Fit").click().run()
    assert not at.exception
    if block.get("mode") == "staircase":  # fitted with the staircase observation
        assert not at.error, [e.value for e in at.error]
        records = at.session_state["last_fit"][4]
        assert records[0]["waveform"]["acquisition"]["mode"] == "staircase"
    else:
        assert not at.error, [e.value for e in at.error]
        records = at.session_state["last_fit"][4]
        assert records[0]["waveform"]["acquisition"]["end_of_step_sampling"] is True


def test_the_1x_waveform_defaults_are_frozen():
    """The curve-identity test builds both sides with today's Waveform, so a
    changed shared default would pass it. 1.x's defaults (params.Waveform)
    are pinned here independently, and a legacy file's block-free Waveform equals them."""
    frozen = {"technique": "CV", "E_start": 0.5, "E_vertex": -0.5, "scan_rate_V_s": 0.1,
              "n_cycles": 1, "E_step": -0.5, "duration_s": 2.0, "E_vertex2": None}  # fmt: skip
    assert set(frozen) == set(WAVE_FIELDS)
    assert {k: getattr(Waveform(), k) for k in WAVE_FIELDS} == frozen
    assert Waveform().acquisition == Acquisition()  # the 1.x reading: ramp, averaged bins
