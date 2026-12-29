"""Pulse techniques (NPV, DPV, SWV, cyclic SWV) in the app, the fit.yaml/CLI and batch (the
library runs them).

Validation logic:

a. keys: the sidebar offers the four pulse labels to every model kind; their fields are
   session keys with the widgets' ranges and options (the precondition of the saved-format check);
b. the plot's SWV components: one stacked run split into i_f and i_r gives the same Δi
   as the net run, and the tread potentials (pulse.arrange's order), to 1e-12 relative;
   the DPV midpoint axis is display only (x + ΔE_pulse/2, the CSV frame untouched);
c. saved format: a pulse block written by config.to_yaml, read back, filled into
   the widgets (session._pulse_widgets) and rebuilt by the form gives the same Waveform;
   fit.yaml refuses a projected C_dl or a CPE under a pulse at load;
d. batch: a DPV folder fits E⁰′ back to the simulated value (0.1 mV) with the config's
   programme, no scan rate recorded;
e. the app: each technique simulates for a solution model; an SWV of a layer and a
   DPV of a mixed model plot; a g > 2 Frumkin layer under a pulse shows its phase-constant flag; a
   DPV file fits in Fit data and the exported fit.yaml reloads to the sidebar's waveform;
   a cyclic SWV session saves and reloads to the same fields (slow);
f. the SWV example (examples/synthetic_swv): its files are its script's output byte for
   byte and read as its fit.yaml's programme; fit_folder's batch fits them back to the
   true E⁰′ (1 mV) and k⁰ (5 %, 1 % noise) (slow).
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from echemlab import engine
from echemlab.params import Chemistry, Electrode, Pulse, Waveform

EL = Electrode.disc(1.5)
DPV = Waveform("DPV", E_start=0.5, pulse=Pulse(E_end=-0.5, step_V=0.02, t_pulse_s=0.05,
                                               t_base_s=0.5, pulse_V=-0.05))  # fmt: skip
SWV = Waveform("SWV", E_start=0.5, pulse=Pulse(E_end=-0.3, step_V=0.02, t_pulse_s=0.01,
                                               amplitude_V=0.025))  # fmt: skip
PULSE_LABELS = ("NPV", "DPV", "SWV", "Cyclic SWV")


# ---------------------------------------------------------------------- a. keys
def test_every_model_kind_offers_the_pulse_family_and_its_keys_are_saved():
    """The four labels in SOLUTION/LAYER_TECHNIQUES; the pulse fields under each prefix
    are session keys, with ranges and option lists."""
    from app_parts import session as sess
    from app_parts.sidebar import LAYER_TECHNIQUES, SOLUTION_TECHNIQUES
    from app_parts.sidebar import PULSE_LABELS as LABELS

    assert set(PULSE_LABELS) == set(LABELS)
    assert set(PULSE_LABELS) <= set(SOLUTION_TECHNIQUES) and set(PULSE_LABELS) <= set(
        LAYER_TECHNIQUES
    )
    opts = sess._options()
    # written out here, not read from sess._PULSE: a field dropped there must fail
    fields = ("pstepmV", "tpulsems", "tbasems", "Ebase", "dpvmV", "pagainst", "swvmV",
              "swvresid", "psampling", "pwinms", "tquiet")  # fmt: skip
    assert set(sess._PULSE) == set(fields)
    for prefix in ("sol_", "s_", "m_"):
        for key in fields:
            assert f"{prefix}{key}" in sess.SIDEBAR_KEYS
        assert set(PULSE_LABELS) <= set(opts[f"{prefix}technique"])
        assert f"{prefix}psampling" in opts and f"{prefix}swvresid" in opts
        assert f"{prefix}pagainst" in sess.BOOL_KEYS
        assert sess._range(f"{prefix}tpulsems") == (0.01, math.inf)
        assert sess._range(f"{prefix}tquiet") == (0.0, math.inf)
    # the DPV midpoint checkbox is saved and reset like the other Simulate keys
    from app_parts.simulate_tab import PULSE_MIDPOINT

    assert PULSE_MIDPOINT in sess.SIDEBAR_KEYS and PULSE_MIDPOINT in sess.BOOL_KEYS
    # a pulse fit's parameter choice has its own key, saved beside the CV fit's
    assert sess.fit_names_key(Chemistry(), pulse=True) == "fit_names_Chemistry_pulse"
    assert sess.fit_names_key(Chemistry()) == "fit_names_Chemistry"
    assert {"fit_names_Chemistry_pulse", "fit_names_SurfaceModel_film_pulse"} <= set(sess.FIT_NAMES)


# ---------------------------------------------------------------------- b. plot frames
def test_one_stacked_swv_run_gives_the_net_run_and_its_components():
    """pulse_frame on the stacked run: Δi = i_f − i_r equals the net run's datum; x the
    treads; times increasing (cyclic SWV too)."""
    from app_parts.simulate_tab import pulse_frame, pulse_run_wave

    for cyclic in (False, True):
        wave = replace(SWV, pulse=replace(SWV.pulse, cyclic=cyclic))
        stacked = pulse_run_wave(wave)
        assert stacked.pulse.residual == "stacked" and wave.pulse.residual == "net"
        run = engine.run(Chemistry(), EL, stacked)
        df = pulse_frame(run, wave)
        net = engine.run(Chemistry(), EL, wave)
        # each component is the stacked run's own sample (i_f even, i_r odd in time order)
        assert np.array_equal(df["i_forward_A"].to_numpy(), np.asarray(run.current)[0::2])
        assert np.array_equal(df["i_reverse_A"].to_numpy(), np.asarray(run.current)[1::2])
        scale = float(np.max(np.abs(net.current)))
        assert np.max(np.abs(df["current_A"] - net.current)) <= 1e-12 * scale
        assert np.allclose(df["i_forward_A"] - df["i_reverse_A"], df["current_A"], rtol=0,
                           atol=1e-15 * scale)  # fmt: skip
        assert np.array_equal(df["potential_V"].to_numpy(), net.potential)
        assert np.all(np.diff(df["time_s"]) > 0)


def test_the_dpv_midpoint_axis_is_display_only():
    """pulse_plot_frame moves DPV's x by ΔE_pulse/2 when asked, leaves the frame alone."""
    from app_parts.simulate_tab import pulse_frame, pulse_plot_frame, pulse_run_wave

    df = pulse_frame(engine.run(Chemistry(), EL, DPV), DPV)
    before = df.copy()
    shifted = pulse_plot_frame(df, DPV, midpoint=True)
    plain = pulse_plot_frame(df, DPV, midpoint=False)
    pd.testing.assert_frame_equal(df, before)
    E = df["potential_V"].to_numpy()
    assert np.array_equal(plain["potential_V"].to_numpy(), E)
    # DPV's pulse_V is −50 mV: the midpoint is base − 25 mV
    assert np.allclose(shifted["potential_V"], E - 0.025, rtol=0, atol=1e-15)
    for frame in (plain, shifted):
        assert np.array_equal(frame["I_A"].to_numpy(), df["current_A"].to_numpy())
    assert set(plain["curve"]) == {"Δi"}
    swv = pulse_frame(engine.run(Chemistry(), EL, pulse_run_wave(SWV)), SWV)
    long = pulse_plot_frame(swv, SWV, midpoint=True)  # not a DPV: no shift
    assert set(long["curve"]) == {"Δi", "i_f", "i_r"}
    assert np.isfinite(long["I_A"]).all()
    assert np.array_equal(long["potential_V"].to_numpy(), np.tile(swv["potential_V"], 3))


# ---------------------------------------------------------------------- c. saved format
def _config(wave: Waveform, fit_names=("E0",)):
    from echemlab.config import FitConfig

    return FitConfig(Chemistry(), EL, wave, fit=list(fit_names))


ROUND_TRIP = [
    Waveform("NPV", E_start=0.4, pulse=Pulse(E_end=-0.4, step_V=0.01, t_pulse_s=0.05,
                                             t_base_s=1.0, E_base=0.45, t_quiet_s=2.0)),
    DPV,
    Waveform("DPV", E_start=-0.4, pulse=Pulse(E_end=0.4, step_V=0.005, t_pulse_s=0.05,
                                              t_base_s=0.5, pulse_V=-0.05,
                                              pulse_against_scan=True, sampling="averaged",
                                              window_s=0.02)),
    replace(SWV, pulse=replace(SWV.pulse, cyclic=True, residual="stacked")),
]  # fmt: skip


@pytest.mark.parametrize("wave", ROUND_TRIP)
def test_a_pulse_block_round_trips_through_fit_yaml_and_the_widgets(wave):
    """to_yaml → from_yaml gives the same Waveform; _pulse_widgets → the form's formula
    (written out here, as sidebar.pulse_form builds it) gives it back. The real form is
    the slow test below's."""
    from app_parts import session as sess
    from app_parts.sidebar import PULSE_LABELS as LABELS
    from app_parts.sidebar import PULSE_SAMPLING, SWV_RESIDUALS
    from echemlab.config import from_yaml, to_yaml

    back = from_yaml(to_yaml(_config(wave))).waveform
    assert back == wave
    out: dict = {}
    sess._pulse_widgets(back, "s_", out)
    g = {k.removeprefix("s_"): v for k, v in out.items()}
    s = math.copysign(1.0, g["Evert"] - g["Estart"])
    extra = {}
    if "tbasems" in g:
        extra["t_base_s"] = g["tbasems"] * 1e-3
    if "Ebase" in g:
        extra["E_base"] = g["Ebase"]
    if "dpvmV" in g:
        extra["pulse_V"] = (-s if g["pagainst"] else s) * g["dpvmV"] * 1e-3
        extra["pulse_against_scan"] = g["pagainst"]
    if "swvmV" in g:
        extra.update(amplitude_V=g["swvmV"] * 1e-3, cyclic=g["technique"] == "Cyclic SWV",
                     residual=SWV_RESIDUALS[g["swvresid"]])  # fmt: skip
    sampling = PULSE_SAMPLING[g["psampling"]]
    rebuilt = Waveform(LABELS[g["technique"]], E_start=g["Estart"], pulse=Pulse(
        E_end=g["Evert"], step_V=g["pstepmV"] * 1e-3, t_pulse_s=g["tpulsems"] * 1e-3,
        t_quiet_s=g["tquiet"], sampling=sampling,
        window_s=g.get("pwinms", 0.0) * 1e-3, **extra))  # fmt: skip
    for a, b in zip(asdict_flat(rebuilt), asdict_flat(wave)):
        assert a[0] == b[0]
        assert (
            a[1] == pytest.approx(b[1], rel=1e-12, abs=1e-15)
            if isinstance(b[1], float)
            else a[1] == b[1]
        )


@pytest.mark.slow
@pytest.mark.parametrize("wave", ROUND_TRIP)
def test_a_pulse_fit_yaml_loads_into_the_real_form_and_saves_back(wave, monkeypatch):
    """The saved-format check through sidebar.pulse_form itself: a fit.yaml of each waveform, loaded
    as a session, is saved back with the same waveform block."""
    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT, capture_downloads

    from echemlab.config import read_session, to_yaml

    downloads = capture_downloads(monkeypatch)
    text = to_yaml(_config(wave))
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.file_uploader(key="session_upload").set_value(
        [("pulse.yaml", text.encode(), "application/x-yaml")]
    ).run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    saved = read_session(downloads["Save session (.yaml)"]).config["waveform"]
    assert saved == read_session(text).config["waveform"]


def asdict_flat(wave: Waveform) -> list[tuple]:
    """(name, value) of a waveform's fields and its pulse block's, in order."""
    from dataclasses import asdict

    d = asdict(wave)
    pulse = d.pop("pulse")
    return sorted(d.items()) + sorted(pulse.items())


def test_fit_yaml_refuses_a_projected_cdl_or_a_cpe_under_a_pulse():
    """config.from_yaml: Cdl_uF in `fit` or a CPE block under a pulse is refused at load,
    by name."""
    from echemlab import background as bgm
    from echemlab.config import from_yaml, to_yaml

    text = to_yaml(_config(DPV, ("E0", "Cdl_uF")))
    with pytest.raises(ValueError, match="projected C_dl"):
        from_yaml(text)
    # a CPE block under a pulse, α held or fitted, with or without its Q fitted
    for names in (("E0",), ("E0", "Cdl_uF"), ("E0", "Cdl_uF", bgm.ALPHA_KEY)):
        cfg = replace(_config(SWV, names), capacitance=bgm.CPE(0.9, True))
        with pytest.raises(ValueError, match="CPE"):
            from_yaml(to_yaml(cfg))


# ---------------------------------------------------------------------- d. batch
def test_batch_fits_a_dpv_folder_with_the_configs_programme(tmp_path):
    """Two DPV files simulated at E⁰′ = 0.02 V; the config starts at 0 V: E⁰′ comes back
    to 0.1 mV and the row records no scan rate."""
    from echemlab import batch
    from echemlab.config import to_yaml

    true = Chemistry(E0=0.02)
    for k in (1, 2):
        sim = engine.run(true, EL, DPV)
        pd.DataFrame({"Potential (V)": sim.potential, "Current (A)": sim.current}).to_csv(
            tmp_path / f"dpv_{k}.csv", index=False)  # fmt: skip
    cfg = replace(_config(DPV), max_iterations=30)
    cfg = replace(cfg, read=replace(cfg.read, potential=0, current=1, pattern="*.csv"))
    out, table = batch.run(tmp_path, to_yaml(cfg), workers=1)
    assert list(table["status"]) == ["ok", "ok"], table.get("message")
    assert np.allclose(table["E0"], 0.02, rtol=0, atol=1e-4)
    assert table["scan_rate_V_s"].isna().all()
    assert (out / "curves" / "dpv_1.csv").exists()


# ---------------------------------------------------------------------- e. the app
def _sol_app(label: str):
    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT

    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox(key="sol_technique").set_value(label).run()
    at.sidebar.number_input(key="sol_pstepmV").set_value(20.0).run()
    return at


def _chart_fields(at) -> list[tuple]:
    import json

    out = []
    for e in at.get("vega_lite_chart"):
        spec = json.loads(e.proto.spec)
        for s in [spec, *spec.get("layer", [])]:
            enc = s.get("encoding", {})
            if "x" in enc and "y" in enc:
                out.append((enc["x"]["field"], enc["y"]["field"],
                            enc.get("color", {}).get("field")))  # fmt: skip
    return out


@pytest.mark.slow
@pytest.mark.parametrize("label", PULSE_LABELS)
def test_the_app_simulates_each_pulse_technique(label, monkeypatch):
    """A solution model's NPV, DPV, SWV and cyclic SWV run and plot against potential; SWV
    overlays i_f, i_r and Δi (colour "curve"), and its CSV carries both components with
    Δi = i_f − i_r; the pulse note is shown."""
    import io

    from test_app import capture_downloads

    downloads = capture_downloads(monkeypatch)
    at = _sol_app(label)
    assert not at.exception and not at.error, [e.value for e in at.error]
    fields = _chart_fields(at)
    swv = label.endswith("SWV")
    assert ("potential_V", "I_A", "curve" if swv else None) in fields
    csv = pd.read_csv(io.StringIO(downloads["Curve (CSV)"]))
    assert len(csv) > 2 and np.isfinite(csv["current_A"]).all()
    assert np.ptp(csv["current_A"]) > 0  # a wave, not an empty or flat run
    if swv:
        f, r = csv["i_forward_A"], csv["i_reverse_A"]
        assert np.allclose(f - r, csv["current_A"], rtol=1e-12, atol=0)
    assert any("one datum per" in c.value for c in at.caption)
    assert any("No closed-form check here for a pulse" in c.value for c in at.caption)


@pytest.mark.slow
def test_a_layer_swv_and_a_frumkin_flag_and_a_mixed_dpv_plot():
    """A surface layer's SWV plots; a mixed model's DPV plots the datum. (The phase-constant flag of
    a Frumkin layer past g = 2 is the next test's, on an NPV.)"""
    from test_app import mixed_app, surface_app

    at = surface_app()
    at.sidebar.selectbox(key="s_technique").set_value("SWV").run()
    at.sidebar.number_input(key="s_pstepmV").set_value(20.0).run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert ("potential_V", "I_A", "curve") in _chart_fields(at)
    at = mixed_app()
    at.sidebar.selectbox(key="m_technique").set_value("DPV").run()
    at.sidebar.number_input(key="m_pstepmV").set_value(20.0).run()
    buttons = [b for b in at.button if (b.label or "").startswith("Simulate")]
    if buttons:  # a mixed model runs on request
        buttons[0].click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert ("potential_V", "I_A", None) in _chart_fields(at)


@pytest.mark.slow
def test_a_frumkin_layer_past_g2_under_a_pulse_loads_and_is_flagged():
    """A fit.yaml of a Frumkin layer past g = 2 (λ 3) on an NPV
    loads into the surface sidebar's pulse fields and Simulate shows the phase-constant flag."""
    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT

    from echemlab import surface
    from echemlab.config import FitConfig, to_yaml

    model = surface.SurfaceModel(couples=(surface.SurfaceCouple(E0=0.0, ks_s=1e3),),
                                 Gamma_mol_cm2=1e-10, lam=3.0)  # fmt: skip
    wave = Waveform("NPV", E_start=-0.2, pulse=Pulse(E_end=0.3, step_V=0.02, t_pulse_s=0.02,
                                                     t_base_s=0.04, E_base=-0.3))  # fmt: skip
    text = to_yaml(FitConfig(model, Electrode(area_mm2=7.0), wave, fit=["S.Gamma"]))
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.file_uploader(key="session_upload").set_value(
        [("frumkin_npv.yaml", text.encode(), "application/x-yaml")]
    ).run()
    assert not at.exception, [e.value for e in at.exception]
    assert at.sidebar.selectbox(key="s_technique").value == "NPV"
    assert at.sidebar.number_input(key="s_Ebase").value == pytest.approx(-0.3)
    assert not at.error, [e.value for e in at.error]
    assert any(w.value == surface.PHASE_CONSTANT_LEG_FLAG for w in at.warning)


@pytest.mark.slow
def test_the_app_fits_a_dpv_file_and_exports_its_fit_yaml(monkeypatch):
    """Fit data on a DPV text file: step 3 offers no C_dl, Fit runs and step 5 shows the
    result, with no scan rate or C_dl in its table, manifest or CSV; the exported fit.yaml
    reads back to the sidebar's waveform. Editing a pulse field after the fit makes the
    result stale (the fingerprint holds the waveform), and the CV fit's own parameter
    choice is untouched by the pulse fit's."""
    import io
    import json

    from test_app import capture_downloads

    from app_parts import session as sess
    from echemlab.config import from_yaml

    downloads = capture_downloads(monkeypatch)
    sim = engine.run(Chemistry(E0=0.02), EL, DPV)
    csv = pd.DataFrame({"Potential (V)": sim.potential, "Current (A)": sim.current})
    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT

    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()  # CV first
    at.file_uploader[0].set_value([("dpv.csv", csv.to_csv(index=False).encode(),
                                    "text/csv")]).run()  # fmt: skip
    cv = at.multiselect(key="fit_names_Chemistry")
    cv_choice = ["E0", "Cdl_uF"]  # not the CV default (D, C_dl): a choice to keep
    assert cv.value != cv_choice
    cv.set_value(cv_choice).run()
    at.sidebar.selectbox(key="sol_technique").set_value("DPV").run()
    at.sidebar.number_input(key="sol_pstepmV").set_value(20.0).run()
    pick = at.multiselect(key="fit_names_Chemistry_pulse")
    assert "Cdl_uF" not in pick.options
    pick.set_value(["E0"]).run()
    at.number_input(key="fit_max_iter").set_value(10).run()
    [b for b in at.button if b.label == "Fit"][0].click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert at.success or at.warning
    saved = downloads["Save session (.yaml)"]
    cfg = from_yaml(downloads["Export config (fit.yaml)"])
    assert cfg.waveform.technique == "DPV" and cfg.fit == ["E0"]
    assert cfg.waveform.pulse.step_V == pytest.approx(0.02, rel=1e-12)
    assert cfg.waveform.pulse.pulse_V == pytest.approx(-0.05, rel=1e-12)
    # the whole programme is the sidebar's: the session's waveform, which Simulate ran
    import yaml

    from echemlab.config import read_session

    exported = yaml.safe_load(downloads["Export config (fit.yaml)"])["waveform"]
    assert exported == read_session(downloads["Save session (.yaml)"]).config["waveform"]
    per_file = [t.value for t in at.table if "R²" in t.value.columns][0]
    assert not {"v (V/s)", "C_dl (µF)"} & set(per_file.columns)
    man = json.loads(downloads["Fit manifest (JSON)"])
    row = man["fit"]["per_file"][0]
    assert row["scan_rate_V_s"] is None and "Cdl_uF" not in row
    # a pulse fit's check compares the whole curve only (no sweep peaks)
    check = man["numerics"]["convergence"]
    assert check["checked"] is True and len(check["datasets"]) == 1
    assert [r["quantity"] for r in check["datasets"][0]["table"]] == [
        "Whole curve, max |Δi| / max |i|"
    ]
    params = pd.read_csv(io.StringIO(downloads["Fitted parameters (CSV)"]))
    each = params[params["table"] == "per_file"]
    assert len(each) == 1 and each["value"].isna().all() and each["key"].isna().all()
    assert each["scan_rate_V_s"].isna().all() and each["r2"].notna().all()
    curves = pd.read_csv(io.StringIO(downloads["Measured + fitted curves (CSV)"]))
    assert curves["scan_rate_V_s"].isna().all() and len(curves) > 0
    # a pulse field edited after the fit: the old result is no longer shown as current
    at.sidebar.number_input(key="sol_tpulsems").set_value(40.0).run()
    assert any("Inputs changed since the last fit" in i.value for i in at.info)
    assert not [t for t in at.table if "R²" in t.value.columns]  # no result table left
    assert not [b for b in at.get("download_button") if "Fit manifest" in str(b.proto.label)]
    # back to CV: its own choice, C_dl kept (a shared key had lost it to the pulse filter)
    at.sidebar.selectbox(key="sol_technique").set_value("CV").run()
    assert at.multiselect(key="fit_names_Chemistry").value == cv_choice
    # a session saved before the pulse choice had its own key: the pulse fit's choice in
    # the shared key seeds it, so a save without data keeps fit: [E0]
    data = yaml.safe_load(saved)
    widgets = data["app"]["fit"]["widgets"]
    widgets["fit_names_Chemistry"] = widgets.pop("fit_names_Chemistry_pulse")
    del data["app"]["fit"][sess.PULSE_OWN_KEY]  # written by every save
    old = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    old.sidebar.file_uploader(key="session_upload").set_value(
        [("old.yaml", yaml.safe_dump(data, allow_unicode=True).encode(), "application/x-yaml")]
    ).run()
    assert not old.exception and not old.error, [e.value for e in old.error]
    assert read_session(downloads["Save session (.yaml)"]).config["fit"] == ["E0"]


@pytest.mark.slow
def test_a_cyclic_swv_session_saves_and_reloads(monkeypatch):
    """A surface cyclic SWV session: its waveform is an SWV with `cyclic`, and a fresh app
    loading it shows the same selector and fields."""
    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT, capture_downloads, surface_app

    from echemlab.config import read_session

    downloads = capture_downloads(monkeypatch)
    at = surface_app()
    at.sidebar.selectbox(key="s_technique").set_value("Cyclic SWV").run()
    at.sidebar.number_input(key="s_pstepmV").set_value(20.0).run()
    at.sidebar.number_input(key="s_swvmV").set_value(30.0).run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    text = downloads["Save session (.yaml)"]  # before the fresh app overwrites it
    wave = read_session(text).config["waveform"]
    assert wave["technique"] == "SWV" and wave["pulse"]["cyclic"] is True
    assert wave["pulse"]["amplitude_V"] == pytest.approx(0.03, rel=1e-12)
    again = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    again.sidebar.file_uploader(key="session_upload").set_value(
        [("s.yaml", text.encode(), "application/x-yaml")]
    ).run()
    assert not again.exception
    assert again.sidebar.selectbox(key="s_technique").value == "Cyclic SWV"
    assert again.sidebar.number_input(key="s_pstepmV").value == pytest.approx(20.0)
    assert again.sidebar.number_input(key="s_swvmV").value == pytest.approx(30.0)
    assert not again.error, [e.value for e in again.error]
    # the reloaded app writes the same waveform back
    assert read_session(downloads["Save session (.yaml)"]).config["waveform"] == wave


# ---------------------------------------------------------------------- f. the SWV example
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "synthetic_swv"


def _example_script():
    import importlib.util

    spec = importlib.util.spec_from_file_location(
        "make_synthetic_swv", EXAMPLE.parent / "make_synthetic_swv.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


def test_the_swv_example_is_what_its_script_writes(tmp_path):
    """examples/synthetic_swv is make_synthetic_swv.py's output, byte for byte; its fit.yaml
    is an SWV fitting E⁰′ and k⁰, and each file reads as that programme (fit._prepare_pulse)."""
    from echemlab import fit, io
    from echemlab.config import from_yaml

    script = _example_script()
    script.main(tmp_path)
    for name in (*script.FILES, "fit.yaml"):
        assert (tmp_path / name).read_bytes() == (EXAMPLE / name).read_bytes(), name
    cfg = from_yaml((EXAMPLE / "fit.yaml").read_text(encoding="utf-8"))
    assert cfg.waveform == script.WAVE and cfg.fit == ["E0", "k0_cm_s"]
    for name in script.FILES:
        df = io.read_numeric_table((EXAMPLE / name).read_bytes())
        E, i = df.iloc[:, 0].to_numpy(float), df.iloc[:, 1].to_numpy(float) * 1e-6
        assert len(E) == cfg.waveform.pulse.n_data(cfg.waveform.E_start)
        fit._prepare_pulse(fit.Sweep(name, E, i, cfg.waveform))


@pytest.mark.slow
def test_the_swv_example_fits_back_to_its_true_values(tmp_path):
    """fit_folder's batch on the example: E⁰′ to 1 mV and k⁰ to 5 % of the truth."""
    from echemlab import batch

    script = _example_script()
    out, table = batch.run(EXAMPLE, (EXAMPLE / "fit.yaml").read_text(encoding="utf-8"),
                           workers=2, out_dir=tmp_path / "out")  # fmt: skip
    assert list(table["status"]) == ["ok", "ok"], table.get("message")
    assert np.allclose(table["E0"], script.TRUTH.E0, rtol=0, atol=1e-3)
    assert np.allclose(table["k0_cm_s"], script.TRUTH.k0_cm_s, rtol=0.05, atol=0)


@pytest.mark.slow
def test_check_convergence_in_the_pulse_view_and_the_mixed_tab(monkeypatch):
    """The pulse view of a solution model and the mixed tab offer
    Check convergence; the next manifest carries the block (a pulse: whole curve only; a
    mixed model: `scope` partial); a surface pulse view has no button."""
    import json

    from test_app import capture_downloads, mixed_app, surface_app

    downloads = capture_downloads(monkeypatch)

    def block():
        return json.loads(downloads["Manifest (JSON)"])["numerics"]["convergence"]

    at = _sol_app("DPV")
    assert block()["checked"] is False
    next(b for b in at.button if b.label == "Check convergence").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    got = block()
    assert got["checked"] is True
    assert [r["quantity"] for r in got["table"]] == ["Whole curve, max |Δi| / max |i|"]

    at = mixed_app()
    buttons = [b for b in at.button if (b.label or "").startswith("Simulate")]
    if buttons:  # a mixed model runs on request
        buttons[0].click().run()
    assert block()["checked"] is False
    assert any("Scope: partial" in c.value for c in at.caption)
    next(b for b in at.button if b.label == "Check convergence").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    got = block()
    assert got["checked"] is True and got["scope"].startswith("partial")

    at = surface_app()
    at.sidebar.selectbox(key="s_technique").set_value("DPV").run()
    at.sidebar.number_input(key="s_pstepmV").set_value(20.0).run()
    assert not any(b.label == "Check convergence" for b in at.button)
    assert block()["reason"].startswith("not checked: surface")


@pytest.mark.slow
def test_an_swv_check_compares_the_exported_datum(monkeypatch):
    """An SWV's check compares Δi = i_f − i_r, the datum plotted and
    exported, not the stacked run's alternating i_f, i_r (twice as many points)."""
    import io

    from test_app import capture_downloads

    from echemlab import convergence

    seen = []
    original = convergence.compare

    def spy(run, finer, wave, baseline):
        seen.append(np.asarray(run.current))
        return original(run, finer, wave, baseline)

    monkeypatch.setattr(convergence, "compare", spy)
    downloads = capture_downloads(monkeypatch)
    at = _sol_app("SWV")
    next(b for b in at.button if b.label == "Check convergence").click().run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    csv = pd.read_csv(io.StringIO(downloads["Curve (CSV)"]))
    assert len(seen) == 1 and np.allclose(seen[0], csv["current_A"], rtol=1e-9, atol=0)
