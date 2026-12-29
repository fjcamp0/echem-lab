"""Smoke test: the Streamlit app renders all tabs with default inputs and no exception."""

import json
import math
import os
import re
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
import yaml
from _drafts import blank
from streamlit.testing.v1 import AppTest

from echemlab import convergence, peaks, surface
from echemlab.config import mechanism_to_yaml
from echemlab.mechanism import (
    TEMPLATES,
    ChemicalStep,
    ElectronTransfer,
    MechanismSpec,
    SpeciesSpec,
)
from echemlab.params import Chemistry, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

APP = str(Path(__file__).resolve().parents[1] / "app.py")


def _app_timeout() -> float:
    """Seconds one AppTest script run may take: ECHEMLAB_APPTEST_TIMEOUT, else 600."""
    raw = os.environ.get("ECHEMLAB_APPTEST_TIMEOUT", "600")
    try:
        value = float(raw)
    except ValueError:
        value = math.nan
    # nan and inf would reach Streamlit's thread join; a typo should fail loudly instead
    if not (math.isfinite(value) and value > 0):
        raise ValueError(f"ECHEMLAB_APPTEST_TIMEOUT must be a positive number of seconds: {raw!r}")
    return value


# A guard against a hung script, not a speed budget: speed is policed by the `slow` marker and
# --durations. It bounds each single script run (every .run() and .click().run()), not a whole
# test. The slowest single runs (ΔE_p and scan-rate series) take ~16 s alone on an 8-core
# Apple M2 and up to 144 s with 24 busy loops plus another full suite on the same machine, where
# a 120 s limit failed. 600 s is 4x that worst case. The stop is cooperative: on timeout
# Streamlit asks the script to stop and joins its thread without a limit, so the script halts at
# its next Streamlit call; a computation stuck inside one solver call is not interrupted (that
# would need a process-level watchdog such as pytest-timeout). Raise the value with the
# variable on a slower or busier machine.
APP_TIMEOUT = _app_timeout()


@pytest.mark.parametrize("raw", ["abc", "0", "-1", "nan", "inf"])
def test_app_timeout_rejects_a_value_that_is_not_a_positive_time(monkeypatch, raw):
    """A mistyped ECHEMLAB_APPTEST_TIMEOUT stops the run instead of disabling the guard."""
    monkeypatch.setenv("ECHEMLAB_APPTEST_TIMEOUT", raw)
    with pytest.raises(ValueError, match="positive number of seconds"):
        _app_timeout()


def test_app_timeout_reads_the_variable_and_defaults_to_600(monkeypatch):
    """The variable overrides the default; unset, every AppTest gets 600 s per script run."""
    monkeypatch.setenv("ECHEMLAB_APPTEST_TIMEOUT", "1500")
    assert _app_timeout() == 1500.0
    monkeypatch.delenv("ECHEMLAB_APPTEST_TIMEOUT")
    assert _app_timeout() == 600.0


def test_app_renders_with_defaults():
    """Default sidebar values give a simulation, no error banner."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    assert not at.exception
    assert not at.error
    assert at.title[0].value == "echem-lab"


def test_builder_mode_names_what_is_missing(draft_templates):
    """Custom mode loads a (blank) template and says which constants to fill in, without
    crashing."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox[0].set_value("Custom (builder)").run()
    assert not at.exception
    assert any("fill in" in w.value for w in at.warning)
    # a readable checklist grouped by table, not 'fill in: D.A, ET1.E0, C1.k';
    # what the Nernstian transfers do not use; the units of each step's rate constants.
    warning = next(w.value for w in at.warning if "Still to fill in" in w.value)
    assert "- *Species*: D of species A (cm²/s) · required" in warning
    assert "ET1 · E⁰ (V) · required" in warning and "C1 · k (s⁻¹) · required" in warning
    assert "D.A" not in warning and "nan" not in warning
    assert any("Not used: ET1 · Nernstian: k⁰ (cm/s), α = 0.5, λ (eV) not used" in c.value
               for c in at.caption)  # fmt: skip
    units = next(d.value for d in at.dataframe if "k_b" in d.value.columns)
    assert list(units["k"]) == ["k: s⁻¹"]
    assert not any("nan" in t.value for t in at.text)
    assert any("Complete the mechanism" in i.value for i in at.info)
    # the tabs stay, each says what is missing, and About is whole. Fit data
    # keeps its upload and says what the fit waits for.
    assert [t.label for t in at.tabs] == ["Simulate", "Series", "Fit data", "Manual", "About"]
    assert sum("Complete the mechanism" in i.value for i in at.info) == 2
    assert any(i.value.startswith("Complete the model to fit: still to fill in")
               for i in at.tabs[2].info)  # fmt: skip
    assert any("How to cite" in m.value for m in at.tabs[4].markdown)
    # the R_u field is in the sidebar in builder mode too.
    assert at.sidebar.number_input(key="sol_Ru").value == 0.0
    # the live scheme is drawn; ECE is not pH-dependent, so no view switch.
    charts = at.get("graphviz_chart")
    assert len(charts) == 1 and "ET1 · +e⁻" in charts[0].proto.spec
    assert not any(r.label == "Scheme shows" for r in at.radio)
    # Only the line styles drawn are explained: the ECE template is all "missing".
    assert any(c.value.startswith("Scheme lines: dashed: value missing.") for c in at.caption)
    assert not any("bold: derived" in c.value for c in at.caption)


def test_builder_scheme_switches_to_the_ph_view():
    """A pH-dependent mechanism offers 'At this pH', which redraws the scheme with
    the bulk split at that pH and adds the view's text lines; the scheme lines stay."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox(key="sol_mechanism").set_value("Square scheme (1e⁻/1H⁺)").run()
    assert not at.exception
    assert "E⁰′" not in at.get("graphviz_chart")[0].proto.spec
    at.radio(key="scheme_view").set_value("At this pH").run()
    assert not at.exception
    spec = at.get("graphviz_chart")[0].proto.spec
    assert "at pH 7" in spec and "(entered 1 mM)" in spec
    texts = [t.value for t in at.text]
    assert "At pH 7 (E⁰ entered at pH_ref 0):" in texts
    assert any(t.startswith("ET1: Ox + 1 e⁻ ⇌ Red") for t in texts)
    assert not any("nan" in t for t in texts)


def _dimer_spec(**kw) -> MechanismSpec:
    """A complete planar E + dimerization mechanism for the builder."""
    return MechanismSpec(
        "dimer",
        (SpeciesSpec("Ox", 1e-5, 1.0), SpeciesSpec("Red", 1e-5), SpeciesSpec("P", 1e-5)),
        (ElectronTransfer("Ox", "Red", 0.0, k0_cm_s=1e-2),),
        (ChemicalStep("dimerization", ("Red",), ("P",), 1e3),),
        **kw,
    )


def test_builder_with_an_emptied_dimerization_reactant_renders_and_says_why():
    """describe() indexed the reactant of a dimerization step before validation,
    so a draft with that cell empty crashed the page. It now reads '2 ?', names the
    problem, and keeps the tabs."""
    from dataclasses import replace

    spec = _dimer_spec()
    draft = replace(spec, chemistry=(replace(spec.chemistry[0], reactants=()),))
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox[0].set_value("Custom (builder)").run()
    at.file_uploader(key="mech_upload").set_value(
        [("draft.yaml", mechanism_to_yaml(draft).encode(), "application/x-yaml")]
    ).run()
    assert not at.exception
    assert any("C1: name the reactant" in w.value for w in at.warning)
    assert any(t.value.startswith("C1: 2 ? → P") for t in at.text)
    assert [t.label for t in at.tabs] == ["Simulate", "Series", "Fit data", "Manual", "About"]


def test_builder_warns_softly_about_ph_outside_pka_and_an_empty_h():
    """The transfers table has pKa Ox / pKa Red after H⁺; at a pH outside the range,
    and with an H⁺ cell left empty in a pH-dependent mechanism, the builder warns, and the
    mechanism still runs (never blocked)."""
    from echemlab.tables import spec_to_tables

    spec = MechanismSpec(
        "pcet", (SpeciesSpec("R", 6e-6, 1.0), SpeciesSpec("O", 6e-6)),
        (ElectronTransfer("O", "R", 0.3, n=2, protons=2, pKa_red=9.0),), pH=10.0,
    )  # fmt: skip
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox[0].set_value("Custom (builder)").run()
    at.file_uploader(key="mech_upload").set_value(
        [("pcet.yaml", mechanism_to_yaml(spec).encode(), "application/x-yaml")]
    ).run()
    assert not at.exception
    editor = next(e for e in at.get("data_editor") if "kinetics" in e.value.columns)
    cols = list(editor.value.columns)
    assert cols[cols.index("H⁺") + 1 : cols.index("H⁺") + 3] == ["pKa Ox", "pKa Red"]
    # the file carries pKa Red 9, so pH 10 warns at once; no H⁺ warning yet
    assert any("pH 10 is above pKa Red" in w.value for w in at.warning)
    assert not [w for w in at.warning if "H⁺ empty" in w.value]
    # the tables the editors restart from (AppTest cannot type into a data_editor)
    sp, et, ch = spec_to_tables(spec)
    et["H⁺"] = et["H⁺"].astype(float)
    et.loc[0, "H⁺"] = math.nan
    et.loc[0, "pKa Red"] = 9.0
    v = at.session_state["tpl_version"] + 1
    at.session_state["tpl_version"] = v
    at.session_state["tables_base"] = {"v": v, "tables": (sp, et, ch), "pH": (True, 10.0, 0.0)}
    at.run()
    soft = next(w.value for w in at.warning if "H⁺ empty" in w.value)
    assert "H⁺ empty in ET1 is taken as 0: no pH dependence" in soft
    assert "ET1: linear pH dependence assumed outside pKa (pKa Red 9): pH 10 is above" in soft
    assert any("Mechanism complete" in s.value for s in at.success)


def test_builder_names_an_empty_marcus_lambda_as_missing():
    """A file whose transfer is Marcus–Hush–Chidsey with λ still NaN loads as
    Marcus (the kinetics column says so) and the checklist asks for λ; in 1.0 an empty λ
    in the table silently ran Butler–Volmer."""
    from dataclasses import replace

    spec = _dimer_spec()
    mhc = replace(spec, transfers=(replace(spec.transfers[0], lambda_eV=float("nan")),))
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox[0].set_value("Custom (builder)").run()
    at.file_uploader(key="mech_upload").set_value(
        [("mhc.yaml", mechanism_to_yaml(mhc).encode(), "application/x-yaml")]
    ).run()
    assert not at.exception
    editor = next(e for e in at.get("data_editor") if "kinetics" in e.value.columns)
    assert list(editor.value["kinetics"]) == ["Marcus–Hush–Chidsey"]
    warning = next(w.value for w in at.warning if "Still to fill in" in w.value)
    assert "ET1 · λ (eV) · required for Marcus–Hush–Chidsey" in warning
    assert not any("Mechanism complete" in s.value for s in at.success)


@pytest.mark.slow
def test_builder_keeps_the_ru_of_a_loaded_mechanism(monkeypatch):
    """A mechanism file with R_u loaded into the builder used to run without it.
    The file's R_u now fills the sidebar field, the run and its manifest use it, and the
    builder's own save writes it back; a later file without R_u sets the field to 0."""
    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox[0].set_value("Custom (builder)").run()
    at.file_uploader(key="mech_upload").set_value(
        [("ru.yaml", mechanism_to_yaml(_dimer_spec(Ru_ohm=150.0)).encode(), "application/x-yaml")]
    ).run()
    assert not at.exception and not at.error and not at.warning
    assert at.sidebar.number_input(key="sol_Ru").value == 150.0
    assert any("Sidebar R_u set to 150 Ω from ru.yaml" in i.value for i in at.info)
    assert any("Mechanism complete" in s.value for s in at.success)
    # the dimer runs natively under Automatic, so behind R_u at C_dl = 0 it waits
    # for its Simulate button, as any native model there
    at.button(key="sim_request_solution").click().run()
    assert not at.exception
    assert any("Ohmic drop, R_u = 150 Ω" in c.value for c in at.caption)
    assert "Ru_ohm: 150.0" in downloads["Save mechanism (.yaml)"]
    params = json.loads(downloads["Manifest (JSON)"])["parameters"]
    assert params["mechanismspec"]["Ru_ohm"] == 150.0
    at.file_uploader(key="mech_upload").set_value(
        [("plain.yaml", mechanism_to_yaml(_dimer_spec()).encode(), "application/x-yaml")]
    ).run()
    assert not at.exception
    assert at.sidebar.number_input(key="sol_Ru").value == 0.0
    assert any("set to 0 Ω from plain.yaml: the file names no R_u" in i.value for i in at.info)
    assert "Ru_ohm" not in downloads["Save mechanism (.yaml)"]


@pytest.mark.slow
def test_builder_ru_survives_a_trip_to_another_model_kind():
    """Streamlit drops a widget's state on a run that does not draw it,
    so Custom → Surface → Custom ran the builder's mechanism at R_u 0 while the loaded file
    said otherwise. The field now comes back with its value."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox[0].set_value("Custom (builder)").run()
    at.sidebar.number_input(key="sol_Ru").set_value(75.0).run()
    at.segmented_control(key="model_kind").set_value("Surface-confined").run()
    assert not at.exception
    at.segmented_control(key="model_kind").set_value("Solution").run()
    assert not at.exception
    assert at.sidebar.number_input(key="sol_Ru").value == 75.0


@pytest.mark.slow
def test_a_file_with_an_unusable_ru_is_refused_and_the_same_file_reloads():
    """`Ru_ohm: null` (the loader does not validate) crashed the upload
    with a TypeError; it is now the loader's error and nothing changes. A file removed and
    uploaded again (same file id) loads again instead of being skipped."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox[0].set_value("Custom (builder)").run()
    bad = mechanism_to_yaml(_dimer_spec(Ru_ohm=10.0)).replace("Ru_ohm: 10.0", "Ru_ohm: null")
    up = at.file_uploader(key="mech_upload")
    up.set_value([("bad.yaml", bad.encode(), "application/x-yaml")]).run()
    assert not at.exception
    assert any("bad.yaml: Ru_ohm must be a number" in e.value for e in at.error)
    assert at.sidebar.number_input(key="sol_Ru").value == 0.0
    huge = bad.replace("Ru_ohm: null", "Ru_ohm: " + "9" * 400)  # OverflowError
    at.file_uploader(key="mech_upload").set_value([("huge.yaml", huge.encode(), "text/yaml")])
    at.run()
    assert not at.exception
    assert any("huge.yaml: Ru_ohm must be finite" in e.value for e in at.error)
    assert at.sidebar.number_input(key="sol_Ru").value == 0.0
    good = [("ru.yaml", mechanism_to_yaml(_dimer_spec(Ru_ohm=20.0)).encode(), "text/yaml")]
    at.file_uploader(key="mech_upload").set_value(good).run()
    assert at.sidebar.number_input(key="sol_Ru").value == 20.0
    at.sidebar.number_input(key="sol_Ru").set_value(5.0).run()
    at.file_uploader(key="mech_upload").set_value([]).run()
    # AppTest gives each upload a new file id, so the skip itself cannot be replayed here;
    # what makes a same-id upload load again is the marker cleared on removal.
    assert "mech_loaded" not in at.session_state
    at.file_uploader(key="mech_upload").set_value(good).run()
    assert at.sidebar.number_input(key="sol_Ru").value == 20.0


@pytest.mark.slow
def test_solution_ohmic_drop_simulates_without_closed_forms():
    """R_u > 0 in solution: the run iterates, no Randles–Ševčík metric is claimed, the
    caption says how R_u was solved (in the native boundary, one run); CA behind R_u runs,
    not a traceback. Native behind R_u at C_dl = 0 waits for the button, so the test
    presses it. A CA behind R_u was once refused ("CV and LSV"); the native core runs it."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.number_input(key="sol_Ru").set_value(500.0).run()
    at.button(key="sim_request_solution").click().run()
    assert not at.exception and not at.error
    assert not at.metric
    assert any("Ohmic drop, R_u = 500 Ω" in c.value for c in at.caption)
    at.sidebar.selectbox[2].set_value("CA").run()
    at.button(key="sim_request_solution").click().run()
    assert not at.exception and not at.error


def capture_downloads(monkeypatch) -> dict:
    """{label: text, or bytes for a binary figure} of every download button the app draws
    (AppTest keeps no contents)."""
    from streamlit.delta_generator import DeltaGenerator

    seen = {}
    original = DeltaGenerator.download_button

    def record(self, label, data, *args, **kwargs):
        try:  # text exports as str; a PNG or PDF figure stays bytes
            seen[label] = data.decode() if isinstance(data, bytes) else data
        except UnicodeDecodeError:
            seen[label] = data
        return original(self, label, data, *args, **kwargs)

    monkeypatch.setattr(DeltaGenerator, "download_button", record)
    monkeypatch.setattr(st, "download_button", lambda *a, **k: record(st._main, *a, **k))
    return seen


def _si(text: str) -> float:
    """'15.89 µA' or '0.1234 V' as a float in base units (app_parts.display.fmt_si)."""
    number, unit = text.split()[:2]
    prefixes = {"p": 1e-12, "n": 1e-9, "µ": 1e-6, "m": 1e-3}
    return float(number) * (prefixes[unit[0]] if len(unit) > 1 and unit[0] in prefixes else 1.0)


def metric_values(at) -> dict[str, tuple[float, float]]:
    """Sanity-check metrics as {label: (closed form, simulated)} in base units."""
    return {
        m.label: (_si(m.value), _si(m.delta.removeprefix("simulated ").split(" (")[0]))
        for m in at.metric
    }


# ------------------------------------------------------------------ surface mode
def surface_app() -> AppTest:
    """App switched to the surface-confined model."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.segmented_control(key="model_kind").set_value("Surface-confined").run()
    return at


def test_surface_mode_simulates_and_matches_closed_forms():
    """Default reversible layer: peak n²F²vAΓ/4RT and charge nFAΓ shown and matched."""
    at = surface_app()
    assert not at.exception and not at.error
    metrics = metric_values(at)
    for name, (ref, sim) in metrics.items():
        assert sim == pytest.approx(ref, rel=2e-3), name
    assert any(name.startswith("Peak current") for name in metrics)
    # the surface papers at the page's foot; no Soft Potato notice: it computed nothing
    notices = " ".join(i.value for i in at.info)
    assert "Soft Potato" not in notices and "10.1016/S0022-0728(79)80075-3" in notices
    assert any("reversible layer" in m.value for m in at.markdown)


@pytest.mark.parametrize(
    "regime, shown, hidden",
    [
        ("Langmuir layer", ["Γ_T (mol/cm²)", "couple 1 E⁰′ (V)"], ["σ(E⁰′) (V)", "λ·θ_T"]),
        ("Frumkin interactions (one couple)", ["β·θ_T", "λ·θ_T"], ["σ(E⁰′) (V)"]),
        ("Gaussian E⁰′ dispersion", ["σ(E⁰′) (V)"], ["λ·θ_T", "τ = d²/D_ct (s)"]),
        ("Finite film (Aoki)", ["τ = d²/D_ct (s)"], ["σ(E⁰′) (V)", "β·θ_T"]),
    ],
)
def test_surface_form_shows_only_the_regime_fields(regime, shown, hidden):
    """Each regime asks for exactly its param_keys(); every one simulates without error."""
    at = surface_app()
    at.sidebar.selectbox(key="s_regime").set_value(regime).run()
    labels = [n.label for n in at.sidebar.number_input]
    assert all(s in labels for s in shown) and not any(h in labels for h in hidden)
    assert not at.exception and not at.error


def test_surface_kinetic_chain_shows_kinetic_fields():
    """Butler–Volmer adds k_s and α for every couple of a two-couple chain."""
    at = surface_app()
    at.sidebar.number_input(key="s_ncouples").set_value(2).run()
    at.sidebar.radio(key="s_kinetics").set_value("butler_volmer").run()
    labels = [n.label for n in at.sidebar.number_input]
    for j in (1, 2):
        assert f"couple {j} k_s (s⁻¹)" in labels and f"couple {j} α" in labels
    assert not at.exception and not at.error


def test_surface_marcus_kinetics_shows_lambda_and_simulates():
    """Marcus replaces α by λ for every couple, simulates, and the card names the paper;
    with Frumkin interactions validate()'s refusal is shown instead."""
    at = surface_app()
    at.sidebar.number_input(key="s_ncouples").set_value(2).run()
    at.sidebar.radio(key="s_kinetics").set_value("marcus").run()
    labels = [n.label for n in at.sidebar.number_input]
    for j in (1, 2):
        assert f"couple {j} λ, reorganisation energy (eV)" in labels
        assert f"couple {j} α" not in labels
    assert not at.exception and not at.error
    assert any("Marcus–Hush–Chidsey" in m.value for m in at.markdown)
    assert "10.1021/ac00091a027" in " ".join(i.value for i in at.info)
    metrics = metric_values(at)
    assert metrics and all(sim == pytest.approx(ref, rel=2e-3) for ref, sim in metrics.values())

    at.sidebar.selectbox(key="s_regime").set_value("Frumkin interactions (one couple)").run()
    assert not at.exception
    assert any("not combined with Frumkin" in e.value for e in at.error)


def test_surface_ohmic_drop_simulates_with_its_caption():
    """R_u > 0: no peak closed form is claimed, the charge check stays, λ is shown."""
    at = surface_app()
    at.sidebar.number_input(key="s_Ru").set_value(500.0).run()
    assert not at.exception and not at.error
    labels = [m.label for m in at.metric]
    assert labels and all(lab.startswith("Complete conversion") for lab in labels)
    assert any("Ohmic drop: λ" in c.value for c in at.caption)
    assert any("R_u = 500 Ω" in m.value for m in at.markdown)
    # the finite film takes R_u too, with λ flagged as its thin-film limit
    at.sidebar.selectbox(key="s_regime").set_value("Finite film (Aoki)").run()
    assert not at.exception and not at.error
    assert "s_Ru" in [n.key for n in at.sidebar.number_input]
    at.sidebar.number_input(key="s_Ru").set_value(500.0).run()
    assert not at.exception and not at.error
    assert any("thin-film limit" in c.value for c in at.caption)
    assert any("finite film" in m.value and "R_u = 500 Ω" in m.value for m in at.markdown)


def test_per_file_cdl_labels_read_as_capacitance():
    """The label "Cdl_uF[2: run.csv]" rendered as a malformed "couple ..." label."""
    from app_parts.common import label

    assert label("Cdl_uF[2: run.csv]", surface_model=True) == "C_dl of 2: run.csv (µF)"


def test_surface_validation_error_is_readable():
    """An unsupported combination is explained by validate()'s own message, no traceback."""
    at = surface_app()
    at.sidebar.selectbox(key="s_regime").set_value("Frumkin interactions (one couple)").run()
    at.sidebar.number_input(key="s_S.lambda").set_value(2.5).run()
    assert not at.exception
    assert any("phase transition" in e.value for e in at.error)


def surface_cv_bytes(rate: float, seed: int) -> bytes:
    """A reversible-layer CV (Γ = 2e-10 mol/cm², E0' = 0.15 V) + 2 µF + 0.3 % noise, µA."""
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.15),), Gamma_mol_cm2=2e-10)
    wave = Waveform("CV", E_start=-0.2, E_vertex=0.9, scan_rate_V_s=rate)
    sim = surface.simulate(truth, 7.07e-6, wave, points_per_volt=300)
    i = sim.current + 2e-6 * np.gradient(sim.potential, sim.time)
    i += 0.003 * np.abs(i).max() * np.random.default_rng(seed).standard_normal(i.size)
    rows = "\n".join(f"{e:.6f}, {c * 1e6:.8g}" for e, c in zip(sim.potential, i))
    return f"Scan Rate (V/s) = {rate}\n\nPotential/V, Current/µA\n{rows}\n".encode()


@pytest.mark.slow
def test_surface_global_fit_from_uploaded_series():
    """Two scan rates uploaded, fitted together: Γ and E0' recovered, record complete."""
    at = surface_app()
    at.file_uploader[0].set_value(
        [(f"layer_{v:g}Vs.txt", surface_cv_bytes(v, k), "text/plain")
         for k, v in enumerate((0.05, 0.5))]
    ).run()  # fmt: skip
    assert not at.exception and not at.error
    fit_button = next(b for b in at.button if b.label == "Fit")
    fit_button.click().run()
    assert not at.exception and not at.error

    out, chem, *_ = at.session_state["last_fit"]
    assert isinstance(chem, SurfaceModel)
    assert out.values["S.Gamma"] == pytest.approx(2e-10, rel=0.02)
    assert out.values["ET1.E0"] == pytest.approx(0.15, abs=2e-3)
    assert all(sf.cdl_uF == pytest.approx(2.0, rel=0.1) for sf in out.sweeps)
    assert any("Correlation" in m.value for m in at.markdown)
    assert any("Assumes" in m.value for m in at.markdown)
    shared = at.table[0].value
    assert "Γ_T (mol/cm²)" in shared["parameter"].tolist()

    downloads = {b.label: b for b in at.get("download_button")}
    assert "Fit manifest (JSON)" in downloads and "Export config (fit.yaml)" in downloads

    # Changing an input hides the old result instead of showing it under new inputs.
    at.sidebar.number_input(key="s_disc_radius").set_value(1.0).run()
    assert any("Inputs changed since the last fit" in i.value for i in at.info)
    assert not any("Correlation" in m.value for m in at.markdown)


@pytest.mark.slow
def test_fit_search_ranges_narrow_the_fit_and_are_recorded(monkeypatch):
    """A range that excludes the start blocks Fit; one that excludes the truth stops the fit
    at its edge. The manifest records the ranges the fit ran with, fit.yaml the form's."""
    downloads = capture_downloads(monkeypatch)
    at = surface_app()
    at.file_uploader[0].set_value(
        [(f"layer_{v:g}Vs.txt", surface_cv_bytes(v, k), "text/plain")
         for k, v in enumerate((0.05, 0.5))]
    ).run()  # fmt: skip
    assert not at.exception and not at.error
    assert {"lim_lo_S.Gamma", "lim_hi_ET1.E0"} <= {n.key for n in at.number_input}
    assert at.number_input(key="lim_lo_ET1.E0").value == -3.0  # untouched: the table's end
    start = at.number_input(key="s_ET1.E0").value
    # a window above the start cannot hold the starting value
    at.number_input(key="lim_lo_ET1.E0").set_value(start + 0.02).run()
    assert any("starting value of 'ET1.E0'" in e.value for e in at.error)
    assert next(b for b in at.button if b.label == "Fit").disabled
    buttons = {d.label: d for d in at.get("download_button")}
    assert buttons["Export config (fit.yaml)"].disabled

    # a range wider than the model's table is refused, not clamped or passed on
    at.number_input(key="lim_lo_ET1.E0").set_value(-5.0).run()
    assert any("inside the model's range [-3, 3]" in e.value for e in at.error)
    assert next(b for b in at.button if b.label == "Fit").disabled

    # a window holding the start but not the truth (0.15 V)
    hi = start + 0.02
    assert hi < 0.14
    at.number_input(key="lim_lo_ET1.E0").set_value(start - 0.10).run()
    at.number_input(key="lim_hi_ET1.E0").set_value(hi).run()
    assert not at.exception and not at.error
    next(b for b in at.button if b.label == "Fit").click().run()
    assert not at.exception and not at.error
    out = at.session_state["last_fit"][0]
    assert start - 0.10 <= out.values["ET1.E0"] <= hi + 1e-9
    assert out.values["ET1.E0"] == pytest.approx(hi, abs=2e-3)  # pushed to its edge
    ran = [start - 0.10, hi]
    assert json.loads(downloads["Fit manifest (JSON)"])["fit"]["bounds"] == {"ET1.E0": ran}
    assert yaml.safe_load(downloads["Export config (fit.yaml)"])["bounds"] == {"ET1.E0": ran}
    # a surface model takes no numerics: not checked, and why
    check = json.loads(downloads["Fit manifest (JSON)"])["numerics"]["convergence"]
    assert check["checked"] is False and "surface.simulate" in check["reason"]

    assert not any("Search ranges changed" in i.value for i in at.info)

    # Editing the form after the fit: fit.yaml follows the form, the manifest the fit, and
    # a note under the form names the ranges the shown result ran with.
    at.number_input(key="lim_hi_ET1.E0").set_value(hi + 0.05).run()
    assert not at.exception and not at.error
    note = next(i.value for i in at.info if "Search ranges changed" in i.value)
    assert f"[{start - 0.10:.4g}, {hi:.4g}]" in note
    assert json.loads(downloads["Fit manifest (JSON)"])["fit"]["bounds"] == {"ET1.E0": ran}
    edited = yaml.safe_load(downloads["Export config (fit.yaml)"])["bounds"]["ET1.E0"]
    assert edited == pytest.approx([start - 0.10, hi + 0.05])
    # back to the ranges the fit ran with: the note goes
    at.number_input(key="lim_hi_ET1.E0").set_value(hi).run()
    assert not any("Search ranges changed" in i.value for i in at.info)


@pytest.mark.slow
def test_untouched_search_range_still_checks_the_start():
    """A start outside the model's table is refused even with every range left at its
    default; the fitter would otherwise clamp it while fit.yaml records the typed value."""
    series = Path(__file__).resolve().parents[1] / "examples" / "synthetic_scan_rate_series"
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.radio(key="sol_kinetics").set_value("butler_volmer").run()
    name = "ferro_200mVs.txt"
    at.file_uploader[0].set_value([(name, (series / name).read_bytes(), "text/plain")]).run()
    pick = next(m for m in at.multiselect if m.label == "Parameters to fit")
    pick.set_value(["k0_cm_s"]).run()
    assert not at.error
    next(n for n in at.sidebar.number_input if n.label == "k⁰ (cm/s)").set_value(100.0).run()
    assert at.number_input(key="lim_hi_k0_cm_s").value == 10.0  # untouched: the table's end
    assert any("starting value of 'k0_cm_s'" in e.value for e in at.error)
    assert next(b for b in at.button if b.label == "Fit").disabled
    yaml_button = {d.label: d for d in at.get("download_button")}["Export config (fit.yaml)"]
    assert yaml_button.disabled


@pytest.mark.slow
def test_peak_diagnostics_panel_and_parameter_export():
    """Fit data: the peak panel reads the uploaded layer CVs (E_p at E0', width ≈ 45 mV, small
    ΔE_p), adds the fit's curves after a fit, and the fitted parameters export as CSV."""
    from app_parts.fit_cv import parameters_table
    from app_parts.peaks_panel import slopes_table

    at = surface_app()
    rates = (0.05, 0.2, 0.5)
    at.file_uploader[0].set_value(
        [(f"layer_{v:g}Vs.txt", surface_cv_bytes(v, k), "text/plain")
         for k, v in enumerate(rates)]
    ).run()  # fmt: skip
    assert not at.exception and not at.error

    def peak_table():
        return next(d.value for d in at.dataframe if "Ep fwd (V)" in d.value.columns)

    t = peak_table()
    data = t[t["source"] == "data"]
    assert len(data) == len(rates) and (data["status"] == "ok").all()
    assert data["Ep fwd (V)"].to_numpy() == pytest.approx([0.15] * 3, abs=5e-3)
    ref_mV = peaks.reference()["layer"]["Ep_half_V"] * 1e3
    assert data["Ep − Ep/2 fwd (mV)"].to_numpy() == pytest.approx([ref_mV] * 3, abs=4.0)
    assert (data["ΔEp (mV)"] < 10).all()
    # reverse-sweep descriptors are shown too
    assert {"Ep − Ep/2 rev (mV)", "tail rev", "Q rev (µC)"} <= set(t.columns)
    assert data["Q rev (µC)"].lt(0).all() and data["Q fwd (µC)"].gt(0).all()
    # ideal references follow n and T: the layer row is the same, the width of a hot
    # diffusion reference differs only through T (checked in test_peaks), and the table
    # builds at any temperature
    trends = slopes_table([], 1, 323.15)
    assert set(trends["source"]) == {"ideal layer", "ideal diffusion"}
    labels = {b.label for b in at.get("download_button")}
    assert {"Peak diagnostics (CSV)", "Scan-rate trends (CSV)"} <= labels

    # another baseline keeps the panel working
    at.selectbox(key="pk_base_f").set_value("imodpoly").run()
    assert not at.exception and not at.error

    next(b for b in at.button if b.label == "Fit").click().run()
    assert not at.exception and not at.error
    t = peak_table()
    assert (t["source"] == "fit").sum() == len(rates)
    assert "Fitted parameters (CSV)" in {b.label for b in at.get("download_button")}
    out = at.session_state["last_fit"][0]
    params = parameters_table(out, True)
    assert "S.Gamma" in params.loc[params["table"] == "shared", "key"].tolist()
    assert (params["table"] == "per_file").sum() == len(rates)
    # the CSV says what ±1σ is, on every row
    assert params["err_meaning"].str.startswith("lower bound").all()


@pytest.mark.slow
def test_solution_fit_results_render():
    """Regression: a local `label` string shadowed label() and crashed the results panel."""
    series = Path(__file__).resolve().parents[1] / "examples" / "synthetic_scan_rate_series"
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    # k⁰ is a default fit parameter
    at.sidebar.radio(key="sol_kinetics").set_value("butler_volmer").run()
    name = "ferro_200mVs.txt"
    at.file_uploader[0].set_value([(name, (series / name).read_bytes(), "text/plain")]).run()
    next(n for n in at.number_input if n.label == "Max. iterations").set_value(10).run()
    next(b for b in at.button if b.label == "Fit").click().run()
    assert not at.exception and not at.error
    assert "k⁰ (cm/s)" in at.table[0].value["parameter"].tolist()


SQUARE = "1e⁻/1H⁺ square scheme (Laviron 1980)"


def test_surface_square_reversible_matches_E_r_and_the_peak():
    """Square regime: pKa fields and pH input; E_r, peak and charge checks all match."""
    at = surface_app()
    at.sidebar.selectbox(key="s_regime").set_value(SQUARE).run()
    labels = [n.label for n in at.sidebar.number_input]
    assert {"pKa of HOx", "pKa of HRed", "pH (at the surface)"} <= set(labels)
    assert "couple 1 k_s (s⁻¹)" not in labels and "Couples in the chain" not in labels
    at.sidebar.number_input(key="s_pH").set_value(6.0).run()
    assert not at.exception and not at.error
    metrics = metric_values(at)
    assert any(name.startswith("Peak potential") for name in metrics)
    for name, (ref, sim) in metrics.items():
        tol = {"abs": 2e-3} if name.startswith("Peak potential") else {"rel": 2e-3}
        assert sim == pytest.approx(ref, **tol), name
    assert any("square scheme, reversible" in m.value for m in at.markdown)
    assert "10.1016/S0022-0728(80)80106-9" in " ".join(i.value for i in at.info)


def test_surface_square_kinetic_shows_rate_fields_and_ks_app():
    """Butler–Volmer square: k_s, α of both couples and both k_H; k_s,app caption."""
    at = surface_app()
    at.sidebar.selectbox(key="s_regime").set_value(SQUARE).run()
    at.sidebar.radio(key="s_kinetics").set_value("butler_volmer").run()
    labels = [n.label for n in at.sidebar.number_input]
    for name in ("couple 1 k_s (s⁻¹)", "k_s of HOx/HRed (s⁻¹)", "α of HOx/HRed",
                 "k_H, Ox + H⁺ → HOx (M⁻¹ s⁻¹)", "k_H, Red + H⁺ → HRed (M⁻¹ s⁻¹)"):  # fmt: skip
        assert name in labels
    assert not at.exception and not at.error
    assert any("k_s,app" in c.value for c in at.caption)


@pytest.mark.slow
def test_series_tab_runs_scan_rate_series_in_both_model_kinds():
    """Series tab: default scan-rate series in solution (slope 0.5, Randles–Ševčík
    deviation shown) and on the surface (slope 1); no exception, no error banner."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.button(key="series_run").click().run()
    assert not at.exception and not at.error
    plot = at.selectbox(key="series_plot_W.scan_rate")
    plot.set_value("log|i_p| vs log v (slope 0.5 or 1)").run()
    assert any("slope 0.5," in c.value for c in at.caption)
    assert any(c.value.startswith("Closed form: largest deviation") for c in at.caption)
    at.segmented_control(key="model_kind").set_value("Surface-confined").run()
    assert any("inputs changed" in w.value for w in at.warning)  # old result, new model
    # what is shown and exported is the earlier run, with the inputs of that run
    run_model = at.session_state["series"][3]
    assert isinstance(run_model, Chemistry)
    from app_parts.series_tab import series_manifest

    man = series_manifest(*at.session_state["series"][3:6], at.session_state["series"][1])
    assert man["kind"] == "series" and "chemistry" in man["parameters"]
    assert man["series"]["values"] == at.session_state["series"][1].table["value"].tolist()
    at.button(key="series_run").click().run()
    assert not at.exception and not at.error
    at.selectbox(key="series_plot_W.scan_rate").set_value(
        "log|i_p| vs log v (slope 0.5 or 1)"
    ).run()
    assert any("slope 1," in c.value for c in at.caption)


def test_series_parameter_list_says_what_each_parameter_is():
    """Every key of every model kind gets 'meaning — symbol', and mechanism steps name
    their reaction and the order-dependent unit."""
    from app_parts.series_tab import series_option
    from echemlab import series as series_mod
    from echemlab.mechanism import TEMPLATES
    from echemlab.surface import SurfaceSquare

    models = [
        Chemistry(kinetics="butler_volmer", mechanism="EC"),
        SurfaceModel(couples=(SurfaceCouple(ks_s=10, lambda_eV=0.8),)),
        SurfaceModel(couples=(SurfaceCouple(ks_s=10),), beta=0.1),
        SurfaceModel(tau_film_s=1.0),
        SurfaceModel(square=SurfaceSquare()),
        *(make() for make in TEMPLATES.values()),
    ]
    for m in models:
        for key in series_mod.variable_keys(m):
            meaning, _, symbol = series_option(key, m).partition(" — ")
            assert meaning and symbol and meaning != symbol, key
    assert series_option("P.k0_cm_s", models[0]).startswith("Standard heterogeneous rate")
    square = TEMPLATES["Square scheme (1e⁻/1H⁺)"]()
    option = series_option("C1.k", square)
    assert "(Ox ⇌ HOx)" in option and option.endswith("(M⁻¹ s⁻¹)")
    assert series_option("pH", models[4]).startswith("Surface pH")


@pytest.mark.slow
def test_delta_ep_estimates_in_series_and_on_uploaded_files():
    """Series tab: k⁰ from ΔE_p of a Butler–Volmer series comes back with its ratio to the
    model value. Fit data: the quick estimate on the example files gives k⁰ ≈ 3e-3 cm/s."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.radio(key="sol_kinetics").set_value("butler_volmer").run()
    at.button(key="series_run").click().run()
    assert not at.exception and not at.error
    ratio = next(s.value for s in at.success if "model value" in s.value)
    assert 0.97 < float(ratio.rsplit("ratio ", 1)[1]) < 1.03

    folder = Path(__file__).resolve().parents[1] / "examples" / "synthetic_scan_rate_series"
    files = sorted(folder.glob("ferro_*mVs.txt"))
    at.file_uploader[0].set_value(
        [(f.name, f.read_bytes(), "text/plain") for f in files]
    ).run()  # fmt: skip
    at.button(key="deltaep_run").click().run()
    assert not at.exception and not at.error
    # the series' own message (with "model value") stays on the page: take the files' one
    text = next(s.value for s in at.success if "model value" not in s.value)
    assert float(text.split()[2]) == pytest.approx(3e-3, rel=0.15)
    # the estimate survives an unrelated rerun (it vanished with the button before)
    next(n for n in at.number_input if n.label == "Max. iterations").set_value(20).run()
    assert any("model value" not in s.value and s.value.startswith("k⁰") for s in at.success)


def test_series_over_the_switching_potential():
    """E_λ is offered on a CV, starts just past E⁰′, and its ipa/ipc plot renders; on LSV
    the key is not offered."""
    from app_parts.series_tab import series_option

    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.selectbox(key="series_key").set_value("W.E_vertex").run()
    assert at.number_input(key="sw_from_W.E_vertex").value == pytest.approx(-0.1)
    at.button(key="series_run").click().run()
    assert not at.exception and not at.error
    at.selectbox(key="series_plot_W.E_vertex").set_value("ipa/ipc vs E_λ").run()
    assert not at.exception and not at.error
    assert series_option("W.E_vertex", Chemistry()).endswith("— E_λ (V)")
    at.sidebar.selectbox[2].set_value("LSV").run()
    assert "W.E_vertex" not in at.selectbox(key="series_key").options


@pytest.mark.slow
def test_series_tab_runs_a_ca_series_against_cottrell():
    """CA in the sidebar: the Series tab offers E_step first (from the foot of the wave to
    the plateau), runs it, says the Cottrell deviation, draws I vs t^-½; on a disc the
    caption names Shoup & Szabo's rim."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    next(s for s in at.sidebar.selectbox if s.label == "Technique").set_value("CA").run()
    assert at.selectbox(key="series_key").value == "W.E_step"
    assert "W.scan_rate" not in at.selectbox(key="series_key").options
    assert at.number_input(key="sw_from_W.E_step").value == pytest.approx(0.1)
    assert at.number_input(key="sw_to_W.E_step").value == pytest.approx(-0.3)
    at.button(key="series_run").click().run()
    assert not at.exception and not at.error
    assert any(c.value.startswith("Cottrell, nFAc√(D/π): largest deviation") for c in at.caption)
    at.selectbox(key="series_plot_CA_W.E_step").set_value(
        "I vs t^-½ (Cottrell: line through zero)"
    ).run()
    assert not at.exception and not at.error
    at.sidebar.number_input(key="disc_radius").set_value(0.1).run()
    at.button(key="series_run").click().run()
    assert not at.exception and not at.error
    assert any("Shoup & Szabo 1982, eq. 8" in c.value for c in at.caption)


def test_ca_series_manifest_records_the_line_and_round_trips():
    """The manifest of a CA series carries the reading, the Cottrell slopes, the largest
    deviation and the disc's line, and survives JSON both ways (NaN written as null)."""
    from app_parts.series_tab import series_manifest
    from echemlab import engine
    from echemlab import series as series_mod
    from echemlab.params import Electrode

    wave = Waveform(technique="CA", E_step=-0.5, duration_s=1.0)
    el = Electrode.disc(0.5)
    res = series_mod.run(Chemistry(), el, wave, "P.c_ox_mM", [0.5, 1.0], engine.run)
    man = series_manifest(Chemistry(), el, wave, res)
    text = json.dumps(man, ensure_ascii=False, allow_nan=False, default=float)
    back = json.loads(text)
    assert back == json.loads(json.dumps(man, ensure_ascii=False, default=float))
    line = back["series"]["ca_line"]
    assert back["series"]["values"] == [0.5, 1.0] and "peaks" not in back["series"]
    assert line["slope_A_s05"] == pytest.approx(res.table["slope_A_s05"].tolist())
    assert line["largest_deviation"] == pytest.approx(res.table["deviation"].abs().max())
    assert line["disc"]["radius_mm"] == 0.5 and "Shoup" in line["disc"]["source"]
    bv = Chemistry(kinetics="butler_volmer")
    res = series_mod.run(bv, Electrode(), wave, "P.c_ox_mM", [1.0], engine.run)
    line = json.loads(json.dumps(series_manifest(bv, Electrode(), wave, res), default=float))
    assert line["series"]["ca_line"]["deviation"] == [None]
    assert line["series"]["ca_line"]["largest_deviation"] is None
    assert "disc" not in line["series"]["ca_line"]


def test_ca_disc_estimates_are_flagged_and_a_zero_reference_says_so(monkeypatch):
    """An unequal-D partial step's disc line is flagged a scale in
    the manifest and the caption; a step to the rest potential (Cottrell slope 0) says
    the deviation is undefined instead of 'no closed form' or 'nan%'."""
    from app_parts import series_tab
    from echemlab import engine
    from echemlab import series as series_mod
    from echemlab.params import Electrode

    seen = []
    monkeypatch.setattr(series_tab.st, "caption", lambda text, *a, **k: seen.append(text))
    wave = Waveform(technique="CA", E_step=-0.5, duration_s=0.5)
    el = Electrode.disc(0.5)
    chem = Chemistry(D_red_cm2_s=3e-6)
    res = series_mod.run(chem, el, wave, series_mod.STEP, [0.0, -0.5], engine.run)
    man = series_tab.series_manifest(chem, el, wave, res)
    assert man["series"]["ca_line"]["disc"]["exact"] == [False, True]
    series_tab.ca_captions(chem, el, wave, res)
    assert any("read those rows as the scale" in c for c in seen)
    seen.clear()
    eq = Chemistry(c_red_mM=1.0)  # E_eq = E⁰′: a step there drives nothing
    res = series_mod.run(eq, el, wave, series_mod.STEP, [0.0], engine.run)
    assert res.table["cottrell_slope_A_s05"].iloc[0] == 0
    series_tab.ca_captions(eq, el, wave, res)
    assert any("deviation is undefined" in c for c in seen)
    # the closed form named in the manifest carries the bulk composition
    text = series_tab.series_manifest(eq, el, wave, res)["series"]["ca_line"]["closed_form"]
    assert "(C_O* − θC_R*)/(1+ξθ)" in text
    assert not any("No closed form" in c or "nan" in c for c in seen)


def test_electrode_is_given_by_its_disc_radius():
    """The planar electrode defaults to a disc radius in mm; other shapes take an area."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    assert not at.exception
    at.sidebar.number_input(key="disc_radius").set_value(0.5).run()
    assert any("Area πr² = 0.7854 mm²" in c.value for c in at.sidebar.caption)
    next(r for r in at.sidebar.radio if r.label == "Shape").set_value("Other shape (area)").run()
    assert not at.exception
    assert at.sidebar.number_input(key="area").value == pytest.approx(7.07)
    assert not any("πr²" in c.value for c in at.sidebar.caption)


def test_numerics_preset_and_convergence_check(monkeypatch):
    """Preset radio in the sidebar; Check convergence says converged at Normal and not at
    Fast. On the native core the default CV's ΔE_p moves 0.041 mV at Fast and 0.0017 mV at
    Normal, so the limit is 0.02 mV here, between the two, to keep exercising both verdicts
    (on the earlier Soft Potato engine no preset case moved by more than 0.08 mV at Fast:
    ±1 V windows, n = 2, 0.01-1 V/s)."""
    monkeypatch.setattr(convergence, "TOL_POTENTIAL_V", 2e-5)
    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    assert at.radio(key="numerics_preset").value == "Normal"

    def block():
        return json.loads(downloads["Manifest (JSON)"])["numerics"]["convergence"]

    # no check yet, said in the manifest
    assert block() == {"checked": False, "reason": convergence.NOT_RUN}
    next(b for b in at.button if b.label == "Check convergence").click().run()
    assert not at.exception
    assert any("Converged" in s.value for s in at.success)
    assert any("resolution check, not an accuracy check" in c.value for c in at.caption)
    got = block()  # the next manifest of these inputs carries the check
    assert got["checked"] is True and got["verdict"] == "converged"
    assert got["refined_numerics"]["rtol"] == 1e-10 and len(got["table"]) == 5
    at.radio(key="numerics_preset").set_value("Fast").run()
    # A check of other inputs is not shown under these ones, nor recorded with them.
    assert not any("Converged" in s.value for s in at.success)
    assert block()["checked"] is False
    next(b for b in at.button if b.label == "Check convergence").click().run()
    assert not at.exception
    assert any("Not converged" in w.value for w in at.warning)
    assert block()["verdict"] == "not converged"


def test_edge_effect_note_on_a_small_disc():
    """A 3 mm disc at 0.1 V/s gets a caption (~2 %); a 0.1 mm disc gets a warning."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    assert any("Edge effect" in c.value for c in at.caption)
    assert not any("Edge effect" in w.value for w in at.warning)
    at.sidebar.number_input(key="disc_radius").set_value(0.05).run()
    assert any("Edge effect" in w.value for w in at.warning)


def test_palmsens_session_upload():
    """A .pssession becomes one curve per scan; a CA in it is left out of a CV fit; the
    scan rate is the method's, and a PalmSens3-like step mismatch shows the data's."""
    import json as _json

    step, real = 0.005, 0.005 * 1.075  # method step, instrument step
    up = np.arange(0, 81) * real
    E = np.concatenate([up, up[-2::-1]])
    t = np.arange(E.size) * step / 0.05  # PSTrace writes nominal times
    i_uA = np.sin(np.linspace(0, 2 * np.pi, E.size))

    def arr(kind, desc, unit, vals):
        return {"ArrayType": kind, "Description": desc, "Unit": {"Type": unit},
                "DataValues": [{"V": float(v)} for v in vals]}  # fmt: skip

    cv = {"Title": "Cyclic Voltammetry", "Method": "TECHNIQUE=5\r\nSCAN_RATE=5.000E-002\r\n",
          "DataSet": {"Values": [arr(0, "time", "PalmSens.Units.Time", t)] + [
              a for k in (1, 2) for a in (arr(1, f"scan{k}", "PalmSens.Units.Volt", E),
                                           arr(2, f"scan{k}", "PalmSens.Units.MicroAmpere",
                                               i_uA))]}}  # fmt: skip
    ca = {
        "Title": "Chronoamperometry",
        "Method": "TECHNIQUE=7\r\n",
        "DataSet": {
            "Values": [
                arr(0, "time", "PalmSens.Units.Time", [0, 1]),
                arr(2, "current", "PalmSens.Units.MicroAmpere", [1, 1]),
            ]
        },
    }
    raw = (_json.dumps({"Measurements": [cv, ca]}) + "﻿").encode("utf-16")
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.file_uploader[0].set_value([("run.pssession", raw, "application/octet-stream")]).run()
    assert not at.exception
    assert any("left out" in c.value and "Chronoamperometry (CA)" in c.value for c in at.caption)
    table = at.get("data_editor")[0].value if at.get("data_editor") else None
    assert table is not None
    assert list(table["file"]) == ["run.pssession › Cyclic Voltammetry · scan 1",
                                   "run.pssession › Cyclic Voltammetry · scan 2"]  # fmt: skip
    assert table["scan rate (V/s)"].iloc[0] == pytest.approx(0.05)
    assert "E vs t says 0.05375" in table["from"].iloc[0]
    # Time column off by default for a session (PSTrace 5.9 writes nominal times).
    t_box = next(s for s in at.selectbox if s.label == "Time column (optional)")
    assert t_box.value == "—"


def test_three_segment_scan_in_app():
    """Sidebar second vertex simulates; a NOVA-style three-segment upload fills E_vertex2."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.checkbox(key="three_seg").check().run()
    assert not at.exception and not at.error
    assert at.number_input(key="Evert2").value == pytest.approx(1.5)  # 2·0.5 − (−0.5)
    at.checkbox(key="three_seg").uncheck().run()
    up = np.linspace(0.0, 0.4, 161)
    E = np.concatenate([up, np.linspace(0.4, -0.2, 241)[1:], np.linspace(-0.2, 0.0, 81)[1:]])
    t = 5.75 + np.arange(E.size) * 0.025
    i = 1e-6 * np.sin(np.linspace(0, 2 * np.pi, E.size))
    text = "Time (s)\tWE(1).Potential (V)\tWE(1).Current (A)\n" + "".join(
        f"{a:.5f}\t{b:.6f}\t{c:.4e}\n".replace(".", ",") for a, b, c in zip(t, E, i)
    )
    at.file_uploader[0].set_value([("nova.csv", text.encode(), "text/csv")]).run()
    assert not at.exception
    table = at.get("data_editor")[0].value
    assert table["E_vertex (V)"].iloc[0] == pytest.approx(0.4, abs=1e-3)
    assert table["E_vertex2 (V)"].iloc[0] == pytest.approx(-0.2, abs=1e-3)
    assert table["scan rate (V/s)"].iloc[0] == pytest.approx(0.1, rel=1e-3)


@pytest.mark.slow
def test_fit_choice_survives_sidebar_edits_and_fixed_values_are_named():
    """Adding R_u in the sidebar keeps the chosen fit parameters; held values are listed."""
    series = Path(__file__).resolve().parents[1] / "examples" / "synthetic_scan_rate_series"
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.radio(key="sol_kinetics").set_value("butler_volmer").run()
    name = "ferro_200mVs.txt"
    at.file_uploader[0].set_value([(name, (series / name).read_bytes(), "text/plain")]).run()
    pick = next(m for m in at.multiselect if m.label == "Parameters to fit")
    pick.set_value(["k0_cm_s", "D_cm2_s", "Cdl_uF", "E0"]).run()

    def held():
        return next(c.value for c in at.caption if c.value.startswith("Held fixed"))

    assert "α = 0.5" in held() and "E⁰′" not in held()
    at.sidebar.number_input(key="sol_Ru").set_value(50.0).run()
    pick = next(m for m in at.multiselect if m.label == "Parameters to fit")
    assert pick.value == ["k0_cm_s", "D_cm2_s", "Cdl_uF", "E0"]
    assert "R_u (Ω) = 50" in held()


@pytest.mark.slow
def test_blank_and_fit_window_reach_the_fit_and_its_records():
    """A blank matched by scan rate and a fit window run, and both land in the records."""
    series = Path(__file__).resolve().parents[1] / "examples" / "synthetic_scan_rate_series"
    raw = (series / "ferro_200mVs.txt").read_bytes()
    # Same potentials, zero current: the numeric rows keep their first column only.
    lines = [re.sub(r"^(-?[\d.]+),.*$", r"\1, 0", ln) for ln in raw.decode().splitlines()]
    blank = "\n".join(lines).encode()
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.radio(key="sol_kinetics").set_value("butler_volmer").run()
    at.file_uploader[0].set_value([("ferro_200mVs.txt", raw, "text/plain")]).run()
    assert "no blank: handle the background in step 3 if needed" in _steps(at)[1]
    at.file_uploader(key="fit_blanks").set_value([("blank_200mVs.txt", blank, "text/plain")]).run()
    assert any("← blank_200mVs.txt" in c.value for c in at.caption)
    assert "blank subtracted from 1 of 1 files" in _steps(at)[1]
    for k in (1, 2):  # the old single window is the same window on every segment
        at.number_input(key=f"fit_seg_lo_{k}").set_value(-0.2).run()
        at.number_input(key=f"fit_seg_hi_{k}").set_value(0.6).run()
    next(n for n in at.number_input if n.label == "Max. iterations").set_value(10).run()
    next(b for b in at.button if b.label == "Fit").click().run()
    assert not at.exception and not at.error
    out, records = at.session_state["last_fit"][0], at.session_state["last_fit"][4]
    assert records[0]["fit_windows_V"] == {"1": [-0.2, 0.6], "2": [-0.2, 0.6]}
    assert records[0]["fit_segments"] == "all"
    assert records[0]["n_points_fitted"] == out.n_points == out.sweeps[0].n_points
    assert records[0]["blank"]["file"] == "blank_200mVs.txt"
    E = out.sweeps[0].potential
    assert out.n_points == int(((E >= -0.2) & (E <= 0.6)).sum())


def test_peak_panel_flags_a_peak_next_to_its_window_and_film_fits_tau_by_default():
    """A forward baseline window placed on the wave flags the forward peak in the table and
    in a warning; the finite-film regime preselects τ among the fitted parameters."""
    at = surface_app()
    at.file_uploader[0].set_value(
        [(f"layer_{v:g}Vs.txt", surface_cv_bytes(v, k), "text/plain")
         for k, v in enumerate((0.05, 0.5))]
    ).run()  # fmt: skip
    # E0' = 0.15 V: a window at 0.13-0.17 V sits on the forward wave itself
    at.number_input(key="pk_wf0").set_value(0.13).run()
    at.number_input(key="pk_wf1").set_value(0.17).run()
    assert not at.exception and not at.error
    assert any("Suspect baseline" in w.value for w in at.warning)
    t = next(d.value for d in at.dataframe if "Ep fwd (V)" in d.value.columns)
    assert t["status"].str.contains("fwd: peak at").all()

    at.sidebar.selectbox(key="s_regime").set_value("Finite film (Aoki)").run()
    assert not at.exception and not at.error
    chosen = next(m.value for m in at.multiselect if m.label == "Parameters to fit")
    assert "S.tau_film" in chosen


def test_peaks_csv_keeps_the_baseline_window_warnings():
    """A peak flagged next to its baseline window is flagged in the CSV too, not just 'ok'."""
    from app_parts.peaks_panel import peak_export_table, peak_rows, slopes_table

    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.15),), Gamma_mol_cm2=2e-10)
    wave = Waveform("CV", E_start=-0.2, E_vertex=0.6, scan_rate_V_s=0.1)
    sim = surface.simulate(truth, 7.07e-6, wave)
    spec = peaks.BaselineSpec("constant", window_f=(0.16, 0.2), window_r=(0.45, 0.55))
    rows = peak_rows([("data", "a.txt", 0.1, sim.potential, sim.current)], spec, 0.0, 0.0)
    csv = peak_export_table(rows, spec, 0.0, 0.0)
    assert {"f_warning", "r_warning", "baseline_fwd", "window_fwd_V"} <= set(csv.columns)
    assert "baseline window" in csv.loc[0, "f_warning"]
    assert csv.loc[0, "window_fwd_V"] == "(0.16, 0.2)"

    # the trends table and its CSV count the flagged peaks behind each trend
    rows = []
    for v in (0.05, 0.1, 0.2):
        w = Waveform("CV", E_start=-0.2, E_vertex=0.6, scan_rate_V_s=v)
        s = surface.simulate(truth, 7.07e-6, w)
        rows += peak_rows([("data", f"{v}.txt", v, s.potential, s.current)], spec, 0.0, 0.0)
    trends = slopes_table(rows, 1)
    data = trends[trends["source"] == "data"].iloc[0]
    assert data["flagged fwd peaks used"] == 3
    assert data["flagged rev peaks used"] == 0


def test_peak_panel_baseline_per_sweep_analysis_range_and_comparison():
    """Each sweep takes its own baseline in its tab, the analysis range is applied and
    recorded, and the comparison of baseline pairs gives one conclusion per quantity."""
    from app_parts.peaks_panel import robustness_table

    at = surface_app()
    at.file_uploader[0].set_value(
        [(f"layer_{v:g}Vs.txt", surface_cv_bytes(v, k), "text/plain")
         for k, v in enumerate((0.05, 0.2, 0.5))]
    ).run()  # fmt: skip
    assert at.selectbox(key="pk_base_f").value == "linear"
    assert at.selectbox(key="pk_base_r").value == "two_sided"
    at.selectbox(key="pk_base_r").set_value("modpoly").run()
    at.checkbox(key="pk_crop_on").check().run()
    at.number_input(key="pk_crop0").set_value(-0.15).run()
    at.number_input(key="pk_crop1").set_value(0.5).run()
    assert not at.exception and not at.error
    t = next(d.value for d in at.dataframe if "Ep fwd (V)" in d.value.columns)
    # E0' = 0.15 V for every file; a layer stays near it whatever the pair
    assert t["Ep fwd (V)"].to_numpy() == pytest.approx([0.15] * 3, abs=0.01)

    at.toggle(key="pk_cmp_run").set_value(True).run()
    assert not at.exception and not at.error
    cmp = next(d.value for d in at.dataframe if "conclusion" in d.value.columns)
    assert {"linear / two_sided", "constant / modpoly"} <= set(cmp.columns)
    assert set(cmp["quantity"]) == {"ΔEp (mV)", "Ep − Ep/2 fwd (mV)", "tail fwd"}

    # the same table, directly: a reversible layer reads as a layer under every pair
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.15),), Gamma_mol_cm2=2e-10)
    curves = []
    for v in (0.05, 0.5):
        s = surface.simulate(truth, 7.07e-6, Waveform("CV", E_start=-0.2, E_vertex=0.6,
                                                      scan_rate_V_s=v))  # fmt: skip
        curves.append(("data", f"{v}.txt", v, s.potential, s.current))
    table, long = robustness_table(curves, peaks.BaselineSpec(), 0.002, 0.0, 1, 298.15,
                                   ["linear", "two_sided"], ["two_sided", "modpoly"])  # fmt: skip
    width = table[table["quantity"] == "Ep − Ep/2 fwd (mV)"]
    assert (width["conclusion"] == "layer").all()
    # forward quantities count each forward baseline once (two here), ΔEp each pair (four)
    assert set(width["valid baselines"]) == {"2 of 2"}
    dep = table[table["quantity"] == "ΔEp (mV)"]
    assert set(dep["valid baselines"]) == {"4 of 4"}
    # the long CSV: one row per file and pair, with statuses, warnings and settings
    assert len(long) == 2 * 4
    assert {"f_status", "r_warning", "baseline_fwd", "baseline_rev", "smooth_V",
            "n_reference", "T_K_reference"} <= set(long.columns)  # fmt: skip
    assert set(long["smooth_V"]) == {0.002}

    # one forward baseline with three reverse ones is not a comparison of forward baselines
    table, _ = robustness_table(curves, peaks.BaselineSpec(), 0.0, 0.0, 1, 298.15,
                                ["linear"], ["two_sided", "modpoly", "none"])  # fmt: skip
    width = table[table["quantity"] == "Ep − Ep/2 fwd (mV)"]
    assert set(width["conclusion"]) == {"fewer than 2 valid baselines"}


def test_delta_ep_line_and_verdict_follow_each_files_switching_potential(monkeypatch):
    """The Nernstian ΔEp line of the diagnostic charts is Nicholson and Shain's
    Table II at each file's own switch, and the baseline comparison judges ΔEp against it."""
    from app_parts import peaks_panel
    from echemlab import engine
    from echemlab.params import Electrode

    curves = []
    for k, vertex in enumerate((0.065, 0.3)):
        w = Waveform("CV", E_start=-0.3, E_vertex=vertex, scan_rate_V_s=0.1 * (k + 1))
        r = engine.run(Chemistry(c_ox_mM=0.0, c_red_mM=1.0), Electrode(), w)
        curves.append(("data", f"{vertex}.txt", 0.1 * (k + 1), r.potential, r.current))
    rows = peaks_panel.peak_rows(curves, peaks.BaselineSpec("none"), 0.0, 0.0)
    want = sorted(peaks.diffusion_dep(r["switch_past_V"]) * 1e3 for r in rows)
    assert want[0] == pytest.approx(57.8) and want[1] > 62  # 300 and ~68 mV past E1/2
    spec = peaks_panel.diagnostic_charts(rows, 1).to_dict()
    dep = spec["vconcat"][1]["hconcat"][0]
    names = [lay["data"]["name"] for lay in dep["layer"] if "name" in lay.get("data", {})]
    lines = [spec["datasets"][n] for n in names
             if "Nicholson" in str(spec["datasets"][n][0].get("ideal", ""))]  # fmt: skip
    assert len(lines) == 1
    assert sorted(d["y"] for d in lines[0]) == pytest.approx(want)

    seen = []
    real = peaks.compare
    monkeypatch.setattr(
        peaks,
        "compare",
        lambda vals, key, ref, **kw: (
            seen.append((key, ref["diffusion"]["dEp_V"])),
            real(vals, key, ref, **kw),
        )[1],
    )
    peaks_panel.robustness_table(curves, peaks.BaselineSpec(), 0.0, 0.0, 1, 298.15,
                                 ["none"], ["none", "linear"])  # fmt: skip
    got = sorted(x for key, x in seen if key == "dEp_V")
    assert np.array(got) * 1e3 == pytest.approx(want, abs=0.05)


def test_area_and_concentration_are_offered_and_their_product_is_guarded():
    """Area and concentration appear among the parameters to fit; choosing both explains
    the A·C product and disables Fit; the held area is listed."""
    series = Path(__file__).resolve().parents[1] / "examples" / "synthetic_scan_rate_series"
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    name = "ferro_200mVs.txt"
    at.file_uploader[0].set_value([(name, (series / name).read_bytes(), "text/plain")]).run()
    pick = next(m for m in at.multiselect if m.label == "Parameters to fit")
    assert {"Electrode area (mm²)", "Analyte concentration (mM)"} <= set(pick.options)
    assert any("Electrode area (mm²) = " in c.value for c in at.caption)
    pick.set_value(["area_mm2", "c_mM", "Cdl_uF"]).run()
    assert any("A·C" in e.value for e in at.error)
    assert next(b for b in at.button if b.label == "Fit").disabled
    pick = next(m for m in at.multiselect if m.label == "Parameters to fit")
    pick.set_value(["area_mm2", "Cdl_uF"]).run()
    assert not at.error
    assert not next(b for b in at.button if b.label == "Fit").disabled


def test_area_gets_a_search_range_with_the_electrode_as_start():
    """With the area among the fitted parameters, its search range is offered and checked
    against the electrode's area (the start), not skipped: search ranges meet the
    area and concentration fit."""
    series = Path(__file__).resolve().parents[1] / "examples" / "synthetic_scan_rate_series"
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    name = "ferro_200mVs.txt"
    at.file_uploader[0].set_value([(name, (series / name).read_bytes(), "text/plain")]).run()
    pick = next(m for m in at.multiselect if m.label == "Parameters to fit")
    pick.set_value(["area_mm2", "Cdl_uF"]).run()
    assert not at.exception and not at.error
    assert at.number_input(key="lim_lo_area_mm2").value == 1e-4  # the table's end
    assert at.number_input(key="lim_hi_area_mm2").value == 1e4
    # a window above any usual electrode leaves out the start: refused, Fit blocked
    at.number_input(key="lim_lo_area_mm2").set_value(5000.0).run()
    assert any("starting value of 'area_mm2'" in e.value for e in at.error)
    assert next(b for b in at.button if b.label == "Fit").disabled
    # a window around it is accepted
    at.number_input(key="lim_lo_area_mm2").set_value(1e-3).run()
    at.number_input(key="lim_hi_area_mm2").set_value(1e3).run()
    assert not at.exception and not at.error
    assert not next(b for b in at.button if b.label == "Fit").disabled


@pytest.mark.slow
def test_fit_progress_time_limit_and_interrupted_fit_notice():
    """The fit shows a time-limit field; a fit a previous run left unfinished (Stop fit,
    the page's Stop, or a change on the page) is reported with its best point once."""
    from echemlab import fit

    at = surface_app()
    at.file_uploader[0].set_value(
        [(f"layer_{v:g}Vs.txt", surface_cv_bytes(v, k), "text/plain")
         for k, v in enumerate((0.05, 0.5))]
    ).run()  # fmt: skip
    assert at.number_input(key="fit_time_limit").value == 600
    at.session_state["fit_running"] = {
        "model": "surface, Langmuir", "files": ["layer_0.05Vs.txt"], "surface": True,
        "progress": fit.FitProgress(rounds=7, max_rounds=240, elapsed_s=12.0, best_rms=0.031,
                                    best_values={"S.Gamma": 2.1e-10, "ET1.E0": 0.149}),
    }  # fmt: skip
    at.run()
    assert not at.exception and not at.error
    assert any("stopped after 7 rounds" in w.value and "layer_0.05Vs.txt" in w.value
               for w in at.warning)  # fmt: skip
    best = at.table[-1].value
    assert list(best["value"]) == ["2.1e-10", "0.149"]
    at.run()  # reported once
    assert not any("stopped after" in w.value for w in at.warning)

    # a time limit reached inside the fit: warning and best point, no exception
    at.number_input(key="fit_time_limit").set_value(10).run()
    real = fit.fit_sweeps

    def instant_limit(*a, **k):
        return real(*a, **{**k, "time_limit_s": 0.0})

    fit.fit_sweeps = instant_limit
    try:
        next(b for b in at.button if b.label == "Fit").click().run()
    finally:
        fit.fit_sweeps = real
    assert not at.exception and not at.error
    assert any("Fit stopped: time limit" in w.value for w in at.warning)


# ------------------------------------------------------------------ mixed mode
MIXED_KIND = "Mixed surface–solution"


def mixed_model(gamma: float = 1e-10):
    """A reversible layer (E0' 0.1 V) beside a dissolved couple (E0' 0.4 V, 0.5 mM Red)."""
    from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
    from echemlab.mixed import MixedModel

    sol = MechanismSpec("E", (SpeciesSpec("Ox", 7e-6, 0.0), SpeciesSpec("Red", 7e-6, 0.5)),
                        (ElectronTransfer("Ox", "Red", 0.4, 1, 1e-2),))  # fmt: skip
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.1),), Gamma_mol_cm2=gamma)
    return MixedModel(sol, lay)


def mixed_app(model=None) -> AppTest:
    """App in mixed mode with a model loaded from its YAML (the form's own file)."""
    from echemlab.config import mixed_to_yaml

    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.segmented_control(key="model_kind").set_value(MIXED_KIND).run()
    text = mixed_to_yaml(model or mixed_model())
    up = next(u for u in at.file_uploader if u.key == "mixed_upload")
    up.set_value([("model.yaml", text.encode(), "application/x-yaml")]).run()
    return at


def test_mixed_labels_name_the_side_of_each_key():
    """Namespaced fit keys read as solution, layer or exchange parameters."""
    from app_parts.common import label

    assert label("sol.ET1.k0") == "solution: ET1 k⁰ (cm/s)"
    assert label("sol.S.c_mM") == "solution: Analyte concentration (mM)"
    assert label("ads.S.Gamma") == "layer: Γ_T at the start (mol/cm²)"
    assert label("ads.ET2.ks") == "layer: couple 2 k_s (s⁻¹)"
    assert label("X1.k_ads") == "exchange X1 k_ads (M⁻¹ s⁻¹)"
    assert label("X2.k_des", surface_model=True) == "exchange X2 k_des (s⁻¹)"
    assert label("X2.k_dis") == "dissolution X2 k_dis (cm/s)"
    assert label("X2.S0") == "dissolution X2 S₀, solubility (mM)"
    assert label("X3.Ksp") == "dissolution X3 Ksp (M^(1+ν))"
    assert label("S.Gamma_max").startswith("Γ_max")
    assert label("S.Ru_ohm") == "R_u (Ω)"


def test_mixed_mode_without_a_complete_model_says_what_is_missing(draft_templates):
    """Mixed mode starts from the builder's blank template, its constants NaN: it says
    what to fill in and keeps the Soft Potato notice beside the mixed one."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.segmented_control(key="model_kind").set_value(MIXED_KIND).run()
    assert not at.exception
    assert any("fill in" in w.value for w in at.warning)
    assert any("Complete the mixed model" in i.value for i in at.info)
    assert [t.label for t in at.tabs] == ["Simulate", "Fit data", "Manual", "About"]
    notices = " ".join(i.value for i in at.info)
    assert "Soft Potato" not in notices and "echem-lab's own native solver" in notices


@pytest.mark.slow
def test_mixed_mode_simulates_partial_currents_and_coverages(monkeypatch):
    """A loaded mixed model: total = layer + solution, Γ(t) exported, notices and card."""
    downloads = capture_downloads(monkeypatch)
    at = mixed_app()
    assert not at.exception and not at.error
    assert any("Mixed model complete" in s.value for s in at.success)
    notices = " ".join(i.value for i in at.info)
    assert "Soft Potato" not in notices and "echem-lab's own native solver" in notices
    assert "10.1021/ac50156a018" in notices  # Wopschall & Shain, among the mixed papers
    assert any("Assumes" in m.value for m in at.markdown)
    assert [t.label for t in at.tabs] == ["Simulate", "Fit data", "Manual", "About"]

    import io as _io

    import pandas as pd

    curve = pd.read_csv(_io.StringIO(downloads["Curve (CSV)"]))
    total = curve["current_A"].to_numpy()
    parts = (curve["current_layer_A"] + curve["current_solution_A"]).to_numpy()
    assert np.allclose(total, parts, rtol=0, atol=1e-9 * np.abs(total).max())
    # the layer's part is the reversible-layer peak n²F²vAΓ/4RT (its E0' 0.3 V clear of the
    # solution's), and the solution carries the rest
    f = surface.FARADAY / (surface.GAS_CONSTANT * 298.15)
    i_p = surface.FARADAY * f * 0.1 * math.pi * 1.5e-3**2 * 1e-6 / 4
    assert curve["current_layer_A"].max() == pytest.approx(i_p, rel=2e-3)
    assert curve["current_solution_A"].abs().max() > 5 * i_p
    # a reversible layer with no exchange keeps its amount: Γ_S0 + Γ_S1 = Γ_T throughout
    gsum = curve["Gamma_S0_mol_cm2"] + curve["Gamma_S1_mol_cm2"]
    assert np.allclose(gsum, 1e-10, rtol=1e-6, atol=0)  # atol = 0: a vanishing sum must not pass
    man = json.loads(downloads["Manifest (JSON)"])
    assert "echemlab.mixed" in man["solver"] and man["numerics"]["engine"] == "native"
    assert list(man["cite"]) == ["echem-lab"]  # Soft Potato computed nothing


def mixed_cv_bytes(rate: float = 0.1) -> bytes:
    """mixed_model(Γ = 1.3e-10) + 2 µF on the sidebar's default disc and window, µA."""
    from echemlab import mixed
    from echemlab.params import Electrode

    wave = Waveform("CV", E_start=-0.2, E_vertex=0.9, scan_rate_V_s=rate)
    t = np.linspace(0, 2 * 1.1 / rate, 441)
    sim = mixed.simulate(mixed_model(1.3e-10), Electrode.disc(1.5), wave, t_eval=t,
                         Cdl_F=2e-6)  # fmt: skip
    rows = "\n".join(f"{e:.6f}, {c * 1e6:.8g}" for e, c in zip(sim.potential, sim.current))
    return f"Scan Rate (V/s) = {rate}\n\nPotential/V, Current/µA\n{rows}\n".encode()


@pytest.mark.slow
def test_mixed_fit_from_an_uploaded_cv_and_its_fit_yaml(monkeypatch):
    """Fit tab in mixed mode: namespaced keys offered and labelled, Γ_T recovered, fit.yaml
    reads back as the same mixed model on the native engine, and the fit is not shown in
    another model kind."""
    from echemlab.config import from_yaml
    from echemlab.mixed import MixedModel

    downloads = capture_downloads(monkeypatch)
    at = mixed_app()
    data = next(u for u in at.file_uploader if u.key not in ("mixed_upload", "mx_mech_upload"))
    data.set_value([("mixed_0.1Vs.txt", mixed_cv_bytes(), "text/plain")]).run()
    assert not at.exception and not at.error
    pick = next(m for m in at.multiselect if m.label == "Parameters to fit")
    assert {"layer: Γ_T at the start (mol/cm²)", "solution: ET1 k⁰ (cm/s)"} <= set(pick.options)
    assert pick.value == ["ads.S.Gamma", "ads.ET1.E0", "Cdl_uF"]
    pick.set_value(["ads.S.Gamma", "Cdl_uF"]).run()
    cfg = from_yaml(downloads["Export config (fit.yaml)"])
    assert cfg.chemistry == mixed_model() and cfg.numerics.engine == "native"
    assert cfg.fit == ["ads.S.Gamma", "Cdl_uF"]

    next(b for b in at.button if b.label == "Fit").click().run()
    assert not at.exception and not at.error
    out, chem, *_ = at.session_state["last_fit"]
    assert isinstance(chem, MixedModel)
    assert out.values["ads.S.Gamma"] == pytest.approx(1.3e-10, rel=0.01)
    assert out.sweeps[0].cdl_uF == pytest.approx(2.0, rel=0.05)
    shared = at.table[0].value
    assert "layer: Γ_T at the start (mol/cm²)" in shared["parameter"].tolist()
    assert any("Assumes" in m.value for m in at.markdown)
    man = json.loads(downloads["Fit manifest (JSON)"])
    assert man["model"]["model"] == "mixed" and "mixedmodel" in man["parameters"]
    # a mixed fit is checked on its solution side only, and says so
    assert man["numerics"]["convergence"]["scope"].startswith("partial")

    # The same session in surface mode does not show the mixed fit.
    at.segmented_control(key="model_kind").set_value("Surface-confined").run()
    assert not at.exception
    assert not any("layer: Γ_T" in str(t.value) for t in at.table)


@pytest.mark.slow
def test_mixed_form_and_solution_builder_keep_their_own_mechanisms():
    """Loading a mechanism in Solution → Custom must not replace the
    solution side of a loaded mixed model, nor the other way round."""
    from echemlab.config import mechanism_to_yaml

    at = mixed_app()
    original = mixed_model().solution
    assert at.session_state["mx_tpl"] == original
    at.segmented_control(key="model_kind").set_value("Solution").run()
    at.sidebar.selectbox[0].set_value("Custom (builder)").run()
    other = original.with_value("ET1.E0", 0.8)
    up = next(u for u in at.file_uploader if u.key == "mech_upload")
    up.set_value([("other.yaml", mechanism_to_yaml(other).encode(), "application/x-yaml")]).run()
    assert not at.exception
    assert at.session_state["tpl"].get("ET1.E0") == 0.8
    at.segmented_control(key="model_kind").set_value(MIXED_KIND).run()
    assert not at.exception and not at.error
    assert at.session_state["mx_tpl"] == original
    assert at.session_state["tpl"].get("ET1.E0") == 0.8
    assert any("Mixed model complete" in s.value for s in at.success)


# ------------------------------------------------------------------ engine selector
def test_simulation_manifest_records_the_engine_it_ran_on(monkeypatch):
    """echemlab.solution runs every solution model, and the sidebar draws no Engine radio
    (the Soft Potato cross-check retired with its runtime dependency). The manifest names
    the native engine and solver, the caption says it, and the page and manifest carry no
    Soft Potato notice (echem-lab is cited)."""
    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    assert not any(r.label == "Engine" for r in at.sidebar.radio)
    assert any(c.value == "Runs on echem-lab native." for c in at.sidebar.caption)
    man = json.loads(downloads["Manifest (JSON)"])
    assert man["numerics"]["engine"] == "native" and man["solver"].startswith("echemlab.solution")
    assert man["numerics"]["engine_requested"] == "native"  # the app asks for what runs
    assert "softpotato" not in man["software"]
    assert list(man["cite"]) == ["echem-lab"]
    assert man["cite"]["echem-lab"]["credit"].startswith("echem-lab is an electrochemical")
    assert not any("Soft Potato" in i.value for i in at.info)
    assert not [b for b in at.get("download_button") if b.label == "BibTeX (Soft Potato)"]


@pytest.mark.slow
def test_native_engine_is_not_offered_outside_its_scope():
    """A radial electrode runs native (the core runs it), and the summary names it. R_u
    with CA runs native (CA behind R_u runs on the Kirchhoff row), and so does a staircase;
    there is no Engine radio (its Soft Potato captions retired)."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    next(s for s in at.sidebar.selectbox if s.label == "Geometry").set_value("sphere").run()
    assert not at.exception and not at.error
    assert not any(r.label == "Engine" for r in at.sidebar.radio)
    assert any(c.value == "Runs on echem-lab native." for c in at.sidebar.caption)
    assert _summary(at).endswith("· echem-lab native")
    next(s for s in at.sidebar.selectbox if s.label == "Geometry").set_value("planar").run()
    at.sidebar.number_input(key="sol_Ru").set_value(100.0).run()
    next(s for s in at.sidebar.selectbox if s.label == "Technique").set_value("CA").run()
    assert not at.exception and not any("not CA" in c.value for c in at.sidebar.caption)
    assert any(c.value == "Runs on echem-lab native." for c in at.sidebar.caption)
    at.sidebar.selectbox(key="sol_technique").set_value("Staircase CV").run()
    assert not at.exception
    assert any(c.value == "Runs on echem-lab native." for c in at.sidebar.caption)
    assert _summary(at).endswith("· echem-lab native")


def test_the_engine_caption_follows_the_cell(monkeypatch):
    """On one engine: a CPE behind R_u (Simulate's), R_p behind R_u or an
    R_u law all run on the native core, so the caption stays "Runs on echem-lab native." and
    no run carries an engine_note (Soft Potato's "cannot run" captions retired). A refused
    cell (a mixing law on a solution model, R_p = 0) runs nothing: the caption and the
    summary say Simulate and fits do not run."""
    from app_parts import cell_panel as cp
    from app_parts import sidebar as sbar

    def captions():
        return [c.value for c in at.sidebar.caption]

    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.number_input(key="sol_Ru").set_value(100.0).run()
    assert "Runs on echem-lab native." in captions()
    # Simulate's CPE behind R_u: native, as everything else
    at.radio(key=sbar.SIM_CAP_KIND).set_value(sbar.CAP_CPE).run()
    assert not at.exception and not at.error
    assert "Runs on echem-lab native." in captions()
    assert _summary(at).endswith("· echem-lab native")
    assert "engine_note" not in json.loads(downloads["Manifest (JSON)"])
    # a refused cell (R_p = 0): nothing runs, and the caption says so
    at.sidebar.checkbox(key=cp.CELL_RP_ON).check().run()
    at.sidebar.number_input(key=cp.CELL_RP).set_value(0.0).run()
    assert any("Cell resistance" in e.value for e in at.sidebar.error)
    assert ("Simulate and fits do not run: the cell group refuses its values (its message "
            "says why); series run on echem-lab native.") in captions()  # fmt: skip
    assert _summary(at).endswith("· echem-lab native (Simulate and fits: not run)")
    at.sidebar.number_input(key=cp.CELL_RP).set_value(1e6).run()
    at.radio(key=sbar.SIM_CAP_KIND).set_value(sbar.CAP_NONE).run()
    # R_p behind R_u
    assert not at.exception and not at.error
    assert "Runs on echem-lab native." in captions()
    assert _summary(at).endswith("· echem-lab native")
    next(b for b in at.button if b.label == "Simulate").click().run()  # a cell change waits
    assert "engine_note" not in json.loads(downloads["Manifest (JSON)"])
    # an R_u law (the R_u field then 0)
    at.sidebar.checkbox(key=cp.CELL_RP_ON).uncheck().run()
    at.sidebar.number_input(key="sol_Ru").set_value(0.0).run()
    at.sidebar.selectbox(key=cp.CELL_LAW).set_value("sigmoid").run()
    assert not at.exception
    assert "Runs on echem-lab native." in captions()
    # a mixing law: a solution model has no block content, so it is refused
    at.sidebar.selectbox(key=cp.CELL_LAW).set_value("mixing").run()
    assert _summary(at).endswith("· echem-lab native (Simulate and fits: not run)")


@pytest.mark.parametrize("held", ["native", "softpotato"])
def test_a_held_native_engine_choice_comes_back_as_automatic(held):
    """A value held from before the update ("native" in earlier versions, "softpotato"
    in older ones), kept in the HELD store while another model kind hid the
    engine, comes back as Automatic, the only choice; the run is native."""
    from app_parts.common import SURFACE
    from app_parts.sidebar import ENGINE_KEY, HELD

    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.segmented_control(key="model_kind").set_value(SURFACE).run()
    at.session_state[HELD] = {**at.session_state[HELD], ENGINE_KEY: held}
    at.segmented_control(key="model_kind").set_value("Solution").run()
    assert not at.exception and not at.error
    assert at.session_state[HELD][ENGINE_KEY] == "auto"
    assert any(c.value == "Runs on echem-lab native." for c in at.sidebar.caption)


def test_builder_second_order_mechanism_runs_native_under_automatic():
    """A builder mechanism with a second-order step runs on the native solver (Soft
    Potato under 1.x), with no Soft Potato notice; a CA behind R_u and R_p
    behind R_u run natively too, and no caption names Soft Potato."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox[0].set_value("Custom (builder)").run()
    spec = MechanismSpec(
        "dimer",
        (SpeciesSpec("Ox", 1e-5, 1.0), SpeciesSpec("Red", 1e-5), SpeciesSpec("P", 1e-5)),
        (ElectronTransfer("Ox", "Red", 0.0, k0_cm_s=1e-2),),
        (ChemicalStep("dimerization", ("Red",), ("P",), 1e3),),
    )
    at.file_uploader(key="mech_upload").set_value(
        [("dimer.yaml", mechanism_to_yaml(spec).encode(), "application/x-yaml")]
    ).run()
    assert not at.exception
    assert not any(r.label == "Engine" for r in at.sidebar.radio)
    assert any(c.value == "Runs on echem-lab native." for c in at.sidebar.caption)
    assert not any("Soft Potato" in c.value for c in at.sidebar.caption)
    assert _summary(at).endswith("· echem-lab native")
    from app_parts.about import softpotato_text

    assert softpotato_text() not in [i.value for i in at.info]
    at.sidebar.number_input(key="sol_Ru").set_value(100.0).run()
    at.sidebar.selectbox(key="sol_technique").set_value("CA").run()
    assert not at.exception
    assert not [c.value for c in at.sidebar.caption if "CA behind R_u" in c.value]
    at.sidebar.selectbox(key="sol_technique").set_value("CV").run()
    from app_parts import cell_panel as cp

    at.sidebar.checkbox(key=cp.CELL_RP_ON).check().run()
    assert not any("Soft Potato" in c.value for c in at.sidebar.caption)
    assert _summary(at).endswith("· echem-lab native")


@pytest.mark.slow
def test_fit_on_the_native_engine_records_it_in_fit_yaml_and_manifest(monkeypatch):
    """Fit data on the native engine (Automatic, the default): fit.yaml pins the engine that
    runs, engine: native, and reads back as the same numerics; the fit manifest records
    the engine and the native model card."""
    from echemlab.config import from_yaml
    from echemlab.params import Numerics

    downloads = capture_downloads(monkeypatch)
    series = Path(__file__).resolve().parents[1] / "examples" / "synthetic_scan_rate_series"
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.radio(key="sol_kinetics").set_value("butler_volmer").run()
    assert not any(r.label == "Engine" for r in at.sidebar.radio)  # one engine
    name = "ferro_200mVs.txt"
    at.file_uploader[0].set_value([(name, (series / name).read_bytes(), "text/plain")]).run()
    assert from_yaml(downloads["Export config (fit.yaml)"]).numerics == Numerics(engine="native")
    next(n for n in at.number_input if n.label == "Max. iterations").set_value(10).run()
    next(b for b in at.button if b.label == "Fit").click().run()
    assert not at.exception and not at.error
    man = json.loads(downloads["Fit manifest (JSON)"])
    assert man["numerics"]["engine"] == "native" and man["solver"].startswith("echemlab.solution")
    assert "native engine" in man["fit"]["model"]["regime"]
    # the resolution check runs by default, one table for the file, reported in step 5
    check = man["numerics"]["convergence"]
    assert check["checked"] is True and [d["dataset"] for d in check["datasets"]] == [name]
    assert any("Resolution check (rerun at rtol" in t.value for t in [*at.caption, *at.warning])
    # turned off, the next fit's manifest says so
    at.checkbox(key="fit_resolution_check").uncheck().run()
    next(b for b in at.button if b.label == "Fit").click().run()
    assert not at.exception and not at.error
    off = json.loads(downloads["Fit manifest (JSON)"])["numerics"]["convergence"]
    assert off["checked"] is False and off["turned_off"] is True
    assert any("Resolution check: turned off" in c.value for c in at.caption)


def _builder_spec() -> MechanismSpec:
    """A complete planar E mechanism (Butler–Volmer, k⁰ = 1e-2 cm/s) for the builder."""
    return MechanismSpec(
        "E",
        (SpeciesSpec("Ox", 7e-6, 1.0), SpeciesSpec("Red", 7e-6)),
        (ElectronTransfer("Ox", "Red", 0.0, k0_cm_s=1e-2),),
        (),
    )


def _builder_fit_yaml(engine_name: str | None) -> bytes:
    """A builder-mode fit.yaml of a complete planar E mechanism on the given engine (None:
    the numerics.engine line removed, as in files written before the selector)."""
    from echemlab.config import FitConfig, ReadSpec, to_yaml
    from echemlab.params import Electrode, Numerics

    numerics = Numerics(engine=engine_name or "native")
    cfg = FitConfig(_builder_spec(), Electrode(area_mm2=7.07), Waveform(), fit=["ET1.E0"],
                    read=ReadSpec(), numerics=numerics)  # fmt: skip
    text = to_yaml(cfg)
    if engine_name is None:
        text = "\n".join(ln for ln in text.splitlines() if "engine:" not in ln)
    return text.encode()


@pytest.mark.slow
def test_loading_a_fit_yaml_sets_the_engine_it_names(monkeypatch):
    """A fit.yaml loaded into the builder sets the engine from numerics.engine, so held
    choice, run and manifest agree. Every value reads as Automatic: `native`, the retired
    `softpotato` (its file still loads), and a file without the key; an unknown engine is
    the loader's error."""
    from app_parts.sidebar import ENGINE_KEY

    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox[0].set_value("Custom (builder)").run()
    for name, engine_name in (("native_fit.yaml", "native"), ("old_fit.yaml", None)):
        at.file_uploader(key="mech_upload").set_value(
            [(name, _builder_fit_yaml(engine_name), "application/x-yaml")]
        ).run()
        assert not at.exception and not at.error
        assert at.session_state[ENGINE_KEY] == "auto"
        man = json.loads(downloads["Manifest (JSON)"])
        assert man["numerics"]["engine"] == "native"
        assert man["solver"].startswith("echemlab.solution")
    sp = _builder_fit_yaml("native").replace(b"engine: native", b"engine: softpotato")
    at.file_uploader(key="mech_upload").set_value([("sp_fit.yaml", sp, "application/x-yaml")]).run()
    assert not at.exception and not at.error
    assert at.session_state[ENGINE_KEY] == "auto"
    assert json.loads(downloads["Manifest (JSON)"])["numerics"]["engine"] == "native"
    # An unknown engine is the loader's error.
    bogus = _builder_fit_yaml("native").replace(b"engine: native", b"engine: bogus")
    at.file_uploader(key="mech_upload").set_value(
        [("bogus_fit.yaml", bogus, "application/x-yaml")]
    ).run()
    assert any("engine must be one of" in e.value for e in at.error)
    # a scalar `numerics:` raised AttributeError past the loader's handler.
    scalar = re.sub(rb"numerics:\n(  .*\n)+", b"numerics: native\n", _builder_fit_yaml("native"))
    assert b"numerics: native\n" in scalar
    at.file_uploader(key="mech_upload").set_value(
        [("scalar_fit.yaml", scalar, "application/x-yaml")]
    ).run()
    assert not at.exception
    assert any("numerics must map" in e.value for e in at.error)


# ------------------------------------------------------------------ fit state
SERIES = Path(__file__).resolve().parents[1] / "examples" / "synthetic_scan_rate_series"


def _fit_cdl_only(at: AppTest) -> AppTest:
    """Fit C_dl alone in ten iterations: the cheapest fit that leaves a result on screen."""
    next(m for m in at.multiselect if m.label == "Parameters to fit").set_value(["Cdl_uF"]).run()
    next(n for n in at.number_input if n.label == "Max. iterations").set_value(10).run()
    next(b for b in at.button if b.label == "Fit").click().run()
    assert not at.exception and not at.error
    return at


def _stale(at: AppTest) -> bool:
    """The fit results panel says its inputs changed."""
    return any("Inputs changed since the last fit" in i.value for i in at.info)


def _shown(at: AppTest) -> bool:
    """The fit results panel is drawn."""
    return any(m.value == "**Shared parameters**" for m in at.markdown)


def test_fit_is_marked_stale_when_unit_or_fitted_parameters_change():
    """The unit and the parameter choice are in the fingerprint; undoing restores it."""
    raw = (SERIES / "ferro_200mVs.txt").read_bytes()
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.file_uploader[0].set_value([("ferro_200mVs.txt", raw, "text/plain")]).run()
    _fit_cdl_only(at)
    assert not _stale(at) and _shown(at)
    unit = next(s for s in at.selectbox if s.label.startswith("Current unit"))
    unit.set_value("mA").run()
    assert _stale(at) and not _shown(at)
    next(s for s in at.selectbox if s.label.startswith("Current unit")).set_value("µA").run()
    assert not _stale(at) and _shown(at)
    pick = next(m for m in at.multiselect if m.label == "Parameters to fit")
    pick.set_value(["Cdl_uF", "D_cm2_s"]).run()
    assert _stale(at) and not _shown(at)
    # a file added to the fit (ticked by default in the waveform table) is an input too
    pick = next(m for m in at.multiselect if m.label == "Parameters to fit")
    pick.set_value(["Cdl_uF"]).run()
    assert not _stale(at)
    at.file_uploader[0].set_value(
        [("ferro_200mVs.txt", raw, "text/plain"),
         ("ferro_100mVs.txt", (SERIES / "ferro_100mVs.txt").read_bytes(), "text/plain")]
    ).run()  # fmt: skip
    assert _stale(at)


def test_two_files_at_the_same_scan_rate_are_two_series(monkeypatch):
    """Replicates at one scan rate keep their own series, named by file, in the plot
    and in the curves CSV; an upload with a repeated name gets a suffix."""
    import io as _io

    import pandas as pd

    downloads = capture_downloads(monkeypatch)
    raw = (SERIES / "ferro_200mVs.txt").read_bytes()
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.file_uploader[0].set_value(
        [("ferro_200mVs.txt", raw, "text/plain"), ("rep2_200mVs.txt", raw, "text/plain"),
         ("ferro_200mVs.txt", raw, "text/plain")]
    ).run()  # fmt: skip
    names = list(at.get("data_editor")[0].value["file"])
    assert sorted(names) == ["ferro_200mVs.txt", "ferro_200mVs.txt (2)", "rep2_200mVs.txt"]
    _fit_cdl_only(at)
    out = at.session_state["last_fit"][0]
    assert sorted(sf.name for sf in out.sweeps) == sorted(names)
    curves = pd.read_csv(_io.StringIO(downloads["Measured + fitted curves (CSV)"]))
    assert sorted(curves["file"].unique()) == sorted(names)
    assert (curves["scan_rate_V_s"] == 0.2).all()
    spec = next(
        c.proto.spec for c in at.get("vega_lite_chart") if '"scan_rate_V_s"' in c.proto.spec
    )
    domain = json.loads(spec)["layer"][0]["encoding"]["color"]["scale"]["domain"]
    assert sorted(domain) == sorted(names)


def test_ca_fit_qualifies_its_one_sigma_on_screen_and_in_the_manifest(monkeypatch):
    """The Cottrell ±1σ says it is a lower bound, in the table, caption and manifest."""
    from app_parts.fit_tab import CA_ERR_MEANING

    downloads = capture_downloads(monkeypatch)
    t = np.linspace(0.01, 2.0, 400)
    # nFAc√(D/π) with the sidebar's defaults (D = 7e-6 cm²/s, 7.07 mm², 1 mM), small ripple
    i = 1.018e-5 / np.sqrt(t) + 1e-8 * np.sin(37 * t)
    text = "Time (s), Current (A)\n" + "".join(f"{a:.5f}, {b:.6e}\n" for a, b in zip(t, i))
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    next(s for s in at.sidebar.selectbox if s.label == "Technique").set_value("CA").run()
    at.file_uploader[0].set_value([("step.csv", text.encode(), "text/csv")]).run()
    # CA keeps its own, shorter path: Data, Fit (Cottrell), Results
    assert [s.split(" :")[0] for s in _steps(at).values()] == ["Data", "Fit (Cottrell)"]
    assert not any(b.label == "Load the synthetic scan-rate series" for b in at.button)
    next(b for b in at.button if b.label == "Fit Cottrell").click().run()
    assert not at.exception and not at.error
    assert _steps(at)[3].startswith("Results :green[✓]")
    assert "±1σ (lower bound)" in at.table[0].value.columns
    assert any(CA_ERR_MEANING in c.value for c in at.caption)
    man = json.loads(downloads["Fit manifest (JSON)"])
    assert man["fit"]["errors_1sigma_meaning"] == CA_ERR_MEANING
    # a closed form has no discretisation to refine, and its manifest says so
    assert man["numerics"]["convergence"]["checked"] is False
    assert "closed-form" in man["numerics"]["convergence"]["reason"]
    assert "D_cm2_s" in man["data"][0]["errors_1sigma"]


def test_a_file_missing_the_mapped_column_is_named_and_not_fitted():
    """The first file's mapping that another file cannot satisfy stops the fit there."""
    lines = (SERIES / "ferro_200mVs.txt").read_text(encoding="utf-8").splitlines()
    head = next(k for k, ln in enumerate(lines) if ln.startswith("Potential"))
    wide = ["Time (s), " + lines[head]] + [
        f"{0.001 * k:.3f}, {ln}" for k, ln in enumerate(lines[head + 1 :]) if ln.strip()
    ]
    narrow = (SERIES / "ferro_100mVs.txt").read_bytes()
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.file_uploader[0].set_value(
        [("wide_200mVs.csv", "\n".join(wide).encode(), "text/csv"),
         ("narrow_100mVs.txt", narrow, "text/plain")]
    ).run()  # fmt: skip
    assert not at.exception
    assert any(e.value.startswith("narrow_100mVs.txt: has 2 columns") for e in at.error)
    assert not any(b.label == "Fit" for b in at.button)
    assert not at.get("data_editor")


def _frame(cols: dict):
    import pandas as pd

    return pd.DataFrame(cols)


def test_check_files_names_each_failing_file():
    """A header naming another quantity, a charge or another unit blocks every fit;
    NaN, a still potential or a backwards time leave that file out; magnitude and an
    inverted loop warn. Every message names its file."""
    from app_parts.fit_tab import check_files

    E = np.concatenate([np.linspace(-0.2, 0.4, 60), np.linspace(0.4, -0.2, 60)])
    i = 1e-6 * np.gradient(E)  # charging current: sign of dE/dt, the IUPAC loop
    ok = _frame({"Potential (V)": E, "Current (µA)": i * 1e6})
    cols = list(ok.columns)
    mapping = {"potential": 0, "current": 1, "time": None, "unit": "µA"}

    def run(df, technique="CV", columns=mapping):
        return check_files([("a.txt", b"", ok), ("b.txt", b"", df)], cols, columns, technique)

    assert run(ok) == ([], {}, [])
    errs, _, _ = run(_frame({"Potential (V)": E, "Time (s)": i}))
    assert errs and errs[0].startswith("b.txt: column 2 is 'Time (s)' here (a time)")
    errs, _, _ = run(_frame({"Potential (V)": E, "WE(1).Charge (C)": i}))
    assert errs and errs[0].startswith("b.txt: column 2 is 'WE(1).Charge (C)' here (a charge)")
    errs, _, _ = run(_frame({"Potential (V)": E, "Current (mA)": i}))
    assert errs and "is in mA, a.txt's in µA" in errs[0]
    nan = _frame({"Potential (V)": E, "Current (µA)": np.where(E > 0.3, np.nan, i)})
    assert run(nan)[:2] == ([], {"b.txt": "column 'Current (µA)' has 20 values that are not "
                                          "numbers"})  # fmt: skip
    _, out, _ = run(_frame({"Potential (V)": 0 * E, "Current (µA)": i}))
    assert "does not move" in out["b.txt"]
    _, out, _ = run(ok.iloc[:5])  # a stopped scan: left out, the others still fit
    assert out == {"b.txt": "has 5 points; a fit needs at least 10"}
    timed = {**mapping, "time": 2}
    ok_t = ok.assign(**{"Time (s)": np.arange(E.size) * 0.01})
    back = ok_t.assign(**{"Time (s)": np.arange(E.size)[::-1] * 0.01})
    _, out, _ = check_files([("a.txt", b"", ok_t), ("b.txt", b"", back)], list(ok_t.columns),
                            timed, "CV")  # fmt: skip
    assert out == {"b.txt": "its time column 'Time (s)' runs backwards: is it the time?"}
    _, _, warns = run(_frame({"Potential (V)": E, "Current (µA)": i * 1e16}))
    assert any(w.startswith("b.txt: largest |I|") for w in warns)
    _, _, warns = run(_frame({"Potential (V)": E, "Current (µA)": -i * 1e6}))
    assert any("one way in a.txt and the other way in b.txt" in w for w in warns)
    # Polarity never blocks, and an LSV (no loop) is not judged.
    assert run(_frame({"Potential (V)": E[:60], "Current (µA)": -i[:60] * 1e6}), "LSV") == (
        [], {}, [])  # fmt: skip
    # CA: eight points carry a Cottrell fit (D and background), ten are the CV floor.
    t = np.linspace(0.1, 1, 8)
    ca = _frame({"Time (s)": t, "Current (A)": 1e-5 / np.sqrt(t)})
    ca_map = {"potential": None, "current": 1, "time": 0, "unit": "A"}
    assert check_files([("s.csv", b"", ca)], list(ca.columns), ca_map, "CA") == ([], {}, [])


def test_an_unusable_file_is_left_out_and_the_rest_is_fitted():
    """A short file (a stopped scan) is named and left out; the
    complete one still reaches the waveform table and the Fit button."""
    raw = (SERIES / "ferro_200mVs.txt").read_bytes()
    short = b"Potential/V, Current/\xc2\xb5A\n0.1, 1\n0.2, 2\n0.3, 3\n"
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.file_uploader[0].set_value(
        [("ferro_200mVs.txt", raw, "text/plain"), ("stopped.txt", short, "text/plain")]
    ).run()
    assert not at.exception
    assert any(e.value.startswith("stopped.txt: has 3 points") for e in at.error)
    assert list(at.get("data_editor")[0].value["file"]) == ["ferro_200mVs.txt"]
    assert any(b.label == "Fit" for b in at.button)


def test_loop_orientation_signs():
    """Capacitor: positive (IUPAC); negated: negative; resistor: ~0; no loop: None. Cycle
    count does not change the score."""
    from app_parts.fit_tab import loop_orientation

    E = np.concatenate([np.linspace(0, 1, 200), np.linspace(1, 0, 200)])
    cap = np.sign(np.gradient(E))
    s1 = loop_orientation(E, cap)
    assert s1 > 0.5 and loop_orientation(E, -cap) == pytest.approx(-s1)
    assert loop_orientation(np.tile(E, 3), np.tile(cap, 3)) == pytest.approx(s1, rel=0.02)
    assert abs(loop_orientation(E, 2.0 * E)) < 1e-9  # trapezoid: a resistor has no loop
    assert loop_orientation(E[:200], cap[:200]) is None


def test_unique_name_suffixes_repeats():
    """A repeated upload name gets (2), (3)... instead of replacing the first file."""
    from app_parts.fit_tab import unique_name

    assert unique_name("a.txt", []) == "a.txt"
    assert unique_name("a.txt", ["a.txt"]) == "a.txt (2)"
    assert unique_name("a.txt", ["a.txt", "a.txt (2)"]) == "a.txt (3)"


# ------------------------------------------------------------------ display units
def _chart_titles(at, field: str) -> tuple[str, str]:
    """(x title, y title) of the first chart whose y field is `field`."""
    for c in at.get("vega_lite_chart"):
        spec = json.loads(c.proto.spec)
        enc = spec.get("encoding", {})
        if enc.get("y", {}).get("field") == field:
            return enc["x"]["title"], enc["y"]["title"]
    raise AssertionError(f"no chart plots {field}")


def test_simulate_titles_and_manifest_follow_the_display_choices(monkeypatch):
    """The axes read "I / µA" and show the reference; US marks the current axis; the
    manifest records reference, sign and units shown; the CSV stays SI and IUPAC."""
    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    assert not at.exception and not at.error
    assert _chart_titles(at, "current_A") == ("E / V (reference unspecified)", "I / µA")
    man = json.loads(downloads["Manifest (JSON)"])
    assert man["display"]["reference_electrode"] == "unspecified"
    assert man["display"]["units_shown"] == {"current": "µA"}
    csv_iupac = downloads["Curve (CSV)"]

    at.sidebar.text_input(key="display_reference").set_value("Ag/AgCl (3 M KCl)").run()
    at.sidebar.radio(key="display_sign").set_value("us").run()
    assert not at.exception and not at.error
    assert _chart_titles(at, "current_A") == (
        "E / V vs Ag/AgCl (3 M KCl)", "I / µA (cathodic positive)"
    )  # fmt: skip
    man = json.loads(downloads["Manifest (JSON)"])
    assert man["display"]["reference_electrode"] == "Ag/AgCl (3 M KCl)"
    assert man["display"]["sign_convention"] == "Cathodic positive (US)"
    assert man["units"]["current"] == "A, IUPAC (anodic positive)"
    assert downloads["Curve (CSV)"] == csv_iupac  # display only: the export is unchanged


def test_sanity_check_reads_in_units_and_chips_only_where_exact():
    """The closed form in µA with the deviation in %; the agree mark on a planar
    Nernstian E, none on EC, where the deviation is physics, not error."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    (m,) = at.metric
    assert m.value.endswith(" µA") and m.delta.endswith(" %)")
    assert any(":green-background[agrees]" in x.value for x in at.markdown)
    ref, sim = metric_values(at)[m.label]
    assert sim == pytest.approx(ref, rel=0.02)
    at.sidebar.selectbox[0].set_value("EC").run()
    assert not at.exception and not at.error
    assert at.metric  # the number is still shown
    assert not any("-background[" in x.value for x in at.markdown)


def test_series_plots_read_in_si_prefixes_and_the_manifest_says_so(monkeypatch):
    """The series curves and the |i_p| diagnostic carry units; magnitudes keep their
    sign under the US convention; the manifest records what was shown."""
    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.radio(key="display_sign").set_value("us").run()
    at.button(key="series_run").click().run()
    assert not at.exception and not at.error
    x, y = _chart_titles(at, "current_A")
    assert x == "E / V (reference unspecified)" and y.endswith("A (cathodic positive)")
    _, ip_title = _chart_titles(at, "y")
    assert re.fullmatch(r"\|i_p\| / (µ|m|n)A", ip_title)  # a magnitude: no sign note
    man = json.loads(downloads["Manifest (JSON)"])
    assert man["display"]["sign_convention"] == "Cathodic positive (US)"
    assert man["display"]["units_shown"]["diagnostic_y"] == ip_title


def test_fit_plot_titles_follow_the_display_choices(monkeypatch):
    """On the Fit plot: reference and unit on the axes, recorded in the manifest;
    the curves CSV stays in A with the IUPAC sign."""
    import io as _io

    import pandas as pd

    downloads = capture_downloads(monkeypatch)
    raw = (SERIES / "ferro_200mVs.txt").read_bytes()
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.text_input(key="display_reference").set_value("SCE").run()
    at.file_uploader[0].set_value([("ferro_200mVs.txt", raw, "text/plain")]).run()
    _fit_cdl_only(at)
    spec = next(
        json.loads(c.proto.spec)
        for c in at.get("vega_lite_chart")
        if '"scan_rate_V_s"' in c.proto.spec
    )
    enc = spec["layer"][0]["encoding"]
    assert enc["x"]["title"] == "E / V vs SCE"
    assert re.fullmatch(r"I / (µ|m|n)A", enc["y"]["title"])
    man = json.loads(downloads["Fit manifest (JSON)"])
    assert man["display"]["reference_electrode"] == "SCE"
    assert man["display"]["units_shown"]["current"] == enc["y"]["title"].split(" / ")[1]
    curves = pd.read_csv(_io.StringIO(downloads["Measured + fitted curves (CSV)"]))
    measured = at.session_state["last_fit"][0].sweeps[0].measured_A
    got = curves.loc[curves["curve"] == "measured", "current_A"].to_numpy()
    assert got == pytest.approx(measured)  # SI amperes, IUPAC: the display does not leak


# ------------------------------------------------------------------ residuals
def _chart_data(at, field: str, layer_name: str | None = None):
    """(layer, its data, whole spec) of the first chart that plots `field` on y; with
    `layer_name`, only the DataFrame of that named dataset of the same chart."""
    import pyarrow as pa

    for c in at.get("vega_lite_chart"):
        if f'"{field}"' not in c.proto.spec:
            continue
        spec = json.loads(c.proto.spec)
        frames = {d.name: pa.ipc.open_stream(d.data.data).read_pandas() for d in c.proto.datasets}
        if layer_name is not None:
            return frames[layer_name]
        for layer in spec.get("layer", [spec]):
            if layer.get("encoding", {}).get("y", {}).get("field") == field:
                return layer, frames[layer["data"]["name"]], spec
    raise AssertionError(f"no chart plots {field}")


def test_fit_residuals_are_measured_minus_fit_with_the_window_shaded(monkeypatch):
    """The residual plot holds measured − fit of every point in one SI prefix, shades
    the fit window, follows the display sign, offers residuals relative to each file's
    largest |I| in the window, and the manifest records the unit shown."""
    downloads = capture_downloads(monkeypatch)
    raw = (SERIES / "ferro_200mVs.txt").read_bytes()
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.file_uploader[0].set_value([("ferro_200mVs.txt", raw, "text/plain")]).run()
    for k in (1, 2):  # the same window on both segments: one shaded band
        at.number_input(key=f"fit_seg_lo_{k}").set_value(-0.2).run()
        # Below the anodic peak (0.149 V): the in-window max |I| differs from the sweep's
        at.number_input(key=f"fit_seg_hi_{k}").set_value(0.1).run()
    _fit_cdl_only(at)
    (sf,) = at.session_state["last_fit"][0].sweeps
    truth = np.asarray(sf.measured_A) - np.asarray(sf.simulated_A)
    assert np.ptp(truth) > 0  # a C_dl-only fit leaves the faradaic wave in the residual

    layer, data, spec = _chart_data(at, "residual_shown")
    unit = layer["encoding"]["y"]["title"].split(" / ")[-1]
    assert layer["encoding"]["y"]["title"] == f"(I_meas − I_fit) / {unit}"
    assert layer["encoding"]["x"]["title"] == "E / V (reference unspecified)"
    data = data.sort_values("idx")
    np.testing.assert_allclose(data["residual_shown"] * _si(f"1 {unit}"), truth, rtol=1e-9)
    np.testing.assert_allclose(data["residual_A"], truth, rtol=1e-12)  # SI kept alongside
    band = next(lay for lay in spec["layer"] if lay["mark"]["type"] == "rect")
    assert band["encoding"]["x"]["title"] == layer["encoding"]["x"]["title"]  # no "E, lo"
    bounds = _chart_data(at, "residual_shown", layer_name=band["data"]["name"])
    assert (bounds["lo"].item(), bounds["hi"].item()) == (-0.2, 0.1)
    assert any("Shaded: the fit windows" in c.value for c in at.caption)
    man = json.loads(downloads["Fit manifest (JSON)"])
    assert man["display"]["units_shown"]["residual"] == unit

    at.toggle(key="fit_resid_relative").set_value(True).run()
    layer, data, _ = _chart_data(at, "residual_shown")
    assert layer["encoding"]["y"]["title"] == "(I_meas − I_fit) / max |I_meas| / %"
    E, meas = np.asarray(sf.potential), np.asarray(sf.measured_A)
    scale = np.abs(meas[(E >= -0.2) & (E <= 0.1)]).max()  # inside the window only
    assert scale < 0.9 * np.abs(meas).max()  # so a whole-sweep scale would fail below
    np.testing.assert_allclose(data.sort_values("idx")["residual_shown"], truth / scale * 100,
                               rtol=1e-9)  # fmt: skip

    at.sidebar.radio(key="display_sign").set_value("us").run()
    assert not at.exception and not at.error
    layer, data, _ = _chart_data(at, "residual_shown")
    assert layer["encoding"]["y"]["title"].endswith("% (cathodic positive)")
    np.testing.assert_allclose(data.sort_values("idx")["residual_shown"], -truth / scale * 100,
                               rtol=1e-9)  # fmt: skip


def test_ca_fit_residuals_show_what_cottrell_leaves(monkeypatch):
    """On CA: |I| − the Cottrell model against t. On Cottrell plus a ripple, what
    remains is the ripple less its projection on the model; the manifest records the unit."""
    downloads = capture_downloads(monkeypatch)
    t = np.linspace(0.01, 2.0, 400)
    ripple = 1e-8 * np.sin(37 * t)
    i = -(1.018e-5 / np.sqrt(t) + ripple)  # cathodic step, IUPAC sign
    # Times to 1e-10 s: at t = 10 ms a 5 µs rounding moves I by ~2.5e-8 A, more than the ripple
    text = "Time (s), Current (A)\n" + "".join(f"{a:.10f}, {b:.9e}\n" for a, b in zip(t, i))
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    next(s for s in at.sidebar.selectbox if s.label == "Technique").set_value("CA").run()
    at.file_uploader[0].set_value([("step.csv", text.encode(), "text/csv")]).run()
    next(b for b in at.button if b.label == "Fit Cottrell").click().run()
    assert not at.exception and not at.error
    layer, data, _ = _chart_data(at, "residual_A")
    unit = layer["encoding"]["y"]["title"].split(" / ")[-1]
    assert layer["encoding"]["y"]["title"] == f"(|I|_meas − |I|_fit) / {unit}"
    assert layer["encoding"]["x"]["title"] == "t / s"
    res = data.sort_values("idx")["residual_A"].to_numpy() * _si(f"1 {unit}")
    # Cottrell + background is linear in √D and I_bg: the fit removes the ripple's
    # least-squares projection on (t^-½, 1), and the residual is the rest of it.
    basis = np.column_stack([1 / np.sqrt(t), np.ones_like(t)])
    expected = ripple - basis @ np.linalg.lstsq(basis, ripple, rcond=None)[0]
    np.testing.assert_allclose(res, expected, atol=1e-11)
    man = json.loads(downloads["Fit manifest (JSON)"])
    assert man["display"]["units_shown"]["residual"] == unit


def test_relative_residuals_of_an_all_zero_window_use_the_fits_fallback_scale():
    """A file whose window reads zero current is weighted by 1 A in
    fit._prepare; its relative residual must follow, not turn NaN and vanish."""
    from app_parts.fit_cv import residual_frame
    from echemlab.fit import SweepFit

    E = np.linspace(-0.2, 0.4, 61)
    meas = np.where(E > 0.2, 1e-6, 0.0)  # zero inside the window [-0.2, 0.1]
    sim = np.full_like(E, 2e-9)
    sf = SweepFit("flat.txt", 0.1, E, meas, sim, 0.0, 0.0, 0.0, 0.0)
    frame = residual_frame([sf], window=(0.1, -0.2))  # reversed bounds are a window too
    assert frame["in_window"].sum() == int(((E >= -0.2) & (E <= 0.1)).sum())
    np.testing.assert_allclose(frame["relative"], meas - sim)  # / 1 A
    np.testing.assert_allclose(frame["residual_A"], meas - sim)


# ------------------------------------------------------------------ figure export
def test_simulate_figure_downloads_in_the_chosen_format_and_leaves_the_csv_alone(monkeypatch):
    """An SVG that parses and carries the axis titles of the plot; PNG and PDF on
    request; the curve CSV is byte-identical whatever figure is asked for."""
    import xml.etree.ElementTree as ET

    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    assert not at.exception and not at.error
    csv = downloads["Curve (CSV)"]
    x_title, y_title = _chart_titles(at, "current_A")
    svg = downloads["Figure (SVG)"]
    texts = [
        "".join(t.itertext()) for t in ET.fromstring(svg).iter("{http://www.w3.org/2000/svg}text")
    ]
    assert x_title in texts and y_title in texts
    assert '"data": "simulation.csv"' in svg
    for fmt, head in (("PNG", b"\x89PNG"), ("PDF", b"%PDF")):
        at.sidebar.selectbox(key="figure_format").set_value(fmt).run()
        assert not at.exception and not at.error
        assert downloads[f"Figure ({fmt})"].startswith(head)
        assert downloads["Curve (CSV)"] == csv


def test_fit_and_residual_figures_are_offered_with_the_fit(monkeypatch):
    """On the Fit tab: fit and residual figures carry the on-screen axis titles."""
    import xml.etree.ElementTree as ET

    downloads = capture_downloads(monkeypatch)
    raw = (SERIES / "ferro_200mVs.txt").read_bytes()
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.file_uploader[0].set_value([("ferro_200mVs.txt", raw, "text/plain")]).run()
    _fit_cdl_only(at)
    layer, _, _ = _chart_data(at, "residual_shown")

    def texts(svg):
        return [
            "".join(t.itertext())
            for t in ET.fromstring(svg).iter("{http://www.w3.org/2000/svg}text")
        ]

    assert layer["encoding"]["y"]["title"] in texts(downloads["Residuals figure (SVG)"])
    fit_texts = texts(downloads["Fit figure (SVG)"])
    # one file keeps its name in the legend, as on screen
    assert "E / V (reference unspecified)" in fit_texts and "ferro_200mVs.txt" in fit_texts


def test_series_figure_shares_the_screen_titles_and_prefix(monkeypatch):
    """On Series: the curves figure carries the overlay's axis titles (one prefix,
    chosen from every point on both) and a legend of the swept values."""
    import xml.etree.ElementTree as ET

    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.button(key="series_run").click().run()
    assert not at.exception and not at.error
    x_title, y_title = _chart_titles(at, "current_A")
    svg = downloads["Curves figure (SVG)"]
    texts = [
        "".join(t.itertext()) for t in ET.fromstring(svg).iter("{http://www.w3.org/2000/svg}text")
    ]
    assert x_title in texts and y_title in texts
    assert '"data": "series_curves.csv"' in svg


# --- layout, sidebar and first screen -----------------------------------------------------

SOLUTION_KIND = "Solution"
SURFACE_KIND = "Surface-confined"


def _walk(node):
    """Every node of an AppTest element tree, depth first, in page order."""
    yield node
    for child in getattr(node, "children", {}).values():
        yield from _walk(child)


def _summary(at) -> str:
    """The one-line state summary (the first caption of the main area)."""
    return at.main.caption[0].value


@pytest.mark.slow
def test_soft_potato_notice_only_under_a_result_it_computed():
    """No Soft Potato footer or pointer on any page. Its notice, word for word, with its
    BibTeX, would sit under a result Soft Potato computed (inside the tabs) and nowhere
    else: no page has one now (the cross-check page, which had, is retired); a surface or
    mixed page cites its own papers at its foot."""
    from app_parts.about import softpotato_text
    from echemlab import SOFTPOTATO_CITATION

    pages = {"native": AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()}
    draft = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    draft.sidebar.selectbox(key="sol_mechanism").set_value("Custom (builder)").run()
    pages["draft"] = draft
    for kind in (SURFACE_KIND, MIXED_KIND):
        page = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
        page.segmented_control(key="model_kind").set_value(kind).run()
        pages[kind] = page
    for name, page in pages.items():
        assert not page.exception, name
        top = list(page.main.children.values())
        kinds = [getattr(c, "type", None) for c in top]
        assert kinds[0] == "title" and kinds[1] == "flex_container", (name, kinds[:3])
        # no pointer line under the title any more: the summary, the form, the tabs
        assert not any("Soft Potato" in m.value for m in page.main.markdown[:1]), name
        tabs = kinds.index("tab_container")
        inside = [i.value for i in _walk(top[tabs]) if type(i).__name__ == "Info"]
        after = [i.value for c in top[tabs + 1 :] for i in _walk(c) if type(i).__name__ == "Info"]
        assert not any(SOFTPOTATO_CITATION in v for v in after), name  # no footer
        bib = [b for b in page.get("download_button") if b.label == "BibTeX (Soft Potato)"]
        assert softpotato_text() not in inside, name
        assert not any(SOFTPOTATO_CITATION in i.value for i in page.info), name
        assert not bib, name
        if name in (SURFACE_KIND, MIXED_KIND):  # the papers its module implements
            assert "divider" in kinds[tabs:], name
            assert any("Cite the papers whose equations it implements" in v for v in after)
        else:
            assert "divider" not in kinds[tabs:], name


def test_about_tab_credits_echem_lab_first():
    """About opens with echem-lab's approved wording and its citation; Soft Potato
    keeps one acknowledgement line, after them."""
    from echemlab import ECHEMLAB_ACKNOWLEDGEMENT, ECHEMLAB_CITATION, ECHEMLAB_CREDIT

    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    text = "\n".join(m.value for m in at.main.markdown)
    credit, cite = text.find(ECHEMLAB_CREDIT), text.find(ECHEMLAB_CITATION)
    ack = text.find(ECHEMLAB_ACKNOWLEDGEMENT)
    assert 0 <= credit < cite < ack, (credit, cite, ack)
    assert any(c.value.startswith("@software{delcampo_echemlab") for c in at.main.code)


def test_model_kind_is_a_main_area_control_and_cannot_be_cleared():
    """The kind is chosen above the page, not in the sidebar; clicking the selected
    option again (None) keeps the kind instead of leaving the page without one."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    control = at.segmented_control(key="model_kind")
    assert control.value == SOLUTION_KIND
    assert not [r for r in at.sidebar.radio if r.key == "model_kind"]
    at.segmented_control(key="model_kind").set_value(SURFACE_KIND).run()
    at.segmented_control(key="model_kind").set_value(None).run()
    assert not at.exception
    assert at.session_state["model_kind"] == SURFACE_KIND
    assert _summary(at).startswith("Surface · ")


@pytest.mark.slow
def test_switching_model_kind_and_back_keeps_each_kinds_inputs():
    """A trip to the other kind does not reset the form (Streamlit drops the state of
    a widget that a run does not draw; held() keeps a copy)."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox(key="sol_mechanism").set_value("EC").run()
    at.sidebar.radio(key="sol_kinetics").set_value("butler_volmer").run()
    at.sidebar.number_input(key="sol_E0").set_value(0.123).run()
    at.sidebar.number_input(key="sol_Dox").set_value(1.2e-5).run()
    at.sidebar.selectbox(key="sol_technique").set_value("LSV").run()
    at.sidebar.number_input(key="disc_radius").set_value(2.0).run()
    at.sidebar.radio(key="numerics_preset").set_value("Strict").run()
    at.segmented_control(key="model_kind").set_value(SURFACE_KIND).run()
    at.sidebar.number_input(key="s_ET1.E0").set_value(0.321).run()
    at.sidebar.selectbox(key="s_technique").set_value("LSV").run()
    at.segmented_control(key="model_kind").set_value(MIXED_KIND).run()
    at.sidebar.number_input(key="m_rate").set_value(0.5).run()
    at.segmented_control(key="model_kind").set_value(SOLUTION_KIND).run()
    assert not at.exception
    assert at.sidebar.selectbox(key="sol_mechanism").value == "EC"
    assert at.sidebar.radio(key="sol_kinetics").value == "butler_volmer"
    assert at.sidebar.number_input(key="sol_E0").value == pytest.approx(0.123)
    assert at.sidebar.number_input(key="sol_Dox").value == pytest.approx(1.2e-5)
    assert at.sidebar.selectbox(key="sol_technique").value == "LSV"
    assert at.sidebar.number_input(key="disc_radius").value == pytest.approx(2.0)
    assert at.sidebar.radio(key="numerics_preset").value == "Strict"
    assert _summary(at).startswith("EC · Butler–Volmer · planar disc r = 2 mm · LSV 0.5 →")
    at.segmented_control(key="model_kind").set_value(SURFACE_KIND).run()
    assert at.sidebar.number_input(key="s_ET1.E0").value == pytest.approx(0.321)
    assert at.sidebar.selectbox(key="s_technique").value == "LSV"
    at.segmented_control(key="model_kind").set_value(MIXED_KIND).run()
    assert at.sidebar.number_input(key="m_rate").value == pytest.approx(0.5)
    assert at.sidebar.radio(key="numerics_preset").value == "Strict"  # shared with Solution


@pytest.mark.slow
def test_builder_tables_and_ph_survive_a_trip_to_another_model_kind():
    """The builder's editors restart from the tables they last returned and the pH they
    last had, not from the template, after a trip to Surface."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox(key="sol_mechanism").set_value("Custom (builder)").run()
    v = at.session_state["tpl_version"]
    at.checkbox(key=f"ph_on{v}").check().run()
    at.number_input(key=f"ph{v}").set_value(4.5).run()
    at.segmented_control(key="model_kind").set_value(SURFACE_KIND).run()
    # An edit the species editor returned before the trip (AppTest cannot type into a
    # data_editor): what the builder holds is what it must restart from.
    at.session_state["tables_held"]["tables"][0].loc[0, "D (cm²/s)"] = 3.3e-5
    at.segmented_control(key="model_kind").set_value(SOLUTION_KIND).run()
    assert not at.exception
    w = at.session_state["tpl_version"]
    assert w == v + 1  # new editor keys: the old ones' state is gone
    assert at.checkbox(key=f"ph_on{w}").value is True
    assert at.number_input(key=f"ph{w}").value == pytest.approx(4.5)
    species = at.session_state["tables_held"]["tables"][0]
    assert species.loc[0, "D (cm²/s)"] == pytest.approx(3.3e-5)
    assert _summary(at).startswith("ECE (builder) · ")
    # The ECE entry has tables of its own: Custom's edits are not in them
    at.sidebar.selectbox(key="sol_mechanism").set_value("ECE").run()
    fresh = at.session_state["tables_held"]["tables"][0]
    assert fresh.loc[0, "D (cm²/s)"] == TEMPLATES["ECE"]().species[0].D_cm2_s


def test_summary_line_matches_the_inputs():
    """The main-area summary says what the (possibly collapsed) sidebar holds."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    assert _summary(at) == (
        "E · Nernstian · planar disc r = 1.5 mm · CV 0.5 → -0.5 V at 0.1 V/s · echem-lab native"
    )
    at.sidebar.selectbox(key="sol_geometry").set_value("cylinder").run()
    at.sidebar.number_input(key="sol_radius_um").set_value(12.5).run()
    at.sidebar.selectbox(key="sol_technique").set_value("CA").run()
    at.sidebar.number_input(key="sol_Ru").set_value(50.0).run()
    assert _summary(at) == (
        "E · Nernstian · cylinder r = 12.5 µm, 1 mm long · CA 0.5 → -0.5 V for 2 s · "
        "R_u 50 Ω · echem-lab native"
    )


def test_summary_text_pieces():
    """Electrode and programme in a few words, every technique and planar form."""
    from app_parts.sidebar import _electrode_text, _wave_text
    from echemlab.params import Electrode

    assert _electrode_text(Electrode(geometry="planar", area_mm2=7.07)) == "planar 7.07 mm²"
    assert _electrode_text(Electrode(geometry="sphere", radius_um=5)) == "sphere r = 5 µm"
    three = Waveform(E_start=0.0, E_vertex=0.5, E_vertex2=-0.5, scan_rate_V_s=0.05)
    assert _wave_text(three) == "CV 0 → 0.5 → -0.5 → 0 V at 0.05 V/s"
    cycles = Waveform(E_start=0.5, E_vertex=-0.5, n_cycles=3)
    assert _wave_text(cycles) == "CV 0.5 → -0.5 → 0.5 V at 0.1 V/s, 3 cycles"
    lsv = Waveform(technique="LSV", E_start=0.5, E_vertex=-0.5, n_cycles=3)
    assert _wave_text(lsv) == "LSV 0.5 → -0.5 V at 0.1 V/s"


def test_scientific_fields_show_every_digit():
    """Constants that span decades use one format, %.3e, on a row of their own."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.radio(key="sol_kinetics").set_value("butler_volmer").run()
    for key in ("sol_Dox", "sol_Dred", "sol_k0"):
        assert at.sidebar.number_input(key=key).proto.format == "%.3e"
    assert at.sidebar.number_input(key="sol_E0").proto.format == "%.3f"


@pytest.mark.slow
def test_summary_line_of_a_mixed_model_names_its_r_u():
    """A mixed model's R_u is set in its own form, below the summary
    slot; the summary is written once the form has built the model, so it is not left out."""
    from dataclasses import replace as _replace

    at = mixed_app(_replace(mixed_model(), Ru_ohm=25.0))
    assert not at.exception
    assert _summary(at) == (
        "Mixed surface–solution · planar disc r = 1.5 mm · CV -0.2 → 0.9 V at 0.1 V/s · "
        "R_u 25 Ω · echem-lab native"
    )


# ------------------------------------------------------------------ steps, example data


def _steps(at: AppTest) -> dict[int, str]:
    """{step number: its header line} of the Fit tab's numbered steps."""
    out = {}
    for m in at.markdown:
        found = re.match(r"#### (\d) · (.*)", m.value, re.DOTALL)
        if found:
            out[int(found.group(1))] = found.group(2)
    return out


def _load_example(at: AppTest) -> AppTest:
    """Press the empty state's example button."""
    next(b for b in at.button if b.label == "Load the synthetic scan-rate series").click().run()
    assert not at.exception and not at.error
    return at


@pytest.mark.slow
def test_fit_tab_walks_the_five_steps_on_the_example_data(monkeypatch):
    """The example fills step 1, the optional steps say so, Fit is ready, Results
    turn from 'no fit yet' to done and to stale; the manifest marks the data synthetic."""
    from app_parts.fit_tab import EXAMPLE_ORIGIN

    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    steps = _steps(at)
    assert list(steps) == [1] and ":gray[○]" in steps[1]  # empty state: data to do
    _load_example(at)
    steps = _steps(at)
    assert list(steps) == [1, 2, 3, 4, 5]
    assert steps[1].startswith("Data :green[✓]") and "5 files · current in µA" in steps[1]
    assert "synthetic example" in steps[1] and "no blank" in steps[1]
    assert steps[2].startswith("Diagnose (optional) :gray[–]")
    assert steps[3].startswith("What to fit :green[✓]") and "every segment" in steps[3]
    assert steps[4].startswith("Fit :green[✓]") and "current read in µA" in steps[4]
    assert "no fit yet" in steps[5]
    assert any("Synthetic example, not measured data" in i.value for i in at.info)
    assert sorted(at.get("data_editor")[0].value["file"]) == sorted(
        p.name for p in SERIES.glob("*.txt")
    )
    # step 3 says what is fitted, and blocks on an empty choice
    at.checkbox(key="fit_seg_use_2").uncheck().run()
    assert _steps(at)[3].startswith("What to fit :green[✓]") and "segment 1" in _steps(at)[3]
    at.checkbox(key="fit_seg_use_1").uncheck().run()
    assert _steps(at)[3].startswith("What to fit :red[✗]") and _steps(at)[4].startswith(
        "Fit :red[✗]"
    )
    at.checkbox(key="fit_seg_use_1").check().run()
    at.checkbox(key="fit_seg_use_2").check().run()
    assert not at.error
    # step 4 blocked without parameters, ready again with one
    next(m for m in at.multiselect if m.label == "Parameters to fit").set_value([]).run()
    assert _steps(at)[4].startswith("Fit :red[✗]")
    _fit_cdl_only(at)
    steps = _steps(at)
    assert steps[5].startswith("Results :green[✓]") and "5 files" in steps[5]
    man = json.loads(downloads["Fit manifest (JSON)"])
    assert len(man["data"]) == 5
    assert all(d["origin"] == EXAMPLE_ORIGIN for d in man["data"])
    # a changed input: step 5 says its result is stale, and hides it
    next(s for s in at.selectbox if s.label.startswith("Current unit")).set_value("mA").run()
    assert _steps(at)[5].startswith("Results :orange[⚠]") and _stale(at) and not _shown(at)
    # removing the example returns to the empty state
    next(b for b in at.button if b.label == "Remove the example").click().run()
    assert list(_steps(at)) == [1] and not at.get("data_editor")


def test_an_upload_replaces_the_example():
    """The example stands in only while nothing is uploaded; an upload replaces it."""
    at = _load_example(AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run())
    raw = (SERIES / "ferro_200mVs.txt").read_bytes()
    at.file_uploader[0].set_value([("mine.txt", raw, "text/plain")]).run()
    assert list(at.get("data_editor")[0].value["file"]) == ["mine.txt"]
    assert "synthetic example" not in _steps(at)[1]
    assert not any("Synthetic example" in i.value for i in at.info)
    # and the example does not come back when the upload is removed
    at.file_uploader[0].set_value([]).run()
    assert not at.get("data_editor") and any(
        b.label == "Load the synthetic scan-rate series" for b in at.button
    )


def test_waveform_edits_are_kept_by_file_name():
    """Ticks and edits belong to a file, not to a row position; a changed
    file (other bytes) drops them; only differences from the detected row are stored."""
    from app_parts.fit_cv import apply_waveform_edits, record_waveform_edits

    a = {"use": True, "file": "a", "from": "header", "scan rate (V/s)": 0.1, "E_vertex2 (V)": None}
    b = {"use": True, "file": "b", "from": "header", "scan rate (V/s)": 0.2, "E_vertex2 (V)": None}
    shas = {"a": "1", "b": "2"}
    edits = {}
    edited = [{**a, "use": False, "E_vertex2 (V)": math.nan}, {**b, "scan rate (V/s)": 0.25}]
    record_waveform_edits(pd.DataFrame(edited), [a, b], shas, edits)
    # NaN against None is not an edit; the untick and the rate are
    assert edits == {"a": ("1", {"use": False}), "b": ("2", {"scan rate (V/s)": 0.25})}
    # another list, other order: each file finds its own edits
    c = {**a, "file": "c"}
    out = apply_waveform_edits([b, c, a], {**shas, "c": "3"}, edits)
    assert [r["scan rate (V/s)"] for r in out] == [0.25, 0.1, 0.1]
    assert [r["use"] for r in out] == [True, True, False]
    # other bytes under the same name: the edits do not apply
    assert apply_waveform_edits([a], {"a": "changed"}, edits)[0]["use"] is True
    # an edit undone is forgotten
    record_waveform_edits(pd.DataFrame([a]), [a], shas, edits)
    assert "a" not in edits and "b" in edits


def test_waveform_edits_of_a_hidden_column_wait_for_it():
    """CV → LSV hides E_vertex2; its edit must not be dropped."""
    from app_parts.fit_cv import apply_waveform_edits, record_waveform_edits

    cv = {"use": True, "file": "a", "from": "header", "E_vertex (V)": -0.2, "E_vertex2 (V)": None}
    lsv = {k: v for k, v in cv.items() if k != "E_vertex2 (V)"}
    edits = {}
    record_waveform_edits(pd.DataFrame([{**cv, "E_vertex2 (V)": 0.8}]), [cv], {"a": "1"}, edits)
    # the LSV table: the vertex edited, E_vertex2 not shown
    record_waveform_edits(pd.DataFrame([{**lsv, "E_vertex (V)": -0.3}]), [lsv], {"a": "1"}, edits)
    assert edits["a"][1] == {"E_vertex2 (V)": 0.8, "E_vertex (V)": -0.3}
    back = apply_waveform_edits([cv], {"a": "1"}, edits)[0]
    assert back["E_vertex2 (V)"] == 0.8 and back["E_vertex (V)"] == -0.3


def test_waveform_editor_is_a_new_widget_when_a_default_changes():
    """The editor's positional cells must not outlive a changed
    default (the sidebar's pH), or they replay an edit the store has discarded."""
    from app_parts.fit_cv import waveform_editor_key

    row = {"use": True, "file": "a", "from": "sidebar", "pH": 7.0}
    key = waveform_editor_key([row], {"a": "1"})
    assert key == waveform_editor_key([dict(row)], {"a": "1"})  # stable across reruns
    assert key != waveform_editor_key([{**row, "pH": 8.0}], {"a": "1"})
    assert key != waveform_editor_key([row], {"a": "2"})
    assert key != waveform_editor_key([row, {**row, "file": "b"}], {"a": "1", "b": "1"})


@pytest.mark.slow
def test_the_example_and_an_upload_of_the_same_bytes_are_different_inputs(monkeypatch):
    """A fit of uploaded copies of the example files is stale once
    the example replaces them (the records differ by their origin); fit.yaml says when it
    was set up on the example."""
    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    ups = [(p.name, p.read_bytes(), "text/plain") for p in sorted(SERIES.glob("*.txt"))]
    at.file_uploader[0].set_value(ups).run()
    assert "synthetic" not in downloads["Export config (fit.yaml)"]
    _fit_cdl_only(at)
    assert _shown(at) and "origin" not in at.session_state["last_fit"][4][0]
    at.file_uploader[0].set_value([]).run()
    _load_example(at)
    assert _stale(at) and not _shown(at)
    assert downloads["Export config (fit.yaml)"].startswith("# Set up on the synthetic example")


def test_waveform_edits_survive_a_new_upload_in_the_app():
    """An unticked file stays unticked when another is added."""
    from app_parts.fit_cv import WAVE_EDITS
    from echemlab import provenance

    def up(*names):
        return [(n, (SERIES / n).read_bytes(), "text/plain") for n in names]

    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.file_uploader[0].set_value(up("ferro_200mVs.txt", "ferro_100mVs.txt")).run()
    # AppTest cannot edit a data_editor: store the edit the editor would have recorded
    sha = provenance.sha256((SERIES / "ferro_100mVs.txt").read_bytes())
    at.session_state[WAVE_EDITS] = {"ferro_100mVs.txt": (sha, {"use": False})}
    at.run()
    assert "1 of 2 files ticked" in _steps(at)[1]
    at.file_uploader[0].set_value(up("ferro_200mVs.txt", "ferro_100mVs.txt", "ferro_50mVs.txt"))
    at.run()
    table = at.get("data_editor")[0].value.set_index("file")
    assert not table.loc["ferro_100mVs.txt", "use"]
    assert table.loc["ferro_50mVs.txt", "use"] and table.loc["ferro_200mVs.txt", "use"]
    assert "2 of 3 files ticked" in _steps(at)[1]


# ------------------------------------------------------------------ one mechanism entry
# Schemes only: the dopamine template stays in TEMPLATES, out of the selector.
# EC₂ and DISP are among the schemes.
ENTRIES = [
    "E", "EC", "EC'", "ECE", "EE", "Square scheme (1e⁻/1H⁺)", "EC₂", "DISP",
    "Custom (builder)",
]  # fmt: skip
QUICK_WAVE = Waveform(technique="CV", E_start=0.5, E_vertex=-0.5, scan_rate_V_s=0.1)


def _quick_chem(mechanism: str) -> Chemistry:
    """The sidebar's quick form at its defaults, as 1.0 built it."""
    return Chemistry(
        E0=0.0, n=1, D_ox_cm2_s=7e-6, D_red_cm2_s=7e-6, c_ox_mM=1.0, c_red_mM=0.0,
        kinetics="nernst", k0_cm_s=1e-2, alpha=0.5, lambda_eV=1.0, mechanism=mechanism,
        k_chem_s=1.0,
    )  # fmt: skip


def _reference_csv(model) -> str:
    """The Curve (CSV) of `model` run directly on the engine at the app's defaults."""
    from echemlab import engine, io
    from echemlab.params import NUMERICS_PRESETS, Electrode

    numerics = NUMERICS_PRESETS["Normal"]  # engine "auto", the app's default
    sim = engine.run(model, Electrode.disc(1.5), QUICK_WAVE, numerics=numerics)
    return io.to_csv_bytes(sim.to_frame()).decode()


@pytest.mark.slow
def test_one_selector_lists_every_mechanism_with_a_description_and_its_scheme():
    """One selector for E, EC, EC′ and the builder's templates, each with its
    one-line description; a quick entry draws its mini scheme in the sidebar (what the
    engine runs), a template entry loads its template, unchanged, into the builder."""
    from app_parts.sidebar import ENTRY_TEXT, MECHANISMS, mini
    from echemlab import scheme
    from echemlab.mechanism import TEMPLATES, from_chemistry
    from echemlab.tables import same_tables, spec_to_tables

    assert list(MECHANISMS) == ENTRIES and set(ENTRY_TEXT) == set(ENTRIES)
    # every scheme entry is a template; the system-specific template is not an entry
    assert set(ENTRIES[3:-1]) < set(TEMPLATES)
    assert "Dopamine (2e⁻/2H⁺, cyclization)" in set(TEMPLATES) - set(MECHANISMS)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    box = at.sidebar.selectbox(key="sol_mechanism")
    assert list(box.options) == ENTRIES and box.value == "E"
    assert at.sidebar.selectbox[0].key == "sol_mechanism"  # the first, as tests address it
    assert not [s for s in at.selectbox if s.key == "tpl_choice"]  # no second door
    for entry in ENTRIES:
        at.sidebar.selectbox(key="sol_mechanism").set_value(entry).run()
        assert not at.exception, entry
        assert ENTRY_TEXT[entry] in [c.value for c in at.sidebar.caption]
        side = at.sidebar.get("graphviz_chart")
        if entry in ("E", "EC", "EC'"):
            dot = mini(scheme.to_dot(from_chemistry(_quick_chem(entry))))
            assert 'size="3.0,2.8"' in dot
            assert [c.proto.spec for c in side] == [dot], entry
            assert [t.label for t in at.tabs][0] == "Simulate"
            continue
        assert not side  # the builder above the tabs draws the live scheme
        assert len(at.main.get("graphviz_chart")) == 1
        if entry in TEMPLATES:
            template = TEMPLATES[entry]()
            assert at.session_state["tpl"].name == template.name
            held = at.session_state["tables_held"]["tables"]
            # same_tables: cell by cell, since the editor's text columns come back as
            # floats (NaN, not None, for an empty k⁰)
            assert same_tables(held, spec_to_tables(template)), entry
            assert at.session_state["tables_held"]["pH"][0] is (template.pH is not None)


@pytest.mark.slow
@pytest.mark.parametrize("entry", ["E", "EC", "EC'"])
def test_quick_entries_run_the_same_simulation_as_in_1_0(monkeypatch, entry):
    """E, EC and EC′ still go through the quick form (a Chemistry, not a
    MechanismSpec): the curve is the one the 1.0 path gives, number for number, and E keeps
    its closed-form sanity check."""
    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox(key="sol_mechanism").set_value(entry).run()
    assert not at.exception and not at.error
    assert downloads["Curve (CSV)"] == _reference_csv(_quick_chem(entry))
    assert at.metric  # the closed-form number is shown
    agrees = any(":green-background[agrees]" in x.value for x in at.markdown)
    assert agrees is (entry == "E")
    assert _summary(at).startswith(f"{entry} · Nernstian · ")


@pytest.mark.slow
def test_a_file_loaded_under_a_template_entry_runs_as_custom(monkeypatch):
    """A mechanism file loaded while a template entry is chosen switches the selector
    to Custom (the builder holds the file, not the template) and runs the file's mechanism
    exactly as engine.run does; choosing the template entry again gives the template back."""
    downloads = capture_downloads(monkeypatch)
    spec = _dimer_spec()
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox(key="sol_mechanism").set_value("ECE").run()
    at.file_uploader(key="mech_upload").set_value(
        [("dimer.yaml", mechanism_to_yaml(spec).encode(), "application/x-yaml")]
    ).run()
    assert not at.exception and not at.error
    assert at.sidebar.selectbox(key="sol_mechanism").value == "Custom (builder)"
    assert any("Mechanism complete" in s.value for s in at.success)
    assert _summary(at).startswith("dimer (builder) · ")
    assert downloads["Curve (CSV)"] == _reference_csv(spec)
    at.sidebar.selectbox(key="sol_mechanism").set_value("ECE").run()
    assert not at.exception
    assert at.session_state["tpl"].name == "ECE"


def _species_D(at) -> float:
    """D of the builder's first species, as its editor last returned it."""
    return at.session_state["tables_held"]["tables"][0].loc[0, "D (cm²/s)"]


def _set_species_D(at, value: float) -> None:
    """Change what the species editor returned (AppTest cannot type into a data_editor)."""
    at.session_state["tables_held"]["tables"][0].loc[0, "D (cm²/s)"] = value


@pytest.mark.slow
def test_each_builder_entry_keeps_its_own_tables():
    """Every builder entry keeps its tables when another entry is chosen
    (E, Custom, another template, another model kind, a file loaded) and gets them back
    when chosen again; the button starts that template again, alone."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    pick = at.sidebar.selectbox(key="sol_mechanism")
    pick.set_value("ECE").run()
    _set_species_D(at, 3.3e-5)
    for other in ("E", "Custom (builder)", "EE"):
        at.sidebar.selectbox(key="sol_mechanism").set_value(other).run()
        at.sidebar.selectbox(key="sol_mechanism").set_value("ECE").run()
        assert not at.exception
        assert at.session_state["tpl"].name == "ECE"
        assert _species_D(at) == 3.3e-5, other
    at.sidebar.selectbox(key="sol_mechanism").set_value("EE").run()
    _set_species_D(at, 5.5e-5)
    at.segmented_control(key="model_kind").set_value(SURFACE_KIND).run()
    at.segmented_control(key="model_kind").set_value(SOLUTION_KIND).run()
    at.sidebar.selectbox(key="sol_mechanism").set_value("ECE").run()
    assert _species_D(at) == 3.3e-5
    at.sidebar.selectbox(key="sol_mechanism").set_value("EE").run()
    assert at.session_state["tpl"].name == "EE" and _species_D(at) == 5.5e-5
    at.button(key="tpl_load").click().run()
    assert not at.exception
    assert _species_D(at) == TEMPLATES["EE"]().species[0].D_cm2_s  # reset, not the 5.5e-5 edit
    # A file loaded under ECE goes to Custom; ECE keeps its tables, Custom the file's
    at.sidebar.selectbox(key="sol_mechanism").set_value("ECE").run()
    at.file_uploader(key="mech_upload").set_value(
        [("dimer.yaml", mechanism_to_yaml(_dimer_spec()).encode(), "application/x-yaml")]
    ).run()
    assert at.sidebar.selectbox(key="sol_mechanism").value == "Custom (builder)"
    assert _species_D(at) == 1e-5
    at.sidebar.selectbox(key="sol_mechanism").set_value("ECE").run()
    assert at.session_state["tpl"].name == "ECE" and _species_D(at) == 3.3e-5
    at.sidebar.selectbox(key="sol_mechanism").set_value("Custom (builder)").run()
    assert not at.exception
    assert at.session_state["tpl"].name == "dimer" and _species_D(at) == 1e-5
    assert any("Mechanism complete" in s.value for s in at.success)


@pytest.mark.slow
def test_scheme_view_survives_a_trip_to_another_model_kind():
    """The builder's 'Scheme shows' choice is held like the
    sidebar's widgets, so a trip to Surface no longer resets it."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox(key="sol_mechanism").set_value("Square scheme (1e⁻/1H⁺)").run()
    at.radio(key="scheme_view").set_value("At this pH").run()
    at.segmented_control(key="model_kind").set_value(SURFACE_KIND).run()
    at.segmented_control(key="model_kind").set_value(SOLUTION_KIND).run()
    assert not at.exception
    assert at.radio(key="scheme_view").value == "At this pH"
    assert "at pH 7" in at.get("graphviz_chart")[0].proto.spec


# ------------------------------------------------- scientific notation in the tables
def _edit(at, key: str, row: int, column: str, value) -> None:
    """Type `value` into one cell of the data_editor `key`, as the browser would send it."""
    at.session_state[key] = {"edited_rows": {row: {column: value}}, "added_rows": [],
                             "deleted_rows": []}  # fmt: skip
    at.run()


def _column_types(at, suffix: str) -> dict[str, str]:
    """Column name -> configured editor type of the data_editor whose key ends in suffix."""
    for el in at.get("dataframe"):
        if el.proto.id.endswith(suffix):
            config = json.loads(el.proto.columns)
            return {c: v.get("type_config", {}).get("type") for c, v in config.items()}
    raise AssertionError(f"no data_editor {suffix}")


def test_builder_cells_take_scientific_notation(draft_templates):
    """Typing 1e-9 into D gave -19 (NumberColumn's editor drops the "e"): the decade-spanning
    columns are text columns read by tables.parse_number, and the value reaches the spec."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox(key="sol_mechanism").set_value("Custom (builder)").run()
    v = at.session_state["tpl_version"]
    assert _column_types(at, f"sp{v}")["D (cm²/s)"] == "text"
    assert _column_types(at, f"et{v}")["k⁰ (cm/s)"] == "text"
    types = _column_types(at, f"ch{v}")
    assert types["k"] == types["k_b (s⁻¹)"] == "text"
    assert _column_types(at, f"et{v}")["E⁰ (V)"] == "number"  # small range: unchanged
    _edit(at, f"sp{v}", 0, "D (cm²/s)", "1e-9")
    assert not at.exception
    species = at.session_state["tables_held"]["tables"][0]
    assert species.loc[0, "D (cm²/s)"] == 1e-9  # a number again, for sessions and files
    warning = next(w.value for w in at.warning if "Still to fill in" in w.value)
    assert "D of species A" not in warning and "D of species B" in warning


def test_builder_reports_an_unparseable_cell_and_keeps_it():
    """Junk in a scientific cell is named per cell, never read as a number, never a crash."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox(key="sol_mechanism").set_value("Custom (builder)").run()
    v = at.session_state["tpl_version"]
    _edit(at, f"sp{v}", 0, "D (cm²/s)", "-19e")
    assert not at.exception
    assert any("species A: D (cm²/s) must be a finite number, not '-19e'" in w.value
               for w in at.warning)  # fmt: skip
    assert at.session_state["tables_held"]["tables"][0].loc[0, "D (cm²/s)"] == "-19e"


def test_mixed_form_rates_take_scientific_notation():
    """k_s of the layer and the exchange rates read 1e2 as 100; junk is named per cell."""
    at = mixed_app()
    v = at.session_state["mixed_version"]
    assert _column_types(at, f"m_couples{v}")["k_s (s⁻¹)"] == "text"
    types = _column_types(at, f"m_exchanges{v}_2")  # 2 states: S0, S1
    assert types["k_ads (M⁻¹ s⁻¹)"] == types["k_des (s⁻¹)"] == "text"
    _edit(at, f"m_couples{v}", 0, "k_s (s⁻¹)", "1,5e2")
    assert not at.exception
    assert at.session_state["mixed_held"]["couples"].loc[0, "k_s (s⁻¹)"] == 150.0
    assert any("Mixed model complete" in s.value for s in at.success)
    _edit(at, f"m_couples{v}", 0, "k_s (s⁻¹)", "1e2x")
    assert not at.exception
    assert any("couple 1: k_s (s⁻¹) must be a number, not '1e2x'" in w.value
               for w in at.warning)  # fmt: skip


def _dissolving_model(law: str = "solubility"):
    """mixed_model() with S0 a solid dissolving into Red."""
    from dataclasses import replace as _replace

    from echemlab.mixed import Dissolution

    m = mixed_model(gamma=1e-9)
    kw = (dict(S0_mM=5e-3) if law == "solubility"
          else dict(kind="ksp", Ksp=5e-7, counter_mM=100.0, nu=2))  # fmt: skip
    return _replace(m, exchanges=(Dissolution(0, "Red", 1e-2, **kw),))


@pytest.mark.slow
@pytest.mark.parametrize("law", ["solubility", "ksp"])
def test_mixed_form_dissolution_table_loads_and_builds(law):
    """A mixed-model file with a dissolution fills the form's own table (not the exchanges
    table) and the form builds the same model back."""
    from app_parts.mixed_form import dissolutions_from_table

    model = _dissolving_model(law)
    at = mixed_app(model)
    assert not at.exception and not at.error
    v = at.session_state["mixed_version"]
    held = at.session_state["mixed_held"]
    assert held["exchanges"].empty and len(held["dissolutions"]) == 1
    assert held["dissolutions"].loc[0, "law"] == law
    types = _column_types(at, f"m_dissolutions{v}_2")
    assert types["k_dis (cm/s)"] == types["S₀ (mM)"] == "text"
    assert any("Mixed model complete" in s.value and "dissolution" in s.value
               for s in at.success)  # fmt: skip
    xs, problems = dissolutions_from_table(held["dissolutions"])
    assert not problems and xs == model.exchanges
    _edit(at, f"m_dissolutions{v}_2", 0, "k_dis (cm/s)", "1e-2x")
    assert any("dissolution 1: k_dis (cm/s) must be a number, not '1e-2x'" in w.value
               for w in at.warning)  # fmt: skip


@pytest.mark.slow
def test_mixed_form_dissolution_table_survives_a_session(monkeypatch):
    """The dissolution table is saved with the session (key written only when the form has
    it) and comes back in a fresh app, building the same model."""
    from app_parts.mixed_form import dissolutions_from_table

    downloads = capture_downloads(monkeypatch)
    model = _dissolving_model("ksp")
    mixed_app(model)
    text = downloads["Save session (.yaml)"]  # before a new app's run replaces it
    saved = yaml.safe_load(text)
    block = saved["app"]["mixed"]["form"]["dissolutions"]
    assert block["rows"][0][2] == "ksp"
    new = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    new.sidebar.file_uploader(key="session_upload").set_value(
        [("s.yaml", text.encode(), "application/x-yaml")]
    ).run()
    assert not new.exception
    xs, problems = dissolutions_from_table(new.session_state["mixed_held"]["dissolutions"])
    assert not problems and xs == model.exchanges
    assert any("Mixed model complete" in s.value for s in new.success)
    # an older session (no dissolutions key) restores an empty table
    del saved["app"]["mixed"]["form"]["dissolutions"]
    old = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    old.sidebar.file_uploader(key="session_upload").set_value(
        [("o.yaml", yaml.safe_dump(saved, allow_unicode=True).encode(), "application/x-yaml")]
    ).run()
    assert not old.exception
    assert old.session_state["mixed_held"]["dissolutions"].empty


def test_mixed_form_dissolution_rows_name_what_is_missing():
    """An incomplete row says what its law needs; an empty law is a plain solid; the
    salt's cells of a solubility row are ignored (a law switched back keeps them)."""
    import pandas as pd

    from app_parts.mixed_form import DISSOLUTION_COLS, dissolutions_from_table

    rows = [
        ["S0", "Red", "ksp", 1e-2, None, 5e-7, None, None, False],
        ["S0", "Red", None, 1e-2, 5e-3, 5e-7, 100.0, 2, None],
        [None, "Red", "solubility", 1e-2, 5e-3, None, None, None, False],
    ]
    xs, problems = dissolutions_from_table(pd.DataFrame(rows, columns=DISSOLUTION_COLS))
    assert problems == [
        "dissolution 1: give Ksp and the counter-ion (law ksp)",
        "dissolution 3: choose the state and the species and give k_dis",
    ]
    assert len(xs) == 1 and xs[0].kind == "solubility" and xs[0].Ksp is None
    assert xs[0].reprecipitate is False


def test_mixed_form_dissolution_cells_order_and_drafts():
    """ν 1.5/True/junk/inf and a reprecipitate "False" are named, never rounded or read as
    truthy; a row missing only numbers stays in the draft with NaN; the two tables merge
    back in the loaded file's order while the counts match."""
    import numpy as np
    import pandas as pd

    from app_parts.mixed_form import (
        DISSOLUTION_COLS,
        dissolutions_from_table,
        exchange_order,
        merge_exchanges,
    )
    from echemlab.mixed import Dissolution, Exchange

    def row(nu=None, rep=False, s0=5e-3):
        return ["S0", "Red", "ksp" if nu is not None else "solubility", 1e-2, s0, 5e-7,
                100.0, nu, rep]  # fmt: skip

    for nu in (1.5, True, np.bool_(True), "junk", math.inf, 0):
        xs, problems = dissolutions_from_table(pd.DataFrame([row(nu)], columns=DISSOLUTION_COLS))
        assert not xs and problems and "ν must be a whole number" in problems[0], nu
    xs, _ = dissolutions_from_table(pd.DataFrame([row("2")], columns=DISSOLUTION_COLS))
    assert xs[0].nu == 2
    for rep in ("False", "no", 1):
        xs, problems = dissolutions_from_table(
            pd.DataFrame([row(rep=rep)], columns=DISSOLUTION_COLS)
        )
        assert not xs and "reprecipitate" in problems[0], rep
    incomplete = pd.DataFrame([row(s0=None)], columns=DISSOLUTION_COLS)
    assert dissolutions_from_table(incomplete)[0] == ()
    drafts, problems = dissolutions_from_table(incomplete, draft=True)
    assert problems == ["dissolution 1: give S₀ (law solubility)"]
    assert drafts[0].k_dis_cm_s == 1e-2 and math.isnan(drafts[0].S0_mM)
    d, x = Dissolution(0, "A", 1e-2, 5e-3), Exchange(1, "B", 0.0, 2.0)
    order = exchange_order((d, x))
    assert order == "DL" and merge_exchanges((x,), (d,), order) == (d, x)
    assert merge_exchanges((x,), (d, d), order) == (x, d, d)  # counts changed: tables order
    assert merge_exchanges((x,), (d,), None) == (x, d)


# ------------------------------------------------- Start from / Load template (mixed)
def _notice(at) -> str | None:
    """The builder's 'Selected: ...' notice, or None."""
    return next((w.value for w in at.warning if w.value.startswith("Selected:")), None)


DOPAMINE = "Dopamine (2e⁻/2H⁺, cyclization)"


@pytest.mark.parametrize("working", ["SHE", "Ag/AgCl (sat. KCl)"])
def test_rebase_mechanism_converts_the_dopamine_template_by_the_tabulated_offset(working):
    """The dopamine template declares SCE (its E⁰ are vs SCE): rebased to another working
    reference, each E⁰ moves by offset(SCE) - offset(working) from refel.TABULATED."""
    from echemlab import reference as refel

    template = TEMPLATES[DOPAMINE]()
    assert template.reference == "SCE"
    spec, note = refel.rebase_mechanism(template, refel.Working(name=working, custom=False))
    tab = refel.TABULATED
    delta = tab["SCE"].offset_V - (0.0 if working == "SHE" else tab[working].offset_V)
    assert note and "converted from SCE" in note
    assert spec.reference == working
    for new, old in zip(spec.transfers, template.transfers):
        assert new.E0 == pytest.approx(old.E0 + delta, abs=1e-12)


@pytest.mark.slow
def test_start_from_converts_the_dopamine_template_to_the_working_reference():
    """Loading a template that declares a reference (dopamine, SCE) through the mixed
    builder's Start from converts its E⁰ to the working reference and says so, as a loaded
    file does; the tables the builder shows hold the converted values."""
    from app_parts import display as dsp
    from echemlab import reference as refel
    from echemlab.tables import same_tables, spec_to_tables

    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.selectbox(key=dsp.REF_CHOICE_KEY).set_value("Ag/AgCl (sat. KCl)").run()
    at.segmented_control(key="model_kind").set_value(MIXED_KIND).run()
    at.selectbox(key="mx_tpl_choice").set_value(DOPAMINE).run()
    assert not at.exception
    template = TEMPLATES[DOPAMINE]()
    loaded = at.session_state["mx_tpl"]
    assert loaded.name == template.name and loaded.reference == "Ag/AgCl (sat. KCl)"
    delta = refel.TABULATED["SCE"].offset_V - refel.TABULATED["Ag/AgCl (sat. KCl)"].offset_V
    assert delta == pytest.approx(0.044)
    for new, old in zip(loaded.transfers, template.transfers):
        assert new.E0 == pytest.approx(old.E0 + delta, abs=1e-12)
    held = at.session_state["mx_tables_held"]["tables"]
    assert same_tables(held, spec_to_tables(loaded))  # the editors show the converted E⁰
    assert any("converted from SCE to Ag/AgCl (sat. KCl)" in i.value for i in at.info)


def test_start_from_loads_unedited_tables_and_warns_before_losing_edits():
    """Unedited tables follow 'Start from' at once (scheme too); edited ones are kept, with
    a notice and a primary Load template, until the button replaces them."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.segmented_control(key="model_kind").set_value(MIXED_KIND).run()
    assert at.session_state["mx_tpl"].name == "ECE" and _notice(at) is None
    ece_scheme = [c.proto.spec for c in at.get("graphviz_chart")]
    at.selectbox(key="mx_tpl_choice").set_value("EE").run()
    assert not at.exception
    assert at.session_state["mx_tpl"].name == "EE"  # no button press needed
    assert _notice(at) is None
    assert [c.proto.spec for c in at.get("graphviz_chart")] != ece_scheme  # scheme follows
    assert at.button(key="mx_tpl_load").proto.type == "secondary"
    # An edit, then another choice: the tables and the scheme stay EE, and the app says so.
    v = at.session_state["mx_tpl_version"]
    _edit(at, f"mx_sp{v}", 0, "D (cm²/s)", "2e-5")
    at.selectbox(key="mx_tpl_choice").set_value("ECE").run()
    assert not at.exception
    assert at.session_state["mx_tpl"].name == "EE"
    assert at.session_state["mx_tables_held"]["tables"][0].loc[0, "D (cm²/s)"] == 2e-5
    assert _notice(at) == (
        "Selected: ECE. The tables and the scheme below are still EE, with your edits. "
        "Press Load template to replace them; your edits will be lost."
    )
    assert at.button(key="mx_tpl_load").proto.type == "primary"
    at.button(key="mx_tpl_load").click().run()
    assert at.session_state["mx_tpl"].name == "ECE" and _notice(at) is None
    assert at.button(key="mx_tpl_load").proto.type == "secondary"


def test_start_from_keeps_its_choice_across_a_trip_to_another_kind():
    """Streamlit drops the box's state on a run without it: back in Mixed, the choice is
    still the template the tables hold, so no false notice and no automatic reload."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.segmented_control(key="model_kind").set_value(MIXED_KIND).run()
    at.selectbox(key="mx_tpl_choice").set_value("EE").run()
    v = at.session_state["mx_tpl_version"]
    _edit(at, f"mx_sp{v}", 0, "D (cm²/s)", "2e-5")
    assert _notice(at) is None  # an edit alone: the choice still names the tables' template
    at.segmented_control(key="model_kind").set_value(SOLUTION_KIND).run()
    at.segmented_control(key="model_kind").set_value(MIXED_KIND).run()
    assert not at.exception
    assert at.selectbox(key="mx_tpl_choice").value == "EE"
    assert at.session_state["mx_tpl"].name == "EE" and _notice(at) is None
    assert at.session_state["mx_tables_held"]["tables"][0].loc[0, "D (cm²/s)"] == 2e-5


def test_start_from_beside_a_loaded_file_warns_only_once_changed():
    """A loaded mixed model's solution side is no template: no notice until the box is
    changed, then one that says what would be lost; the file's mechanism is kept."""
    at = mixed_app()
    assert _notice(at) is None
    at.selectbox(key="mx_tpl_choice").set_value("EE").run()
    assert not at.exception
    assert at.session_state["mx_tpl"] == mixed_model().solution
    assert _notice(at) == (
        "Selected: EE. The tables and the scheme below still hold E (loaded or "
        "edited). Press Load template to replace them; what they hold will be lost."
    )


def test_start_from_notice_survives_a_trip_to_another_kind():
    """The trip renews the editor keys (tpl_version), which hid a standing
    notice two runs later while the tables were still the edited old mechanism."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.segmented_control(key="model_kind").set_value(MIXED_KIND).run()
    v = at.session_state["mx_tpl_version"]
    _edit(at, f"mx_sp{v}", 0, "D (cm²/s)", "2e-5")
    at.selectbox(key="mx_tpl_choice").set_value("EE").run()
    assert _notice(at) is not None
    at.segmented_control(key="model_kind").set_value(SOLUTION_KIND).run()
    at.segmented_control(key="model_kind").set_value(MIXED_KIND).run()
    at.run()
    assert not at.exception
    assert at.session_state["mx_tpl"].name == "ECE"
    assert _notice(at) is not None
    assert at.button(key="mx_tpl_load").proto.type == "primary"


def test_start_from_does_not_replace_a_file_with_template_tables():
    """A loaded mechanism whose tables equal a template's but whose name or
    notes are its own is not that template: a new choice keeps it and warns."""
    from dataclasses import replace as dc_replace

    from echemlab.mechanism import TEMPLATES

    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.segmented_control(key="model_kind").set_value(MIXED_KIND).run()
    mine = dc_replace(TEMPLATES["ECE"](), notes="my own draft")
    at.session_state["mx_tpl"] = mine
    at.session_state["mx_tpl_version"] = at.session_state["mx_tpl_version"] + 1
    at.run()
    at.selectbox(key="mx_tpl_choice").set_value("EE").run()
    assert not at.exception
    assert at.session_state["mx_tpl"].notes == "my own draft"
    assert _notice(at) is not None


# ------------------------------------------------------------------ working plot, segments
def _working_plot(at: AppTest) -> tuple[dict, dict]:
    """(spec, {dataset name: DataFrame}) of the Fit tab's working plot."""
    import pyarrow as pa

    for c in at.get("vega_lite_chart"):
        if '"drag"' in c.proto.spec:
            frames = {d.name: pa.ipc.open_stream(d.data.data).read_pandas()
                      for d in c.proto.datasets}  # fmt: skip
            return json.loads(c.proto.spec), frames
    raise AssertionError("no working plot")


def test_working_plot_is_drawn_after_loading_and_shows_the_windows():
    """The plot is there right after loading, before any fit, every file with its
    segments; a window and an unticked segment change which points are drawn as fitted and
    shade the window; the Diagnose baselines are drawn dashed, diagnostic only."""
    at = _load_example(AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run())
    assert "last_fit" not in at.session_state
    spec, frames = _working_plot(at)
    curves = next(f for f in frames.values() if "fitted" in f)
    assert sorted(curves["file"].unique()) == sorted(p.name for p in SERIES.glob("*.txt"))
    assert set(curves["segment"]) == {1, 2} and curves["fitted"].all()
    assert set(curves["sweep"]) == {"forward", "reverse"}
    assert not any(lay["mark"]["type"] == "rect" for lay in spec["layer"])  # no window yet
    labels = next(f for f in frames.values() if "label" in f)
    assert list(labels["label"]) == ["1", "2"]
    assert any("diagnostic only" in str(f.get("what", pd.Series([""])).iloc[0])
               for f in frames.values() if "what" in f)  # fmt: skip
    at.number_input(key="fit_seg_lo_1").set_value(0.0).run()
    at.number_input(key="fit_seg_hi_1").set_value(0.4).run()
    at.checkbox(key="fit_seg_use_2").uncheck().run()
    spec, frames = _working_plot(at)
    curves = next(f for f in frames.values() if "fitted" in f)
    inside = (curves["segment"] == 1) & curves["potential_V"].between(0.0, 0.4)
    assert (curves["fitted"] == inside).all()
    band = next(f for f in frames.values() if "lo" in f)
    assert (band["lo"].item(), band["hi"].item()) == (0.0, 0.4)
    assert _steps(at)[3] == "What to fit :green[✓]  \n:gray[segment 1; segment 1 in [0, 0.4] V]"


def test_a_selection_on_the_plot_fills_the_fields_and_only_once():
    """A drag fills a target's From/To; two clicks do too; a payload already applied
    (Streamlit returns every parameter's state on each event) does nothing again; the
    analysis range turns its checkbox on, a fit window ticks its segment."""
    from app_parts import working_plot as wp

    state: dict = {}
    note = wp.apply_selection(state, "fit:2", {"drag": {"potential_V": [0.31234, -0.1]}})
    assert (state["fit_seg_lo_2"], state["fit_seg_hi_2"]) == (-0.1, 0.3123)
    assert state["fit_seg_use_2"] is True and "segment 2" in note
    state["fit_seg_lo_2"] = 0.05  # typed by hand: the same payload must not undo it
    assert wp.apply_selection(state, "fit:2", {"drag": {"potential_V": [0.31234, -0.1]}}) is None
    assert state["fit_seg_lo_2"] == 0.05
    # clicks in pairs; the old drag, still selected, is ignored
    old = {"drag": {"potential_V": [0.31234, -0.1]}}
    first = wp.apply_selection(state, "pk_crop", old | {"click": [{"potential_V": 0.5}]})
    assert "click the second" in first and "pk_crop0" not in state
    wp.apply_selection(state, "pk_crop", old | {"click": [{"potential_V": 0.2}]})
    assert (state["pk_crop0"], state["pk_crop1"], state["pk_crop_on"]) == (0.2, 0.5, True)
    wp.apply_selection(state, "pk_w:r", {"drag": {"potential_V": [0.4, 0.6]}})
    assert (state["pk_wr0"], state["pk_wr1"]) == (0.4, 0.6)
    # nothing usable: no change
    assert wp.apply_selection(state, "fit:1", {"click": [{"vgsid": 3}]}) is None
    assert wp.apply_selection(state, None, {"drag": {"potential_V": [0.0, 0.1]}}) is None


def test_the_diagnose_window_becomes_a_fit_window_never_a_baseline():
    """'Use Diagnose window' copies the span of the forward sweep's baseline windows
    as segment 1's fit window; the curve fitted is unchanged (no baseline subtracted)."""
    from app_parts.working_plot import diagnose_window
    from echemlab.peaks import BaselineSpec

    spec = BaselineSpec("two_sided", window_f=(0.45, 0.55), after_f=(-0.15, -0.05))
    assert diagnose_window(spec, "f") == (-0.15, 0.55)
    assert diagnose_window(BaselineSpec("linear", crop=(0.0, 0.5)), "f") == (0.0, 0.5)
    assert diagnose_window(BaselineSpec("modpoly"), "f") is None
    at = _load_example(AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run())
    assert at.button(key="fit_seg_copy_1").disabled  # auto windows: nothing to copy
    at.number_input(key="pk_wf0").set_value(0.45).run()
    at.number_input(key="pk_wf1").set_value(0.55).run()
    at.button(key="fit_seg_copy_1").click().run()
    assert at.number_input(key="fit_seg_lo_1").value == 0.45
    assert at.number_input(key="fit_seg_hi_1").value == 0.55
    assert not at.exception and not at.error


def test_ir_corrected_diagnose_windows_are_not_offered_on_the_recorded_axis():
    """With E − i·R_u on, Diagnose's baseline windows are on the
    corrected potential: neither copied as a fit window nor filled from the recorded-axis
    plot; the analysis range (recorded) still is."""
    from app_parts.working_plot import diagnose_window, targets
    from echemlab.peaks import BaselineSpec

    spec = BaselineSpec("linear", window_f=(0.45, 0.55), crop=(0.0, 0.6))
    assert diagnose_window(spec, "f") == (0.45, 0.55)
    assert diagnose_window(spec, "f", ru=50.0) == (0.0, 0.6)
    assert diagnose_window(BaselineSpec("linear", window_f=(0.45, 0.55)), "f", ru=50.0) is None
    # the background windows too (recorded potential, like the fit windows)
    bg = {f"bg:{k}:{j}" for k in (1, 2) for j in (1, 2)}
    assert set(targets(2, ru=50.0)) == {"fit:1", "fit:2", "pk_crop"} | bg


def test_a_first_click_for_another_target_is_dropped():
    """A first click made for segment 1 does not complete a
    window of segment 2 after the target changes."""
    from app_parts import working_plot as wp

    state: dict = {}
    wp.apply_selection(state, "fit:1", {"click": [{"potential_V": 0.1}]})
    note = wp.apply_selection(state, "fit:2", {"click": [{"potential_V": 0.4}]})
    assert "click the second" in note and "fit_seg_lo_2" not in state
    wp.apply_selection(state, "fit:2", {"click": [{"potential_V": 0.3}]})
    assert (state["fit_seg_lo_2"], state["fit_seg_hi_2"]) == (0.3, 0.4)
    assert "fit_seg_lo_1" not in state
    # a round trip of the target clears the first click (selectbox on_change)
    at = _load_example(AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run())
    at.session_state[wp.PENDING_KEY] = ("fit:1", 0.1)
    at.selectbox(key=wp.TARGET_KEY).set_value("fit:2").run()
    assert wp.PENDING_KEY not in at.session_state


def test_residuals_fade_the_points_not_fitted():
    """A residual plot of a segment-2 fit shows the left-out
    points faded, on screen and in the exported figure."""
    from app_parts import figures
    from app_parts.fit_cv import residual_chart, residual_frame
    from echemlab.fit import SweepFit

    E = np.r_[np.linspace(0.6, -0.2, 50), np.linspace(-0.2, 0.6, 50)[1:]]
    sf = SweepFit("a.txt", 0.1, E, np.zeros_like(E), np.full_like(E, 1e-7), 0.0, 0.0, 0.0,
                  0.0, fitted=np.r_[np.zeros(50, bool), np.ones(49, bool)])  # fmt: skip
    frame = residual_frame([sf])
    assert frame["in_window"].sum() == 49
    spec = residual_chart(frame, "potential_V", "E", "residual_A", "r", ["a.txt"]).to_dict()
    lines = [lay for lay in spec["layer"] if lay["mark"]["type"] == "line"]
    opacities = [lay["mark"].get("opacity") for lay in lines]
    assert 0.25 in opacities and None in opacities
    fig = figures.residual_figure(frame, "potential_V", "E", "residual_A", "r", ["a.txt"])
    assert fig is not None


def test_a_loaded_segment_these_files_lack_is_shown_and_blocks():
    """A loaded choice naming a segment the files
    lack ([2, 3], [1, 2, 3] or [2, 10] on two-segment CVs) is reported and blocks, until
    dropped; segment state left from earlier three-segment data does not block."""
    from app_parts.working_plot import LOADED_KEY

    for loaded, use1 in (([2, 3], False), ([1, 2, 3], True), ([2, 10], False)):
        at = _load_example(AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run())
        at.session_state["fit_seg_use_1"] = use1
        at.session_state[LOADED_KEY] = loaded
        at.run()
        missing = ", ".join(str(k) for k in loaded if k > 2)
        assert _steps(at)[3].startswith("What to fit :red[✗]"), loaded
        assert f"names segment {missing}, which these files lack" in _steps(at)[3]
        at.button(key="fit_seg_drop").click().run()
        assert _steps(at)[3].startswith("What to fit :green[✓]"), loaded
    # a three-segment session's leftover tick of segment 3 is not a loaded choice
    at = _load_example(AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run())
    at.session_state["fit_seg_use_3"] = True
    at.checkbox(key="fit_seg_use_1").uncheck().run()
    assert _steps(at)[3].startswith("What to fit :green[✓]") and "segment 2" in _steps(at)[3]


@pytest.mark.slow
def test_a_half_filled_window_makes_the_last_fit_stale():
    """After a whole-segment fit, a window with only From (or
    inverted) blocks step 3 and the shown result turns stale instead of staying current."""
    raw = (SERIES / "ferro_200mVs.txt").read_bytes()
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.file_uploader[0].set_value([("ferro_200mVs.txt", raw, "text/plain")]).run()
    _fit_cdl_only(at)
    assert _shown(at)
    at.number_input(key="fit_seg_lo_1").set_value(0.1).run()
    assert _steps(at)[3].startswith("What to fit :red[✗]")
    assert _stale(at) and not _shown(at)


# ------------------------------------------------------------------ baseline comparison
def test_peak_table_shows_before_any_fit_with_pair_two_point_and_waves():
    """Step 2's peak table is on screen as soon as the files are loaded, outside every
    expander, with E₁/₂, the wave and its pairing; the pair of segments, a two-point
    reverse baseline (offered as a plot target) and two waves with ranges all keep the
    page working."""
    at = surface_app()
    at.file_uploader[0].set_value(
        [(f"layer_{v:g}Vs.txt", surface_cv_bytes(v, k), "text/plain")
         for k, v in enumerate((0.05, 0.5))]
    ).run()  # fmt: skip
    assert not at.exception and not at.error
    assert not at.session_state["last_fit"] if "last_fit" in at.session_state else True
    labels = {b.label for b in at.get("download_button")}
    assert "Peak diagnostics (CSV)" in labels

    def table():
        return next(d.value for d in at.dataframe if "E1/2 (V)" in d.value.columns)

    t = table()
    inside = [d.value for e in at.expander for d in e.dataframe]
    assert not any("E1/2 (V)" in d.columns for d in inside)  # visible, not collapsed
    assert (t["status"] == "ok").all() and (t["pairing"] == "paired").all()
    assert t["E1/2 (V)"].to_numpy() == pytest.approx([0.15, 0.15], abs=5e-3)
    assert (t["wave"] == 1).all() and set(t["sweeps"]) == {"1-2"}
    assert any(c.startswith("Ip fwd (") for c in t.columns)

    at.selectbox(key="pk_pair").set_value(1).run()
    assert not at.exception and not at.error and set(table()["sweeps"]) == {"1-2"}
    at.selectbox(key="pk_base_r").set_value("two_point").run()
    at.number_input(key="pk_pr0").set_value(0.5).run()
    at.number_input(key="pk_pr1").set_value(-0.15).run()
    assert not at.exception and not at.error
    assert table()["Ep rev (V)"].to_numpy() == pytest.approx([0.15, 0.15], abs=0.01)
    target = at.selectbox(key="fit_plot_target")
    # the plot offers the fields of the chosen methods only (options are their labels)
    assert "Diagnose: reverse two-point baseline" in target.options
    assert not any("reverse baseline window" in o for o in target.options)

    at.number_input(key="pk_nwaves").set_value(2).run()
    assert not at.exception and not at.error
    t = table()
    assert len(t) == 4 and t["status"].str.startswith("waves not found").all()
    at.number_input(key="pk_rng0").set_value(-0.2).run()
    at.number_input(key="pk_rng1").set_value(0.5).run()
    at.number_input(key="pk2_rng0").set_value(0.5).run()
    at.number_input(key="pk2_rng1").set_value(0.9).run()
    assert not at.exception and not at.error
    t = table()
    one, two = t[t["wave"] == 1], t[t["wave"] == 2]
    assert (one["pairing"] == "paired").all() and (one["status"] == "ok").all()
    assert one["E1/2 (V)"].to_numpy() == pytest.approx([0.15, 0.15], abs=0.01)
    assert (two["pairing"] != "paired").all()
    assert "Diagnose: potential range, wave 2" in at.selectbox(key="fit_plot_target").options


def test_peak_marks_and_export_columns():
    """The working plot marks each wave's peaks at its baseline plus I_p; peaks.csv carries
    the wave, its range, the pairing, the segments read and each wave's own settings."""
    from app_parts import working_plot as wp
    from app_parts.peaks_panel import PeakSettings, peak_export_table, wave_rows

    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.15),), Gamma_mol_cm2=2e-10)
    sim = surface.simulate(truth, 7.07e-6, Waveform("CV", E_start=-0.2, E_vertex=0.6,
                                                    scan_rate_V_s=0.1))  # fmt: skip
    curves = [("data", "a.txt", 0.1, sim.potential, sim.current)]
    specs = (peaks.BaselineSpec("none"), peaks.BaselineSpec("two_point", points_f=(0.3, 0.55)))
    ps = PeakSettings(specs, ((-0.2, 0.3), (0.3, 0.6)), 0.0, 0.0, 1, 1)
    rows = wave_rows(curves, ps)
    marks = wp.peak_marks(rows, "a.txt")
    assert len(marks) == 2  # wave 1's pair; wave 2 holds no peak
    assert marks["E"].to_numpy() == pytest.approx([0.15, 0.15], abs=2e-3)
    i_peak = np.abs(sim.current).max()
    assert np.abs(marks["I"]).to_numpy() == pytest.approx([i_peak] * 2, rel=0.01)
    assert marks["peak"].str.startswith("wave 1").all()
    assert wp.peak_marks(rows, "other.txt").empty
    csv = peak_export_table(rows, ps.specs, 0.0, 0.0, ps.pair)
    assert list(csv["wave"]) == [1, 2] and list(csv["pair_read"]) == ["1-2"] * 2
    assert list(csv["wave_range_V"]) == ["(-0.2, 0.3)", "(0.3, 0.6)"]
    assert csv.loc[0, "pairing"] == "paired" and csv.loc[1, "pairing"] != "paired"
    assert list(csv["baseline_fwd"]) == ["none", "two_point"]
    assert list(csv["points_fwd_V"]) == ["", "(0.3, 0.55)"]
    assert {"E_half_V", "sweeps"} <= set(csv.columns)


def test_comparison_csv_records_the_wave_range_and_pair():
    """The baseline comparison of one wave records, per curve, the
    analysis range it was measured in (the wave's range), the wave and the pair read."""
    from app_parts.peaks_panel import robustness_table

    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.15),), Gamma_mol_cm2=2e-10)
    sim = surface.simulate(truth, 7.07e-6, Waveform("CV", E_start=-0.2, E_vertex=0.6,
                                                    scan_rate_V_s=0.1))  # fmt: skip
    curves = [("data", "a.txt", 0.1, sim.potential, sim.current)]
    _, long = robustness_table(curves, peaks.BaselineSpec(), 0.0, 0.0, 1, 298.15,
                               ["linear"], ["two_sided"], 1, [(-0.2, 0.4)], 2)  # fmt: skip
    assert long.loc[0, "analysis_range_V"] == "(-0.2, 0.4)"
    assert long.loc[0, "wave"] == 2 and long.loc[0, "pair_read"] == "1-2"


# ------------------------------------------------------------------ several cycles
def _cycles_bytes(rate: float, keep: float = 0.9, cycles: int = 3) -> bytes:
    """A reversible layer (E0' = 0.15 V) recorded over several cycles, each cycle's current
    `keep` times the previous one's (a film losing material), µA."""
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.15),), Gamma_mol_cm2=2e-10)
    sim = surface.simulate(truth, 7.07e-6, Waveform("CV", E_start=-0.2, E_vertex=0.6,
                                                    scan_rate_V_s=rate))  # fmt: skip
    E = np.concatenate([sim.potential, *(sim.potential[1:] for _ in range(cycles - 1))])
    i = np.concatenate([sim.current, *(keep**c * sim.current[1:] for c in range(1, cycles))])
    rows = "\n".join(f"{e:.6f}, {c * 1e6:.8g}" for e, c in zip(E, i))
    return f"Scan Rate (V/s) = {rate}\n\nPotential/V, Current/µA\n{rows}\n".encode()


def test_every_cycle_and_nicholson_in_the_peak_table():
    """Every cycle read: a cycle column, the change from the previous cycle (0.9 imposed),
    the first cycle flagged, the cycle-to-cycle table and its CSV. Nicholson's ratio on:
    its columns, and a warning since no blank was subtracted (and the model is a layer)."""
    at = surface_app()
    at.file_uploader[0].set_value([("layer_0.1Vs.txt", _cycles_bytes(0.1), "text/plain")]).run()
    assert not at.exception and not at.error

    def table():
        return next(d.value for d in at.dataframe if "E1/2 (V)" in d.value.columns)

    assert "cycle" not in table().columns and len(table()) == 1
    at.checkbox(key="pk_cycles").check().run()
    assert not at.exception and not at.error
    t = table()
    assert list(t["cycle"]) == [1, 2, 3] and list(t["sweeps"]) == ["1-2", "3-4", "5-6"]
    assert t["Q fwd / previous cycle"].iloc[1:].to_numpy() == pytest.approx([0.9, 0.9], rel=1e-3)
    assert "often anomalous" in t["status"].iloc[0]
    cyc = next(d.value for d in at.dataframe if "Q kept per cycle, from cycle 2" in d.value.columns)
    assert cyc.loc[0, "cycles"] == 3 and "fewer than 3" in cyc.loc[0, "note"]
    assert "Cycle to cycle (CSV)" in {b.label for b in at.get("download_button")}

    at.checkbox(key="pk_nic").check().run()
    assert not at.exception and not at.error
    t = table()
    assert "|Ip rev / Ip fwd|, Nicholson" in t.columns
    assert t["Nicholson"].str.contains("background not removed").all()
    assert t["Nicholson"].str.contains("surface-confined").all()
    assert any("Nicholson's ratio outside its conditions" in w.value for w in at.warning)


def test_rows_csv_and_ph_trends_from_the_panel_functions():
    """wave_rows with every cycle and Nicholson's ratio on a blanked file: no background
    warning, one row per cycle; peaks.csv carries cycle, pH and the nic_ columns; the pH
    table's slope and the Nernstian reference (m and n from the mechanism)."""
    from app_parts.peaks_panel import (
        PeakSettings,
        peak_export_table,
        ph_stoichiometry,
        ph_table,  # fmt: skip
        wave_rows,
    )
    from echemlab import engine
    from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
    from echemlab.params import Chemistry, Electrode

    chem = Chemistry(E0=0.0, c_ox_mM=1.0, c_red_mM=0.0)
    r = engine.run(chem, Electrode(), Waveform("CV", 0.3, -0.2, 0.1, n_cycles=2))
    ps = PeakSettings((peaks.BaselineSpec("none"),), (None,), 0.0, 0.0, 1, None, True, True)
    rows = wave_rows([("data", "a.txt", 0.1, r.potential, r.current)], ps, {"a.txt"})
    assert [x["cycle"] for x in rows] == [1, 2]
    assert rows[0]["nic_ratio"] == pytest.approx(1.0, abs=0.01)
    assert "nic_warning" not in rows[0] and rows[0]["nic_background"] == "blank subtracted"
    from app_parts import working_plot as wp

    labels = wp.peak_marks(rows, "a.txt")["peak"]
    assert (
        labels.str.startswith("cycle 1 ").sum() == 2
        and labels.str.startswith("cycle 2 ").sum() == 2
    )
    for x, pH in zip(rows, (5.0, 7.0)):
        x["pH"] = pH
    csv = peak_export_table(rows, ps.specs, 0.0, 0.0, None, True, True)
    assert list(csv["cycle"]) == [1, 2] and list(csv["pH"]) == [5.0, 7.0]
    assert {"nic_ratio", "nic_Ip_rev_A", "Q_fwd_vs_prev", "cycle_note"} <= set(csv.columns)
    assert set(csv["cycles_read"]) == {"every"} and csv["nicholson"].all()

    spec = MechanismSpec("p", (SpeciesSpec("A", 1e-5, 1.0), SpeciesSpec("B", 1e-5, 0.0)),
                         (ElectronTransfer("A", "B", 0.5, n=2, protons=1),), pH=7.0)  # fmt: skip
    assert ph_stoichiometry(spec) == (1, 2, "")
    assert ph_stoichiometry(chem) is None
    base = {"source": "data", "f_status": "ok", "r_status": "ok"}
    ph_rows = [dict(base, file=f"{p}", pH=p, E_half_V=0.5 - 0.03 * p, f_Ep_V=0.5 - 0.03 * p,
                    r_Ep_V=0.5 - 0.03 * p) for p in (3.0, 5.0, 7.0)]  # fmt: skip
    t = ph_table(ph_rows, ph_stoichiometry(spec))
    assert t.loc[0, "d E1/2 / d pH (mV/pH)"] == pytest.approx(-30.0)
    assert t.loc[1, "d E1/2 / d pH (mV/pH)"] == pytest.approx(-29.58, abs=0.01)


def test_comparison_ranges_take_one_per_file():
    """With every cycle read, the baseline comparison gets one
    range per file (its first cycle's), in the files' order, not one per file and cycle."""
    from app_parts.peaks_panel import comparison_ranges

    rows = [{"source": "data", "file": f, "wave": w, "cycle": c, "wave_range_V": (f, w, c)}
            for f in ("A", "B") for c in (1, 2) for w in (1, 2)]  # fmt: skip
    rows.append({"source": "fit", "file": "A", "wave": 2, "cycle": 1, "wave_range_V": "x"})
    assert comparison_ranges(rows, 2) == [("A", 2, 1), ("B", 2, 1)]


def test_the_panel_passes_the_analysis_range_to_nicholson():
    """wave_rows gives Nicholson the analysis range, so on an EE
    cropped around the first wave its forward peak is that wave's."""
    from app_parts.peaks_panel import PeakSettings, wave_rows
    from echemlab import engine
    from echemlab.mechanism import TEMPLATES
    from echemlab.params import Electrode

    spec = blank(TEMPLATES["EE"]())
    for k, x in {"D.all": 1e-5, "ET1.E0": 0.2, "ET2.E0": 0.6}.items():
        spec = spec.with_value(k, x)  # test values, not literature
    r = engine.run(spec, Electrode(geometry="planar", area_mm2=7.07),
                   Waveform("CV", -0.2, 1.0, 0.1))  # fmt: skip
    ps = PeakSettings((peaks.BaselineSpec("none", crop=(-0.2, 0.4)),), (None,), 0.0, 0.0, 1,
                      None, False, True)  # fmt: skip
    row = wave_rows([("data", "a.txt", 0.1, r.potential, r.current)], ps)[0]
    assert row["nic_Ip_fwd0_A"] == pytest.approx(row["f_Ip_A"], rel=1e-6)


def test_a_failed_blank_is_not_background_removed():
    """A blank whose subtraction fails leaves the file raw, so
    Nicholson's ratio warns; a blank that subtracts removes the warning."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    raw = (SERIES / "ferro_200mVs.txt").read_bytes()
    at.file_uploader[0].set_value([("ferro_200mVs.txt", raw, "text/plain")]).run()
    at.checkbox(key="pk_nic").check().run()

    def nic():
        return next(d.value for d in at.dataframe if "E1/2 (V)" in d.value.columns)["Nicholson"]

    assert nic().str.contains("background not removed").all()
    lines = raw.decode().splitlines()
    head = [k for k, x in enumerate(lines) if x[:1] in "-0123456789"][0]
    narrow = "\n".join(lines[:head] + lines[head : head + 40]).encode()  # too narrow a range
    at.file_uploader(key="fit_blanks").set_value([("blank_200mVs.txt", narrow, "text/plain")]).run()
    assert at.error  # the subtraction failed
    assert nic().str.contains("background not removed").all()
    zero = "\n".join(re.sub(r"^(-?[\d.]+),.*$", r"\1, 0", ln) for ln in lines).encode()
    at.file_uploader(key="fit_blanks").set_value([("blank_200mVs.txt", zero, "text/plain")]).run()
    assert not at.error
    assert not nic().str.contains("background not removed").any()


# ------------------------------------------------------------------ background baseline
def _set_background(at: AppTest) -> AppTest:
    """Background on: linear faradaic, windows before the wave on both segments."""
    at.checkbox(key="fit_bg_on").check().run()
    for k, (lo, hi) in ((1, (0.45, 0.6)), (2, (-0.2, -0.1))):
        at.number_input(key=f"fit_bg_lo_{k}_1").set_value(lo).run()
        at.number_input(key=f"fit_bg_hi_{k}_1").set_value(hi).run()
    return at


def test_background_windows_are_drawn_join_the_fit_and_block_when_half_filled():
    """The background's windows are shaded on the working plot with a preview of the
    baseline, step 3 says what is fitted, the windows' points join the fitted ones (here on
    segment 2, which is unticked), and a half-filled window blocks the fit."""
    at = _load_example(AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run())
    assert any("A blank CV (step 1) is the recommended remedy" in c.value for c in at.caption)
    _set_background(at)
    at.checkbox(key="fit_seg_use_2").uncheck().run()
    assert not at.exception and not at.error
    step3 = _steps(at)[3]
    assert step3.startswith("What to fit :green[✓]") and "background linear faradaic" in step3
    spec, frames = _working_plot(at)
    curves = next(f for f in frames.values() if "fitted" in f)
    in_bg = (curves["segment"] == 2) & curves["potential_V"].between(-0.2, -0.1)
    assert (curves["fitted"] == ((curves["segment"] == 1) | in_bg)).all()
    whats = {str(v) for f in frames.values() if "what" in f for v in f["what"]}
    assert "background window, segment 2" in whats
    assert any(w.startswith("background preview") for w in whats)
    at.number_input(key="fit_bg_hi_2_1").set_value(None).run()
    assert _steps(at)[3].startswith("What to fit :red[✗]")
    assert next(b for b in at.button if b.label == "Fit").disabled


def test_a_selection_fills_a_background_window_and_turns_the_background_on():
    """The plot's targets include each background window; a drag fills it."""
    from app_parts import working_plot as wp

    assert "bg:2:1" in wp.targets(2)
    state: dict = {}
    note = wp.apply_selection(state, "bg:2:1", {"drag": {"potential_V": [0.3, 0.1]}})
    assert state["fit_bg_lo_2_1"] == 0.1 and state["fit_bg_hi_2_1"] == 0.3
    assert state["fit_bg_on"] is True and note.startswith("Background window 1 of segment 2")


@pytest.mark.slow
def test_a_fit_with_a_background_records_it_and_shows_the_corrected_data(monkeypatch):
    """A fit with a background: datasets record it, per_file its coefficients,
    fit.yaml carries it, and the result says the data are shown corrected."""
    downloads = capture_downloads(monkeypatch)
    raw = (SERIES / "ferro_200mVs.txt").read_bytes()
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.file_uploader[0].set_value([("ferro_200mVs.txt", raw, "text/plain")]).run()
    _set_background(at)
    _fit_cdl_only(at)
    assert _shown(at)
    out = at.session_state["last_fit"][0]
    assert out.sweeps[0].background_A is not None
    assert any("fitted background is subtracted from both" in c.value for c in at.caption)
    man = json.loads(downloads["Fit manifest (JSON)"])
    ds = man["data"][0]["background"]
    assert ds["faradaic"] == "linear" and ds["windows_V"]["2"] == [[-0.2, -0.1]]
    assert set(man["fit"]["per_file"][0]["background_coef"]) == {"B0_A", "B1_A"}
    assert yaml.safe_load(downloads["Export config (fit.yaml)"])["background"]["faradaic"] == (
        "linear"
    )


def test_fit_yaml_background_is_on_raw_data_and_export_blocks_on_errors(monkeypatch):
    """With a blank matched, the exported fit.yaml's
    background still says after_blank false (fit_folder.py subtracts no blank); with a
    half-filled background window the export is disabled, not written without it."""
    downloads = capture_downloads(monkeypatch)
    raw = (SERIES / "ferro_200mVs.txt").read_bytes()
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.file_uploader[0].set_value([("ferro_200mVs.txt", raw, "text/plain")]).run()
    blank = next(u for u in at.file_uploader if u.key == "fit_blanks")
    blank.set_value([("blank_200mVs.txt", raw, "text/plain")]).run()
    _set_background(at)
    assert not at.exception
    assert "blank subtracted" in _steps(at)[1]
    body = yaml.safe_load(downloads["Export config (fit.yaml)"])
    assert body["background"]["after_blank"] is False
    at.number_input(key="fit_bg_hi_2_1").set_value(None).run()
    export = next(b for b in at.get("download_button")
                  if b.proto.label == "Export config (fit.yaml)")  # fmt: skip
    assert export.proto.disabled


def test_loaded_background_windows_on_missing_segments_block():
    """A loaded background with a window on segment 3 over
    two-segment files is reported and blocks step 3 until dropped, not silently cut."""
    from app_parts import restore as rs

    at = _load_example(AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run())
    at.session_state[rs.FIT_PENDING] = {
        "fit_bg_on": True, "fit_bg_lo_1_1": 0.45, "fit_bg_hi_1_1": 0.6,
        "fit_bg_lo_3_1": 0.0, "fit_bg_hi_3_1": 0.1,
    }  # fmt: skip
    at.run()
    assert _steps(at)[3].startswith("What to fit :red[✗]")
    assert any("windows on segment 3, which these files lack" in e.value for e in at.error)
    at.button(key="fit_bg_drop").click().run()
    assert _steps(at)[3].startswith("What to fit :green[✓]")
    assert "background linear faradaic" in _steps(at)[3]


@pytest.mark.slow
def test_suggested_start_values_go_into_the_sidebar_and_the_fit():
    """Step 2 shows the suggested-start table on the example data (E⁰ ≈ 0.22 V from E₁/₂;
    D not read, the couple is too slow); *Use as fit start* writes E⁰ into the sidebar field,
    and the fit's configuration starts from it."""
    from app_parts import restore as rs
    from app_parts.start_panel import APPLIED

    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    _load_example(at)

    def table():
        return next(e.value for e in at.get("data_editor") if "suggested" in e.value.columns)

    t = table().set_index("parameter")
    assert t.loc["E⁰ (V)", "suggested"] == pytest.approx(0.22, abs=0.01)
    assert t.loc["E⁰ (V)", "current start"] == 0.0 and bool(t.loc["E⁰ (V)", "use"])
    # the example is quasi-reversible (n·ΔE_p ≥ 93 mV): D is not read by Randles–Ševčík
    assert pd.isna(t.loc["D (cm²/s)", "suggested"]) and not t.loc["D (cm²/s)", "use"]
    assert "too slow" in t.loc["D (cm²/s)", "source"]
    assert "k⁰ (cm/s)" not in t.index  # the sidebar's default kinetics are Nernstian
    use = next(b for b in at.button if b.label == "Use as fit start")
    assert not use.disabled
    use.click().run()
    assert not at.exception and not at.error
    assert at.number_input(key="sol_E0").value == pytest.approx(t.loc["E⁰ (V)", "suggested"])
    assert at.number_input(key="sol_Dox").value == pytest.approx(7e-6)  # untouched
    cfg = at.session_state[rs.CONFIG_NOW]
    assert cfg.chemistry.E0 == pytest.approx(t.loc["E⁰ (V)", "suggested"])
    assert any("Fit start set from the diagnostics" in s.value for s in at.success)
    keys = {r["key"] for r in at.session_state[APPLIED]}
    assert keys == {"E0"}
    t2 = table().set_index("parameter")  # the table now shows the new start
    assert t2.loc["E⁰ (V)", "current start"] == pytest.approx(t.loc["E⁰ (V)", "suggested"])


def test_session_keeps_the_start_sources_and_manifest_only_what_the_fit_used():
    """The applied entries survive a session round trip (checked on load); a fit record
    lists only the entries the model still starts from."""
    from app_parts import session
    from app_parts.start_panel import APPLIED, still_applied
    from echemlab import provenance

    entry = {"parameter": "E⁰ (V)", "key": "E0", "value": 0.22, "source": "median E₁/₂",
             "files": ["a.txt"]}  # fmt: skip
    notes = []
    restored = session.start_entries(
        [{**entry, "model": "Chemistry"}, {"key": "E0"}, {**entry, "value": "x"},
         {**entry, "value": 10**400}],  # an oversized YAML integer
        notes,
    )  # fmt: skip
    assert restored == [{**entry, "model": "Chemistry"}]
    assert len(notes) == 3
    assert session.start_entries("nope", notes) == [] and "not a list" in notes[-1]
    entry = {**entry, "model": "Chemistry"}
    st.session_state[APPLIED] = [
        entry,
        {**entry, "key": "k0_cm_s", "value": 1e-3},
        # applied to a surface model before a switch: skipped, no KeyError
        {**entry, "key": "ET1.E0", "model": "SurfaceModel"},
        {**entry, "key": "S.Gamma", "model": "Chemistry"},  # a malformed session's key
    ]
    try:
        model = Chemistry(E0=0.22, k0_cm_s=2e-3)  # k⁰ edited by hand since
        from echemlab.params import Electrode

        kept = still_applied(model, Electrode(area_mm2=7.07))
        app, _ = session.snapshot()
        assert app["fit"]["start_from_diagnostics"][0] == entry
    finally:
        st.session_state.pop(APPLIED, None)
    assert [e["key"] for e in kept] == ["E0"]
    # a record with no model kind (hand-written session) matches by key
    st.session_state[APPLIED] = [{k: v for k, v in entry.items() if k != "model"}]
    try:
        assert len(still_applied(model, Electrode(area_mm2=7.07))) == 1
    finally:
        st.session_state.pop(APPLIED, None)
    rec = provenance.start_record(kept)
    assert "not results" in rec["note"] and rec["values"][0]["value"] == 0.22


def test_disabled_use_diagnose_window_says_why():
    """The disabled button's tooltip names what to set."""
    from app_parts.working_plot import copy_help

    assert "baseline window or analysis range for this sweep in step 2" in copy_help(
        "forward", False
    )
    assert "set the analysis range for this sweep in step 2" in copy_help("forward", False, 5.0)
    assert copy_help("forward", True).startswith("Copies the span")
    assert copy_help(None, False).startswith("Diagnose reads")


def test_simulate_warns_on_a_fast_step_at_r_u_0_on_the_native_engine():
    """Interim warning (narrowed to R_u = 0): native engine, EC′ with k = 1e6 s⁻¹ and no
    R_u shows engine.native_accuracy_warning as a page warning, beside the Simulate button,
    naming the remedies; behind 1 kΩ (the root path's step cap) and with a slow step it
    shows none. No run is started (on request)."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()  # Automatic: native
    at.sidebar.number_input(key="sol_Ru").set_value(0.0).run()
    at.sidebar.selectbox(key="sol_mechanism").set_value("EC'").run()
    assert not at.exception
    assert not any(w.value.startswith("Accuracy:") for w in at.warning)
    at.sidebar.number_input(key="sol_kchem").set_value(1e6).run()
    assert not at.exception
    (text,) = [w.value for w in at.warning if w.value.startswith("Accuracy:")]
    assert "with R_u = 0" in text and "Strict" in text and "Soft Potato" not in text
    at.sidebar.number_input(key="sol_Ru").set_value(1000.0).run()
    assert not any(w.value.startswith("Accuracy:") for w in at.warning)
    at.sidebar.number_input(key="sol_Ru").set_value(0.0).run()
    at.sidebar.number_input(key="sol_kchem").set_value(1.0).run()
    assert not any(w.value.startswith("Accuracy:") for w in at.warning)
