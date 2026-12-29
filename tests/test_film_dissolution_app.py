"""App side of the finite film with loss to solution (mixed.FilmBlock).

The mixed form's surface side is a Langmuir layer or a finite film with τ; a film refuses
uptake (k_ads > 0), and has no Γ_max. Simulate shows the film's content, the amount each
exchange released, its profiles on request and Da per exchange. Sessions keep the film
(`app.mixed.form.tau_film_s`, absent = a layer, so older sessions open as before); a
fit.yaml with a mixed film loads into the form. The example
`examples/synthetic_film_dissolution_series` is its script's output and fits back to its
true values.
"""

from __future__ import annotations

import importlib.util
import json
import math
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
import yaml
from streamlit.testing.v1 import AppTest
from test_app import APP, APP_TIMEOUT, MIXED_KIND, capture_downloads, mixed_app, mixed_model

from app_parts import mixed_form as mf
from app_parts.common import label
from echemlab import batch, fit, mixed
from echemlab.config import FitConfig, from_yaml, mixed_from_yaml, to_yaml
from echemlab.mixed import Exchange, MixedModel
from echemlab.params import Electrode, Waveform
from echemlab.surface import SurfaceModel

FILM, LAYER = mf.SIDES[1], mf.SIDES[0]
SAVE = "Save session (.yaml)"
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "synthetic_film_dissolution_series"


def film_model(tau: float = 0.5, k_des: float = 0.5) -> MixedModel:
    """test_app's mixed model with its layer made a film (τ) releasing S1 as Ox."""
    base = mixed_model()
    lay = SurfaceModel(couples=base.surface.couples, Gamma_mol_cm2=1e-10, tau_film_s=tau)
    return MixedModel(base.solution, lay, (Exchange(1, "Ox", 0.0, k_des),))


def _side(at: AppTest):
    """The form's Surface side radio (its key carries the widget version)."""
    return next(r for r in at.radio if r.key.startswith("m_side"))


def _tau(at: AppTest):
    """The form's τ field."""
    return next(n for n in at.number_input if n.key.startswith("m_tau"))


def _load(at: AppTest, name: str, text: str) -> AppTest:
    """Load a session file into the running app, as the sidebar's uploader does."""
    at.sidebar.file_uploader(key="session_upload").set_value(
        [(name, text.encode(), "application/x-yaml")]
    ).run()  # fmt: skip
    return at.run()


# ------------------------------------------------------------------ labels and form
def test_labels_name_the_films_tau():
    """ads.S.tau_film reads as the film's τ; the layer's keys keep their names."""
    assert label("ads.S.tau_film") == "film: τ = d²/D_ct (s)"
    assert label("ads.S.Gamma") == "layer: Γ_T at the start (mol/cm²)"
    assert label("X1.k_des") == "exchange X1 k_des (s⁻¹)"


def test_layer_from_table_builds_a_film_with_tau():
    """The couples table with τ gives a film; without, the layer as before."""
    df = mf.couples_table(film_model().surface)
    lay, problems = mf.layer_from_table(df, 2e-10, 0.7)
    assert not problems and lay.tau_film_s == 0.7 and lay.Gamma_mol_cm2 == 2e-10
    assert mf.layer_from_table(df, 2e-10)[0].tau_film_s is None


@pytest.mark.slow
def test_a_loaded_film_simulates_with_its_release_and_groups(monkeypatch):
    """A mixed film from its YAML: the form shows Finite film and τ, no Γ_max; Simulate
    exports the released amount (content + released = Γ_T0), the card names the film
    and Da, and the manifest records film_damkohler."""
    downloads = capture_downloads(monkeypatch)
    at = mixed_app(film_model())
    assert not at.exception and not at.error
    assert _side(at).value == FILM and _tau(at).value == 0.5
    assert not any(c.key.startswith("m_gmax_on") for c in at.checkbox)
    assert any("finite film" in s.value for s in at.success)
    assert any("Film Damköhler numbers" in m.value and "X1 0.25" in m.value for m in at.markdown)
    curve = pd.read_csv(StringIO(downloads["Curve (CSV)"]))
    content = curve["Gamma_S0_mol_cm2"] + curve["Gamma_S1_mol_cm2"]
    total = content + curve["released_X1_mol_cm2"]
    assert np.allclose(total, 1e-10, rtol=0, atol=1e-8 * 1e-10)
    assert curve["released_X1_mol_cm2"].iloc[-1] > 0.05e-10  # the film did lose material
    man = json.loads(downloads["Manifest (JSON)"])
    assert man["film_damkohler"] == [pytest.approx(0.25)]
    assert man["parameters"]["mixedmodel"]["surface"]["tau_film_s"] == 0.5
    assert "finite film" in man["model"]["regime"]
    at.checkbox(key="m_film_prof").check().run()
    assert not at.exception
    assert any("Fraction of each state across the film" in c.value for c in at.caption)


def test_film_profile_and_release_frames():
    """The profile frame gives fractions that sum to 1 in a film that lost nothing, and
    the released frame one column per exchange (long form)."""
    m = film_model(k_des=1e-9)
    wave = Waveform("CV", E_start=-0.2, E_vertex=0.3, scan_rate_V_s=0.1)
    sim = mixed.simulate(m, Electrode(area_mm2=7.0), wave)
    prof = mf.film_profile_frame(m, sim, len(sim.time) // 2)
    sums = prof.groupby("ξ = x/d")["fraction"].sum()
    assert np.allclose(sums, 1.0, atol=1e-6)
    rel = mf.released_frame(sim)
    assert set(rel["exchange"]) == {"X1"} and len(rel) == len(sim.time)


@pytest.mark.slow
def test_switching_a_layer_to_a_film_refuses_uptake_and_keeps_gamma_max():
    """A layer with uptake (k_ads > 0) and Γ_max switched to a film: the form says a film
    only releases; back to the layer, Γ_max is as it was."""
    base = mixed_model()
    layer = MixedModel(base.solution, base.surface, (Exchange(1, "Ox", 1e3, 0.5),), 2e-10)
    at = mixed_app(layer)
    assert not at.exception and _side(at).value == LAYER
    _side(at).set_value(FILM).run()
    assert not at.exception
    assert any("only releases" in w.value for w in at.warning), [w.value for w in at.warning]
    assert _tau(at).value == mf.DEFAULT_TAU_S
    _side(at).set_value(LAYER).run()
    assert next(c for c in at.checkbox if c.key.startswith("m_gmax_on")).value
    assert next(n for n in at.number_input if n.key.startswith("m_gmax")).value == 2e-10


# ------------------------------------------------------------------ sessions
@pytest.mark.slow
def test_a_film_survives_save_and_load_and_an_older_session_opens_a_layer(monkeypatch):
    """Save → load: the film and its τ come back (app.mixed.form.tau_film_s). The same
    session without that key, as saved by older versions, opens the layer."""
    downloads = capture_downloads(monkeypatch)
    at = mixed_app(film_model())
    _tau(at).set_value(0.8).run()
    saved = yaml.safe_load(downloads[SAVE])
    assert saved["app"]["mixed"]["form"]["tau_film_s"] == 0.8
    text = yaml.safe_dump(saved, allow_unicode=True)
    new = _load(AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run(), "s.yaml", text)
    assert not new.exception
    assert _side(new).value == FILM and _tau(new).value == 0.8
    del saved["app"]["mixed"]["form"]["tau_film_s"]
    old = _load(AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run(), "old.yaml",
                yaml.safe_dump(saved, allow_unicode=True))  # fmt: skip
    assert not old.exception
    assert _side(old).value == LAYER
    assert not any("not restored" in str(w.value) for w in old.sidebar.warning)


@pytest.mark.slow
def test_a_layer_session_writes_no_tau(monkeypatch):
    """A mixed layer's session has no tau_film_s: older echem-lab versions read it."""
    downloads = capture_downloads(monkeypatch)
    at = mixed_app()
    assert "tau_film_s" not in yaml.safe_load(downloads[SAVE])["app"]["mixed"]["form"]
    assert not at.exception


# ------------------------------------------------------------------ fit.yaml and fit card
def test_a_film_fit_yaml_round_trips_and_cites_the_film():
    """fit.yaml of a mixed film: τ and the fit key read back; the header cites the film's
    papers, which a layer's file does not."""
    cfg = FitConfig(film_model(), Electrode(area_mm2=7.0), Waveform("CV", -0.2, 0.9, 0.1),
                    ["ads.S.Gamma", "ads.S.tau_film", "X1.k_des"])  # fmt: skip
    text = to_yaml(cfg)
    assert "mixed.FILM_CITATIONS" in text and "aoki1983" in text
    back = from_yaml(text)
    assert back.chemistry == film_model() and back.fit == cfg.fit
    assert mixed_from_yaml(text).surface.tau_film_s == 0.5
    layer = FitConfig(mixed_model(), cfg.electrode, cfg.waveform, ["ads.S.Gamma"])
    assert "FILM_CITATIONS" not in to_yaml(layer)


def test_the_fit_card_of_a_mixed_film_names_its_groups_and_damkohler():
    """fit._with_film_groups: a mixed film's card carries Da per exchange, and w, κ, Λ_f
    per sweep when its couples are kinetic; a mixed layer's card is unchanged."""
    from dataclasses import replace

    m = film_model(tau=2.0, k_des=0.1)
    m = replace(m, surface=replace(m.surface, couples=(replace(m.surface.couples[0], ks_s=1.0),)))
    prepared = [SimpleNamespace(name="a", wave=Waveform("CV", -0.2, 0.9, 0.1))]
    card = fit._with_film_groups(mixed.describe(m), m, prepared)
    assert card["film_damkohler"] == [pytest.approx(0.2)]
    assert card["film_groups"]["a"]["kappa"] == [pytest.approx(2.0)]
    plain = fit._with_film_groups(mixed.describe(mixed_model()), mixed_model(), prepared)
    assert "film_damkohler" not in plain and "film_groups" not in plain


# ------------------------------------------------------------------ the example
def _script():
    """The example's generator as a module."""
    spec = importlib.util.spec_from_file_location(
        "make_film_dissolution", EXAMPLE.parent / "make_synthetic_film_dissolution.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    return script


@pytest.mark.slow
def test_the_example_files_are_what_their_script_writes(tmp_path, monkeypatch):
    """examples/synthetic_film_dissolution_series is its script's output, byte for byte;
    every file holds three complete cycles whose anodic charge falls cycle by cycle."""
    script = _script()
    monkeypatch.setattr(script, "OUT", tmp_path)
    script.main()
    for name in [f"med_film_{mv}mVs.txt" for mv in script.RATES_MV] + ["fit.yaml"]:
        assert (tmp_path / name).read_bytes() == (EXAMPLE / name).read_bytes(), name
    for mv in script.RATES_MV:
        a = np.loadtxt(EXAMPLE / f"med_film_{mv}mVs.txt", delimiter=",", skiprows=5)
        bounds, note = batch.count_cycles(a[:, 0])
        assert len(bounds) == script.N_CYCLES and not note
        q = [np.clip(a[lo:hi, 1], 0, None).sum() for lo, hi in bounds]
        assert q[0] > q[1] > q[2], (mv, q)


@pytest.mark.slow
def test_the_example_fit_yaml_loads_into_the_app():
    """Loaded as a session: mixed mode, the form on Finite film with fit.yaml's τ."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at = _load(at, "fit.yaml", (EXAMPLE / "fit.yaml").read_text(encoding="utf-8"))
    assert not at.exception and not at.error
    assert at.segmented_control(key="model_kind").value == MIXED_KIND
    assert _side(at).value == FILM and _tau(at).value == 0.6


@pytest.mark.slow
def test_the_example_fits_back_to_its_true_values(tmp_path):
    """The README's claim: fit_folder.py on the folder (every cycle of each file at once)
    returns Γ_T and τ within 2 %, both E⁰′ within 2 mV and k_des within 5 %, per file."""
    script = _script()
    truth = {k: script.TRUTH.get(k) for k in script.FIT_KEYS}
    cfg_text = (EXAMPLE / "fit.yaml").read_text(encoding="utf-8")
    _, table = batch.run(EXAMPLE, cfg_text, out_dir=tmp_path, workers=3)
    assert len(table) == 3 and (table["status"] == "ok").all(), table["message"].tolist()
    assert (table["cycles_in_file"] == script.N_CYCLES).all()
    for _, row in table.iterrows():
        assert row["ads.S.Gamma"] == pytest.approx(truth["ads.S.Gamma"], rel=0.02)
        assert row["ads.S.tau_film"] == pytest.approx(truth["ads.S.tau_film"], rel=0.02)
        assert row["ads.ET1.E0"] == pytest.approx(truth["ads.ET1.E0"], abs=2e-3)
        assert row["ads.ET2.E0"] == pytest.approx(truth["ads.ET2.E0"], abs=2e-3)
        assert row["X1.k_des"] == pytest.approx(truth["X1.k_des"], rel=0.05)
        assert "finite film" in row["model_regime"]
    assert math.isfinite(table["X1.k_des_err"].iloc[0])
