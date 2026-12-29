"""App side: mixed models with every surface law, on every geometry.

The mixed form's layer takes the surface models' laws (Frumkin coefficients, a Gaussian E⁰′
dispersion, the 1e⁻/1H⁺ square with its pKa, k_H and pH) through the surface sidebar's own
fields (sidebar.surface_law_fields), and a λ (eV) column for Marcus–Hush–Chidsey couples.
The mixed sidebar's electrode has the solution models' geometries. Sessions keep the law
(`app.mixed.form.law`, absent = Langmuir, so older sessions open as before) and the
geometry (`m_geometry`, `m_radius_um`, `m_length_mm`); the saved formats (mixed-model YAML,
fit.yaml, read by the CLI and batch through config.from_yaml) round-trip every law on every
geometry.
"""

from __future__ import annotations

import math

import pandas as pd
import pytest
import yaml
from streamlit.testing.v1 import AppTest
from test_app import APP, APP_TIMEOUT, MIXED_KIND, capture_downloads, mixed_app, mixed_model

from app_parts import mixed_form as mf
from app_parts import session as ses
from app_parts.sidebar import DISC, OTHER_SHAPE, electrode_widgets, law_placeholders
from echemlab import reference as refel
from echemlab.config import FitConfig, from_yaml, mixed_from_yaml, mixed_to_yaml, to_yaml
from echemlab.mixed import Exchange, MixedModel
from echemlab.params import Electrode, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel, SurfaceSquare

SAVE = "Save session (.yaml)"


def lawful(law: str) -> MixedModel:
    """test_app's mixed model with its layer under `law` (non-placeholder values, so a
    round trip that fell back to the placeholders would show)."""
    base = mixed_model()
    bv = SurfaceCouple(E0=0.1, ks_s=20.0, alpha=0.4)
    lay = {
        "frumkin": SurfaceModel(couples=(bv,), Gamma_mol_cm2=1e-10, beta=0.1, gamma=0.05,
                                lam=0.7, mu=0.15),
        "dispersion": SurfaceModel(couples=(bv,), Gamma_mol_cm2=1e-10, sigma_E0_V=0.045),
        "square": SurfaceModel(couples=(bv,), Gamma_mol_cm2=1e-10, square=SurfaceSquare(
            pH=6.5, pKa_ox=4.2, pKa_red=8.7, ks_s=30.0, alpha=0.45, kH_ox=3e9, kH_red=4e9)),
        "square_rev": SurfaceModel(couples=(SurfaceCouple(E0=0.1),), Gamma_mol_cm2=1e-10,
                                   square=SurfaceSquare(pH=6.0, pKa_ox=4.5, pKa_red=8.5)),
        "marcus": SurfaceModel(couples=(replace_lambda(bv, 0.8),), Gamma_mol_cm2=1e-10),
        "layer": base.surface,
    }[law]  # fmt: skip
    return MixedModel(base.solution, lay, (Exchange(1, "Ox", 0.0, 0.3),))


def replace_lambda(c: SurfaceCouple, lam: float) -> SurfaceCouple:
    """The couple with Marcus kinetics at λ = lam eV."""
    return SurfaceCouple(E0=c.E0, n=c.n, ks_s=c.ks_s, alpha=c.alpha, lambda_eV=lam)


LAWS = ("frumkin", "dispersion", "square", "square_rev", "marcus", "layer")
GEOMS = (
    Electrode(area_mm2=7.0),
    Electrode.disc(1.5),
    Electrode(geometry="sphere", radius_um=10.0),
    Electrode(geometry="hemisphere", radius_um=25.0),
    Electrode(geometry="cylinder", radius_um=7.5, length_mm=2.0),  # not the field defaults,
)


# ------------------------------------------------------------------ form helpers (no app)
@pytest.mark.parametrize("law", LAWS)
def test_the_form_rebuilds_every_law_from_its_table_and_fields(law):
    """Couples table + Γ_T + the law's fields give back the layer: what a loaded file
    starts the form from is what the form then builds."""
    lay = lawful(law).surface
    regime = mf.layer_law(lay)
    assert regime == {"square_rev": "square", "marcus": "layer"}.get(law, law)
    built, problems = mf.layer_from_table(mf.couples_table(lay), lay.Gamma_mol_cm2)
    assert not problems
    pH = lay.square.pH if lay.square is not None else mf.DEFAULT_PH
    assert mf.apply_law(built, regime, mf.law_values(lay), pH) == lay


def test_the_square_asks_for_its_kinetic_fields_only_when_couple_1_is_kinetic():
    """A square is all reversible or all kinetic (surface.validate): couple 1 decides."""
    kin, rev = lawful("square").surface, lawful("square_rev").surface
    assert mf.law_keys(kin, "square") == (*mf.LAW_KEYS["square"], *mf.SQUARE_KINETIC_KEYS)
    assert mf.law_keys(rev, "square") == mf.LAW_KEYS["square"]
    # the placeholders follow: a reversible couple gets the reversible square
    placeholder = law_placeholders(SurfaceModel(couples=(SurfaceCouple(),)), "square")
    assert placeholder.square.rates == (math.inf,) * 3
    placeholder.validate()
    law_placeholders(SurfaceModel(couples=(SurfaceCouple(ks_s=10.0),)), "square").validate()


def test_an_older_couples_table_reads_as_butler_volmer():
    """An older session has no λ (eV) column: its couples are Butler–Volmer."""
    old = mf.couples_table(lawful("marcus").surface).drop(columns="λ (eV)")
    lay, problems = mf.layer_from_table(old, 1e-10)
    assert not problems and lay.couples[0].lambda_eV is None
    assert list(mf.full_couples(old).columns) == mf.COUPLE_COLS
    lay, _ = mf.layer_from_table(mf.couples_table(lawful("marcus").surface), 1e-10)
    assert lay.couples[0].lambda_eV == 0.8


def test_an_editor_whose_states_change_starts_from_the_table_as_edited():
    """Switching to the square (four states) made a new exchanges editor that
    restarted from the loaded table, losing the edits; it starts from the held table now,
    and under an unchanged key keeps its first start (its edits are relative to it)."""
    loaded, edited = pd.DataFrame({"k": [1.0]}), pd.DataFrame({"k": [2.0, 3.0]})
    base = {"v": 0, "exchanges": loaded}
    held = {"v": 0}
    assert mf._table_start(held, None, base, "exchanges", 2) is loaded
    last = {**held, "exchanges": edited}
    held = {"v": 0}
    assert mf._table_start(held, last, base, "exchanges", 2) is loaded  # same editor
    last = {**held, "exchanges": edited}
    held = {"v": 0}
    assert mf._table_start(held, last, base, "exchanges", 4) is edited  # a new editor
    last = {**held, "exchanges": edited}
    assert mf._table_start({"v": 0}, last, base, "exchanges", 4) is edited  # kept
    assert mf._table_start({"v": 1}, last, base, "exchanges", 4) is loaded  # a new version


def test_the_layers_charge_scale_uses_the_electrodes_own_area():
    """Simulate's F·A·Γ_T took the planar default area on a sphere (×5.6e3)."""
    sphere = GEOMS[2]
    want = 96485.33212 * 4 * math.pi * (10e-6) ** 2 * 1e-10 * 1e4
    assert mf.layer_charge_C(mixed_model(), sphere) == pytest.approx(want, rel=1e-6, abs=0)
    assert mf.layer_charge_C(mixed_model(), GEOMS[0]) == pytest.approx(
        96485.33212 * 7.0e-6 * 1e-6, rel=1e-6, abs=0
    )


def test_a_session_law_block_is_checked():
    """A hand-edited law block is refused by name; absent, the Langmuir layer."""
    assert ses.mixed_law_from_block(None) == {"law": "layer", "law_values": {}}
    got = ses.mixed_law_from_block({"regime": "frumkin", "values": {"S.lambda": 0.7}, "pH": 5})
    assert got == {"law": "frumkin", "law_values": {"S.lambda": 0.7}, "pH": 5.0}
    for bad, match in (
        ({"regime": "film"}, "unknown layer law"),
        ({"regime": "frumkin", "values": {"ET1.E0": 0.1}}, "not a field"),
        ({"regime": "frumkin", "values": {"S.beta": "x"}}, "must be a number"),
        ({"regime": "frumkin", "values": {"S.beta": math.inf}}, "finite"),
        ({"regime": "square", "pH": 30}, "pH|range|between|outside"),
        ("frumkin", "block"),
    ):
        with pytest.raises(ValueError, match=match):
            ses.mixed_law_from_block(bad)


@pytest.mark.parametrize("electrode", GEOMS, ids=lambda e: e.geometry + str(e.disc_radius_mm))
def test_electrode_widgets_cover_every_geometry(electrode):
    """What a loaded fit.yaml puts into the mixed sidebar's electrode fields."""
    out = electrode_widgets(electrode, "m_", "m_")
    assert out["m_geometry"] == electrode.geometry
    if electrode.geometry != "planar":
        assert out["m_radius_um"] == electrode.radius_um
        assert out["m_length_mm"] == electrode.length_mm
    elif electrode.disc_radius_mm is not None:
        assert out["m_shape"] == DISC and out["m_disc_radius"] == 1.5
    else:
        assert out["m_shape"] == OTHER_SHAPE and out["m_area"] == 7.0
    for key, value in out.items():  # every one of them is a key a session restores
        assert ses.sidebar_key(key) and ses.checked(key, value) == value


def test_a_mixed_square_anchors_the_reference_at_its_layers_pH():
    """RHE offsets of a mixed square refer to its layer's pH (reference.anchor)."""
    assert refel.anchor(lawful("square"))[0] == 6.5
    assert refel.anchor(mixed_model())[0] is None


def test_the_form_upload_takes_the_electrode_of_a_fit_yaml():
    """A fit.yaml loaded in the form names its electrode (any geometry); a mixed-model
    file names none."""
    sphere = GEOMS[2]
    cfg = FitConfig(lawful("frumkin"), sphere, Waveform("CV", -0.2, 0.9, 0.1), ["ads.S.Gamma"])
    assert mf.upload_electrode(to_yaml(cfg)) == sphere
    assert mf.upload_electrode(mixed_to_yaml(lawful("frumkin"))) is None


# ------------------------------------------------------------------ saved formats
@pytest.mark.parametrize("law", LAWS)
def test_the_mixed_model_file_round_trips_every_law(law):
    """mixed_to_yaml → mixed_from_yaml keeps the law's every field."""
    model = lawful(law)
    assert mixed_from_yaml(mixed_to_yaml(model)) == model


@pytest.mark.parametrize("electrode", GEOMS, ids=lambda e: e.geometry + str(e.disc_radius_mm))
@pytest.mark.parametrize("law", LAWS)
def test_the_fit_yaml_round_trips_every_law_on_every_geometry(law, electrode):
    """fit.yaml (what fit_folder and batch read, config.from_yaml) of each law on each
    geometry: model, electrode and the law's fit keys come back."""
    model = lawful(law)
    keys = [k for k in model.param_keys() if k.startswith(("ads.S.", "ads.SQ.", "ads.ET1."))]
    cfg = FitConfig(model, electrode, Waveform("CV", -0.2, 0.9, 0.1), keys)
    back = from_yaml(to_yaml(cfg))
    assert back.chemistry == model and back.electrode == electrode and back.fit == keys
    assert to_yaml(back) == to_yaml(cfg)


# ------------------------------------------------------------------ app (small, slow)
def _law(at: AppTest):
    """The form's Layer law radio (its key carries the widget version)."""
    return next(r for r in at.radio if r.key.startswith("m_law"))


def _field(at: AppTest, key: str):
    """The form's field of law key `key` (e.g. 'S.lambda')."""
    return next(n for n in at.number_input if n.key.startswith(f"m_law_{key}"))


@pytest.mark.slow
def test_a_frumkin_layer_loads_edits_and_survives_a_session(monkeypatch):
    """A Frumkin mixed model loads into the form with its four coefficients; an edit
    reaches the model; save → load brings the law and the edit back."""
    downloads = capture_downloads(monkeypatch)
    at = mixed_app(lawful("frumkin"))
    assert not at.exception
    assert mf.MIXED_LAWS[_law(at).value] == "frumkin"
    assert _field(at, "S.lambda").value == 0.7 and _field(at, "S.mu").value == 0.15
    _field(at, "S.beta").set_value(0.2).run()
    assert any("Mixed model complete" in s.value for s in at.success)
    text = downloads[SAVE]  # read now: the next app run draws its own Save button
    saved = yaml.safe_load(text)
    law = saved["app"]["mixed"]["form"]["law"]
    assert law["regime"] == "frumkin" and law["values"]["S.beta"] == 0.2
    assert mixed_from_yaml(text).surface.beta == 0.2  # the model, built
    new = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    new.sidebar.file_uploader(key="session_upload").set_value(
        [("s.yaml", text.encode(), "application/x-yaml")]
    ).run()
    new.run()
    assert not new.exception
    assert mf.MIXED_LAWS[_law(new).value] == "frumkin"
    assert _field(new, "S.beta").value == 0.2 and _field(new, "S.lambda").value == 0.7
    assert not any("differ" in str(w.value) for w in new.sidebar.warning)


@pytest.mark.slow
def test_a_square_on_a_sphere_loads_from_a_fit_yaml():
    """A fit.yaml of a kinetic mixed square on a 10 µm sphere loads through the session
    uploader: the sidebar's geometry and radius, the square's pH and fields, four states."""
    cfg = FitConfig(lawful("square"), GEOMS[2], Waveform("CV", -0.2, 0.9, 0.1),
                    ["ads.S.Gamma", "ads.SQ.pKa_ox"])  # fmt: skip
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.sidebar.file_uploader(key="session_upload").set_value(
        [("fit.yaml", to_yaml(cfg).encode(), "application/x-yaml")]
    ).run()
    at.run()
    assert not at.exception, at.exception
    assert at.sidebar.selectbox(key="m_geometry").value == "sphere"
    assert at.sidebar.number_input(key="m_radius_um").value == 10.0
    assert mf.MIXED_LAWS[_law(at).value] == "square"
    assert next(n for n in at.number_input if n.key.startswith("m_pH")).value == 6.5
    assert _field(at, "SQ.kH_red").value == 4e9
    assert any("S3 HOx" in m.value for m in at.markdown)
    assert any("Mixed model complete" in s.value for s in at.success)


@pytest.mark.slow
def test_switching_laws_keeps_the_typed_values_and_a_layer_session_writes_no_law(monkeypatch):
    """Langmuir → dispersion (σ edited) → Langmuir → dispersion: σ as typed. A Langmuir
    layer's session has no law block and no λ column (older versions read it)."""
    downloads = capture_downloads(monkeypatch)
    at = mixed_app()
    form = yaml.safe_load(downloads[SAVE])["app"]["mixed"]["form"]
    assert "law" not in form and "λ (eV)" not in form["couples"]["columns"]
    names = {v: k for k, v in mf.MIXED_LAWS.items()}
    _law(at).set_value(names["dispersion"]).run()
    _field(at, "S.sigma_E0").set_value(0.05).run()
    _law(at).set_value(names["layer"]).run()
    _law(at).set_value(names["dispersion"]).run()
    assert _field(at, "S.sigma_E0").value == 0.05
    # back on Langmuir, the session keeps σ for when dispersion is chosen again
    _law(at).set_value(names["layer"]).run()
    text = downloads[SAVE]  # read now: the next app run draws its own Save button
    law = yaml.safe_load(text)["app"]["mixed"]["form"]["law"]
    assert law["regime"] == "layer" and law["values"] == {"S.sigma_E0": 0.05}
    assert mixed_from_yaml(text).surface.sigma_E0_V == 0  # the model built is Langmuir
    assert not at.exception
    new = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    new.sidebar.file_uploader(key="session_upload").set_value(
        [("s.yaml", text.encode(), "application/x-yaml")]
    ).run()
    new.run()
    assert mf.MIXED_LAWS[_law(new).value] == "layer"
    _law(new).set_value(names["dispersion"]).run()
    assert _field(new, "S.sigma_E0").value == 0.05  # restored, not the 0.03 placeholder
    assert not new.exception


@pytest.mark.slow
def test_the_form_uploader_puts_a_fit_yamls_cylinder_into_the_sidebar(monkeypatch):
    """A fit.yaml loaded in the form itself (not the session uploader): the model goes to
    the form, its cylinder to the sidebar (MIXED_ELECTRODE_PENDING, one rerun); a session
    saved then brings the cylinder back."""
    downloads = capture_downloads(monkeypatch)
    cyl = GEOMS[4]
    cfg = FitConfig(lawful("dispersion"), cyl, Waveform("CV", -0.2, 0.9, 0.1), ["ads.S.Gamma"])
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.segmented_control(key="model_kind").set_value(MIXED_KIND).run()
    up = next(u for u in at.file_uploader if u.key == "mixed_upload")
    up.set_value([("fit.yaml", to_yaml(cfg).encode(), "application/x-yaml")]).run()
    assert not at.exception, at.exception
    assert at.sidebar.selectbox(key="m_geometry").value == "cylinder"
    assert at.sidebar.number_input(key="m_length_mm").value == 2.0
    assert at.sidebar.number_input(key="m_radius_um").value == 7.5
    assert mf.MIXED_LAWS[_law(at).value] == "dispersion"
    assert _field(at, "S.sigma_E0").value == 0.045
    assert any("Mixed model complete" in s.value for s in at.success)
    text = downloads[SAVE]
    assert from_yaml(text.replace("fit: []", "fit: [ads.S.Gamma]")).electrode == cyl
    new = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    new.sidebar.file_uploader(key="session_upload").set_value(
        [("s.yaml", text.encode(), "application/x-yaml")]
    ).run()
    new.run()
    assert not new.exception
    assert new.sidebar.selectbox(key="m_geometry").value == "cylinder"
    assert new.sidebar.number_input(key="m_radius_um").value == 7.5
    assert new.sidebar.number_input(key="m_length_mm").value == 2.0
    assert _field(new, "S.sigma_E0").value == 0.045
