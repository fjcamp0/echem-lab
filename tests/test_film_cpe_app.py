"""App side of the kinetic finite film and the CPE capacitance.

The sidebar's film takes Butler–Volmer and Marcus kinetics, with k_s = k⁰/d and κ shown;
Simulate and Fit data show w, κ and Λ_f; Simulate adds an optional CPE current; Fit data
fits a CPE in place of C_dl (α fitted or held, Q per file or shared); sessions keep all of
it, and an older session (film named "Nernstian", no CPE) still opens.
"""

from __future__ import annotations

import importlib.util
import json
import math
from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from streamlit.testing.v1 import AppTest
from test_app import APP, APP_TIMEOUT, capture_downloads, surface_app

from app_parts import background_panel as bgp
from app_parts import fit_cv
from app_parts import session as sess
from app_parts import sidebar as sbar
from app_parts import simulate_tab as simt
from echemlab import background as bgm
from echemlab import fit, surface
from echemlab.config import from_yaml
from echemlab.params import Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

FILM = "Finite film (Aoki)"
SAVE = "Save session (.yaml)"


def _film_app(kinetics: str) -> AppTest:
    """Surface app on the finite film with this kinetics."""
    at = surface_app()
    at.sidebar.selectbox(key="s_regime").set_value(FILM).run()
    at.sidebar.radio(key="s_kinetics").set_value(kinetics).run()
    return at


def _load(at: AppTest, name: str, text: str) -> AppTest:
    """Load a session file into the running app, as the sidebar's uploader does."""
    at.sidebar.file_uploader(key="session_upload").set_value(
        [(name, text.encode(), "application/x-yaml")]
    ).run()  # fmt: skip
    return at.run()


# ------------------------------------------------------------------ film kinetics
def test_kinetic_film_form_simulates_and_shows_its_groups(monkeypatch):
    """BV film: k_s labelled k⁰/d, κ in the sidebar, w/κ/Λ_f on Simulate and in the
    manifest; the Nernstian film shows no groups (it has none)."""
    downloads = capture_downloads(monkeypatch)
    at = _film_app("butler_volmer")
    assert not at.exception and not at.error
    labels = [n.label for n in at.sidebar.number_input]
    assert "couple 1 k_s = k⁰/d (s⁻¹)" in labels and "couple 1 α" in labels
    assert "τ = d²/D_ct (s)" in labels
    assert any(c.value.startswith("κ = k_s·τ = 10") for c in at.sidebar.caption)
    assert any("Film groups" in m.value for m in at.markdown)
    assert any("Butler–Volmer boundary" in m.value for m in at.markdown)
    man = json.loads(downloads["Manifest (JSON)"])
    groups = man["film_groups"]
    assert groups["kappa"] == [pytest.approx(10.0)]  # k_s = 10 s⁻¹ placeholder, τ = 1 s
    v = at.sidebar.number_input(key="s_rate").value
    model = SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=10.0),), tau_film_s=1.0)
    want = surface.film_groups(model, Waveform("CV", -0.2, 0.6, v))
    assert groups["w"] == [pytest.approx(want["w"][0])]
    assert groups["Lambda_f"] == [pytest.approx(want["Lambda_f"][0])]

    at.sidebar.radio(key="s_kinetics").set_value("nernst").run()
    assert not at.exception and not at.error
    assert not any("Film groups" in m.value for m in at.markdown)
    assert "film_groups" not in json.loads(downloads["Manifest (JSON)"])


def test_marcus_film_asks_for_lambda_and_simulates():
    """Marcus at the film boundary: λ instead of α, no refusal."""
    at = _film_app("marcus")
    assert not at.exception and not at.error
    labels = [n.label for n in at.sidebar.number_input]
    assert "couple 1 λ, reorganisation energy (eV)" in labels and "couple 1 α" not in labels
    assert any("Marcus" in m.value and "boundary" in m.value for m in at.markdown)


def test_film_groups_frame_reads_one_sweep_or_a_fit_card():
    """One sweep's groups give a row per couple; a fit card's give a row per file and couple,
    and a file without groups (Nernstian) is left out."""
    one = {"w": [0.5, 2.0], "kappa": [10.0, 1.0], "Lambda_f": [20.0, 0.7]}
    df = simt.film_groups_frame(one)
    assert list(df.columns) == ["couple", "w", "κ", "Λ_f"] and len(df) == 2
    card = simt.film_groups_frame({"a.txt": one, "b.txt": None})
    assert card["file"].tolist() == ["a.txt", "a.txt"]


# ------------------------------------------------------------------ CPE in Simulate
def test_simulate_adds_the_cpe_current_and_records_it(monkeypatch):
    """At α = 1 the CPE current is Q·v on the steady part of each sweep; the curve keeps the
    Faradaic and CPE parts, the manifest the CPE; behind R_u the
    library runs it through R_u: no separate parts, the manifest says where it ran."""
    downloads = capture_downloads(monkeypatch)
    at = surface_app()
    at.radio(key=sbar.SIM_CAP_KIND).set_value(sbar.CAP_CPE).run()
    at.number_input(key=sbar.SIM_CPE_ALPHA).set_value(1.0).run()
    at.number_input(key=sbar.SIM_CPE_Q).set_value(4.0).run()
    assert not at.exception and not at.error
    curve = pd.read_csv(StringIO(downloads["Curve (CSV)"]))
    v = at.sidebar.number_input(key="s_rate").value
    mid = len(curve) // 4  # middle of the forward sweep
    assert curve["cpe_A"].iloc[mid] == pytest.approx(4e-6 * v, rel=1e-9)
    assert np.allclose(curve["current_A"], curve["faradaic_A"] + curve["cpe_A"])
    man = json.loads(downloads["Manifest (JSON)"])
    assert man["capacitance"]["kind"] == "cpe" and man["capacitance"]["alpha"] == 1.0
    # the sanity checks still read the Faradaic current: the closed forms still agree
    assert any(m.label.startswith("Peak current") for m in at.metric)

    at.sidebar.number_input(key="s_Ru").set_value(100.0).run()
    assert not at.exception and not at.error
    behind = pd.read_csv(StringIO(downloads["Curve (CSV)"]))
    assert "cpe_A" not in behind and "faradaic_A" not in behind
    # the capacitor (α = 1) charged through R_u: about Q·v on the steady forward sweep
    assert behind["current_A"].iloc[mid] > curve["faradaic_A"].iloc[mid] + 2e-6 * v
    man = json.loads(downloads["Manifest (JSON)"])
    assert "through R_u" in man["capacitance"]["added_to"]


def test_add_cpe_matches_the_engine_column():
    """add_cpe is background.cpe_current on the curve's own times, nothing else."""
    wave = Waveform("CV", 0.0, 0.5, 0.1)
    t = np.linspace(0, 10, 201)
    df = pd.DataFrame({"time_s": t, "potential_V": 0.0, "current_A": 1e-6})
    out = simt.add_cpe(df, wave, sbar.SimCapacitance(2e-6, 0.8, sbar.CAP_CPE))
    assert np.allclose(out["cpe_A"], bgm.cpe_current(wave, t, 2e-6, 0.8), rtol=0, atol=0)
    assert simt.add_cpe(df, wave, None) is df


# ------------------------------------------------------------------ CPE in Fit data
TRUTH = SurfaceModel(couples=(SurfaceCouple(E0=0.15),), Gamma_mol_cm2=2e-10)
Q_TRUE, ALPHA_TRUE = 6e-6, 0.8  # F s^(α−1), and α typical of a rough or porous electrode


def _cpe_cv_bytes(rate: float, seed: int) -> bytes:
    """A reversible-layer CV plus a CPE current (Q_TRUE, ALPHA_TRUE) and 0.1 % noise, µA."""
    wave = Waveform("CV", E_start=-0.2, E_vertex=0.9, scan_rate_V_s=rate)
    sim = surface.simulate(TRUTH, 7.07e-6, wave, points_per_volt=300)
    i = sim.current + bgm.cpe_current(wave, sim.time, Q_TRUE, ALPHA_TRUE)
    i += 0.001 * np.abs(i).max() * np.random.default_rng(seed).standard_normal(i.size)
    rows = "\n".join(f"{e:.6f}, {c * 1e6:.8g}" for e, c in zip(sim.potential, i))
    return f"Scan Rate (V/s) = {rate}\n\nPotential/V, Current/µA\n{rows}\n".encode()


def _cpe_fit_app(monkeypatch=None) -> AppTest:
    """Surface app on the true layer, two CPE-carrying CVs uploaded, CPE chosen in step 3."""
    at = surface_app()
    at.sidebar.number_input(key="s_S.Gamma").set_value(2e-10).run()
    at.sidebar.number_input(key="s_ET1.E0").set_value(0.15).run()
    at.file_uploader[0].set_value(
        [(f"cpe_{v:g}Vs.txt", _cpe_cv_bytes(v, k), "text/plain")
         for k, v in enumerate((0.05, 0.5))]
    ).run()  # fmt: skip
    at.selectbox(key=bgp.CAP_KIND_KEY).set_value("cpe").run()
    return at


def test_a_cpe_fit_recovers_alpha_and_q_and_records_them(monkeypatch):
    """Q per file and α fitted (the model held at the truth): both recovered; the per-file
    table and the parameters CSV give Q in µF s^(α−1), fit.yaml the capacitance block."""
    downloads = capture_downloads(monkeypatch)
    at = _cpe_fit_app()
    pick = "fit_names_SurfaceModel"
    assert "CPE exponent α" in at.multiselect(key=pick).options  # options read as labels
    at.multiselect(key=pick).set_value([fit.CAPACITANCE, bgm.ALPHA_KEY]).run()
    assert not at.exception and not at.error
    cfg = from_yaml(downloads["Export config (fit.yaml)"])
    assert cfg.capacitance == bgm.CPE(bgp.CPE_ALPHA_START, False)
    assert cfg.fit == [fit.CAPACITANCE, bgm.ALPHA_KEY]
    next(b for b in at.button if b.label == "Fit").click().run()
    assert not at.exception and not at.error
    out = at.session_state["last_fit"][0]
    assert out.capacitance["alpha_fitted"] and out.values[bgm.ALPHA_KEY] == pytest.approx(
        ALPHA_TRUE, abs=0.01
    )
    for sf in out.sweeps:
        assert sf.cpe_Q_uF == pytest.approx(Q_TRUE * 1e6, rel=0.05) and math.isnan(sf.cdl_uF)
    per_file = next(t.value for t in at.table if "file" in t.value.columns)
    assert "CPE Q (µF s^(α−1))" in per_file.columns and "C_dl (µF)" not in per_file.columns
    assert any(c.value.startswith("CPE in place of C_dl") for c in at.caption)
    man = json.loads(downloads["Fit manifest (JSON)"])
    assert man["fit"]["capacitance"]["kind"] == "cpe"
    assert "CPE_Q_uF" in man["fit"]["per_file"][0] and "Cdl_uF" not in man["fit"]["per_file"][0]
    params = pd.read_csv(StringIO(downloads["Fitted parameters (CSV)"]))
    assert (params["parameter"] == "CPE Q (µF s^(α−1))").sum() == 2


def test_a_cpe_without_q_blocks_the_fit_and_behind_ru_does_not():
    """The CPE needs its Q among the fitted names; behind R_u it is not refused by
    the app: the fit runs its R–C ladder through R_u."""
    at = _cpe_fit_app()
    pick = "fit_names_SurfaceModel"
    at.multiselect(key=pick).set_value(["S.Gamma"]).run()
    assert any("fitted through its Q" in e.value for e in at.error)
    assert next(b for b in at.button if b.label == "Fit").disabled
    at.multiselect(key=pick).set_value(["S.Gamma", fit.CAPACITANCE]).run()
    assert not any("fitted through its Q" in e.value for e in at.error)
    at.sidebar.number_input(key="s_Ru").set_value(200.0).run()
    assert not at.exception and not any("behind R_u" in e.value for e in at.error)
    assert any("R–C ladder through R_u" in c.value for c in at.caption)
    assert not next(b for b in at.button if b.label == "Fit").disabled
    # back to C_dl: α leaves the options and nothing blocks
    at.sidebar.number_input(key="s_Ru").set_value(0.0).run()
    at.selectbox(key=bgp.CAP_KIND_KEY).set_value("double_layer").run()
    assert "CPE exponent α" not in at.multiselect(key=pick).options
    assert not at.error


def test_parameters_table_and_cells_with_a_held_alpha():
    """α held: a shared row without an error; Q per file under its unit."""
    sweeps = [fit.SweepFit(name="a", scan_rate_V_s=0.1, potential=np.zeros(1),
                           measured_A=np.zeros(1), simulated_A=np.zeros(1), cdl_uF=math.nan,
                           cdl_err_uF=math.nan, rmse_A=0.0, r2=1.0, fitted=np.ones(1, bool),
                           n_points=1, cpe_Q_uF=5.0, cpe_Q_err_uF=0.1)]  # fmt: skip
    cap = {"kind": "cpe", "alpha": 0.9, "alpha_fitted": False, "share_Q": False,
           "Q_unit": "µF s^(α−1)"}  # fmt: skip
    out = fit.FitOutcome(values={}, errors={}, success=True, message="", n_evaluations=1,
                         rmse_A=0.0, r2=1.0, sweeps=sweeps, capacitance=cap)  # fmt: skip
    df = fit_cv.parameters_table(out, True)
    held = df[df["key"] == bgm.ALPHA_KEY].iloc[0]
    assert held["value"] == 0.9 and math.isnan(held["err_1sigma"])
    q = df[df["table"] == "per_file"].iloc[0]
    assert q["parameter"] == "CPE Q (µF s^(α−1))" and q["value"] == 5.0
    assert fit_cv.capacitance_cell(sweeps[0], cap) == {"CPE Q (µF s^(α−1))": "5 ± 0.1"}
    assert "held" in fit_cv.cpe_caption(cap)


# ------------------------------------------------------------------ sessions
def test_capacitance_fields_round_trip_through_fit_yaml_and_session_keys():
    """fit.yaml's capacitance becomes step 3's fields and back; every field is a session key
    checked against its widget."""
    cpe = bgm.CPE(0.82, True)
    fields = sess.capacitance_widgets(cpe)
    assert sess.capacitance_choice(fields) == cpe
    assert sess.capacitance_widgets(None) == {} and sess.capacitance_choice({}) is None
    for key, value in fields.items():
        assert sess.fit_key(key) and sess.checked(key, value) == value
    with pytest.raises(ValueError):
        sess.checked(bgp.CPE_ALPHA_KEY, 0.3)
    with pytest.raises(ValueError):
        sess.checked(bgp.CAP_KIND_KEY, "warburg")
    for key in sbar.SIM_CAP_KEYS:
        assert sess.sidebar_key(key)
    with pytest.raises(ValueError):
        sess.checked(sbar.SIM_CPE_ALPHA, 1.2)


def test_a_kinetic_film_and_the_cpe_fields_survive_save_and_load(monkeypatch):
    """Save → load → save: the BV film's k_s, Simulate's CPE and step 3's CPE come back."""
    downloads = capture_downloads(monkeypatch)
    at = _film_app("butler_volmer")
    at.sidebar.number_input(key="s_ET1.ks").set_value(3.5).run()
    at.radio(key=sbar.SIM_CAP_KIND).set_value(sbar.CAP_CPE).run()
    at.number_input(key=sbar.SIM_CPE_Q).set_value(7.0).run()
    at.file_uploader[0].set_value(
        [("cpe_0.1Vs.txt", _cpe_cv_bytes(0.1, 0), "text/plain")]
    ).run()  # fmt: skip
    at.selectbox(key=bgp.CAP_KIND_KEY).set_value("cpe").run()
    at.number_input(key=bgp.CPE_ALPHA_KEY).set_value(0.9).run()
    at.checkbox(key=bgp.CPE_SHARE_KEY).check().run()
    assert not at.exception
    text = downloads[SAVE]
    saved = yaml.safe_load(text)
    assert saved["capacitance"] == {"kind": "cpe", "alpha": 0.9, "share_Q": True}
    # saved as the film's network: its k_s is ET1's k0
    assert saved["network"]["values"]["ET1.ks"] == 3.5
    downloads.clear()
    new = _load(AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run(), "s.yaml", text)
    assert not new.exception
    assert new.sidebar.selectbox(key="s_regime").value == FILM
    assert new.sidebar.radio(key="s_kinetics").value == "butler_volmer"
    assert new.sidebar.number_input(key="s_ET1.ks").value == 3.5
    assert new.radio(key=sbar.SIM_CAP_KIND).value == sbar.CAP_CPE
    assert new.number_input(key=sbar.SIM_CPE_Q).value == 7.0
    assert new.session_state[sess.rs.FIT_PENDING][bgp.CAP_KIND_KEY] == "cpe"
    assert yaml.safe_load(downloads[SAVE])["capacitance"] == saved["capacitance"]


def test_a_session_with_the_old_film_label_opens_its_film_nernstian_and_without_cpe(monkeypatch):
    """The film's old label ("Finite film (Aoki, Nernstian)") restores as the film, Nernstian,
    with C_dl and no Simulate CPE; nothing is reported as lost."""
    downloads = capture_downloads(monkeypatch)
    at = surface_app()
    at.sidebar.selectbox(key="s_regime").set_value(FILM).run()
    saved = yaml.safe_load(downloads[SAVE])
    widgets = saved["app"]["widgets"]
    widgets["s_regime"] = "Finite film (Aoki, Nernstian)"
    for key in sbar.SIM_CAP_KEYS:  # an older file has none of these
        widgets.pop(key, None)
    new = _load(AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run(), "old.yaml",
                yaml.safe_dump(saved, allow_unicode=True))  # fmt: skip
    assert not new.exception and not new.error
    assert new.sidebar.selectbox(key="s_regime").value == FILM
    assert new.sidebar.radio(key="s_kinetics").value == "nernst"
    assert new.radio(key=sbar.SIM_CAP_KIND).value == sbar.CAP_NONE
    assert not any("s_regime" in str(w.value) for w in new.sidebar.warning)


# ------------------------------------------------------------------ the example
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "synthetic_film_cpe_series"


def test_the_example_files_are_what_their_script_writes(tmp_path, monkeypatch):
    """examples/synthetic_film_cpe_series is make_synthetic_film_cpe.py's output, byte for
    byte; its fit.yaml loads, with the kinetic film and the CPE its README describes."""
    spec = importlib.util.spec_from_file_location(
        "make_film_cpe", EXAMPLE.parent / "make_synthetic_film_cpe.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    monkeypatch.setattr(script, "OUT", tmp_path)
    script.main()
    for mv in script.RATES_MV:
        name = f"film_{mv}mVs.txt"
        assert (tmp_path / name).read_bytes() == (EXAMPLE / name).read_bytes(), name
    cfg = from_yaml((EXAMPLE / "fit.yaml").read_text(encoding="utf-8"))
    assert cfg.chemistry.tau_film_s is not None and not cfg.chemistry.couples[0].reversible
    assert cfg.capacitance == bgm.CPE(0.9, True)
    assert {"ET1.ks", "S.tau_film", fit.CAPACITANCE, bgm.ALPHA_KEY} <= set(cfg.fit)


def test_the_example_fit_yaml_loads_into_the_app():
    """Loaded as a session: the BV film in the sidebar, the CPE waiting for step 3."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at = _load(at, "fit.yaml", (EXAMPLE / "fit.yaml").read_text(encoding="utf-8"))
    assert not at.exception and not at.error
    assert at.sidebar.selectbox(key="s_regime").value == FILM
    assert at.sidebar.radio(key="s_kinetics").value == "butler_volmer"
    pending = at.session_state[sess.rs.FIT_PENDING]
    assert pending[bgp.CAP_KIND_KEY] == "cpe" and pending[bgp.CPE_SHARE_KEY] is True
    assert bgm.ALPHA_KEY in pending["fit_names_SurfaceModel_film"]


@pytest.mark.slow
def test_the_example_fits_back_to_its_true_values():
    """The README's claim: the global fit of the three files returns every true value."""
    sweeps = []
    for mv in (20, 100, 500):
        a = np.loadtxt(EXAMPLE / f"film_{mv}mVs.txt", delimiter=",", skiprows=5)
        wave = Waveform("CV", -0.2, 0.55, mv / 1000)
        sweeps.append(fit.Sweep(f"film_{mv}", a[:, 0], a[:, 1] * 1e-6, wave))
    cfg = from_yaml((EXAMPLE / "fit.yaml").read_text(encoding="utf-8"))
    out = fit.fit_sweeps(sweeps, cfg.chemistry, cfg.electrode, cfg.fit,
                         capacitance=cfg.capacitance, max_evaluations=60)  # fmt: skip
    truth = {"S.Gamma": 2e-9, "ET1.E0": 0.17, "ET1.ks": 0.5, "S.tau_film": 2.0,
             bgm.ALPHA_KEY: 0.8}  # fmt: skip
    for key, value in truth.items():
        assert out.values[key] == pytest.approx(value, rel=0.01), key
    assert out.sweeps[0].cpe_Q_uF == pytest.approx(20.0, rel=0.01)
    assert out.model["film_groups"]["film_20"]["kappa"] == [pytest.approx(1.0, rel=0.01)]


# ------------------------------------------------------------------ regressions
def test_the_mixed_simulate_tab_adds_the_cpe_as_one_more_part(monkeypatch):
    """In the mixed tab total = layer + solution + CPE (not only a caption), and the
    manifest records the CPE."""
    from test_app import mixed_app

    downloads = capture_downloads(monkeypatch)
    at = mixed_app()
    at.radio(key=sbar.SIM_CAP_KIND).set_value(sbar.CAP_CPE).run()
    at.number_input(key=sbar.SIM_CPE_ALPHA).set_value(0.9).run()
    assert not at.exception and not at.error
    curve = pd.read_csv(StringIO(downloads["Curve (CSV)"]))
    parts = curve["current_layer_A"] + curve["current_solution_A"] + curve["cpe_A"]
    total = curve["current_A"].to_numpy()
    assert np.allclose(total, parts, rtol=0, atol=1e-9 * np.abs(total).max())
    assert (curve["cpe_A"].abs() > 0).any()
    assert json.loads(downloads["Manifest (JSON)"])["capacitance"]["alpha"] == 0.9


def test_the_background_preview_uses_the_cpe_column():
    """The preview must draw Q·ψ_α as the fit does, not Q·dE/dt. A pure CPE
    current with a linear background is reproduced exactly by the CPE preview only."""
    wave = Waveform("CV", E_start=0.0, E_vertex=0.5, scan_rate_V_s=0.1)
    t = np.linspace(0.0, 10.0, 1001)
    E = np.where(t <= 5.0, 0.1 * t, 1.0 - 0.1 * t)
    psi = bgm.cpe_column(wave, t, 0.75)
    x = (E - 0.25) / 0.25  # background.basis scales E to [−1, 1] over the file
    for capacitive, extra in ((None, 0.0), (1, 1e-6 * x * psi)):  # ΔQ(E)·ψ_α too
        i = 5e-6 * psi + 2e-7 * x + extra
        bg = bgm.Background({1: ((0.05, 0.45),), 2: ((0.05, 0.45),)}, faradaic=1,
                            capacitive=capacitive)  # fmt: skip
        sweep = fit.Sweep("cpe", E, i, wave, t)
        E_cpe, line_cpe = bgp.preview(sweep, bg, bgm.CPE(0.75))
        _, line_cdl = bgp.preview(sweep, bg)
        inside = (E_cpe > 0.05) & (E_cpe < 0.45)
        scale = np.abs(i).max()
        assert np.abs(line_cpe - i[: line_cpe.size])[inside].max() < 1e-6 * scale
        assert np.abs(line_cdl - i[: line_cdl.size])[inside].max() > 1e-2 * scale
    # α = 1: held, the data's dE/dt; fitted, ψ_1 (they differ at the start and vertex only)
    one = bgm.CPE(1.0)
    held = bgp.preview(sweep, bg, one)[1]
    fitted = bgp.preview(sweep, bg, one, alpha_fitted=True)[1]
    assert not np.array_equal(held, fitted)
