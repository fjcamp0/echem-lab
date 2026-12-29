"""CA and chronocoulometry of surface-layer and mixed models in the app (the engine runs
them: surface.simulate, mixed.simulate).

Validation logic:

a. the sidebar offers the solution models' six techniques to layers (CV, LSV, CA, the two
   staircases, chronocoulometry), with E_rest, E_step and the duration under the
   "s_"/"m_" prefixes, whitelisted for sessions;
b. Simulate's closed form of a step (surface_step_references) is the first-order
   relaxation of one Langmuir couple, q(t) = Q_∞(1 − e^{−κt}), Q_∞ = nFAΓ·Δθ_red,
   κ = k_s(e^{(1−α)nfη} + e^{−αnfη}) (n = 2 here, so n enters both), checked against
   surface.simulate (charge and current) to 1e-6; None where it is not exact;
c. the app: a kinetic layer's CA and chronocoulometry simulate with their check agreeing;
   a Nernstian layer's CA of currents shows the engine's refusal (a Dirac) and a class
   still unsupported its "not yet planned" text, never a silent blank; a mixed model's
   step plots q and the parts against t; Fit and Series say why a layer's step is not theirs;
d. sessions: a saved surface chronocoulometry session and a mixed CA session reload to
   the same selector and fields (slow);
e. the closed form neither overflows nor loses a step's small tails,
   and declines past the engine's rate cap; the downloaded figure of chronocoulometry is
   its charge; the summary names chronocoulometry; a mixed step reads no charge from its
   sampled currents; the mixed charts are against t.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from echemlab import surface
from echemlab.params import Electrode, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

EL = Electrode(area_mm2=7.0)
AREA = EL.area_mm2 * 1e-6


# ---------------------------------------------------------------------- a. sidebar and keys
def test_layers_are_offered_the_six_techniques_and_their_step_keys_are_saved():
    """LAYER_TECHNIQUES holds CA and Chronocoulometry; their fields are session keys with a
    range, and the session's options take the labels."""
    from app_parts import session as sess
    from app_parts.sidebar import LAYER_TECHNIQUES, SOLUTION_TECHNIQUES

    assert LAYER_TECHNIQUES == SOLUTION_TECHNIQUES
    assert LAYER_TECHNIQUES is not SOLUTION_TECHNIQUES
    for prefix in ("s_", "m_"):
        for key in ("Erest", "Estep", "duration"):
            assert f"{prefix}{key}" in sess.SIDEBAR_KEYS
        assert {"CA", "Chronocoulometry"} <= set(sess._options()[f"{prefix}technique"])
        assert sess._range(f"{prefix}duration") == (1e-4, math.inf)


# ---------------------------------------------------------------------- b. closed form
def _bv_layer(ks=5.0, n=2, alpha=0.4):
    return SurfaceModel(couples=(SurfaceCouple(E0=0.2, n=n, ks_s=ks, alpha=alpha),),
                        Gamma_mol_cm2=1.5e-10)  # fmt: skip


def test_the_step_closed_form_is_the_engines_first_order_relaxation():
    """surface_step_references against surface.simulate of a two-electron BV couple: the
    charge q(t) and the current i(t) to 1e-6 of Q_∞ (resp. κQ_∞); the Nernstian charge is
    Q_∞ at once; None for R_u, two couples, interactions and Marcus."""
    from app_parts.simulate_tab import surface_step_references

    lay = _bv_layer()
    cc = Waveform("CA", E_start=0.1, E_step=0.25, duration_s=0.2, observation="charge")
    q_inf, kappa = surface_step_references(lay, EL, cc)
    assert q_inf > 0  # anodic step: positive charge
    sim = surface.simulate(lay, AREA, cc)
    want = q_inf * -np.expm1(-kappa * sim.time)
    assert np.max(np.abs(sim.charge - want)) <= 1e-6 * q_inf
    ca = Waveform("CA", E_start=0.1, E_step=0.25, duration_s=0.2)
    cur = surface.simulate(lay, AREA, ca, t_eval=np.linspace(0.002, 0.2, 40))
    i_want = kappa * q_inf * np.exp(-kappa * cur.time)
    assert np.max(np.abs(cur.current - i_want)) <= 1e-6 * kappa * q_inf
    rev = SurfaceModel(couples=(SurfaceCouple(E0=0.2, n=2),), Gamma_mol_cm2=1.5e-10)
    q_rev, k_rev = surface_step_references(rev, EL, cc)
    assert k_rev == math.inf and q_rev == pytest.approx(q_inf, rel=1e-14)
    np.testing.assert_allclose(surface.simulate(rev, AREA, cc).charge, q_rev, rtol=1e-12)
    assert surface_step_references(SurfaceModel(couples=lay.couples, Ru_ohm=10.0), EL, cc) is None
    two = SurfaceModel(couples=(SurfaceCouple(E0=0.1), SurfaceCouple(E0=0.3)))
    assert surface_step_references(two, EL, cc) is None
    assert surface_step_references(SurfaceModel(couples=lay.couples, lam=0.5), EL, cc) is None
    marcus = SurfaceModel(couples=(SurfaceCouple(E0=0.2, ks_s=5.0, lambda_eV=0.8),))
    assert surface_step_references(marcus, EL, cc) is None


# ---------------------------------------------------------------------- c. the app
def _surface_step_app(label: str, kinetics: str = "butler_volmer"):
    from test_app import surface_app

    at = surface_app()
    at.sidebar.radio(key="s_kinetics").set_value(kinetics).run()
    at.sidebar.selectbox(key="s_technique").set_value(label).run()
    return at


@pytest.mark.parametrize("label", ["CA", "Chronocoulometry"])
def test_the_app_simulates_a_kinetic_layers_step_and_its_check_agrees(label):
    """Simulate of a BV layer (one couple, E⁰′ 0.1 V, k_s 5 s⁻¹) stepped 0 → 0.15 V for
    0.1 s (κ ≈ 15 s⁻¹: a resolvable transient): no error, the closed-form metric nonzero,
    agreeing to 1e-3 and with its chip (not the About tab's prose)."""
    from test_app import metric_values

    at = _surface_step_app(label)
    at.sidebar.number_input(key="s_ET1.ks").set_value(5.0).run()
    at.sidebar.number_input(key="s_Erest").set_value(0.0).run()
    at.sidebar.number_input(key="s_Estep").set_value(0.15).run()
    at.sidebar.number_input(key="s_duration").set_value(0.1).run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    checks = {k: v for k, v in metric_values(at).items() if "κ" in k}
    assert len(checks) == 1, list(metric_values(at))
    ((want, got),) = checks.values()
    assert abs(want) > 1e-9  # µC or µA scale on 7 mm², never an underflowed zero
    assert got == pytest.approx(want, rel=1e-3)
    assert any(m.value.startswith(":green-background[agrees]") for m in at.markdown)
    if label == "Chronocoulometry":
        assert any("chronocoulometry" in c.value for c in at.caption)


def test_the_app_shows_the_refusals_of_a_layers_step():
    """A Nernstian layer's CA of currents shows why (a Dirac); behind R_u an unsupported class
    shows "not yet planned"; chronocoulometry of the Nernstian layer runs."""
    at = _surface_step_app("CA", kinetics="nernst")
    assert not at.exception
    assert any("Dirac" in e.value for e in at.error), [e.value for e in at.error]
    at.sidebar.selectbox(key="s_technique").set_value("Chronocoulometry").run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    at.sidebar.number_input(key="s_Ru").set_value(50.0).run()
    assert any("not yet planned" in e.value for e in at.error), [e.value for e in at.error]


@pytest.mark.parametrize("label", ["CA", "Chronocoulometry"])
def test_fit_and_series_say_a_layers_step_is_not_theirs(label):
    """Fit data of a surface layer on a step: its note, no uploader, no error. Series: its
    note on a CA of currents (Cottrell's line); chronocoulometry is read as Anson's line,
    so no note there."""
    from app_parts.fit_tab import LAYER_STEP_FIT
    from app_parts.series_tab import LAYER_STEP_SERIES

    at = _surface_step_app(label)
    assert not at.exception
    infos = [i.value for i in at.info]
    assert LAYER_STEP_FIT in infos
    assert (LAYER_STEP_SERIES in infos) == (label == "CA")


def _chart_specs(at) -> list[dict]:
    """The Vega-Lite specs of every chart the app drew (line_chart and altair_chart)."""
    import json

    return [json.loads(e.proto.spec) for e in at.get("vega_lite_chart")]


def _encodings(spec: dict) -> list[dict]:
    """The encodings of a spec and of its layers."""
    return [s["encoding"] for s in [spec, *spec.get("layer", [])] if "encoding" in s]


def _mixed_step_app(label: str):
    """A mixed model (layer k_s 20 s⁻¹ beside a solution couple) on a 0.2 s step."""
    from dataclasses import replace

    from test_app import mixed_app, mixed_model

    mm = mixed_model()
    mm = replace(mm, surface=replace(mm.surface, couples=(SurfaceCouple(E0=0.1, ks_s=20.0),)))
    at = mixed_app(mm)
    at.sidebar.selectbox(key="m_technique").set_value(label).run()
    at.sidebar.number_input(key="m_duration").set_value(0.2).run()
    return at


def test_the_app_simulates_a_mixed_models_chronocoulometry():
    """Chronocoulometry of a mixed model: runs, plots q against t and the parts (colour
    "part") against t, shows the total charge at the step's end, not a trapezoid of the
    sampled currents; Fit says a layer's step is not its."""
    from app_parts.fit_tab import LAYER_STEP_FIT

    at = _mixed_step_app("Chronocoulometry")
    assert not at.exception and not at.error, [e.value for e in at.error]
    enc = [e for spec in _chart_specs(at) for e in _encodings(spec)]
    assert any(e["x"]["field"] == "time_s" and e["y"]["field"] == "charge_C" for e in enc)
    assert any(e["x"]["field"] == "time_s" and e["y"]["field"] == "I_A"
               and e["color"]["field"] == "part" for e in enc)  # fmt: skip
    labels = [m.label for m in at.metric]
    assert "Charge at the step's end (total)" in labels
    assert "Net charge through the layer" not in labels
    assert LAYER_STEP_FIT in [i.value for i in at.info]
    at.sidebar.selectbox(key="m_technique").set_value("CA").run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    assert not any("charge" in m.label.lower() for m in at.metric)
    assert any("Chronocoulometry gives the charge" in c.value for c in at.caption)


def test_the_closed_form_is_stable_and_declines_past_the_cap():
    """A step far past E⁰′ (1.1 → 1.2 V, E⁰′ 0.1 V) keeps its small charge, equal
    to nFAΓ(e^{−x_rest} − e^{−x_step}) there; E_step = 40 V is declined (the engine caps
    the rates), not an OverflowError; a Nernstian step that far still has its Q_∞."""
    from app_parts.simulate_tab import surface_step_references

    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=5.0),), Gamma_mol_cm2=1e-10)
    far = Waveform("CA", E_start=1.1, E_step=1.2, duration_s=1.0, observation="charge")
    nf = surface.FARADAY / (surface.GAS_CONSTANT * lay.T_K)
    q0 = surface.FARADAY * AREA * 1e-10 * surface.MOL_CM2_TO_MOL_M2
    want = q0 * (math.exp(-nf * 1.0) - math.exp(-nf * 1.1))
    q_inf, _ = surface_step_references(lay, EL, far)
    assert want > 0 and q_inf == pytest.approx(want, rel=1e-12, abs=0)
    # the negative tail and the reverse step: −0.9 → −1.0 V and back
    neg = q0 * (math.exp(nf * -1.1) - math.exp(nf * -1.0))  # θ_ox(b) − θ_ox(a), < 0
    for a, b, sign in ((-0.9, -1.0, 1), (-1.0, -0.9, -1), (1.2, 1.1, -1)):
        q, _ = surface_step_references(lay, EL, Waveform("CA", E_start=a, E_step=b))
        ref = sign * neg if a < 0 else -want
        assert ref != 0 and q == pytest.approx(ref, rel=1e-12, abs=0)
    assert surface_step_references(lay, EL, Waveform("CA", E_start=0.0, E_step=40.0)) is None
    rev = SurfaceModel(couples=(SurfaceCouple(E0=0.1),), Gamma_mol_cm2=1e-10)
    q_rev, k_rev = surface_step_references(rev, EL, Waveform("CA", E_start=-1.0, E_step=40.0))
    assert k_rev == math.inf and q_rev == pytest.approx(q0, rel=1e-12)


def test_the_figure_and_the_summary_name_chronocoulometry():
    """The figure of a frame holding charge_C plots q against t (not the sampled
    current); the state summary says Chronocoulometry for a charge observation."""
    import pandas as pd

    from app_parts import display as dsp
    from app_parts import figures
    from app_parts.sidebar import _wave_text

    df = pd.DataFrame({"time_s": [0.0, 0.5, 1.0], "potential_V": [0.2] * 3,
                       "current_A": [0.0] * 3, "charge_C": [1e-6, 2e-6, 3e-6]})  # fmt: skip
    fig = figures._curve(df, "time_s", dsp.Display())
    ax = fig.axes[0]
    assert list(ax.lines[0].get_ydata()) == [1e-6, 2e-6, 3e-6]
    assert ax.get_ylabel() == "q / C"
    cc = Waveform("CA", E_start=0.0, E_step=0.3, duration_s=1.0, observation="charge")
    assert _wave_text(cc).startswith("Chronocoulometry 0 → 0.3 V")
    assert _wave_text(Waveform("CA", E_start=0.0, E_step=0.3)).startswith("CA ")


# ---------------------------------------------------------------------- d. session
@pytest.mark.slow
def test_a_surface_chronocoulometry_session_saves_and_reloads(monkeypatch):
    """Save a surface chronocoulometry session: its waveform is a CA observed as charge
    with the typed fields; a fresh app loading it shows the same selector and fields."""
    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT, capture_downloads

    from echemlab.config import read_session

    downloads = capture_downloads(monkeypatch)
    at = _surface_step_app("Chronocoulometry")
    at.sidebar.number_input(key="s_Erest").set_value(-0.1).run()
    at.sidebar.number_input(key="s_Estep").set_value(0.5).run()
    at.sidebar.number_input(key="s_duration").set_value(0.3).run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    text = downloads["Save session (.yaml)"]
    wave = read_session(text).config["waveform"]
    assert wave["technique"] == "CA" and wave["observation"] == "charge"
    assert (wave["E_start"], wave["E_step"], wave["duration_s"]) == (-0.1, 0.5, 0.3)
    again = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    again.sidebar.file_uploader(key="session_upload").set_value(
        [("s.yaml", text.encode(), "application/x-yaml")]
    ).run()
    assert not again.exception
    assert again.sidebar.selectbox(key="s_technique").value == "Chronocoulometry"
    assert again.sidebar.number_input(key="s_Erest").value == -0.1
    assert again.sidebar.number_input(key="s_Estep").value == 0.5
    assert again.sidebar.number_input(key="s_duration").value == 0.3
    assert not again.error, [e.value for e in again.error]


@pytest.mark.slow
def test_a_mixed_ca_session_saves_and_reloads(monkeypatch):
    """A mixed model's CA of currents saves with its step fields and a fresh app
    loading the session shows them on the m_ keys."""
    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT, capture_downloads

    from echemlab.config import read_session

    downloads = capture_downloads(monkeypatch)
    at = _mixed_step_app("CA")
    at.sidebar.number_input(key="m_Erest").set_value(-0.1).run()
    assert not at.exception and not at.error, [e.value for e in at.error]
    text = downloads["Save session (.yaml)"]
    wave = read_session(text).config["waveform"]
    assert wave["technique"] == "CA" and wave.get("observation", "current") == "current"
    assert (wave["E_start"], wave["duration_s"]) == (-0.1, 0.2)
    again = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    again.sidebar.file_uploader(key="session_upload").set_value(
        [("m.yaml", text.encode(), "application/x-yaml")]
    ).run()
    assert not again.exception
    assert again.sidebar.selectbox(key="m_technique").value == "CA"
    assert again.sidebar.number_input(key="m_Erest").value == -0.1
    assert again.sidebar.number_input(key="m_duration").value == 0.2
    assert not again.error, [e.value for e in again.error]
