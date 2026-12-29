"""Frumkin layer past νGθ_T = 2 in the app: caption, start values, fit.yaml, example.

The engine and its closed forms are tested in test_surface_phase.py. Here:
the start value of νGθ_T read from ΔE_p (start_values.phase_value: ΔE_p = W₀(g) + both
fold delays, gated at 20 % delays), its expansion into β and λ, the sidebar caption, the
fit.yaml round trip and the example series (νGθ_T = 7, k_s = 1e3 s⁻¹).
"""

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from app_parts.sidebar import frumkin_caption
from echemlab import config, fit, io, peaks, surface
from echemlab import start_values as sv
from echemlab.params import Electrode, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

AREA = 1e-6  # m²
ELECTRODE = Electrode(geometry="planar", area_mm2=AREA * 1e6)
EXAMPLE = Path(__file__).resolve().parents[1] / "examples" / "synthetic_frumkin_phase_series"


def _layer(g=7.0, ks=1e3, coeffs=None, **kw):
    """One-couple Frumkin layer: β = λ = g/2, or (β, γ, λ, μ) given."""
    beta, gam, lam, mu = coeffs if coeffs is not None else (g / 2, 0.0, g / 2, 0.0)
    return SurfaceModel(
        couples=(SurfaceCouple(E0=0.0, ks_s=ks, alpha=kw.pop("alpha", 0.5)),),
        Gamma_mol_cm2=1e-10,
        beta=beta,
        gamma=gam,
        lam=lam,
        mu=mu,
        **kw,
    )


def _closed_rows(model, rates):
    """Peak-table rows whose ΔE_p is the closed form itself, one per scan rate."""
    return [
        {
            "file": f"{v}",
            "v_Vs": v,
            "dEp_V": sv._phase_split(model, model.g, model.couples[0].ks_s, v)[0],
        }
        for v in rates
    ]


def _simulated_rows(truth, rates, ppv=1000):
    """(rows, sweeps) of noise-free CVs of `truth` on a grid of 1/ppv V, peaks measured."""
    rows, sweeps = [], []
    span = surface.phase_hysteresis_V(truth) / 2 + 0.25
    for v in rates:
        wave = Waveform("CV", -span, span, v)
        sim = surface.simulate(truth, AREA, wave, points_per_volt=ppv)
        sweeps.append(fit.Sweep(f"{v}", sim.potential, sim.current, wave, sim.time))
        r = peaks.measure_waves(sim.potential, sim.current, v, [peaks.BaselineSpec()])[0]
        rows.append({**r, "source": "data", "file": f"{v}"})
    return rows, sweeps


def _applied(model, suggestions):
    """The model after applying every suggested row with a value (as start_panel.apply)."""
    out = model
    for s in suggestions:
        if s.value is not None:
            for key, value in sv.updates(model, s.key, s.value).items():
                out = out.with_value(key, value)
    return out


# ---------------------------------------------------------------- start value of g
@pytest.mark.parametrize(
    "coeffs, alpha",
    [(None, 0.5), ((5.0, 0.0, 2.0, 0.0), 0.3), ((1.0, 0.5, 4.0, -2.5), 0.7)],
    ids=["symmetric", "asymmetric", "gamma-mu"],
)
def test_two_rates_give_g_and_ks_back_from_the_closed_form(coeffs, alpha):
    """Rows built from the closed form at g = 7, k_s = 1e3: both recovered to 1e-6."""
    truth = _layer(coeffs=coeffs, alpha=alpha)
    start = replace(truth, beta=truth.beta - 2.0, lam=truth.lam - 2.0)  # g = 3
    start = replace(start, couples=(replace(truth.couples[0], ks_s=30.0),))
    g, ks, how, files = sv.phase_value(start, _closed_rows(truth, (0.01, 0.05, 0.2)))
    assert g == pytest.approx(7.0, abs=1e-6)
    assert ks == pytest.approx(1e3, rel=1e-5)
    assert "g and k_s fitted together" in how and files[:2] == ["0.01", "0.05"]


def test_one_rate_gives_g_at_the_sidebar_ks():
    """One scan rate: g by root finding at the model's k_s; no k_s returned."""
    truth = _layer(g=5.0, ks=500.0)
    start = _layer(g=1.0, ks=500.0)
    g, ks, how, _ = sv.phase_value(start, _closed_rows(truth, (0.05,)))
    assert g == pytest.approx(5.0, abs=1e-6) and ks is None
    assert "sidebar k_s = 500" in how


def test_rows_whose_delays_exceed_a_fifth_of_the_split_are_left_out():
    """A fast row (delays > 20 % of ΔE_p) is dropped and the slow ones answer alone."""
    truth = _layer()
    rows = _closed_rows(truth, (0.01, 0.05, 5.0))
    assert sv._phase_split(truth, 7.0, 1e3, 5.0)[1] > sv.PHASE_DELAY_SHARE
    rows[-1]["dEp_V"] += 0.03  # off the closed form too, as a real fast peak would be
    g, ks, how, files = sv.phase_value(_layer(g=1.0), rows)
    assert g == pytest.approx(7.0, abs=1e-6) and ks == pytest.approx(1e3, rel=1e-5)
    assert files == ["0.01", "0.05"] and "1 faster file(s) left out" in how


def test_no_row_on_the_closed_form_gives_the_upper_estimate_from_w0():
    """One fast row at a far-off sidebar k_s: g from the slowest ΔE_p read as W₀ alone."""
    truth = _layer()
    rows = _closed_rows(truth, (0.1,))
    g, ks, how, files = sv.phase_value(_layer(g=1.0, ks=1.0), rows)
    w0_g = surface.phase_hysteresis_V(_layer(g=g))
    assert w0_g == pytest.approx(rows[0]["dEp_V"], abs=1e-9)
    assert g > 7.0 and ks is None and how.startswith("upper estimate")


@pytest.mark.parametrize("dep", [0.005, 0.40], ids=["below-2.5", "above-10"])
def test_a_split_outside_the_phase_range_suggests_nothing(dep):
    """ΔE_p below W₀(2.5) or above W₀(10): no value, and the source says why."""
    g, ks, how, _ = sv.phase_value(
        _layer(g=1.0, ks=1e5), [{"file": "a", "v_Vs": 0.01, "dEp_V": dep}]
    )
    assert g is None and ks is None and "no phase-transition start" in how


def test_g_row_moves_beta_and_lambda_by_half_each():
    """updates(): νGθ_T reaches the target, λ - β (so sθ_T and E_c) stays put."""
    model = _layer(coeffs=(0.4, 0.1, 0.9, -0.2))
    out = sv.updates(model, sv.G_KEY, 7.0)
    assert set(out) == {"S.beta", "S.lambda"}
    moved = model.with_value("S.beta", out["S.beta"]).with_value("S.lambda", out["S.lambda"])
    assert moved.g == pytest.approx(7.0, abs=1e-12)
    assert moved.lam - moved.beta == pytest.approx(model.lam - model.beta, abs=1e-12)
    assert sv.current_value(model, sv.G_KEY) == pytest.approx(model.g)
    assert sv.updates(model, "ET1.E0", 0.2) == {"ET1.E0": 0.2}


@pytest.mark.parametrize(
    "model, why",
    [
        (_layer(g=1.0, ks=math.inf), "finite k_s"),
        (_layer(g=1.0, Ru_ohm=50.0), "at R_u = 0 only"),
    ],
    ids=["reversible", "ohmic"],
)
def test_frumkin_layers_outside_the_reading_say_why(model, why):
    """A Frumkin layer the phase reading does not cover gets a row without a value."""
    rows = [{"file": "a", "v_Vs": 0.1, "dEp_V": 0.19, "E_half_V": 0.0, "status": "ok"}]
    s = {x.key: x for x in sv.suggest(model, ELECTRODE, rows)}
    assert s[sv.G_KEY].value is None and why in s[sv.G_KEY].source
    # the limit is the ΔE_p estimate's, the simulation runs behind R_u
    assert "not supported" not in s[sv.G_KEY].source


def test_layer_technique_help_says_g_past_2_runs_flagged():
    """The help does not say a g > 2 staircase is refused."""
    from app_parts.sidebar import LAYER_TECHNIQUE_HELP

    assert "past g = 2 runs, flagged" in LAYER_TECHNIQUE_HELP
    assert "past g = 2 (refused" not in LAYER_TECHNIQUE_HELP


def test_langmuir_layer_gets_no_g_row():
    """Without interactions there is no νGθ_T row."""
    rows = [{"file": "a", "v_Vs": 0.1, "dEp_V": 0.05, "E_half_V": 0.0, "status": "ok"}]
    keys = [x.key for x in sv.suggest(_layer(g=0.0, ks=10.0), ELECTRODE, rows)]
    assert sv.G_KEY not in keys


def test_simulated_peaks_give_g_and_ks_close_enough_to_start_a_fit():
    """g = 7, k_s = 1e3, 1 mV grid, measured by the peak table: g to 0.03, k_s to 20 %."""
    truth = _layer()
    rows, _ = _simulated_rows(truth, (0.01, 0.05, 0.2))
    s = {x.key: x for x in sv.suggest(_layer(g=1.0, ks=100.0), ELECTRODE, rows)}
    assert s[sv.G_KEY].value == pytest.approx(7.0, abs=0.03)
    assert s["ET1.ks"].value == pytest.approx(1e3, rel=0.2)
    assert "with νGθ_T" in s["ET1.ks"].source


@pytest.mark.slow
def test_fit_from_the_suggested_start_converges_where_a_far_start_does_not():
    """g = 7, k_s = 1e3: from the suggested start E⁰′, λ, k_s reach the truth; from g = 0.5
    and k_s 10× low they do not (the jumps never overlap: the objective is flat)."""
    truth = _layer()
    rows, sweeps = _simulated_rows(truth, (0.01, 0.05, 0.2))
    far = replace(truth, beta=0.25, lam=0.25)
    far = replace(far, couples=(replace(truth.couples[0], ks_s=100.0, E0=0.02),))
    good = _applied(far, sv.suggest(far, ELECTRODE, rows))
    names = ["ET1.E0", "S.lambda", "ET1.ks"]
    out = fit.fit_sweeps(sweeps, good, ELECTRODE, names, workers=1, time_limit_s=600)
    assert out.values["S.lambda"] + good.beta == pytest.approx(7.0, abs=5e-3)
    assert out.values["ET1.ks"] == pytest.approx(1e3, rel=0.02)
    assert out.r2 > 0.999
    bad = fit.fit_sweeps(sweeps, far, ELECTRODE, names, workers=1, time_limit_s=600)
    assert bad.r2 < 0.5


# --------------------------------------------------------------------- app and files
def test_caption_names_the_phase_regime_and_its_hysteresis():
    """Past 2: 'phase transition (mean field)', W₀ and the spinodals; below: the limits."""
    text = frumkin_caption(_layer())
    lo, hi = surface.phase_spinodals_V(_layer())
    assert "phase transition (mean field)" in text
    assert f"{surface.phase_hysteresis_V(_layer()) * 1e3:.0f} mV" in text
    assert f"{lo:.3f}" in text and f"{hi:.3f}" in text
    below = frumkin_caption(_layer(g=0.5, ks=math.inf))
    assert "1.99" in below and "10" in below and "limit 1.99)" not in below
    refused = frumkin_caption(_layer(g=7.0, ks=math.inf))  # validate() refuses it
    assert "Slow-scan" not in refused and "finite k_s" in refused


def test_phase_layer_survives_a_fit_yaml_round_trip():
    """g = 7, k_s = 1e3 with asymmetric coefficients: fit.yaml writes and reads it back."""
    model = _layer(coeffs=(3.0, 0.2, 4.5, 0.3))
    cfg = config.from_yaml((EXAMPLE / "fit.yaml").read_text(encoding="utf-8"))
    cfg = replace(cfg, chemistry=model)
    back = config.from_yaml(config.to_yaml(cfg))
    assert back == cfg and back.chemistry.g == pytest.approx(7.0)


def test_example_fit_yaml_and_files_match_the_generator(tmp_path, monkeypatch):
    """The example's fit.yaml is the generator's truth, and every file is its output."""
    import importlib.util

    path = EXAMPLE.parent / "make_synthetic_frumkin_phase.py"
    spec = importlib.util.spec_from_file_location("make_synthetic_frumkin_phase", path)
    gen = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(gen)
    cfg = config.from_yaml((EXAMPLE / "fit.yaml").read_text(encoding="utf-8"))
    assert cfg.chemistry == gen.TRUTH  # νGθ_T = 7, k_s = 1e3 s⁻¹
    assert cfg.chemistry.g == pytest.approx(7.0) and cfg.chemistry.couples[0].ks_s == 1e3
    assert cfg.electrode.area_mm2 == pytest.approx(gen.AREA_M2 * 1e6)
    assert set(cfg.fit) >= {"S.lambda", "ET1.ks"}
    monkeypatch.setattr(gen, "OUT", tmp_path)
    gen.main()
    made = sorted(p.name for p in tmp_path.glob("frumkin_*.txt"))
    assert made == sorted(p.name for p in EXAMPLE.glob("frumkin_*.txt")) and len(made) == 3
    for name in made:
        assert (tmp_path / name).read_bytes() == (EXAMPLE / name).read_bytes(), name
    raw = (EXAMPLE / "frumkin_10mVs.txt").read_bytes()
    df = io.read_numeric_table(raw)
    E, i = df.iloc[:, 0].to_numpy(float), df.iloc[:, 1].to_numpy(float) * 1e-6
    assert io.detect_scan_rate(raw, "frumkin_10mVs.txt", None, E)[0] == pytest.approx(0.01)
    assert E[np.argmax(i)] - E[np.argmin(i)] == pytest.approx(0.178, abs=0.002)


def test_use_as_fit_start_writes_beta_and_lambda_together():
    """start_panel.apply: the νGθ_T row sets both sidebar fields; λ - β stays."""
    import streamlit as st

    from app_parts import start_panel
    from app_parts.sidebar import HELD

    model = _layer(coeffs=(0.2, 0.0, 0.3, 0.0))
    rec = sv.Suggestion(sv.G_LABEL, sv.G_KEY, 7.0, "closed form").record()
    try:
        start_panel.apply(model, [rec])
        beta, lam = st.session_state["s_S.beta"], st.session_state["s_S.lambda"]
        assert beta + lam == pytest.approx(7.0) and lam - beta == pytest.approx(0.1)
        assert st.session_state[HELD]["s_S.lambda"] == lam
        assert "s_S.g" not in st.session_state
        moved = model.with_value("S.beta", beta).with_value("S.lambda", lam)
        assert [r["key"] for r in start_panel.still_applied(moved, ELECTRODE)] == [sv.G_KEY]
    finally:
        for k in ("s_S.beta", "s_S.lambda", HELD, start_panel.APPLIED, start_panel.NOTICE):
            st.session_state.pop(k, None)


def test_range_warning_checks_each_coefficient_the_g_row_moves():
    """λ pushed past its ±5 range by the νGθ_T row: the warning names S.lambda."""
    from app_parts import start_panel

    model = _layer(coeffs=(-1.0, 0.0, 4.0, 0.0))  # g = 3; g = 10 needs λ = 7.5
    text = start_panel.range_warning(model, ELECTRODE, sv.G_KEY, 10.0)
    assert text.startswith("S.lambda: outside the model's range") and "S.beta" not in text
    assert start_panel.range_warning(_layer(g=3.0), ELECTRODE, sv.G_KEY, 7.0) == ""


def test_split_exactly_at_the_ends_of_the_range_is_accepted():
    """ΔE_p generated at g = 10 or 2.5 (one rate) gives that g, not nothing."""
    for g in (surface.G_PHASE_MAX, sv.PHASE_G_MIN):
        truth = _layer(g=g, ks=1e5)
        got, _, how, _ = sv.phase_value(_layer(g=1.0, ks=1e5), _closed_rows(truth, (0.01,)))
        assert got == pytest.approx(g, abs=1e-9) and "sidebar k_s" in how


def test_a_fit_pinned_at_a_bound_is_not_a_start_value():
    """ΔE_p shrinking with v drives k_s to its bound; no k_s, no fitted pair."""
    rows = [
        {"file": "a", "v_Vs": 0.01, "dEp_V": 0.100},
        {"file": "b", "v_Vs": 0.05, "dEp_V": 0.099},
    ]
    g, ks, how, _ = sv.phase_value(_layer(g=1.0, ks=100.0), rows)
    assert ks is None and "fitted together" not in how


def test_inconsistent_rows_at_one_rate_are_not_reported_as_used():
    """A 400 mV row beside a g = 7 row at the same rate is not silently
    dropped from the median while being listed as used."""
    truth = _layer(ks=1e5)
    rows = _closed_rows(truth, (0.01,)) + [{"file": "bad", "v_Vs": 0.01, "dEp_V": 0.40}]
    g, _, how, files = sv.phase_value(_layer(g=1.0, ks=1e5), rows)
    assert "bad" not in files or how.startswith("upper estimate")
    assert not (files == ["0.01", "bad"] and "closed form" in how)


def test_asymmetric_layer_at_350_k_gives_e0_from_the_centre_not_e_half():
    """β = 5, λ = 2, α = 0.3, T = 350 K (E_c = E⁰′ - 3RT/F): the E⁰′ row
    removes the centre shift and the delay skew; g and E⁰′ close to the truth."""
    truth = SurfaceModel(
        couples=(SurfaceCouple(E0=0.17, ks_s=1e3, alpha=0.3),),
        Gamma_mol_cm2=1e-10,
        beta=5.0,
        lam=2.0,
        T_K=350.0,
    )
    lo, hi = surface.phase_spinodals_V(truth)
    rows = []
    for v in (0.01, 0.05):
        wave = Waveform("CV", lo - 0.4, hi + 0.4, v)
        sim = surface.simulate(truth, AREA, wave, points_per_volt=1000)
        r = peaks.measure_waves(sim.potential, sim.current, v, [peaks.BaselineSpec()])[0]
        rows.append({**r, "source": "data", "file": f"{v}"})
    start = replace(truth, beta=3.0, lam=0.0)  # g = 3, λ - β kept
    start = replace(start, couples=(replace(truth.couples[0], ks_s=100.0, E0=0.1),))
    s = {x.key: x for x in sv.suggest(start, ELECTRODE, rows)}
    assert abs(np.median([r["E_half_V"] for r in rows]) - 0.17) > 0.05  # E₁/₂ is not E⁰′
    assert s["ET1.E0"].value == pytest.approx(0.17, abs=1e-3)
    assert s[sv.G_KEY].value == pytest.approx(7.0, abs=0.05)
    moved = _applied(start, [s[sv.G_KEY]])
    assert moved.lam - moved.beta == pytest.approx(truth.lam - truth.beta)


def test_sidebar_caption_uses_the_chosen_temperature_and_r_u(monkeypatch):
    """surface_form draws the caption with T and R_u applied (a stub sidebar)."""
    import streamlit as st

    from app_parts import sidebar

    captions = []

    class Box:
        def caption(self, text):
            captions.append(text)

    class Bar(Box):
        def empty(self):
            return Box()

        def _value(self, label, key, **kw):
            return st.session_state[key]

        selectbox = radio = number_input = _value

    state = {
        "s_regime": "Frumkin interactions (one couple)",
        "s_kinetics": "butler_volmer",
        "s_S.beta": 3.5,
        "s_S.lambda": 3.5,
        "s_T": 350.0,
        "s_Ru": 0.0,
    }
    keys = list(state) + [sidebar.HELD]
    try:
        for k, v in state.items():
            st.session_state[k] = v
        model = sidebar.surface_form(Bar())
        assert model.T_K == 350.0
        w0 = surface.phase_hysteresis_V(model) * 1e3
        assert any(f"hysteresis {w0:.0f} mV" in c for c in captions), captions
        assert w0 > surface.phase_hysteresis_V(replace(model, T_K=298.15)) * 1e3 + 10
        captions.clear()
        st.session_state["s_Ru"] = 50.0
        sidebar.surface_form(Bar())
        # g > 2 runs behind R_u; W₀ is the layer's own (at E_eff), the iR drop adds
        assert any(f"hysteresis {w0:.0f} mV" in c and "iR drop" in c for c in captions)
    finally:
        for k in keys:
            st.session_state.pop(k, None)
        for k in list(st.session_state):
            if str(k).startswith("s_"):
                st.session_state.pop(k, None)


# ------------------------------------------- refinement by simulated ΔE_p
def _example_rows():
    """(rows, windows, sweeps) of the example series, peaks measured with the defaults."""
    rows, wins, sweeps = [], {}, []
    for path in sorted(EXAMPLE.glob("frumkin_*.txt")):
        raw = path.read_bytes()
        df = io.read_numeric_table(raw)
        E, i = df.iloc[:, 0].to_numpy(float), df.iloc[:, 1].to_numpy(float) * 1e-6
        v = io.detect_scan_rate(raw, path.name, None, E)[0]
        r = peaks.measure_waves(E, i, v, [peaks.BaselineSpec()])[0]
        rows.append({**r, "source": "data", "file": path.name})
        wins[path.name] = (-0.2, 0.55, None)
        sweeps.append(fit.Sweep(path.name, E, i, Waveform("CV", -0.2, 0.55, v), None))
    return rows, wins, sweeps


def _stand_in(monkeypatch, share=0.85):
    """phase_sim_split replaced by the closed form with its delays scaled by `share`: a
    'simulation' whose bias against the closed form is known (the real one runs ~15 %
    below it)."""

    def fake(model, g, ks, e0, v, window, measure=None):
        m = sv._with_g(model, g, ks)
        delays = surface.phase_fold_delay_V(m, v, True) + surface.phase_fold_delay_V(m, v, False)
        return surface.phase_hysteresis_V(m) + share * delays

    monkeypatch.setattr(sv, "phase_sim_split", fake)
    return fake


def test_refinement_removes_the_closed_form_bias(monkeypatch):
    """Rows made by the stand-in at g = 7, k_s = 1e3: the closed form reads k_s high, the
    refinement returns the truth (defect correction converges on a smooth bias)."""
    fake = _stand_in(monkeypatch)
    truth = _layer()
    rows = [{"file": f"{v}", "v_Vs": v, "dEp_V": fake(truth, 7.0, 1e3, 0.0, v, None),
             "E_half_V": 0.0, "status": "ok"} for v in (0.01, 0.05, 0.2)]  # fmt: skip
    wins = {r["file"]: (-0.4, 0.4, None) for r in rows}
    start = _layer(g=1.0, ks=100.0)
    closed = {x.key: x.value for x in sv.suggest(start, ELECTRODE, rows)}
    assert closed["ET1.ks"] > 1.1e3  # the bias the refinement is for
    ref = sv.phase_refine(start, rows, wins)
    assert ref["g"] == pytest.approx(7.0, abs=1e-3) and ref["ks"] == pytest.approx(1e3, rel=0.01)
    s = {x.key: x for x in sv.suggest(start, ELECTRODE, rows, refined=ref)}
    assert s[sv.G_KEY].value == ref["g"] and s["ET1.ks"].value == ref["ks"]
    assert sv.REFINED_TAG in s["ET1.ks"].source and not sv.refinable(list(s.values()))
    assert sv.refinable(sv.suggest(start, ELECTRODE, rows))
    # applied (β and λ moved by half Δg each, k_s set): the refinement still holds
    applied = _applied(start, list(s.values()))
    again = {x.key: x.value for x in sv.suggest(applied, ELECTRODE, rows, refined=ref)}
    assert again["ET1.ks"] == ref["ks"] and again[sv.G_KEY] == ref["g"]
    # other rows: a refinement of other data is not used
    other = [{**r, "dEp_V": r["dEp_V"] + 1e-3} for r in rows]
    assert sv.suggest(start, ELECTRODE, other, refined=ref)[1].value != ref["g"]


def test_refinement_at_one_rate_moves_g_only(monkeypatch):
    """One scan rate: g refined at the sidebar k_s, no k_s row from it."""
    fake = _stand_in(monkeypatch)
    rows = [{"file": "a", "v_Vs": 0.05, "dEp_V": fake(_layer(), 7.0, 1e3, 0.0, 0.05, None),
             "E_half_V": 0.0, "status": "ok"}]  # fmt: skip
    ref = sv.phase_refine(_layer(g=3.0, ks=1e3), rows, {"a": (-0.4, 0.4, None)})
    assert ref["ks"] is None and ref["g"] == pytest.approx(7.0, abs=1e-3)


@pytest.mark.parametrize(
    "model, rows, wins, why",
    [
        (_layer(g=0.0, ks=10.0), None, {}, "not a Frumkin layer"),
        (
            _layer(),
            [{"file": "a", "v_Vs": 0.05, "dEp_V": 0.19, "E_half_V": 0.0, "status": "ok"}],
            {},
            "without its waveform window",
        ),  # fmt: skip
        (
            _layer(),
            [{"file": "a", "v_Vs": 0.05, "dEp_V": 5.0, "E_half_V": 0.0, "status": "ok"}],
            {"a": (-1, 1, None)},
            "no closed-form reading",
        ),  # fmt: skip
    ],
    ids=["langmuir", "no-window", "no-reading"],
)
def test_refinement_says_why_not(model, rows, wins, why):
    """Nothing to refine: a status, never a value."""
    ref = sv.phase_refine(model, rows, wins)
    assert set(ref) == {"status"} and why in ref["status"]


@pytest.mark.slow
def test_example_converges_from_the_refined_start():
    """On the example the refined k_s lands within the fit's ~3 % basin (the
    closed form's is 15 % high), and the fit of E⁰′, λ, k_s from the refined start returns
    the truth (νGθ_T 7, k_s 1e3 s⁻¹, E⁰′ 0.17 V)."""
    rows, wins, sweeps = _example_rows()
    cfg = config.from_yaml((EXAMPLE / "fit.yaml").read_text(encoding="utf-8"))
    truth = cfg.chemistry
    far = replace(truth, beta=0.25, lam=0.25)
    far = replace(far, couples=(replace(truth.couples[0], ks_s=100.0, E0=0.15),))
    electrode = Electrode(geometry="planar", area_mm2=cfg.electrode.area_mm2)
    ref = sv.phase_refine(far, rows, wins)
    assert ref["ks"] == pytest.approx(1e3, rel=0.03) and ref["g"] == pytest.approx(7, abs=0.01)
    sugg = [x for x in sv.suggest(far, electrode, rows, refined=ref) if x.key != "S.Gamma"]
    good = _applied(far, sugg)
    out = fit.fit_sweeps(sweeps, good, electrode, cfg.fit, workers=1, time_limit_s=900)
    assert out.values["S.lambda"] + good.beta == pytest.approx(7.0, abs=2e-3)
    assert out.values["ET1.ks"] == pytest.approx(1e3, rel=0.01)
    assert out.values["ET1.E0"] == pytest.approx(0.17, abs=5e-4)
    assert out.r2 > 0.999


@pytest.mark.slow
@pytest.mark.parametrize("ks", [970.0, 1030.0])
def test_example_basin_holds_three_percent_off_in_ks(ks):
    """The basin regression: from the truth with k_s 3 % off, the fit of the
    example returns the truth (10 % off was measured failing)."""
    _, _, sweeps = _example_rows()
    cfg = config.from_yaml((EXAMPLE / "fit.yaml").read_text(encoding="utf-8"))
    start = replace(cfg.chemistry, couples=(replace(cfg.chemistry.couples[0], ks_s=ks),))
    electrode = Electrode(geometry="planar", area_mm2=cfg.electrode.area_mm2)
    out = fit.fit_sweeps(sweeps, start, electrode, cfg.fit, workers=1, time_limit_s=900)
    assert out.values["ET1.ks"] == pytest.approx(1e3, rel=0.01)
    assert out.values["S.lambda"] + start.beta == pytest.approx(7.0, abs=2e-3)
    assert out.r2 > 0.999


@pytest.mark.slow
def test_app_refine_button_puts_the_refined_ks_in_the_table():
    """The example in the app (fit.yaml, then its three files), default peak settings: the
    tails within 3σ of the noise flag no file (otherwise two files drop out
    and no k_s is read), and the table offers *Refine νGθ_T and k_s by simulation*,
    which moves k_s from the closed form's ~1.15e3 to within 3 % of 1e3 s⁻¹."""
    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT

    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    raw = (EXAMPLE / "fit.yaml").read_bytes()
    at.sidebar.file_uploader(key="session_upload").set_value(
        [("fit.yaml", raw, "application/x-yaml")]
    ).run()
    files = [(p.name, p.read_bytes(), "text/plain") for p in sorted(EXAMPLE.glob("frumkin_*"))]
    at.file_uploader[0].set_value(files).run()
    assert not at.exception

    def table():
        return next(e.value for e in at.get("data_editor") if "suggested" in e.value.columns)

    assert at.selectbox(key="pk_base_r").value == "two_sided"
    before = table().set_index("parameter")
    assert before.loc["k_s (s⁻¹)", "suggested"] == pytest.approx(1.15e3, rel=0.03)
    refine = [b for b in at.button if b.label == "Refine νGθ_T and k_s by simulation"]
    assert len(refine) == 1
    refine[0].click().run()
    assert not at.exception and not at.warning
    after = table().set_index("parameter")
    assert after.loc["k_s (s⁻¹)", "suggested"] == pytest.approx(1e3, rel=0.03)
    assert sv.REFINED_TAG in after.loc["k_s (s⁻¹)", "source"]
    at.run()  # drawn before it was pressed; the next run, with the refined row, omits it
    assert not [b for b in at.button if b.label == "Refine νGθ_T and k_s by simulation"]
    assert table().set_index("parameter").loc["k_s (s⁻¹)", "suggested"] == pytest.approx(
        after.loc["k_s (s⁻¹)", "suggested"]
    )


# ------------------------------------------------- start values from several files
def _skewed_rows(truth, rates, off=None):
    """Closed-form rows of `truth`: ΔE_p, and E₁/₂ = E_c + half the delay difference;
    `off` {v: extra E₁/₂ in V} for rows the closed form does not describe."""
    c = truth.couples[0]
    nf = c.n * surface.FARADAY / (surface.GAS_CONSTANT * truth.T_K)
    e_c = c.E0 + ((truth.mu - truth.beta) + (truth.lam - truth.gamma)) / nf
    rows = []
    for v in rates:
        skew = 0.5 * (
            surface.phase_fold_delay_V(truth, v, True) - surface.phase_fold_delay_V(truth, v, False)
        )
        rows.append({"file": f"{v}", "v_Vs": v, "status": "ok", "source": "data",
                     "dEp_V": sv._phase_split(truth, truth.g, c.ks_s, v)[0],
                     "E_half_V": e_c + skew + (off or {}).get(v, 0.0)})  # fmt: skip
    return rows


def test_e0_skew_uses_only_the_files_the_phase_reading_used():
    """α = 0.3, k_s = 100 s⁻¹; the 0.1 and 0.2 V/s files exceed the 20 %
    delay share and their E₁/₂ is off the closed form by 5 mV. E⁰′ comes from the two
    files the νGθ_T reading used, file by file, and lands on the truth (the median over
    all four was 2.5 mV off)."""
    truth = _layer(g=7.0, ks=100.0, alpha=0.3)
    truth = replace(truth, couples=(replace(truth.couples[0], E0=0.17),))
    rows = _skewed_rows(truth, (0.005, 0.01, 0.1, 0.2), off={0.1: 5e-3, 0.2: 5e-3})
    g, ks, how, files = sv.phase_value(_layer(g=1.0, ks=100.0, alpha=0.3), rows)
    assert files == ["0.005", "0.01"] and g == pytest.approx(7.0, abs=1e-6)
    start = _layer(g=3.0, ks=100.0, alpha=0.3)
    e0 = {x.key: x for x in sv.suggest(start, ELECTRODE, rows)}["ET1.E0"]
    assert e0.value == pytest.approx(0.17, abs=1e-6)
    assert e0.files == ["0.005", "0.01"]


def test_e0_takes_no_skew_from_an_upper_estimate():
    """When νGθ_T is only the upper estimate (W₀ alone), the closed form
    does not describe the delays: E⁰′ is E₁/₂ minus the centre shift, no skew, said so."""
    truth = _layer(g=7.0, ks=100.0, alpha=0.3)
    rows = _skewed_rows(truth, (0.05,))  # delays 24 % of ΔE_p
    start = _layer(g=3.0, ks=100.0, alpha=0.3)
    assert sv.phase_value(start, rows)[2].startswith("upper estimate")
    e0 = {x.key: x for x in sv.suggest(start, ELECTRODE, rows)}["ET1.E0"]
    assert e0.value == pytest.approx(rows[0]["E_half_V"], abs=1e-12)  # β = λ: no shift
    assert "no jump-delay skew" in e0.source


def test_refinement_inside_the_bistable_window_is_a_status():
    """A scan starting 30 mV above E_c, product side, inside the bistable
    window (the phase-start rule): phase_refine returns the engine's refusal as a
    status, not a raise."""
    rows = [
        {"file": f, "v_Vs": v, "dEp_V": dep, "E_half_V": 0.0, "status": "ok", "source": "data"}
        for f, v, dep in (("a", 0.01, 0.181), ("b", 0.05, 0.190), ("c", 0.2, 0.205))
    ]
    wins = {f: (0.03, 0.45, -0.45) for f in "abc"}
    ref = sv.phase_refine(_layer(), rows, wins)
    assert set(ref) == {"status"} and "bistable window" in ref["status"]


def test_refinement_solver_failure_is_a_status(monkeypatch):
    """A solver failure in the simulation is a status too."""

    def fail(*a, **kw):
        raise RuntimeError("Radau did not converge")

    monkeypatch.setattr(sv, "phase_sim_split", fail)
    rows = [{"file": "a", "v_Vs": 0.05, "dEp_V": 0.19, "E_half_V": 0.0, "status": "ok"}]
    ref = sv.phase_refine(_layer(), rows, {"a": (-0.4, 0.4, None)})
    assert set(ref) == {"status"} and "Radau did not converge" in ref["status"]


def test_refinement_rms_is_that_of_the_returned_values(monkeypatch):
    """The last simulation is at the returned (g, k_s), and rms_V is its rms."""
    fake = _stand_in(monkeypatch)
    calls = []

    def spy(model, g, ks, e0, v, window, measure=None):
        calls.append((g, ks, v))
        return fake(model, g, ks, e0, v, window)

    monkeypatch.setattr(sv, "phase_sim_split", spy)
    rows = [{"file": f"{v}", "v_Vs": v, "dEp_V": fake(_layer(), 7.0, 1e3, 0.0, v, None) + 1e-4,
             "E_half_V": 0.0, "status": "ok"} for v in (0.01, 0.05, 0.2)]  # fmt: skip
    ref = sv.phase_refine(_layer(g=1.0, ks=100.0), rows, {r["file"]: (-0.4, 0.4, None)
                                                          for r in rows})  # fmt: skip
    last = calls[-3:]
    assert all(g == ref["g"] and ks == ref["ks"] for g, ks, _ in last)
    res = [fake(_layer(), ref["g"], ref["ks"], 0.0, r["v_Vs"], None) - r["dEp_V"] for r in rows]
    assert ref["rms_V"] == pytest.approx(math.sqrt(np.mean(np.square(res))), rel=1e-12)
    assert "not settled" not in ref["how"]


def test_refinement_that_does_not_settle_says_so(monkeypatch):
    """A bias that flips sign every step never settles: the result says so."""
    fake = _stand_in(monkeypatch)
    count = [0]

    def flip(model, g, ks, e0, v, window, measure=None):
        count[0] += 1
        return fake(model, g, ks, e0, v, window) + (1e-3 if count[0] % 2 else -1e-3)

    monkeypatch.setattr(sv, "phase_sim_split", flip)
    rows = [{"file": "a", "v_Vs": 0.05, "dEp_V": fake(_layer(), 7.0, 1e3, 0.0, 0.05, None),
             "E_half_V": 0.0, "status": "ok"}]  # fmt: skip
    ref = sv.phase_refine(_layer(g=3.0, ks=1e3), rows, {"a": (-0.4, 0.4, None)})
    assert "status" not in ref
    assert f"not settled after {sv.PHASE_REFINE_ITER} steps" in ref["how"]


def test_example_rows_are_all_usable_with_the_app_default_baselines():
    """Negative tail: the example measured as the app measures it (wave_rows,
    the default two-sided reverse baseline) keeps all three files (tails within 3σ of the
    noise), so νGθ_T and k_s are both read and the refinement is offered."""
    from app_parts.peaks_panel import PEAK_DEFAULT, PeakSettings, wave_rows

    ps = PeakSettings(
        specs=(peaks.BaselineSpec(PEAK_DEFAULT["f"], method_r=PEAK_DEFAULT["r"]),),
        ranges=(None,), smooth_V=0.004, ru=0.0, n=1, pair=None,
    )  # fmt: skip
    curves = []
    for path in sorted(EXAMPLE.glob("frumkin_*.txt")):
        raw = path.read_bytes()
        df = io.read_numeric_table(raw)
        E, i = df.iloc[:, 0].to_numpy(float), df.iloc[:, 1].to_numpy(float) * 1e-6
        curves.append(("data", path.name, io.detect_scan_rate(raw, path.name, None, E)[0], E, i))
    rows = wave_rows(curves, ps, layer=True)
    good, left = sv.split_rows(rows)
    assert len(good) == 3, left
    cfg = config.from_yaml((EXAMPLE / "fit.yaml").read_text(encoding="utf-8"))
    sugg = sv.suggest(cfg.chemistry, ELECTRODE, rows)
    s = {x.key: x for x in sugg}
    assert s[sv.G_KEY].value is not None and s["ET1.ks"].value is not None
    assert len(s["ET1.ks"].files) == 3 and sv.refinable(sugg)
