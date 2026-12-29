"""echem-lab 2.0: a chronocoulometry series read as Anson's line, q against
t^½ (series.anson_line), the twin of the CA series' Cottrell line.

Source: Bard, Faulkner and White, Electrochemical Methods, 3rd ed. (2022), eq. 6.6.2,
p. 296: Q = 2nFAD^½C*t^½/π^½ + Q_dl + nFAΓ (read on the page; Anson, Anal. Chem. 1964,
applied the method to adsorption; it prints no equation).

Validation logic (every demonstration is an oracle):

a. demonstration 1, a Nernstian layer alone, series in S.Gamma: the line is flat (slope 0
   to round-off), the intercept is linear in Γ with slope nFA·Δz (Δz the equilibrium
   conversion of the step, 1 − 1.7e-5 at ±0.3 V from E⁰′), Γ_Anson = Γ to 1e-4, status ok;
b. demonstration 2, a kinetic layer, series in ET1.ks: the simulated charge is the
   first-order relaxation q∞(1 − e^{−κt}), κ = series.layer_step_rate (exact for one
   Langmuir couple), so the advised t_min (5/κ) is the right one; |Γ_Anson/Γ − 1| grows
   as k_s falls, the status says "window too short" exactly where t_min < 5/κ, and a
   window that starts at 5/κ reads Γ within 1 %;
c. a solution alone: the slope is 2nFAc√(D/π) (2 × Cottrell) to 1e-4, D_Anson = D, and
   Γ_Anson ≈ 0;
d. Q_dl: with a C_dl in the run, Γ_Anson = (intercept − C_dl·ΔE)/nFA still reads Γ;
e. the window: the first sample is always left out (a spike there changes nothing),
   t_min/t_max are honoured, no step and too few points are said;
f. the refusals kept: a Nernstian layer's series of currents is the engine's Dirac
   refusal per row; a kinetic layer's Cottrell reading carries a note that it is not a
   layer's;
g. the manifest's anson_line block and echemlab.api.run_series on chronocoulometry;
h. the fit's peak_charge block (dataset names, refusal text) is marked
   untrusted, in the manifest and in FitResult's own copy;
i. the app's Series tab runs a layer's chronocoulometry series (the block lifted for it
   only) and draws the q-against-t^½ figure.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from echemlab import engine, series, surface
from echemlab.params import Chemistry, Electrode, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

F = series.FARADAY
EL = Electrode(area_mm2=1.0)
AREA = EL.area_m2
CC = Waveform("CA", E_start=0.3, E_step=-0.3, duration_s=1.0, observation="charge")


def layer_sim(Cdl_F: float = 0.0):
    """The Series tab's surface runner, with an optional C_dl."""
    return lambda m, e, w: surface.simulate(m, e.area_m2, w, Cdl_F=Cdl_F)


def solution_sim(Cdl_F: float = 0.0):
    """engine.run as a series runner, with an optional C_dl."""
    return lambda m, e, w: engine.run(m, e, w, Cdl_F=Cdl_F)


def layer(ks: float = math.inf, gamma: float = 1e-10) -> SurfaceModel:
    """One Langmuir couple at E⁰′ = 0."""
    return SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=ks),), Gamma_mol_cm2=gamma)


# ---------------------------------------------------------------------- a. demonstration 1
def test_demo1_gamma_series_flat_line_and_intercept_slope_nFA():
    """A Nernstian layer: flat line, intercept linear in Γ with slope nFA·Δz, Γ_Anson = Γ."""
    gammas = [2e-11, 5e-11, 1e-10, 2e-10]
    res = series.run(layer(), EL, CC, "S.Gamma", gammas, layer_sim())
    t = res.table
    assert res.observation == "charge" and list(t.columns[:-1]) == series.ANSON_COLUMNS
    assert (t["status"] == "ok").all(), t["status"].tolist()
    # flat: the slope is round-off of the intercept
    assert (t["slope_C_s05"].abs() <= 1e-12 * t["intercept_C"].abs()).all()
    assert (t["r2"] == 1.0).all()  # flat to round-off: R² reads 1, not its noise
    assert np.allclose(t["slope_ref_C_s05"], 0.0)
    dz = series._layer_dz(layer(), CC.E_start, CC.E_step)
    assert dz == pytest.approx(-1.0, abs=2e-5)  # a reduction, 1.7e-5 short of whole
    lf = series.line_fit(t["value"] * 1e4, t["intercept_C"])  # Γ in mol/m²
    assert lf.slope == pytest.approx(F * AREA * dz, rel=1e-9)
    assert abs(lf.intercept) < 1e-20
    assert np.allclose(t["intercept_C"], t["intercept_ref_C"], rtol=1e-9, atol=0)
    assert t["deviation_Gamma"].abs().max() < 1e-4
    assert np.allclose(t["Gamma_anson_mol_cm2"], np.array(gammas) * abs(dz), rtol=1e-9)
    assert t["D_anson_cm2_s"].isna().all()  # a layer has no D to read


# ---------------------------------------------------------------------- b. demonstration 2
def test_layer_step_rate_is_the_simulated_relaxation():
    """q(t) of one BV couple is q∞(1 − e^{−κt}) with κ = layer_step_rate: the rate the
    advised window rests on (the Simulate tab's surface_step_references form)."""
    m = layer(ks=1.0)
    kappa = series.layer_step_rate(m, CC)
    f = F / (8.314462618 * m.T_K)
    assert kappa == pytest.approx(math.exp(0.5 * f * 0.3) + math.exp(-0.5 * f * 0.3))
    sim = surface.simulate(m, AREA, CC)
    q_inf = F * AREA * 1e-10 * 1e4 * series._layer_dz(m, CC.E_start, CC.E_step)
    assert np.allclose(sim.charge, q_inf * (1 - np.exp(-kappa * sim.time)),
                       rtol=0, atol=1e-6 * abs(q_inf))  # fmt: skip
    assert series.layer_step_rate(layer(), CC) is None
    # far past E⁰′ the engine caps the common prefactor at e^EXP_CAP: so does the rate
    far = Waveform("CA", E_start=0.3, E_step=-4.0, observation="charge")
    assert series.layer_step_rate(m, far) == pytest.approx(math.exp(surface.EXP_CAP), rel=1e-12)
    assert series.anson_advised_t_min(m, CC) == pytest.approx(5 / kappa)


def test_demo2_ks_series_bends_and_the_status_says_so():
    """Falling k_s: the deviation grows monotonically; 'window too short' exactly where
    t_min < 5/κ; fast couples read Γ."""
    ks = [0.01, 0.1, 1.0, 10.0, 100.0, 1000.0]
    res = series.run(layer(ks=1.0), EL, CC, "ET1.ks", ks, layer_sim())
    t = res.table
    dev = t["deviation_Gamma"].abs().to_numpy()
    assert np.all(np.diff(dev) <= 1e-12), dev  # falls as k_s rises (the last two: a tie)
    assert dev[0] > 0.9 and dev[1] > 0.1 and dev[2] > 0.01  # 0.99, 0.21, 0.020 measured
    assert dev[-1] < 1e-4 and dev[-2] < 1e-4
    short = t["t_min_s"] < t["t_min_advised_s"]
    assert short.tolist() == [True, True, True, True, False, False]
    flagged = t["status"].str.startswith("window too short")
    assert flagged.tolist() == short.tolist()
    assert (t.loc[~short, "status"] == "ok").all()
    assert (t["intercept_C"].abs() <= t["intercept_ref_C"].abs() * (1 + 1e-9)).all()


def test_demo2_a_window_from_5_relaxation_times_reads_gamma():
    """Starting the window at the advised t_min: status ok, Γ within 1 %."""
    m = layer(ks=1.0)
    t_min = series.anson_advised_t_min(m, CC)
    res = series.run(m, EL, CC, "S.Gamma", [1e-10], layer_sim(), t_min=t_min)
    row = res.table.iloc[0]
    assert row["status"] == "ok" and row["t_min_s"] >= t_min
    assert abs(row["deviation_Gamma"]) < 1e-2


# ---------------------------------------------------------------------- c. solution alone
def test_solution_slope_is_twice_cottrell_and_gamma_is_zero():
    """A planar Nernstian E step in solution: slope 2nFAc√(D/π), D_Anson = D, Γ_Anson ≈ 0."""
    c = Chemistry(c_ox_mM=1.0, c_red_mM=0.0)
    res = series.run(c, EL, CC, "P.c_ox_mM", [0.5, 1.0, 2.0], solution_sim())
    t = res.table
    assert (t["status"] == "ok").all(), t["status"].tolist()
    want = [-2 * F * AREA * x * math.sqrt(7e-10 / math.pi) for x in t["value"]]
    assert np.allclose(t["slope_ref_C_s05"], want, rtol=1e-4)  # cathodic: negative
    assert np.allclose(t["slope_C_s05"], t["slope_ref_C_s05"], rtol=1e-4)
    assert t["deviation_D"].abs().max() < 1e-4  # 2.6e-7 measured
    assert np.allclose(t["D_anson_cm2_s"], 7e-6, rtol=1e-4)
    assert t["Gamma_anson_mol_cm2"].abs().max() < 1e-13  # a monolayer is ~1e-10
    assert t["deviation_Gamma"].isna().all() and (t["Gamma_mol_cm2"] == 0).all()


# ---------------------------------------------------------------------- d. Q_dl
@pytest.mark.parametrize("ks", [math.inf, 1e3])
def test_q_dl_is_subtracted_before_gamma(ks):
    """With C_dl in the run, Γ_Anson still reads Γ: (intercept − C_dl·ΔE)/nFA."""
    cdl = 2e-7  # 20 µF cm⁻² on 1 mm²
    res = series.run(layer(ks), EL, CC, "S.Gamma", [1e-10], layer_sim(cdl), Cdl_F=cdl)
    row = res.table.iloc[0]
    assert row["Q_dl_C"] == pytest.approx(cdl * -0.6)
    assert row["status"] == "ok"
    assert abs(row["deviation_Gamma"]) < 1e-4


def test_solution_intercept_is_q_dl():
    """A solution with C_dl: the intercept is Q_dl and Γ_Anson ≈ 0."""
    cdl = 2e-7
    res = series.run(Chemistry(c_ox_mM=1.0), EL, CC, "P.c_ox_mM", [1.0], solution_sim(cdl),
                     Cdl_F=cdl)  # fmt: skip
    row = res.table.iloc[0]
    assert row["intercept_ref_C"] == pytest.approx(cdl * -0.6)
    assert row["intercept_C"] == pytest.approx(row["intercept_ref_C"], rel=1e-3)
    assert abs(row["Gamma_anson_mol_cm2"]) < 1e-13


# ---------------------------------------------------------------------- e. the window
def _synthetic(t0: float = 0.0):
    """q = a + b√t on 101 times from t0 to 1 s, with a spike at the first sample."""
    t = np.linspace(t0, 1.0, 101)
    q = -1e-8 - 2e-7 * np.sqrt(t)
    q[0] = 5.0  # whatever sits there must not reach the line
    return t, q


@pytest.mark.parametrize("t0", [0.0, 1e-3])
def test_the_first_sample_is_always_left_out(t0):
    """Manual 12: leave the t = 0 point out of an Anson plot; also a first sample at t > 0."""
    t, q = _synthetic(t0)
    out = series.anson_line(t, q, Chemistry(), EL, CC)
    assert out["t_min_s"] == t[1]
    assert out["slope_C_s05"] == pytest.approx(-2e-7) and out["intercept_C"] == pytest.approx(-1e-8)


def test_t_min_and_t_max_bound_the_window():
    """Only t_min ≤ t ≤ t_max are fitted; fewer than two points, or no step, are said."""
    t, q = _synthetic()
    out = series.anson_line(t, q, Chemistry(), EL, CC, t_min=0.2, t_max=0.5)
    assert out["t_min_s"] == pytest.approx(0.2) and out["t_max_s"] == pytest.approx(0.5)
    out = series.anson_line(t, q, Chemistry(), EL, CC, t_min=0.9, t_max=0.905)
    assert out["status"].startswith("no line")
    flat = Waveform("CA", E_start=0.1, E_step=0.1, observation="charge")
    assert series.anson_line(t, q, Chemistry(), EL, flat)["status"] == series.ANSON_NO_STEP


def test_a_partial_step_and_a_film_are_said():
    """A step to E⁰′ converts half the layer (said; Γ_Anson reads that half); a finite film
    has no intercept reference."""
    half = Waveform("CA", E_start=0.3, E_step=0.0, duration_s=0.1, observation="charge")
    res = series.run(layer(), EL, half, "S.Gamma", [1e-10], layer_sim())
    row = res.table.iloc[0]
    assert "converts 50.0% of the layer" in row["status"]
    assert row["Gamma_anson_mol_cm2"] == pytest.approx(0.5e-10, rel=1e-4)
    t, q = _synthetic()
    film = SurfaceModel(tau_film_s=0.1)
    out = series.anson_line(t, q, film, EL, CC)
    assert series.ANSON_FILM in out["status"] and math.isnan(out["intercept_ref_C"])


def test_observation_argument_and_its_refusals():
    """observation='charge' turns a CA of currents into chronocoulometry; on a CV, or an
    unknown observation, it is refused."""
    ca = Waveform("CA", E_start=0.3, E_step=-0.3, duration_s=0.2)
    res = series.run(layer(), EL, ca, "S.Gamma", [1e-10], layer_sim(), observation="charge")
    assert res.observation == "charge" and res.table["status"].iloc[0] == "ok"
    assert "charge_C" in res.curves[1e-10]
    with pytest.raises(ValueError, match="chronocoulometry"):
        series.run(layer(), EL, Waveform("CV"), series.SCAN_RATE, [0.1], layer_sim(),
                   observation="charge")  # fmt: skip
    with pytest.raises(ValueError, match="observation"):
        series.run(layer(), EL, ca, "S.Gamma", [1e-10], layer_sim(), observation="q")
    with pytest.raises(ValueError, match="C_dl"):
        series.run(layer(), EL, CC, "S.Gamma", [1e-10], layer_sim(), Cdl_F=-1.0)


def test_a_run_without_charge_is_a_row_error():
    """A runner that returns no charge: the row says so, the series goes on."""
    res = series.run(Chemistry(), EL, CC, "P.c_ox_mM", [1.0],
                     lambda m, e, w: engine.run(m, e, w.__class__("CA", E_start=0.3,
                                                                   E_step=-0.3)))  # fmt: skip
    assert res.table["status"].iloc[0].startswith("error: run returned no charge")


# ---------------------------------------------------------------------- f. refusals kept
def test_layer_current_series_keeps_its_refusal_and_note():
    """A Nernstian layer's CA of currents: each row the engine's Dirac refusal. A kinetic
    layer's Cottrell reading runs but carries LAYER_COTTRELL_NOTE."""
    ca = Waveform("CA", E_start=0.3, E_step=-0.3, duration_s=0.2)
    res = series.run(layer(), EL, ca, "S.Gamma", [1e-10], layer_sim())
    assert "Dirac" in res.table["status"].iloc[0]
    res = series.run(layer(ks=10.0), EL, ca, "S.Gamma", [1e-10], layer_sim())
    assert series.LAYER_COTTRELL_NOTE in res.table["status"].iloc[0]
    assert res.observation == "current"


# ---------------------------------------------------------------------- g. manifest, api
def test_record_and_api_run_series_carry_the_anson_block():
    """series.record's anson_line block (source, columns, largest deviations), through
    echemlab.api.run_series, which marks the statuses untrusted."""
    from echemlab import api

    res = api.run_series(layer(), CC, EL, "S.Gamma", [1e-10, 2e-10])
    assert list(res.table.columns[:-1]) == series.ANSON_COLUMNS
    block = res.manifest["series"]["anson_line"]
    assert "eq. 6.6.2" in block["closed_form"] and "Anson 1964" in block["closed_form"]
    assert block["largest_deviation_Gamma"] < 1e-4 and block["largest_deviation_D"] is None
    assert len(block["intercept_C"]) == 2 and "ca_line" not in res.manifest["series"]
    assert "/series/status" in res.manifest["untrusted_text"]["fields"]


# ------------------------------------------------------- h. the fit's peak_charge block
def test_peak_charge_is_marked_untrusted():
    """fit.peak_charge names each sweep by its dataset: its pointer is listed."""
    from echemlab import provenance

    man = {"fit": {"peak_charge": {"sweeps": [{"file": "cell_a.txt"}]}}}
    assert "/fit/peak_charge" in provenance.untrusted_fields(man)


# ---------------------------------------------------------------------- i. the app
@pytest.mark.slow
def test_the_series_tab_runs_a_layers_chronocoulometry_series():
    """Chronocoulometry of a Nernstian layer: no block, a Γ series runs, the Anson table and
    the q-against-t^½ figure (four layers: q, fitted line, extrapolation, expected
    intercept) are drawn;
    a CA of currents of the same layer keeps the block."""
    import json

    from test_app import surface_app

    from app_parts.series_tab import ANSON_CAPTION, LAYER_STEP_SERIES

    at = surface_app()
    at.sidebar.radio(key="s_kinetics").set_value("nernst").run()
    at.sidebar.selectbox(key="s_technique").set_value("CA").run()
    assert LAYER_STEP_SERIES in [i.value for i in at.info]
    at.sidebar.selectbox(key="s_technique").set_value("Chronocoulometry").run()
    assert LAYER_STEP_SERIES not in [i.value for i in at.info]
    at.selectbox(key="series_key").set_value("S.Gamma").run()
    at.radio(key="series_mode").set_value("List").run()
    at.text_input(key="sw_list_S.Gamma").set_value("1e-10, 2e-10").run()
    at.button(key="series_run").click().run()
    assert not at.exception, at.exception
    assert any(c.value == ANSON_CAPTION for c in at.caption)
    specs = [json.loads(e.proto.spec) for e in at.get("vega_lite_chart")]
    assert any(len(s.get("layer", [])) == 4 for s in specs)


# ---------------------------------------------------------------------- regressions, 1
def test_solution_behind_ru_has_no_closed_form():
    """A solution CA runs behind its R_u: no Cottrell reference (ca_line's either), the note
    says so, and R_u·C_dl enters the advised window."""
    c = Chemistry(c_ox_mM=1.0, Ru_ohm=1e4)
    assert series.cottrell_slope(c, EL, CC) is None
    res = series.run(c, EL, CC, "P.c_ox_mM", [1.0], solution_sim(2e-7), Cdl_F=2e-7)
    row = res.table.iloc[0]
    assert series.ANSON_OHMIC in row["status"] and math.isnan(row["slope_ref_C_s05"])
    assert math.isnan(row["deviation_D"])
    assert row["t_min_advised_s"] == pytest.approx(5 * 1e4 * 2e-7)
    assert row["status"].startswith("window too short")  # 1 ms < 10 ms


def test_rate_estimates_are_said():
    """Interactions, a square or several couples relax at rates not in closed form: the
    status says the advised window is an estimate."""
    m = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=1e3),), beta=0.5,
                     Gamma_mol_cm2=1e-10)  # fmt: skip
    assert not series.layer_rate_exact(m) and series.layer_rate_exact(layer(ks=1.0))
    t, q = _synthetic()
    out = series.anson_line(t, q, m, EL, CC)
    assert series.ANSON_ESTIMATE in out["status"]


def test_a_narrow_window_is_too_short_even_past_5_relaxation_times():
    """A window 5 ≤ κt ≤ 5.01 extrapolates 7 % low: flagged by the bias it leaves."""
    k = 343.0
    t = np.concatenate([[0.0], np.linspace(5 / k, 5.01 / k, 20)])
    assert series.anson_layer_bias(t[1:], k) < -0.05
    m = layer(ks=1.0)
    kappa = series.layer_step_rate(m, CC)
    t = np.concatenate([[0.0], np.linspace(5 / kappa, 5.01 / kappa, 20)])
    q = -9.6e-8 * (1 - np.exp(-kappa * t))
    out = series.anson_line(t, q, m, EL, CC)
    assert out["status"].startswith("window too short: the layer's relaxation")
    assert out["deviation_Gamma"] < -0.05


def test_no_overflow_far_past_e0():
    """A step volts away gives the capped rate, never NaN."""
    m = layer(ks=1.0)
    for e in (-1e307, 1e307):
        w = Waveform("CA", E_start=0.3, E_step=e, observation="charge")
        assert series.layer_step_rate(m, w) == pytest.approx(math.exp(surface.EXP_CAP))


# ---------------------------------------------------------------------- regressions, 2
def test_figure_keeps_close_values_apart_and_the_line_in_its_window():
    """Values equal to 4 digits stay separate traces, and the dashed line spans the fitted
    window, its extrapolation to 0 is its own part."""
    from app_parts.series_tab import anson_curves_frame

    res = series.run(layer(), EL, CC, "S.Gamma", [1.00001e-10, 1.00002e-10], layer_sim())
    frame = anson_curves_frame(res)
    assert frame["value"].nunique() == 2
    fit = frame[frame["what"] == "fitted line"]
    row = res.table.iloc[0]
    assert fit["x"].min() == pytest.approx(math.sqrt(row["t_min_s"]))
    assert fit["x"].max() == pytest.approx(math.sqrt(row["t_max_s"]))
    assert frame[frame["what"] == "extrapolation"]["x"].min() == 0.0
