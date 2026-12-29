"""DPV and SWV series (series.run), each row read by pulse_peaks.

Oracles (closed forms, read on the rendered pages):

- (b) calibration: a reversible couple's pulse peak is linear in c through zero (the
  problem is linear in the bulk concentration); its slope is Bard, Faulkner & White 2022
  eq. 8.4.9 for DPV, (δi)_max = nFAc√(D/πt_p)·(1 − σ)/(1 + σ), σ = exp(nfΔE/2), and Table
  8.5.1 (p. 380) for SWV, Δi_p = nFAc√(D/πt_p)·Δψ_p, Δψ_p = 0.9186 at nΔE_p = 50 mV,
  nΔE_s = 5 mV.
- (a) capacitive background: at R_u = 0 a jump moves C_dl·ΔE at the leg's start
  (test_pulse_techniques' pt12 test), so an SWV datum averaged over the whole half-period carries
  C_dl·ΔE_leg/t_p: the forward leg jumps s(ΔE_s + 2ΔE_p), the reverse −2sΔE_p, so the capacitive Δi
  = 2fsC_dl(ΔE_s + 4ΔE_p), f = 1/(2t_p). The faradaic datum does not see C_dl there.
- (c) the SWV quasi-reversible maximum of a Langmuir layer: Δi_p/f against log f peaks at
  f_max = k_s/κ_max. Lovrić 2010 (in Scholz (ed.), Electroanalytical Methods, 2nd ed.,
  ch. II.3, Table II.3.3, printed p. 132, PDF p. 12; k_s = κ_max·f_max on p. 133) gives
  κ_max = 0.88 at α = 0.5, nE_sw = 50 mV. The exact model (`note_l` of test_pulse_techniques,
  no solver) is held to under the same reading; it peaks at 0.8408 with the current sampled
  at the pulse's end and 5 mV steps (0.8579 averaged over the last t_p/25, the 0.8581 of
  test_pulse_techniques' pt14 tests): the table's 0.88 carries the book's step scheme.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from test_pulse_techniques import EL, FAST, NATIVE, dpv, note_l, npv, swv

from echemlab import api, engine, pulse, series, solution, surface
from echemlab.params import Electrode
from echemlab.surface import SurfaceCouple, SurfaceModel

F = solution.FARADAY
f = solution.F_RT
AREA = 1e-6  # m², EL's area
D_SI = FAST.D_ox_cm2_s * 1e-4


def sim(m, e, w, Cdl_F: float = 0.0):
    """engine.run on the native core."""
    return engine.run(m, e, w, numerics=NATIVE, Cdl_F=Cdl_F)


def layer_sim(m, e, w):
    """surface.simulate on the electrode's area."""
    return surface.simulate(m, engine.electrode_area_m2(e), w)


# ---------------------------------------------------------------- keys
def test_pulse_keys_are_offered_by_technique_and_gated():
    """DPV: pulse, t_p, step; SWV: f, amplitude, t_p, step; then the model's keys (R_u
    included). No ramp keys on a pulse, no pulse keys on a ramp, nothing on NPV."""
    dk = series.variable_keys(FAST, "DPV")
    sk = series.variable_keys(FAST, "SWV")
    assert dk[:3] == [series.PULSE_V, series.T_PULSE, series.STEP_V]
    assert sk[:4] == [series.FREQUENCY, series.AMPLITUDE, series.T_PULSE, series.STEP_V]
    for keys in (dk, sk):
        assert series.SCAN_RATE not in keys and series.SWITCH not in keys
        assert "P.c_ox_mM" in keys and "P.Ru_ohm" in keys
    assert series.AMPLITUDE not in dk and series.PULSE_V not in sk
    assert series.FREQUENCY not in series.variable_keys(FAST, "CV")
    assert series.variable_keys(FAST, "NPV") == []
    with pytest.raises(ValueError, match="cannot be varied"):
        series.run(FAST, EL, swv(), series.PULSE_V, [-0.01, -0.02], sim)
    with pytest.raises(ValueError, match="NPV"):
        series.run(FAST, EL, npv(), "P.c_ox_mM", [0.5, 1.0], sim)
    for k in (series.AMPLITUDE, series.T_PULSE, series.FREQUENCY, series.STEP_V):
        assert series.must_be_positive(k)
    assert not series.must_be_positive(series.PULSE_V)  # signed: with the scan


def test_pulse_keys_get_and_apply_round_trip():
    """get/apply on the pulse block; the frequency is 1/(2t_p) both ways; a pulse key on a
    ramp, or f ≤ 0, is refused."""
    w = swv(tp=0.02, amp=0.025, step=0.01)
    assert series.get(FAST, w, series.FREQUENCY) == pytest.approx(25.0)
    _, w2 = series.apply(FAST, w, series.FREQUENCY, 50.0)
    assert w2.pulse.t_pulse_s == pytest.approx(0.01)
    assert series.get(FAST, w2, series.FREQUENCY) == pytest.approx(50.0)
    _, w3 = series.apply(FAST, w, series.AMPLITUDE, 0.05)
    assert w3.pulse.amplitude_V == 0.05 and w3.pulse.t_pulse_s == 0.02
    _, w4 = series.apply(FAST, dpv(), series.PULSE_V, -0.02)
    assert series.get(FAST, w4, series.PULSE_V) == -0.02
    _, w5 = series.apply(FAST, w, series.STEP_V, 0.005)
    assert w5.pulse.step_V == 0.005
    with pytest.raises(ValueError, match="frequency"):
        series.apply(FAST, w, series.FREQUENCY, 0.0)
    from echemlab.params import Waveform

    with pytest.raises(ValueError, match="pulse parameter"):
        series.apply(FAST, Waveform(), series.AMPLITUDE, 0.05)


def test_a_row_the_pulse_refuses_is_an_error_row():
    """A DPV pulse against the scan (no pulse_against_scan) or an averaging window longer
    than the new pulse: that row's status says why, the series goes on."""
    r = series.run(FAST, EL, dpv(step=0.02), series.PULSE_V, [-0.05, 0.05], sim)
    assert r.table["status"].iloc[0].startswith("ok")
    assert "against the scan" in r.table["status"].iloc[1]
    w = swv(step=0.02, tp=0.02, sampling="averaged", window_s=0.02)
    r = series.run(FAST, EL, w, series.FREQUENCY, [25.0, 50.0], sim)
    assert r.table["status"].iloc[0].startswith("ok")
    assert "averaging window" in r.table["status"].iloc[1]
    assert list(r.curves) == [25.0]


# ---------------------------------------------------------------- (b) calibration
@pytest.mark.slow
def test_dpv_calibration_line_against_eq_8_4_9():
    """(b) DPV in c_Ox: i_p linear in c through zero (r² = 1 to 1e-12, intercept 1e-9 of the
    largest), slope nFA√(D/πt_p)·(1 − σ)/(1 + σ) per mol m⁻³ to 2e-3 (eq. 8.4.9 is the
    effective-bulk approximation: 5e-4 at t_p/period 0.01, as in test_pulse_techniques' pt5 test).
    Measured 0.99919."""
    w = dpv(step=0.002, dE=-0.05, tp=0.02, tb=1.98)
    r = series.run(FAST, EL, w, "P.c_ox_mM", [0.1, 0.5, 1.0, 2.0], sim)
    assert r.baseline == "two_sided" and list(r.table.columns) == [*series.PULSE_COLUMNS,
                                                                    "status"]  # fmt: skip
    assert (r.table["status"] == "ok").all(), r.table["status"].tolist()
    lf = series.line_fit(r.table["value"], r.table["ip_A"])
    assert lf.r2 > 1 - 1e-12
    assert abs(lf.intercept) < 1e-9 * r.table["ip_A"].abs().max()
    s = math.exp(f * -0.05 / 2)
    ref = F * AREA * math.sqrt(D_SI / (math.pi * 0.02)) * (1 - s) / (1 + s)
    assert abs(-lf.slope / ref - 1) < 2e-3, -lf.slope / ref


@pytest.mark.slow
def test_swv_calibration_line_on_a_mechanism_against_table_8_5_1():
    """(b) SWV in c.<species> of a MechanismSpec: linear through zero, slope
    nFA√(D/πt_p)·0.9186 per mol m⁻³ (Table 8.5.1, 50/5 mV) to 3e-3 (measured 0.99874: the
    reader's vertex against the table's three-point rule and the treads' offset to E_1/2).
    The intercept is the core's tolerance on a mechanism (measured 3e-8 of the peak)."""
    spec = engine.as_spec(FAST)
    key = f"c.{spec.species[0].name}"
    assert key in series.variable_keys(spec, "SWV")
    w = swv(amp=0.05, step=0.005, tp=0.01)
    r = series.run(spec, EL, w, key, [0.2, 1.0, 3.0], sim)
    assert (r.table["status"] == "ok").all(), r.table["status"].tolist()
    lf = series.line_fit(r.table["value"], r.table["ip_A"])
    assert lf.r2 > 1 - 1e-12
    assert abs(lf.intercept) < 1e-6 * r.table["ip_A"].abs().max()
    ref = F * AREA * math.sqrt(D_SI / (math.pi * 0.01)) * 0.9186
    assert abs(-lf.slope / ref - 1) < 3e-3, -lf.slope / ref


# ---------------------------------------------------------------- (a) background
@pytest.mark.slow
def test_swv_capacitive_background_is_the_jump_charge():
    """(a) R_u = 0, the datum averaged over the whole half-period: background_A is
    2fsC_dl(ΔE_s + 4ΔE_p) to 1e-9, the faradaic peak is the C_dl-free run's to 1e-9, and the
    total's peak too (the baseline takes the flat background away) to 1e-6; the ratio is
    |ip_faradaic|/|background|."""
    C, tp, step, amps = 2e-5, 0.01, 0.01, [0.01, 0.025, 0.05]
    w = swv(E_start=0.25, E_end=-0.25, amp=0.025, step=step, tp=tp, sampling="averaged",
            window_s=tp)  # fmt: skip
    with_c = series.run(FAST, EL, w, series.AMPLITUDE, amps, lambda m, e, x: sim(m, e, x, C))
    bare = series.run(FAST, EL, w, series.AMPLITUDE, amps, sim)
    t, ref = with_c.table, bare.table
    assert (t["status"] == "ok").all(), t["status"].tolist()
    bg = 2 * (1 / (2 * tp)) * -1 * C * (step + 4 * np.array(amps))  # s = −1: scan goes down
    assert np.allclose(t["background_A"], bg, rtol=1e-9, atol=0)
    assert np.allclose(t["ip_faradaic_A"], ref["ip_A"], rtol=1e-9, atol=0)
    assert np.allclose(t["ip_A"], t["ip_faradaic_A"], rtol=1e-6, atol=0)
    assert np.allclose(t["signal_to_background"], np.abs(t["ip_faradaic_A"] / bg), rtol=1e-12)
    # no C_dl: no capacitive datum, so no ratio
    assert (ref["background_A"] == 0.0).all() and ref["signal_to_background"].isna().all()
    assert (ref["ip_faradaic_A"] == ref["ip_A"]).all()


@pytest.mark.slow
def test_swv_frequency_series_behind_ru_trades_signal_for_background():
    """(a) Sampled at the pulse's end behind R_u (τ = R_uC_dl = 4 ms): the capacitive datum
    decays as e^(−t_p/τ), the faradaic peak grows as √f, so the background rises faster than
    the signal and the signal over the background falls with f."""
    C, model = 2e-5, replace(FAST, Ru_ohm=200.0)
    r = series.run(model, EL, swv(amp=0.025, step=0.01), series.FREQUENCY, [10.0, 25.0, 50.0],
                   lambda m, e, x: sim(m, e, x, C))  # fmt: skip
    t = r.table
    assert (t["status"] == "ok").all(), t["status"].tolist()
    bg, sb = t["background_A"].abs().to_numpy(), t["signal_to_background"].to_numpy()
    assert np.all(np.diff(bg) > 0) and np.all(np.diff(sb) < 0)
    assert np.all(np.diff(t["ip_faradaic_A"].abs().to_numpy()) > 0)


# ---------------------------------------------------------------- CSWV, stacked
def test_cyclic_swv_series_reads_out_and_back():
    """A CSWV row carries the return sweep's peak (opposite sign, the faradaic one and its
    background too); a stacked residual reads the same peak as the net one."""
    w = swv(amp=0.025, step=0.01, cyclic=True)
    r = series.run(FAST, EL, w, "P.c_ox_mM", [0.5, 1.0], sim)
    t = r.table
    assert (t["status"] == "ok").all(), t["status"].tolist()
    assert (t["ip_A"] < 0).all() and (t["ip_return_A"] > 0).all()
    assert np.allclose(t["ip_faradaic_return_A"], t["ip_return_A"], rtol=1e-12)
    assert (t["background_return_A"] == 0).all()
    stacked = series.run(FAST, EL, replace(w, pulse=replace(w.pulse, residual="stacked")),
                         "P.c_ox_mM", [0.5, 1.0], sim)  # fmt: skip
    assert np.allclose(stacked.table["ip_A"], t["ip_A"], rtol=1e-9)
    assert np.allclose(stacked.table["ip_return_A"], t["ip_return_A"], rtol=1e-9)


# ---------------------------------------------------------------- manifest, API
def test_series_record_carries_every_rows_peak_reading():
    """The manifest's series block has a pulse_peaks block: how they were read, and every
    PULSE_COLUMNS column per row (NaN as None), not the CV's Nicholson note."""
    w = dpv(step=0.01)
    r = series.run(FAST, EL, w, series.PULSE_V, [-0.025, -0.05], sim)
    rec = series.record(FAST, EL, w, r, "ΔE")
    assert "peaks" not in rec and rec["values"] == [-0.025, -0.05]
    block = rec["pulse_peaks"]
    assert "two_sided" in block["reading"]
    for c in series.PULSE_COLUMNS[1:]:
        assert len(block[c]) == 2, c
    assert block["ip_A"] == pytest.approx(r.table["ip_A"].tolist())
    assert block["Ep_return_V"] == [None, None]  # a DPV has no return sweep


@pytest.mark.slow
def test_api_run_series_reads_a_swv_with_cdl():
    """api.run_series: an SWV series with Cdl_uF, the manifest's capacitance and
    pulse_peaks blocks."""
    w = swv(E_start=0.2, E_end=-0.2, amp=0.025, step=0.02, tp=0.01, sampling="averaged",
            window_s=0.01)  # fmt: skip
    res = api.run_series(FAST, w, EL, series.AMPLITUDE, [0.025, 0.05], Cdl_uF=20.0)
    t = res.table
    assert (t["status"] == "ok").all(), t["status"].tolist()
    bg = -2 * 50.0 * 2e-5 * (0.02 + 4 * t["value"].to_numpy())
    assert np.allclose(t["background_A"], bg, rtol=1e-9)
    man = res.manifest
    assert man["capacitance"]["kind"] == "cdl"
    assert man["series"]["pulse_peaks"]["background_A"] == pytest.approx(bg.tolist())


def test_api_run_series_refuses_cdl_off_pulses():
    """A C_dl on a CV series is refused (its peaks are read from zero current), before
    anything runs; a negative one too."""
    from echemlab.params import Waveform

    with pytest.raises(api.InputError, match="DPV or SWV"):
        api.run_series(FAST, Waveform(), EL, series.SCAN_RATE, [0.1, 1.0], Cdl_uF=20.0)
    with pytest.raises(api.InputError, match="Cdl_uF"):
        api.run_series(FAST, swv(), EL, series.AMPLITUDE, [0.01, 0.02], Cdl_uF=-1.0)


# ---------------------------------------------------------------- (c) maximum
def test_qr_maximum_and_lovric_table():
    """qr_maximum: the parabola's top in log f, None at an end of the range; kappa_max on
    Table II.3.3's nodes only."""
    fs = np.array([10.0, 20.0, 40.0, 80.0, 160.0])
    top = 40.0 * 10**0.05
    ip = fs * (1 - (np.log10(fs) - math.log10(top)) ** 2)  # Δi_p/f a parabola in log f
    out = series.qr_maximum(fs, ip)
    assert out["f_max_Hz"] == pytest.approx(top, rel=1e-9)
    assert out["ip_over_f_max"] == pytest.approx(1.0, rel=1e-9)
    assert series.qr_maximum(fs, fs * fs) is None  # largest at the top end
    assert series.qr_maximum(fs[:2], ip[:2]) is None
    assert series.kappa_max(0.5, 0.050) == 0.88
    assert series.kappa_max(0.3, 0.025) == 1.26
    assert series.kappa_max(0.55, 0.050) is None and series.kappa_max(0.5, 0.045) is None


KS = 100.0  # s⁻¹
LAYER = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=KS, alpha=0.5),),
                     Gamma_mol_cm2=1e-10)  # fmt: skip
QR_WAVE = swv(E_start=0.4, E_end=-0.4, amp=0.05, step=0.005, tp=0.005)
EXACT_KAPPA_SAMPLED = 0.8408  # `note_l`, read by pulse_peaks, continuous maximum (module doc)


def _exact_ip(freq: float) -> float:
    """The exact layer's (`note_l`) Δi_p at frequency f, read as the series reads it."""
    _, w = series.apply(LAYER, QR_WAVE, series.FREQUENCY, freq)
    prog, rows, x = pulse.compile_pulse(w)
    return series.pulse_peak_row(x, note_l(prog, rows, KS), w)["ip_A"]


def test_exact_layer_maximum_is_the_reference():
    """No solver: the exact layer under the series' reading peaks at κ = 0.8408 (a bounded
    search in κ), 4.5 % below Lovrić's 0.88 (the book's scheme, see test_pulse_techniques' pt14
    tests)."""
    from scipy.optimize import minimize_scalar

    best = minimize_scalar(lambda k: -abs(_exact_ip(KS / k)) * k / KS, bounds=(0.5, 1.5),
                           method="bounded", options={"xatol": 1e-5})  # fmt: skip
    assert abs(best.x - EXACT_KAPPA_SAMPLED) < 2e-4, best.x
    assert abs(best.x / series.kappa_max(0.5, 0.05) - 1) < 0.05


@pytest.mark.slow
def test_swv_quasireversible_maximum_of_a_layer():
    """(c) A frequency series on a Langmuir layer (k_s = 100 s⁻¹, α = 0.5, nE_sw = 50 mV,
    5 mV steps, sampled): Δi_p/f against log f peaks at f_max; κ = k_s/f_max matches the
    exact layer read the same way on the same frequencies to 1e-3, and Lovrić's κ_max
    (0.88) to 5 % (module docstring: sampling and the book's scheme)."""
    freqs = KS / (EXACT_KAPPA_SAMPLED * 10.0 ** (0.04 * np.arange(-3, 4)))
    r = series.run(LAYER, EL, QR_WAVE, series.FREQUENCY, freqs, layer_sim)
    assert (r.table["status"].str.startswith("ok")).all(), r.table["status"].tolist()
    top = series.qr_maximum(r.table["value"], r.table["ip_A"])
    exact = series.qr_maximum(freqs, [_exact_ip(q) for q in freqs])
    kappa, kappa_exact = KS / top["f_max_Hz"], KS / exact["f_max_Hz"]
    assert abs(kappa / kappa_exact - 1) < 1e-3, (kappa, kappa_exact)
    assert abs(kappa_exact / EXACT_KAPPA_SAMPLED - 1) < 5e-3, kappa_exact
    assert abs(kappa / series.kappa_max(0.5, 0.05) - 1) < 0.05, kappa
    # the API reads the same series
    res = api.run_series(LAYER, QR_WAVE, Electrode(area_mm2=1.0), series.FREQUENCY, freqs[2:5])
    assert np.allclose(res.table["ip_A"], r.table["ip_A"].iloc[2:5], rtol=1e-9)


# ---------------------------------------------------------------- the app
@pytest.mark.slow
def test_the_series_tab_runs_a_dpv_calibration_series():
    """The Series tab offers a DPV's pulse keys and c_Ox; a c_Ox series shows the pulse
    peak table and the |i_p| plot with its line; the NPV note is gone for DPV."""
    from test_pulse_app import _sol_app

    from app_parts.series_tab import NPV_SERIES, PULSE_CAPTION

    at = _sol_app("DPV")
    assert NPV_SERIES not in [i.value for i in at.info]
    options = at.selectbox(key="series_key").options
    assert any("DPV pulse height" in o for o in options)
    assert not any("Scan rate" in o for o in options)
    at.selectbox(key="series_key").set_value("P.c_ox_mM").run()
    at.radio(key="series_mode").set_value("List").run()
    at.text_input(key="sw_list_P.c_ox_mM").set_value("0.5, 1, 2").run()
    at.button(key="series_run").click().run()
    assert not at.exception, at.exception
    tables = [d.value for d in at.dataframe if "ip_faradaic_A" in d.value.columns]
    assert len(tables) == 1 and len(tables[0]) == 3
    assert (tables[0]["status"] == "ok").all()
    assert any(c.value == PULSE_CAPTION for c in at.caption)
    assert any(c.value.startswith("First sweep's peaks, least-squares line") for c in at.caption)


@pytest.mark.slow
def test_the_series_tab_reads_a_layers_quasireversible_maximum():
    """A layer's SWV frequency series (k_s 10 s⁻¹, nE_sw 25 mV): the Δi_p/f-vs-log-f plot is
    the first one offered, its caption gives f_max and k_s = κ_max·f_max (κ_max 1.19); an
    NPV keeps its note."""
    from test_app import surface_app

    from app_parts.series_tab import NPV_SERIES, QR_PLOT

    at = surface_app()
    at.sidebar.radio(key="s_kinetics").set_value("butler_volmer").run()  # Nernstian: Δi = 0
    at.sidebar.selectbox(key="s_technique").set_value("NPV").run()
    assert NPV_SERIES in [i.value for i in at.info]
    at.sidebar.selectbox(key="s_technique").set_value("SWV").run()
    at.selectbox(key="series_key").set_value(series.FREQUENCY).run()
    at.radio(key="series_mode").set_value("List").run()
    at.text_input(key=f"sw_list_{series.FREQUENCY}").set_value("3, 5, 8.4, 14, 24").run()
    at.button(key="series_run").click().run()
    assert not at.exception, at.exception
    assert at.selectbox(key=f"series_plot_pulse_{series.FREQUENCY}").value == QR_PLOT
    text = [c.value for c in at.caption if c.value.startswith("Quasi-reversible maximum")]
    assert len(text) == 1 and "κ_max = 1.19" in text[0], text
    ks = float(text[0].split("k_s = κ_max·f_max = ")[1].split(" s⁻¹")[0])
    assert 8.0 < ks < 12.0, ks  # the model's 10 s⁻¹, within the table's scheme


# ---------------------------------------------------------------- Regressions
def test_ks_from_the_maximum_only_where_lovrics_table_applies():
    """qr_caption gave k_s = κ_max·f_max for a Marcus couple, a layer behind
    R_u, a film or a dispersed or interacting layer, which Lovrić's table does not describe.
    Now f_max is still given, k_s only for one finite Butler–Volmer Langmuir couple; its
    accuracy note names the settings measured."""
    import pandas as pd

    from app_parts.series_tab import qr_caption, qr_ks_applies

    plain = LAYER
    assert qr_ks_applies(plain)
    marcus = replace(plain, couples=(SurfaceCouple(E0=0.0, ks_s=KS, lambda_eV=1.0),))
    refused = [
        marcus,
        replace(plain, Ru_ohm=50.0),
        replace(plain, couples=(SurfaceCouple(E0=0.0),)),  # Nernstian: no finite k_s
        replace(plain, sigma_E0_V=0.02),
        replace(plain, couples=(*plain.couples, SurfaceCouple(E0=0.3, ks_s=KS))),
    ]
    for m in refused:
        assert not qr_ks_applies(m), m
    fs = np.array([60.0, 90.0, 120.0, 160.0, 240.0])
    ip = fs * (1 - (np.log10(fs) - math.log10(120.0)) ** 2)
    result = series.SeriesResult(key=series.FREQUENCY, technique="SWV",
                                 table=pd.DataFrame({"value": fs, "ip_A": ip}))  # fmt: skip
    text = qr_caption(plain, QR_WAVE, result)
    assert "k_s = κ_max·f_max = 105.6 s⁻¹" in text and "other settings have no" in text
    text = qr_caption(marcus, QR_WAVE, result)
    assert "f_max = 120 Hz" in text and "κ_max·f_max =" not in text
    assert "Marcus kinetics or R_u" in text


# ---------------------------------------------------------------- κ_max and the scan direction
OX_WAVE = swv(E_start=-0.4, E_end=0.4, amp=0.05, step=0.005, tp=0.005)  # QR_WAVE reversed


def test_kappa_max_reads_the_row_one_minus_alpha_on_an_oxidation():
    """Lovrić's Table II.3.3 is for the reduction of an oxidised
    layer (eqs. II.3.64–II.3.65, α cathodic, II.3.45); an oxidation at α is that reduction at
    1 − α, so an oxidative scan reads the row 1 − α. The reductive default and α 0.5 are
    unchanged."""
    assert series.kappa_max(0.3, 0.050, +1.0) == LOVRIC_ROW_07_50MV == 0.94
    assert series.kappa_max(0.3, 0.050, -1.0) == series.kappa_max(0.3, 0.050) == 0.97
    assert series.kappa_max(0.1, 0.015, +1.0) == 1.25 and series.kappa_max(0.9, 0.015, 1) == 1.43
    for mv in series.LOVRIC_NESW_MV:
        k = series.kappa_max(0.5, mv / 1e3)
        assert series.kappa_max(0.5, mv / 1e3, +1.0) == k == series.kappa_max(0.5, mv / 1e3, -1)
    for a in series.LOVRIC_KAPPA_MAX:
        assert series.kappa_max(a, 0.025, +1.0) == series.kappa_max(round(1 - a, 6), 0.025)
    assert series.kappa_max(0.55, 0.050, +1.0) is None


LOVRIC_ROW_07_50MV = 0.94  # Table II.3.3, α 0.7, nE_sw 50 mV (printed p. 132)


def test_qr_caption_reads_the_row_of_the_scan_direction():
    """The caption's κ_max on an oxidative scan at α 0.3 is row 0.7's 0.94 (it read 0.97,
    row 0.3, before), and it names the row and why; reductive α 0.3 and α 0.5 either way
    give the numbers they gave."""
    import pandas as pd

    from app_parts.series_tab import qr_caption

    fs = np.array([60.0, 90.0, 120.0, 160.0, 240.0])
    ip = fs * (1 - (np.log10(fs) - math.log10(120.0)) ** 2)
    result = series.SeriesResult(key=series.FREQUENCY, technique="SWV",
                                 table=pd.DataFrame({"value": fs, "ip_A": ip}))  # fmt: skip
    a03 = replace(LAYER, couples=(SurfaceCouple(E0=0.0, ks_s=KS, alpha=0.3),))
    text = qr_caption(a03, OX_WAVE, result)
    assert "κ_max = 0.94 (row α 0.7, oxidative scan" in text, text
    assert "an oxidation at α 0.3 is a reduction at 1 − α" in text
    assert "k_s = κ_max·f_max = 112.8 s⁻¹" in text and "0.97" not in text
    text = qr_caption(a03, QR_WAVE, result)
    assert "κ_max = 0.97 (row α 0.3, reductive scan, as in the table" in text, text
    assert "k_s = κ_max·f_max = 116.4 s⁻¹" in text
    for wave in (QR_WAVE, OX_WAVE):
        text = qr_caption(LAYER, wave, result)
        assert "κ_max = 0.88 (row α 0.5," in text and "κ_max·f_max = 105.6 s⁻¹" in text
        assert "At E_start" not in text  # 0.4 V from E⁰′: the layer starts converted < 1e-6


def test_qr_caption_notes_a_layer_that_starts_partly_converted():
    """The layer starts at equilibrium at E_start; within ~0.12 V of E⁰′ (n = 1) more than
    1 % of it is already in the scan's product form, which Lovrić's table does not assume."""
    import pandas as pd

    from app_parts.series_tab import qr_caption

    fs = np.array([60.0, 90.0, 120.0, 160.0, 240.0])
    ip = fs * (1 - (np.log10(fs) - math.log10(120.0)) ** 2)
    result = series.SeriesResult(key=series.FREQUENCY, technique="SWV",
                                 table=pd.DataFrame({"value": fs, "ip_A": ip}))  # fmt: skip
    near = replace(QR_WAVE, E_start=0.05)
    done = 1 / (1 + math.exp(F * 0.05 / (8.314462618 * 298.15)))  # Nernst, 12.5 %
    text = qr_caption(LAYER, near, result)
    assert f"already {100 * done:.3g} % reduced" in text, text
    text = qr_caption(LAYER, replace(OX_WAVE, E_start=-0.05), result)
    assert f"already {100 * done:.3g} % oxidised" in text, text
    assert "At E_start" not in qr_caption(LAYER, replace(QR_WAVE, E_start=0.15), result)


@pytest.mark.slow
def test_an_oxidation_at_alpha_is_a_reduction_at_one_minus_alpha():
    """The mirror the κ_max row rests on, in echem-lab's own solver: an oxidative SWV of a
    reduced layer at α 0.3 and a reductive SWV of an oxidised layer at α 0.7 give the same
    |Δi| (measured 1.3e-9 apart, relative), and α 0.3 reductive differs by ~1 %."""
    from echemlab import pulse_peaks

    def peak(alpha, wave):
        """Largest |Δi| of one SWV at 100 Hz on the layer at α."""
        m = replace(LAYER, couples=(SurfaceCouple(E0=0.0, ks_s=KS, alpha=alpha),))
        _, w = series.apply(m, wave, series.FREQUENCY, 100.0)
        r = layer_sim(m, EL, w)
        _, d = pulse_peaks.datum_of(r.potential, r.current, w)
        return float(np.max(np.abs(d)))

    ox03, red07, red03 = peak(0.3, OX_WAVE), peak(0.7, QR_WAVE), peak(0.3, QR_WAVE)
    assert abs(ox03 / red07 - 1) < 1e-7, (ox03, red07)
    assert abs(red03 / red07 - 1) > 5e-3, (red03, red07)
