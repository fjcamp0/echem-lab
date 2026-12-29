"""The pulse peak reader (pulse_peaks.py) for DPV and SWV.

Oracles (closed forms, read on the rendered pages):

- DPV W½ → 3.52 RT/nF, printed "90.4, 45.2, and 30.1 mV" for n = 1, 2, 3 at 25 °C
  (Bard, Faulkner & White 2022, eq. 8.4.10, PDF p. 430, printed p. 374); the exact limit of
  eq. 8.4.7's bracket is 2 ln(3 + 2√2)·RT/nF = 90.58/n mV.
- DPV E_max = E_1/2 − ΔE/2 on the base potential (eq. 8.4.8, PDF p. 429, printed p. 373):
  E_p is linear in the pulse with slope −½.
- SWV reversible net W½ = 125 mV at nΔE_p = 50 mV, nΔE_s = 10 mV (Lovrić 2010, in Scholz
  (ed.), Electroanalytical Methods, 2nd ed., ch. II.3, printed p. 130; the simple
  reaction II.3.1, citing Lovrić and Branica 1987, ref. [88]; the 100 mV in the same
  sentence is the mixed reaction II.3.5), and the net peak at E_1/2 (Bard §8.5.2, PDF
  p. 436, printed p. 380).

Simulated runs use a fast Butler–Volmer couple (k⁰ = 1e3 cm/s, as in
test_pulse_techniques); "measured-style" inputs are the exact reversible datum of
test_pulse_techniques.note_s (no solver) with a linear background and seeded noise added.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from test_pulse_techniques import EL, FAST, NATIVE, dpv, note_s, swv

from echemlab import api, engine, pulse, pulse_peaks, series
from echemlab.params import Chemistry
from echemlab.peaks import BaselineSpec

F_RT = pulse_peaks.f_of()


def _dpv_run(n: int, dE: float, **kw):
    """A simulated DPV of the fast couple with n electrons; returns (wave, rows)."""
    chem = replace(FAST, n=n)
    span = 0.25 if n == 1 else 0.15  # the baseline windows clear the peak's tails by ~6 RT/nF
    wave = dpv(E_start=span, E_end=-span, dE=dE, step=0.002, tp=0.01, tb=0.49, **kw)
    return wave, pulse_peaks.measure_run(engine.run(chem, EL, wave, numerics=NATIVE), wave)


def _note_s_datum(wave, chem=FAST):
    """(x, datum) of the exact reversible pulse voltammogram (note_s, no solver)."""
    prog, rows, x = pulse.compile_pulse(wave)
    return x, note_s(prog, rows, chem)


# ------------------------------------------------------------------ closed forms
def test_dpv_width_closed_form_limit_and_growth():
    """dpv_width: ΔE → 0 gives 2 ln(3 + 2√2)·RT/nF (Bard prints 3.52, 90.4/n mV); it
    agrees with a brute-force half-height of eq. 8.4.7's bracket and grows with |ΔE|."""
    assert abs(pulse_peaks.DPV_WIDTH_LIMIT - 3.52) < 0.01
    for n, printed in ((1, 90.4e-3), (2, 45.2e-3), (3, 30.1e-3)):
        w = pulse_peaks.dpv_width(-1e-6, n)
        assert abs(w - pulse_peaks.DPV_WIDTH_LIMIT / (n * F_RT)) < 1e-8
        assert abs(w - printed) < 0.2e-3  # the printed values are 3.52 RT/nF, rounded
    for dE in (-0.01, -0.05, 0.1):
        nf, s = F_RT, math.exp(F_RT * dE / 2)
        E = np.linspace(-0.4, 0.4, 400001)
        P = np.exp(nf * E)
        b = P * (1 - s * s) / ((s + P) * (1 + P * s))
        b = b / b[np.argmax(np.abs(b))]
        over = E[b >= 0.5]
        assert abs((over[-1] - over[0]) - pulse_peaks.dpv_width(dE)) < 5e-6
    widths = [pulse_peaks.dpv_width(-d) for d in (0.002, 0.025, 0.05, 0.1)]
    assert np.all(np.diff(widths) > 0)


def test_swv_width_closed_form_against_lovric_and_n_scaling():
    """swv_width (Bard eq. 8.5.3, Q_0 = 1): 125 mV at nΔE_p = 50, nΔE_s = 10 mV (Lovrić
    2010, p. 130, to his 1 mV); the reversible response depends on nE only, so n = 2 at
    half the amplitude and step is half the width."""
    w = pulse_peaks.swv_width(0.05, 0.01)
    assert abs(w - 0.125) < 1e-3, w
    assert abs(pulse_peaks.swv_width(0.025, 0.005, n=2) - w / 2) < 1e-6
    assert pulse_peaks.swv_width(0.025, 0.01) < w  # narrower at a smaller amplitude


def test_reference_reports_the_technique_closed_forms():
    """reference(): DPV W½ and −ΔE/2; SWV W½ and 0, each with its source."""
    d = pulse_peaks.reference(dpv(dE=-0.05))
    assert d["W_half_V"] == pulse_peaks.dpv_width(-0.05)
    assert d["Ep_minus_E_half_V"] == 0.025 and "8.4.8" in d["source"]
    s = pulse_peaks.reference(swv(amp=0.05, step=0.01))
    assert abs(s["W_half_V"] - 0.1258) < 2e-4 and -1e-3 < s["Ep_minus_E_half_V"] < 0
    up = pulse_peaks.reference(swv(E_start=-0.3, E_end=0.3, amp=0.05, step=0.01))
    assert up["Ep_minus_E_half_V"] == -s["Ep_minus_E_half_V"]  # past E_1/2 in the scan
    with pytest.raises(ValueError, match="not NPV"):
        pulse_peaks.reference(replace(dpv(), technique="NPV"))


# ------------------------------------------------------------------ simulated oracles
# n = 1 needs the wider scan (250 data, ~5 s under -n 4): slow; n = 2 stays in the quick run
@pytest.mark.parametrize("n", [pytest.param(1, marks=pytest.mark.slow), 2])
def test_reversible_small_pulse_dpv_width_is_90_4_over_n(n):
    """A reversible DPV at ΔE = −2 mV: W½ = 90.4/n mV (Bard eq. 8.4.10) within 0.5/n mV,
    and the effective-bulk closed form at this pulse within 0.3/n mV; E_p = E_1/2 − ΔE/2
    within half a step; the reduction reads a negative peak (IUPAC)."""
    wave, rows = _dpv_run(n, -0.002)
    (row,) = rows
    assert row["status"] == "ok" and row["sweep"] == "out" and row["n_peaks"] == 1
    assert abs(row["W_half_V"] - 0.0904 / n) < 0.5e-3 / n, row["W_half_V"]
    assert abs(row["W_half_V"] - pulse_peaks.dpv_width(-0.002, n)) < 0.3e-3 / n
    assert abs(row["Ep_V"] - 0.001) < 0.001
    assert row["ip_A"] < 0 and row["sign"] == -1 and row["scan"] == -1


def test_ep_is_linear_in_the_pulse_with_slope_minus_half():
    """E_p of reversible DPVs (`note_s`, the simulation's own closed form) at four pulses:
    slope −½ to 1e-3, intercept E_1/2 = 0 to 0.2 mV, r² > 0.99999 (Bard eq. 8.4.8)."""
    pulses = (-0.01, -0.025, -0.05, -0.075)
    eps = []
    for dE in pulses:
        wave = dpv(E_start=0.25, E_end=-0.25, dE=dE, step=0.002, tp=0.01, tb=0.49)
        x, y = _note_s_datum(wave)
        (row,) = pulse_peaks.measure_wave(x, y, wave)
        eps.append(row["Ep_V"])
        assert abs(row["W_half_V"] - pulse_peaks.dpv_width(dE)) < 1e-3
    line = pulse_peaks.ep_pulse_line(pulses, eps)
    assert abs(line["slope"] + 0.5) < 1e-3 and abs(line["intercept_V"]) < 2e-4
    assert line["r2"] > 0.99999 and line["n"] == 4
    with pytest.raises(ValueError, match="two distinct pulses"):
        pulse_peaks.ep_pulse_line([-0.05, -0.05], [0.02, 0.02])


def test_simulated_swv_width_and_position():
    """A reversible SWV at ΔE_p = 50 mV, ΔE_s = 10 mV: W½ against swv_width within 0.5 mV
    and Lovrić's 125 mV within 1.5 mV; E_p at E_1/2 = 0 within 1 mV."""
    wave = swv(E_start=0.4, E_end=-0.4, amp=0.05, step=0.01, tp=0.01)
    (row,) = pulse_peaks.measure_run(engine.run(FAST, EL, wave, numerics=NATIVE), wave)
    assert abs(row["W_half_V"] - pulse_peaks.swv_width(0.05, 0.01)) < 0.5e-3
    assert abs(row["W_half_V"] - 0.125) < 1.5e-3
    assert abs(row["Ep_V"]) < 1e-3 and row["ip_A"] < 0
    ref = pulse_peaks.reference(wave)["Ep_minus_E_half_V"]  # the discrete staircase's shift
    assert abs(row["Ep_V"] - ref) < 0.1e-3, (row["Ep_V"], ref)


def test_cyclic_swv_is_split_into_out_and_return_sweeps():
    """CSWV, stacked residual (i_f, i_r alternating): Δi is rebuilt and split at the turn;
    the return sweep's peak is anodic, at E_1/2, as wide as the outward one."""
    wave = swv(E_start=0.4, E_end=-0.4, amp=0.05, step=0.01, tp=0.01, cyclic=True,
               residual="stacked")  # fmt: skip
    sim = engine.run(FAST, EL, wave, numerics=NATIVE)
    out, back = pulse_peaks.measure_run(sim, wave)
    assert (out["sweep"], back["sweep"]) == ("out", "return")
    assert out["ip_A"] < 0 < back["ip_A"] and back["scan"] == 1 and back["sign"] == 1
    assert abs(back["Ep_V"]) < 1e-3 and abs(back["W_half_V"] - out["W_half_V"]) < 0.5e-3
    x, d = pulse_peaks.datum_of(sim.potential, sim.current, wave)
    # the treads in time order (pulse.arrange's stacked order is tested in
    # test_pulse_techniques); Δi = i_f − i_r of each
    assert np.array_equal(x, pulse.compile_pulse(wave)[2])
    assert np.array_equal(d, sim.current[0::2] - sim.current[1::2])
    sweeps = pulse_peaks.split(x, d, -1.0)
    assert [s.x.size for s in sweeps] == [81, 80] and sweeps[0].x[-1] == -0.4


def test_split_refuses_two_turns_and_a_flat_axis():
    """A pulse scan goes out and at most back."""
    x = np.r_[np.linspace(0, 1, 20), np.linspace(0.95, 0, 20), np.linspace(0.05, 1, 20)]
    with pytest.raises(ValueError, match="more than once"):
        pulse_peaks.split(x, np.zeros_like(x))
    with pytest.raises(ValueError, match="do not move"):
        pulse_peaks.split(np.zeros(5), np.zeros(5))


# ------------------------------------------------------------------ signs
def test_signs_reductive_and_oxidative_scans():
    """The peak sign is the pulse's for DPV: a reductive scan with a cathodic pulse reads a
    negative peak, an oxidative scan (only R in solution) a positive one."""
    red = dpv(E_start=0.25, E_end=-0.25, dE=-0.02, step=0.002, tp=0.01, tb=0.49)
    (r,) = pulse_peaks.measure_wave(*_note_s_datum(red), red)
    assert r["ip_A"] < 0 and abs(r["Ep_V"] - 0.01) < 1e-3
    ox_chem = replace(FAST, c_ox_mM=0.0, c_red_mM=1.0)
    ox = dpv(E_start=-0.25, E_end=0.25, dE=0.02, step=0.004, tp=0.01, tb=0.49)
    sim = engine.run(ox_chem, EL, ox, numerics=NATIVE)
    (o,) = pulse_peaks.measure_run(sim, ox)
    assert o["ip_A"] > 0 and o["scan"] == 1 and abs(o["Ep_V"] + 0.01) < 1e-3


def test_pulse_against_scan_reads_the_pulse_sign():
    """A reductive scan with an anodic pulse (pulse_against_scan) reads a positive peak at
    E_1/2 − ΔE/2 < 0, as wide as the closed form at that pulse."""
    against = dpv(E_start=0.25, E_end=-0.25, dE=0.02, step=0.004, tp=0.01, tb=0.49,
                  pulse_against_scan=True)  # fmt: skip
    assert pulse_peaks.peak_sign(against) == 1.0
    sim = engine.run(FAST, EL, against, numerics=NATIVE)
    (a,) = pulse_peaks.measure_run(sim, against)
    assert a["status"] == "ok" and a["ip_A"] > 0 and a["scan"] == -1 and a["sign"] == 1
    assert abs(a["Ep_V"] + 0.01) < 1e-3
    assert abs(a["W_half_V"] - pulse_peaks.dpv_width(0.02)) < 1e-3
    # a polynomial baseline is told the peak's sign, not the scan's (they differ here)
    spec = BaselineSpec(method="modpoly", poly_order=1)
    (m,) = pulse_peaks.measure_run(sim, against, spec=spec)
    assert m["status"] == "ok" and abs(m["ip_A"] / a["ip_A"] - 1) < 0.02


def test_measured_dpv_with_noise_and_a_linear_background():
    """A measured-style DPV: note_s's datum + a sloping background + seeded white noise
    (1 % of the peak), read from arrays alone with 10 mV smoothing, the pulse given or
    the sign found from the data. Over 60 seeds the reading is unbiased: mean errors
    within 3σ/√60 of zero, with σ measured over 300 seeds (E_p 1.34 mV, i_p
    0.50 %, W½ 0.80 mV); each seed within 4σ. Without a baseline the background stays."""
    wave = dpv(E_start=0.3, E_end=-0.3, dE=-0.05, step=0.002, tp=0.01, tb=0.49)
    x, y = _note_s_datum(wave)
    (clean,) = pulse_peaks.measure_wave(x, y, wave)
    peak = abs(clean["ip_A"])
    sigma = {"Ep": 1.34e-3, "ip": 5.0e-3, "W": 0.80e-3}
    errs = {k: [] for k in sigma}
    for seed in range(60):
        rng = np.random.default_rng(seed)
        meas = y + peak * (0.3 + 0.4 * x) + 0.01 * peak * rng.standard_normal(x.size)
        kw = {"pulse_V": -0.05} if seed % 2 else {}
        (row,) = pulse_peaks.measure(x, meas, "DPV", smooth_V=0.01, **kw)
        assert row["status"] == "ok" and row["sign"] == -1
        errs["Ep"].append(row["Ep_V"] - clean["Ep_V"])
        errs["ip"].append(row["ip_A"] / clean["ip_A"] - 1)
        errs["W"].append(row["W_half_V"] - clean["W_half_V"])
    for k, s in sigma.items():
        e = np.asarray(errs[k])
        assert abs(e.mean()) < 3 * s / math.sqrt(e.size), (k, e.mean())
        assert np.abs(e).max() < 4 * s, (k, np.abs(e).max())
    (none,) = pulse_peaks.measure(x, meas, "DPV", pulse_V=-0.05, spec=BaselineSpec("none"))
    assert abs(none["ip_A"] / clean["ip_A"] - 1) > 0.1  # the background is not removed


def test_measured_swv_reads_with_the_scan_sign_and_nan_on_cut_peaks():
    """SWV from arrays: the scan direction gives the sign; a window cut before half height
    gives no W½ and says so; NaN points are dropped; NPV and a bad sign are refused."""
    wave = swv(E_start=0.4, E_end=-0.4, amp=0.05, step=0.01, tp=0.01)
    x, y = _note_s_datum(wave)
    (row,) = pulse_peaks.measure(x, y, "SWV")
    assert row["sign"] == -1 and abs(row["W_half_V"] - pulse_peaks.swv_width(0.05, 0.01)) < 1e-3
    y2 = y.copy()
    y2[5] = np.nan
    assert pulse_peaks.measure(x, y2, "SWV")[0]["status"] == "ok"
    cut = x >= -0.04  # the peak's cathodic half is gone
    (c,) = pulse_peaks.measure(x[cut], y[cut], "SWV", spec=BaselineSpec("none"))
    assert math.isnan(c["W_half_V"]) and "half height" in c["warning"]
    with pytest.raises(ValueError, match="not NPV"):
        pulse_peaks.measure(x, y, "NPV")
    with pytest.raises(ValueError, match="sign is"):
        pulse_peaks.measure(x, y, "SWV", sign=0.5)
    flat = pulse_peaks.measure(x, np.zeros_like(x), "SWV")[0]
    assert flat["status"] == "no peak"


def test_a_sweep_without_a_baseline_says_so_and_the_other_is_read():
    """A baseline that cannot be drawn on one sweep (a window with too few data) is that
    sweep's status, not an exception: the other sweep of a CSWV is still read."""
    wave = swv(E_start=0.4, E_end=-0.4, amp=0.05, step=0.01, tp=0.01, cyclic=True)
    x, y = _note_s_datum(wave)
    spec = BaselineSpec(method="linear", window_r=(0.5, 0.6))  # beyond the return sweep
    out, back = pulse_peaks.measure_wave(x, y, wave, spec=spec)
    assert out["status"] == "ok" and back["status"].startswith("no baseline: fewer than 3")


def test_baseline_window_on_the_peak_is_flagged():
    """A baseline window placed on the peak is flagged, as peaks.py does for a CV."""
    wave = dpv(E_start=0.25, E_end=-0.25, dE=-0.05, step=0.002, tp=0.01, tb=0.49)
    x, y = _note_s_datum(wave)
    spec = BaselineSpec(method="linear", window_f=(0.0, 0.05))
    (row,) = pulse_peaks.measure_wave(x, y, wave, spec=spec)
    assert "baseline window" in row.get("warning", "")


# ------------------------------------------------------------------ surfaces
def test_series_peaks_reads_pulse_peak_columns():
    """series.peaks on a DPV or cyclic SWV run gives PULSE_PEAK_COLUMNS (it used to refuse
    pulses); NPV is still refused."""
    wave = dpv(E_start=0.25, E_end=-0.25, dE=-0.02, step=0.005, tp=0.01, tb=0.49)
    sim = engine.run(FAST, EL, wave, numerics=NATIVE)
    row = series.peaks(sim.time, sim.potential, sim.current, wave, "nicholson")
    assert set(row) == set(series.PULSE_PEAK_COLUMNS[1:]) | {"status"}
    assert row["status"] == "ok" and row["ip_A"] < 0 and math.isnan(row["Ep_return_V"])
    cyc = swv(E_start=0.3, E_end=-0.3, amp=0.025, step=0.01, tp=0.01, cyclic=True)
    sim = engine.run(FAST, EL, cyc, numerics=NATIVE)
    row = series.peaks(sim.time, sim.potential, sim.current, cyc, "zero")
    assert row["ip_A"] < 0 < row["ip_return_A"] and abs(row["Ep_return_V"]) < 2e-3
    npv = replace(wave, technique="NPV", pulse=replace(wave.pulse, pulse_V=None, E_base=0.25))
    with pytest.raises(ValueError, match="not NPV"):
        series.peaks(sim.time, sim.potential, sim.current, npv, "zero")


def test_api_simulate_exposes_pulse_peaks():
    """echemlab.api.simulate: a DPV or SWV result carries `pulse_peaks` (one dict per
    sweep); a CV's is None, and so is a pulse run on pinned output times."""
    model = FAST
    wave = dpv(E_start=0.25, E_end=-0.25, dE=-0.02, step=0.005, tp=0.01, tb=0.49)
    res = api.simulate(model, wave, EL)
    (row,) = res.pulse_peaks
    assert row["status"] == "ok" and abs(row["Ep_V"] - 0.01) < 2e-3
    cv = api.simulate(model, api.Waveform("CV", E_start=0.3, E_vertex=-0.3, scan_rate_V_s=0.1),
                      EL)  # fmt: skip
    assert cv.pulse_peaks is None
    pinned = api.simulate(model, wave, EL, times=res.time_s[:5])
    assert pinned.pulse_peaks is None


def test_chemistry_n_reaches_the_reference():
    """reference(wave, n) scales the DPV limit as 1/n (the app shows n = 1)."""
    w = dpv(dE=-1e-6)
    assert abs(pulse_peaks.reference(w, 2)["W_half_V"] * 2
               - pulse_peaks.reference(w, 1)["W_half_V"]) < 1e-9  # fmt: skip
    assert Chemistry().n == 1


@pytest.mark.slow  # importing the app's modules takes ~10 s under -n 4
def test_app_peak_frame_reads_the_plotted_datum():
    """simulate_tab.pulse_peak_frame: one row per sweep of the frame the app plots and
    exports (a cyclic SWV: two), W½ in mV; NPV has no table."""
    from app_parts.simulate_tab import pulse_frame, pulse_peak_frame, pulse_run_wave

    wave = swv(E_start=0.3, E_end=-0.3, amp=0.025, step=0.01, tp=0.01, cyclic=True)
    sim = engine.run(FAST, EL, pulse_run_wave(wave), numerics=NATIVE)
    t = pulse_peak_frame(pulse_frame(sim, wave), wave)
    assert list(t["sweep"]) == ["out", "return"] and list(t.columns)[:4] == [
        "sweep", "E_p (V)", "i_p (A)", "W½ (mV)"]  # fmt: skip
    assert t["i_p (A)"].iloc[0] < 0 < t["i_p (A)"].iloc[1]
    assert abs(t["W½ (mV)"].iloc[0] - 1e3 * pulse_peaks.swv_width(0.025, 0.01)) < 1.0
    npv = replace(wave, technique="NPV", pulse=replace(wave.pulse, amplitude_V=None,
                                                       cyclic=False, t_base_s=0.5,
                                                       E_base=0.3))  # fmt: skip
    assert pulse_peak_frame(pulse_frame(sim, wave), npv) is None


@pytest.mark.slow
@pytest.mark.parametrize("label, n_rows", [("DPV", 1), ("Cyclic SWV", 2), ("NPV", 0)])
def test_the_app_shows_the_pulse_peak_table(label, n_rows):
    """The Simulate tab of a DPV or cyclic SWV shows the peak table (one row per sweep)
    and its closed-form caption; an NPV shows none."""
    from test_pulse_app import _sol_app

    at = _sol_app(label)
    assert not at.exception and not at.error, [e.value for e in at.error]
    tables = [d.value for d in at.dataframe if "W½ (mV)" in d.value.columns]
    assert len(tables) == (1 if n_rows else 0)
    if n_rows:
        assert len(tables[0]) == n_rows and (tables[0]["status"] == "ok").all()
        assert any("A reversible couple at n = 1" in c.value for c in at.caption)


def test_auto_sign_on_a_short_sweep_and_the_crop():
    """The sign found from the data used a two-window line even with another
    baseline, so a 15-point sweep failed; it now uses the requested baseline or the line
    through the end points. BaselineSpec.crop was ignored; it keeps each sweep's data
    inside the range, so the smaller of two peaks can be read."""
    x = np.linspace(0.3, -0.3, 15)
    y = -np.exp(-(((x - 0.0) / 0.05) ** 2))
    (row,) = pulse_peaks.measure(x, y, "DPV", spec=BaselineSpec("none"))
    assert row["status"] == "ok" and row["sign"] == -1
    (row,) = pulse_peaks.measure(x, y, "DPV", spec=BaselineSpec("modpoly"))
    assert row["sign"] == -1
    x = np.linspace(0.4, -0.4, 161)
    y = -np.exp(-(((x + 0.2) / 0.04) ** 2)) - 2 * np.exp(-(((x - 0.2) / 0.04) ** 2))
    whole = pulse_peaks.measure(x, y, "SWV")[0]
    assert abs(whole["Ep_V"] - 0.2) < 1e-3
    (cut,) = pulse_peaks.measure(x, y, "SWV", spec=BaselineSpec(crop=(-0.35, -0.05)))
    assert abs(cut["Ep_V"] + 0.2) < 1e-3 and abs(cut["ip_A"] + 1) < 0.02


def test_swv_reference_is_cheap_and_bounded():
    """A 0.01 mV SWV step made the reference ~77,000 treads of
    quadratic convolutions under Simulate; it is an FFT convolution now (well under a
    second) and a step past SWV_MAX_TREADS is refused by name, so the app shows the
    table without a reference. W½ is not 1/n at a fixed amplitude and step."""
    import time

    t0 = time.perf_counter()
    w = pulse_peaks.swv_width(0.025, 1e-5)
    assert time.perf_counter() - t0 < 2.0 and abs(w - pulse_peaks.swv_width(0.025, 1e-4)) < 1e-4
    with pytest.raises(ValueError, match="treads at this step"):
        pulse_peaks.swv_width(0.05, 1e-7)
    assert pulse_peaks.swv_width(0.05, 0.01, n=2) > 0.6 * pulse_peaks.swv_width(0.05, 0.01)
