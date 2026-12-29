"""Nicholson's reverse-peak ratio (Anal. Chem. 38 (1966) 1406), peaks per cycle and trends
against pH."""

from __future__ import annotations

import math

import numpy as np
import pytest

from echemlab import engine, peaks
from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import Chemistry, Electrode, Waveform

F, R = peaks.F, peaks.R
NONE = peaks.BaselineSpec("none")
BLANK = "blank subtracted"


# --- Nicholson 1966 ------------------------------------------------------------------------


def _cv(chem: Chemistry, start: float, vertex: float, v: float = 0.1):
    """Engine CV of one couple, and the forward sweep continued past the switch for as long
    as the reverse sweep lasts (the extended baseline of Nicholson–Shain)."""
    r = engine.run(chem, Electrode(), Waveform("CV", start, vertex, v))
    ext = engine.run(chem, Electrode(), Waveform("LSV", start, 2 * vertex - start, v))
    return r, ext


def _true_ratio(r, ext) -> float:
    """The simulation's own reverse/forward peak ratio, the reverse peak read from the
    continued forward current (no zero axis, no Nicholson equation)."""
    E, i, t = r.potential, r.current, r.time
    sign = 1.0 if E[1] > E[0] else -1.0
    j = int(np.argmax(sign * E))
    fwd = sign * i[: j + 1]
    rev = -sign * (i[j:] - np.interp(t[j:], ext.time, ext.current))
    return float(rev.max() / fwd.max())


@pytest.mark.parametrize(
    "chem, start, vertex",
    [
        (Chemistry(E0=0.0, c_ox_mM=1.0, c_red_mM=0.0), 0.3, -0.2),  # reduction first
        (Chemistry(E0=0.0, c_ox_mM=0.0, c_red_mM=1.0), -0.3, 0.2),  # oxidation first
    ],
)
def test_nicholson_gives_one_for_a_reversible_couple(chem, start, vertex):
    """Reversible E, switch 200 mV past E⁰ (~170 mV past the peak): the ratio is 1 within
    Nicholson's 1 %, and I_p,rev = ratio × the zero-axis forward peak, with the reverse sign."""
    r, ext = _cv(chem, start, vertex)
    m = peaks.nicholson(r.potential, r.current, 0.1, background=BLANK, smooth_V=0)
    assert m["nic_status"] == "ok" and "nic_warning" not in m
    assert _true_ratio(r, ext) == pytest.approx(1.0, abs=2e-3)
    assert m["nic_ratio"] == pytest.approx(1.0, abs=0.01)
    assert m["nic_Ip_rev_A"] == pytest.approx(-m["nic_ratio"] * m["nic_Ip_fwd0_A"])
    assert np.sign(m["nic_Ip_fwd0_A"]) == (1 if start < vertex else -1)
    assert m["nic_switch_past_mV"] == pytest.approx(200 - 28.5, abs=3)


@pytest.mark.parametrize("k_s", [0.125, 0.5])  # kτ = 0.25 and 1.0 (τ = 2 s from E⁰ to the switch)
def test_nicholson_matches_the_extended_baseline_for_an_ec(k_s):
    """EC at kτ inside Nicholson's 0.05–1.25: eq. 1 on the zero-axis currents gives the ratio
    read from the continued forward current within Nicholson's accuracy (1 %)."""
    chem = Chemistry(E0=0.0, c_ox_mM=1.0, c_red_mM=0.0, mechanism="EC", k_chem_s=k_s)
    r, ext = _cv(chem, 0.3, -0.2)
    m = peaks.nicholson(r.potential, r.current, 0.1, background=BLANK, smooth_V=0)
    true = _true_ratio(r, ext)
    assert true < 0.95  # the chemical step does show
    assert m["nic_ratio"] == pytest.approx(true, rel=0.01)


def test_nicholson_warns_on_raw_data_and_a_close_switch():
    """Background not removed and a switch closer than 60/n mV: computed, with warnings."""
    chem = Chemistry(E0=0.0, c_ox_mM=1.0, c_red_mM=0.0)
    r = engine.run(chem, Electrode(), Waveform("CV", 0.3, -0.05, 0.1))
    m = peaks.nicholson(r.potential, r.current, 0.1, smooth_V=0)
    assert m["nic_status"] == "ok" and math.isfinite(m["nic_ratio"])
    assert m["nic_background"] == "not removed"
    assert "background not removed" in m["nic_warning"]
    assert "under the 60 mV" in m["nic_warning"]
    m2 = peaks.nicholson(r.potential, r.current, 0.1, n=2, background=BLANK, smooth_V=0)
    assert "under the 30 mV" in m2["nic_warning"] and "background" not in m2["nic_warning"]


def test_nicholson_needs_a_resolved_reverse_peak():
    """A reverse sweep that only decays (nothing comes back) is a status, not a value."""
    t = np.linspace(0, 8, 801)
    E = np.where(t < 4, 0.4 - 0.1 * t, -0.4 + 0.1 * (t - 4))
    i = np.where(t < 4, -np.exp(-((E + 0.0) ** 2) / 0.003), -np.exp(-((-0.4) ** 2) / 0.003)
                 * np.exp(-(t - 4)))  # fmt: skip
    m = peaks.nicholson(E, i, 0.1, background=BLANK, smooth_V=0)
    assert m["nic_status"] == "no resolved reverse peak"
    assert "nic_ratio" not in m


def test_nicholson_bad_inputs_are_statuses():
    """Too few points, and a pair the file lacks."""
    assert peaks.nicholson([0, 1], [0, 1], 0.1)["nic_status"].startswith("too few")
    chem = Chemistry(E0=0.0, c_ox_mM=1.0, c_red_mM=0.0)
    r = engine.run(chem, Electrode(), Waveform("CV", 0.3, -0.2, 0.1))
    m = peaks.nicholson(r.potential, r.current, 0.1, pair=3)
    assert m["nic_status"].startswith("no segments 3-4")


# --- Per cycle ---------------------------------------------------------------------------------

GAMMA = 1e-10  # mol cm⁻²
AREA_CM2 = 0.0707


def lossy_layer(k_loss: float, cycles: int = 5, v: float = 0.1, lo: float = -0.4,
                hi: float = 0.4, pts: int = 801):  # fmt: skip
    """Reversible Langmuir layer (n = 1, E⁰ = 0) whose whole coverage decays by first order,
    Γ(t) = Γ₀·e^(−k t): i = F·A·Γ(t)·dθ/dt (the loss itself carries no current). Each cycle
    lo → hi → lo lasts T = 2(hi − lo)/v, so cycle c + 1 is cycle c times e^(−k T)."""
    leg = np.linspace(lo, hi, pts)
    one = np.r_[leg, leg[::-1][1:]]
    E = np.concatenate([one, *(one[1:] for _ in range(cycles - 1))])
    t = np.concatenate([[0.0], np.cumsum(np.abs(np.diff(E)) / v)])
    f = F / (R * 298.15)
    theta = 1 / (1 + np.exp(-f * E))  # oxidised fraction
    i = F * AREA_CM2 * GAMMA * np.exp(-k_loss * t) * np.gradient(theta, t)
    return E, i, 2 * (hi - lo) / v


def test_per_cycle_gives_the_imposed_first_order_decay():
    """Five cycles of a layer lost at k = 0.02 s⁻¹: each cycle's forward charge is the
    previous one times e^(−kT), and the retention fitted from cycle 2 on is e^(−kT)."""
    k = 0.02
    E, i, T = lossy_layer(k)
    rows = peaks.measure_cycles(E, i, 0.1, [NONE], smooth_V=0)
    assert [r["cycle"] for r in rows] == [1, 2, 3, 4, 5]
    assert [r["sweeps"] for r in rows] == ["1-2", "3-4", "5-6", "7-8", "9-10"]
    assert all(r["status"] == "ok" for r in rows)
    want = math.exp(-k * T)
    for r in rows[1:]:
        assert r["Q_fwd_vs_prev"] == pytest.approx(want, rel=2e-3)
        assert r["Ip_fwd_vs_prev"] == pytest.approx(want, rel=5e-3)
        assert abs(r["Ep_fwd_vs_prev_V"]) < 1e-3
    assert rows[4]["Q_fwd_vs_first"] == pytest.approx(want**4, rel=5e-3)
    assert rows[0]["cycle_note"] == peaks.FIRST_CYCLE_NOTE
    assert "cycle_note" not in rows[1]
    for start in (1, 2):
        ret = peaks.cycle_retention(rows, from_cycle=start)
        assert ret["retention"] == pytest.approx(want, rel=2e-3)
        assert ret["loss_per_cycle"] == pytest.approx(1 - want, rel=0.02)
        assert ret["n_cycles"] == 6 - start


def test_cycle_one_is_the_first_cycle_reading_unchanged():
    """Cycle 1 of measure_cycles is measure_waves itself, key by key; one cycle gives no
    changes and no note."""
    E, i, _ = lossy_layer(0.02, cycles=3)
    one = peaks.measure_waves(E, i, 0.1, [NONE], smooth_V=0)[0]
    first = peaks.measure_cycles(E, i, 0.1, [NONE], smooth_V=0)[0]
    for key, val in one.items():
        assert first[key] == val
    E1, i1, _ = lossy_layer(0.0, cycles=1)
    rows = peaks.measure_cycles(E1, i1, 0.1, [NONE], smooth_V=0)
    assert len(rows) == 1 and "cycle_note" not in rows[0] and "Q_fwd_vs_prev" not in rows[0]


def test_cycle_pairs_follow_the_first_pair():
    """Three-segment programme repeated: 2-3, 4-5; a chosen pair steps by two from it."""
    chem = Chemistry(E0=0.4, c_ox_mM=0.0, c_red_mM=1.0)
    wave = Waveform("CV", 0.0, -0.3, 0.1, n_cycles=2, E_vertex2=0.8)
    r = engine.run(chem, Electrode(), wave)
    assert peaks.cycle_pairs(r.potential) == [None, 4]
    assert peaks.cycle_pairs(r.potential, pair=1) == [1, 3]
    rows = peaks.measure_cycles(r.potential, r.current, 0.1, [NONE], smooth_V=0)
    assert [r_["sweeps"] for r_ in rows] == ["2-3", "4-5"]


def test_retention_needs_three_cycles_and_a_consistent_sign():
    """Two cycles: no retention; a forward charge of the wrong sign: none, and said."""
    E, i, _ = lossy_layer(0.02, cycles=3)
    rows = peaks.measure_cycles(E, i, 0.1, [NONE], smooth_V=0)
    assert math.isnan(peaks.cycle_retention(rows)["retention"])
    assert "fewer than 3" in peaks.cycle_retention(rows)["note"]
    bad = [dict(r, f_Q_C=-r["f_Q_C"]) if r["cycle"] == 2 else r for r in rows]
    ret = peaks.cycle_retention(bad, from_cycle=1)
    assert math.isnan(ret["retention"]) and "wrong sign" in ret["note"]


# --- Trends against pH -------------------------------------------------------------------------


def proton_couple() -> MechanismSpec:
    """A + e⁻ + H⁺ ⇌ B, reversible, E⁰ = 0.5 V at pH 0 (test values, not literature)."""
    return MechanismSpec(
        name="1H+/1e-",
        species=(SpeciesSpec("A", 1e-5, 1.0), SpeciesSpec("B", 1e-5, 0.0)),
        transfers=(ElectronTransfer("A", "B", 0.5, n=1, protons=1),),
        pH=7.0,
    )


def test_ph_series_of_a_proton_coupled_couple_gives_the_nernstian_slope():
    """1 H⁺/1 e⁻ at pH 3–9, 25 °C (the solution engine's T): E₁/₂ and both E_p move by
    −59.2 mV/pH, the reference −(ln10·RT/F)·(m/n)."""
    spec = proton_couple()
    rows = []
    for pH in (3.0, 5.0, 7.0, 9.0):
        e0 = 0.5 - 0.05916 * pH
        wave = Waveform("CV", e0 + 0.3, e0 - 0.3, 0.1)
        r = engine.run(spec, Electrode(), wave, pH=pH)
        m = peaks.measure_cv(r.potential, r.current, 0.1, NONE, smooth_V=0)
        rows.append({**m, "pH": pH})
    ref = peaks.ph_reference(1, 1, 298.15)
    assert ref * 1e3 == pytest.approx(-59.16, abs=0.01)
    s = peaks.ph_slopes(rows)
    for key in peaks.PH_SLOPES:
        assert s[key] == pytest.approx(ref, abs=0.5e-3)
        assert s[f"n_{key}"] == 4


def test_ph_slopes_need_three_points_and_two_ph_values():
    """Replicates at one pH, or two points, give NaN; rows without a pH are left out."""
    row = {"f_status": "ok", "r_status": "ok", "E_half_V": 0.1, "f_Ep_V": 0.13, "r_Ep_V": 0.07}
    same = [dict(row, pH=7.0) for _ in range(3)]
    assert all(math.isnan(peaks.ph_slopes(same)[k]) for k in peaks.PH_SLOPES)
    two = [dict(row, pH=5.0), dict(row, pH=7.0), dict(row)]
    s = peaks.ph_slopes(two)
    assert math.isnan(s["dEhalf_dpH_V"]) and s["n_dEhalf_dpH_V"] == 2
    assert peaks.ph_reference(2, 2, 310.0) == pytest.approx(peaks.ph_reference(1, 1, 310.0))


# --- Regressions --------------------------------------------------------------------------------


def test_nicholson_reads_its_peaks_inside_the_analysis_range():
    """Two waves, the analysis range around the first; Nicholson's zero-axis
    forward peak is the first wave's (measure_cv's in that range), not the larger second."""
    from _drafts import blank

    from echemlab.mechanism import TEMPLATES

    spec = blank(TEMPLATES["EE"]())
    for k, x in {"D.all": 1e-5, "ET1.E0": 0.2, "ET2.E0": 0.6}.items():
        spec = spec.with_value(k, x)  # test values, not literature
    r = engine.run(spec, Electrode(geometry="planar", area_mm2=7.07),
                   Waveform("CV", -0.2, 1.0, 0.1))  # fmt: skip
    crop = (-0.2, 0.4)
    m = peaks.measure_cv(r.potential, r.current, 0.1, peaks.BaselineSpec("none", crop=crop),
                         smooth_V=0)  # fmt: skip
    whole = peaks.nicholson(r.potential, r.current, 0.1, background=BLANK, smooth_V=0)
    cut = peaks.nicholson(r.potential, r.current, 0.1, background=BLANK, smooth_V=0, crop=crop)
    assert cut["nic_Ip_fwd0_A"] == pytest.approx(m["f_Ip_A"], rel=1e-6)
    assert whole["nic_Ip_fwd0_A"] > 1.2 * cut["nic_Ip_fwd0_A"]


def test_empty_or_nan_curves_are_a_status_per_cycle():
    """measure_cycles on an empty or all-NaN curve gives measure_waves' status."""
    for E in ([], [math.nan] * 30):
        rows = peaks.measure_cycles(E, [0.0] * len(E), 0.1, [NONE])
        assert len(rows) == 1 and rows[0]["status"].startswith("too few")


def test_nicholson_points_outside_the_range_do_not_move_its_peak():
    """A spike just outside the analysis range (within the ±10 mV vertex fit)
    leaves Nicholson's forward peak as it was, as it leaves measure_cv's."""
    leg = np.arange(-0.15, 0.3 + 1e-9, 0.0005)
    E = np.r_[leg, leg[::-1][1:]]
    i = 1e-6 * np.exp(-(E**2) / 2e-4)  # σ = 10 mV: still falling at the range edge
    i[leg.size :] *= -1  # a reverse peak of the opposite sign
    crop = (-0.15, 0.006)
    outside = (E > crop[1]) & (np.arange(E.size) < leg.size)  # forward sweep, past the range
    spiked = i - 30e-6 * np.exp(-((E - 0.009) ** 2) / 2e-6) * outside
    a = peaks.nicholson(E, i, 0.1, background=BLANK, smooth_V=0, crop=crop)
    b = peaks.nicholson(E, spiked, 0.1, background=BLANK, smooth_V=0, crop=crop)
    assert a["nic_status"] == b["nic_status"] == "ok", (a, b)
    assert b["nic_Ip_fwd0_A"] == pytest.approx(a["nic_Ip_fwd0_A"], rel=1e-9)
