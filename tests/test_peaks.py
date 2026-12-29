"""peaks.py: peak diagnostics against closed forms (layer) and the engine (diffusion)."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from echemlab import engine, peaks, surface
from echemlab.params import Chemistry, Electrode, Waveform

F = peaks.F
AREA_M2 = 1e-6  # 1 mm²
GAMMA = 1e-10  # mol cm⁻²
REF = peaks.reference()
NONE = peaks.BaselineSpec("none")


def layer_cv(E0=0.0, v=0.1, start=-0.4, vertex=0.4, vertex2=None):
    """Reversible Langmuir layer, one couple, n = 1, no charging current."""
    model = surface.SurfaceModel(couples=(surface.SurfaceCouple(E0=E0, n=1),),
                                 Gamma_mol_cm2=GAMMA)  # fmt: skip
    wave = Waveform(technique="CV", E_start=start, E_vertex=vertex, E_vertex2=vertex2,
                    scan_rate_V_s=v)  # fmt: skip
    r = surface.simulate(model, AREA_M2, wave)
    return r.potential, r.current


def diffusion_cv(v):
    """Nernstian planar diffusion, oxidation of Red (1 mM), from -0.3 to 0.4 V and back."""
    wave = Waveform(technique="CV", E_start=-0.3, E_vertex=0.4, scan_rate_V_s=v)
    r = engine.run(Chemistry(c_ox_mM=0.0, c_red_mM=1.0), Electrode(), wave)
    return r.potential, r.current


def test_layer_matches_closed_forms():
    """Reversible layer: Ep − Ep/2 = 1.763 RT/F, tail sech², Q = nFAΓ, ΔEp = 0."""
    E, i = layer_cv()
    m = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0)
    assert m["status"] == "ok"
    assert m["f_Ep_V"] == pytest.approx(0.0, abs=1e-3)
    assert m["f_Ep_half_V"] == pytest.approx(REF["layer"]["Ep_half_V"], abs=2e-4)
    assert m["f_tail"] == pytest.approx(REF["layer"]["tail"], abs=1e-3)
    assert m["f_Q_C"] == pytest.approx(F * AREA_M2 * 1e4 * GAMMA, rel=1e-3)
    assert m["r_Q_C"] == pytest.approx(-F * AREA_M2 * 1e4 * GAMMA, rel=1e-3)
    assert m["dEp_V"] < 1e-3
    assert m["Ip_ratio"] == pytest.approx(1.0, rel=1e-2)


# Nicholson and Shain 1964 (Anal. Chem. 36, 706–723), Table II, p. 710: switch
# (E_1/2 - E_λ)n and anodic peak [E_p(anodic) - E_1/2]n, mV at 25 °C; Table I, p. 708: the
# cathodic peak at -28.50 mV. Read from Tables I and II, checked on the PDF pages.
NS_TABLE_II = [(65, 34.4), (70, 33.7), (75, 33.3), (80, 32.9), (100, 32.0), (150, 30.7),
               (200, 29.8), (300, 29.3)]  # fmt: skip


@pytest.mark.parametrize(("switch_mV", "anodic_mV"), NS_TABLE_II)
def test_diffusion_dep_is_nicholson_shain_table_ii(switch_mV, anodic_mV):
    """The ΔE_p reference at each printed switch is 28.50 + Table II (n = 1, 25 °C), and
    n·ΔE_p is a function of n·switch alone."""
    got = peaks.diffusion_dep(switch_mV * 1e-3, 1, 298.15)
    assert got * 1e3 == pytest.approx(28.50 + anodic_mV, abs=1e-9)
    assert 2 * peaks.diffusion_dep(switch_mV * 1e-3 / 2, 2, 298.15) == pytest.approx(got)
    ref = peaks.reference(1, 298.15, switch_past_V=switch_mV * 1e-3)
    assert ref["diffusion"]["dEp_V"] == pytest.approx(got)


def test_diffusion_dep_between_and_beyond_the_table():
    """Linear between rows; the last row held past 300 mV (and as the default); none
    closer than 65 mV; the axis scales with T as RT/F."""
    mid = peaks.diffusion_dep(0.125, 1, 298.15) * 1e3
    assert mid == pytest.approx(28.50 + (32.0 + 30.7) / 2)
    assert peaks.diffusion_dep(1.0) == pytest.approx(0.0578)
    assert peaks.diffusion_dep(math.inf) == pytest.approx(0.0578)
    assert REF["diffusion"]["dEp_V"] == pytest.approx(0.0578)  # no 57.0 mV constant left
    assert math.isnan(peaks.diffusion_dep(0.064)) and math.isnan(peaks.diffusion_dep(math.nan))
    hot = 323.15 / 298.15
    assert peaks.diffusion_dep(0.1 * hot, 1, 323.15) == pytest.approx(
        peaks.diffusion_dep(0.1) * hot
    )


def test_delta_ep_verdict_bands_follow_the_switch():
    """A ΔE_p of 70 mV is 'beyond diffusion' against the far-switch line (57.8 mV) but still
    'diffusion' 65 mV past E_1/2, where Table II puts the Nernstian value at 62.9 mV."""
    far, close = peaks.reference(1, 298.15), peaks.reference(1, 298.15, 0.065)
    assert peaks.verdict(0.070, "dEp_V", far) == "beyond diffusion"
    assert peaks.verdict(0.070, "dEp_V", close) == "diffusion"
    assert math.isnan(peaks.reference(1, 298.15, 0.03)["diffusion"]["dEp_V"])
    assert peaks.verdict(0.070, "dEp_V", peaks.reference(1, 298.15, 0.03)) == ""


@pytest.mark.parametrize("vertex", [0.065, 0.08, 0.1, 0.15, 0.3])
def test_simulated_delta_ep_follows_the_switching_potential(vertex):
    """Engine CVs switched 65-300 mV past E⁰: measure_cv's switch_past_V, through Table II,
    gives ΔE_p within 1 mV (0.8 mV observed at 65 mV, where 57.0 mV was 6 mV off)."""
    wave = Waveform(technique="CV", E_start=-0.3, E_vertex=vertex, scan_rate_V_s=0.1)
    r = engine.run(Chemistry(c_ox_mM=0.0, c_red_mM=1.0), Electrode(), wave)
    m = peaks.measure_cv(r.potential, r.current, 0.1, NONE, smooth_V=0)
    assert m["switch_past_V"] == pytest.approx(vertex - m["E_half_V"])
    ref = peaks.reference(1, 298.15, m["switch_past_V"])["diffusion"]["dEp_V"]
    assert m["dEp_V"] == pytest.approx(ref, abs=1e-3)


def test_a_spike_at_the_vertex_does_not_remove_the_delta_ep_reference():
    """With R_u > 0 the switch is read with the vertex current smoothed as the sweeps are:
    a 1 µA spike at the vertex, 10 mV of i·R_u at 10 kΩ,
    used to move the switch from 72 to 62 mV past E_1/2, below Table II's first row (NaN
    reference). Centred Savitzky–Golay keeps under half of it; with smooth_V = 0 the raw
    point is still read."""
    wave = Waveform(technique="CV", E_start=-0.3, E_vertex=0.07, scan_rate_V_s=0.1)
    # 1001 output times (as measured; the native default is 0.5 mV apart, 1482,
    # and its wider-binned vertex average reads 73.5 mV)
    t = np.linspace(0.0, 7.4, 1001)
    r = engine.run(Chemistry(c_ox_mM=0.0, c_red_mM=1.0), Electrode(), wave, t_eval=t)
    ru, spike = 1e4, 1e-6
    rec = r.potential + r.current * ru  # what a potentiostat records with R_u uncompensated
    k = int(np.argmax(rec))
    noisy = r.current.copy()
    noisy[k] += spike
    clean = peaks.measure_cv(rec, r.current, 0.1, NONE, Ru_ohm=ru)
    hit = peaks.measure_cv(rec, noisy, 0.1, NONE, Ru_ohm=ru)
    assert clean["switch_past_V"] == pytest.approx(0.0718, abs=5e-4)
    assert 0 < clean["switch_past_V"] - hit["switch_past_V"] < 0.55 * spike * ru
    assert math.isfinite(peaks.reference(1, 298.15, hit["switch_past_V"])["diffusion"]["dEp_V"])
    raw = peaks.measure_cv(rec, noisy, 0.1, NONE, Ru_ohm=ru, smooth_V=0)
    clean_raw = peaks.measure_cv(rec, r.current, 0.1, NONE, Ru_ohm=ru, smooth_V=0)
    assert clean_raw["switch_past_V"] - raw["switch_past_V"] == pytest.approx(spike * ru, rel=0.02)


def test_vertex_current_averages_a_vertex_plateau():
    """The samples held at the vertex potential are one
    staircase step, averaged, not the first of them alone ([0, 3, 6] µA reads 3 µA)."""
    up = np.linspace(0.0, 0.1, 101)
    E = np.r_[up, 0.1, 0.1, up[::-1][1:51]]
    i = np.full(E.size, 3e-6)
    i[100:103] = [0.0, 3e-6, 6e-6]
    got = peaks._vertex_current(E, i, 0, 100, E.size - 1, 0.004)
    assert got == pytest.approx(3e-6, rel=1e-9)


def test_vertex_current_stays_centred_on_a_short_reverse_sweep():
    """With 4 reverse points a 21-point window cannot be centred; it is
    narrowed to 9, and a centred quadratic Savitzky–Golay is exact on a cubic."""
    t = np.arange(25.0)
    E = np.r_[np.linspace(0.0, 0.02, 21), np.linspace(0.02, 0.0, 21)[1:5]]
    i = 1e-6 * (1 + 0.1 * t + 0.02 * t**2 - 0.003 * t**3)
    got = peaks._vertex_current(E, i, 0, 20, 24, 0.021)
    assert got == pytest.approx(i[20], rel=1e-9)
    assert peaks._vertex_current(E, i, 0, 20, 24, 0.0) == i[20]  # smoothing off: raw


def test_diffusion_matches_nernstian_planar_diffusion():
    """Engine CVs at 3 rates: Ep − Ep/2 ≈ 56.5 mV, ΔEp ≈ 57 mV, Ip ∝ v^½, Q ∝ v^-½."""
    rows = []
    for v in (0.01, 0.1, 1.0):
        E, i = diffusion_cv(v)
        m = peaks.measure_cv(E, i, v, NONE, smooth_V=0)
        assert m["status"] == "ok"
        assert m["f_Ep_half_V"] == pytest.approx(REF["diffusion"]["Ep_half_V"], abs=1.5e-3)
        dep = peaks.reference(1, 298.15, m["switch_past_V"])["diffusion"]["dEp_V"]
        assert m["dEp_V"] == pytest.approx(dep, abs=1e-3)
        assert m["f_tail"] == pytest.approx(REF["diffusion"]["tail"], abs=0.01)
        rows.append(m)
    s = peaks.series_slopes(rows)
    assert s["dlogIp_dlogv"] == pytest.approx(0.5, abs=0.01)
    assert s["dlogQ_dlogv"] == pytest.approx(-0.5, abs=0.01)
    assert abs(s["dEpf_dlogv_V"]) < 1e-3  # reversible: no shift with v


def test_layer_and_diffusion_are_told_apart():
    """The three single-file diagnostics separate the two cases with a wide margin."""
    E, i = layer_cv()
    lay = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0)
    E, i = diffusion_cv(0.1)
    dif = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0)
    assert dif["f_Ep_half_V"] - lay["f_Ep_half_V"] > 0.008
    assert dif["f_tail"] > 5 * lay["f_tail"]
    assert dif["dEp_V"] - lay["dEp_V"] > 0.05


@pytest.mark.parametrize(
    ("method", "tol"),
    [("linear", 0.02), ("modpoly", 0.05), ("imodpoly", 0.05)],
)
def test_baseline_recovers_a_peak_on_a_sloping_background(method, tol):
    """Layer peak on a sloping background plus a charging step of opposite sign per sweep."""
    E, i = layer_cv()
    true = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0)
    up = np.gradient(E) > 0
    ip = abs(true["f_Ip_A"])
    bg = 0.3 * ip * (1 + E / 0.4) + np.where(up, 0.2, -0.2) * ip
    spec = peaks.BaselineSpec(method, window_f=(-0.38, -0.2), window_r=(0.2, 0.38),
                              poly_order=1)  # fmt: skip
    m = peaks.measure_cv(E, i + bg, 0.1, spec, smooth_V=0)
    assert m["f_Ip_A"] == pytest.approx(true["f_Ip_A"], rel=tol)
    assert m["r_Ip_A"] == pytest.approx(true["r_Ip_A"], rel=tol)
    assert m["f_Ep_V"] == pytest.approx(true["f_Ep_V"], abs=2e-3)
    assert m["dEp_V"] < 3e-3
    # without a baseline the same peak is badly measured: the baseline matters
    raw = peaks.measure_cv(E, i + bg, 0.1, NONE, smooth_V=0)
    assert abs(raw["f_Ip_A"] / true["f_Ip_A"] - 1) > 0.1


def test_constant_baseline_and_auto_window():
    """A constant offset is removed by 'constant' with the automatic window."""
    E, i = layer_cv()
    true = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0)
    off = 0.25 * abs(true["f_Ip_A"])
    up = np.gradient(E) > 0
    m = peaks.measure_cv(E, i + np.where(up, off, -off), 0.1, peaks.BaselineSpec("constant"),
                         smooth_V=0)  # fmt: skip
    assert m["f_Ip_A"] == pytest.approx(true["f_Ip_A"], rel=0.01)
    assert m["f_Q_C"] == pytest.approx(true["f_Q_C"], rel=0.02)


def test_no_peak_when_current_rises_to_the_vertex():
    """A current that keeps rising (e.g. solvent oxidation) is not a peak."""
    up = np.linspace(-0.2, 0.4, 600)
    E = np.r_[up, up[::-1][1:]]
    i = np.r_[1e-6 * np.exp((up - 0.4) / 0.05), np.zeros(599)]
    m = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0)
    assert m["f_status"] == "no peak"
    assert m["status"] == "missing peak"
    assert "dEp_V" not in m


def test_ru_correction_undoes_an_ohmic_shift():
    """E_measured = E + i·R_u separates the peaks; passing R_u brings ΔEp back to 0.

    50 mV of i·R_u at the peak: much more makes E_measured non-monotonic near the peak,
    which a real potentiostat does not record but this synthetic shift would.
    """
    E, i = layer_cv()
    ru = 0.05 / abs(peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0)["f_Ip_A"])
    shifted = peaks.measure_cv(E + i * ru, i, 0.1, NONE, smooth_V=0)
    fixed = peaks.measure_cv(E + i * ru, i, 0.1, NONE, Ru_ohm=ru, smooth_V=0)
    assert shifted["dEp_V"] > 0.08
    assert fixed["dEp_V"] < 2e-3


def test_three_segment_scan():
    """E_start between the vertices: forward 0 → 0.4, reverse 0.4 → -0.4, peaks at E0."""
    E, i = layer_cv(E0=0.2, start=0.0, vertex=0.4, vertex2=-0.4)
    m = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0)
    assert m["status"] == "ok"
    assert m["f_Ep_V"] == pytest.approx(0.2, abs=2e-3)
    assert m["r_Ep_V"] == pytest.approx(0.2, abs=2e-3)


@pytest.mark.parametrize("seed", range(10))
def test_noisy_peak_position_and_width(seed):
    """2 % white noise per point (0.25 mV steps), default 4 mV smoothing: Ep within 3 mV and
    the half-width within 3 mV of the noiseless value. The parabolic vertex is what keeps
    the width unbiased (with the single highest point it spread over 41.8-51.0 mV)."""
    E, i = layer_cv()
    noisy = i + np.random.default_rng(seed).normal(0, 0.02 * np.max(np.abs(i)), i.size)
    m = peaks.measure_cv(E, noisy, 0.1, NONE)
    assert m["f_Ep_V"] == pytest.approx(0.0, abs=3e-3)
    assert m["f_Ep_half_V"] == pytest.approx(REF["layer"]["Ep_half_V"], abs=3e-3)


def test_detail_returns_arrays_for_plotting():
    """detail=True adds each sweep's potentials, smoothed current and baseline."""
    E, i = layer_cv()
    m = peaks.measure_cv(E, i, 0.1, peaks.BaselineSpec("linear"), detail=True)
    for tag in ("f", "r"):
        assert len(m[f"{tag}_E"]) == len(m[f"{tag}_base"]) == len(m[f"{tag}_I_smooth"])


@pytest.mark.parametrize(
    "spec",
    [
        peaks.BaselineSpec("spline"),
        peaks.BaselineSpec("linear", window_f=(0.2, 0.1)),
        peaks.BaselineSpec("linear", window_r=(0.1, math.nan)),
        peaks.BaselineSpec("modpoly", poly_order=-1),
        peaks.BaselineSpec("arpls"),
    ],
)
def test_invalid_baseline_specs_are_rejected(spec):
    """Unknown methods (arpls was dropped), reversed or NaN windows, negative orders."""
    E, i = layer_cv()
    with pytest.raises(ValueError):
        peaks.measure_cv(E, i, 0.1, spec)


def test_window_without_points_is_an_error():
    """A window outside the sweep says so instead of fitting nothing."""
    E, i = layer_cv()
    with pytest.raises(ValueError, match="baseline window"):
        peaks.measure_cv(E, i, 0.1, peaks.BaselineSpec("linear", window_f=(0.9, 1.0)))


def test_series_slopes_need_three_finite_points():
    """Slopes from finite values only; fewer than three points give NaN."""
    rows = [{"v_Vs": v, "f_status": "ok", "r_status": "ok", "f_Ip_A": 2e-6 * v**0.5,
             "f_Q_C": math.nan, "f_Ep_V": 0.1, "r_Ep_V": 0.05}
            for v in (0.01, 0.1, 1.0)]  # fmt: skip
    s = peaks.series_slopes(rows)
    assert s["dlogIp_dlogv"] == pytest.approx(0.5)
    assert math.isnan(s["dlogQ_dlogv"])
    assert math.isnan(peaks.series_slopes(rows[:2])["dlogIp_dlogv"])


def test_bad_inputs_give_a_status_not_an_exception():
    """Too few points, a flat potential or no scan rate give a status, not an exception."""
    assert peaks.measure_cv([0.0] * 5, [0.0] * 5, 0.1)["status"].startswith("too few")
    E = np.zeros(50)
    assert peaks.measure_cv(E, E, 0.1)["status"] == "not a CV"
    E, i = layer_cv()
    assert peaks.measure_cv(E, i, 0.0)["status"].startswith("too few")


# --- Regressions ------------------------------------


def test_cathodic_first_scan_keeps_its_trends():
    """A scan that starts with the reduction: negative Ip and Q, slopes still 1 and 0."""
    rows = []
    for v in (0.01, 0.1, 1.0):
        E, i = layer_cv(v=v, start=0.4, vertex=-0.4)
        m = peaks.measure_cv(E, i, v, NONE, smooth_V=0)
        assert m["f_Ip_A"] < 0 and m["f_Q_C"] < 0 and m["r_Ip_A"] > 0
        rows.append(m)
    s = peaks.series_slopes(rows)
    assert s["dlogIp_dlogv"] == pytest.approx(1.0, abs=0.01)
    assert s["dlogQ_dlogv"] == pytest.approx(0.0, abs=0.01)


def langmuir_triangle(v=0.1, ip=1e-6, n_pts=2001):
    """Analytical reversible-layer CV on a recorded triangle -0.4 → 0.4 → -0.4 V (E0' = 0)."""
    up = np.linspace(-0.4, 0.4, n_pts)
    E = np.r_[up, up[::-1][1:]]
    x = F * E / (peaks.R * 298.15)
    shape = 4 * np.exp(x) / (1 + np.exp(x)) ** 2
    sign = np.r_[np.ones(n_pts), -np.ones(n_pts - 1)]
    return E, sign * ip * shape


def test_ru_fold_is_not_a_switching_point_and_charge_is_kept():
    """R_u = 100 kΩ with 1 µA peaks: E - i·R_u folds inside each sweep. The sweeps still come
    from the recorded potential, both peaks are found, and Q equals the uncorrected ∫ i dt."""
    E, i = langmuir_triangle()
    plain = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0)
    ru = peaks.measure_cv(E, i, 0.1, NONE, Ru_ohm=1e5, smooth_V=0)
    assert ru["status"] == "ok" and ru["f_status"] == "ok" and ru["r_status"] == "ok"
    assert ru["f_Q_C"] == pytest.approx(plain["f_Q_C"], rel=1e-6)
    assert ru["r_Q_C"] == pytest.approx(plain["r_Q_C"], rel=1e-6)
    # the correction moves each peak by about I_p·R_u (0.1 V), in opposite directions
    assert ru["f_Ep_V"] == pytest.approx(plain["f_Ep_V"] - 0.1, abs=0.01)
    assert ru["r_Ep_V"] == pytest.approx(plain["r_Ep_V"] + 0.1, abs=0.01)
    # the peak height is a current: the fold must not change it (points from the far
    # side of the fold once pulled I_p down to 0.64 µA)
    assert ru["f_Ip_A"] == pytest.approx(1e-6, rel=0.01)
    assert ru["r_Ip_A"] == pytest.approx(-1e-6, rel=0.01)


def test_reference_scales_with_n_and_T_and_limits_the_diffusion_tail():
    """Widths scale as T/n; the layer tail follows its formula; the diffusion tail (no closed
    form) is offered only for n = 1 near 25 °C."""
    r1, r2 = peaks.reference(1), peaks.reference(2)
    hot = peaks.reference(1, 323.15)
    assert r2["layer"]["Ep_half_V"] == pytest.approx(r1["layer"]["Ep_half_V"] / 2)
    assert hot["diffusion"]["Ep_half_V"] == pytest.approx(
        r1["diffusion"]["Ep_half_V"] * 323.15 / 298.15
    )
    assert r2["layer"]["tail"] < r1["layer"]["tail"]
    assert r1["diffusion"]["tail"] == pytest.approx(0.601)
    assert math.isnan(r2["diffusion"]["tail"]) and math.isnan(hot["diffusion"]["tail"])


def test_staircase_potentials_give_the_same_result():
    """NOVA-like staircase (each potential held for 4 samples) reads as the smooth ramp."""
    E, i = layer_cv()
    ref = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0)
    stair = peaks.measure_cv(np.repeat(E, 4), np.repeat(i, 4), 0.1, NONE, smooth_V=0)
    assert stair["f_Ep_V"] == pytest.approx(ref["f_Ep_V"], abs=5e-4)
    assert stair["f_Q_C"] == pytest.approx(ref["f_Q_C"], rel=1e-3)
    assert stair["dEp_V"] == pytest.approx(ref["dEp_V"], abs=5e-4)


def test_only_the_first_cycle_is_read():
    """A second cycle with half the current changes nothing."""
    E, i = layer_cv()
    one = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0)
    two = peaks.measure_cv(np.r_[E, E[1:]], np.r_[i, 0.5 * i[1:]], 0.1, NONE, smooth_V=0)
    for key in ("f_Ip_A", "r_Ip_A", "f_Q_C", "r_Q_C", "dEp_V"):
        assert two[key] == pytest.approx(one[key], rel=1e-9, abs=1e-12)


def test_coarse_sampling_falls_back_to_the_sampled_point():
    """With 20 mV steps the parabola has too few points: E_p is the sampled maximum."""
    E, i = layer_cv()
    step = int(round(0.020 / abs(E[1] - E[0])))
    m = peaks.measure_cv(E[::step], i[::step], 0.1, NONE, smooth_V=0)
    assert m["status"] == "ok"
    assert m["f_Ep_V"] == pytest.approx(0.0, abs=0.011)


def test_peak_next_to_its_baseline_window_is_flagged():
    """A window on the wave itself flags the peak; windows off the wave do not."""
    E, i = layer_cv()
    spec = peaks.BaselineSpec("linear", window_f=(-0.38, -0.2), window_r=(0.2, 0.38))
    ok = peaks.measure_cv(E, i, 0.1, spec, smooth_V=0)
    assert "f_warning" not in ok and "r_warning" not in ok
    bad = peaks.measure_cv(E, i, 0.1, peaks.BaselineSpec("linear", window_f=(-0.03, 0.01)),
                           smooth_V=0)  # fmt: skip
    assert "baseline window" in bad.get("f_warning", "")
    assert "r_warning" not in peaks.measure_cv(E, i, 0.1, peaks.BaselineSpec("imodpoly"),
                                               smooth_V=0)  # fmt: skip


# --- Regressions, part 2 ------------------------------------------


def test_replicates_at_one_scan_rate_give_nan_slopes_not_an_error():
    """Three CVs at 1 V/s (or any single rate) have no trend: NaN, no LinAlgError."""
    E, i = layer_cv(v=1.0)
    m = peaks.measure_cv(E, i, 1.0, NONE, smooth_V=0)
    s = peaks.series_slopes([m, m, m])
    assert all(math.isnan(v) for v in s.values())
    # replicates at two rates are enough for a slope
    E2, i2 = layer_cv(v=0.1)
    m2 = peaks.measure_cv(E2, i2, 0.1, NONE, smooth_V=0)
    s2 = peaks.series_slopes([m, m, m2])
    assert s2["dlogIp_dlogv"] == pytest.approx(1.0, abs=0.01)


@pytest.mark.parametrize(
    ("spec", "start", "flag"),
    [
        # automatic forward window (2-15 % of the span from the start) ends 16.5 mV before
        # the peak. Constant baselines here: a line fitted on the wave itself would remove
        # the peak, which is then reported as "no peak" (nothing left to flag).
        (peaks.BaselineSpec("constant"), -0.09, "f_warning"),
        # user reverse window on the reverse peak
        (
            peaks.BaselineSpec("linear", window_f=(-0.38, -0.2), window_r=(-0.01, 0.03)),
            -0.4,
            "r_warning",
        ),
        # just inside the 20 mV margin
        (peaks.BaselineSpec("constant", window_f=(0.015, 0.06)), -0.4, "f_warning"),
    ],
)
def test_window_warning_cases(spec, start, flag):
    """The flag follows the window actually used: automatic, constant, reverse, margin."""
    E, i = layer_cv(start=start)
    m = peaks.measure_cv(E, i, 0.1, spec, smooth_V=0)
    assert "baseline window" in m.get(flag, "")


def test_window_just_outside_the_margin_is_not_flagged():
    """25 mV past the peak: outside WINDOW_MARGIN_V, no flag."""
    E, i = layer_cv()
    spec = peaks.BaselineSpec("linear", window_f=(0.025, 0.06), window_r=(0.2, 0.38))
    m = peaks.measure_cv(E, i, 0.1, spec, smooth_V=0)
    assert "f_warning" not in m


def test_window_warning_uses_the_ru_corrected_potential():
    """With R_u the window is in E - i·R_u: the corrected forward peak sits near -0.1 V."""
    E, i = langmuir_triangle()
    near = peaks.BaselineSpec("constant", window_f=(-0.13, -0.07), window_r=(0.2, 0.38))
    far = peaks.BaselineSpec("constant", window_f=(-0.38, -0.3), window_r=(0.2, 0.38))
    assert "f_warning" in peaks.measure_cv(E, i, 0.1, near, Ru_ohm=1e5, smooth_V=0)
    assert "f_warning" not in peaks.measure_cv(E, i, 0.1, far, Ru_ohm=1e5, smooth_V=0)


# --- Regressions, part 3 -----------------------------------


@pytest.mark.parametrize(
    "start, vertex, offset, bad",
    [
        (-0.4, 0.4, -3.0, "f"),  # anodic first, below zero: the oxidation peak is negative
        (-0.4, 0.4, +3.0, "r"),  # the reduction peak sits above zero
        (0.4, -0.4, +3.0, "f"),  # cathodic first: the reduction peak sits above zero
        (0.4, -0.4, -3.0, "r"),
    ],
)
def test_peak_on_the_wrong_side_of_the_baseline_is_not_measured(start, vertex, offset, bad):
    """With baseline "none" an offset puts one peak on the wrong side of zero: it gets a
    status, not an I_p, width or tail; the other sweep is still measured."""
    E, i = layer_cv(start=start, vertex=vertex)
    i = i + offset * np.abs(i).max()
    m = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0)
    good = "r" if bad == "f" else "f"
    assert m[f"{bad}_status"].startswith("peak on the wrong side of the baseline")
    assert f"{bad}_Ip_A" not in m and f"{bad}_tail" not in m and f"{bad}_Ep_half_V" not in m
    assert m[f"{good}_status"] == "ok"
    assert m["status"] == "missing peak" and "dEp_V" not in m
    # a baseline that removes the offset brings the peak back
    fixed = peaks.measure_cv(E, i, 0.1, peaks.BaselineSpec("constant"), smooth_V=0)
    assert fixed["status"] == "ok"


def test_rejected_peaks_give_no_charge_trend():
    """Q is kept per sweep, but sweeps whose peak was rejected do not feed the trends (a -3 µA
    offset once rejected every forward peak and the charge slope still came out 0.0, the
    ideal layer's value, with nothing flagged)."""
    rows = []
    for v in (0.01, 0.1, 1.0):
        E, i = langmuir_triangle(v=v, ip=1e-6 * v / 0.1)
        rows.append(peaks.measure_cv(E, i - 3e-6 * v / 0.1, v, NONE, smooth_V=0))
    assert all(r["f_status"].startswith("peak on the wrong side") for r in rows)
    assert all(np.isfinite(r["f_Q_C"]) for r in rows)  # still reported per sweep
    s = peaks.series_slopes(rows)
    assert math.isnan(s["dlogQ_dlogv"]) and math.isnan(s["dlogIp_dlogv"])
    assert np.isfinite(s["dEpr_dlogv_V"])  # the reverse peaks were measured


def test_tail_is_found_where_a_folded_potential_crosses_it():
    """R_u = 600 kΩ: E_p ≈ -0.6 V, so E_p + 100 mV lies outside the corrected end points
    (-0.4 and 0.4 V) but the folded path crosses it after the peak."""
    E, i = langmuir_triangle()
    m = peaks.measure_cv(E, i, 0.1, NONE, Ru_ohm=6e5, smooth_V=0)
    assert m["f_status"] == "ok" and m["f_Ep_V"] == pytest.approx(-0.6, abs=0.02)
    assert 0 < m["f_tail"] < 1


def test_series_flags_count_the_flagged_peaks_behind_each_trend():
    """Trends are computed from flagged peaks too; series_flags says how many."""
    rows = []
    for v in (0.05, 0.1, 0.2):
        E, i = layer_cv(v=v)
        spec = peaks.BaselineSpec("linear", window_f=(-0.03, 0.01), window_r=(0.2, 0.38))
        rows.append(peaks.measure_cv(E, i, v, spec, smooth_V=0))
    flags = peaks.series_flags(rows)
    assert all("baseline window" in r.get("f_warning", "") for r in rows)
    assert flags["dlogIp_dlogv"] == 3 and flags["dEpf_dlogv_V"] == 3
    assert flags["dEpr_dlogv_V"] == 0
    clean = [peaks.measure_cv(*layer_cv(v=v), v, NONE, smooth_V=0) for v in (0.05, 0.1, 0.2)]
    assert set(peaks.series_flags(clean).values()) == {0}


# --- Per-sweep baselines, two-sided baseline, analysis range ----


def forward_mask(E):
    """1 on the forward sweep (up to the vertex), 0 on the reverse."""
    up = int(np.argmax(E))
    return np.r_[np.ones(up + 1), np.zeros(E.size - up - 1)]


def test_reverse_sweep_takes_its_own_baseline():
    """method_r: a constant offset on the forward sweep and a slope on the reverse one are
    each removed by their own method; one method for both leaves the reverse peak biased."""
    E, i = layer_cv()
    ip = np.abs(i).max()
    fw = forward_mask(E)
    bg = fw * 0.5 * ip + (1 - fw) * 2 * ip * (E + 0.4)
    ref = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0)
    both = peaks.BaselineSpec("constant", window_f=(-0.38, -0.25), window_r=(0.25, 0.38))
    mixed = peaks.BaselineSpec("constant", window_f=(-0.38, -0.25), method_r="two_sided",
                               window_r=(0.25, 0.38), after_r=(-0.38, -0.25))  # fmt: skip
    a = peaks.measure_cv(E, i + bg, 0.1, both, smooth_V=0)
    b = peaks.measure_cv(E, i + bg, 0.1, mixed, smooth_V=0)
    assert b["f_Ip_A"] == pytest.approx(ref["f_Ip_A"], rel=0.01)
    assert b["r_Ip_A"] == pytest.approx(ref["r_Ip_A"], rel=0.01)
    assert abs(a["r_Ip_A"] / ref["r_Ip_A"] - 1) > 0.2
    assert mixed.sweep("f")[0] == "constant" and mixed.sweep("r")[0] == "two_sided"
    assert both.sweep("r")[0] == "constant"  # method_r None = the forward method


def test_two_sided_finds_a_reverse_peak_that_starts_on_a_tail():
    """A reverse sweep that starts on a decaying tail has no clean stretch before its peak:
    a line extrapolated from there creates a false peak (flagged), a line through both sides
    keeps the peak where it is."""
    E, i = layer_cv()
    ip = np.abs(i).max()
    bg = (1 - forward_mask(E)) * 2 * ip * np.exp((E - 0.4) / 0.08)
    ref = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0)
    lin = peaks.BaselineSpec("linear", window_f=(-0.38, -0.25), window_r=(0.25, 0.35))
    two = replace(lin, method_r="two_sided", after_r=(-0.38, -0.25))
    a = peaks.measure_cv(E, i + bg, 0.1, lin, smooth_V=0)
    b = peaks.measure_cv(E, i + bg, 0.1, two, smooth_V=0)
    assert "baseline window" in a["r_warning"] and "wrong sign" in a["r_warning"]
    assert b["r_Ep_V"] == pytest.approx(ref["r_Ep_V"], abs=0.002)
    assert "r_warning" not in b


def test_two_sided_recovers_a_peak_on_a_slope_with_automatic_windows():
    """Both windows automatic (2–15 % of the span from each end) on a sloping background."""
    E, i = layer_cv()
    bg = 3 * np.abs(i).max() * (E + 0.4)
    ref = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0)
    m = peaks.measure_cv(E, i + bg, 0.1, peaks.BaselineSpec("two_sided"), smooth_V=0)
    assert m["f_Ip_A"] == pytest.approx(ref["f_Ip_A"], rel=0.01)
    assert m["r_Ip_A"] == pytest.approx(ref["r_Ip_A"], rel=0.01)


def test_analysis_range_keeps_a_polynomial_off_a_second_wave():
    """A wave rising to the vertex pulls a polynomial baseline; cropping it out helps."""
    E, i = layer_cv()
    bg = forward_mask(E) * 10 * np.abs(i).max() * np.exp((E - 0.4) / 0.05)
    ref = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0)
    for method in ("modpoly", "imodpoly"):
        whole = peaks.measure_cv(E, i + bg, 0.1, peaks.BaselineSpec(method), smooth_V=0)
        crop = peaks.measure_cv(E, i + bg, 0.1, peaks.BaselineSpec(method, crop=(-0.4, 0.2)),
                                smooth_V=0)  # fmt: skip
        err_whole = abs(whole["f_Ip_A"] / ref["f_Ip_A"] - 1)
        err_crop = abs(crop["f_Ip_A"] / ref["f_Ip_A"] - 1)
        assert err_crop < 0.07 and err_crop < err_whole


def test_analysis_range_is_applied_after_the_sweeps_are_found():
    """Cropping each sweep after segmenting changes nothing far from the edges: no false
    vertex at the crop edge (cropping the whole CV first made one, with a spurious peak)."""
    E, i = layer_cv()
    whole = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0)
    crop = peaks.measure_cv(E, i, 0.1, peaks.BaselineSpec("none", crop=(-0.3, 0.3)),
                            smooth_V=0)  # fmt: skip
    for k in ("f_Ep_V", "f_Ip_A", "r_Ep_V", "r_Ip_A", "f_Ep_half_V", "f_tail"):
        assert crop[k] == pytest.approx(whole[k], rel=1e-9)
    assert "f_warning" not in crop and "r_warning" not in crop


def test_peak_next_to_the_analysis_range_edge_is_flagged():
    """A peak 15 mV from the crop edge is flagged as too close to it."""
    E, i = layer_cv()
    m = peaks.measure_cv(E, i, 0.1, peaks.BaselineSpec("none", crop=(-0.3, 0.015)), smooth_V=0)
    assert "analysis range's edge at 0.015 V" in m["f_warning"]


def test_a_result_that_moves_with_the_analysis_range_is_flagged():
    """imodpoly anchored on a crop edge 60 mV past the peak, where the wave is still at a
    third of its height: widening the range by 20 mV moves I_p by more than 10 %."""
    E, i = layer_cv()
    m = peaks.measure_cv(E, i, 0.1, peaks.BaselineSpec("imodpoly", crop=(-0.3, 0.06)),
                         smooth_V=0)  # fmt: skip
    assert m["f_status"] == "ok"
    assert "depends on the analysis range" in m["f_warning"]
    stable = peaks.measure_cv(E, i, 0.1, peaks.BaselineSpec("imodpoly", crop=(-0.35, 0.35)),
                              smooth_V=0)  # fmt: skip
    assert "f_warning" not in stable


def test_too_few_points_in_the_analysis_range_is_a_status():
    """A range holding almost no points gives a status, not an exception."""
    E, i = layer_cv()
    m = peaks.measure_cv(E, i, 0.1, peaks.BaselineSpec("none", crop=(0.0, 0.001)), smooth_V=0)
    assert m["f_status"].startswith("fewer than") and m["status"] == "missing peak"


def test_a_baseline_above_the_wave_is_flagged():
    """An offset of half the peak with no baseline: the peak still stands out, but its
    charge has the wrong sign and its tail is negative."""
    E, i = layer_cv()
    m = peaks.measure_cv(E, i - 0.5 * np.abs(i).max(), 0.1, NONE, smooth_V=0)
    assert m["f_status"] == "ok"
    assert "wrong sign" in m["f_warning"] and "negative tail" in m["f_warning"]


@pytest.mark.parametrize("noise, below, flagged", [
    (0.0, 0.01, True),  # no noise: any negative tail is the baseline's
    (0.01, 0.01, False),  # 1 % below with 1 % noise: within 3σ, noise may set its sign
    (0.01, 0.05, True),  # 5 % below with 1 % noise: past 3σ, the baseline crosses the wave
])  # fmt: skip
def test_negative_tail_is_flagged_only_past_three_sigma_of_the_noise(noise, below, flagged):
    """The tail is flagged below -3σ, σ = 1.4826·MAD of i - i_smooth, recorded
    as tail_noise = σ/|I_p|; an offset puts the tail `below` (fraction of I_p) zero."""
    E, i = layer_cv()
    ip = float(np.abs(i).max())
    clean = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0.004)
    off = (clean["f_tail"] + below) * clean["f_Ip_A"]
    noisy = i - off + noise * ip * np.random.default_rng(0).standard_normal(E.size)
    m = peaks.measure_cv(E, noisy, 0.1, NONE, smooth_V=0.004, detail=True)
    assert m["f_tail"] < 0
    assert ("negative tail" in m.get("f_warning", "")) is flagged
    assert m["f_tail_noise"] == pytest.approx(noise, rel=0.1, abs=1e-6)


@pytest.mark.parametrize(
    "spec",
    [
        peaks.BaselineSpec("linear", method_r="spline"),
        peaks.BaselineSpec("two_sided", after_f=(0.2, 0.1)),
        peaks.BaselineSpec("none", crop=(0.3, -0.3)),
        peaks.BaselineSpec("none", crop=(math.nan, 0.3)),
    ],
)
def test_invalid_per_sweep_specs_are_rejected(spec):
    """Unknown reverse method, reversed windows or ranges, NaN bounds."""
    with pytest.raises(ValueError):
        spec.validate()


def test_verdict_and_compare():
    """Thirds between the ideals, 'beyond' outside them, agreement over valid baselines."""
    ref = peaks.reference()
    lay, dif = ref["layer"]["Ep_half_V"], ref["diffusion"]["Ep_half_V"]
    at = {x: dif + x * (lay - dif) for x in (-0.5, 0.1, 0.5, 0.9, 1.5)}
    assert [peaks.verdict(at[x], "Ep_half_V", ref) for x in sorted(at)] == [
        "beyond diffusion", "diffusion", "between", "layer", "beyond layer"]  # fmt: skip
    assert peaks.verdict(math.nan, "Ep_half_V", ref) == ""
    # an ideal measured slightly past itself keeps its label (BEYOND_MARGIN)
    assert peaks.verdict(lay - 0.0007, "Ep_half_V", ref) == "layer"
    assert peaks.verdict(dif + 0.001, "Ep_half_V", ref) == "diffusion"
    c = peaks.compare({"a": 0.090, "b": 0.080, "c": 0.070, "d": math.nan}, "Ep_half_V", ref)
    assert c["conclusion"] == "beyond diffusion" and c["n_valid"] == 3
    assert c["min"] == 0.070 and c["max"] == 0.090
    c = peaks.compare({"a": 0.090, "b": lay, "c": 0.070}, "Ep_half_V", ref)
    assert c["conclusion"] == "depends on the baseline"
    c = peaks.compare({"a": 0.090, "b": math.nan}, "Ep_half_V", ref)
    assert c["conclusion"] == "fewer than 3 valid baselines"


# --- Regressions, per-sweep baselines -------------------------------------------------


def test_crop_edge_is_judged_on_the_recorded_potential():
    """With R_u the reported E_p is E - i·R_u; the crop is set on the recorded potential,
    so a peak recorded 15 mV from the edge is flagged although its corrected E_p is ~50 mV
    away."""
    E, i = langmuir_triangle()
    m = peaks.measure_cv(E, i, 0.1, peaks.BaselineSpec("none", crop=(-0.3, 0.015)),
                         Ru_ohm=5e4, smooth_V=0)  # fmt: skip
    assert m["f_Ep_V"] < -0.03  # corrected
    assert abs(m["f_Ep_recorded_V"]) < 0.002
    assert "analysis range's edge at 0.015 V" in m["f_warning"]


def test_compare_says_when_there_is_no_reference():
    """The diffusion tail is defined for n = 1 only: no verdict, not an empty one."""
    c = peaks.compare({"a": 0.1, "b": 0.12, "c": 0.11}, "tail", peaks.reference(2))
    assert c["conclusion"] == "no reference" and c["verdicts"] == {} and c["n_valid"] == 3


def test_crop_after_segmentation_with_smoothing_and_an_asymmetric_background():
    """A different background on each sweep (a current jump at the vertex) and smoothing:
    cropping each sweep after segmenting leaves the peaks as on the whole sweep."""
    E, i = layer_cv()
    ip = np.abs(i).max()
    fw = forward_mask(E)
    i = i + fw * 3 * ip - (1 - fw) * 2 * ip * (E + 0.4)
    spec = peaks.BaselineSpec("two_sided", window_f=(-0.38, -0.25), after_f=(0.25, 0.38),
                              window_r=(0.25, 0.38), after_r=(-0.38, -0.25))  # fmt: skip
    whole = peaks.measure_cv(E, i, 0.1, spec, smooth_V=0.004)
    crop = peaks.measure_cv(E, i, 0.1, replace(spec, crop=(-0.39, 0.39)), smooth_V=0.004)
    for k in ("f_Ep_V", "f_Ip_A", "r_Ep_V", "r_Ip_A"):
        assert crop[k] == pytest.approx(whole[k], rel=1e-6)


def test_verdict_just_inside_and_outside_its_bands():
    """Each band edge, 1e-6 of the interval to either side."""
    ref = peaks.reference()
    lay, dif = ref["layer"]["Ep_half_V"], ref["diffusion"]["Ep_half_V"]
    m = peaks.BEYOND_MARGIN
    for x, below, above in (
        (-m, "beyond diffusion", "diffusion"),
        (1 / 3, "diffusion", "between"),
        (2 / 3, "between", "layer"),
        (1 + m, "layer", "beyond layer"),
    ):
        for dx, want in ((-1e-6, below), (1e-6, above)):
            assert peaks.verdict(dif + (x + dx) * (lay - dif), "Ep_half_V", ref) == want


def ferrocene_cv(start, vertex, vertex2, v=0.1):
    """Nernstian oxidation of Red (1 mM, E⁰ = 0.4 V) on a programme with a second vertex."""
    wave = Waveform(technique="CV", E_start=start, E_vertex=vertex, E_vertex2=vertex2,
                    scan_rate_V_s=v)  # fmt: skip
    r = engine.run(Chemistry(E0=0.4, c_ox_mM=0.0, c_red_mM=1.0), Electrode(), wave)
    return r.potential, r.current


def test_three_segment_cv_reads_the_oxidation_and_the_reduction_after_it():
    """0 → -0.3 → 0.8 → 0 V, couple at 0.4 V: the first leg holds no wave, so the second
    (the oxidation) and the third (the reduction of what it made) are measured. On main the
    forward sweep was 0 → -0.3 V and the Fc⁺ reduction was never read."""
    m = peaks.measure_cv(*ferrocene_cv(0.0, -0.3, 0.8), 0.1, NONE, smooth_V=0)
    assert m["status"] == "ok" and m["sweeps"] == "2-3"
    assert m["f_Ip_A"] > 0 > m["r_Ip_A"]  # IUPAC: the oxidation first
    assert m["f_Ep_half_V"] == pytest.approx(REF["diffusion"]["Ep_half_V"], abs=1.5e-3)
    assert m["dEp_V"] == pytest.approx(REF["diffusion"]["dEp_V"], abs=2e-3)
    assert m["E_half_V"] == pytest.approx(0.4, abs=2e-3)
    # The mirror programme reads its first two legs, as before, and the same couple.
    mirror = peaks.measure_cv(*ferrocene_cv(0.0, 0.8, -0.3), 0.1, NONE, smooth_V=0)
    assert mirror["status"] == "ok" and mirror["sweeps"] == "1-2"
    for k in ("f_Ep_V", "r_Ep_V"):
        assert m[k] == pytest.approx(mirror[k], abs=1e-3)
    for k in ("f_Ip_A", "r_Ip_A"):
        assert m[k] == pytest.approx(mirror[k], rel=0.01)


def test_three_segment_crop_and_ohmic_correction_act_within_the_chosen_legs():
    """An analysis range that leaves out the first leg's potentials, and E - i·R_u, do not
    move the choice of legs: they are found on the recorded potential first."""
    E, i = ferrocene_cv(0.0, -0.3, 0.8)
    ref = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0)
    crop = peaks.measure_cv(E, i, 0.1, replace(NONE, crop=(0.1, 0.75)), smooth_V=0)
    assert crop["sweeps"] == "2-3" and crop["status"] == "ok"
    assert crop["dEp_V"] == pytest.approx(ref["dEp_V"], abs=1e-4)
    # An ohmic drop added to the recorded potential: E - i·R_u takes it out again.
    ru = 0.02 / np.abs(i[E > -0.25]).max()  # Ω giving 20 mV at the largest peak
    raw = peaks.measure_cv(E + i * ru, i, 0.1, NONE, smooth_V=0)
    fixed = peaks.measure_cv(E + i * ru, i, 0.1, NONE, Ru_ohm=ru, smooth_V=0)
    assert raw["sweeps"] == fixed["sweeps"] == "2-3"
    assert raw["dEp_V"] > ref["dEp_V"] + 0.01
    assert fixed["dEp_V"] == pytest.approx(ref["dEp_V"], abs=5e-4)


# ------------------------------------------------------------------ Wave ranges
def ee_cv(e1=0.2, e2=0.6, v=0.1):
    """Reversible EE (two one-electron oxidations, the EE template), well-separated E⁰."""
    from _drafts import blank

    from echemlab.mechanism import TEMPLATES

    spec = blank(TEMPLATES["EE"]())  # Nernstian: the shipped EE carries a finite k0
    for k, x in {"D.all": 1e-5, "ET1.E0": e1, "ET2.E0": e2}.items():
        spec = spec.with_value(k, x)  # test values, not literature
    wave = Waveform(technique="CV", E_start=-0.2, E_vertex=1.0, scan_rate_V_s=v)
    r = engine.run(spec, Electrode(geometry="planar", area_mm2=7.07), wave)
    return r.potential, r.current


@pytest.mark.parametrize("ranges", [None, [(-0.2, 0.4), (0.4, 1.0)]])
def test_two_waves_of_an_ee_give_two_nernstian_pairs(ranges):
    """A reversible EE with E⁰ 400 mV apart: two waves, found from the peaks or given, give
    two pairs, each with ΔE_p of Nernstian diffusion (57-59 mV, 1 mV of grid and
    switching-potential slack) and E₁/₂ within 2 mV of its E⁰."""
    E, i = ee_cv()
    rows = peaks.measure_waves(E, i, 0.1, [NONE, NONE], ranges, smooth_V=0)
    assert [r["wave"] for r in rows] == [1, 2]
    for r, e0 in zip(rows, (0.2, 0.6)):
        assert r["status"] == "ok" and r["pairing"] == "paired", r
        assert 0.056 <= r["dEp_V"] <= 0.060
        assert r["E_half_V"] == pytest.approx(e0, abs=2e-3)
        assert r["f_Ip_A"] > 0 > r["r_Ip_A"]
    # found ranges cut halfway between the waves and run to the ends of the sweeps
    found = peaks.auto_ranges(E, i, 0.1, 2, NONE, smooth_V=0)
    assert found[0][0] == pytest.approx(-0.2, abs=1e-3)
    assert found[0][1] == found[1][0] == pytest.approx(0.4, abs=5e-3)
    assert found[1][1] == pytest.approx(1.0, abs=1e-3)


def test_one_wave_is_measure_cv_unchanged():
    """One wave and no range: measure_waves returns measure_cv's row itself, plus the wave
    number and the pairing, for a layer, diffusion with a baseline and a crop."""
    cases = [
        (layer_cv(), 0.1, NONE),
        (diffusion_cv(0.1), 0.1, peaks.BaselineSpec()),
        (diffusion_cv(0.1), 0.1, peaks.BaselineSpec("linear", crop=(-0.25, 0.35))),
    ]
    for (E, i), v, spec in cases:
        want = peaks.measure_cv(E, i, v, spec)
        (got,) = peaks.measure_waves(E, i, v, [spec])
        assert got.pop("wave") == 1 and got.pop("wave_range_V") is None
        assert got.pop("pairing") == "paired"
        assert got.keys() == want.keys()
        for k, x in want.items():
            assert got[k] == x or (isinstance(x, float) and math.isnan(x) and math.isnan(got[k]))


def test_one_wave_over_two_says_the_pairing_is_ambiguous():
    """An EE measured as one wave pairs its most prominent peaks and says another peak
    shares the range; its numbers are measure_cv's."""
    E, i = ee_cv()
    (row,) = peaks.measure_waves(E, i, 0.1, [NONE], smooth_V=0)
    assert row["pairing"].startswith("ambiguous: another peak in the forward")


def test_overlapping_ranges_and_a_missing_partner_are_reported():
    """Two ranges over one wave say they overlap and found the same peak; a wave with a
    forward peak and none on the reverse sweep has a missing partner."""
    E, i = ee_cv()
    rows = peaks.measure_waves(E, i, 0.1, [NONE, NONE], [(-0.2, 0.4), (0.0, 0.42)],
                               smooth_V=0)  # fmt: skip
    for r, other in zip(rows, (2, 1)):
        assert f"range overlaps wave {other}" in r["pairing"]
        assert f"same forward peak as wave {other}" in r["pairing"]
        assert r["pairing"].startswith("ambiguous")
    # an irreversible-looking wave: the reverse current of the triangle removed
    E, i = langmuir_triangle()
    i = np.where(np.arange(E.size) > np.argmax(E), 0.0, i)
    (row,) = peaks.measure_waves(E, i, 0.1, [NONE], [(-0.4, 0.4)], smooth_V=0)
    assert row["pairing"] == "missing partner: no reverse peak"
    assert row["wave_range_V"] == (-0.4, 0.4)


def test_waves_not_found_is_a_status_per_wave():
    """Three waves asked of a two-wave CV with no ranges: every row says why."""
    E, i = ee_cv()
    rows = peaks.measure_waves(E, i, 0.1, [NONE] * 3, smooth_V=0)
    assert len(rows) == 3
    assert all(r["status"].startswith("waves not found: 2 peak(s)") for r in rows)
    with pytest.raises(ValueError, match="1 to 4 waves"):
        peaks.measure_waves(E, i, 0.1, [NONE] * 5)
    with pytest.raises(ValueError, match="one range"):
        peaks.measure_waves(E, i, 0.1, [NONE, NONE], [None])
    with pytest.raises(ValueError, match="outside the analysis range"):
        peaks.with_range(replace(NONE, crop=(0.5, 0.9)), (-0.2, 0.3))


def test_symmetric_programme_reads_the_pair_the_user_chooses():
    """0 → -0.5 → 0.5 → 0 V, wave at 0.25 V: the potential cannot tell, sweep_pair reads
    legs 1-2 (no forward wave). pair=2 reads 2-3, the oxidation and its reduction, with the
    numbers of the same couple on a plain two-segment scan."""
    wave = Waveform(technique="CV", E_start=0.0, E_vertex=-0.5, E_vertex2=0.5,
                    scan_rate_V_s=0.1)  # fmt: skip
    r = engine.run(Chemistry(E0=0.25, c_ox_mM=0.0, c_red_mM=1.0), Electrode(), wave)
    auto = peaks.measure_cv(r.potential, r.current, 0.1, NONE, smooth_V=0)
    assert auto["sweeps"] == "1-2" and auto.get("f_status") != "ok"
    chosen = peaks.measure_cv(r.potential, r.current, 0.1, NONE, smooth_V=0, pair=2)
    assert chosen["sweeps"] == "2-3" and chosen["status"] == "ok"
    assert chosen["f_Ip_A"] > 0 > chosen["r_Ip_A"]
    assert chosen["E_half_V"] == pytest.approx(0.25, abs=2e-3)
    assert chosen["dEp_V"] == pytest.approx(REF["diffusion"]["dEp_V"], abs=2e-3)
    # pair=1 is the automatic choice here; a pair the file lacks is a status
    one = peaks.measure_cv(r.potential, r.current, 0.1, NONE, smooth_V=0, pair=1)
    assert one["sweeps"] == "1-2" and one.get("f_status") == auto.get("f_status")
    gone = peaks.measure_cv(r.potential, r.current, 0.1, NONE, smooth_V=0, pair=3)
    assert gone["status"] == "no segments 3-4 in this file (it has 3)"
    # the automatic pair of a three-segment scan is one of the explicit ones
    E, i = ferrocene_cv(0.0, -0.3, 0.8)
    a = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0)
    b = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0, pair=2)
    assert a["sweeps"] == b["sweeps"] == "2-3"
    assert (a["f_Ep_V"], a["r_Ep_V"]) == (b["f_Ep_V"], b["r_Ep_V"])


def test_two_point_baseline_recovers_a_peak_on_a_sloping_background():
    """A line through two potentials on either side of the wave takes out a linear
    background exactly (layer peak, 1 % on I_p); automatic points fall in the automatic
    windows; a point outside the sweep is an error, one on the wave is flagged."""
    E, i = layer_cv()
    true = peaks.measure_cv(E, i, 0.1, NONE, smooth_V=0)
    ip = abs(true["f_Ip_A"])
    up = np.gradient(E) > 0
    bg = 0.3 * ip * (1 + E / 0.4) + np.where(up, 0.2, -0.2) * ip
    spec = peaks.BaselineSpec("two_point", points_f=(-0.35, 0.35), points_r=(-0.35, 0.35))
    m = peaks.measure_cv(E, i + bg, 0.1, spec, smooth_V=0)
    assert m["f_Ip_A"] == pytest.approx(true["f_Ip_A"], rel=0.01)
    assert m["r_Ip_A"] == pytest.approx(true["r_Ip_A"], rel=0.01)
    assert m["f_Ep_V"] == pytest.approx(true["f_Ep_V"], abs=1e-3)
    assert not m.get("f_warning") and not m.get("r_warning")
    auto = peaks.measure_cv(E, i + bg, 0.1, peaks.BaselineSpec("two_point"), smooth_V=0)
    assert auto["f_Ip_A"] == pytest.approx(true["f_Ip_A"], rel=0.02)
    lo, hi = peaks.auto_points(np.linspace(-0.4, 0.4, 9), 1.0)
    assert lo == pytest.approx(-0.4 + 0.085 * 0.8) and hi == pytest.approx(0.4 - 0.085 * 0.8)
    with pytest.raises(ValueError, match="outside the sweep"):
        peaks.measure_cv(E, i, 0.1, replace(spec, points_f=(-0.5, 0.3)), smooth_V=0)
    near = peaks.measure_cv(E, i, 0.1, replace(spec, points_f=(-0.3, 0.01)), smooth_V=0)
    assert "baseline point at 0.010 V" in near["f_warning"]
    for bad in ((0.1, 0.1), (0.2, 0.1), (math.nan, 0.1)):
        with pytest.raises(ValueError, match="lower < upper"):
            peaks.BaselineSpec("two_point", points_f=bad).validate()


def test_found_ranges_are_on_the_recorded_potential_with_ru():
    """With E − i·R_u on, the found ranges are still cut on the
    recorded potential (the axis the ranges crop): the outer edges are the recorded ends,
    the cut as without the correction, and each E₁/₂ is back at its E⁰."""
    E, i = ee_cv()
    ru = 0.03 / np.abs(i).max()  # Ω giving 30 mV at the largest current
    rec = E + i * ru
    rows = peaks.measure_waves(rec, i, 0.1, [NONE, NONE], Ru_ohm=ru, smooth_V=0)
    found = peaks.auto_ranges(rec, i, 0.1, 2, NONE, ru, smooth_V=0)
    assert [r["wave_range_V"] for r in rows] == found
    assert found[0][0] == pytest.approx(rec.min()) and found[1][1] == pytest.approx(rec.max())
    assert found[0][1] == pytest.approx(0.4, abs=5e-3)  # ±i·R_u of the pair cancels
    for r, e0 in zip(rows, (0.2, 0.6)):
        assert r["E_half_V"] == pytest.approx(e0, abs=2e-3)


def test_a_given_range_is_measured_when_the_others_cannot_be_found():
    """A wave with its own range is measured even when the ranges
    left empty cannot be found; only those waves carry the status."""
    E, i = langmuir_triangle()
    one, two = peaks.measure_waves(E, i, 0.1, [NONE, NONE], [(-0.4, 0.4), None], smooth_V=0)
    assert one["status"] == "ok" and one["pairing"] == "paired"
    assert two["status"].startswith("waves not found") and two["wave_range_V"] is None


def test_found_ranges_read_the_baseline_on_the_corrected_axis():
    """With R_u on, a two-point baseline's potentials are on
    E − i·R_u, also while the ranges are found; the cuts still land on recorded E. An
    anodic offset shifts the corrected sweep 50 mV below the recorded one, so a point
    20 mV below the recorded start is inside the corrected sweep only."""
    E, i = ee_cv()
    offset = np.abs(i).max()
    ru = 0.05 / offset
    i = i + offset
    lo = float(E.min()) - 0.02
    spec = peaks.BaselineSpec("two_point", points_f=(lo, 0.9), points_r=(lo, 0.9))
    with pytest.raises(ValueError, match="outside the sweep"):
        peaks.measure_cv(E, i, 0.1, spec, smooth_V=0)  # on the recorded axis it is out
    found = peaks.auto_ranges(E, i, 0.1, 2, spec, ru, smooth_V=0)
    assert not isinstance(found, str)
    assert found[0][0] == pytest.approx(E.min()) and found[1][1] == pytest.approx(E.max())


def test_a_given_range_is_measured_when_finding_the_others_raises():
    """A baseline error while finding the empty ranges does not
    discard a wave with its own range and a valid baseline."""
    E, i = langmuir_triangle()
    bad = peaks.BaselineSpec("two_point", points_f=(-0.9, 0.3))  # outside the sweep
    one, two = peaks.measure_waves(E, i, 0.1, [bad, NONE], [None, (-0.4, 0.4)], smooth_V=0)
    assert one["status"].startswith("waves not found: the baseline point -0.900 V")
    assert two["status"] == "ok" and two["pairing"] == "paired"
