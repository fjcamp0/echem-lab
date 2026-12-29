"""Segments of a CV and the choice of which ones (and which part of each) a fit uses."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from echemlab import deltaep, fit, io
from echemlab.params import Chemistry, Electrode, Waveform

PLANAR = Electrode(geometry="planar", area_mm2=7.07)
SERIES = Path(__file__).resolve().parents[1] / "examples" / "synthetic_scan_rate_series"
# examples/synthetic_scan_rate_series/README.md
TRUTH = {"k0_cm_s": 3.0e-3, "D_cm2_s": 6.5e-6}


def _legs(*vertices: float, step: float = 0.002) -> np.ndarray:
    """A piecewise-linear potential through the given vertices, `step` V apart."""
    parts = []
    for a, b in zip(vertices[:-1], vertices[1:]):
        n = int(round(abs(b - a) / step))
        parts.append(np.linspace(a, b, n + 1)[1:] if parts else np.linspace(a, b, n + 1))
    return np.concatenate(parts)


def test_segments_are_numbered_in_recording_order_with_the_partial_first_one():
    """0 → -0.3 → 0.8 → 0 V has three segments; their turns are sweep_pair's, and each
    point belongs to one segment, a turn to the segment it closes."""
    E = _legs(0.0, -0.3, 0.8, 0.0)
    bounds = deltaep.segment_bounds(E)
    assert len(bounds) == 3
    assert [round(E[a], 3) for a, _ in bounds] == [0.0, -0.3, 0.8]
    assert [round(E[b], 3) for _, b in bounds] == [-0.3, 0.8, 0.0]
    k_s, k_v, k_e, _ = deltaep.sweep_pair(E)  # the peaks code reads legs 2-3 here
    assert (k_s, k_v) == bounds[1] and k_e == bounds[2][1]
    seg = deltaep.segment_index(E)
    assert seg.min() == 1 and seg.max() == 3 and np.all(np.diff(seg) >= 0)
    assert seg[bounds[0][1]] == 1 and seg[bounds[0][1] + 1] == 2  # the turn closes leg 1
    # two segments, an LSV, two cycles, and a potential that does not move
    assert len(deltaep.segment_bounds(_legs(0.6, -0.2, 0.6))) == 2
    assert len(deltaep.segment_bounds(_legs(-0.2, 0.6))) == 1
    assert len(deltaep.segment_bounds(_legs(0.6, -0.2, 0.6, -0.2, 0.6))) == 4
    assert deltaep.segment_bounds(np.zeros(20)) == [(0, 19)]
    assert deltaep.segment_bounds(np.array([])) == []


def test_mask_keeps_the_old_single_window_and_follows_segments_and_windows():
    """The old single window is 'every segment, same window'; a choice of segments and a
    window per segment select exactly their points; bad choices are refused."""
    E = _legs(0.6, -0.2, 0.6)
    seg = deltaep.segment_index(E)
    old = (E >= -0.1) & (E <= 0.5)
    np.testing.assert_array_equal(fit.fit_mask("x", E, seg, window=(0.5, -0.1)), old)
    both = {1: (-0.1, 0.5), 2: (-0.1, 0.5)}
    np.testing.assert_array_equal(fit.fit_mask("x", E, seg, windows=both), old)
    np.testing.assert_array_equal(fit.fit_mask("x", E, seg, segments=(2,)), seg == 2)
    w = fit.fit_mask("x", E, seg, segments=(1, 2), windows={1: (0.0, 0.3)})
    np.testing.assert_array_equal(w, ((seg == 1) & (E >= 0.0) & (E <= 0.3)) | (seg == 2))
    # a window of a segment left out changes nothing
    np.testing.assert_array_equal(
        fit.fit_mask("x", E, seg, segments=(2,), windows={1: (0.0, 0.3)}), seg == 2
    )
    with pytest.raises(ValueError, match="segment 3 not in this sweep, which has 2"):
        fit.fit_mask("x", E, seg, segments=(3,))
    with pytest.raises(ValueError, match="no segment chosen"):
        fit.fit_mask("x", E, seg, segments=())
    with pytest.raises(ValueError, match="fewer than 10 points to fit"):
        fit.fit_mask("x", E, seg, windows={1: (0.0, 0.001), 2: (0.0, 0.001)})
    with pytest.raises(ValueError, match="two different finite potentials"):
        fit.fit_mask("x", E, seg, windows={1: (0.2, 0.2)})
    with pytest.raises(ValueError, match="numbered 1, 2"):
        fit.fit_mask("x", E, seg, segments=(1.5,))
    assert fit.describe_choice((2,), {2: (0.4, 0.1)}) == "segment 2; segment 2 in [0.1, 0.4] V"


def _example(names: list[str]) -> list[fit.Sweep]:
    """Files of the shipped synthetic series as Sweeps (µA column, rate in the header)."""
    out = []
    for name in names:
        raw = (SERIES / name).read_bytes()
        df = io.read_numeric_table(raw)
        rate, _ = io.detect_scan_rate(raw, name, None, df.iloc[:, 0].to_numpy(float))
        wave = Waveform(technique="CV", E_start=0.6, E_vertex=-0.2, scan_rate_V_s=rate)
        out.append(fit.Sweep(name, df.iloc[:, 0].to_numpy(float),
                             df.iloc[:, 1].to_numpy(float) * 1e-6, wave))  # fmt: skip
    return out


@pytest.mark.slow
@pytest.mark.parametrize("segments", [(1,), (2,), None])
def test_forward_reverse_or_both_recover_the_example_values(segments):
    """The synthetic series fitted on its forward sweeps, its reverse ones or both gives the
    README's k⁰ and D within the 2 % of the fit-window test, and counts only the points it
    fitted (n_points, the degrees of freedom of the ±1σ)."""
    sweeps = [replace(s, segments=segments)
              for s in _example(["ferro_50mVs.txt", "ferro_500mVs.txt"])]  # fmt: skip
    start = Chemistry(kinetics="butler_volmer", E0=0.22, k0_cm_s=1e-2,
                      D_ox_cm2_s=5e-6, D_red_cm2_s=5e-6)  # fmt: skip
    out = fit.fit_sweeps(sweeps, start, PLANAR, ["k0_cm_s", "D_cm2_s", "Cdl_uF"], workers=1)
    assert out.success
    for key, true in TRUTH.items():
        assert out.values[key] == pytest.approx(true, rel=0.02), key
    for sf in out.sweeps:
        chosen = (1, 2) if segments is None else segments
        np.testing.assert_array_equal(sf.fitted, np.isin(sf.segment, chosen))
        assert sf.n_points == int(sf.fitted.sum())
    assert out.n_points == sum(sf.n_points for sf in out.sweeps)
    if segments is not None:  # about half the points of each file
        assert 0.4 < out.n_points / sum(sf.segment.size for sf in out.sweeps) < 0.6


def test_old_single_window_gives_the_same_fit_as_before():
    """Sweep.window alone (the API, fit.yaml and sessions) is unchanged: equal
    to a window per segment holding it, point for point."""
    (sw,) = _example(["ferro_100mVs.txt"])
    start = Chemistry(E0=0.22, D_ox_cm2_s=6.5e-6, D_red_cm2_s=6.5e-6)
    old = fit.fit_sweeps([replace(sw, window=(-0.1, 0.5))], start, PLANAR, ["Cdl_uF"])
    new = fit.fit_sweeps([replace(sw, windows={1: (-0.1, 0.5), 2: (-0.1, 0.5)})], start,
                         PLANAR, ["Cdl_uF"])  # fmt: skip
    assert old.n_points == new.n_points == int(old.sweeps[0].fitted.sum())
    assert old.sweeps[0].cdl_uF == new.sweeps[0].cdl_uF and old.r2 == new.r2
    E = old.sweeps[0].potential
    np.testing.assert_array_equal(old.sweeps[0].fitted, (E >= -0.1) & (E <= 0.5))
