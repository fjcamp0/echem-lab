"""Scientific axis ticks only when the numbers are awkward.

The rule (display.axis_notation) at its thresholds, then every chart builder of the app:
the chosen format reaches the Altair spec for an awkward range and stays out of it for a
comfortable one; then the exported figure (matplotlib) follows the same rule.
"""

import math

import numpy as np
import pandas as pd
import pytest

from app_parts import display as dsp
from app_parts import figures

SCI, DEC = dsp.SCIENTIFIC, dsp.DECIMAL
IUPAC = dsp.Display()


# ------------------------------------------------------------------ the rule
@pytest.mark.parametrize(
    ("values", "expected"),
    [
        ([0.5, 50.0], DEC),  # µA bench range: decimal
        ([-0.4, 0.8], DEC),  # a potential window in V
        ([1e-3], DEC),  # the lower threshold itself is decimal
        ([0.99e-3], SCI),  # just below it
        ([9999.0], DEC),  # just below the upper threshold
        ([1e4], SCI),  # the upper threshold itself is scientific
        ([2e-10, 1e-10], SCI),  # Γ in mol/cm²
        ([-5e4, 3.0], SCI),  # mixed signs: the largest |value| decides
        ([-2e-4, 1e-4], SCI),
        ([0.0, 0.0], DEC),  # all zeros: nothing to decide on
        ([], DEC),
        ([0.0, 5e-4], SCI),  # exact zeros ignored
        ([math.nan, 2.0, math.inf, -math.inf], DEC),  # NaN and inf dropped
        ([math.nan, 3e-5], SCI),
        ([math.nan], DEC),
    ],
)
def test_axis_notation_at_the_thresholds(values, expected):
    """Just inside and outside 1e-3 and 1e4, zeros, signs, NaN and inf."""
    assert dsp.axis_notation(values) == expected


def test_axis_notation_is_per_axis_not_per_point():
    """One small point on a decimal axis does not make it scientific."""
    assert dsp.axis_notation([1e-9, 0.5, 2.0]) == DEC


def test_axis_kw_only_when_scientific():
    """Decimal adds nothing (Vega's own ticks); scientific adds the format."""
    assert dsp.axis_kw([0.5, 50]) == {}
    kw = dsp.axis_kw([1e-10])
    assert kw["axis"].to_dict() == {"format": dsp.SCI_FORMAT}


def test_sci_format_is_trimmed_d3():
    """Readable ticks: trailing zeros trimmed (~), at most three significant figures."""
    assert dsp.SCI_FORMAT == ".2~e"


# ------------------------------------------------------------------ Altair spec helpers
def _formats(spec, channel: str) -> list:
    """The axis format of every encoding of `channel` in a (layered, concatenated) spec;
    None where an encoding sets none."""
    out = []
    if isinstance(spec, dict):
        enc = spec.get("encoding", {})
        if channel in enc and isinstance(enc[channel], dict) and "field" in enc[channel]:
            out.append((enc[channel].get("axis") or {}).get("format"))
        for key in ("layer", "hconcat", "vconcat", "concat"):
            for sub in spec.get(key, []):
                out += _formats(sub, channel)
    return out


def _assert_format(chart, channel: str, scientific: bool) -> None:
    """Every encoding of the channel carries the scientific format, or none does."""
    found = _formats(chart.to_dict(), channel)
    assert found, f"no {channel} encoding"
    if scientific:
        assert set(found) == {dsp.SCI_FORMAT}, found
    else:
        assert set(found) == {None}, found


def _cv(scale: float) -> pd.DataFrame:
    """A CV-like loop with current amplitude `scale` in A."""
    E = np.r_[np.linspace(-0.2, 0.6, 60), np.linspace(0.6, -0.2, 60)]
    return pd.DataFrame({"potential_V": E, "current_A": scale * np.sin(np.arange(E.size) / 9)})


# A current the SI prefixes cannot bring under 1e4 (the largest prefix is none, A), and one
# they show as 1–1000 µA: awkward and comfortable once in the displayed unit.
AWKWARD_A, COMFORT_A = 5e4, 2e-5


# ------------------------------------------------------------------ chart builders
@pytest.mark.parametrize(("scale", "sci"), [(AWKWARD_A, True), (COMFORT_A, False)])
def test_curve_chart(scale, sci):
    """Simulate's curve (and the mixed form's parts)."""
    chart = dsp.curve_chart(_cv(scale), "potential_V", "current_A", display=IUPAC)
    _assert_format(chart, "y", sci)
    _assert_format(chart, "x", False)


@pytest.mark.parametrize(("conc", "sci"), [(2e-4, True), (1.0, False)])
def test_profile_chart(conc, sci):
    """Concentration profile of Simulate and the mixed form."""
    prof = pd.DataFrame({"x_um": np.linspace(0, 50, 20), "c_mM": np.linspace(0, conc, 20),
                         "species": "A"})  # fmt: skip
    chart = dsp.profile_chart(prof)
    _assert_format(chart, "y", sci)
    _assert_format(chart, "x", False)


@pytest.mark.parametrize(("gamma", "sci"), [(1e-10, True), (0.5, False)])
def test_coverage_chart(gamma, sci):
    """Mixed form coverages: Γ ~1e-10 mol/cm² is the everyday awkward case."""
    from app_parts.mixed_form import coverage_chart

    gam = pd.DataFrame({"time_s": np.linspace(0, 8, 10), "state": "O",
                        "Γ (mol/cm²)": np.linspace(gamma, gamma / 2, 10)})  # fmt: skip
    _assert_format(coverage_chart(gam), "y", sci)


def _working_frame(scale: float) -> pd.DataFrame:
    """working_plot.chart_frame's columns for one file, two segments."""
    df = _cv(scale)
    n = len(df)
    return df.assign(file="a.txt", segment=np.r_[np.ones(n // 2), 2 * np.ones(n - n // 2)],
                     sweep=["forward"] * (n // 2) + ["reverse"] * (n - n // 2),
                     fitted=True, run=1).reset_index(names="idx")  # fmt: skip


@pytest.mark.parametrize(("scale", "sci"), [(AWKWARD_A, True), (COMFORT_A, False)])
def test_working_chart(scale, sci):
    """Fit data working plot: every layer (bands, baselines, marks, labels) agrees."""
    from app_parts.working_plot import working_chart

    marks = pd.DataFrame({"E": [0.3], "I": [scale / 2], "peak": ["Ep"]})
    diag = pd.DataFrame({"E": [0.0, 0.5], "I": [0.0, scale / 4], "what": "baseline",
                         "sweep": "forward"}).reset_index(names="idx")  # fmt: skip
    chart = working_chart(_working_frame(scale), ["a.txt"], IUPAC, {1: (0.0, 0.4)}, "a.txt",
                          [diag], [("baseline", 0.1)], False, {1: [(0.5, 0.6)]},
                          (np.array([0.0, 0.5]), np.array([0.0, scale / 3])), marks)  # fmt: skip
    _assert_format(chart, "y", sci)
    _assert_format(chart, "x", False)


@pytest.mark.parametrize(("resid", "sci"), [(1e-7, True), (2.0, False)])
def test_residual_chart(resid, sci):
    """Residuals in the frame's own unit: 1e-7 (A, as the CA fit hands them over when
    tiny) is awkward, 2 (µA) is not; both layers' x and the zero line agree."""
    from app_parts.fit_cv import residual_chart

    frame = _cv(resid).rename(columns={"current_A": "r"}).assign(file="a.txt")
    frame = frame.assign(in_window=frame.index > 20).reset_index(names="idx")
    chart = residual_chart(frame, "potential_V", "E", "r", "r", ["a.txt"], (0.0, 0.4))
    _assert_format(chart, "y", sci)
    _assert_format(chart, "x", False)


@pytest.mark.parametrize(("scale", "sci"), [(AWKWARD_A, True), (COMFORT_A, False)])
def test_overlay_chart(scale, sci):
    """Fit results overlay, measured points and fit lines."""
    from app_parts.fit_cv import overlay_chart

    df = pd.concat([_cv(scale).assign(curve=c) for c in ("measured", "fit")])
    df = df.assign(file="a.txt", scan_rate_V_s=0.1).reset_index(drop=True)
    plotted, unit = dsp.scaled_currents(df.reset_index(names="idx"), ["current_A"], IUPAC)
    chart = overlay_chart(plotted, ["a.txt"], unit, IUPAC)
    _assert_format(chart, "y", sci)
    _assert_format(chart, "x", False)


@pytest.mark.parametrize(("scale", "sci"), [(AWKWARD_A, True), (COMFORT_A, False)])
def test_peak_cv_chart(scale, sci):
    """Peaks panel: one curve with baselines, crop band and peak marks."""
    from app_parts.peaks_panel import peak_cv_chart

    df = _cv(scale)
    E, i = df["potential_V"].to_numpy()[:60], df["current_A"].to_numpy()[:60]
    row = {"f_E": E, "f_I": i, "f_I_smooth": i, "f_base": 0 * i, "f_status": "ok",
           "f_Ep_V": 0.2, "f_Ip_A": scale / 2}  # fmt: skip
    chart = peak_cv_chart(row, crop=(0.0, 0.4))
    _assert_format(chart, "y", sci)
    _assert_format(chart, "x", False)


@pytest.mark.parametrize(("v0", "sci"), [(1e-5, True), (0.01, False)])
def test_diagnostic_charts_scan_rate_axis(v0, sci):
    """Scan rates of 10–270 µV/s are awkward in V/s; 10–270 mV/s are not."""
    from app_parts.peaks_panel import diagnostic_charts

    rows = [{"status": "ok", "f_status": "ok", "source": "data", "file": f"{k}.txt",
             "v_Vs": v0 * 3**k, "f_Ip_A": 1e-6 * (k + 1), "f_Q_C": 1e-7, "dEp_V": 0.06,
             "f_Ep_half_V": 0.057, "f_tail": 0.4, "f_Ep_V": 0.25, "r_Ep_V": 0.19}
            for k in range(4)]  # fmt: skip
    chart = diagnostic_charts(rows, 1)
    _assert_format(chart, "x", sci)


def test_series_curves_chart():
    """Series overlay of the swept curves."""
    from app_parts.series_tab import curves_chart

    for scale, sci in ((AWKWARD_A, True), (COMFORT_A, False)):
        thin, unit = dsp.scaled_currents(_cv(scale).assign(k="1").reset_index(names="idx"),
                                         ["current_A"], IUPAC)  # fmt: skip
        chart = curves_chart(thin, "potential_V", "k", ["1"], unit, IUPAC)
        _assert_format(chart, "y", sci)
        _assert_format(chart, "x", False)


@pytest.mark.parametrize("lines", [False, True])
def test_series_diagnostic_chart(lines):
    """Series diagnostic plot, points or transients."""
    from app_parts.series_tab import diagnostic_chart

    pts = pd.DataFrame({"x": [1e-4, 2e-4, 4e-4], "y": [1.0, 2.0, 3.0], "series": "forward"})
    chart = diagnostic_chart(pts, "v / V s⁻¹", "|ip| / µA", lines)
    _assert_format(chart, "x", True)
    _assert_format(chart, "y", False)


# ------------------------------------------------------------------ exported figures
def test_exported_figure_uses_math_text_scientific_ticks_for_na_in_amperes():
    """nA-scale data shown in A (a residual frame handed over unscaled): ×10⁻⁹ in math
    text on the exported axis, as the screen shows 1e-9 ticks."""
    from matplotlib.ticker import ScalarFormatter

    frame = _cv(3e-9).rename(columns={"current_A": "r"}).assign(file="a.txt")
    frame = frame.reset_index(names="idx")
    fig = figures.residual_figure(frame, "potential_V", "E / V", "r", "r / A", ["a.txt"])
    figures.to_bytes(fig, "SVG")  # draws, so the offset text exists
    ax = fig.axes[0]
    fmt = ax.yaxis.get_major_formatter()
    assert isinstance(fmt, ScalarFormatter) and fmt.get_useMathText()
    assert "10^{\u22129}" in ax.yaxis.get_offset_text().get_text()
    # The potential axis stays decimal: no multiplier
    assert ax.xaxis.get_offset_text().get_text() == ""


def test_exported_figure_stays_decimal_for_a_comfortable_range():
    """µA on the axis (the current as the Simulate figure scales it): no multiplier."""
    fig = figures.simulate_figure(_cv(2e-5), "potential_V", IUPAC)
    figures.to_bytes(fig, "SVG")
    ax = fig.axes[0]
    assert ax.yaxis.get_offset_text().get_text() == ""
    labels = [t.get_text() for t in ax.get_yticklabels()]
    assert labels and not any("$" in x or "e" in x for x in labels)  # plain decimals


def test_exported_figure_follows_the_screen_for_awkward_currents():
    """A current the prefixes cannot bring under 1e4 A: scientific on both sides."""
    df = _cv(AWKWARD_A)
    fig = figures.simulate_figure(df, "potential_V", IUPAC)
    figures.to_bytes(fig, "SVG")
    assert "10^{4}" in fig.axes[0].yaxis.get_offset_text().get_text()
    _assert_format(dsp.curve_chart(df, "potential_V", "current_A", display=IUPAC), "y", True)


# ------------------------------------------------------------------ regressions
def test_decimal_export_has_no_multiplier_or_offset():
    """A narrow range near 0.5 is decimal by the rule; matplotlib alone would put an
    offset or a multiplier on it, which the screen never shows."""
    frame = pd.DataFrame({"potential_V": np.linspace(0.5, 0.5 + 1e-6, 50),
                          "r": np.linspace(0.5, 0.5 + 2e-7, 50), "file": "a.txt"})  # fmt: skip
    frame = frame.reset_index(names="idx")
    fig = figures.residual_figure(frame, "potential_V", "E / V", "r", "r", ["a.txt"])
    figures.to_bytes(fig, "SVG")
    for axis in (fig.axes[0].xaxis, fig.axes[0].yaxis):
        assert axis.get_offset_text().get_text() == ""


def test_series_screen_decides_on_every_point():
    """Thinning drops the one point at 1e4 s; the screen still decides from every
    point, as the exported figure does."""
    from app_parts.series_tab import curves_chart

    t = np.linspace(0, 1e4, 801)
    thin = pd.DataFrame({"time_s": t[:-1:4], "current_A": np.ones(200), "k": "1"})
    thin = thin.reset_index(names="idx")
    assert dsp.axis_notation(thin["time_s"]) == DEC
    chart = curves_chart(thin, "time_s", "k", ["1"], "µA", IUPAC, (t, np.ones_like(t)))
    _assert_format(chart, "x", True)
    fig = figures.series_figure(pd.DataFrame({"time_s": t, "current_A": 1e-6, "value": 1.0}),
                                "time_s", "k", IUPAC)  # fmt: skip
    figures.to_bytes(fig, "SVG")
    assert "10^{4}" in fig.axes[0].xaxis.get_offset_text().get_text()


def test_working_plot_layers_count_in_the_decision():
    """A background preview far above the curves' range decides the shared y axis."""
    from app_parts.working_plot import working_chart

    frame = _working_frame(COMFORT_A)
    big = (np.array([0.0, 0.5]), np.array([0.0, 1e3]))  # 1e3 A = 5e7 µA on the axis
    chart = working_chart(frame, ["a.txt"], IUPAC, {}, None, [], [], False, None, big, None)
    _assert_format(chart, "y", True)


def test_diagnostic_reference_rules_count_in_the_decision():
    """Tiny measured widths beside the ideal lines (~57 mV) stay decimal."""
    from app_parts.peaks_panel import diagnostic_charts

    rows = [{"status": "ok", "f_status": "ok", "source": "data", "file": f"{k}.txt",
             "v_Vs": 0.01 * 3**k, "f_Ip_A": 1e-6 * (k + 1), "f_Q_C": 1e-7, "dEp_V": 0.06,
             "f_Ep_half_V": 1e-7, "f_tail": 0.4, "f_Ep_V": 0.25, "r_Ep_V": 0.19}
            for k in range(4)]  # fmt: skip
    spec = diagnostic_charts(rows, 1).to_dict()
    half = spec["vconcat"][1]["hconcat"][1]
    assert set(_formats(half, "y")) == {None}


def test_series_tick_values_survive_real_thinning():
    """series_screen_frame's real thinning drops the 1e4 s end point;
    tick_values keeps it, so screen and export agree."""
    from app_parts.series_tab import curves_chart, series_screen_frame, tick_values

    t = np.linspace(0, 1e4, 4001)
    curves = pd.DataFrame({"time_s": t, "current_A": 2e-6 * np.ones_like(t), "value": 1.0})
    thin, unit, order = series_screen_frame(curves, "k", IUPAC)
    assert thin["time_s"].max() < dsp.SCI_HIGH  # the thinned frame alone would say decimal
    chart = curves_chart(thin, "time_s", "k", order, unit, IUPAC, tick_values(curves, "time_s"))
    _assert_format(chart, "x", True)
    _assert_format(chart, "y", False)


@pytest.mark.parametrize("layer", ["window", "bg_window", "rule", "diag", "marks"])
def test_each_working_plot_layer_counts(layer):
    """Each auxiliary layer alone can decide the shared axis."""
    from app_parts.working_plot import working_chart

    far = 2e4  # V on x, or (×factor) A on y: past SCI_HIGH
    frame = _working_frame(COMFORT_A)
    factor = dsp.si_scale(frame[["current_A"]].to_numpy(), "A")[1]
    kw = {"windows": {}, "diag": [], "rules": [], "bg": None, "marks": None}
    channel = "x"
    if layer == "window":
        kw["windows"] = {1: (0.0, far)}
    elif layer == "bg_window":
        kw["bg"] = {1: [(0.0, far)]}
    elif layer == "rule":
        kw["rules"] = [("baseline", far)]
    elif layer == "diag":
        channel = "y"
        kw["diag"] = [
            pd.DataFrame(
                {"E": [0.0, 0.5], "I": [0.0, far * factor], "what": "b", "sweep": "forward"}
            ).reset_index(names="idx")
        ]
    else:
        channel = "y"
        kw["marks"] = pd.DataFrame({"E": [0.3], "I": [far * factor], "peak": ["Ep"]})
    chart = working_chart(frame, ["a.txt"], IUPAC, kw["windows"], None, kw["diag"],
                          kw["rules"], False, kw["bg"], None, kw["marks"])  # fmt: skip
    _assert_format(chart, channel, True)


@pytest.mark.parametrize("layer", ["crop", "marks"])
def test_peak_cv_crop_and_marks_count(layer):
    """The crop band (x) or a peak mark (y) alone can decide the axis."""
    from app_parts.peaks_panel import peak_cv_chart

    df = _cv(COMFORT_A)
    E, i = df["potential_V"].to_numpy()[:60], df["current_A"].to_numpy()[:60]
    row = {"f_E": E, "f_I": i, "f_I_smooth": i, "f_base": 0 * i}
    if layer == "marks":
        row |= {"f_status": "ok", "f_Ep_V": 0.2, "f_Ip_A": 1e5}  # far above the µA curve
        _assert_format(peak_cv_chart(row), "y", True)
    else:
        _assert_format(peak_cv_chart(row, crop=(0.0, 2e4)), "x", True)
