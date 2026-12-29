"""Publication figures: fixed style, titles from display.py, data untouched."""

import io
import json
import xml.etree.ElementTree as ET

import numpy as np
import pandas as pd
import pytest

from app_parts import display as dsp
from app_parts import figures
from app_parts.display import FILE_DASHES, FILE_PALETTE

SVG_NS = "{http://www.w3.org/2000/svg}"
IUPAC = dsp.Display()
US_SCE = dsp.Display(reference="SCE", convention=dsp.US)


def _texts(svg: bytes) -> list[str]:
    """Every text string of an SVG, after parsing it as XML (so it must parse)."""
    root = ET.fromstring(svg)
    return ["".join(t.itertext()) for t in root.iter(f"{SVG_NS}text")]


def _cv(scale: float = 1e-5) -> pd.DataFrame:
    """A closed CV-like loop in A: the shape does not matter, the columns do."""
    E = np.concatenate([np.linspace(-0.2, 0.6, 200), np.linspace(0.6, -0.2, 200)])
    t = np.arange(E.size) * 0.004
    return pd.DataFrame({"time_s": t, "potential_V": E, "current_A": scale * np.sin(6 * t)})


def _fit_curves() -> pd.DataFrame:
    """fit_curves.csv of two files: measured and fit for each."""
    parts = []
    for k, name in enumerate(["a.txt", "b.txt"]):
        df = _cv(1e-6 * (k + 1))
        for curve, extra in (("measured", 1e-8), ("fit", 0.0)):
            parts.append(df.assign(file=name, scan_rate_V_s=0.1 * (k + 1), curve=curve,
                                   current_A=df["current_A"] + extra))  # fmt: skip
    return pd.concat(parts, ignore_index=True)[
        ["file", "scan_rate_V_s", "curve", "potential_V", "current_A"]
    ]


def test_simulate_svg_parses_and_carries_the_display_titles():
    """The SVG is XML with the axis titles of display.py (prefix, reference, sign), text
    kept as text, 8.5 cm wide, and the display record in its metadata."""
    df = _cv()
    svg = figures.to_bytes(figures.simulate_figure(df, "potential_V", US_SCE), "SVG",
                           {"reference_electrode": "SCE"})  # fmt: skip
    texts = _texts(svg)
    assert "E / V vs SCE" in texts and "I / µA (cathodic positive)" in texts
    root = ET.fromstring(svg)
    assert float(root.get("width").removesuffix("pt")) == pytest.approx(8.5 / 2.54 * 72, rel=1e-3)
    assert b'"reference_electrode": "SCE"' in svg  # the record travels in the file
    assert b"DejaVu Sans" in svg


def test_svg_is_reproducible_and_png_pdf_are_written():
    """Same data, same bytes (fixed hash salt, no date); PNG and PDF have their headers."""
    fig = lambda: figures.simulate_figure(_cv(), "time_s", IUPAC)  # noqa: E731
    assert figures.to_bytes(fig(), "SVG") == figures.to_bytes(fig(), "SVG")
    assert "t / s" in _texts(figures.to_bytes(fig(), "SVG"))
    assert figures.to_bytes(fig(), "PNG").startswith(b"\x89PNG\r\n\x1a\n")
    assert figures.to_bytes(fig(), "PDF").startswith(b"%PDF")


def test_fit_and_residual_figures_use_the_fit_plot_colours_and_titles():
    """Each file in its Fit-plot colour (Okabe–Ito, in order), the legend names the files,
    the residual figure keeps its window band and its own titles."""
    curves = _fit_curves()
    svg = figures.to_bytes(figures.fit_figure(curves, ["a.txt", "b.txt"], IUPAC), "SVG")
    texts = _texts(svg)
    assert "E / V (reference unspecified)" in texts and "I / µA" in texts
    assert {"a.txt", "b.txt", "file"} <= set(texts)
    low = svg.decode().lower()
    assert FILE_PALETTE[0].lower() in low and FILE_PALETTE[1].lower() in low

    frame = curves[curves["curve"] == "fit"].reset_index(names="idx")
    frame = frame.assign(residual_shown=frame["current_A"] * 1e9)
    svg = figures.to_bytes(
        figures.residual_figure(frame, "potential_V", "E / V (reference unspecified)",
                                "residual_shown", "(I_meas − I_fit) / nA",
                                ["a.txt", "b.txt"], window=(0.0, 0.4)),
        "SVG",
    )  # fmt: skip
    assert "(I_meas − I_fit) / nA" in _texts(svg)


def test_series_figure_labels_each_value_and_its_name():
    """One line per swept value, labelled as on screen, the legend titled by the parameter."""
    curves = pd.concat(
        [_cv(v * 1e-5).assign(value=v)[["value", "time_s", "potential_V", "current_A"]]
         for v in (0.05, 0.5)], ignore_index=True,
    )  # fmt: skip
    texts = _texts(figures.to_bytes(figures.series_figure(curves, "potential_V", "v (V/s)",
                                                          IUPAC), "SVG"))  # fmt: skip
    assert {"0.05", "0.5", "v (V/s)", "I / µA"} <= set(texts)


@pytest.mark.parametrize("fmt", ["SVG", "PNG", "PDF"])
def test_figures_leave_the_exported_frames_untouched(fmt):
    """The figure scales and flips a copy: the frames the CSVs export are unchanged."""
    df, curves = _cv(), _fit_curves()
    before = (df.copy(), curves.copy())
    figures.to_bytes(figures.simulate_figure(df, "potential_V", US_SCE), fmt)
    figures.to_bytes(figures.fit_figure(curves, ["a.txt", "b.txt"], US_SCE), fmt)
    pd.testing.assert_frame_equal(df, before[0])
    pd.testing.assert_frame_equal(curves, before[1])


def test_metadata_record_is_json_in_every_format():
    """The record travels as JSON in the SVG description, the PNG text chunk and the PDF
    Subject."""
    from PIL import Image

    rec = dsp.display_record(IUPAC, current="µA") | {"data": "simulation.csv"}
    fig = lambda: figures.simulate_figure(_cv(), "potential_V", IUPAC)  # noqa: E731
    svg = figures.to_bytes(fig(), "SVG", rec)
    desc = ET.fromstring(svg).find(".//{http://purl.org/dc/elements/1.1/}description")
    assert json.loads(desc.text)["data"] == "simulation.csv"
    png = Image.open(io.BytesIO(figures.to_bytes(fig(), "PNG", rec)))
    assert json.loads(png.text["Description"])["data"] == "simulation.csv"
    assert png.size[0] == pytest.approx(8.5 / 2.54 * figures.PNG_DPI, abs=2)
    pdf = figures.to_bytes(fig(), "PDF", rec)  # non-ASCII text: a UTF-16BE string
    assert b"/Subject (\xfe\xff" in pdf
    assert '"data": "simulation.csv"'.encode("utf-16-be") in pdf
    assert '"current": "µA"'.encode("utf-16-be") in pdf


def test_figure_artists_follow_the_screen_encoding():
    """The artists themselves: per-file colour and dash in trace_style order, the window
    band at its bounds, the zero line, the plotted values the display values, the
    simulate curve in the screen's single colour; rcParams restored afterwards."""
    import matplotlib as mpl

    before = mpl.rcParams["svg.fonttype"]
    names = ["a.txt", "b.txt", "c.txt"]
    frame = pd.concat(
        [pd.DataFrame({"idx": range(5), "file": n, "E": np.linspace(-0.2, 0.4, 5),
                       "r": np.arange(5.0) * (k + 1)}) for k, n in enumerate(names)],
        ignore_index=True,
    )  # fmt: skip
    fig = figures.residual_figure(frame, "E", "E", "r", "r", names, window=(0.3, -0.1))
    ax = fig.axes[0]
    (band,) = ax.patches
    x0 = band.get_x() if hasattr(band, "get_x") else band.get_xy()[0][0]
    assert x0 == pytest.approx(-0.1) and band.get_width() == pytest.approx(0.4)
    lines = [ln for ln in ax.lines if ln.get_label() in names]
    for k, ln in enumerate(lines):
        assert mpl.colors.to_hex(ln.get_color()).lower() == FILE_PALETTE[k].lower()
        assert ln.get_linewidth() == figures.LINE_PT
        np.testing.assert_allclose(ln.get_ydata(), np.arange(5.0) * (k + 1))
    assert lines[0].get_linestyle() == "-" and lines[1].get_linestyle() == "--"
    assert list(lines[1]._unscaled_dash_pattern[1]) == FILE_DASHES[1]
    assert any(list(ln.get_ydata()) == [0, 0] for ln in ax.lines)  # zero line
    assert [t.get_text() for t in ax.get_legend().get_texts()] == names

    sim = figures.simulate_figure(_cv(), "potential_V", US_SCE).axes[0].lines[0]
    assert mpl.colors.to_hex(sim.get_color()).lower() == dsp.SINGLE_COLOUR.lower()
    np.testing.assert_allclose(sim.get_ydata(), -_cv()["current_A"] * 1e6)  # µA, US sign
    assert mpl.rcParams["svg.fonttype"] == before


def test_series_screen_prefix_is_chosen_before_thinning():
    """A spike that thinning drops still sets the screen prefix, so
    the overlay and the exported figure (all points) share one unit."""
    from app_parts.series_tab import SERIES_CURVE_POINTS, series_screen_frame

    n = 4 * SERIES_CURVE_POINTS
    curves = pd.DataFrame({"value": 0.1, "time_s": np.arange(n) * 1e-3,
                           "potential_V": np.linspace(0, 1, n), "current_A": 5e-7})  # fmt: skip
    curves.loc[1, "current_A"] = 2e-6  # row 1: not kept by the every-5th thinning
    thin, unit, order = series_screen_frame(curves, "v (V/s)", IUPAC)
    assert 1 not in thin.index
    assert unit == "µA" == dsp.si_scale(curves["current_A"])[0]
    assert order == ["0.1"]


def test_cached_figure_follows_a_change_anywhere_in_a_large_frame():
    """The cache key covers every row, not Streamlit's sample of
    a frame over 50 000 rows."""
    n = 60_000
    df = pd.DataFrame({"potential_V": np.linspace(0, 1, n), "current_A": np.full(n, 1e-6)})
    args = lambda d: (d, "potential_V", IUPAC)  # noqa: E731
    first = figures.figure_bytes("simulate_figure", args(df), "SVG", "{}")
    changed = df.copy()
    changed.loc[n // 2 + 7, "current_A"] = 3e-6
    again = figures.figure_bytes("simulate_figure", args(changed), "SVG", "{}")
    assert again != first
    assert again == figures.to_bytes(figures.simulate_figure(*args(changed)), "SVG", {})
