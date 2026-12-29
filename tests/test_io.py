"""Generic text reader on the export shapes potentiostats actually write."""

import numpy as np
import pytest

from echemlab import io
from echemlab.io import decode_text, detect_current_unit, detect_scan_rate, read_numeric_table


@pytest.mark.parametrize("encoding", ["utf-8", "utf-8-sig", "cp1252", "utf-16"])
def test_header_survives_windows_encodings(encoding):
    """µ in the header and no BOM in the first name, whatever encoding wrote the file."""
    text = "Potential/V, Current/µA\n0.1, 2.0\n0.2, 3.0\n"
    df = read_numeric_table(text.encode(encoding))
    assert list(df.columns) == ["Potential/V", "Current/µA"]
    assert detect_current_unit(df.columns[1]) == "µA"
    assert decode_text(text.encode(encoding)) == text


def test_vendor_header_then_named_columns():
    """Free-text header, then a name row, then tab-separated data (CHI-like)."""
    text = (
        "Nov. 28, 2026   10:15:02\nCyclic Voltammetry\nFile: run1.bin\n\n"
        "Potential/V\tCurrent/A\n0.500\t-1.2e-08\n0.498\t-1.3e-08\n0.496\t-1.5e-08\n"
    )
    df = read_numeric_table(text)
    assert list(df.columns) == ["Potential/V", "Current/A"]
    assert df.shape == (3, 2)
    assert df.iloc[2, 1] == pytest.approx(-1.5e-08)


def test_semicolon_with_comma_decimals():
    """European Excel export: ';' delimiter, ',' decimal mark."""
    df = read_numeric_table(b"E;I\n0,5;1,0E-6\n0,4;2,0E-6\n")
    assert df["I"].tolist() == pytest.approx([1e-6, 2e-6])


def test_plain_csv_without_header():
    """No header: columns are named col1, col2, col3."""
    df = read_numeric_table("0.1,0.5,1e-6\n0.2,0.4,2e-6\n")
    assert list(df.columns) == ["col1", "col2", "col3"]


def test_trailing_footer_is_ignored():
    """Reading stops at the first non-numeric line after the data block."""
    df = read_numeric_table("t I\n0 1\n1 2\nEnd of data\n")
    assert len(df) == 2


def test_no_numbers_raises():
    """A file with no numeric block is rejected with a clear message."""
    with pytest.raises(ValueError, match="numeric"):
        read_numeric_table("just\nsome\nwords\n")


@pytest.mark.parametrize(
    "name, unit",
    [
        ("Current/µA", "µA"),
        ("I (mA)", "mA"),
        ("i [nA]", "nA"),
        ("Current/A", "A"),
        ("WE(1).Current (A)", "A"),
        ("Current_uA", "µA"),
        ("Current", None),
        ("col2", None),
    ],
)
def test_detect_current_unit(name, unit):
    """Units in the usual header spellings; None when the header does not say."""
    assert detect_current_unit(name) == unit


def test_detect_scan_rate_sources():
    """Header first, then file name; mV/s converted to V/s."""
    assert detect_scan_rate("Scan Rate (V/s) = 0.05\n0 1\n")[0] == pytest.approx(0.05)
    assert detect_scan_rate("Scan rate: 50 mV/s\n")[0] == pytest.approx(0.05)
    assert detect_scan_rate("x\n", "cv_200mVs.txt") == (pytest.approx(0.2), "file name")
    assert detect_scan_rate("x\n", "sample.txt") == (None, "not found")


@pytest.mark.parametrize(
    "name, pH",
    [
        ("DA_pH7.4.txt", 7.4),
        ("dopamine_pH_5.csv", 5.0),
        ("run-pH7p4.txt", 7.4),
        ("pH 9,0 cv.txt", 9.0),
        ("cv_100mVs.txt", None),
        ("pH99.txt", None),
    ],
)
def test_detect_pH(name, pH):
    """pH in the usual file-name spellings; None when absent or out of range."""
    from echemlab.io import detect_pH

    assert detect_pH(name) == pH


# Metrohm Autolab NOVA exports, in the four dialects found in real files:
# tab / comma / semicolon separated, decimal comma or point, UTF-8 BOM, trailing tabs.
NOVA_CV = [
    "﻿Time (s)\tWE(1).Potential (V)\tWE(1).Current (A)\tWE(1).Charge (C)\n"
    "5,75220398547708\t0,00054931640625\t7,0196533203125E-07\t0\n"
    "5,75525598546938\t0,000855102539062494\t5,8013916015625E-07\t1,9564914133241E-09\n"
    "5,75830798546167\t0,00116088867187501\t6,4422607421875E-07\t3,82487286287869E-09\n",
    "Time (s),WE(1).Potential (V),WE(1).Current (A),WE(1).Charge (C)\n"
    "8.135,0.0025,1.2E-07,0\n8.379,0.004941,1.3E-07,3.0E-08\n8.623,0.007383,1.4E-07,6.2E-08\n",
    "Time (s);WE(1).Potential (V);WE(1).Current (A);WE(1).Charge (C)\n"
    "5,85;0,0025;1,1E-06;0\n5,89883;0,004941;1,2E-06;5,6E-08\n5,94766;0,007383;1,3E-06;1,2E-07\n",
]
NOVA_CA = (
    "Time (s)\tWE(1).Current (A)\tWE(1).Charge (C)\t\n"
    "0,1\t-2,5E-06\t0\t\n0,2\t-2,1E-06\t-2,3E-07\t\n"
)


@pytest.mark.parametrize("text, rate_v_s", list(zip(NOVA_CV, [0.1, 0.01, 0.05])))
def test_nova_cv_exports(text, rate_v_s):
    """Columns found by name, unit from the name, scan rate from the time column."""
    df = io.read_numeric_table(text.encode("utf-8"))
    cols = list(df.columns)
    t, e, i = (io.find_column(cols, q) for q in ("time", "potential", "current"))
    assert (cols[t], cols[e], cols[i]) == ("Time (s)", "WE(1).Potential (V)", "WE(1).Current (A)")
    assert io.detect_current_unit(cols[i]) == "A"
    rate, source = io.detect_scan_rate(text.encode(), "x.csv", df.iloc[:, t], df.iloc[:, e])
    assert source == "time column" and rate == pytest.approx(rate_v_s, rel=0.01)


def test_nova_ca_export_has_no_potential_column():
    """NOVA amperometry: time, current, charge, and trailing tabs."""
    df = io.read_numeric_table(NOVA_CA.encode("utf-8"))
    cols = list(df.columns)
    assert io.find_column(cols, "potential") is None
    assert cols[io.find_column(cols, "current")] == "WE(1).Current (A)"
    assert df.iloc[:, io.find_column(cols, "current")].tolist() == [-2.5e-6, -2.1e-6]


@pytest.mark.parametrize(
    "name, quantity",
    [("Potential/V", "potential"), ("E (V)", "potential"), ("Ewe/V", "potential"),
     ("Current/µA", "current"), ("I (mA)", "current"), ("<I>/mA", "current"),
     ("time/s", "time"), ("Time (s)", "time")],
)  # fmt: skip
def test_find_column_names(name, quantity):
    """Names the column patterns are meant to catch, from CHI, NOVA and EC-Lab exports."""
    assert io.find_column(["x", name], quantity) == 1


def _cv_grid(n, lo=-0.6, hi=0.2):
    """Potentials of a CV hi → lo → hi with n points per sweep."""
    down = np.linspace(hi, lo, n)
    return np.concatenate([down, down[::-1][1:]])


def test_subtract_blank_removes_a_background_on_another_grid():
    """Blank on a different point grid, direction-dependent background: removed per sweep."""
    E = _cv_grid(801)
    forward = np.arange(E.size) < 801
    faradaic = np.exp(-(((E + 0.2) / 0.05) ** 2)) * np.where(forward, -1.0, 1.0)

    def background(x, fwd):
        return -3.0 / (1 + np.exp((x + 0.3) / 0.03)) + np.where(fwd, -0.4, 0.4)

    Eb = _cv_grid(257)
    blank = background(Eb, np.arange(Eb.size) < 257)
    got = io.subtract_blank(E, faradaic + background(E, forward), Eb, blank)
    assert np.max(np.abs(got - faradaic)) < 2e-3


def test_subtract_blank_needs_the_same_programme():
    """A blank with fewer sweeps or a narrower range is refused, not extrapolated."""
    E = _cv_grid(101)
    with pytest.raises(ValueError, match="sweep"):
        io.subtract_blank(E, np.zeros_like(E), E[:101], np.zeros(101))
    narrow = _cv_grid(101, lo=-0.4)
    with pytest.raises(ValueError, match="covers"):
        io.subtract_blank(E, np.zeros_like(E), narrow, np.zeros_like(narrow))
