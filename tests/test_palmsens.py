"""PalmSens .pssession reader (echemlab.palmsens) on synthetic sessions built like real ones.

The layout mirrors 127 real sessions (PSTrace 5.9, 5.10, 5.12: CV, CA, OCP) read while
writing the reader; those files are project data and stay out of the repository. Set
ECHEMLAB_PSSESSION_DIR to a folder of real sessions to also run the reader over them.
"""

import json
import math
import os
from pathlib import Path

import numpy as np
import pytest

from echemlab import io, palmsens

METHOD_CV = (
    "#PSTrace, Version=5.9.3803.28882\r\n#2024-05-16 17:37:19\r\n#\r\n#Method file version\r\n"
    "METHOD_VERSION=1\r\nMETHOD_ID=cv\r\nTECHNIQUE=5\r\nNOTES=\r\nE_BEGIN=0.000E+000\r\n"
    "E_VTX1=4.000E-001\r\nE_VTX2=0.000E+000\r\nE_STEP=5.000E-003\r\nN_SCANS={n}\r\n"
    "SCAN_RATE=5.000E-002\r\n"
)
METHOD_CA = (
    "#PSTrace\r\nMETHOD_ID=ad\r\nTECHNIQUE=7\r\nE=1.000E-001\r\nT_INTERVAL=1.000E-001\r\n"
    "T_RUN=2.000E+000\r\n"
)
UNITS = {
    0: ("PalmSens.Units.Time", "s"),
    1: ("PalmSens.Units.Volt", "V"),
    2: ("PalmSens.Units.MicroAmpere", "A"),
    3: ("PalmSens.Units.MicroCoulomb", "C"),
}


def _array(kind: int, desc: str, values) -> dict:
    unit, sym = UNITS[kind]
    points = [{"V": float(v)} for v in values]
    return {"Type": "PalmSens.Data.DataArray", "ArrayType": kind, "Description": desc,
            "Unit": {"Type": unit, "S": sym}, "DataValues": points}  # fmt: skip


def _cv_scan(step: float = 0.005):
    """One scan 0 → 0.4 → 0 V at 50 mV/s, a current in µA."""
    up = np.arange(0.0, 0.4 + step / 2, step)
    E = np.concatenate([up, up[-2::-1]])
    t = np.arange(E.size) * step / 0.05
    i_uA = 2.0 * np.sin(np.linspace(0, 2 * np.pi, E.size))
    return t, E, i_uA


def _session(measurements: list[dict], lower: bool = False,
             version: str = "5.9.3803.28882") -> bytes:  # fmt: skip
    """Bytes as PSTrace writes them: UTF-16 with BOM, JSON, then a stray BOM."""
    obj = {"Type": "PalmSens.DataFiles.SessionFile", "CoreVersion": version,
           "MethodForMeasurement": "", "Measurements": measurements}  # fmt: skip
    if lower:  # PSTrace 5.9/5.10 dialect
        obj = palmsens._lower(obj)
    return (json.dumps(obj) + "﻿").encode("utf-16")


def _cv_measurement(n_scans: int = 1, stop_after: int | None = None) -> dict:
    t, E, i = _cv_scan()
    values = [_array(0, "time", t)]
    for k in range(1, n_scans + 1):
        desc = "potential" if n_scans == 1 else f"scan{k}"
        keep = slice(None) if k != n_scans or stop_after is None else slice(stop_after)
        values += [_array(1, desc, E[keep]), _array(2, desc, (k * i)[keep]),
                   _array(3, desc, np.zeros(E[keep].size))]  # fmt: skip
    return {"Title": "Cyclic Voltammetry", "Method": METHOD_CV.format(n=n_scans),
            "DeviceSerial": "PS316H343", "UTCTimeStamp": 638514705530489994,
            "DataSet": {"Values": values}}  # fmt: skip


@pytest.mark.parametrize("lower", [False, True])
def test_single_scan_cv_in_both_key_dialects(lower):
    """PSTrace 5.12 (Capitalized) and 5.9 (lowercase) keys read the same."""
    (c,) = palmsens.read_session(_session([_cv_measurement()], lower=lower))
    t, E, i_uA = _cv_scan()
    assert c.technique == "CV" and c.label == "Cyclic Voltammetry"
    assert list(c.table.columns) == ["Time (s)", "Potential (V)", "Current (A)", "Charge (C)"]
    np.testing.assert_allclose(c.table["Current (A)"], i_uA * 1e-6)  # µA → A
    np.testing.assert_allclose(c.table["Potential (V)"], E)
    assert c.scan_rate_V_s == 0.05
    assert c.meta["E_vertex1_V"] == 0.4 and c.meta["device_serial"] == "PS316H343"
    assert c.meta["started_utc"] == "2024-05-16T15:35:53+00:00"
    # The data's own E against t gives the method's rate back.
    rate, _ = io.detect_scan_rate(b"", "", c.table["Time (s)"], c.table["Potential (V)"])
    assert rate == pytest.approx(0.05)


def test_multi_scan_cv_gives_one_curve_per_scan_and_marks_a_stopped_one():
    """Arrays 'scan<k>' share one time array that restarts each scan; a stopped run
    leaves the last scan short."""
    curves = palmsens.read_session(_session([_cv_measurement(n_scans=3, stop_after=7)]))
    assert [c.label for c in curves] == [
        "Cyclic Voltammetry · scan 1", "Cyclic Voltammetry · scan 2",
        "Cyclic Voltammetry · scan 3 (stopped)"]  # fmt: skip
    _, _, i_uA = _cv_scan()
    np.testing.assert_allclose(curves[1].table["Current (A)"], 2 * i_uA * 1e-6)
    assert curves[1].meta["scan"] == 2 and "incomplete" not in curves[1].meta
    assert len(curves[2].table) == 7 and curves[2].meta["incomplete"]
    assert curves[2].table["Time (s)"].iloc[0] == 0.0


def test_ca_and_unknown_techniques():
    """CA reads its method; an unknown TECHNIQUE keeps the measurement title."""
    t = np.arange(21) * 0.1
    ca = {"Title": "Chronoamperometry", "Method": METHOD_CA, "DataSet": {"Values": [
        _array(0, "time", t), _array(1, "potential", np.full(21, 0.1)),
        _array(2, "current", 1 / np.sqrt(t + 0.1))]}}  # fmt: skip
    odd = {"Title": "Square Wave Voltammetry", "Method": "TECHNIQUE=2\r\n",
           "DataSet": {"Values": [_array(1, "potential", [0.0, 0.1]),
                                  _array(2, "current", [1.0, 2.0])]}}  # fmt: skip
    a, b = palmsens.read_session(_session([ca, odd]))
    assert a.technique == "CA" and a.meta["t_run_s"] == 2.0 and a.meta["E_V"] == 0.1
    assert b.technique == "Square Wave Voltammetry" and "Time (s)" not in b.table
    # An unseen TECHNIQUE code with PSTrace's default LSV title is still an LSV.
    lsv = dict(odd, Title="Linear Sweep Voltammetry [2]", Method="TECHNIQUE=99\r\n")
    (c,) = palmsens.read_session(_session([lsv]))
    assert c.technique == "LSV"


def test_refusals():
    """Not a session, no data, unknown unit, mismatched scan arrays: a clear ValueError."""
    with pytest.raises(ValueError, match="not a PSTrace session"):
        palmsens.read_session(b"Potential/V, Current/A\n0.1, 1e-6\n")
    with pytest.raises(ValueError, match="no data"):
        palmsens.read_session(_session([{"Title": "x", "Method": "", "DataSet": {"Values": []}}]))
    weird = _cv_measurement()
    weird["DataSet"]["Values"][2]["Unit"]["Type"] = "PalmSens.Units.Furlong"
    with pytest.raises(ValueError, match="unknown PalmSens unit 'Furlong'"):
        palmsens.read_session(_session([weird]))
    long_scan = _cv_measurement()
    long_scan["DataSet"]["Values"][0]["DataValues"] = long_scan["DataSet"]["Values"][0][
        "DataValues"][:5]  # fmt: skip
    with pytest.raises(ValueError, match="points but 5 times"):
        palmsens.read_session(_session([long_scan]))


V57 = "5.7.2001.12345"  # a made-up 5.7 build number


def _cv57_measurement(n_scans: int = 2, stop_after: int | None = None) -> dict:
    """A CV laid out as PSTrace 5.7 writes it: each scan's charge array one point longer
    than its potential and current, starting at 0 and growing by current × Δt."""
    t, E, i = _cv_scan()
    dt = t[1] - t[0]
    values = [_array(0, "time", t)]
    for k in range(1, n_scans + 1):
        desc = "potential" if n_scans == 1 else f"scan{k}"
        n = E.size if k != n_scans or stop_after is None else stop_after
        q = np.concatenate([[0.0], np.cumsum(k * i[:n] * dt)])  # n + 1 points
        values += [_array(1, desc, E[:n]), _array(2, desc, k * i[:n]), _array(3, desc, q)]
    method = METHOD_CV.format(n=n_scans).replace("5.9.3803.28882", V57)
    return {"Title": "Cyclic Voltammetry", "Method": method, "DataSet": {"Values": values}}


@pytest.mark.parametrize("lower", [False, True])
def test_pstrace_57_charge_with_a_leading_zero_reads(lower):
    """PSTrace 5.7: the leading 0 of each scan's charge is dropped, so the charge
    on a row is the charge passed through that row's sample; a stopped scan reads too."""
    raw = _session([_cv57_measurement(n_scans=3, stop_after=6)], lower=lower, version=V57)
    curves = palmsens.read_session(raw)
    assert [c.label for c in curves] == [
        "Cyclic Voltammetry · scan 1", "Cyclic Voltammetry · scan 2",
        "Cyclic Voltammetry · scan 3 (stopped)"]  # fmt: skip
    t, E, i_uA = _cv_scan()
    dt = t[1] - t[0]
    c = curves[1]
    assert c.meta["pstrace_version"] == V57 and len(c.table) == E.size
    np.testing.assert_allclose(c.table["Potential (V)"], E)
    np.testing.assert_allclose(c.table["Current (A)"], 2 * i_uA * 1e-6)
    np.testing.assert_allclose(c.table["Charge (C)"], np.cumsum(2 * i_uA * dt) * 1e-6)
    s = curves[2]
    assert len(s.table) == 6 and s.meta["incomplete"]
    np.testing.assert_allclose(s.table["Charge (C)"], np.cumsum(3 * i_uA[:6] * dt) * 1e-6)


def _set(m: dict, index: int, values) -> dict:
    """The measurement with array `index` holding `values` (its unit kept)."""
    m["DataSet"]["Values"][index]["DataValues"] = [{"V": float(v)} for v in values]
    return m


def _charge_of(m: dict, index: int = 3) -> list[float]:
    return [p["V"] for p in m["DataSet"]["Values"][index]["DataValues"]]


@pytest.mark.parametrize(
    "case",
    [
        "charge starts away from 0",
        "charge two longer",
        "charge one shorter",
        "potential one longer",
        "current one longer than potential",
    ],  # fmt: skip
)
def test_other_array_length_mismatches_are_still_refused(case):
    """Only the 5.7 layout is tolerated (charge one longer, starting at exactly 0, beside
    potential and current of one length): every other mismatch is still refused."""
    m = _cv57_measurement(n_scans=1)  # arrays: 0 time, 1 E, 2 i, 3 q (n + 1)
    q = _charge_of(m)
    E = [p["V"] for p in m["DataSet"]["Values"][1]["DataValues"]]
    if case == "charge starts away from 0":
        _set(m, 3, [1e-3] + q[1:])
    elif case == "charge two longer":
        _set(m, 3, q + [q[-1]])
    elif case == "charge one shorter":
        _set(m, 3, q[:-2])
    elif case == "potential one longer":
        _set(m, 1, E + [E[-1]])  # then charge is no longer one longer than both
    else:
        _set(m, 2, E + [E[-1]])
    with pytest.raises(ValueError, match="arrays of different lengths"):
        palmsens.read_session(_session([m], version=V57))


def test_the_57_charge_layout_is_tolerated_in_cv_and_lsv_only():
    """A CA (or any technique but CV/LSV) with a charge one point longer, starting at 0, is
    still refused: the 5.7 layout was seen in CV and LSV scans only."""
    t = np.arange(5) * 0.1
    q = np.concatenate([[0.0], np.cumsum(np.ones(5) * 0.1)])
    ca = {"Title": "Chronoamperometry", "Method": METHOD_CA, "DataSet": {"Values": [
        _array(0, "time", t), _array(1, "potential", np.full(5, 0.1)),
        _array(2, "current", np.ones(5)), _array(3, "charge", q)]}}  # fmt: skip
    with pytest.raises(ValueError, match="arrays of different lengths"):
        palmsens.read_session(_session([ca], version=V57))
    lsv = dict(ca, Title="Linear Sweep Voltammetry", Method="TECHNIQUE=99\r\n")
    (c,) = palmsens.read_session(_session([lsv], version=V57))
    assert c.technique == "LSV" and len(c.table["Charge (C)"]) == 5


def test_unit_prefixes():
    """SI prefixes from the unit type name."""
    assert palmsens._factor("PalmSens.Units.NanoAmpere") == 1e-9
    assert palmsens._factor("PalmSens.Units.MilliAmpere") == 1e-3
    assert palmsens._factor("PalmSens.Units.Ampere") == 1.0
    assert palmsens._factor("PalmSens.Units.Time") == 1.0


REAL = os.environ.get("ECHEMLAB_PSSESSION_DIR")


@pytest.mark.skipif(not REAL, reason="set ECHEMLAB_PSSESSION_DIR to run over real sessions")
def test_real_sessions_read():
    """Every real session in the folder reads, and every CV's E-vs-t rate is within 8 % of
    its method (PalmSens3 with PSTrace 5.9: 1.075 mV steps at nominal times, +7.5 %)."""
    files = sorted(Path(REAL).rglob("*.pssession"))
    assert files
    for f in files:
        for c in palmsens.read_session(f.read_bytes()):
            if c.technique == "CV" and len(c.table) > 2 and not c.meta.get("incomplete"):
                rate, _ = io.detect_scan_rate(b"", "", c.table["Time (s)"],
                                              c.table["Potential (V)"])  # fmt: skip
                assert math.isclose(rate, c.scan_rate_V_s, rel_tol=0.08), (f.name, c.label)
