"""
palmsens.py — read PalmSens PSTrace session files (.pssession).

A .pssession is a PSTrace session: JSON text in UTF-16 (with BOM), followed by a stray
byte-order mark that is not part of the JSON. The layout below was read from 117 real
sessions written by PSTrace 5.9, 5.10 and 5.12 (CV, CA, OCP), not from documentation:

- Key case differs by version: 5.12 writes "Measurements", 5.9/5.10 "measurements".
  Every key is lower-cased on reading.
- A session holds measurements[]; each has a title ("Cyclic Voltammetry [1]"), the
  method as PSTrace's KEY=value text, device serial, a .NET timestamp, and
  dataset.values[]: one array per quantity, each point a dict {"v": value, ...}.
- An array's quantity is its arraytype (0 time, 1 potential, 2 current, 3 charge) and
  its unit is the last part of unit.type ("PalmSens.Units.MicroAmpere").
- A multi-scan CV stores one potential/current/charge array per scan, all described as
  "scan<k>", and a single time array that restarts at 0 each scan. One-scan CVs and CAs
  describe their arrays as "potential", "current".
- PSTrace 5.7: each CV/LSV scan's charge array has one more point, a leading 0
  (the integrator's start); in a CV or LSV it is dropped (_drop_charge_start), any other
  mismatch of potential, current and charge refused.
- Method keys used here: TECHNIQUE (5 = CV, 7 = CA, 10 = OCP, as seen in those files),
  SCAN_RATE (V/s), E_BEGIN, E_VTX1, E_VTX2, N_SCANS (CV); E, T_INTERVAL, T_RUN (CA).

Bounds (limits.Limits), checked before the curves are built: the bytes
(max_file_bytes), the decoded characters (max_text_chars), the JSON nesting
(max_json_depth, walked without recursion; a nesting past Python's own limit is a
ValueError), the curves (measurements × scans, max_measurements) and the points of each
array (max_rows). Past one, LimitError. Decoding: UTF-16 with its byte-order mark, else
UTF-8 (strict: a session is JSON, so bytes that are neither are refused).

Inputs:  the bytes of a .pssession file.
Outputs: one Curve per measurement and scan: a table with "Time (s)", "Potential (V)",
         "Current (A)" (and "Charge (C)" when present), in SI units, plus the method
         values and instrument metadata that provenance records.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

import pandas as pd

from . import limits as _limits
from .io import detect_scan_rate

# PSTrace TECHNIQUE codes seen in real sessions. Others are read and labelled by title.
TECHNIQUES = {"5": "CV", "7": "CA", "10": "OCP"}
# arraytype → column name, SI.
QUANTITIES = {0: "Time (s)", 1: "Potential (V)", 2: "Current (A)", 3: "Charge (C)"}
# Unit type names: an SI prefix and a base ("MicroAmpere", "Volt", "MilliVolt", "Time").
_PREFIX = {"Pico": 1e-12, "Nano": 1e-9, "Micro": 1e-6, "Milli": 1e-3, "": 1.0, "Kilo": 1e3}
_UNIT = re.compile(r"^(Pico|Nano|Micro|Milli|Kilo)?(Ampere|Volt|Coulomb|Time|Second)$")
# Session scan rate: the instrument method's. A PalmSens3 cannot make every step asked
# for (1 mV becomes 1.075 mV, PSTrace's "real E step"). PSTrace 5.10 then writes times
# that keep the method's rate (the interval stretched with the step), while PSTrace 5.9
# writes nominal times (E_step / rate), so E against t in a 5.9 file runs 7.5 % fast.
# Read from real PSTrace sessions: the method's rate is the likelier
# one, and the data's is named in the source when they differ by more than this.
RATE_MISMATCH = 0.01
# .NET ticks (100 ns since 0001-01-01) of the measurement's utctimestamp.
_DOTNET_EPOCH = datetime(1, 1, 1, tzinfo=timezone.utc)


@dataclass
class Curve:
    """One measurement (one scan of it, for a multi-scan CV) of a session."""

    label: str  # "Cyclic Voltammetry [1] · scan 3"
    technique: str  # "CV", "CA", "OCP" or the measurement title
    table: pd.DataFrame
    meta: dict = field(default_factory=dict)  # method values, device, PSTrace version

    @property
    def scan_rate_V_s(self) -> float | None:
        """Scan rate from the PSTrace method, when the technique has one."""
        return self.meta.get("scan_rate_V_s")


def scan_rate(table: pd.DataFrame, meta: dict) -> tuple[float | None, str]:
    """Scan rate of a session curve and where it came from (see RATE_MISMATCH)."""
    data_rate, _ = detect_scan_rate(b"", "", table.get("Time (s)"), table.get("Potential (V)"))
    rate = meta.get("scan_rate_V_s")
    if not rate:
        return data_rate, "time column"
    if data_rate and abs(data_rate / rate - 1) > RATE_MISMATCH:
        return rate, f"method; E vs t says {data_rate:.4g} (real E step differs)"
    return rate, "instrument method"


def _lower(obj):
    """Lower-case every key: PSTrace 5.9 and 5.12 differ only in key case."""
    if isinstance(obj, dict):
        return {str(k).lower(): _lower(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_lower(x) for x in obj]
    return obj


_END = object()


def _depth(obj, max_depth: int) -> None:
    """Refuse JSON nested deeper than max_depth (LimitError), walked with a stack: _lower
    and every reader below recurse, so the nesting is bounded before they run."""
    # a stack of iterators, one per open container: never a copy of every sibling
    stack = [iter((obj,))]
    while stack:
        x = next(stack[-1], _END)
        if x is _END:
            stack.pop()
        elif isinstance(x, (dict, list)):
            if len(stack) > max_depth:
                _limits.current().check("max_json_depth", len(stack), "JSON nesting of a session")
            stack.append(iter(x.values() if isinstance(x, dict) else x))


def _decode(raw: bytes) -> dict:
    """Session JSON from the file bytes (UTF-16 with BOM; UTF-8 accepted too), bounded."""
    budget = _limits.current()
    budget.check("max_file_bytes", len(raw), "bytes of a session file")
    if raw[:2] in (b"\xff\xfe", b"\xfe\xff"):
        text = raw.decode("utf-16")
    else:
        text = raw.decode("utf-8-sig")
    budget.check("max_text_chars", len(text), "characters of a decoded session")
    # the JSON values counted before any is built: every object,
    # array and separator; braces inside strings count too, so this is an upper bound
    nodes = text.count("{") + text.count("[") + text.count(",")
    budget.check("max_json_nodes", nodes, "JSON values of a session (objects, arrays, items)")
    text = text.lstrip("﻿ \r\n\t")
    try:
        # raw_decode stops at the end of the JSON object: the trailing BOM is ignored.
        obj, _ = json.JSONDecoder().raw_decode(text)
    except json.JSONDecodeError as exc:
        raise ValueError(f"not a PSTrace session (JSON unreadable: {exc.msg})") from None
    except RecursionError:  # nested past Python's own limit, before max_json_depth is read
        raise ValueError("not a PSTrace session (JSON nested too deeply)") from None
    _depth(obj, budget.max_json_depth)
    obj = _lower(obj)
    if not isinstance(obj, dict) or "measurements" not in obj:
        raise ValueError("not a PSTrace session (no measurements)")
    return obj


# No LSV session has been seen, so its TECHNIQUE code is unknown: the default title
# PSTrace gives a measurement names it instead. Anything else keeps its title.
_TITLES = {"cyclic voltammetry": "CV", "linear sweep voltammetry": "LSV",
           "chronoamperometry": "CA", "open circuit potentiometry": "OCP"}  # fmt: skip


def _by_title(title: str) -> str:
    """Technique from PSTrace's default measurement title ("Linear Sweep Voltammetry [2]")."""
    return _TITLES.get(re.sub(r"\s*\[\d+\]$", "", title).strip().lower(), title)


def parse_method(text: str) -> dict[str, str]:
    """PSTrace method text (KEY=value lines, # comments) as a dict of strings."""
    out = {}
    for line in str(text).replace("\r", "").split("\n"):
        if line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        out[key.strip()] = value.strip()
    return out


def _float(method: dict, key: str) -> float | None:
    """A numeric method value, or None when absent or not a number."""
    try:
        return float(method[key])
    except (KeyError, ValueError):
        return None


def _factor(unit_type: str) -> float:
    """SI factor of a PalmSens unit type name; ValueError for one not seen before."""
    name = unit_type.rsplit(".", 1)[-1]
    m = _UNIT.match(name)
    if not m:
        raise ValueError(f"unknown PalmSens unit '{name}'")
    return _PREFIX[m.group(1) or ""]


def _values(array: dict) -> list[float]:
    """Point values of one data array, scaled to SI (at most max_rows points)."""
    factor = _factor(array["unit"]["type"])
    points = array.get("datavalues", [])
    _limits.current().check("max_rows", len(points), "points of a session array")
    return [float(p["v"]) * factor for p in points]


def _timestamp(m: dict) -> str | None:
    """Measurement start in UTC (ISO 8601) from .NET ticks, when present."""
    ticks = m.get("utctimestamp")
    if not isinstance(ticks, int) or ticks <= 0:
        return None
    when = _DOTNET_EPOCH + timedelta(microseconds=ticks // 10)
    return when.isoformat(timespec="seconds")


def _method_meta(method: dict, technique: str) -> dict:
    """The method values echem-lab uses, in SI and named plainly."""
    meta = {"pstrace_technique": method.get("TECHNIQUE"), "method_id": method.get("METHOD_ID")}
    if technique == "CV":
        meta.update(
            scan_rate_V_s=_float(method, "SCAN_RATE"),
            E_begin_V=_float(method, "E_BEGIN"),
            E_vertex1_V=_float(method, "E_VTX1"),
            E_vertex2_V=_float(method, "E_VTX2"),
            E_step_V=_float(method, "E_STEP"),
            n_scans=_float(method, "N_SCANS"),
        )
    elif technique == "CA":
        meta.update(
            E_V=_float(method, "E"),
            t_interval_s=_float(method, "T_INTERVAL"),
            t_run_s=_float(method, "T_RUN"),
        )
    return {k: v for k, v in meta.items() if v is not None}


# What a value of the wrong kind raises inside the reader (a point that is not a mapping,
# a unit that is not text, an array that is not a list)
_MALFORMED = (KeyError, TypeError, AttributeError, IndexError, OverflowError)


def _drop_charge_start(cols: dict[str, list[float]]) -> dict[str, list[float]]:
    """A scan's columns with PSTrace 5.7's leading charge point dropped, when the scan has
    exactly that layout; any other columns are returned unchanged (and checked after)."""
    # PSTrace 5.7.2001.19388 writes each CV/LSV scan's charge array (arraytype 3) one point
    # longer than its potential and current arrays and the time array. Read from 16 real
    # sessions (137 scans, multi-scan, stopped and single-sweep LSV alike):
    # the first charge point is exactly 0 in every scan, and charge[k+1] - charge[k] is
    # current[k] × Δt, so the first point is the integrator's start before any sample and
    # charge[1:] is the charge passed through each row's sample. The 5.9-5.12 sessions the
    # reader was built on write the four arrays at one length, so they never reach here.
    q = cols.get(QUANTITIES[3])
    E, i = cols.get(QUANTITIES[1]), cols.get(QUANTITIES[2])
    if q is None or E is None or i is None or len(E) != len(i) or len(q) != len(E) + 1:
        return cols
    if q[0] != 0.0:  # a start other than zero is not the layout seen: refuse it after
        return cols
    return {**cols, QUANTITIES[3]: q[1:]}


def read_session(raw: bytes) -> list[Curve]:
    """Every measurement of a .pssession as Curves; a multi-scan CV gives one per scan.
    Whatever the file holds, the result is curves or a ValueError: a value of the
    wrong kind anywhere is refused by name, never a TypeError or KeyError."""
    try:
        return _read_session(raw)
    except _MALFORMED as exc:
        raise ValueError(f"not a PSTrace session (a value of the wrong kind: "
                         f"{type(exc).__name__}: {exc})") from None  # fmt: skip


def _read_session(raw: bytes) -> list[Curve]:
    """read_session without its boundary."""
    session = _decode(raw)
    version = session.get("coreversion")
    curves = []
    budget = _limits.current()
    budget.check("max_measurements", len(session["measurements"]), "measurements in a session")
    for m in session["measurements"]:
        title = str(m.get("title", "measurement"))
        method = parse_method(m.get("method", ""))
        technique = TECHNIQUES.get(method.get("TECHNIQUE", "")) or _by_title(title)
        base = {
            "measurement": title,
            "pstrace_version": version,
            "device_serial": m.get("deviceserial"),
            "started_utc": _timestamp(m),
            **_method_meta(method, technique),
        }
        arrays = (m.get("dataset") or {}).get("values") or []
        time = next((a for a in arrays if a.get("arraytype") == 0), None)
        # Group the other arrays by scan: "scan3" → 3; a single scan has no number.
        groups: dict[int, dict[str, list[float]]] = {}
        for a in arrays:
            kind = QUANTITIES.get(a.get("arraytype"))
            if kind is None or a is time:
                continue  # extra channels (BiPot, aux) are not read yet
            desc = str(a.get("description", ""))
            scan = int(desc[4:]) if re.fullmatch(r"scan\d+", desc) else 1
            groups.setdefault(scan, {})[kind] = _values(a)
        t = _values(time) if time is not None else None
        for scan in sorted(groups):
            cols = groups[scan]
            if technique in ("CV", "LSV"):  # the layout was seen in CV/LSV only
                cols = _drop_charge_start(cols)
            n = {len(v) for v in cols.values()}
            if len(n) != 1:
                raise ValueError(f"{title}, scan {scan}: arrays of different lengths {sorted(n)}")
            (points,) = n
            incomplete = False
            if t is not None:
                # One time array serves every scan and restarts at 0 each time. A run
                # stopped mid-scan leaves that scan shorter (seen: 24 of 596 points): it
                # takes the first times, and is marked incomplete.
                if points > len(t):
                    raise ValueError(f"{title}, scan {scan}: {points} points but {len(t)} times")
                incomplete = points < len(t)
                cols = {QUANTITIES[0]: t[:points], **cols}
            table = pd.DataFrame(cols)
            label = title if len(groups) == 1 else f"{title} · scan {scan}"
            if incomplete:
                label += " (stopped)"
            meta = {**base, "scan": scan} if len(groups) > 1 else dict(base)
            if incomplete:
                meta["incomplete"] = True
            curves.append(Curve(label, technique, table, meta))
            budget.check("max_measurements", len(curves), "curves (measurements × scans)")
    if not curves:
        raise ValueError("the session holds no data")
    return curves
