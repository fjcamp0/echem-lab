"""
spelec.py — read DropView SPELEC experiment files (.exp, Metrohm DropSens).

A .exp is gzip-compressed XML (UTF-8, CRLF). The layout below was read from 804 real
files written by DropView SPELEC 3.2.2 and 3.69 (CV, LSV, AD, MAD, OCP; with and without
spectra), not from documentation. Both versions share one schema; 3.69 adds a
configurationValues block that is not read.

- root/file@softwareversion: the DropView version. root/experiments/experiment (one per
  file in every file seen), devicemodel="SPELEC".
- experiment/tech@id is the technique (CV, LSV, AD, MAD, OCP); tech/interval the sampling
  interval (s); its parameters, each <parameter id="...">value</parameter>, sit in
  pretreatmentUserParameters (Econd, tcond, Edep, tdep, tequil), commonUserParameters
  (CV: Estep, Srate in V/s, nscans; AD/OCP: Interval, t; MAD: E1..En, t1..tn, ...) and
  channelUserParameters/channel (CV: Ebegin, Evtx1, Evtx2; LSV: Ebegin, Eend; AD: E).
- experiment/eqcurves/eqcurve/points holds <time>, <potential>, <i1>, <i2>: each a
  comma-separated list of equal length. time in s, potential in V. i2 (second channel) is
  zero in every file seen and is not read.
- The current carries no unit in the file, nor in DropView's own CSV export (the same
  numbers). It is µA: a chronoamperogram of 2 mM ferro/ferricyanide on a 4 mm SPE gives
  i·√t ≈ 27–35 in file units over 1–10 s, against Cottrell's ≈ 36 µA·s½ for that
  electrode (nA or mA would be a factor 1000 off); peak currents of CVs agree.
- A multi-scan CV (nscans > 1) is stored either as one eqcurve per scan (time running on
  across them) or as ONE eqcurve with the scans concatenated. In the latter each scan is
  path/Estep + 1 points (path = |Evtx1 − Ebegin| + |Evtx2 − Evtx1| + |Ebegin − Evtx2|),
  and a run stopped early leaves a shorter last scan; it is split here on that count,
  checked against the potential (every scan starts at Ebegin).
- A scan is complete when its potential reaches the vertices and ends where the method
  ends (Ebegin for a CV, Eend for an LSV), within 1.5 E steps (the last point of a run is
  often not written: 4000 of 4001 points, one step short); otherwise it is marked
  stopped. The point count is not the test: at the instrument's fastest sampling (2 ms,
  e.g. 1 V/s with 2 mV steps) DropView skips or repeats potential steps (553 of 601
  points in a complete 1 V/s scan) while the time column stays uniform. Such a curve is
  kept, with meta["irregular_E_steps"] = True: its time column does not follow the
  potential, so a CV is best fitted on the potential with time rebuilt from the rate.
- The method's E step is given as meta["dropview_E_step_V"], not "E_step_V": the app
  reads "E_step_V" as a PalmSens session's and then defaults the fit to PalmSens's
  end-of-step staircase. How SPELEC samples within a step has not been measured, so its
  curves keep the ramp default until it is.
- AD (amperometric detection: a potential step held) is read as CA; its potential array
  is written as zeros, so the column is filled with the method's E (also in meta), which
  gives the table PalmSens CA's columns. OCP writes zeros as current: that column is
  dropped. MAD (multiple-pulse amperometry) is read as "MAD", its table as stored.
- Spectra (experiment/spectrums: one shared wavelength list, one <spectrum> per time with
  counts in @data; dark and reference spectra alongside) are read by read_spectra, not
  by read_exp. 310 of the 804 files hold spectra only: read_exp refuses them.

Bounds (limits.Limits), checked before the curves are built: the file's bytes
(max_file_bytes), the decompressed characters (max_text_chars: decompression stops past
it, so a gzip bomb is refused without being expanded), the XML markup (max_json_nodes,
counted on '<' before parsing), the points of each array (max_rows) and the curves
(max_measurements). A DOCTYPE or ENTITY declaration is refused (DropView writes none, and
entity expansion is how XML inputs are made to blow up).

Inputs:  the bytes of a .exp file.
Outputs: read_exp: one palmsens.Curve per scan (or measurement): a table with
         "Time (s)", "Potential (V)", "Current (A)" in SI, plus the method values in meta
         (named as palmsens.py names them, so palmsens.scan_rate works on these curves).
         read_spectra: a Spectra (wavelengths, times, counts, dark, reference).
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
import zlib
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

from . import limits as _limits
from .palmsens import Curve

# DropView stores currents in µA (module docstring: the Cottrell check).
CURRENT_FACTOR = 1e-6
# tech@id → echem-lab technique. AD holds one potential and records current against
# time: a chronoamperogram.
TECHNIQUES = {"CV": "CV", "LSV": "LSV", "AD": "CA", "OCP": "OCP", "MAD": "MAD"}
_GZIP = b"\x1f\x8b"
# a scan start must lie this close to Ebegin, in E steps (the potentials are float32)
_START_TOL_STEPS = 0.5
# a sweep's vertices and end, in E steps: the last point of a run is often not written
# (4000 of 4001 points, ending one step short), and a fast scan may skip the vertex step
_END_TOL_STEPS = 1.5


@dataclass
class Spectra:
    """The spectra of one .exp file, as stored (counts), on one wavelength grid."""

    wavelength_nm: np.ndarray  # (n_wavelengths,)
    time_s: np.ndarray  # (n_spectra,)
    counts: np.ndarray  # (n_spectra, n_wavelengths)
    dark: np.ndarray | None  # (n_wavelengths,), None when absent
    reference: np.ndarray | None
    meta: dict = field(default_factory=dict)  # optical method, representation, version


def _decompress(raw: bytes) -> bytes:
    """The XML bytes: gunzipped (bounded by max_text_chars), or raw when not gzip."""
    budget = _limits.current()
    budget.check("max_file_bytes", len(raw), "bytes of a DropView file")
    if raw[:2] != _GZIP:
        budget.check("max_text_chars", len(raw), "characters of a DropView file")
        return raw
    d = zlib.decompressobj(16 + zlib.MAX_WBITS)  # gzip header and trailer
    try:
        out = d.decompress(raw, budget.max_text_chars + 1)
    except zlib.error as exc:
        raise ValueError(f"not a DropView file (gzip unreadable: {exc})") from None
    budget.check("max_text_chars", len(out), "characters of a decompressed DropView file")
    if not d.eof:
        raise ValueError("not a DropView file (gzip stream truncated)")
    if d.unused_data:  # DropView writes one member; anything after it is not its file
        raise ValueError("not a DropView file (data after the gzip stream)")
    return out


# The XML declaration's encoding, read before parsing
_DECLARED = re.compile(rb"^\s*<\?xml[^>]*?encoding\s*=\s*[\"']([^\"']*)[\"']", re.IGNORECASE)
# A markup declaration other than a comment or CDATA: DOCTYPE, ENTITY, ELEMENT, ATTLIST...
_DECLARATION = re.compile(r"<!(?!--|\[CDATA\[)", re.IGNORECASE)


def _parse(raw: bytes) -> ET.Element:
    """The XML root of a .exp file, bounded and without DTDs.

    DropView writes UTF-8 (all 804 real files declare it, none holds a NUL byte or a markup
    declaration), so only UTF-8 is read: a UTF-16 or UTF-32 document, or one declaring any
    other encoding, is refused before parsing, and the whole decoded text is searched for
    declarations: searching the bytes alone would let UTF-16 hide a DOCTYPE, and an unknown
    declared encoding would escape as LookupError.
    """
    xml = _decompress(raw)
    m = _DECLARED.match(xml)
    if b"\x00" in xml or (m and m.group(1).lower() not in (b"utf-8", b"utf8", b"us-ascii")):
        raise ValueError("not a DropView file (not UTF-8)")
    try:
        text = xml.decode("utf-8")
    except UnicodeDecodeError:
        raise ValueError("not a DropView file (not UTF-8)") from None
    if _DECLARATION.search(text):
        raise ValueError("not a DropView file (a DOCTYPE or ENTITY declaration)")
    _limits.current().check(
        "max_json_nodes", xml.count(b"<"), "XML markup nodes of a DropView file"
    )
    try:
        root = ET.fromstring(xml)
    except ET.ParseError as exc:
        raise ValueError(f"not a DropView file (XML unreadable: {exc})") from None
    if root.tag != "root" or root.find("experiments") is None:
        raise ValueError("not a DropView file (no experiments)")
    return root


def _numbers(text: str | None, what: str) -> np.ndarray:
    """A comma-separated list of numbers (at most max_rows of them)."""
    if not text or not text.strip():
        return np.empty(0)
    n = text.count(",") + 1
    _limits.current().check("max_rows", n, f"values of {what}")
    # an empty field is refused, not skipped: skipping it shifts this column against the
    # others; DropView writes none
    try:
        return np.array([float(x) for x in text.split(",")], dtype=float)
    except ValueError:
        raise ValueError(f"{what}: a value that is empty or not a number") from None


def _parameters(tech: ET.Element) -> dict[str, float]:
    """Every <parameter> of the method (pretreatment, common, channel 0), as floats."""
    out = {}
    for p in tech.iter("parameter"):
        key = p.get("id")
        try:
            out[key] = float(p.text)
        except (TypeError, ValueError):
            continue  # a parameter that is not a number (none seen) is left out
    return out


def _method_meta(technique: str, par: dict, tech: ET.Element) -> dict:
    """The method values echem-lab uses, in SI, named as palmsens._method_meta names them."""
    meta = {"dropview_technique": tech.get("id")}
    interval = tech.findtext("interval")
    if interval:
        meta["t_interval_s"] = float(interval)
    if technique == "CV":
        meta.update(scan_rate_V_s=par.get("Srate"), E_begin_V=par.get("Ebegin"),
                    E_vertex1_V=par.get("Evtx1"), E_vertex2_V=par.get("Evtx2"),
                    E_step_V=par.get("Estep"), n_scans=par.get("nscans"))  # fmt: skip
    elif technique == "LSV":
        meta.update(scan_rate_V_s=par.get("Srate"), E_begin_V=par.get("Ebegin"),
                    E_end_V=par.get("Eend"), E_step_V=par.get("Estep"))  # fmt: skip
    elif technique == "CA":
        meta.update(E_V=par.get("E"), t_run_s=par.get("t"))
    elif technique == "OCP":
        meta.update(t_run_s=par.get("t"))
    for key in ("Econd", "tcond", "Edep", "tdep", "tequil"):
        if key in par:
            meta[f"pretreatment_{key}"] = par[key]
    return {k: v for k, v in meta.items() if v is not None}


def _scan_points(meta: dict) -> int | None:
    """Points of one CV scan in a concatenated curve, from the method; None if unknown."""
    keys = ("E_begin_V", "E_vertex1_V", "E_vertex2_V", "E_step_V")
    if any(meta.get(k) is None for k in keys) or not meta["E_step_V"]:
        return None
    e0, v1, v2, step = (meta[k] for k in keys)
    path = abs(v1 - e0) + abs(v2 - v1) + abs(e0 - v2)
    return int(round(path / abs(step))) + 1


def _split_scans(table: pd.DataFrame, meta: dict, name: str) -> list[pd.DataFrame]:
    """A concatenated multi-scan CV cut into its scans (module docstring); ValueError when
    the method's scan length does not match the recorded potential."""
    n = _scan_points(meta)
    if n is None or n < 3:
        raise ValueError(f"{name}: {meta.get('n_scans'):g} scans in one curve, and the "
                         f"method does not give their length")  # fmt: skip
    E = table["Potential (V)"].to_numpy()
    tol = _START_TOL_STEPS * abs(meta["E_step_V"])
    starts = list(range(0, len(E), n))
    # counted before any slice is built: a tiny window splits a
    # long curve into thousands of scans
    _limits.current().check("max_measurements", len(starts), "scans of a DropView CV")
    for k in starts:
        if abs(E[k] - meta["E_begin_V"]) > tol:
            # a concatenated run with skipped or repeated steps (fast scans) does not split
            # on the method's count: refused rather than cut wrong
            raise ValueError(f"{name}: scans of {n} points expected from the method, but "
                             f"point {k} is at {E[k]:.4g} V, not E_begin (skipped or "
                             f"repeated potential steps?)")  # fmt: skip
    return [table.iloc[k : k + n].reset_index(drop=True) for k in starts]


def _complete(table: pd.DataFrame, meta: dict, technique: str) -> bool:
    """A sweep that reaches its vertices and ends where the method ends (module docstring);
    True for techniques without a sweep, or when the method lacks the values to tell."""
    if technique not in ("CV", "LSV") or "Potential (V)" not in table or table.empty:
        return True
    step = meta.get("E_step_V")
    if technique == "CV":
        stops = [meta.get("E_vertex1_V"), meta.get("E_vertex2_V")]
        end = meta.get("E_begin_V")
    else:
        stops, end = [], meta.get("E_end_V")
    if not step or end is None or any(v is None for v in stops):
        return True
    E = table["Potential (V)"].to_numpy()
    tol = _END_TOL_STEPS * abs(step)
    reached = all(np.min(np.abs(E - v)) <= tol for v in stops)
    return reached and abs(E[-1] - end) <= tol


def _irregular(table: pd.DataFrame, meta: dict, technique: str) -> bool:
    """Potential steps other than the method's E step (skipped or repeated) in a sweep."""
    step = meta.get("E_step_V")
    if technique not in ("CV", "LSV") or not step or "Potential (V)" not in table:
        return False
    dE = np.abs(np.diff(table["Potential (V)"].to_numpy()))
    return bool(np.any(np.abs(dE - abs(step)) > _START_TOL_STEPS * abs(step)))


def _table(curve: ET.Element, technique: str, name: str,
           held_E: float | None = None) -> pd.DataFrame:  # fmt: skip
    """One eqcurve's columns, in SI, with the columns the technique leaves at zero dropped."""
    pts = curve.find("points")
    if pts is None:
        raise ValueError(f"{name}: a curve without points")
    t = _numbers(pts.findtext("time"), f"{name} time")
    E = _numbers(pts.findtext("potential"), f"{name} potential")
    i = _numbers(pts.findtext("i1"), f"{name} current")
    lengths = {len(t), len(E), len(i)}
    if len(lengths) != 1:
        raise ValueError(f"{name}: arrays of different lengths {sorted(lengths)}")
    if not len(t):  # else an empty curve reads as a complete one
        raise ValueError(f"{name}: a curve without points")
    cols = {"Time (s)": t, "Potential (V)": E, "Current (A)": i * CURRENT_FACTOR}
    if technique == "CA" and not np.any(E):
        # AD writes zeros: the method's E fills the column, so the table has PalmSens CA's
        # columns and an upload mixing both instruments maps them alike;
        # without a method E the column is dropped
        if held_E is None:
            del cols["Potential (V)"]
        else:
            cols["Potential (V)"] = np.full(len(t), held_E)
    if technique == "OCP" and not np.any(i):
        del cols["Current (A)"]
    return pd.DataFrame(cols)


def read_exp(raw: bytes) -> list[Curve]:
    """Every electrochemical curve of a .exp as Curves; a multi-scan CV gives one per scan.
    Whatever the file holds, the result is curves or a ValueError (a LimitError past a
    budget): a file with spectra only is refused, as it holds no curve."""
    try:
        return _read_exp(raw)
    except (KeyError, TypeError, AttributeError, IndexError, OverflowError) as exc:
        raise ValueError(f"not a DropView file (a value of the wrong kind: "
                         f"{type(exc).__name__}: {exc})") from None  # fmt: skip


def _read_exp(raw: bytes) -> list[Curve]:
    """read_exp without its boundary."""
    root = _parse(raw)
    file_el = root.find("file")
    version = file_el.get("softwareversion") if file_el is not None else None
    budget = _limits.current()
    curves: list[Curve] = []
    for ex in root.iter("experiment"):
        tech = ex.find("tech")
        if tech is None:
            raise ValueError("not a DropView file (an experiment without a method)")
        tid = str(tech.get("id"))
        technique = TECHNIQUES.get(tid, tid)
        name = str(ex.get("name") or "Experiment")
        base = {"measurement": name, "dropview_version": version,
                "device_model": ex.get("devicemodel"),
                **_method_meta(technique, _parameters(tech), tech)}  # fmt: skip
        eq = ex.find("eqcurves")
        stored = list(eq.iter("eqcurve")) if eq is not None else []
        budget.check("max_measurements", len(curves) + len(stored), "curves of a DropView file")
        tables = [_table(c, technique, name, base.get("E_V")) for c in stored]
        n_scans = int(base.get("n_scans") or 1)
        if technique == "CV" and len(tables) == 1 and n_scans > 1:
            tables = _split_scans(tables[0], base, name)
            budget.check("max_measurements", len(tables), "scans of a DropView CV")
        for k, table in enumerate(tables, 1):
            label = name if len(tables) == 1 else f"{name} · scan {k}"
            meta = {**base, "scan": k} if len(tables) > 1 else dict(base)
            if not _complete(table, base, technique):
                label += " (stopped)"
                meta["incomplete"] = True
            if _irregular(table, base, technique):
                meta["irregular_E_steps"] = True
            if "E_step_V" in meta:  # not PalmSens's end-of-step staircase (docstring)
                meta["dropview_E_step_V"] = meta.pop("E_step_V")
            curves.append(Curve(label, technique, table, meta))
            budget.check("max_measurements", len(curves), "curves of a DropView file")
    if not curves:
        raise ValueError("the DropView file holds no electrochemical curve (spectra only?)")
    return curves


def _spectrum_values(el: ET.Element | None, what: str) -> np.ndarray | None:
    """The @data counts of a dark or reference spectrum, or None when absent."""
    if el is None or not el.get("data"):
        return None
    return _numbers(el.get("data"), what)


def read_spectra(raw: bytes) -> Spectra:
    """The spectra of a .exp's first experiment, as stored (counts); ValueError if none.
    Spectrum_0 is often an exact copy of Spectrum_1 in real files: kept, not dropped."""
    root = _parse(raw)
    ex = root.find("experiments/experiment")
    sp = ex.find("spectrums") if ex is not None else None
    if sp is None:
        raise ValueError("the DropView file holds no spectra")
    wl = _numbers(sp.get("wavelength"), "wavelengths")
    els = list(sp.iter("spectrum"))
    budget = _limits.current()
    budget.check("max_rows", len(els), "spectra of a DropView file")
    if not els or not wl.size:
        raise ValueError("the DropView file holds no spectra")
    rows, times = [], []
    for k, s in enumerate(els):
        row = _numbers(s.get("data"), f"spectrum {k}")
        if row.size != wl.size:
            raise ValueError(f"spectrum {k}: {row.size} values for {wl.size} wavelengths")
        rows.append(row)
        times.append(float(s.get("time") or "nan"))
    dark = _spectrum_values(ex.find("dark"), "dark spectrum")
    ref = _spectrum_values(ex.find("reference"), "reference spectrum")
    for what, arr in (("dark", dark), ("reference", ref)):
        if arr is not None and arr.size != wl.size:
            raise ValueError(f"{what} spectrum: {arr.size} values for {wl.size} wavelengths")
    optical = ex.find("opticalmethod")
    rep = ex.find("representation-mode/spectrum-representation")
    file_el = root.find("file")
    meta = {"dropview_version": file_el.get("softwareversion") if file_el is not None else None,
            "optical": dict(optical.attrib) if optical is not None else {},
            "representation": rep.get("value") if rep is not None else None,
            "interval_ms": sp.get("interval")}  # fmt: skip
    return Spectra(wl, np.array(times), np.vstack(rows), dark, ref, meta)


def is_exp(name: str) -> bool:
    """A DropView experiment file, by extension."""
    return bool(re.search(r"\.exp$", str(name), re.IGNORECASE))
