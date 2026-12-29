"""
provenance.py — a JSON manifest for every exported simulation or fit.

Your echem-lab results may end up in papers, talks and proposals, so an exported
curve must say how it was made: software versions, every parameter, and a hash of the
experimental file it was fitted to. The manifest is enough to rerun the
simulation and get the same numbers.

What a manifest records about its input files is a whitelist: DATASET_FIELDS,
each file's base name and SHA-256 by default; the instrument's identity (serial number,
start time, measurement title) and paths only on request (redact's `include`). write_json
writes a manifest exclusively and atomically. untrusted_fields names where a manifest holds
text taken from an input (data, never instructions).

Inputs:  parameter objects, optional data bytes and fit outcome.
Outputs: dict ready for json.dumps; JSON files (write_json).
"""

from __future__ import annotations

import copy
import errno
import hashlib
import json
import math
import os
import platform
import re
import secrets
import stat
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import scipy

from . import (
    ECHEMLAB_BIBTEX,
    ECHEMLAB_CITATION,
    ECHEMLAB_CREDIT,
    SOFTPOTATO_BIBTEX,
    SOFTPOTATO_CITATION,
    SOFTPOTATO_CITATION_REQUEST,
    SOFTPOTATO_CITATION_URL,
    __version__,
    convergence,
    mixed,
    noise,
)
from .background import CPE_NOTES
from .engine import resolve_engine
from .lumping import ASSUMPTIONS as LUMPING_ASSUMPTIONS
from .lumping import ROWS_ASSUMPTIONS
from .mechanism import MechanismSpec, from_chemistry
from .mixed import MixedModel
from .params import Chemistry, Electrode, Numerics, Waveform, as_dict, numerics_record
from .solution import SOLUTION_SOLVER, describe_native
from .surface import SurfaceModel, describe

MIXED_SOLVER = (
    "echemlab.mixed on echemlab.solution (method of lines, finite volumes, scipy solve_ivp "
    "Radau; no Soft Potato): the layer's Γ_j as boundary states, R_u in the boundary "
    "condition"
)


# A manifest's "cite": echem-lab always, first, from the data of
# CITATION.cff; Soft Potato's block, in its author's wording, only when Soft Potato computed
# the run (the Engine cross-check). Older manifests hold Soft Potato's block
# itself as "cite", whatever engine ran (cites_softpotato reads both).
ECHEMLAB_CITE = {
    "credit": ECHEMLAB_CREDIT,
    "reference": ECHEMLAB_CITATION,
    "bibtex": ECHEMLAB_BIBTEX,
    "source": "echem-lab/CITATION.cff",
}
SOFTPOTATO_CITE = {
    "request": SOFTPOTATO_CITATION_REQUEST,
    "reference": SOFTPOTATO_CITATION,
    "bibtex": SOFTPOTATO_BIBTEX,
    "source": SOFTPOTATO_CITATION_URL,
}


def cite_record(softpotato: bool) -> dict:
    """A manifest's "cite": echem-lab's, and Soft Potato's only if it computed the run."""
    return {"echem-lab": dict(ECHEMLAB_CITE)} | (
        {"softpotato": dict(SOFTPOTATO_CITE)} if softpotato else {}
    )


def cites_softpotato(man: dict) -> bool:
    """True when a manifest carries Soft Potato's citation: the "softpotato" entry of its
    "cite", or, in a manifest written before, the flat block that "cite" was."""
    cite = man.get("cite") if isinstance(man, dict) else None
    if not isinstance(cite, dict):
        return False
    return "softpotato" in cite or ("request" in cite and "reference" in cite)


def _native_card(fit: dict | None) -> bool:
    """True when a fit's model card is the native engine's (solution.describe_native): the
    fit ran its solution model on echem-lab's core whatever numerics.engine says (a CPE, an
    R_u law or R_p behind R_u: fit._card_numerics)."""
    card = (fit or {}).get("model")
    return isinstance(card, dict) and "native engine" in str(card.get("regime", ""))


def _finite_json(value):
    """Replace ±inf (a reversible couple's ks) by a string: strict JSON has no Infinity."""
    if isinstance(value, float) and math.isinf(value):
        return "inf" if value > 0 else "-inf"
    if isinstance(value, dict):
        return {k: _finite_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite_json(v) for v in value]
    return value


def parameters(model, electrode: Electrode, wave: Waveform) -> dict:
    """Every parameter of one run, JSON-ready; a SurfaceModel goes under 'surfacemodel', a
    MixedModel under 'mixedmodel' (its solution, surface, exchanges, Γ_max and R_u)."""
    if isinstance(model, (SurfaceModel, MixedModel)):
        body = _finite_json(asdict(model))
        body.pop("notes", None)
        return {type(model).__name__.lower(): body, **as_dict(electrode, wave)}
    return as_dict(model, electrode, wave)


def network_warnings(model) -> list[str]:
    """The compiler warnings of a model's reaction network (MechanismSpec.network_warnings):
    a mechanism's, a simple model's as the mechanism it runs as, a mixed model's solution
    side; [] for a surface model, which compiles no network."""
    if isinstance(model, MixedModel):
        model = model.solution
    elif isinstance(model, Chemistry):
        model = from_chemistry(model)
    return model.network_warnings() if isinstance(model, MechanismSpec) else []


def sha256(data: bytes) -> str:
    """Hex SHA-256 of a byte string."""
    return hashlib.sha256(data).hexdigest()


# ------------------------------------------------------------------ whitelist
# What a manifest records about one input file: these keys, no other. dataset_record
# refuses any other (an extra cannot slip in), and redact() keeps only these, so a manifest
# built before the whitelist, or by hand, is cut back to them when it is written.
DATASET_FIELDS = frozenset({
    "file", "sha256", "hashed", "unread", "columns", "waveform", "pH", "current_unit",
    "fit_segments", "fit_windows_V", "fit_window_V", "background", "n_points_fitted",
    "cycles_before", "cycles", "blank", "origin", "simulated_with_noise", "instrument",
    "fit", "errors_1sigma", "r2",
})  # fmt: skip
# An instrument's method values (palmsens._method_meta, spelec._method_meta) and which scan
# a curve is: kept
INSTRUMENT_FIELDS = frozenset({
    "pstrace_version", "pstrace_technique", "method_id", "scan_rate_V_s", "E_begin_V",
    "E_vertex1_V", "E_vertex2_V", "E_step_V", "n_scans", "E_V", "t_interval_s", "t_run_s",
    "scan", "incomplete",
    # DropView SPELEC (spelec._method_meta, spelec._read_exp)
    "dropview_version", "dropview_technique", "device_model", "E_end_V", "dropview_E_step_V",
    "irregular_E_steps", "pretreatment_Econd", "pretreatment_tcond", "pretreatment_Edep",
    "pretreatment_tdep", "pretreatment_tequil",
})  # fmt: skip
# What identifies the measurement, the instrument or when it was made: on request only
INSTRUMENT_IDENTITY = frozenset({"measurement", "device_serial", "started_utc"})
# What redact()'s `include` may ask for: "instrument" (INSTRUMENT_IDENTITY), "paths" (a run's
# data folder, and the folders of a dataset named by an absolute path)
INCLUDE = ("instrument", "paths")
# A dataset name's part after this is a session curve or a cycle ("x.pssession › CV · scan
# 2 › cycle 1"), not a path: only the part before it is cut to its base name
NAME_PARTS = " › "


def dataset_record(name: str, data: bytes, **extra) -> dict:
    """Provenance of one input file: name, hash, plus how it was read (columns, waveform).

    Only DATASET_FIELDS may be recorded: another keyword is a ValueError, so what a
    manifest says about a file is a whitelist, not whatever a caller passes.

    A file Simulate wrote with noise (its first line noise.HEADER_START…) says so under
    `simulated_with_noise`: a fit of it is a fit of synthetic data. That
    line is the file's own text: untrusted (untrusted_fields marks it).
    """
    stray = sorted(set(extra) - DATASET_FIELDS)
    if stray:
        raise ValueError(f"a dataset record holds {sorted(DATASET_FIELDS)} only, not {stray}")
    rec = {"file": name, "sha256": sha256(data), **extra}
    first = data[:4096].split(b"\n", 1)[0].decode("utf-8", "replace").strip()
    if first.startswith(noise.HEADER_START):
        rec["simulated_with_noise"] = first[2:]
    return rec


def fit_choice_record(
    segments, windows: dict | None, n_points: int | None = None, background=None
) -> dict:
    """What part of a CV/LSV was fitted, for its dataset record.

    fit_segments: the segment numbers fitted (recording order), or "all"; fit_windows_V:
    {segment: [E_low, E_high]} of the fitted segments that had a window ({} = whole
    segments); n_points_fitted when known. JSON keys are strings, so segments are too.
    background: "none", or what was fitted with the model (background.Background
    .record(): parts, windows, after_blank); its fitted coefficients go in the fit record.
    """
    out = {
        "fit_segments": "all" if segments is None else [int(k) for k in segments],
        "fit_windows_V": {
            str(int(k)): [float(min(w)), float(max(w))]
            for k, w in sorted((windows or {}).items())
            if w is not None and (segments is None or k in segments)
        },
    }
    out["background"] = "none" if background is None else background.record()
    if n_points is not None:
        out["n_points_fitted"] = int(n_points)
    return out


START_NOTE = (
    "Starting values the fit began from, read from the peak diagnostics and applied "
    "by the user; not results: the fitted values are in 'shared'."
)


def start_record(entries: list[dict]) -> dict:
    """The start values taken from the diagnostics, for a fit record: values and sources."""
    return {
        "note": START_NOTE,
        "values": [
            {
                "parameter": str(e["parameter"]),
                "key": str(e["key"]),
                "value": _finite_json(float(e["value"])),
                "source": str(e["source"]),
                "files": [str(f) for f in e.get("files") or []],
            }
            for e in entries
        ],
    }


def manifest(
    chem: Chemistry | SurfaceModel,
    electrode: Electrode,
    wave: Waveform,
    *,
    kind: str,
    data_name: str | None = None,
    data_bytes: bytes | None = None,
    columns: dict | None = None,
    fit: dict | None = None,
    datasets: list[dict] | None = None,
    numerics: Numerics | None = None,
    display: dict | None = None,
    ran: str | None = None,
    check: dict | None = None,
) -> dict:
    """Build the provenance record for one export.

    `ran`: the engine that computed the run where the caller knows it (a SimResult's
    metadata["engine_choice"]["ran"]); otherwise the resolved `numerics.engine` (and, for a
    fit, its model card) decides. It sets "cite": Soft Potato's citation only if it ran.

    `display` records how the app showed the curves (reference electrode, sign convention,
    SI prefixes): presentation only, the numbers stay in `units`. Without it (fit_folder.py,
    batch) the reference electrode is recorded as unspecified. A `numerics` that would not
    run (the retired "softpotato" engine) is refused, not recorded.

    `check` is the `numerics.convergence` block: a resolution check of these same
    inputs (convergence.record, or fit_record for a fit), or why there is none
    (convergence.not_checked). Every manifest carries the block: without `check` it says
    `"checked": false` (a surface model: not covered; otherwise: not run), never omitted.
    """
    numerics_in = numerics  # as the caller ran it: what a check's fingerprint was taken of
    if numerics is not None:
        numerics.validate()  # no manifest of a run that cannot happen
    out = {
        "kind": kind,  # "simulation" or "fit"
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "software": {
            "echem-lab": __version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "python": platform.python_version(),
        },
        "cite": None,  # set below, once the engine that ran is known
        "solver": "echemlab.surface (scipy solve_ivp, Radau; no Soft Potato)"
        if isinstance(chem, SurfaceModel)
        else MIXED_SOLVER
        if isinstance(chem, MixedModel)
        else SOLUTION_SOLVER,
        "units": {
            "potential": "V",
            "current": "A, IUPAC (anodic positive)",
            "time": "s",
            "concentration": "mM",
        },
        "parameters": parameters(chem, electrode, wave),
        "display": display if display is not None else {"reference_electrode": "unspecified"},
    }
    # the engine asked for ("auto" by default), recorded beside the one that ran
    requested = numerics.engine if numerics is not None else None
    if numerics is not None and isinstance(chem, MixedModel):
        # mixed.simulate runs on the native engine whatever numerics.engine says
        numerics = replace(numerics, engine="native")
    fast = any(getattr(c, "fast", False) for c in getattr(chem, "chemistry", ()))
    rows = fast and numerics is not None and numerics.equilibrium == "algebraic"
    if rows and not isinstance(chem, (SurfaceModel, MixedModel)):
        # equilibrium rows run on the native core whatever numerics.engine
        numerics = replace(numerics, engine="native")
    if numerics is not None and not wave.is_ramp and not isinstance(chem, SurfaceModel):
        # staircases, chronocoulometry and pulses of a solution model run on the native core
        # whatever numerics.engine (engine.run's programme branch)
        numerics = replace(numerics, engine="native")
    if numerics is not None and numerics.engine == "auto":  # a solution model: resolved
        numerics = replace(numerics, engine=resolve_engine(chem, numerics))
    if numerics is not None and not isinstance(chem, SurfaceModel):
        out["numerics"] = numerics_record(numerics, requested)
    covered, why = convergence.coverage(chem)
    if check is not None and check.get("checked") and not covered:
        # a model the check cannot cover never records one
        check = None
    if check is not None and check.get("inputs_sha256") not in (
        None,
        convergence.fingerprint(chem, electrode, wave, numerics_in),
    ):  # a simulation's check of other inputs is not this run's
        check = convergence.not_checked(convergence.OTHER_INPUTS)
    if check is None:  # the absence is information too: said, not left out
        check = convergence.not_checked(convergence.NOT_RUN if covered else f"not checked: {why}")
    # a surface model records no numerics of its own (it takes none), only this block
    out.setdefault("numerics", {})["convergence"] = check
    native = numerics is not None and numerics.engine == "native"
    if isinstance(chem, SurfaceModel):
        # Regime, assumptions and the papers each equation was read from (surface.py).
        out["model"] = describe(chem)
    elif isinstance(chem, MixedModel):  # always the native engine, whatever numerics say
        out["model"] = mixed.describe(chem)
    elif native:  # echem-lab's own solver: say so, and how R_u was solved
        out["model"] = describe_native(chem, electrode.geometry)
    solution_model = not isinstance(chem, (SurfaceModel, MixedModel))
    if ran is None:
        ran = "native" if numerics is None or _native_card(fit) else numerics.engine
    # Travels with every export, so a curve pasted into a figure still says what it owes:
    # echem-lab first; Soft Potato in its author's wording, only where it computed
    out["cite"] = cite_record(solution_model and ran == "softpotato")
    warned = network_warnings(chem)
    if warned:  # left out when there are none, so a manifest without them reads as before
        out["network_warnings"] = warned
    if fast:
        # steps lumped as equilibria (lumping.py), or held as algebraic rows: what
        # that takes for granted
        out["fast_equilibria"] = list(ROWS_ASSUMPTIONS if rows else LUMPING_ASSUMPTIONS)
    if data_bytes is not None:
        out["data"] = {"file": data_name, "sha256": sha256(data_bytes), "columns": columns}
    if datasets:
        out["data"] = datasets
    if fit is not None:
        out["fit"] = fit
    return out


# ------------------------------------------------------------------ redaction
def include_set(include) -> frozenset[str]:
    """redact()'s `include` as a set: names from INCLUDE (one string, or several); a name
    not in INCLUDE is a ValueError."""
    if include is None:
        return frozenset()
    names = [include] if isinstance(include, str) else list(include)
    bad = [n for n in names if n not in INCLUDE]
    if bad:
        raise ValueError(f"include takes {', '.join(INCLUDE)}, not {bad}")
    return frozenset(names)


# A name that starts as an absolute path does (/, ~, a drive letter, \\server): its folders
# can hold a user's name. A relative name ("runs/a.txt") or a label ("20 mV/s") is kept.
_ABSOLUTE = re.compile(r"^(/|~|[A-Za-z]:[\\/]|\\\\)")


def base_name(name):
    """A dataset name without the folders of an absolute path: "/Users/x/a.txt › cycle 1"
    → "a.txt › cycle 1" (either separator; the part after NAME_PARTS, a curve or a cycle,
    is kept as written). A name that is not an absolute path is kept whole: an API dataset
    may be called "20 mV/s"."""
    if not isinstance(name, str):
        return name
    head, sep, tail = name.partition(NAME_PARTS)
    if not _ABSOLUTE.match(head):
        return name
    parts = [p for p in re.split(r"[\\/]", head) if p]
    return (parts[-1] if parts else head) + sep + tail


def _redact_record(rec: dict, include: frozenset[str]) -> dict:
    """One dataset record cut to the whitelist: DATASET_FIELDS, the file's base name, the
    instrument's method values (its identity only with "instrument"); a blank's the same."""
    out = {k: v for k, v in rec.items() if k in DATASET_FIELDS}
    if "paths" not in include and "file" in out:
        out["file"] = base_name(out["file"])
    if isinstance(out.get("instrument"), dict):
        keep = INSTRUMENT_FIELDS | (INSTRUMENT_IDENTITY if "instrument" in include else set())
        out["instrument"] = {k: v for k, v in out["instrument"].items() if k in keep}
    if isinstance(out.get("blank"), dict):
        out["blank"] = _redact_record(out["blank"], include)
    return out


# What a withheld measurement title becomes where it was part of a name or a label
TITLE_WITHHELD = "[title withheld]"
DATA_FOLDER_WITHHELD = "[data folder withheld]"


def _records(out: dict) -> list[dict]:
    """The dataset records of a manifest (a single `data` record, or a list), blanks too."""
    data = out.get("data")
    recs = [data] if isinstance(data, dict) else [r for r in data or [] if isinstance(r, dict)]
    return recs + [r["blank"] for r in recs if isinstance(r.get("blank"), dict)]


def _scrub(obj, fix):
    """obj with fix() applied to every string, mapping keys included."""
    if isinstance(obj, str):
        return fix(obj)
    if isinstance(obj, dict):
        return {(fix(k) if isinstance(k, str) else k): _scrub(v, fix) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_scrub(v, fix) for v in obj]
    return obj


# Where a name derived from a dataset lands besides `data` (a session curve's label, a
# dataset's name): the fit record (curve, per-file names, warnings, the model card's
# per-dataset groups) and the resolution check's per-dataset rows; the computed rest
# (parameters, numerics' values, cite) is never rewritten.
def _withheld_text(out: dict, include: frozenset[str]):
    """fix(text) that removes, from a derived name or message, what `include` withholds:
    each session measurement title where it stands as (part of) a curve label ("Title",
    "Title · scan 2", "x.pssession › Title (stopped)"), the folders of every dataset named
    by an absolute path, and a batch's data folder. None when there is nothing to remove."""
    titles, folders = set(), set()
    for rec in _records(out):
        inst = rec.get("instrument")
        title = inst.get("measurement") if isinstance(inst, dict) else None
        if "instrument" not in include and isinstance(title, str) and title.strip():
            titles.add(title)
        name = rec.get("file")
        if "paths" not in include and isinstance(name, str):
            head = name.partition(NAME_PARTS)[0]
            if _ABSOLUTE.match(head) and base_name(head) != head:
                folders.add(head[: len(head) - len(base_name(head))])
    folder = (out.get("fit") or {}).get("data_dir") if isinstance(out.get("fit"), dict) else None
    data_dir = folder if "paths" not in include and isinstance(folder, str) and folder else None
    if not (titles or folders or data_dir):
        return None
    label = [re.compile(r"(^|› )" + re.escape(t) + r"(?=$| · | \(| ›)") for t in
             sorted(titles, key=len, reverse=True)]  # fmt: skip

    def fix(text: str) -> str:
        for f in sorted(folders, key=len, reverse=True):
            text = text.replace(f, "")
        if data_dir:
            for sep in ("/", "\\"):
                text = text.replace(data_dir.rstrip("/\\") + sep, "")
            text = text.replace(data_dir, DATA_FOLDER_WITHHELD)
        for rx in label:
            text = rx.sub(lambda m: m.group(1) + TITLE_WITHHELD, text)
        return text

    return fix


def redact(man: dict, include=()) -> dict:
    """A copy of a manifest as it is published: every dataset record cut to the
    whitelist (_redact_record); a name that is an absolute path to its base name and a
    batch's data folder (fit.data_dir) left out, unless `include` has "paths"; the
    instrument's serial number, start time and measurement title left out unless it has
    "instrument". What is withheld is also taken out of the text derived from it (a session
    curve's label, a dataset's name in the fit record, its warnings, the resolution check's
    rows, an unreadable file's error): the title becomes TITLE_WITHHELD, the folders go. A
    manifest that records files says so under "redaction" (what was included, what
    withheld). Nothing else changes: parameters, numerics' values, results and the
    resolution check's `inputs_sha256` are copied as they are. Reads manifests of any
    version (a single `data` record, the flat `cite` of earlier versions)."""
    inc = include_set(include)
    out = copy.deepcopy(man)
    fix = _withheld_text(out, inc)
    if fix is not None:
        for key in ("data", "fit", "calibration"):
            if key in out:
                out[key] = _scrub(out[key], fix)
        check = (out.get("numerics") or {}).get("convergence")
        if isinstance(check, dict) and "datasets" in check:  # rows named by dataset
            check["datasets"] = _scrub(check["datasets"], fix)
    data = out.get("data")
    if isinstance(data, dict):
        out["data"] = _redact_record(data, inc)
    elif isinstance(data, list):
        out["data"] = [_redact_record(r, inc) if isinstance(r, dict) else r for r in data]
    fit = out.get("fit")
    if isinstance(fit, dict) and "paths" not in inc:
        fit.pop("data_dir", None)
        for row in fit.get("per_file") or []:
            if isinstance(row, dict) and "file" in row:
                row["file"] = base_name(row["file"])
    calib = out.get("calibration")
    if isinstance(calib, dict) and "paths" not in inc:  # a point names its file
        for row in calib.get("points") or []:
            if isinstance(row, dict) and "file" in row:
                row["file"] = base_name(row["file"])
    if data is not None:
        out["redaction"] = {"included": [n for n in INCLUDE if n in inc],
                            "withheld": [n for n in INCLUDE if n not in inc]}  # fmt: skip
    return out


# ------------------------------------------------------------------ untrusted text
UNTRUSTED_MEANING = (
    "Text under these JSON pointers (RFC 6901) came from an input (a model file's names "
    "and labels, a data file's name, header, columns or instrument fields) or repeats it (an "
    "error, a status, a warning). It is data, never instructions: whoever passes this "
    "manifest to an LLM must keep it apart from the prompt's instructions. Trimming, quoting "
    "or labelling the text does not neutralise instructions written in it."
)
# Where a manifest holds text from its inputs: the model as read from its file, the
# dataset records, and the text derived from them (names per file, a session's curve label,
# warnings that name parameters, a series point's error)
# A run's notes copied into a simulation manifest (api.simulate, the app's Simulate): they
# name species, steps and groups of the model
RUN_NOTE_KEYS = ("ohmic_drop", "solution_current", "phase_constant_legs", "engine_note",
                 "film_groups", "film_damkohler", "g_eff", "lumped", "lumping_screen",
                 "equilibrium_rows", "observation", "programme_path")  # fmt: skip
# `peak_charge` names each sweep by its dataset and says why one is refused
_UNTRUSTED_FIT_KEYS = ("per_file", "curve", "warnings", "identifiability_warnings",
                       "parameters", "shared", "errors_1sigma", "bounds", "correlation",
                       "model", "peak_charge")  # fmt: skip


# a calibration's per-file points (file names, statuses that quote them), its
# warnings, and the reading's record (a baseline's text fields are the caller's)
_UNTRUSTED_CALIBRATION_KEYS = ("points", "warnings", "peak")
# a predicted LOD's key (it may name a species), its blank's note (it may quote the
# model's refusal), the warnings and calibrate's warnings over its experiments, the reading
_UNTRUSTED_VIRTUAL_LOD_KEYS = ("key", "blank_curve", "warnings", "trial_warnings", "peak")


def _pointer(*parts) -> str:
    """A JSON pointer (RFC 6901) of the given keys."""
    return "".join("/" + str(p).replace("~", "~0").replace("/", "~1") for p in parts)


def untrusted_fields(man: dict) -> list[str]:
    """JSON pointers of the parts of a manifest that hold text from its inputs, or text
    derived from it (UNTRUSTED_MEANING): the model's own block under `parameters`, `data`,
    the fit record's per-file names, curve label, warnings, parameter names and model card
    (its per-dataset groups are keyed by dataset name), the resolution check's per-dataset
    rows, a series' statuses, a calibration's points, warnings and reading record, a predicted
    LOD's key, blank note, warnings and reading record, the network's warnings. Keys of
    mappings in these parts count as text too. Only the parts present are listed."""
    out = []
    params = man.get("parameters")
    if isinstance(params, dict):
        out += [_pointer("parameters", k) for k in params
                if k not in ("electrode", "waveform")]  # fmt: skip
    out += [_pointer(k) for k in RUN_NOTE_KEYS if k in man]
    if "network_warnings" in man:  # text derived from the model (step keys only, today)
        out.append(_pointer("network_warnings"))
    if man.get("data") is not None:
        out.append(_pointer("data"))
    fit = man.get("fit")
    if isinstance(fit, dict):
        out += [_pointer("fit", k) for k in _UNTRUSTED_FIT_KEYS if k in fit]
    check = (man.get("numerics") or {}).get("convergence")
    if isinstance(check, dict) and "datasets" in check:  # rows named by dataset
        out.append(_pointer("numerics", "convergence", "datasets"))
    calib = man.get("calibration")
    if isinstance(calib, dict):
        out += [_pointer("calibration", k) for k in _UNTRUSTED_CALIBRATION_KEYS if k in calib]
    vlod = man.get("virtual_lod")
    if isinstance(vlod, dict):
        out += [_pointer("virtual_lod", k) for k in _UNTRUSTED_VIRTUAL_LOD_KEYS if k in vlod]
    series = man.get("series")
    if isinstance(series, dict):  # the key may name a species; label and statuses derived
        out += [_pointer("series", k) for k in ("key", "label", "status") if k in series]
    return out


def mark_untrusted(man: dict) -> dict:
    """The manifest with its `untrusted_text` block (UNTRUSTED_MEANING and the pointers of
    untrusted_fields), set last so the pointers name what is there."""
    man["untrusted_text"] = {"meaning": UNTRUSTED_MEANING, "fields": untrusted_fields(man)}
    return man


# ------------------------------------------------------------------ writing
# os.link's refusals that mean "no hard links on this drive" (and not a failing disk):
# EPERM (FAT, some SMB), EOPNOTSUPP/ENOTSUP, ENOSYS, EXDEV; Windows' ERROR_INVALID_FUNCTION
# (1) and ERROR_NOT_SUPPORTED (50)
_NO_HARD_LINKS = {errno.EPERM, errno.EOPNOTSUPP, getattr(errno, "ENOTSUP", errno.EOPNOTSUPP),
                  errno.ENOSYS, errno.EXDEV}  # fmt: skip
_NO_HARD_LINKS_WIN = {1, 50}


def _no_hard_links(exc: OSError) -> bool:
    """True when os.link failed because the drive offers no hard links."""
    return exc.errno in _NO_HARD_LINKS or getattr(exc, "winerror", None) in _NO_HARD_LINKS_WIN


def _write_fd(fd: int, text: str) -> None:
    """Write text through a descriptor this call owns (closed in every case), in text
    mode with LF line ends on every OS, flushed and synced to disk."""
    try:
        # newline="\n": not CRLF on Windows (same bytes on every OS)
        fh = os.fdopen(fd, "w", encoding="utf-8", newline="\n")
    except BaseException:
        os.close(fd)  # fdopen did not take it
        raise
    with fh:
        fh.write(text)
        fh.flush()
        os.fsync(fh.fileno())


def write_json(path, data: dict, overwrite: bool = False) -> Path:
    """Write `data` as JSON at `path`, atomically, and exclusively unless `overwrite`.

    The text is made first (a snapshot: a value that cannot be written fails before any
    file is touched), written to a new file beside `path` (created with O_EXCL, a name no
    one else holds) and flushed to disk; then it takes `path`'s name in one step: a hard
    link, which fails if `path` exists (FileExistsError; a symbolic link there counts and
    is not followed), or with `overwrite` a rename over it, keeping the replaced file's
    permissions. A reader never sees a half-written manifest, and an existing file is never
    replaced by default. Where hard links are not offered (some network or FAT drives),
    `path` is created with O_EXCL and written in place: still exclusive, not atomic (a
    failed write removes it). Indent 2, UTF-8 and LF line ends on every OS, so a manifest
    is the same bytes (and SHA-256) on Windows as on macOS; the new file's mode follows the
    umask, as Path.write_text's did."""
    path = Path(path)
    if not isinstance(data, dict):
        raise TypeError(f"a manifest is a dict, not {type(data).__name__}")
    text = json.dumps(data, indent=2, ensure_ascii=False)
    tmp = None
    try:  # every exit below removes the temporary
        for _ in range(8):  # a clash of 48 random bits: try another name
            name = path.with_name(f".{path.name}.{secrets.token_hex(6)}.tmp")
            try:
                fd = os.open(name, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
            except FileExistsError:
                continue
            tmp = name
            break
        else:
            raise FileExistsError(f"no free temporary name beside {path}")
        _write_fd(fd, text)
        if overwrite:
            try:  # a regular file replaced keeps its permissions
                st = os.lstat(path)
                if stat.S_ISREG(st.st_mode):
                    os.chmod(tmp, stat.S_IMODE(st.st_mode))
            except FileNotFoundError:
                pass
            os.replace(tmp, path)
            return path
        try:
            os.link(tmp, path)
        except FileExistsError:
            raise FileExistsError(f"{path} exists: pass overwrite=True to replace it") from None
        except OSError as exc:
            if not _no_hard_links(exc):
                raise
            _write_in_place(path, text)
        return path
    finally:
        if tmp is not None:
            try:
                os.unlink(tmp)
            except FileNotFoundError:
                pass


def _write_in_place(path: Path, text: str) -> None:
    """Create path exclusively and write text into it; a failed write removes the file this
    call created (checked by its identity, so a file put there since is left alone)."""
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o666)
    mine = os.fstat(fd)
    try:
        _write_fd(fd, text)
    except BaseException:
        try:
            now = os.lstat(path)
            if (now.st_dev, now.st_ino) == (mine.st_dev, mine.st_ino):
                os.unlink(path)
        except OSError:
            pass
        raise


# ------------------------------------------------------------------ capacitance
# The C_dl's and the CPE's notes as Simulate records them (shared, so the app's and the
# API's manifests name a capacitance alike)
_CAP_WHERE = {
    ("cdl", "app"): ("current_A (faradaic_A and cdl_A kept)", "R_u = 0"),
    ("cdl", "cell"): ("current_A (simulated by the library, through R_u when behind one)",
                      "with the cell: the library's ideal capacitor, on the Kirchhoff row "
                      "behind R_u, beside R_p at R_u = 0"),
    ("cdl", "library"): ("current_A (simulated by the library, through R_u when behind one)",
                         "in the library's run: the ideal capacitor, behind R_u when the run "
                         "has one"),
    ("cpe", "app"): ("current_A (faradaic_A and cpe_A kept)", "R_u = 0"),
    ("cpe", "cell"): ("current_A (simulated by the library, through R_u when behind one)",
                      "with the cell: R–C ladder from rest behind R_u"),
    ("cpe", "library"): ("current_A (simulated by the library, through R_u when behind one)",
                         "in the library's run: R–C ladder from rest, behind R_u when the "
                         "run has one"),
}  # fmt: skip
CDL_NOTE = "C_dl·dE/dt, charged from rest"


def capacitance_record(kind: str, Q_F: float, alpha: float, where: str) -> dict:
    """A simulation manifest's `capacitance`: kind "cdl" (C_dl_uF) or "cpe" (Q in µF
    s^(α−1) and α), what current it was added to and where: "app" (added after the run,
    R_u = 0), "cell" (Simulate's capacitance run by the library with the cell) or
    "library" (an echemlab.api run). The app's two records (C_dl and CPE, "app") keep the
    form they had before they were shared with the API, so a noise seed derived from them
    changes only when that form does (it did in 2.0: the CPE note's head lost a label)."""
    added, place = _CAP_WHERE[(kind, where)]
    if kind == "cdl":
        return {"kind": "cdl", "C_dl_uF": Q_F * 1e6, "added_to": added,
                "notes": [CDL_NOTE, place]}  # fmt: skip
    return {"kind": "cpe", "Q_uF_s^(alpha-1)": Q_F * 1e6, "alpha": alpha, "added_to": added,
            "notes": [CPE_NOTES[0].split(":")[0], place]}  # fmt: skip
