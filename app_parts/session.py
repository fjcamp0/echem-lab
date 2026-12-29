"""Session file: every input of the app saved to one YAML, and loaded back.

Saved (config.session_to_yaml), from an allowlist, never a dump of Streamlit's state:
- the fit.yaml of the current model when it is complete (FitConfig reused: fit_folder.py
  reads a session file as that fit.yaml; the builder's loader reads its `mechanism`);
- `app`, what the app restores from: the model kind; every sidebar value (sidebar.HELD,
  which also holds the kinds not shown, and Simulate's capacitance: a CPE or C_dl; a session
  saved with a CPE checkbox reads it as the kind), the solution R_u
  and the Display block; the builder's mechanism and tables, each builder entry's own
  (tpl_kept) and its pending entry; the mixed form and its own builder; in Fit data the
  example flag, the per-file waveform edits (by name and SHA-256), the column mapping by
  column name, the segments fitted and their windows (a session saved with one fit
  window restores it as the same window on every segment), the background baseline of step 3
  and its capacitance (C_dl or a CPE, its α and share-Q), the parameters to fit,
  the search ranges, the iteration and time limits, the resolution check switch, the
  residual view, the cycles fitted (cycle 1, k, all or each); the peak settings of
  Diagnose (peak_key: each wave's baselines, windows, points and range, the waves per
  sweep, the pair of segments read, smoothing, polynomial order, R_u correction, n, the
  analysis range; every cycle read, Nicholson's ratio); the start values taken from
  the diagnostics with their sources (the values themselves are the sidebar's, this
  records where they came from); the mechanism text: the mode (Text or Tables), the
  text, the values of its variables list and the settings it keeps (pH, R_u, T...);
- `files`: the name, size and SHA-256 of each data file and blank. Never their contents.

Not saved: results (fits, series, convergence checks), uploads themselves, the settings of
the Series tab and of the ΔE_p panel, and the peak panel's baseline comparison and the curve
it inspects.

Loading replaces every input. A file is read at the end of a run and applied at the start
of the next one, before any widget is drawn (a widget's value cannot be set once it is).
A session restores from `app`. A 1.0 fit.yaml, mechanism or mixed-model file is converted:
its model, electrode, technique and numerics become the widget values that build them, its
fit choices the Fit tab's. In both cases what the restored inputs build is compared with the
file's model part at the end of that run, and any difference is reported (a hand-edited
session, or a fit.yaml setting the app has no field for).
"""

from __future__ import annotations

import math
import numbers
import re
from dataclasses import replace

import pandas as pd
import streamlit as st
import yaml

from app_parts import background_panel as bgp
from app_parts import cell_panel as cp
from app_parts import cycles_panel as cyc
from app_parts import display as dsp
from app_parts import literature_panel as lp
from app_parts import restore as rs
from app_parts import sidebar as sb
from app_parts import simulate_tab as simt
from app_parts import text_mode as tm
from app_parts.common import (
    CURRENT_UNITS,
    CUSTOM,
    MIXED,
    OLD_KINDS,
    OLD_REGIMES,
    SOLUTION,
    SOLUTION_KINETICS,
    SURFACE,
    SURFACE_KINETICS,
    SURFACE_REGIMES,
)
from app_parts.fit_cv import ACQ_CHOICES, ACQ_COLUMN, RESID_RELATIVE, STEP_COLUMN, WAVE_EDITS
from app_parts.fit_tab import EXAMPLE_KEY
from app_parts.mixed_form import LAW_KEYS, MIXED_BASE, MIXED_HELD, MIXED_LAWS, SOL_PREFIX
from app_parts.mixed_form import SQUARE_KINETIC_KEYS as MIXED_SQUARE_KINETIC
from app_parts.peaks_panel import PEAK_BASELINES
from app_parts.sidebar import (
    DISC,
    ENGINE_KEY,
    ENGINE_LABELS,
    ENTRY_KEY,
    ENTRY_PENDING,
    EQUILIBRIUM_KEY,
    EQUILIBRIUM_LABELS,
    GEOMETRIES,
    HELD,
    KIND_KEY,
    KIND_LAST,
    LAYER_TECHNIQUES,
    MECHANISMS,
    MODEL_KINDS,
    OLD_ENGINES,
    OLD_ENTRIES,
    OTHER_SHAPE,
    PULSE_LABELS,
    PULSE_SAMPLING,
    RU_KEPT,
    RU_KEY,
    RU_NOTICE,
    RU_PENDING,
    SAMPLING_LABELS,
    SOLUTION_TECHNIQUES,
    SWV_RESIDUALS,
    T_KEPT,
    T_KEY,
    T_PENDING,
    TPL_FROM,
    TPL_KEPT,
    current_numerics,
    electrode_widgets,
    staircase_gamma_key,
)
from app_parts.start_panel import APPLIED as START_APPLIED
from app_parts.working_plot import LOADED_KEY
from echemlab import background as bgm
from echemlab import io, scheme
from echemlab import reference as refel
from echemlab.config import (
    END_OF_STEP_NOTE,
    MODEL_KEYS,
    FitConfig,
    ReadSpec,
    SessionFile,
    mechanism_body,
    mechanism_from_body,
    model_parts,
    palmsens_origin,
    read_session,
    session_to_yaml,
    to_yaml,
)
from echemlab.elements import CELL_KEYS, cell_from_record
from echemlab.engine import rows_numerics
from echemlab.mechanism import TEMPLATES
from echemlab.mixed import MixedModel
from echemlab.params import NUMERICS_PRESETS, Acquisition, Chemistry, Numerics, Waveform
from echemlab.surface import SurfaceModel

PENDING = "session_pending"  # (file name, SessionFile) to apply at the start of the next run
LOADED = "session_loaded"  # file_id of the session upload already applied
CHECK = "session_check"  # the loaded file's model part, compared once with what it built
NOTES = "session_notes"  # (file name, [what did not carry over]) of the last load
# The acquisition block of the file last loaded, kept here (a block the sidebar's fields
# cannot draw, such as the PalmSens end-of-step flag) and given to the sidebar's CV or LSV;
# the next save writes it back.
ACQ_LOADED = "session_acquisition"

# ------------------------------------------------------------------ the widget allowlist
# sidebar.pulse_form's fields, after the kind's prefix; E_start and E_end share the
# sweep's Estart and Evert
_PULSE = ("pstepmV", "tpulsems", "tbasems", "Ebase", "dpvmV", "pagainst", "swvmV",
          "swvresid", "psampling", "pwinms", "tquiet")  # fmt: skip
_SOL = ("mechanism", "kinetics", "E0", "n", "Dox", "Dred", "cox", "cred", "k0", "alpha",
        "lambda", "kchem", "technique", "Erest", "Estep", "duration", "Estart", "Evert",
        "rate", "cycles", "geometry", "radius_um", "length_mm",
        "stepmV", "sampling", "gamma", *_PULSE)  # fmt: skip
_SWEEP = ("shape", "disc_radius", "area", "technique", "Estart", "Evert", "rate", "cycles",
          "three_seg", "Evert2", "stepmV", "sampling", "stairgamma",
          "Erest", "Estep", "duration", *_PULSE)  # fmt: skip
# Every key held() draws (sidebar.py), with the prefix of its model kind: "sol_" and "" for
# a solution model, "s_" for a surface model (plus "s_<param key>", e.g. "s_ET1.E0"), "m_"
# for a mixed model's sidebar, "mx_" for its builder's scheme view.
SIDEBAR_KEYS = frozenset(
    {f"sol_{k}" for k in _SOL}
    | {f"s_{k}" for k in (*_SWEEP, "regime", "ncouples", "kinetics", "T", "Ru", "pH")}
    | {f"m_{k}" for k in (*_SWEEP, "geometry", "radius_um", "length_mm")}
    | {
        "shape",
        "disc_radius",
        "area",
        "three_seg",
        "Evert2",
        "numerics_preset",
        ENGINE_KEY,
        EQUILIBRIUM_KEY,  # a session saved without it reads as lumped
        "scheme_view",
        f"{SOL_PREFIX}scheme_view",
        f"{SOL_PREFIX}tpl_choice",  # the mixed builder's Start from, drawn through held()
        *sb.SIM_CAP_KEYS,  # Simulate's capacitance (CPE, C_dl), through held()
        *simt.SIM_NOISE_KEYS,  # Simulate's noise, drawn through held()
        simt.PULSE_MIDPOINT,  # Simulate's DPV midpoint axis, drawn through held()
        *cp.KEYS,  # the cell's R_u law and R_p, drawn through held()
    }  # fmt: skip
)
SURFACE_PARAM_PREFIXES = ("s_S.", "s_SQ.", "s_ET")
DISPLAY_KEYS = (dsp.REF_KEY, dsp.SIGN_KEY, dsp.FIGURE_KEY, dsp.REF_CHOICE_KEY,
                dsp.REF_OFFSET_KEY)  # fmt: skip
FIT_KEYS = frozenset({"fit_window_on", "fit_window_lo", "fit_window_hi", "fit_time_limit",
                      "fit_max_iter", RESID_RELATIVE, *rs.COLUMN_KEYS,
                      bgp.ON_KEY, bgp.FARADAIC_KEY, bgp.CAPACITIVE_KEY,
                      bgp.CAP_KIND_KEY, bgp.CPE_ALPHA_KEY, bgp.CPE_SHARE_KEY,
                      cyc.MODE_KEY, cyc.K_KEY, "fit_resolution_check"})  # fmt: skip
# a pulse fit keeps its own choice ("_pulse"): its options drop Cdl_uF and CPE.alpha, which
# a CV fit's shared choice would lose after CV -> pulse -> CV
FIT_NAMES = tuple(f"fit_names_{t}{p}" for t in ("Chemistry", "MechanismSpec", "SurfaceModel",
                                                "SurfaceModel_film", "MixedModel")
                  for p in ("", "_pulse"))  # fmt: skip
INT_KEYS = frozenset({"sol_n", "s_ncouples", "sol_cycles", "s_cycles", "m_cycles",
                      "fit_max_iter", "fit_time_limit", cyc.K_KEY,
                      simt.SIM_NOISE_SEED})  # fmt: skip
BOOL_KEYS = frozenset({"three_seg", "s_three_seg", "m_three_seg", "fit_window_on",
                       "sol_pagainst", "s_pagainst", "m_pagainst", simt.PULSE_MIDPOINT,
                       RESID_RELATIVE, bgp.ON_KEY, bgp.CPE_SHARE_KEY,
                       simt.SIM_NOISE_ON, simt.SIM_NOISE_PER_CURVE, cp.CELL_RP_ON,
                       "fit_resolution_check"})  # fmt: skip
TEXT_KEYS = frozenset({dsp.REF_KEY, dsp.REF_OFFSET_KEY, cp.CELL_READS})
# The limits of the number fields (as their widgets set them in sidebar.py, mixed_form.py and
# fit_cv.py), by name after the kind's prefix: Streamlit raises on a value outside them.
RANGES = {
    "n": (1, 4), "ncouples": (1, 3), "cycles": (1, 10), "alpha": (0.05, 0.95),
    "lambda": (0.01, 100.0), "T": (200.0, 400.0), "pH": (-2.0, 16.0),
    "cox": (0.0, math.inf), "cred": (0.0, math.inf), "kchem": (0.0, math.inf),
    "rate": (1e-5, math.inf), "disc_radius": (1e-4, math.inf), "area": (1e-6, math.inf),
    "radius_um": (1e-3, math.inf), "length_mm": (1e-3, math.inf),
    "duration": (1e-4, math.inf), "Ru": (0.0, math.inf), "gamma": (0.0, math.inf),
    "gmax": (0.0, math.inf), "tau": (0.0, math.inf), "fit_max_iter": (10, 400),
    "stepmV": (0.01, math.inf), "stairgamma": (0.01, 1.0),  # a staircase
    # a pulse technique, as sidebar.pulse_form's widgets
    "pstepmV": (0.01, math.inf), "tpulsems": (0.01, math.inf), "tbasems": (0.01, math.inf),
    "dpvmV": (0.01, math.inf), "swvmV": (0.01, math.inf), "pwinms": (0.001, math.inf),
    "tquiet": (0.0, math.inf),
    "fit_time_limit": (10, 7200), cyc.K_KEY: cyc.K_RANGE,
    bgp.CPE_ALPHA_KEY: bgm.ALPHA_BOUNDS, sb.SIM_CPE_ALPHA: bgm.ALPHA_BOUNDS,
    sb.SIM_CPE_Q: (0.0, math.inf), sb.SIM_CDL: (0.0, math.inf),
    simt.SIM_NOISE_LEVEL: (0.0, math.inf), simt.SIM_NOISE_SEED: (0, math.inf),
    simt.SIM_NOISE_DRIFT: (0.0, math.inf), simt.SIM_NOISE_QUANTUM: (0.0, math.inf),
    # the cell group's fields (min_value 0; E_s takes any finite value)
    cp.CELL_R_RED: (0.0, math.inf), cp.CELL_R_OX: (0.0, math.inf), cp.CELL_W: (0.0, math.inf),
    cp.CELL_RP: (0.0, math.inf),
}  # fmt: skip


def _range(key: str) -> tuple[float, float] | None:
    """The limits of number field `key`, or None if it has none."""
    for prefix in ("sol_", "s_", "m_"):
        if key.startswith(prefix) and key[len(prefix) :] in RANGES:
            return RANGES[key[len(prefix) :]]
    return RANGES.get(key)


def _options() -> dict[str, tuple]:
    """The choices of every option widget the session restores, by key."""
    sweep = tuple(LAYER_TECHNIQUES)
    return {
        KIND_KEY: MODEL_KINDS,
        ENTRY_KEY: MECHANISMS,
        "sol_kinetics": tuple(SOLUTION_KINETICS),
        "sol_technique": tuple(SOLUTION_TECHNIQUES),
        "sol_sampling": tuple(SAMPLING_LABELS),
        "sol_geometry": GEOMETRIES,
        "m_geometry": GEOMETRIES,
        "s_regime": tuple(SURFACE_REGIMES),
        "s_kinetics": tuple(SURFACE_KINETICS),
        "s_technique": sweep,
        "m_technique": sweep,
        "s_sampling": tuple(SAMPLING_LABELS),
        "m_sampling": tuple(SAMPLING_LABELS),
        **{f"{k}psampling": tuple(PULSE_SAMPLING) for k in ("sol_", "s_", "m_")},
        **{f"{k}swvresid": tuple(SWV_RESIDUALS) for k in ("sol_", "s_", "m_")},
        "shape": (DISC, OTHER_SHAPE),
        "s_shape": (DISC, OTHER_SHAPE),
        "m_shape": (DISC, OTHER_SHAPE),
        "numerics_preset": tuple(NUMERICS_PRESETS),
        ENGINE_KEY: tuple(ENGINE_LABELS),
        EQUILIBRIUM_KEY: tuple(EQUILIBRIUM_LABELS),
        "scheme_view": tuple(scheme.VIEWS.values()),
        f"{SOL_PREFIX}scheme_view": tuple(scheme.VIEWS.values()),
        f"{SOL_PREFIX}tpl_choice": tuple(TEMPLATES),
        simt.SIM_NOISE_SCALE: tuple(simt.NOISE_SCALES),
        dsp.SIGN_KEY: tuple(dsp.CONVENTIONS),
        dsp.REF_CHOICE_KEY: refel.CHOICES,
        dsp.FIGURE_KEY: dsp.FIGURE_FORMATS,
        bgp.FARADAIC_KEY: tuple(bgm.FARADAIC),
        bgp.CAPACITIVE_KEY: tuple(bgm.CAPACITIVE),
        bgp.CAP_KIND_KEY: tuple(bgp.CAP_KINDS),
        cyc.MODE_KEY: tuple(cyc.MODES),
        cp.CELL_LAW: tuple(cp.LAWS),
        sb.SIM_CAP_KIND: tuple(sb.SIM_CAP_LABELS),
    }


def sidebar_key(key: str) -> bool:
    """A key the session saves and restores as a sidebar value."""
    return key in SIDEBAR_KEYS or (key.startswith(SURFACE_PARAM_PREFIXES) and "." in key)


# Step 3's per-segment fields (working_plot.seg_keys): fitted?, window from, window to.
SEG_PREFIXES = ("fit_seg_use_", "fit_seg_lo_", "fit_seg_hi_")
# The single fit window of older sessions: read from them, restored on every segment.
OLD_WINDOW = ("fit_window_on", "fit_window_lo", "fit_window_hi")
# Segments a single window is spread over: a CV has at most three in its first cycle.
OLD_WINDOW_SEGMENTS = 3


def _seg_key(key: str) -> str | None:
    """The prefix of a per-segment key (segment number ≥ 1 after it), or None."""
    for prefix in SEG_PREFIXES:
        rest = key[len(prefix) :]
        if key.startswith(prefix) and rest.isdigit() and int(rest) >= 1:
            return prefix
    return None


# Diagnose's peak settings (peaks_panel). Per wave (prefix pk_ for wave 1, pk2_ to
# pk4_ for the others): the baseline of each sweep, its windows and two-point potentials
# (empty = automatic), the wave's range. Shared: the rest, with their widgets' limits.
PEAK_WAVE_FIELDS = frozenset(
    {"base_f", "base_r", "rng0", "rng1"} | {f"{k}{t}{e}" for k in "wap" for t in "fr" for e in "01"}
)
PEAK_SHARED = {"pk_smooth": (0.0, 50.0), "pk_order": (0, 6), "pk_n": (1, 4),
               "pk_nwaves": (1, 4), "pk_pair": (0, 99)}  # fmt: skip
PEAK_INTS = frozenset({"pk_order", "pk_n", "pk_nwaves", "pk_pair"})
# Every cycle read (pk_cycles) and Nicholson's reverse-peak ratio (pk_nic)
PEAK_BOOLS = frozenset({"pk_ru", "pk_crop_on", "pk_cycles", "pk_nic"})
PEAK_EMPTY_OK = frozenset({"pk_crop0", "pk_crop1"})


def _peak_field(key: str) -> str | None:
    """The per-wave field of a Diagnose key (pk_wf0 → wf0, pk3_base_r → base_r), or None."""
    for prefix in ("pk_", "pk2_", "pk3_", "pk4_"):
        if key.startswith(prefix) and key[len(prefix) :] in PEAK_WAVE_FIELDS:
            return key[len(prefix) :]
    return None


def peak_key(key: str) -> bool:
    """A key of Diagnose's peak settings, which the session saves and restores."""
    return (key in PEAK_SHARED or key in PEAK_BOOLS or key in PEAK_EMPTY_OK
            or _peak_field(key) is not None)  # fmt: skip


def _checked_peak(key: str, value):
    """checked() for a peak setting."""
    field = _peak_field(key)
    if field in ("base_f", "base_r"):
        if value not in PEAK_BASELINES:
            raise ValueError(f"{value!r} is not one of its choices")
        return value
    if key in PEAK_BOOLS:
        if not isinstance(value, bool):
            raise ValueError(f"{value!r} is not true or false")
        return value
    if value is None and (field is not None or key in PEAK_EMPTY_OK):
        return None  # an empty window, point or range field: automatic
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{value!r} is not a number")
    try:
        finite = math.isfinite(value)
    except OverflowError:
        finite = False
    if not finite:
        raise ValueError(f"{value!r} is not a finite number")
    lo, hi = PEAK_SHARED.get(key, (-math.inf, math.inf))
    if not lo <= value <= hi:
        raise ValueError(f"{value!r} is outside {lo:g} to {hi:g}")
    if key in PEAK_INTS:
        if int(value) != value:
            raise ValueError(f"{value!r} is not a whole number")
        return int(value)
    return float(value)


# Step 3's background windows (background_panel.window_keys): fit_bg_lo_<k>_<j>, ..._hi_.
BG_WINDOW = re.compile(r"fit_bg_(lo|hi)_([1-9][0-9]*)_([1-9][0-9]*)")


def _bg_window_key(key: str) -> bool:
    """A background window field (segment ≥ 1, window 1 to background_panel.N_WINDOWS)."""
    m = BG_WINDOW.fullmatch(key)
    return bool(m) and int(m.group(3)) <= bgp.N_WINDOWS


def fit_key(key: str) -> bool:
    """A key of the Fit tab the session saves and restores."""
    return (key in FIT_KEYS or key in FIT_NAMES or key.startswith(("lim_lo_", "lim_hi_"))
            or _seg_key(key) is not None or peak_key(key)
            or _bg_window_key(key))  # fmt: skip


def old_window(pending: dict) -> dict:
    """A session's single fit window (fit_window_on/lo/hi) as the same window on every
    segment, which fit.Sweep treats as the single window; other keys pass through."""
    out = {k: v for k, v in pending.items() if k not in OLD_WINDOW}
    lo, hi = pending.get("fit_window_lo"), pending.get("fit_window_hi")
    if pending.get("fit_window_on") and lo is not None and hi is not None:
        for k in range(1, OLD_WINDOW_SEGMENTS + 1):
            out.setdefault(f"fit_seg_lo_{k}", float(lo))
            out.setdefault(f"fit_seg_hi_{k}", float(hi))
    return out


def checked(key: str, value):
    """`value` fit for widget `key`, converted to the widget's type; ValueError if not."""
    if peak_key(key):
        return _checked_peak(key, value)
    options = _options().get(key)
    if options is not None:
        if value not in options:
            raise ValueError(f"{value!r} is not one of its choices")
        return value
    if key in TEXT_KEYS:
        return "" if value is None else str(value)
    if key == "fit_unit":
        if value not in CURRENT_UNITS:
            raise ValueError(f"{value!r} is not one of its choices")
        return value
    if key in rs.COLUMN_KEYS:  # a column name; checked against the file's when drawn
        if isinstance(value, bool) or not isinstance(value, (str, int)):
            raise ValueError(f"{value!r} is not a column name")
        return value
    seg = _seg_key(key)
    if seg == "fit_seg_use_":
        if not isinstance(value, bool):
            raise ValueError(f"{value!r} is not true or false")
        return value
    if seg is not None and value is None:  # an empty window field: the whole segment
        return None
    if _bg_window_key(key) and value is None:  # an empty background window field
        return None
    if key in BOOL_KEYS:
        if not isinstance(value, bool):
            raise ValueError(f"{value!r} is not true or false")
        return value
    if key in FIT_NAMES:
        if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
            raise ValueError("not a list of parameter names")
        return value
    if isinstance(value, bool) or not isinstance(value, numbers.Real):
        raise ValueError(f"{value!r} is not a number")
    try:
        finite = math.isfinite(value)
    except OverflowError:  # a 400-digit integer
        finite = False
    if not finite:
        raise ValueError(f"{value!r} is not a finite number")
    limits = _range(key)
    if limits is not None and not limits[0] <= value <= limits[1]:
        raise ValueError(f"{value!r} is outside {limits[0]:g} to {limits[1]:g}")
    if key in INT_KEYS:
        if int(value) != value:
            raise ValueError(f"{value!r} is not a whole number")
        return int(value)
    return float(value)  # Streamlit refuses an int where the field holds floats


# ------------------------------------------------------------------ tables as plain data
def plain(value):
    """A cell or a value as YAML writes it: Python scalars, None for a missing value."""
    if hasattr(value, "item") and not isinstance(value, (list, tuple, dict)):
        value = value.item()  # numpy scalar
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def frame_block(df: pd.DataFrame) -> dict:
    """A DataFrame as columns, dtypes and rows; empty cells (NaN, None) as null."""
    return {
        "columns": [str(c) for c in df.columns],
        "dtypes": [str(d) for d in df.dtypes],
        "rows": [[plain(v) for v in row] for row in df.itertuples(index=False)],
    }


def frame_from_block(block: dict) -> pd.DataFrame:
    """frame_block's DataFrame back, each column in its saved dtype (null: NaN in a number
    column, so a draft's empty cells stay empty)."""
    if not isinstance(block, dict):
        raise ValueError("a table is a mapping of columns, dtypes and rows")
    columns = list(block.get("columns") or [])
    rows = block.get("rows") or []
    if not all(isinstance(r, list) and len(r) == len(columns) for r in rows):
        raise ValueError("a table row does not have one value per column")
    df = pd.DataFrame(rows, columns=columns)
    for col, dtype in zip(columns, block.get("dtypes") or [], strict=False):
        try:
            df[col] = df[col].astype(dtype)
        except (TypeError, ValueError):
            pass  # left as read: the editor shows what it can
    return df


def tables_block(held: dict) -> dict:
    """The builder's tables and pH (its tables_held) as plain data."""
    species, transfers, chemistry = held["tables"]
    on, value, ref = held["pH"]
    return {
        "species": frame_block(species),
        "transfers": frame_block(transfers),
        "chemistry": frame_block(chemistry),
        "pH": [bool(on), plain(value), plain(ref)],
    }


def tables_from_block(block: dict) -> dict:
    """tables_block's data back as a tables_held dict (its "v" set by whoever uses it)."""
    on, value, ref = block["pH"]
    if not isinstance(on, bool):
        raise ValueError(f"pH-dependent must be true or false, not {on!r}")
    for what, x in (("pH", value), ("reference pH", ref)):  # the builder's 0–14 fields
        if isinstance(x, bool) or not isinstance(x, numbers.Real) or not 0 <= x <= 14:
            raise ValueError(f"{what} must be a number from 0 to 14, not {x!r}")
    tables = tuple(frame_from_block(block[k]) for k in ("species", "transfers", "chemistry"))
    return {"v": -1, "tables": tables, "pH": (on, float(value), float(ref))}


def builder_block(prefix: str = "") -> dict | None:
    """The mechanism and the tables of the builder with this key prefix, or None."""
    ss = st.session_state
    tpl = ss.get(f"{prefix}tpl")
    if tpl is None:
        return None
    out = {"mechanism": mechanism_body(tpl)}
    held = ss.get(f"{prefix}tables_held")
    if held is not None:
        out["tables"] = tables_block(held)
    return out


def _put_builder(block: dict, prefix: str = "") -> None:
    """Give the builder with this prefix block's mechanism and tables, under new keys."""
    ss = st.session_state
    ss[f"{prefix}tpl"] = mechanism_from_body(block["mechanism"])
    v = ss.get(f"{prefix}tpl_version", 0) + 1
    ss[f"{prefix}tpl_version"] = v
    if block.get("tables") is not None:
        tables = {**tables_from_block(block["tables"]), "v": v}
        ss[f"{prefix}tables_base"] = tables
        # also what the builder "last showed": a save before it is drawn again keeps them
        ss[f"{prefix}tables_held"] = tables


# ------------------------------------------------------------------ save
def snapshot() -> tuple[dict, dict]:
    """(app, files) blocks of the session file, from the current state."""
    ss = st.session_state
    widgets = {k: plain(v) for k, v in sorted(ss.get(HELD, {}).items()) if sidebar_key(k)}
    widgets[RU_KEY] = float(ss.get(RU_KEPT, ss.get(RU_KEY, 0.0)) or 0.0)
    T = float(ss.get(T_KEPT, ss.get(T_KEY, 298.15)) or 298.15)
    if T != 298.15:  # written only away from 25 °C: older sessions read and write as before
        widgets[T_KEY] = T
    for key in DISPLAY_KEYS:
        if key in ss:
            widgets[key] = plain(ss[key])
    app: dict = {"model_kind": ss.get(KIND_LAST, ss.get(KIND_KEY, SOLUTION)), "widgets": widgets}
    builder = builder_block()
    if builder is not None:
        builder["entry"] = ss.get(TPL_FROM)
        kept = {}
        for entry, (spec, tables) in (ss.get(TPL_KEPT) or {}).items():
            kept[entry] = {"mechanism": mechanism_body(spec)}
            if tables is not None:
                kept[entry]["tables"] = tables_block(tables)
        builder["kept"] = kept
        if ss.get(ENTRY_PENDING) is not None:
            builder["pending_entry"] = ss[ENTRY_PENDING]
        app["builder"] = builder
    form = ss.get(MIXED_HELD)
    mx = builder_block(SOL_PREFIX)
    if form is not None or mx is not None:
        app["mixed"] = {}
        if form is not None:
            couples = form["couples"]
            if "λ (eV)" in couples.columns and couples["λ (eV)"].isna().all():
                # no Marcus couple: the table without the λ column, which older versions read
                couples = couples.drop(columns="λ (eV)")
            app["mixed"]["form"] = {
                "couples": frame_block(couples),
                "gamma": plain(form["gamma"]),
                "gmax_on": bool(form["gmax_on"]),
                "gmax": plain(form["gmax"]),
                "Ru": plain(form["Ru"]),
                "exchanges": frame_block(form["exchanges"]),
            }
            if form.get("T_K", 298.15) != 298.15:  # written only away from 25 °C
                app["mixed"]["form"]["T_K"] = plain(form["T_K"])
            if form.get("dissolutions") is not None:  # written only when the form has one
                app["mixed"]["form"]["dissolutions"] = frame_block(form["dissolutions"])
            if form.get("order"):  # the laws' order of a loaded file (X<j> numbering)
                app["mixed"]["form"]["order"] = str(form["order"])
            if form.get("film"):  # a finite film; absent = a Langmuir layer
                app["mixed"]["form"]["tau_film_s"] = plain(form["tau"])
            # absent = Langmuir. Written for a Langmuir layer too when it
            # keeps values typed under another law (they would come back as placeholders)
            if form.get("law", "layer") != "layer" or form.get("law_values"):
                app["mixed"]["form"]["law"] = {
                    "regime": str(form["law"]),
                    "values": {str(k): plain(x) for k, x in form["law_values"].items()},
                    "pH": plain(form["pH"]),
                }
        if mx is not None:
            app["mixed"]["builder"] = mx
    # The Fit tab: values still waiting for their widget, then the ones drawn this run.
    # The Fit widgets as last drawn (rs.keep_fit, also those hidden), then the values
    # of a loaded session still waiting for their widget.
    fit_widgets = {**(ss.get(rs.FIT_KEPT) or {}), **(ss.get(rs.FIT_PENDING) or {})}
    fit = {
        "example": bool(ss.get(EXAMPLE_KEY)),
        PULSE_OWN_KEY: True,  # the pulse choice has its own key; nothing to seed
        "waveform_edits": {
            name: {"sha256": sha, "values": {c: plain(v) for c, v in values.items()}}
            for name, (sha, values) in (ss.get(WAVE_EDITS) or {}).items()
        },
        "widgets": {
            k: plain(v) if not isinstance(v, list) else list(v)
            for k, v in sorted(fit_widgets.items())
        },  # fmt: skip
    }
    if ss.get(START_APPLIED):  # start values taken from the diagnostics, with sources
        fit["start_from_diagnostics"] = [
            {k: plain(v) if not isinstance(v, list) else list(v) for k, v in e.items()}
            for e in ss[START_APPLIED]
        ]
    columns = ss.get(rs.COLUMNS_NOW) or ss.get(rs.COLUMNS) or ss.get(rs.COLUMNS_KEPT)
    if columns is not None:  # by name; a fit.yaml's by position until data are attached
        fit["columns"] = {**columns, "by": columns.get("by", "name")}
    app["fit"] = fit
    app["text"] = tm.session_block()  # mode, text, its values and kept settings
    attached, expected = ss.get(rs.ATTACHED) or {}, ss.get(rs.EXPECTED) or {}
    # Files a loaded session still waits for stay listed until they are attached again.
    files = {role: merged_files(attached.get(role), expected.get(role))
             for role in ("data", "blanks")}  # fmt: skip
    return app, files


def merged_files(attached: list | None, expected: list | None) -> list[dict]:
    """The files a save lists: each file a loaded session expects stays as the session had
    it until it is attached with the same bytes (a missing file, or other bytes under its
    name, keep the saved record); files attached besides them are added."""
    attached, expected = attached or [], expected or []
    got = {r["name"]: r for r in attached}
    out = [got.get(e["name"]) if got.get(e["name"], {}).get("sha256") == e["sha256"] else e
           for e in expected]  # fmt: skip
    names = {e["name"] for e in expected}
    return out + [r for r in attached if r["name"] not in names]


def session_text(kind: str, model, electrode, wave) -> str:
    """The session file of the current state; `model` is None while it is incomplete."""
    app, files = snapshot()
    cfg = None
    if model is not None:
        made = st.session_state.get(rs.CONFIG_NOW)  # Fit data's own: fit list, read, bounds
        if made is not None and made.chemistry == model:
            cfg = made
        else:
            cfg = _restored_config(model, electrode, wave)
    return session_to_yaml(app, files, cfg)


def _restored_config(model, electrode, wave) -> FitConfig:
    """The FitConfig of a model whose Fit data did not run this run (no data attached):
    fit list, bounds, iterations and columns from what was restored or last shown, so a
    fit.yaml loaded and saved again at once keeps them."""
    ss = st.session_state
    known = {**(ss.get(rs.FIT_KEPT) or {}), **(ss.get(rs.FIT_PENDING) or {})}
    bounds = {}
    for key, lo in known.items():
        name = key.removeprefix("lim_lo_")
        if key.startswith("lim_lo_") and f"lim_hi_{name}" in known:
            bounds[name] = (float(lo), float(known[f"lim_hi_{name}"]))
    names = _fit_choice(model, wave.is_pulse)
    # a fit.yaml just loaded (by position), else the read Fit data last built
    read = ss.get(rs.READ_KEPT) or ReadSpec()
    columns = ss.get(rs.COLUMNS)
    if columns and columns.get("by") == "position":
        read = ReadSpec(potential=columns["potential"], current=columns["current"],
                        time=columns["time"], current_unit=columns["unit"],
                        pattern=columns.get("pattern") or "*.txt")  # fmt: skip
    segments, windows = segment_choice(old_window(known))
    background = background_choice(known)
    capacitance = capacitance_choice(known)
    if wave.technique not in ("CV", "LSV"):
        segments, windows, background, capacitance = None, {}, None, None
    if capacitance is None:  # α is fitted only with a CPE (config refuses it otherwise)
        names = [n for n in names if n != bgm.ALPHA_KEY]
    if wave.is_pulse:  # a pulse holds C_dl in the model: config refuses Cdl_uF
        names = [n for n in names if n != "Cdl_uF"]
    # The cell group's law and R_p; config takes them on a CV or LSV fit only, and
    # only that record's keys fitted (a key left from another law would refuse the file)
    cell = cp.current() if wave.technique in ("CV", "LSV") else None
    own = cell.param_keys() if cell is not None else []
    names = [n for n in names if n not in CELL_KEYS or n in own]
    # The cycles chosen (cycle 1 by default); config refuses any but `all` off a CV
    cycles = cyc.stored_value(known) if wave.technique == "CV" else "all"
    return FitConfig(
        model, electrode, wave, fit=names,
        bounds={k: v for k, v in bounds.items() if k in names},
        max_iterations=int(known.get("fit_max_iter", 80)), read=read,
        numerics=current_numerics(model), segments=segments, windows=windows,
        background=background, capacitance=capacitance, cycles=cycles, resistance=cell,
    )  # fmt: skip


def capacitance_widgets(cpe) -> dict:
    """A fit.yaml's capacitance as step 3's field values; {} for C_dl, the default."""
    if cpe is None:
        return {}
    return {bgp.CAP_KIND_KEY: "cpe", bgp.CPE_ALPHA_KEY: float(cpe.alpha),
            bgp.CPE_SHARE_KEY: bool(cpe.share_Q)}  # fmt: skip


def capacitance_choice(known: dict):
    """The CPE of step 3's field values (a fit.yaml saved without data), or None for C_dl."""
    if known.get(bgp.CAP_KIND_KEY) != "cpe":
        return None
    cpe = bgm.CPE(float(known.get(bgp.CPE_ALPHA_KEY, bgp.CPE_ALPHA_START)),
                  bool(known.get(bgp.CPE_SHARE_KEY, False)))  # fmt: skip
    try:
        cpe.validate()
    except ValueError:
        return None
    return cpe


def background_widgets(bg, notes: list[str]) -> dict:
    """A fit.yaml's background as step 3's field values; windows past the fields' number
    per segment are named in `notes`."""
    if bg is None:
        return {}
    if bg.after_blank:  # the app sets it from the blanks it matches, per file
        notes.append(
            "background after_blank: not an app field; the app sets it for each file with "
            "a matched blank (a fit.yaml saved from here says false)"
        )
    out = {bgp.ON_KEY: True, bgp.FARADAIC_KEY: bgm.record_name(bgm.FARADAIC, bg.faradaic),
           bgp.CAPACITIVE_KEY: bgm.record_name(bgm.CAPACITIVE, bg.capacitive)}  # fmt: skip
    for k, wins in bg.windows.items():
        for j, (lo, hi) in enumerate(wins, start=1):
            if j > bgp.N_WINDOWS:
                notes.append(f"background: segment {k} has {len(wins)} windows; the app "
                             f"holds {bgp.N_WINDOWS}, the rest are left out")  # fmt: skip
                break
            lo_key, hi_key = bgp.window_keys(k, j)
            out[lo_key], out[hi_key] = float(lo), float(hi)
    return out


def background_choice(known: dict):
    """The background of step 3's field values (a fit.yaml saved without data), or None
    when it is off or incomplete."""
    if not known.get(bgp.ON_KEY):
        return None
    windows: dict[int, list] = {}
    for key, lo in known.items():
        m = BG_WINDOW.fullmatch(key)
        if not m or m.group(1) != "lo" or not _bg_window_key(key):
            continue
        hi = known.get(key.replace("fit_bg_lo_", "fit_bg_hi_", 1))
        if lo is not None and hi is not None and lo < hi:
            windows.setdefault(int(m.group(2)), []).append((int(m.group(3)), (lo, hi)))
    bg = bgm.Background(
        {k: tuple(w for _, w in sorted(v)) for k, v in windows.items()},
        bgm.FARADAIC.get(known.get(bgp.FARADAIC_KEY, "linear"), 1),
        bgm.CAPACITIVE.get(known.get(bgp.CAPACITIVE_KEY, "none")),
    )
    try:
        bg.validate()
    except ValueError:
        return None
    return bg


def segment_widgets(segments, windows: dict) -> dict:
    """A fit.yaml's segments and windows as step 3's field values."""
    out = {}
    if segments is not None:
        for k in range(1, max(OLD_WINDOW_SEGMENTS, *segments) + 1):
            out[f"fit_seg_use_{k}"] = k in segments
    for k, (lo, hi) in (windows or {}).items():
        out[f"fit_seg_lo_{k}"], out[f"fit_seg_hi_{k}"] = float(lo), float(hi)
    return out


def segment_choice(known: dict) -> tuple[list[int] | None, dict]:
    """(segments, windows) from step 3's field values, for a fit.yaml saved without data:
    the ticked segments (None when none is unticked) and the complete windows of those."""
    use = {int(k.removeprefix("fit_seg_use_")): bool(v) for k, v in known.items()
           if _seg_key(k) == "fit_seg_use_"}  # fmt: skip
    segments = None if all(use.values()) else sorted(k for k, on in use.items() if on) or None
    windows = {}
    for key, lo in known.items():
        if _seg_key(key) != "fit_seg_lo_":
            continue
        k = int(key.removeprefix("fit_seg_lo_"))
        hi = known.get(f"fit_seg_hi_{k}")
        if lo is not None and hi is not None and lo < hi and use.get(k, True):
            windows[k] = (float(lo), float(hi))
    return segments, windows


def fit_names_key(model, pulse: bool = False) -> str:
    """The session key of the parameters chosen in Fit data for this model's kind (a pulse
    fit keeps its own: FIT_NAMES)."""
    film = isinstance(model, SurfaceModel) and model.tau_film_s is not None
    return f"fit_names_{type(model).__name__}{'_film' * film}{'_pulse' * pulse}"


def _fit_choice(model, pulse: bool = False) -> list[str]:
    """The parameters chosen in Fit data for this model's kind, as far as they are known."""
    key = fit_names_key(model, pulse)
    ss = st.session_state
    known = {**(ss.get(rs.FIT_KEPT) or {}), **(ss.get(rs.FIT_PENDING) or {})}
    return list(ss.get(key) or known.get(key) or [])


# ------------------------------------------------------------------ load
def _reset() -> None:
    """Forget every input a session holds: a load replaces them all, and results from the
    inputs before it go too."""
    ss = st.session_state
    ss[HELD] = {}
    for key in list(ss.keys()):
        # fit_waveforms_*: the waveform editor's own cell edits would replay over the
        # loaded session's
        if isinstance(key, str) and (
            sidebar_key(key) or fit_key(key) or key.startswith("fit_waveforms_")
        ):
            del ss[key]
    for key in (RU_KEY, RU_KEPT, RU_PENDING, RU_NOTICE, T_KEY, T_KEPT, T_PENDING,
                ENTRY_PENDING, TPL_FROM, TPL_KEPT,
                "tpl", "tables_held", "tables_base", f"{SOL_PREFIX}tpl",
                f"{SOL_PREFIX}tables_held", f"{SOL_PREFIX}tables_base", "mixed_tpl",
                MIXED_HELD, MIXED_BASE, WAVE_EDITS, EXAMPLE_KEY, rs.FIT_PENDING, rs.COLUMNS,
                rs.EXPECTED, rs.CONFIG_NOW, rs.COLUMNS_NOW, rs.FIT_KEPT, rs.COLUMNS_KEPT,
                rs.READ_KEPT, "last_fit", "last_fit_inputs", LOADED_KEY, "last_fit_each",
                "last_fit_bounds", "series", "convergence", "deltaep", *DISPLAY_KEYS,
                START_APPLIED, "last_fit_start", "fit_start_estimates",
                simt.SIM_ASKED, cp.CELL_NOW, cp.CELL_ERROR, lp.LOADED_KEY):  # fmt: skip
        ss.pop(key, None)
    for key in ("tpl_version", f"{SOL_PREFIX}tpl_version", "mixed_version"):
        ss[key] = ss.get(key, 0) + 1  # every editor restarts under a new key
    tm.reset()  # Tables unless the session says Text


def _set_kind(kind: str) -> None:
    """Select model kind `kind` above the page."""
    st.session_state[KIND_KEY] = kind
    st.session_state[KIND_LAST] = kind


def _put_widgets(values: dict, notes: list[str]) -> None:
    """Sidebar and Display values into their widgets (through sidebar.HELD); the rest named
    in `notes`."""
    ss = st.session_state
    store = ss.setdefault(HELD, {})
    for key, value in values.items():
        if key == RU_KEY:
            try:
                ss[RU_KEPT] = checked(key, value)  # the sidebar draws R_u from it
            except ValueError as exc:
                notes.append(f"R_u not restored: {exc}")
            continue
        if key == T_KEY:
            try:
                ss[T_KEPT] = checked(key, value)  # the sidebar draws T from it
            except ValueError as exc:
                notes.append(f"T not restored: {exc}")
            continue
        if not (sidebar_key(key) or key in DISPLAY_KEYS):
            notes.append(f"{key}: not an input this echem-lab has, left out")
            continue
        if key == "s_regime" and isinstance(value, str):  # the film's label in older sessions
            value = OLD_REGIMES.get(value, value)
        if key == ENGINE_KEY and isinstance(value, str):  # "native" reads as Automatic
            value = OLD_ENGINES.get(value, value)
        try:
            value = checked(key, value)
        except ValueError as exc:
            notes.append(f"{key} not restored: {exc}")
            continue
        if key in DISPLAY_KEYS:
            ss[key] = value  # drawn on every run, without a default: no held copy needed
        else:
            store[key] = value  # held() puts it into the widget when it is drawn


def _old_entries(app: dict, notes: list[str]) -> dict:
    """`app` with selector entries that left the selector (sidebar.OLD_ENTRIES)
    mapped to where they restore, each named once in `notes`.

    Dopamine is Custom holding the same mechanism and tables; Custom then has one slot, so
    what Custom held before (or Dopamine's tables, when Custom was the entry) cannot also be
    kept, and is named.
    """
    builder = app.get("builder") if isinstance(app.get("builder"), dict) else None
    widgets = app.get("widgets") if isinstance(app.get("widgets"), dict) else None
    found = set()
    if widgets is not None and widgets.get(ENTRY_KEY) in OLD_ENTRIES:
        found.add(widgets[ENTRY_KEY])
        widgets = {**widgets, ENTRY_KEY: OLD_ENTRIES[widgets[ENTRY_KEY]]}
    if builder is not None:
        builder = dict(builder)
        entry = builder.get("entry")
        mapped = entry in OLD_ENTRIES
        if mapped:
            found.add(entry)
            builder["entry"] = OLD_ENTRIES[entry]
        if builder.get("pending_entry") in OLD_ENTRIES:
            found.add(builder["pending_entry"])
            builder["pending_entry"] = OLD_ENTRIES[builder["pending_entry"]]
        kept = builder.get("kept")
        if isinstance(kept, dict):
            out = {k: v for k, v in kept.items() if k not in OLD_ENTRIES}
            for old, block in kept.items():
                if old not in OLD_ENTRIES:
                    continue
                found.add(old)
                new = OLD_ENTRIES[old]
                if new == builder.get("entry") or new in out:
                    notes.append(f"the tables kept under '{old}' were not restored: they now "
                                 f"belong to '{new}', which holds other tables")  # fmt: skip
                    continue
                out[new] = block
            if mapped and builder["entry"] in out:
                # Custom's older copy: the entry holds the session's mechanism
                new = builder["entry"]
                notes.append(f"the tables '{new}' held before were not restored: it now "
                             f"holds the session's '{entry}' mechanism")  # fmt: skip
                del out[builder["entry"]]
            builder["kept"] = out
    for old in sorted(found):
        notes.append(f"mechanism entry '{old}' is no longer in the selector: restored as "
                     f"'{OLD_ENTRIES[old]}', holding the same mechanism")  # fmt: skip
    out_app = dict(app)
    if widgets is not None:
        out_app["widgets"] = widgets
    if builder is not None:
        out_app["builder"] = builder
    return out_app


# written by every save: a pulse fit's choice is under its own key, so a file with this
# marker has no legacy shared choice to migrate
PULSE_OWN_KEY = "pulse_choice_own_key"
# the Fit data choice keys of each model kind, by the prefix of its Technique widget
_KIND_FIT_NAMES = {"sol_": ("Chemistry", "MechanismSpec"),
                   "s_": ("SurfaceModel", "SurfaceModel_film"), "m_": ("MixedModel",)}  # fmt: skip


def pulse_refused(name: str) -> bool:
    """A parameter a pulse fit does not offer: the projected C_dl and a CPE's."""
    return name == "Cdl_uF" or name.startswith("CPE.")


def _seed_pulse_choice(pending: dict, widgets) -> None:
    """A session from before the pulse choice had its own key kept a pulse fit's
    choice in the shared one: for a model kind whose saved technique is a pulse, and only
    with no pulse key in the file, the shared choice seeds the pulse one, less the names a
    pulse fit refuses. Called only for a file without PULSE_OWN_KEY, so a session saved
    since adds nothing on save → load → save."""
    if any(k in pending for k in FIT_NAMES if k.endswith("_pulse")):
        return
    widgets = widgets if isinstance(widgets, dict) else {}
    for prefix, kinds in _KIND_FIT_NAMES.items():
        label = widgets.get(f"{prefix}technique")
        if not isinstance(label, str) or label not in PULSE_LABELS:  # a malformed one too
            continue
        for key in (f"fit_names_{k}" for k in kinds):
            if key in pending:
                pending[f"{key}_pulse"] = [n for n in pending[key] if not pulse_refused(n)]


def _restore(app: dict, notes: list[str]) -> None:
    """A session's `app` block into the inputs it was saved from."""
    ss = st.session_state
    app = _old_entries(app, notes)
    try:
        saved = app.get("model_kind", SOLUTION)
        # Sessions saved before 1.2 name the Solution kind by another label (OLD_KINDS)
        kind = checked(KIND_KEY, OLD_KINDS.get(saved, saved) if isinstance(saved, str) else saved)
    except ValueError as exc:
        notes.append(f"model kind not restored ({exc}): Solution")
        kind = SOLUTION
    _set_kind(kind)
    widgets = app.get("widgets") or {}
    if (isinstance(widgets, dict) and simt.SIM_NOISE_SEED in widgets
            and simt.SIM_NOISE_PER_CURVE not in widgets):  # fmt: skip
        # saved before the per-curve seed: its curves drew from the seed itself, keep that
        widgets = {**widgets, simt.SIM_NOISE_PER_CURVE: False}
    if isinstance(widgets, dict):  # an older session's CPE checkbox becomes the capacitance kind
        widgets = sb.migrate_cpe_on(widgets)
    _put_widgets(widgets, notes)
    builder = app.get("builder")
    if builder:
        try:
            # everything checked before anything is put: a builder that fails restores
            # nothing, as its note says (an unknown entry would otherwise leave its
            # mechanism in the builder under the selector's default entry)
            if not isinstance(builder, dict):
                raise TypeError(f"{builder!r} is not a block")
            entry = builder.get("entry")
            entry = None if entry is None else checked(ENTRY_KEY, entry)
            kept = {}
            for name, block in (builder.get("kept") or {}).items():
                tables = block.get("tables")
                kept[checked(ENTRY_KEY, name)] = (
                    mechanism_from_body(block["mechanism"]),
                    None if tables is None else tables_from_block(tables),
                )
            pending = builder.get("pending_entry")
            pending = None if pending is None else checked(ENTRY_KEY, pending)
            _put_builder(builder)
            if entry is not None:
                ss[TPL_FROM] = entry
            ss[TPL_KEPT] = kept
            if pending is not None:
                ss[ENTRY_PENDING] = pending
        except (KeyError, TypeError, ValueError) as exc:
            notes.append(f"mechanism builder not restored: {exc}")
    mixed_block = app.get("mixed") or {}
    try:
        if mixed_block.get("builder"):
            _put_builder(mixed_block["builder"], SOL_PREFIX)
        form = mixed_block.get("form")
        if form:
            # the form's start, and what it "last showed" for a save before it is drawn
            ss[MIXED_BASE] = ss[MIXED_HELD] = {
                "v": ss["mixed_version"],
                "couples": frame_from_block(form["couples"]),
                "gamma": checked("m_gamma", form["gamma"]),
                "gmax_on": bool(form["gmax_on"]),
                "gmax": checked("m_gmax", form["gmax"]),
                "Ru": checked("m_Ru", form["Ru"]),
                "T_K": checked("m_T", form.get("T_K", 298.15)),
                "exchanges": frame_from_block(form["exchanges"]),
            }
            if form.get("dissolutions"):  # a session saved without dissolutions has none
                ss[MIXED_BASE]["dissolutions"] = frame_from_block(form["dissolutions"])
            order = form.get("order")
            if order is not None and not (isinstance(order, str) and set(order) <= {"L", "D"}):
                raise ValueError("the exchanges' order is a text of L and D")
            ss[MIXED_BASE]["order"] = order
            tau = form.get("tau_film_s")  # a finite film; a session without one has none
            ss[MIXED_BASE]["film"] = tau is not None
            if tau is not None:
                ss[MIXED_BASE]["tau"] = checked("m_tau", tau)
            ss[MIXED_BASE].update(mixed_law_from_block(form.get("law")))
    except (KeyError, TypeError, ValueError) as exc:
        notes.append(f"mixed model form not restored: {exc}")
    tm.restore_block(app.get("text"), kind, notes)  # after the kind: a text sets it
    fit = app.get("fit") or {}
    if fit.get("example"):
        ss[EXAMPLE_KEY] = True
    edits = {}
    for name, entry in (fit.get("waveform_edits") or {}).items():
        try:
            edits[str(name)] = (str(entry["sha256"]), _wave_values(entry["values"]))
        except (KeyError, TypeError, ValueError) as exc:
            notes.append(f"waveform edits of {name} not restored: {exc}")
    ss[WAVE_EDITS] = edits
    start = start_entries(fit.get("start_from_diagnostics"), notes)
    if start:
        ss[START_APPLIED] = start
    columns = fit.get("columns")
    if isinstance(columns, dict):
        by = "position" if columns.get("by") == "position" else "name"
        names = ("potential", "current", "time", "unit", "pattern")
        ss[rs.COLUMNS] = {**{k: columns.get(k) for k in names}, "by": by}
    pending = {}
    for key, value in (fit.get("widgets") or {}).items():
        if not fit_key(str(key)):
            notes.append(f"{key}: not a Fit data input, left out")
            continue
        try:
            pending[key] = checked(key, value)
        except ValueError as exc:
            notes.append(f"{key} not restored: {exc}")
    if not fit.get(PULSE_OWN_KEY):
        _seed_pulse_choice(pending, widgets)
    ss[rs.FIT_PENDING] = old_window(pending)
    use = {int(k.removeprefix("fit_seg_use_")): v for k, v in pending.items()
           if _seg_key(k) == "fit_seg_use_"}  # fmt: skip
    if not all(use.values()):  # an explicit choice: kept until files that have it come
        ss[LOADED_KEY] = sorted(k for k, on in use.items() if on)


def start_entries(block, notes: list[str]) -> list[dict]:
    """A session's start values from the diagnostics, each checked; bad ones noted."""
    if block is None:
        return []
    if not isinstance(block, list):
        notes.append("start values from the diagnostics not restored: not a list")
        return []
    out = []
    for e in block:
        try:
            value = float(e["value"])
            if isinstance(e["value"], bool) or not math.isfinite(value):
                raise ValueError(f"value {e['value']!r}")
            out.append({"parameter": str(e["parameter"]), "key": str(e["key"]),
                        "value": value, "source": str(e["source"]),
                        "files": [str(f) for f in e.get("files") or []],
                        "model": str(e.get("model", ""))})  # fmt: skip
        except (KeyError, TypeError, ValueError, OverflowError) as exc:
            notes.append(f"a start value from the diagnostics not restored: {exc}")
    return out


# The waveform table's editable columns (fit_cv.fit_cv): a session's edit names only these;
# "file" and "from" are the table's own (read-only) and never restored.
WAVE_COLUMNS = ("use", "scan rate (V/s)", "E_start (V)", "E_vertex (V)", "E_vertex2 (V)", "pH",
                ACQ_COLUMN, STEP_COLUMN)  # fmt: skip


def _wave_values(values: dict) -> dict:
    """A session's waveform edit of one file, checked column by column."""
    if not isinstance(values, dict):
        raise ValueError("not a mapping of columns to values")
    out = {}
    for col, value in values.items():
        if col not in WAVE_COLUMNS:
            raise ValueError(f"{col!r} is not an editable column")
        if col == "use":
            if not isinstance(value, bool):
                raise ValueError(f"use must be true or false, not {value!r}")
        elif col == ACQ_COLUMN:  # the file's acquisition label
            if value not in ACQ_CHOICES:
                raise ValueError(f"acquisition must be one of {ACQ_CHOICES}, not {value!r}")
        elif value is not None and (isinstance(value, bool)
                                    or not isinstance(value, numbers.Real)
                                    or not math.isfinite(value)):  # fmt: skip
            raise ValueError(f"{col} must be a number, not {value!r}")
        out[col] = value
    return out


def _expected(files: dict, notes: list[str]) -> dict:
    """The session's file lists, each entry checked: name, 64-hex SHA-256, size."""
    out = {}
    for role in ("data", "blanks"):
        rows = []
        for entry in files.get(role) or []:
            try:
                sha = str(entry["sha256"]).lower()
                if len(sha) != 64 or any(c not in "0123456789abcdef" for c in sha):
                    raise ValueError("not a SHA-256")
                rows.append({"name": str(entry["name"]), "sha256": sha,
                             "size_bytes": int(entry.get("size_bytes", 0))})  # fmt: skip
            except (KeyError, TypeError, ValueError) as exc:
                notes.append(f"a {role} entry is malformed and left out ({exc})")
        if rows:
            out[role] = rows
    return out


# ------------------------------------------------------------------ 1.0 files: conversion
def _electrode_widgets(electrode, prefix: str, out: dict) -> None:
    """The planar electrode fields with this prefix ("" solution, "s_", "m_")."""
    if electrode.disc_radius_mm is not None:
        out[f"{prefix}shape"] = DISC
        out[f"{prefix}disc_radius"] = float(electrode.disc_radius_mm)
    else:
        out[f"{prefix}shape"] = OTHER_SHAPE
        out[f"{prefix}area"] = float(electrode.area_mm2)


def _sweep_widgets(wave, prefix: str, out: dict) -> None:
    """A CV or LSV programme into the fields with this prefix ("s_", "m_"; "sol_" also
    takes three_seg and Evert2 unprefixed)."""
    out[f"{prefix}technique"] = wave.technique
    out[f"{prefix}Estart"] = float(wave.E_start)
    out[f"{prefix}Evert"] = float(wave.E_vertex)
    out[f"{prefix}rate"] = float(wave.scan_rate_V_s)
    out[f"{prefix}cycles"] = int(wave.n_cycles)
    vertex = "" if prefix == "sol_" else prefix
    out[f"{vertex}three_seg"] = wave.E_vertex2 is not None
    if wave.E_vertex2 is not None:
        out[f"{vertex}Evert2"] = float(wave.E_vertex2)


def _staircase_widgets(acq: Acquisition, out: dict, prefix: str = "sol_") -> None:
    """A staircase into the sidebar's Staircase CV/LSV fields of a model kind ("sol_",
    "s_", "m_"), when the block is one they can draw (no window); otherwise
    the block is kept as loaded (ACQ_LOADED) on the CV or LSV."""
    if acq.mode != "staircase" or acq.window_s or acq.step_V < 1e-5 or acq.gamma < 0.01:
        return  # a window or a value under the widgets' limits: kept as loaded
    out[f"{prefix}technique"] = f"Staircase {out[f'{prefix}technique']}"
    out[f"{prefix}stepmV"] = float(acq.step_V) * 1e3
    if acq.sampling == "averaged":
        out[f"{prefix}sampling"] = "averaged over the step"
    elif acq.gamma == 1.0:
        out[f"{prefix}sampling"] = "end of each step"
    else:
        out[f"{prefix}sampling"] = "at γ of each step"
        out[staircase_gamma_key(prefix)] = float(acq.gamma)


def _pulse_widgets(wave, prefix: str, out: dict) -> None:
    """An NPV, DPV or SWV into sidebar.pulse_form's fields with this prefix: a block
    the widgets can draw (values inside their limits); otherwise the technique stays as
    the sidebar had it and the load names what did not carry over."""
    p = wave.pulse
    label = "Cyclic SWV" if wave.technique == "SWV" and p.cyclic else wave.technique
    out[f"{prefix}technique"] = label
    out[f"{prefix}Estart"] = float(wave.E_start)
    out[f"{prefix}Evert"] = float(p.E_end)
    out[f"{prefix}pstepmV"] = float(p.step_V) * 1e3
    out[f"{prefix}tpulsems"] = float(p.t_pulse_s) * 1e3
    out[f"{prefix}tquiet"] = float(p.t_quiet_s)
    out[f"{prefix}psampling"] = next(k for k, v in PULSE_SAMPLING.items() if v == p.sampling)
    if p.sampling == "averaged":
        out[f"{prefix}pwinms"] = float(p.window_s) * 1e3
    if p.t_base_s is not None:
        out[f"{prefix}tbasems"] = float(p.t_base_s) * 1e3
    if p.E_base is not None:
        out[f"{prefix}Ebase"] = float(p.E_base)
    if p.pulse_V is not None:  # signed in the block; a magnitude and a flag in the form
        out[f"{prefix}dpvmV"] = abs(float(p.pulse_V)) * 1e3
        out[f"{prefix}pagainst"] = bool(p.pulse_against_scan)
    if p.amplitude_V is not None:
        out[f"{prefix}swvmV"] = float(p.amplitude_V) * 1e3
        out[f"{prefix}swvresid"] = next(k for k, v in SWV_RESIDUALS.items()
                                        if v == p.residual)  # fmt: skip


def _wave_widgets(wave, prefix: str, out: dict) -> None:
    """A sweep (and its staircase) or a pulse technique into a model kind's fields."""
    if wave.is_pulse:
        _pulse_widgets(wave, prefix, out)
        return
    _sweep_widgets(wave, prefix, out)
    _staircase_widgets(wave.acquisition, out, prefix)


def _step_widgets(wave, prefix: str, out: dict) -> None:
    """A CA or chronocoulometry into a solution model's Technique fields ("sol_").
    A layer's step is never a 1.0 fit.yaml (config.from_yaml refuses it: no fit of a
    layer's step); its session restores through the s_/m_ widget keys."""
    out[f"{prefix}technique"] = "Chronocoulometry" if wave.observation == "charge" else "CA"
    out[f"{prefix}Erest"] = float(wave.E_start)
    out[f"{prefix}Estep"] = float(wave.E_step)
    out[f"{prefix}duration"] = float(wave.duration_s)


def _surface_widgets(model: SurfaceModel, out: dict) -> None:
    """A SurfaceModel into the surface form's fields (regime, kinetics, couples, values)."""
    if model.square is not None:
        regime = "square"
    elif model.tau_film_s is not None:
        regime = "film"
    elif model.sigma_E0_V:
        regime = "dispersion"
    elif model.has_interactions:
        regime = "frumkin"
    else:
        regime = "layer"
    out["s_regime"] = next(k for k, v in SURFACE_REGIMES.items() if v == regime)
    if regime not in ("frumkin", "square"):
        out["s_ncouples"] = len(model.couples)
    first = model.couples[0]
    out["s_kinetics"] = (
        "nernst" if first.reversible else "marcus" if first.marcus else "butler_volmer"
    )
    for key in model.param_keys():
        if key not in ("S.Ru_ohm", "S.tau_ratio"):  # own R_u field; no field for D(θ) yet
            out[f"s_{key}"] = float(model.get(key))
    out["s_T"] = float(model.T_K)
    out["s_Ru"] = float(model.Ru_ohm)
    if model.square is not None:
        out["s_pH"] = float(model.square.pH)


def _numerics_widgets(numerics, notes: list[str], out: dict) -> None:
    """The accuracy preset (and the engine, and the form of the fast steps) a Numerics names."""
    preset = next(
        (
            name
            for name, p in NUMERICS_PRESETS.items()
            if (p.rtol, p.mesh_refine) == (numerics.rtol, numerics.mesh_refine)
        ),
        None,
    )
    if preset is None:
        notes.append(f"numerics rtol {numerics.rtol:g}, mesh ×{numerics.mesh_refine:g} is not "
                     "one of the app's presets: Normal is used")  # fmt: skip
        preset = "Normal"
    out["numerics_preset"] = preset
    out[ENGINE_KEY] = OLD_ENGINES.get(numerics.engine, numerics.engine)  # no native choice
    out[EQUILIBRIUM_KEY] = numerics.equilibrium


def _put_reference(model, notes: list[str]):
    """A model file's declared reference as the working reference: SHE, RHE or a tabulated
    electrode by name, anything else as a Custom label (no offset). Nothing is converted: the
    file's potentials are against it. A file that declares none leaves it unspecified.

    A mixed model whose two sides declare different references gets its surface side
    converted to the solution's, or loaded as written with a note.
    Returns the model, converted or not.
    """
    declared = (getattr(model, "reference", None) or "").strip()
    if isinstance(model, MixedModel):
        sol, lay = model.solution.reference, model.surface.reference
        declared = (sol or lay or "").strip()
        if sol and lay and not refel.same(sol, lay):
            surface, note = refel.rebase_mechanism(model.surface, refel.named(sol))
            model = replace(model, surface=surface)
            notes.append(f"surface side: {note}")
    if not declared:
        return model
    working = refel.named(declared)
    ss = st.session_state
    if not working.custom:
        ss[dsp.REF_CHOICE_KEY] = working.name
    else:
        ss[dsp.REF_CHOICE_KEY] = refel.CUSTOM
        ss[dsp.REF_KEY] = working.name
    notes.append(f"working reference set to {working.name}, as the file declares")
    return model


def _convert(sf: SessionFile, notes: list[str]) -> None:
    """A 1.0 fit.yaml, mechanism or mixed-model file into the inputs that build it."""
    ss = st.session_state
    if isinstance(sf.model, FitConfig):
        sf.model = replace(sf.model, chemistry=_put_reference(sf.model.chemistry, notes))
    else:
        sf.model = _put_reference(sf.model, notes)
    if sf.kind == "mechanism":
        _set_kind(SOLUTION)
        _put_builder({"mechanism": mechanism_body(sf.model)})
        ss[TPL_FROM] = CUSTOM
        ss[HELD][ENTRY_KEY] = CUSTOM
        ss[RU_KEPT] = float(sf.model.Ru_ohm)
        ss[T_KEPT] = float(sf.model.T_K)
        return
    if sf.kind == "mixed":
        _set_kind(MIXED)
        _put_mixed(sf.model)
        return
    cfg: FitConfig = sf.model
    model, out = cfg.chemistry, {}
    if isinstance(model, MixedModel):
        _set_kind(MIXED)
        _put_mixed(model)
        out.update(electrode_widgets(cfg.electrode, "m_", "m_"))  # any geometry
        _wave_widgets(cfg.waveform, "m_", out)  # a sweep and its staircase, or a pulse
        _numerics_widgets(cfg.numerics, notes, out)
        out.pop(ENGINE_KEY)  # a mixed model has no engine choice: always native
        out.pop(EQUILIBRIUM_KEY)  # nor a fast-step choice (mixed models refuse fast steps)
    elif isinstance(model, SurfaceModel):
        _set_kind(SURFACE)
        _surface_widgets(model, out)
        if model.tau_ratio != 1.0:  # the form has no D(θ) field yet
            notes.append(
                f"the film's D(θ) (tau_ratio = {model.tau_ratio:g}) is not restored: the app "
                "has no field for it yet, so the film runs with one D_ct (tau_ratio = 1). "
                "Fit it with fit_folder.py or the API."
            )
        _electrode_widgets(cfg.electrode, "s_", out)
        _wave_widgets(cfg.waveform, "s_", out)
    else:
        _set_kind(SOLUTION)
        if isinstance(model, Chemistry):
            out.update({
                ENTRY_KEY: model.mechanism, "sol_kinetics": model.kinetics, "sol_E0": model.E0,
                "sol_n": model.n, "sol_Dox": model.D_ox_cm2_s, "sol_Dred": model.D_red_cm2_s,
                "sol_cox": model.c_ox_mM, "sol_cred": model.c_red_mM, "sol_k0": model.k0_cm_s,
                "sol_alpha": model.alpha, "sol_lambda": model.lambda_eV,
                "sol_kchem": model.k_chem_s,
            })  # fmt: skip
        else:
            _put_builder({"mechanism": mechanism_body(model)})
            ss[TPL_FROM] = CUSTOM
            out[ENTRY_KEY] = CUSTOM
        out[RU_KEY] = float(model.Ru_ohm)
        out[T_KEY] = float(model.T_K)
        electrode = cfg.electrode
        out["sol_geometry"] = electrode.geometry
        if electrode.geometry == "planar":
            _electrode_widgets(electrode, "", out)
        else:
            out["sol_radius_um"] = float(electrode.radius_um)
            out["sol_length_mm"] = float(electrode.length_mm)
        wave = cfg.waveform
        if wave.technique == "CA":
            _step_widgets(wave, "sol_", out)
        else:
            _wave_widgets(wave, "sol_", out)
        _numerics_widgets(cfg.numerics, notes, out)
    _put_widgets(out, notes)
    pending = {fit_names_key(model, cfg.waveform.is_pulse): list(cfg.fit),
               "fit_max_iter": int(cfg.max_iterations)}  # fmt: skip
    for name, (lo, hi) in cfg.bounds.items():
        pending[f"lim_lo_{name}"], pending[f"lim_hi_{name}"] = float(lo), float(hi)
    pending.update(segment_widgets(cfg.segments, cfg.windows))
    pending.update(background_widgets(cfg.background, notes))
    pending.update(capacitance_widgets(cfg.capacitance))
    # The file's own `cycles`; a file without the key is cycle 1 in the app (its default),
    # where fit_folder.py reads it as `all`
    pending.update(cyc.widgets(cfg.cycles if "cycles" in sf.config else None))
    if cfg.segments is not None:
        ss[LOADED_KEY] = list(cfg.segments)  # checked against the files once they come
    ss[rs.FIT_PENDING] = pending
    read = cfg.read
    ss[rs.COLUMNS] = {"by": "position", "potential": read.potential, "current": read.current,
                      "time": read.time, "unit": read.current_unit,
                      "pattern": read.pattern}  # fmt: skip


# Every field a mixed form's law can hold, for a hand-edited session's check.
_LAW_FIELDS = frozenset(k for keys in LAW_KEYS.values() for k in keys) | set(MIXED_SQUARE_KINETIC)


def mixed_law_from_block(block) -> dict:
    """The mixed form's law (`law`, `law_values`, `pH` of its base) from a session's
    `app.mixed.form.law` block; absent (a session saved without a law, or a Langmuir layer): the
    Langmuir layer. Raises ValueError for a block this form cannot hold."""
    if block is None:
        return {"law": "layer", "law_values": {}}
    if not isinstance(block, dict):
        raise ValueError("the layer's law is a block of regime, values and pH")
    regime = block.get("regime")
    if regime not in MIXED_LAWS.values():
        raise ValueError(f"unknown layer law {regime!r}")
    values = block.get("values") or {}
    if not isinstance(values, dict):
        raise ValueError("the layer law's values are a block of key: number")
    out = {}
    for key, value in values.items():
        if key not in _LAW_FIELDS:
            raise ValueError(f"{key!r} is not a field of a layer law")
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"{key} must be a number")
        if not math.isfinite(value):  # a number field holds no infinity
            raise ValueError(f"{key} must be finite")
        out[key] = float(value)
    result = {"law": regime, "law_values": out}
    if "pH" in block:
        result["pH"] = checked("m_pH", block["pH"])
    return result


def resistance_widgets(body: dict, notes: list[str]) -> dict:
    """The cell group's values (cell_panel) of a loaded file whose fit.yaml part
    (`SessionFile.config`, a session's or a 1.0 fit.yaml's) has a `resistance` block (an R_u
    law or R_p); {} without one, so an older file keeps the group's defaults (no
    law, no R_p). A block the library refuses is named in `notes`."""
    if not isinstance(body, dict) or body.get("resistance") is None:
        return {}
    try:
        cell = cell_from_record(body["resistance"])
    except (TypeError, ValueError) as exc:
        notes.append(f"resistance (R_u law / R_p) not restored: {exc}")
        return {}
    return cp.widgets(cell)


def _put_mixed(model: MixedModel) -> None:
    """A mixed model into its form and its builder, as the form's own loader does."""
    ss = st.session_state
    ss["mixed_tpl"] = model
    _put_builder({"mechanism": mechanism_body(model.solution)}, SOL_PREFIX)


def apply_pending() -> None:
    """Apply a session file read on the last run; called before any widget is drawn."""
    ss = st.session_state
    ss[rs.ATTACHED] = {}  # this run's attachments, recorded by the Fit tab
    ss.pop(rs.CONFIG_NOW, None)
    ss.pop(rs.COLUMNS_NOW, None)
    pending = ss.pop(PENDING, None)
    if pending is None:
        return
    name, sf = pending
    notes: list[str] = []
    _reset()
    if sf.kind == "session":
        try:
            _restore(sf.app, notes)
        except (AttributeError, KeyError, TypeError, ValueError) as exc:  # a hand-edited block
            notes.append(f"part of the session is malformed and was not restored ({exc!r})")
        try:
            ss[rs.EXPECTED] = _expected(sf.files, notes)
        except (AttributeError, TypeError) as exc:
            notes.append(f"the session's file list is malformed ({exc!r})")
    else:
        _convert(sf, notes)
    # sessions and fit.yaml files alike: the block over a session's own cell values (they
    # agree when the session was saved here; a hand-edited block is what fit_folder.py runs)
    _put_widgets(resistance_widgets(sf.config, notes), notes)
    ss[CHECK] = sf.config
    ss[NOTES] = (name, sf.kind, notes)
    ss[ACQ_LOADED] = _loaded_acquisition(sf, notes)


def _loaded_acquisition(sf: SessionFile, notes: list[str]) -> Acquisition | None:
    """The acquisition block a loaded file's waveform carries (None: the default ramp). A
    draft session has no waveform block: its file list alone says PalmSens."""
    wave = sf.config.get("waveform")
    block = wave.get("acquisition") if isinstance(wave, dict) else None
    if block is None and sf.kind == "session" and palmsens_origin({"files": sf.files}):
        technique = (wave or {}).get("technique") if isinstance(wave, dict) else None
        if technique in (None, "CV", "LSV"):
            block = {"end_of_step_sampling": True}
    if block is None:
        return None
    try:
        acq = Waveform(acquisition=block).acquisition
        acq.validate()
    except (TypeError, ValueError) as exc:
        notes.append(f"the waveform's acquisition block was not restored ({exc})")
        return None
    return None if acq == Acquisition() else acq


def with_loaded_acquisition(wave: Waveform) -> Waveform:
    """The sidebar's waveform with the loaded file's acquisition block (a CV or LSV)."""
    acq = st.session_state.get(ACQ_LOADED)
    if acq is None or wave.technique not in ("CV", "LSV") or wave.acquisition == acq:
        return wave
    if wave.acquisition != Acquisition():  # a staircase picked in the sidebar wins
        return wave
    return replace(wave, acquisition=acq)


# ------------------------------------------------------------------ comparison and panel
def _same(a, b) -> bool:
    """Equality of parsed YAML where NaN equals NaN and 1 equals 1.0."""
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(_same(a[k], b[k]) for k in a)
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b, strict=True))
    if (
        isinstance(a, numbers.Real)
        and isinstance(b, numbers.Real)
        and not (isinstance(a, bool) or isinstance(b, bool))
    ):
        return (math.isnan(a) and math.isnan(b)) or a == b
    return a == b


def _resistance_differs(saved: dict) -> list[str]:
    """["resistance"] when a file's `resistance` block is not the record the cell group
    built; null, {} and an inactive record ({R_p_ohm: .inf}) are no record, as
    the group's current() None. [] without the key."""
    if not isinstance(saved, dict) or "resistance" not in saved:
        return []
    try:
        want = saved["resistance"]
        want = None if want is None else cell_from_record(want)
        same = (want if want is not None and want.active else None) == cp.current()
    except (TypeError, ValueError):
        same = False
    return [] if same else ["resistance"]


def _one_mixed_reference(saved: dict) -> dict:
    """A mixed file that declares its reference on one side only, with that reference on
    both: the app restores it so (_put_reference sets the working reference, which the
    restored model carries on both sides), and only then does the file's model have the
    network form the app writes, so the two compare as one model, not as `mixed` against
    `network`. Any other file is returned as it is."""
    body = saved.get("mixed")
    if not isinstance(body, dict):
        return saved
    sol, lay = body.get("solution"), body.get("surface")
    if not (isinstance(sol, dict) and isinstance(lay, dict)):
        return saved
    a, b = sol.get("reference"), lay.get("reference")
    if bool(a) == bool(b):
        return saved
    ref = a or b
    both = {**body, "solution": {**sol, "reference": ref}, "surface": {**lay, "reference": ref}}
    return {**saved, "mixed": both}


def differences(saved: dict, model, electrode, wave) -> list[str]:
    """Parts of a file's model, electrode, technique and numerics that the restored inputs
    do not build (empty when they agree, or when the file has no model part), and its
    `resistance` block when the cell group does not build it."""
    res = _resistance_differs(saved)
    saved = _one_mixed_reference(saved)
    try:
        want = model_parts(saved)
    except (KeyError, TypeError, ValueError) as exc:
        return [f"its fit configuration could not be read ({exc})"]
    # only what the file states: a mechanism or mixed-model file names no electrode
    want = {k: v for k, v in want.items() if k in saved or (k == "numerics" and "fit" in saved)}
    if not want:
        return res
    if model is None:
        return ["the file has a complete model, the restored inputs do not build one"]
    cfg = FitConfig(model, electrode, wave, fit=[], numerics=current_numerics(model))
    got = model_parts(yaml.safe_load(to_yaml(cfg)))
    # the model under the file's own key: a legacy `mechanism` and the `network` the app
    # writes hold the same model in the same form (model_parts re-serialises both)
    mine = next((k for k in MODEL_KEYS if k in got), None)
    theirs = next((k for k in MODEL_KEYS if k in want), None)
    if mine is not None and theirs is not None and mine != theirs:
        got[theirs] = got.pop(mine)
    numerics = want.get("numerics")
    if isinstance(numerics, dict) and numerics.get("engine") == "auto":
        # the inputs pin the engine "auto" resolves to (current_numerics): a file
        # that says auto, or names no engine, builds the same run
        auto = Numerics(engine="auto", equilibrium=numerics.get("equilibrium", "lumped"))
        want["numerics"] = {**numerics, "engine": rows_numerics(model, auto).engine}
    return [k for k in sorted(want) if not _same(want[k], got.get(k))] + res


def session_panel(box, kind: str, model, electrode, wave) -> None:
    """Sidebar group: save the session, load one (or a fit.yaml or model file), and what
    the last load could not carry over."""
    ss = st.session_state
    rs.keep_fit(fit_key)  # before the save below, which writes them
    check = ss.pop(CHECK, None)
    if check is not None and ss.get(NOTES):
        diff = differences(check, model, electrode, wave)
        if diff:
            ss[NOTES][2].append(
                "the restored inputs differ from the file's fit configuration in: "
                + ", ".join(diff)
                + ". The app shows the inputs; saving the session again "
                "writes both from them."
            )
    loaded = ss.get(NOTES)
    expected = ss.get(rs.EXPECTED) or {}
    with box.expander("Session: save or load every input", expanded=bool(loaded)):
        st.download_button(
            "Save session (.yaml)", session_text(kind, model, electrode, wave),
            "echem-lab_session.yaml", "application/x-yaml", key="session_save",
            help="Every input of the app in one file, for every model kind: sidebar, "
            "builder tables, Display, and Fit data's choices. Data files are not in it: "
            "their names, sizes and SHA-256 hashes are, to check them when you attach "
            "them again. No results.",
        )  # fmt: skip
        up = st.file_uploader(
            "Load a session (.yaml); a fit.yaml or mechanism file loads too",
            type=["yaml", "yml"], key="session_upload",
            help="Replaces every input. Attach the data files again in Fit data.",
        )  # fmt: skip
        if up is None:
            ss.pop(LOADED, None)  # the same file uploaded again loads again
        elif ss.get(LOADED) != up.file_id:
            try:
                sf = read_session(io.decode_text(up.getvalue()))
            except (ValueError, TypeError, KeyError, yaml.YAMLError) as exc:
                st.error(f"{up.name}: {exc}")
            else:
                ss[LOADED] = up.file_id
                ss[PENDING] = (up.name, sf)
                st.rerun()
        if loaded:
            name, what, notes = loaded
            label = {"session": "session", "fit": "fit.yaml", "mechanism": "mechanism file",
                     "mixed": "mixed-model file"}[what]  # fmt: skip
            st.caption(f"Loaded {name} ({label}).")
            for note in notes:
                st.warning(note)
            acq = ss.get(ACQ_LOADED)
            if acq is not None and acq.end_of_step_sampling:
                st.info(END_OF_STEP_NOTE)
        waiting = [e["name"] for role in ("data", "blanks") for e in expected.get(role, [])]
        if waiting:
            st.info("Attach again in Fit data: " + ", ".join(waiting))
