"""Background baseline for the fit, under step 3 of the Fit tab.

A background the model does not contain (a foreign faradaic wave, a capacitance that varies
with potential) is fitted *with* the model, never subtracted before it
(echemlab.background): the user picks its parts and places up to two windows per segment
outside the waves. A blank (step 1) stays the recommended remedy when one exists.

The fields are plain numbers, restored by the session and drawn on the working plot (a
drag or two clicks fill them, working_plot.targets). The preview on the plot is the
background fitted to the raw current of the windows alone; the fit re-estimates it with
the model's current subtracted.

Below it, the capacitance the fit projects: the ideal double layer C_dl,
or a constant phase element (background.CPE) with its exponent α (start value, or held) and
one Q per file or one shared Q. α is fitted by choosing "CPE exponent α" in *Parameters to
fit*; the fields are plain values the session restores, as the background's.

Inputs:  the number of segments and their labels, whether R_u > 0 and a blank is matched.
Outputs: a background.Background (or None) and an error that blocks the fit; a
background.CPE (or None) and its own error.
"""

from __future__ import annotations

import re

import numpy as np
import streamlit as st

from app_parts import restore as rs
from echemlab import background as bgm
from echemlab import fit

ON_KEY = "fit_bg_on"
FARADAIC_KEY = "fit_bg_faradaic"
CAPACITIVE_KEY = "fit_bg_capacitive"
N_WINDOWS = 2  # per segment: typically one before and one after the waves
# The capacitance: its kind, the CPE's α (start, or held) and whether Q is shared.
CAP_KIND_KEY = "fit_cap_kind"
CPE_ALPHA_KEY = "fit_cpe_alpha"
CPE_SHARE_KEY = "fit_cpe_share"
CAP_KINDS = {
    "double_layer": "C_dl, ideal capacitor (one per file)",
    "cpe": "CPE, constant phase element (Q, α)",
}
# Start of α in the field, as Simulate's (sidebar.SIM_CPE_ALPHA_START): inside the fit's 0.5–1
# range (background.ALPHA_BOUNDS), near the ideal capacitor (α = 1) but not at it; a start, not a
# value to keep.
CPE_ALPHA_START = 0.85


def window_keys(k: int, j: int) -> tuple[str, str]:
    """Session keys of background window j (1, 2) of segment k: (from, to)."""
    return f"fit_bg_lo_{k}_{j}", f"fit_bg_hi_{k}_{j}"


WINDOW_KEY = re.compile(r"fit_bg_(?:lo|hi)_([1-9][0-9]*)_([1-9][0-9]*)")


def missing_windows(n_seg: int) -> list[int]:
    """Segments past these files' n_seg for which a loaded session or fit.yaml still holds
    a background window (never drawn, so never taken): reported, never dropped silently."""
    pending = st.session_state.get(rs.FIT_PENDING) or {}
    return sorted({int(m.group(1)) for key, v in pending.items()
                   if (m := WINDOW_KEY.fullmatch(str(key))) and int(m.group(1)) > n_seg
                   and v is not None})  # fmt: skip


def _drop_missing(n_seg: int) -> None:
    """Button callback: forget the loaded windows of segments these files lack."""
    pending = st.session_state.get(rs.FIT_PENDING) or {}
    for key in list(pending):
        m = WINDOW_KEY.fullmatch(str(key))
        if m and int(m.group(1)) > n_seg:
            pending.pop(key)


def raw_fields(n_seg: int) -> tuple:
    """The fields exactly as held, for the fit fingerprint (a half-filled window too)."""
    ss = st.session_state
    wins = tuple(
        tuple(ss.get(key) for key in window_keys(k, j))
        for k in range(1, n_seg + 1)
        for j in range(1, N_WINDOWS + 1)
    )
    return (ss.get(ON_KEY), ss.get(FARADAIC_KEY), ss.get(CAPACITIVE_KEY), wins,
            tuple(missing_windows(n_seg)))  # fmt: skip


def _windows(n_seg: int) -> tuple[dict, list[str]]:
    """({segment: ((lo, hi), ...)}, errors) from the fields."""
    ss, out, errors = st.session_state, {}, []
    for k in range(1, n_seg + 1):
        wins = []
        for j in range(1, N_WINDOWS + 1):
            lo, hi = (ss.get(key) for key in window_keys(k, j))
            if lo is None and hi is None:
                continue
            if lo is None or hi is None:
                errors.append(f"background window {j} of segment {k}: give both From and To")
            elif hi <= lo:
                errors.append(f"background window {j} of segment {k}: From < To")
            else:
                wins.append((float(lo), float(hi)))
        if wins:
            out[k] = tuple(wins)
    return out, errors


def current_background(n_seg: int) -> bgm.Background | None:
    """The Background the fields describe, read before step 3 is drawn; None if off or
    incomplete (step 3 reports why)."""
    ss = st.session_state
    for key in (ON_KEY, FARADAIC_KEY, CAPACITIVE_KEY):
        rs.take(key)
    for k in range(1, n_seg + 1):
        for j in range(1, N_WINDOWS + 1):
            for key in window_keys(k, j):
                rs.take(key)
    if not ss.get(ON_KEY) or missing_windows(n_seg):
        return None
    windows, errors = _windows(n_seg)
    bg = bgm.Background(
        windows,
        bgm.FARADAIC.get(ss.get(FARADAIC_KEY, "linear"), 1),
        bgm.CAPACITIVE.get(ss.get(CAPACITIVE_KEY, "none")),
    )
    try:
        bg.validate()
    except ValueError:
        return None
    return None if errors else bg


def background_controls(
    n_seg: int, labels: list[str], ru: bool, blanked: bool
) -> tuple[bgm.Background | None, str | None]:
    """Step 3's background section: (Background or None, error blocking the fit)."""
    ss = st.session_state
    current_background(n_seg)  # takes the restored values
    ss.setdefault(ON_KEY, False)
    ss.setdefault(FARADAIC_KEY, "linear")
    ss.setdefault(CAPACITIVE_KEY, "none")
    with st.expander("Background baseline (optional)", expanded=bool(ss.get(ON_KEY))):
        st.caption(
            ("A blank is subtracted (step 1): use this only for a background the blank "
             "left. " if blanked else
             "**A blank CV (step 1) is the recommended remedy when one exists.** ")
            + "Without one, a background the model does not contain (a foreign faradaic "
            "wave such as residual O₂ reduction, or a capacitance that changes with "
            "potential) can be fitted *with* the model: it is never subtracted before the "
            "fit, so the model's own current (a reverse sweep carries the forward wave's "
            "diffusional tail) is not taken for background. Place the windows where only "
            "background is expected, outside the waves; their points join the fit. C_dl "
            "stays the constant capacitance: the capacitive part has no constant term, so "
            "it is not counted twice."
        )  # fmt: skip
        on = st.checkbox("Fit a background with the model", key=ON_KEY)
        c1, c2 = st.columns(2)
        c1.selectbox(
            "Faradaic part B(E) (same on both sweeps)", list(bgm.FARADAIC), key=FARADAIC_KEY,
            disabled=not on,
            help="A steady current: the same sign forward and reverse. A polynomial cannot "
            "follow a sigmoidal wave through its rise: keep that rise out with a fit window.",
        )  # fmt: skip
        c2.selectbox(
            "Capacitive part ΔC(E)·dE/dt (flips with the sweep)", list(bgm.CAPACITIVE),
            key=CAPACITIVE_KEY, disabled=not on,
            help="A capacitance that changes with potential, on top of C_dl. No constant "
            "term: that is C_dl itself.",
        )  # fmt: skip
        for k in range(1, n_seg + 1):
            cols = st.columns([2] + [1, 1] * N_WINDOWS)
            cols[0].markdown(f"Segment {labels[k - 1] if k <= len(labels) else k}")
            for j in range(1, N_WINDOWS + 1):
                lo, hi = window_keys(k, j)
                cols[2 * j - 1].number_input(f"Window {j} from (V)", value=None, format="%.3f",
                                             key=lo, disabled=not on)  # fmt: skip
                cols[2 * j].number_input("to (V)", value=None, format="%.3f", key=hi,
                                         disabled=not on)  # fmt: skip
        if not on:
            return None, None
        windows, errors = _windows(n_seg)
        bg = bgm.Background(windows, bgm.FARADAIC[ss[FARADAIC_KEY]],
                            bgm.CAPACITIVE[ss[CAPACITIVE_KEY]], after_blank=blanked)  # fmt: skip
        if not errors:
            try:
                bg.validate()
            except ValueError as exc:
                errors.append(str(exc))
        missing = missing_windows(n_seg)
        if missing:
            names = ", ".join(map(str, missing))
            errors.append(f"the loaded background has windows on segment {names}, which "
                          f"these files lack (they have {n_seg})")  # fmt: skip
            st.button(f"Drop the background windows of segment {names}", key="fit_bg_drop",
                      on_click=_drop_missing, args=(n_seg,))  # fmt: skip
        if ru:
            errors.append(
                "a background cannot be fitted behind R_u > 0 (it would also drop across "
                "R_u): subtract a blank, or keep the background out with fit windows"
            )
        if errors:
            return None, "; ".join(errors)
        st.caption(bg.describe() + ". Drawn on the working plot (preview).")
        return bg, None


def preview(
    sweep: fit.Sweep, bg: bgm.Background, cpe: bgm.CPE | None = None, alpha_fitted: bool = False
) -> tuple[np.ndarray, np.ndarray] | None:
    """(E, baseline) of one file: C·dE/dt + background fitted to the raw current of the
    windows alone (no model), for the working plot; None when it cannot be drawn. With a
    CPE the capacitive columns are the fit's: Q·ψ_α and ΔQ(E)·ψ_α at the start α, so the
    preview does not draw an ideal capacitor where the fit uses ψ_α."""
    try:
        p = fit._prepare(
            fit.Sweep(
                sweep.name,
                sweep.potential,
                sweep.current_A,
                sweep.wave,
                sweep.time_s,
                background=bg,
            )  # fmt: skip
        )
    except ValueError:
        return None
    # α as fit_sweeps sees it: None (the data's dE/dt) for C_dl and for a CPE *held* at 1;
    # a fitted α uses ψ_α up to 1
    held_at_1 = cpe is not None and cpe.alpha == 1.0 and not alpha_fitted
    alpha = None if cpe is None or held_at_1 else float(cpe.alpha)
    col, basis = fit._columns(p, alpha)
    A = np.column_stack([col, basis])
    coef = np.linalg.lstsq(A[p.bgw], p.cur[p.bgw], rcond=None)[0]
    return p.E, A @ coef


def raw_capacitance() -> tuple:
    """The capacitance fields exactly as held, for the fit fingerprint."""
    ss = st.session_state
    return tuple(ss.get(k) for k in (CAP_KIND_KEY, CPE_ALPHA_KEY, CPE_SHARE_KEY))


def current_capacitance() -> bgm.CPE | None:
    """The CPE the fields describe (None for C_dl, or a value out of range), read before the
    capacitance section is drawn: a loaded session's values are taken here first."""
    ss = st.session_state
    for key in (CAP_KIND_KEY, CPE_ALPHA_KEY, CPE_SHARE_KEY):
        rs.take(key)
    if ss.get(CAP_KIND_KEY, "double_layer") != "cpe":
        return None
    cpe = bgm.CPE(float(ss.get(CPE_ALPHA_KEY, CPE_ALPHA_START)), bool(ss.get(CPE_SHARE_KEY)))
    try:
        cpe.validate()
    except ValueError:
        return None
    return cpe


def capacitance_controls(ru: bool) -> tuple[bgm.CPE | None, str | None]:
    """The capacitance section of step 3: (CPE or None for C_dl, error blocking the fit).
    `ru`: the model is behind an R_u (constant or a law); the CPE then runs as its R–C
    ladder through R_u in the fit, and the fit's own refusals (a cycle cut from a
    multi-cycle file) are its messages."""
    ss = st.session_state
    current_capacitance()  # takes the restored values
    ss.setdefault(CAP_KIND_KEY, "double_layer")
    ss.setdefault(CPE_ALPHA_KEY, CPE_ALPHA_START)
    ss.setdefault(CPE_SHARE_KEY, False)
    with st.expander("Capacitance: C_dl or CPE", expanded=ss.get(CAP_KIND_KEY) == "cpe"):
        st.caption(
            "The capacitive current is projected with the model, file by file. C_dl is an "
            "ideal capacitor, i = C_dl·dE/dt. A constant phase element (CPE) is the "
            "dispersive version, i = Q·ψ_α(t) for the programme from rest (Q in µF s^(α−1)): "
            "a background whose slope grows as v^α, with an effective capacitance falling as "
            "v^(α−1) (printed and rough electrodes). α = 1 is C_dl again. Fit α by choosing "
            "*CPE exponent α* in the parameters to fit; otherwise it is held here. Q is "
            "fitted through the C_dl entry of the parameters, which it replaces."
        )  # fmt: skip
        kind = st.selectbox("Capacitance", list(CAP_KINDS), key=CAP_KIND_KEY,
                            format_func=CAP_KINDS.get)  # fmt: skip
        c1, c2 = st.columns(2)
        lo, hi = bgm.ALPHA_BOUNDS
        alpha = c1.number_input(
            "CPE exponent α (start, or held)", min_value=lo, max_value=hi, step=0.01,
            format="%.3f", key=CPE_ALPHA_KEY, disabled=kind != "cpe",
            help=f"In [{lo:g}, {hi:g}]: 1 is an ideal capacitor; ½ is Warburg-like, below it "
            "the element no longer looks capacitive.",
        )  # fmt: skip
        share = c2.checkbox(
            "One Q for every file", key=CPE_SHARE_KEY, disabled=kind != "cpe",
            help="Same electrode in every file (a scan-rate series): one Q fitted jointly. "
            "Off: each file its own Q, as C_dl.",
        )  # fmt: skip
        if kind != "cpe":
            return None, None
        cpe = bgm.CPE(float(alpha), bool(share))
        try:
            cpe.validate()
        except ValueError as exc:
            return None, str(exc)
        if ru:
            st.caption(
                "Behind R_u the CPE current also drops across R_u: the fit simulates it as "
                "its R–C ladder through R_u (Q and α are then optimiser variables, and each "
                "run is slower). A cycle cut from a multi-cycle file is refused there: fit "
                "all cycles together."
            )
        st.caption(
            "CPE memory from the start of each file's programme, electrode at rest before; a "
            "cycle cut from the file keeps the memory of the file's earlier cycles. A file "
            "whose recording starts after earlier cycles of a longer run misses their "
            "charging history."
        )
        return cpe, None
