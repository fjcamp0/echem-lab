"""
fit_pulse.py — the Fit tab's path for pulse data (NPV, DPV, SWV, cyclic SWV).

A pulse file is one column of potentials (NPV: the pulse; DPV: the base; SWV: the tread)
and one of data (NPV i, DPV δi, SWV Δi, or i_f and i_r alternating for a stacked SWV
residual), in programme order. The fit runs through fit.fit_sweeps on the sidebar's
programme (fit._prepare_pulse stamps each datum at its sample time and refuses a datum more
than half a step off the programme): no segments, windows, blanks, background, cycles or
projected C_dl, so the CV path's steps 2–3 do not apply.

Inputs:  the files Fit data read (name, bytes, table), the column mapping, the model,
         electrode and the sidebar's pulse waveform.
Outputs: steps 3 (What to fit) and 4 (Fit) of the Fit tab; the result is kept as
         `last_fit`, in the CV path's shape, so fit_cv.show_cv_fit draws step 5 and a
         saved session and fit.yaml carry it as any fit.
"""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

import numpy as np
import streamlit as st

from app_parts import cycles_panel as cyc
from app_parts import restore as rs
from app_parts.common import fixed_values, label
from app_parts.fit_cv import (
    FIT_RUNNING,
    FLOW_CV,
    progress_text,
    resolution_toggle,
    search_limits,
    section,
)
from app_parts.sidebar import current_numerics
from echemlab import background as bgm
from echemlab import fit, provenance, surface
from echemlab.config import FitConfig, ReadSpec
from echemlab.mixed import MixedModel
from echemlab.params import Chemistry, Electrode, Waveform
from echemlab.surface import SurfaceModel

PULSE_PATH = (
    "A pulse file is one potential column (NPV the pulse, DPV the base, SWV the tread) and "
    "one data column (NPV i, DPV δi, SWV Δi; i_f and i_r alternating in time order for a "
    "stacked SWV residual), in programme order. The programme is the sidebar's: a datum "
    "more than half a step from it is refused. C_dl is held in the model (q_C), not "
    "projected; no blanks, background, segments or cycles."
)
PULSE_IMPORT_NOTE = (
    "Instrument pulse files (PalmSens, NOVA, EC-Lab) are not read as pulse data yet: they "
    "wait for real method files. Export the potential and datum columns as text."
)


def pulse_options(chem, electrode: Electrode) -> tuple[list[str], list[str]]:
    """(options, default) of the parameters a pulse fit can fit: the CV path's, without
    the projected C_dl and a CPE's α (fit.PULSE_FIT_REFUSAL)."""
    if isinstance(chem, Chemistry):
        options = [
            k
            for k in fit.FITTABLE
            if not (k == "k0_cm_s" and chem.kinetics == "nernst")
            and not (k == "alpha" and chem.kinetics != "butler_volmer")
            and not (k == "lambda_eV" and chem.kinetics != "marcus")
            and not (k == "k_chem_s" and chem.mechanism == "E")
            and not (k == "Ru_ohm" and chem.Ru_ohm == 0)
            and not (k == "area_mm2" and electrode.geometry != "planar")
        ]
        default = ["k0_cm_s", "D_cm2_s"]
    elif isinstance(chem, SurfaceModel):
        options = [k for k in fit.fit_keys(chem)
                   if not (k == fit.AREA_KEY and electrode.geometry != "planar")]  # fmt: skip
        default = ["S.Gamma", "ET1.E0"]
    elif isinstance(chem, MixedModel):
        options = fit.fit_keys(chem)
        default = ["ads.S.Gamma", "ads.ET1.E0"]
    else:  # the keys of the form the fast steps run in
        options = [k for k in fit.fit_keys(chem, current_numerics(chem).equilibrium)
                   if not (k == fit.AREA_KEY and electrode.geometry != "planar")]  # fmt: skip
        default = []
    options = [k for k in options if k not in (fit.CAPACITANCE, bgm.ALPHA_KEY)]
    return options, [k for k in default if k in options]


def pulse_sweeps(files, arrays, wave: Waveform) -> tuple[list, list[str]]:
    """(sweeps, errors): one fit.Sweep per file on the sidebar's programme, checked the way
    the fit will read it (fit._prepare_pulse), so a wrong mapping is said before Fit."""
    sweeps, errors = [], []
    for name, _, df in files:
        try:
            E, i, _ = arrays(df)
            sw = fit.Sweep(name, np.asarray(E, float), np.asarray(i, float), wave)
            fit._prepare_pulse(sw)
        except ValueError as exc:
            errors.append(str(exc) if str(exc).startswith(name) else f"{name}: {exc}")
            continue
        sweeps.append(sw)
    return sweeps, errors


def fit_pulse(files, arrays, chem, electrode: Electrode, wave: Waveform, columns: dict,
              missing: str | None = None) -> None:  # fmt: skip
    """Steps 2–4 of a pulse fit; step 5 is fit_cv.show_cv_fit's (FLOW_CV)."""
    st.caption(PULSE_PATH)
    st.caption(PULSE_IMPORT_NOTE)
    section(st, 2, "Diagnose (optional)", "optional",
            "the ΔE_p and peak diagnostics read a CV: nothing to do for pulse data")  # fmt: skip
    if chem is None:
        section(st, 3, "What to fit", "blocked", missing or "the model is incomplete")
        return
    held_film = (
        surface.staircase_fit_refusal(chem, wave) if isinstance(chem, SurfaceModel) else None
    )
    if held_film:  # a finite film's pulse fit is held as its staircase's
        section(st, 3, "What to fit", "blocked", "a finite film's pulse fit is held")
        st.info(held_film)
        return
    sweeps, errors = pulse_sweeps(files, arrays, wave)
    for e in errors:
        stop = "" if e.endswith((".", "?", "!")) else "."  # the library's text has no stop
        st.error(f"{e}{stop} Left out of the fit.")
    if not sweeps:
        section(st, 3, "What to fit", "blocked", "no file reads as this pulse programme")
        return
    is_surface = isinstance(chem, SurfaceModel)
    options, default = pulse_options(chem, electrode)
    film = is_surface and chem.tau_film_s is not None
    # its own choice, apart from the CV fit's (session.FIT_NAMES, fit_names_key)
    pick = f"fit_names_{type(chem).__name__}{'_film' * film}_pulse"
    rs.take(pick)  # a loaded session's or fit.yaml's choice, kept to this model's options
    st.session_state[pick] = [k for k in st.session_state.get(pick, default) if k in options]
    # the waveform too: a pulse field edited after a fit makes that fit stale
    st.session_state["fit_inputs"] = st.session_state.get("fit_inputs", "") + repr(
        ([provenance.sha256(f[1]) for f in files], sorted(st.session_state[pick]), repr(wave))
    )
    section(st, 3, "What to fit", "done", f"{len(sweeps)} file{'s' * (len(sweeps) > 1)}")
    head4 = st.empty()
    c1, c2, c3 = st.columns([3, 1, 1])
    names = c1.multiselect("Parameters to fit", options, key=pick,
                           format_func=lambda k: label(k, surface_model=is_surface))  # fmt: skip
    rs.take("fit_max_iter")
    rs.take("fit_time_limit")
    max_eval = c2.number_input("Max. iterations", 10, 400, 80, key="fit_max_iter",
                               help="Each iteration simulates every file once.")  # fmt: skip
    time_limit = c3.number_input("Time limit (s)", 10, 7200, 600, step=60,
                                 key="fit_time_limit")  # fmt: skip
    check = resolution_toggle()
    limits, limits_error = search_limits(chem, names, is_surface, electrode)
    if limits_error:
        st.error(limits_error)
    cfg = FitConfig(
        chemistry=chem, electrode=electrode, waveform=wave, fit=list(names), bounds=limits,
        max_iterations=int(max_eval), numerics=current_numerics(chem),
        read=ReadSpec(potential=columns["potential"], current=columns["current"],
                      time=columns["time"], current_unit=columns["unit"],
                      pattern="*" + Path(files[0][0]).suffix),
    )  # fmt: skip
    st.session_state[rs.CONFIG_NOW] = cfg  # what Save session writes as its fit.yaml part
    st.download_button("Export config (fit.yaml)", cyc.app_yaml(cfg), "fit.yaml",
                       "application/x-yaml", disabled=not names or bool(limits_error),
                       help="This exact setup, to fit a folder of pulse files with "
                       "fit_folder.py.")  # fmt: skip
    held = fixed_values(chem, options, names, is_surface, electrode)
    if held:
        st.caption("Held fixed at the sidebar values: " + " · ".join(held))
    blocked = not names or bool(limits_error)
    st.session_state[FLOW_CV] = True  # show_cv_fit draws step 5 under this one
    if not names:
        section(head4, 4, "Fit", "blocked", "choose at least one parameter to fit")
    elif blocked:
        section(head4, 4, "Fit", "blocked", "see the error below")
    else:
        section(head4, 4, "Fit", "done",
                f"ready: {len(names)} parameter{'s' * (len(names) > 1)} to {len(sweeps)} "
                f"file{'s' * (len(sweeps) > 1)} · current read in {columns['unit']}")  # fmt: skip
    if not st.button("Fit", type="primary", disabled=blocked):
        return
    raw_of = {f[0]: f[1] for f in files}
    records = [provenance.dataset_record(sw.name, raw_of[sw.name], columns=columns,
                                         waveform=asdict(sw.wave)) for sw in sweeps]  # fmt: skip
    bar = st.progress(0.0, text="Fitting: starting…")

    def on_round(p: fit.FitProgress) -> None:
        st.session_state[FIT_RUNNING] = {"model": type(chem).__name__, "progress": p,
                                         "files": [s.name for s in sweeps],
                                         "surface": is_surface}  # fmt: skip
        bar.progress(min(p.rounds / max(p.max_rounds, 1), 1.0), text=progress_text(p))

    try:
        out = fit.fit_sweeps(sweeps, chem, electrode, list(names), max_evaluations=int(max_eval),
                             limits=limits, numerics=current_numerics(chem), progress=on_round,
                             time_limit_s=float(time_limit), resolution_check=check)  # fmt: skip
    except fit.FitStopped as exc:
        st.session_state.pop(FIT_RUNNING, None)
        st.warning(f"Fit stopped: {exc}.")
        return
    except (ValueError, RuntimeError) as exc:
        st.session_state.pop(FIT_RUNNING, None)
        bar.empty()
        st.error(str(exc))
        return
    st.session_state.pop(FIT_RUNNING, None)
    for rec, sf in zip(records, out.sweeps):
        rec["n_points_fitted"] = sf.n_points
    st.session_state["last_fit"] = (out, chem, electrode, wave, records, current_numerics(chem))
    st.session_state.pop("last_fit_each", None)
    st.session_state["last_fit_start"] = []
    st.session_state["last_fit_inputs"] = st.session_state.get("fit_inputs")
    st.session_state["last_fit_bounds"] = dict(limits)
    st.rerun()
