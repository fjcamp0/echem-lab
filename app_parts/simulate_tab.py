"""Simulate tab: cached simulations, convergence and edge notes, surface model card."""

from __future__ import annotations

import json
import math
from dataclasses import replace
from functools import partial
from types import SimpleNamespace

import numpy as np
import pandas as pd
import streamlit as st
from scipy.special import expit

from app_parts import cell_panel as cp
from app_parts import display as dsp
from app_parts import figures
from app_parts import literature_panel as lp
from app_parts.about import softpotato_notice
from app_parts.display import curve_chart
from app_parts.sidebar import (
    CAP_CDL,
    CAP_CPE,
    FMT_G,
    HELD,
    SimCapacitance,
    current_numerics,
    held,
    simulate_capacitance,
)
from echemlab import background as bgm
from echemlab import convergence, edge, engine, io, provenance, pulse_peaks, surface
from echemlab import noise as nz
from echemlab.params import Chemistry, Electrode, Numerics, Waveform
from echemlab.surface import SurfaceModel

# How far past E⁰′ a sweep or step must reach for a diffusion closed form to be exact: 8RT/nF
# (~0.2/n V at 25 °C), where the Nernstian surface ratio is past 1:3000. It gates the
# agree/check chip, never the number itself.
CLEARANCE_RT_F = 8.0
T_SOLUTION_K = 298.15  # the solution models run at 25 °C (engine.py)


# Behind R_u with C_dl = 0 (Simulate adds no C_dl) the native core solves E_eff as the
# Kirchhoff root at every step, which a model may take long over (a sweep far past a fast
# couple's E⁰ fails or crawls): no such run starts on its own, only on the button, for the
# inputs it was pressed for. With the exact C = 0 row as the default, every fixture loads in
# ≤ 2.5 s except SWV behind R_u (7.7 s at 100 Ω, 11.0 s at 1 kΩ) and the film-dissolution
# series at 1 kΩ (5.3 s, the row falling back to the root), against a 5 s budget.
# With Simulate's C_dl (or a CPE at α = 1) the row is differential, not the root, and the
# run starts on its own (0.25 s against the root's 0.38 s, default E at 100 Ω and 1 kΩ).
SIM_ASKED = "sim_asked"  # {tab: signature of the inputs the button was pressed for}
ON_REQUEST_NOTE = (
    "Behind R_u with C_dl = 0 the native solver finds E_eff exactly from R_u at every "
    "step, which can take long: this model is simulated on request, not on load."
)


def kirchhoff_root_run(model, numerics: Numerics, cell=None, cap=None) -> bool:
    """True when the run is the native core behind R_u at C_dl = 0: a solution model
    on the native engine, or a mixed model (always native), with R_u > 0; or behind an R_u
    law or with R_p behind R_u (`cell`), on the native core (the only engine). Not with
    Simulate's ideal capacitor (`cap`: a C_dl, or a CPE at α = 1), which makes the row
    differential; a CPE (α < 1) still is."""
    if not cp.behind(model, cell) or (cap is not None and cap.ideal):
        return False
    return numerics.engine == "native" or cell is not None


def run_on_request(tab: str, model, electrode: Electrode, wave: Waveform,
                   numerics: Numerics, cell=None, cap=None) -> bool:  # fmt: skip
    """Whether `tab` may simulate. A Kirchhoff-root run (kirchhoff_root_run)
    waits for its button and runs for the inputs it was pressed for; any change of model,
    electrode, technique or numerics asks again (and of the cell's law, R_p or Simulate's
    capacitance `cap`). Every other model runs at once."""
    if not kirchhoff_root_run(model, numerics, cell, cap):
        return True
    asked = st.session_state.setdefault(SIM_ASKED, {})
    # the cell and capacitance only when given: a run without them keeps the signature it
    # always had
    signature = repr((model, electrode, wave, numerics, *([cell, cap] if cell or cap else [])))
    if asked.get(tab) == signature:
        return True
    box = st.empty()  # the note and its button go once pressed
    with box.container():
        st.info(ON_REQUEST_NOTE)
        pressed = st.button("Simulate", key=f"sim_request_{tab}", type="primary")
    if pressed:
        box.empty()
        asked[tab] = signature
    return pressed


def accuracy_note(model, numerics: Numerics) -> None:
    """The native engine's interim accuracy warning (engine.native_accuracy_warning) for a
    Simulate run, which adds no C_dl; shown before the run, so it stands beside the button
    of an on-request run too. Nothing outside the region."""
    text = engine.native_accuracy_warning(model, numerics, Cdl_F=0.0)
    if text:
        st.warning(text)


# Simulate's capacitance: the sidebar's Electrode group draws it (capacitance_form),
# the tabs read it here. A C_dl is the CPE at α = 1 (SimCapacitance), so both run one path.
CAP_COLUMNS = {CAP_CDL: "cdl_A", CAP_CPE: "cpe_A"}  # the curve's column of its current
BEHIND_CAPTIONS = {
    CAP_CDL: "Behind R_u the C_dl current also drops across R_u: the native core charges "
    "the capacitor on the cell's Kirchhoff row, inside current_A.",
    CAP_CPE: "Behind R_u the CPE current also drops across R_u: it is simulated as its "
    "R–C ladder from rest on the cell's Kirchhoff row (the native core), inside current_A, "
    "and runs slower than a C_dl.",
}


def capacitance_now(wave: Waveform, behind: bool) -> SimCapacitance | None:
    """Simulate's capacitance (sidebar.simulate_capacitance: None without one or for a
    technique without a ramp). `behind` (an R_u or an R_u law): a caption says how it runs
    there, in the library with the cell's Kirchhoff row, not added afterwards."""
    cap = simulate_capacitance(wave)
    if cap is not None and behind:
        # a CPE at α = 1 is the capacitor C_dl = Q in the library (engine.run): its caption
        st.caption(BEHIND_CAPTIONS[CAP_CDL if cap.ideal else cap.kind])
    return cap


def library_cpe(cap: SimCapacitance | None, lib: bool) -> tuple[float, float] | None:
    """The `cpe` the library runs: the capacitance's (Q, α) when it goes to the library
    (cell_panel.in_library), None when the app adds it afterwards (add_cpe) or without one."""
    return cap.pair if lib and cap is not None else None


def add_cpe(df: pd.DataFrame, wave: Waveform, cap: SimCapacitance | None) -> pd.DataFrame:
    """df with the capacitive current Q·ψ_α (C_dl·dE/dt from rest for a C_dl) added to
    current_A, the Faradaic and capacitive parts kept beside it (faradaic_A, and cdl_A or
    cpe_A); df unchanged when cap is None."""
    if cap is None:
        return df
    q, alpha = cap.pair
    i_cap = bgm.cpe_current(wave, df["time_s"].to_numpy(float), q, alpha)
    out = df.copy()
    out["faradaic_A"] = df["current_A"]
    out[CAP_COLUMNS[cap.kind]] = i_cap
    out["current_A"] = df["current_A"] + i_cap
    return out


def cpe_record(cap: SimCapacitance | None, library: bool = False) -> dict:
    """The manifest's record of Simulate's capacitance ({} without one); `library`: run by
    the library with the cell (cell_panel.in_library: through R_u, or beside R_p), so no
    separate faradaic and capacitive columns. A CPE's record keeps its established form (a
    noise seed derived from it changes only with that form); a C_dl's names C_dl in µF. Built by
    provenance.capacitance_record, which echemlab.api's manifests use too."""
    if cap is None:
        return {}
    q, alpha = cap.pair
    kind = "cdl" if cap.kind == CAP_CDL else "cpe"
    return {
        "capacitance": provenance.capacitance_record(kind, q, alpha, "cell" if library else "app")
    }


# Simulate's optional noise (noise.add_noise): on, scale, level, seed, drift, ADC step,
# and whether the seed is derived per curve. Held like the CPE's, so a session saves and
# restores them.
SIM_NOISE_ON, SIM_NOISE_SCALE, SIM_NOISE_LEVEL = (
    "sim_noise_on",
    "sim_noise_scale",
    "sim_noise_level",
)
SIM_NOISE_SEED, SIM_NOISE_DRIFT, SIM_NOISE_QUANTUM = (
    "sim_noise_seed", "sim_noise_drift", "sim_noise_quantum",
)  # fmt: skip
# On: each curve draws from noise.curve_seed(seed, its parameters). A session saved before
# this key existed restores it off (session._restore), so its curves keep the noise they had.
SIM_NOISE_PER_CURVE = "sim_noise_per_curve"
SIM_NOISE_KEYS = (SIM_NOISE_ON, SIM_NOISE_SCALE, SIM_NOISE_LEVEL, SIM_NOISE_SEED,
                  SIM_NOISE_DRIFT, SIM_NOISE_QUANTUM, SIM_NOISE_PER_CURVE)  # fmt: skip
# The two scales as the radio shows them, and the factor from the field's unit to
# NoiseSpec's (a fraction of max |i|, or A).
NOISE_RELATIVE, NOISE_ABSOLUTE = "% of max |i|", "nA"
NOISE_SCALES = {NOISE_RELATIVE: ("relative", 1e-2), NOISE_ABSOLUTE: ("absolute", 1e-9)}
# 1 % is the demo series' level, a fair potentiostat at µA currents; a starting value only.
SIM_NOISE_LEVEL_START = 1.0


def curve_parameters(model, electrode: Electrode, wave: Waveform, cap, cell=None) -> dict:
    """What defines one simulated curve, as the manifest records it: model, electrode,
    waveform (technique, window, scan rate, cycles…), the CPE current and the cell's R_u
    law and R_p (none: the record of a run without a cell, so its seed is unchanged)."""
    return (provenance.parameters(model, electrode, wave)
            | cpe_record(cap, cp.in_library(model, cell)) | cp.record(cell))  # fmt: skip


def noise_controls(parameters: dict) -> nz.NoiseSpec | None:
    """Simulate's optional noise (noise.NoiseSpec), or None when off. `parameters`
    (curve_parameters) give the curve's own seed when the seed is derived per curve."""
    was_on = bool(st.session_state.get(HELD, {}).get(SIM_NOISE_ON, False))
    with st.expander("Noise (optional)", expanded=was_on):
        on = held(
            st.checkbox, "Add noise to the simulated current", SIM_NOISE_ON, False,
            help="White Gaussian noise added to the output only (noise.add_noise): the "
            "engine never sees it. Fixed seed: the same inputs give the same noisy curve. "
            "The sanity checks below read the noise-free current.",
        )  # fmt: skip
        c1, c2 = st.columns(2)
        scale = held(c1.radio, "Level as", SIM_NOISE_SCALE, NOISE_RELATIVE,
                     options=tuple(NOISE_SCALES), horizontal=True, disabled=not on,
                     help="% of the largest |current| before noise (i_p for most CVs), or "
                     "an absolute σ in nA (an instrument's noise floor).")  # fmt: skip
        unit = "%" if scale == NOISE_RELATIVE else "nA"
        level = held(c2.number_input, f"σ ({unit})", SIM_NOISE_LEVEL, SIM_NOISE_LEVEL_START,
                     min_value=0.0, format=FMT_G, disabled=not on)  # fmt: skip
        c3, c4, c5 = st.columns(3)
        seed = held(c3.number_input, "Seed", SIM_NOISE_SEED, 0, min_value=0, step=1,
                    disabled=not on,
                    help="With 'Seed per curve' on, each curve draws from its own seed, "
                    "derived from this one and the curve's parameters (scan rate, window, "
                    "cycles, model…): one seed serves a whole series and its files get "
                    "uncorrelated noise. The CSV header and the manifest record the curve "
                    "seed, so each file reproduces on its own.")  # fmt: skip
        drift = held(c4.number_input, f"1/f drift, RMS ({unit})", SIM_NOISE_DRIFT, 0.0,
                     min_value=0.0, format=FMT_G, disabled=not on,
                     help="Slow drift with a 1/f spectrum over the samples, on the same "
                     "scale as σ; 0 = none.")  # fmt: skip
        quantum = held(c5.number_input, "ADC step (nA)", SIM_NOISE_QUANTUM, 0.0,
                       min_value=0.0, format=FMT_G, disabled=not on,
                       help="The potentiostat's current resolution, one least significant "
                       "bit in this current range: the noisy current is rounded to it. "
                       "0 = not quantised.")  # fmt: skip
        per_curve = held(st.checkbox, "Seed per curve", SIM_NOISE_PER_CURVE, True,
                         disabled=not on,
                         help="On: the noise is drawn from a seed derived from the seed above "
                         "and this curve's parameters, so two curves that differ in anything "
                         "(a scan rate, say) carry independent noise. Off: every curve of the "
                         "same length draws the same noise from the seed itself (the rule "
                         "of sessions saved before this option existed); a joint fit of "
                         "such a series sees correlated errors and its ±1σ comes out too "
                         "narrow.")  # fmt: skip
        if not on:
            return None
        kind, factor = NOISE_SCALES[scale]
        return nz.NoiseSpec(
            level=float(level) * factor,
            scale=kind,
            seed=int(seed),
            drift=float(drift) * factor,
            quantum_A=float(quantum) * 1e-9,
            curve_seed=nz.curve_seed(int(seed), parameters) if per_curve else None,
        )


def add_sim_noise(df: pd.DataFrame, spec: nz.NoiseSpec | None) -> pd.DataFrame:
    """df with noise added to current_A, the noise-free current kept as noiseless_A; df
    unchanged when spec is None."""
    if spec is None:
        return df
    out = df.copy()
    out["noiseless_A"] = df["current_A"]
    out["current_A"] = nz.add_noise(df["current_A"].to_numpy(float), spec)
    return out


def noise_record(spec: nz.NoiseSpec | None, df: pd.DataFrame) -> dict:
    """The manifest's record of Simulate's noise ({} without any)."""
    if spec is None:
        return {}
    return {"noise": nz.record(spec, df["noiseless_A"].to_numpy(float))}


def curve_csv(df: pd.DataFrame, spec: nz.NoiseSpec | None) -> bytes:
    """The curve as CSV; with noise, one '#' line on top says kind, level and seed(s)."""
    data = io.to_csv_bytes(df)
    if spec is None:
        return data
    line = nz.header_line(spec, df["noiseless_A"].to_numpy(float))
    return (line + "\n").encode("utf-8") + data


def _clears(chem_E0: float, n: int, T_K: float, before: float, after: float) -> bool:
    """True when `before` and `after` lie on opposite sides of E⁰′, each 8RT/nF away."""
    margin = CLEARANCE_RT_F * surface.GAS_CONSTANT * T_K / (n * surface.FARADAY)
    return (before - chem_E0) * (after - chem_E0) < 0 and min(
        abs(before - chem_E0), abs(after - chem_E0)
    ) >= margin


def surface_window_clears(model: SurfaceModel, wave: Waveform) -> bool:
    """Whether the sweep clears the layer's wave by 8RT/nF on both sides: the condition the
    reversible-peak closed form adds to those surface_references already checks."""
    c = model.couples[0]
    # A reversible square peaks at its apparent E_r, not at the couple's E⁰′ (E⁰′ = 0 with
    # pKa 0/16 at pH 0 puts the peak near 0.93 V).
    centre = surface.square_apparent_E0(model) if model.square is not None else c.E0
    return _clears(centre, c.n, model.T_K, wave.E_start, wave.E_vertex)


def solution_check_applies(chem, electrode: Electrode, wave: Waveform) -> bool:
    """Whether Randles–Ševčík or Cottrell is exact for this run, so a chip may judge it:
    planar Nernstian E, one species in the bulk, no R_u, and a window (or a rest and a step)
    clearing E½ by 8RT/nF on both sides, in the direction the bulk species reacts."""
    if not (
        isinstance(chem, Chemistry)
        and chem.mechanism == "E"
        and chem.kinetics == "nernst"
        and chem.Ru_ohm == 0
        and electrode.geometry == "planar"
        and min(chem.c_ox_mM, chem.c_red_mM) == 0
    ):
        return False
    # Around E½, not E⁰′: with unequal D the wave sits at E⁰′ + (RT/2nF)·ln(D_Red/D_Ox), and a
    # step 8RT/nF past E½ reaches 1/(1 + e⁻⁸) of the Cottrell plateau.
    f = surface.FARADAY / (surface.GAS_CONSTANT * T_SOLUTION_K)
    e_half = chem.E0 + math.log(chem.D_red_cm2_s / chem.D_ox_cm2_s) / (2 * chem.n * f)
    after = wave.E_step if wave.technique == "CA" else wave.E_vertex
    if not _clears(e_half, chem.n, T_SOLUTION_K, wave.E_start, after):
        return False
    # Ox in the bulk is reduced: it must start above E½ and go below (Red the other way).
    return (wave.E_start > e_half) != chem.starts_reduced


def ran_engine(sim) -> str | None:
    """The engine that computed a run (engine.run's metadata["engine_choice"]["ran"]), or
    None where the run does not say (a surface or mixed model): for its manifest's cite."""
    return (sim.metadata.get("engine_choice") or {}).get("ran")


@st.cache_data(show_spinner="Simulating…", max_entries=32)
def simulate(
    model,
    electrode: Electrode,
    wave: Waveform,
    numerics: Numerics = Numerics(),
    cpe: tuple[float, float] | None = None,
    cell=None,
) -> engine.SimResult:
    """Cached wrapper: same inputs, same curve, no rerun on every widget touch. `cpe`
    behind R_u and `cell` (an R_u law, R_p) go to the library."""
    return engine.run(model, electrode, wave, numerics=numerics, cpe=cpe,
                      **cp.sim_kwargs(cell))  # fmt: skip


def convergence_panel(chem, electrode: Electrode, wave: Waveform, numerics: Numerics,
                      cpe: tuple[float, float] | None = None, cell=None,
                      run=None) -> dict | None:  # fmt: skip
    """Button that reruns at rtol ÷ 100 and a mesh twice as fine, and says what moved; with
    the run's library CPE and cell (the same circuit as the curve shown).

    `run(numerics)` makes the run checked (a pulse view's or the mixed tab's); None is
    Simulate's own cached solution run. A mixed model's check is partial
    (convergence.coverage): the caption and the block's `scope` say so. Returns the
    manifest block of the check (convergence.record) when one was run for these same
    inputs, else None (the manifest then says it was not run): a check of other
    inputs says nothing about this run.
    """
    inputs = repr((chem, electrode, wave, numerics, *([cpe, cell] if cpe or cell else [])))
    scope = convergence.coverage(chem)[1]
    # None: Simulate's own cached run, the curve shown; run(numerics) as check() calls it
    run = run or partial(simulate, chem, electrode, wave, cpe=cpe, cell=cell)
    with st.expander("Check convergence"):
        st.caption(
            "Reruns this simulation at rtol ÷ 100 (1e-10 at most: tighter is round-off) and "
            "a mesh twice as fine, and reports how much the curve"
            + ("" if wave.is_pulse else " and its peaks")
            + f" move. Converged: below {convergence.TOL_POTENTIAL_V * 1e3:g} mV and "
            + f"{convergence.TOL_RELATIVE:.1%}."
            + (f" Scope: {scope}." if scope else "")
        )
        if st.button("Check convergence", key="convergence_run"):
            try:
                table = convergence.check(run, numerics, wave, "nicholson")
            except (ValueError, RuntimeError) as exc:
                st.error(str(exc))
                return None
            # the block is built now, so its date is the check's, not the export's
            key = convergence.fingerprint(chem, electrode, wave, numerics)
            st.session_state["convergence"] = (inputs, table,
                                               convergence.record(table, numerics, scope,
                                                                  inputs=key))  # fmt: skip
        stored = st.session_state.get("convergence")
        if stored is None or stored[0] != inputs:  # a check of other inputs says nothing here
            return None
        table = stored[1]
        if convergence.converged(table):
            st.success("Converged: a finer run changes nothing you would report.")
        else:
            st.warning(
                "Not converged at this preset: pick a stricter one under Numerics in the "
                "sidebar and check again."
            )
        st.dataframe(table, hide_index=True, width="stretch")
        st.caption(
            "A resolution check, not an accuracy check: it says whether a finer run moves "
            "the result, not whether the result is right. The manifest exported below "
            "records it."
        )
        return stored[2]


def edge_note(model, electrode: Electrode, waves: list[Waveform]) -> None:
    """How much current a real disc's rim adds over the 1D planar model (edge.py).

    With several waves (a fit over files), the one with the largest excess is reported.
    Warns above edge.WARN_EXCESS; otherwise a caption, so the number is always in sight.
    """
    estimates = [e for w in waves if (e := edge.estimate(model, electrode, w)) is not None]
    if not estimates:
        return
    est = max(estimates, key=lambda e: e.excess)
    text = (
        f"Edge effect: a real disc of radius {electrode.disc_radius_mm:g} mm gives "
        f"{est.excess:.1%} more current than this planar 1D model ({est.parameter}; "
        f"{est.source})."
    )
    if not est.exact_model:
        text += " Computed for a reversible E wave with equal D: read it as the scale."
    if est.warn:
        st.warning(text + " Currents, and D or k⁰ read from them, carry this bias; it "
                   "shrinks with a larger radius or a shorter time scale (faster sweep, "
                   "shorter step).")  # fmt: skip
    else:
        st.caption(text)


# ------------------------------------------------------------------ pulse techniques
# Plot-only: DPV against base + ΔE_pulse/2 (stored and fitted on the base)
PULSE_MIDPOINT = "pulse_dpv_midpoint"
PULSE_LABELS_PLOT = {"current_A": "Δi", "i_forward_A": "i_f", "i_reverse_A": "i_r"}
PULSE_NO_CHECK = (
    "No closed-form check here for a pulse technique: the test suite checks the core "
    "against Bard, Faulkner & White ch. 8 (NPV, DPV, SWV Table 8.5.1) and the "
    "integral-equation oracle."
)


def pulse_peak_frame(df: pd.DataFrame, wave: Waveform) -> pd.DataFrame | None:
    """The peak table of a DPV or SWV as plotted (pulse_peaks.measure_wave on the
    datum against the CSV's x, noise included): one row per sweep; None for NPV."""
    if wave.technique not in pulse_peaks.TECHNIQUES:
        return None
    rows = pulse_peaks.measure_wave(df["potential_V"].to_numpy(), df["current_A"].to_numpy(),
                                    wave)  # fmt: skip
    return pd.DataFrame({
        "sweep": [r["sweep"] for r in rows],
        "E_p (V)": [r.get("Ep_V", math.nan) for r in rows],
        "i_p (A)": [r.get("ip_A", math.nan) for r in rows],
        "W½ (mV)": [1e3 * r.get("W_half_V", math.nan) for r in rows],
        "status": [r["status"] + (f"; {r['warning']}" if r.get("warning") else "") for r in rows],
    })  # fmt: skip


def pulse_peak_panel(df: pd.DataFrame, wave: Waveform) -> None:
    """The peak table under the pulse plot's sanity check, with the reversible closed forms
    at n = 1 (pulse_peaks.reference) to compare W½ and E_p − E_1/2 against."""
    try:
        table = pulse_peak_frame(df, wave)
    except ValueError as exc:
        st.caption(f"No peak table: {exc}")
        return
    if table is None:
        return
    st.subheader("Peak")
    st.dataframe(table, hide_index=True)
    axis = "base potential" if wave.technique == "DPV" else "tread potential"
    try:
        ref = pulse_peaks.reference(wave)
        refs = (f" A reversible couple at n = 1 gives W½ = {ref['W_half_V'] * 1e3:.1f} mV "
                f"and E_p − E₁/₂ = {ref['Ep_minus_E_half_V'] * 1e3:+.1f} mV "
                f"({ref['source']}); for n electrons: pulse_peaks.reference(wave, n).")  # fmt: skip
    except ValueError as exc:  # a step too fine for the SWV reference
        refs = f" No reversible reference: {exc}."
    st.caption(
        f"Baseline: a line between two windows, 2–15 % of the scan from each end; E_p on "
        f"the {axis} (the CSV's axis, even when the plot shows base + ΔE_pulse/2); i_p "
        f"with the IUPAC sign.{refs} See manual §3 (Pulse peaks)."
    )


def pulse_run_wave(wave: Waveform) -> Waveform:
    """The wave a pulse is simulated with for the plot: an SWV with its residual stacked,
    so one run gives i_f and i_r (Δi = i_f − i_r is the same physics, rearranged)."""
    if wave.technique != "SWV" or wave.pulse.residual == "stacked":
        return wave
    return replace(wave, pulse=replace(wave.pulse, residual="stacked"))


def pulse_frame(sim, wave: Waveform) -> pd.DataFrame:
    """One row per datum of a run of pulse_run_wave(wave): time (s, when the datum is
    complete), x (V: NPV pulse, DPV base, SWV tread), the datum (A, IUPAC) and, for SWV,
    i_f and i_r. A stacked run alternates i_f, i_r in time order (pulse.arrange): the
    forward half-cycle of a tread always comes before its reverse."""
    t, E, i = (np.asarray(v, float) for v in (sim.time, sim.potential, sim.current))
    if wave.technique != "SWV":
        return pd.DataFrame({"time_s": t, "potential_V": E, "current_A": i})
    f, r = i[0::2], i[1::2]
    return pd.DataFrame({"time_s": t[1::2], "potential_V": E[0::2], "current_A": f - r,
                         "i_forward_A": f, "i_reverse_A": r})  # fmt: skip


def pulse_plot_frame(df: pd.DataFrame, wave: Waveform, midpoint: bool) -> pd.DataFrame:
    """The curves as plotted: long format (one `curve` per datum kind), DPV's x moved to
    base + ΔE_pulse/2 when asked (display only; the CSV keeps the base)."""
    shown = df.copy()
    if midpoint and wave.technique == "DPV":
        shown["potential_V"] = shown["potential_V"] + 0.5 * float(wave.pulse.pulse_V)
    cols = [c for c in PULSE_LABELS_PLOT if c in shown]
    long = shown[["potential_V", *cols]].melt(id_vars=["potential_V"], var_name="curve",
                                              value_name="I_A")  # fmt: skip
    long["curve"] = long["curve"].map(PULSE_LABELS_PLOT)
    return long


def show_pulse(model, electrode: Electrode, wave: Waveform, run, numerics=None,
               noise: nz.NoiseSpec | None = None, cell=None, check_run=None) -> None:  # fmt: skip
    """Simulate tab of a pulse technique, any model kind: `run(wave)` simulates; plot of
    the datum (SWV: Δi with i_f and i_r; noise on the datum only), notes, CSV, manifest and
    figure. `cell` (the R_u law and R_p `run` passes on) is recorded in the manifest.
    `check_run(numerics)`, the plotted run at other numerics, offers Check convergence
    (solution and mixed models; a surface model has none, its manifest says why)."""
    try:
        wave.validate()
        sim = run(pulse_run_wave(wave))
    except (ValueError, RuntimeError) as exc:
        st.error(str(exc))
        return
    df = add_sim_noise(pulse_frame(sim, wave), noise)
    midpoint = wave.technique == "DPV" and held(
        st.checkbox, "Plot DPV against base + ΔE_pulse/2", PULSE_MIDPOINT, False,
        help="Display only (some software plots so): the data, the CSV and a fit keep the "
        "base potential (Bard's axis).",
    )  # fmt: skip
    left, right = st.columns([3, 2])
    long = pulse_plot_frame(df, wave, midpoint)
    color = "curve" if wave.technique == "SWV" else None
    left.altair_chart(curve_chart(long, "potential_V", "I_A", color=color),
                      width="stretch")  # fmt: skip
    left.caption(sim.metadata.get("solution_current", "")
                 + (" Plotted against base + ΔE_pulse/2." if midpoint else ""))  # fmt: skip
    if "phase_constant_legs" in sim.metadata:  # not validated on constant legs
        left.warning(sim.metadata["phase_constant_legs"])
    with right:
        st.subheader("Sanity check")
        st.caption(PULSE_NO_CHECK)
        st.caption(
            "IUPAC sign: a reduction reads a negative δi or Δi peak (Bard plots it up). To "
            "plot cathodic up, set the current sign to cathodic positive in Display; the "
            "CSV and fits keep the IUPAC sign."
        )
        pulse_peak_panel(df, wave)
    checked = None
    if check_run is not None and numerics is not None:  # the whole curve only

        def datum_run(n):
            # the datum plotted and exported (SWV: Δi = i_f − i_r, not the stacked run), on its
            # own times
            f = pulse_frame(check_run(n), wave)
            return SimpleNamespace(time=f["time_s"].to_numpy(), current=f["current_A"].to_numpy(),
                                   potential=f["potential_V"].to_numpy())  # fmt: skip

        checked = convergence_panel(model, electrode, wave, numerics, None, cell, datum_run)
    man = provenance.manifest(
        model, electrode, wave, kind="simulation",
        **({"numerics": numerics} if numerics is not None else {}),
        display=dsp.display_record(model=model, current=dsp.si_scale(df["current_A"])[0]),
        ran=ran_engine(sim), check=checked,
    )  # fmt: skip
    man |= cp.record(cell) | noise_record(noise, df)  # the law and R_p too
    man |= lp.record(model)  # the literature case these inputs were loaded from
    for key in ("ohmic_drop", "solution_current", "phase_constant_legs"):
        if key in sim.metadata:
            man[key] = sim.metadata[key]
    c1, c2, c3 = st.columns(3)
    c1.download_button("Curve (CSV)", curve_csv(df, noise), "simulation.csv", "text/csv")
    c2.download_button("Manifest (JSON)", json.dumps(man, indent=2, ensure_ascii=False),
                       "simulation_manifest.json", "application/json")  # fmt: skip
    figures.download(c3, "Figure", figures.simulate_figure, (df, "potential_V", dsp.settings()),
                     "simulation", {**man["display"], "data": "simulation.csv"}
                     | noise_record(noise, df), key="fig_simulate")  # fmt: skip
    softpotato_notice(provenance.cites_softpotato(man), "pulse")


def tab_simulate(chem, electrode: Electrode, wave: Waveform) -> None:
    """Run the simulation, plot it, check it against closed-form limits, export."""
    numerics = current_numerics(chem)
    cell = cp.current()
    behind = cp.behind(chem, cell)
    lib = cp.in_library(chem, cell)  # the capacitance goes to the library (not added after)
    cap = capacitance_now(wave, behind)
    noise = noise_controls(curve_parameters(chem, electrode, wave, cap, cell))
    if cp.error():  # the sidebar's cell group says why
        st.error(f"Nothing simulated: the cell resistance is refused ({cp.error()}).")
        return
    accuracy_note(chem, numerics)
    if not run_on_request("solution", chem, electrode, wave, numerics, cell, cap):
        return
    if wave.is_pulse:  # its own view (no CPE, profiles or ramp checks)
        # the cell's law and R_p reach the pulse run too
        run = pulse_run_wave(wave)
        show_pulse(chem, electrode, wave,
                   lambda w: simulate(chem, electrode, w, numerics, None, cell),
                   numerics, noise, cell,
                   lambda n: simulate(chem, electrode, run, n, None, cell))  # fmt: skip
        return
    try:
        sim = simulate(chem, electrode, wave, numerics, library_cpe(cap, lib), cell)
    except (ValueError, RuntimeError) as exc:
        st.error(str(exc))
        return
    # with the cell the CPE is in the library's current; otherwise it is added here (and
    # faradaic_A is then the Faradaic current alone: no R_p leak in it)
    df = add_sim_noise(add_cpe(sim.to_frame(), wave, None if lib else cap), noise)
    x = "time_s" if wave.technique == "CA" else "potential_V"
    left, right = st.columns([3, 2])
    if sim.charge is not None:  # chronocoulometry: q(t) − q(0⁻) against t
        df["charge_C"] = sim.charge
        left.line_chart(df, x="time_s", y="charge_C", x_label="t (s)", y_label="q (C)")
        left.caption(sim.metadata.get("observation", ""))
    else:
        left.altair_chart(curve_chart(df, x, "current_A"), width="stretch")
    if not wave.is_ramp and wave.technique != "CA":  # a staircase: one datum per step
        left.caption(sim.metadata.get("solution_current", ""))
    applies = solution_check_applies(chem, electrode, wave)

    with right:
        st.subheader("Sanity check")
        ohmic = chem.Ru_ohm > 0  # iR lowers and shifts the wave: no closed form here
        refs = (
            engine.reference_values(chem, electrode, wave)
            if isinstance(chem, Chemistry) and not ohmic and cell is None
            else {}
        )
        if cell is not None:  # a law or R_p: the current is not the closed forms'
            st.caption("Cell: an R_u law or R_p; no closed-form check. "
                       + sim.metadata.get("engine_note", ""))  # fmt: skip
        elif ohmic:
            note = "in the native solver's boundary condition (one run, no iteration)"
            st.caption(f"Ohmic drop, R_u = {chem.Ru_ohm:.4g} Ω: {note}.")
        if not refs:
            st.caption("No closed-form limit for this geometry and technique.")
        for name, val in refs.items():
            if wave.technique == "CA":
                simulated = abs(np.interp(wave.duration_s / 2, sim.time, sim.current))
            else:  # the forward peak of the first sweep, from the species in the bulk
                sweep_end = abs(wave.E_vertex - wave.E_start) / wave.scan_rate_V_s
                first = sim.time <= sweep_end * (1 + 1e-12)
                simulated = float(np.max(np.abs(sim.current[first])))
            # A CV's maximum can sit above the steady state: no chip, the distance only.
            dsp.check_metric(st, name, val, simulated,
                             applies=applies and not name.startswith("Steady"))  # fmt: skip
        st.caption(
            "Exact only for a reversible E mechanism; kinetics and chemical steps "
            "move the simulation away from it by design. The agree/check mark appears only "
            "where the closed form is exact for these inputs (planar Nernstian E, the window "
            "clearing E½ by 8RT/nF); elsewhere the deviation is shown without a mark, because "
            "there it is expected and is not a fault."
        )
        edge_note(chem, electrode, [wave])
        screen = sim.metadata.get("lumping_screen")
        if screen:  # fast steps lumped as equilibria (lumping.py), or as rows
            rows = sim.metadata.get("equilibrium_rows")
            if rows:
                st.caption(
                    "Equilibria held as algebraic rows: "
                    + ", ".join(rows["steps"])
                    + " (every form its own state)."
                )
            else:
                st.caption("Lumped equilibria: " + "; ".join(sim.metadata["lumped"]) + ".")
            if "warning" in screen:
                st.warning(screen["warning"])

        st.subheader("Concentration profile")
        k = st.slider("Time index", 0, len(sim.time) - 1, len(sim.time) // 2)
        prof = pd.DataFrame({"x_um": sim.x * 1e6} | {s: c[k] for s, c in sim.profiles.items()})
        prof = prof.melt("x_um", var_name="species", value_name="c_mM")
        st.altair_chart(dsp.profile_chart(prof, height=220), width="stretch")
        st.caption(f"t = {sim.time[k]:.4g} s, E = {sim.potential[k]:.4g} V")

    checked = convergence_panel(chem, electrode, wave, numerics, library_cpe(cap, lib), cell)
    man = provenance.manifest(
        chem, electrode, wave, kind="simulation", numerics=numerics,
        display=dsp.display_record(model=chem, current=dsp.si_scale(df["current_A"])[0]),
        ran=ran_engine(sim), check=checked,
    )  # fmt: skip
    man |= cpe_record(cap, lib) | cp.record(cell) | noise_record(noise, df)
    man |= lp.record(chem)  # the literature case these inputs were loaded from
    if "ohmic_drop" in sim.metadata:  # the negligible-R_u approximation travels with it
        man["ohmic_drop"] = sim.metadata["ohmic_drop"]
    # the lumping and its screen travel with it, and which current the run returns;
    # engine_note: the native core ran whatever `numerics.engine` says (a law, R_p, a CPE)
    # equilibrium_rows: the fast steps held as algebraic rows
    for key in ("lumped", "lumping_screen", "equilibrium_rows", "solution_current",
                "observation", "engine_note"):  # fmt: skip
        if key in sim.metadata:
            man[key] = sim.metadata[key]
    c1, c2, c3 = st.columns(3)
    c1.download_button("Curve (CSV)", curve_csv(df, noise), "simulation.csv", "text/csv")
    c2.download_button(
        "Manifest (JSON)",
        json.dumps(man, indent=2, ensure_ascii=False),
        "simulation_manifest.json",
        "application/json",
    )
    figures.download(
        c3,
        "Figure",
        figures.simulate_figure,
        (df, x, dsp.settings()),
        "simulation",
        {**man["display"], "data": "simulation.csv"} | noise_record(noise, df),
        key="fig_simulate",
    )
    # Soft Potato's notice under this result only if Soft Potato computed it
    softpotato_notice(provenance.cites_softpotato(man), "simulate")


@st.cache_data(show_spinner="Simulating…", max_entries=32)
def simulate_surface(model: SurfaceModel, electrode: Electrode, wave: Waveform,
                     cpe: tuple[float, float] | None = None, cell=None):  # fmt: skip
    """Cached surface simulation, on the same active area the fit uses; `cpe` behind R_u
    and `cell` (an R_u law, R_p) go to the library."""
    return surface.simulate(model, engine.electrode_area_m2(electrode), wave, cpe=cpe,
                            **cp.sim_kwargs(cell))  # fmt: skip


def surface_references(
    model: SurfaceModel, electrode: Electrode, wave: Waveform
) -> dict[str, float]:
    """Closed-form checks that apply to this surface model, in A or C.

    Peak: reversible Langmuir layer of one couple, i_p = n²F²vAΓ/4RT (Laviron, J.
    Electroanal. Chem. 52 (1974) 395–402, eqs. 13 and 15 at G = 0, Ψ_p = 1/4; Brown and
    Anson, Anal. Chem. 49 (1977) 1589–1595, eq. 3). Charge:
    Q = Σ n_j·F·A·Γ_T when the whole layer converts in the sweep, which needs the window
    to span every E0′ by a few RT/F and the kinetics (or the film's transport) to be fast
    enough at that scan rate; not exact for every regime.
    """
    area = engine.electrode_area_m2(electrode)
    gamma = model.Gamma_mol_cm2 * surface.MOL_CM2_TO_MOL_M2
    refs = {}
    c = model.couples[0]
    ohmic = model.Ru_ohm > 0  # iR lowers and shifts the peak: no closed form here
    if model.square is not None and model.reversible and not ohmic:
        refs["Peak potential, E_r of Laviron 1980 eq. 41 (V)"] = surface.square_apparent_E0(model)
    if (
        not ohmic
        and len(model.couples) == 1
        and model.reversible
        and c.reversible
        and model.tau_film_s is None
        and not model.has_interactions
        and model.sigma_E0_V == 0
    ):
        f = surface.FARADAY / (surface.GAS_CONSTANT * model.T_K)
        refs["Peak current, n²F²vAΓ/4RT (A)"] = (
            c.n**2 * surface.FARADAY * f * wave.scan_rate_V_s * area * gamma / 4
        )
    n_total = sum(cc.n for cc in model.couples)
    refs["Complete conversion, ΣnFAΓ (C)"] = n_total * surface.FARADAY * area * gamma
    return refs


def square_kinetics_note(model: SurfaceModel) -> None:
    """Laviron 1980 closed forms for a kinetic square, shown as context, not as a check."""
    text = (
        f"Square scheme at pH {model.square.pH:g}: E_r = "
        f"{surface.square_apparent_E0(model):.3f} V (eq. 41)"
    )
    if model.couples[0].alpha == 0.5 and model.square.alpha == 0.5:
        text += (
            f", k_s,app = {surface.square_apparent_ks(model):.3g} s⁻¹ (eq. 42a). Both hold "
            "only while the protonations stay at equilibrium (k_H·10^-pH and k_H·10^-pKa "
            "fast against v·F/RT); the simulation does not assume it."
        )
    else:
        text += "; k_s,app has a closed form only for α = 1/2 on both couples."
    st.caption(text)


def model_card(card: dict) -> None:
    """Regime, assumptions and references (surface.describe or
    solution.describe_native, which has no references of its own)."""
    st.markdown(f"**Model:** {card['regime']}")
    st.markdown("**Assumes:**\n" + "\n".join(f"- {a}" for a in card["assumptions"]))
    groups = card.get("film_groups")
    if groups:
        st.markdown("**Film groups** (finite film with a kinetic boundary)")
        st.table(film_groups_frame(groups))
        st.caption(FILM_GROUPS_NOTE)
    das = card.get("film_damkohler")
    if das:  # a film in a mixed model, Simulate's metadata or a fit card
        st.markdown(
            "**Film Damköhler numbers:** "
            + ", ".join(f"X{j} {da:.3g}" for j, da in enumerate(das, 1))
        )
        st.caption(DAMKOHLER_NOTE)
    if card.get("references"):
        with st.expander("Equations read from"):
            for ref in card["references"].values():
                st.markdown(f"- {ref}")


# What the film groups of surface.film_groups mean, under their table.
FILM_GROUPS_NOTE = (
    "w = nfvτ: how far charge diffuses through the film in one sweep (w ≪ 1 thin, the "
    "layer's response; w ≫ 1 thick, semi-infinite). κ = k_s·τ: the boundary's rate against "
    "film transport. Λ_f = κ/min(w, √w): ≫ 1 reversible boundary (the Nernstian film), ≪ 1 "
    "irreversible; a guide, not a sharp limit."
)


# Under a film's Damköhler numbers.
DAMKOHLER_NOTE = (
    "Da = k_des·τ (a release) or k_dis·S₀·τ/Γ_T0 (a dissolution), per exchange X1, X2, …: "
    "the loss against charge transport across the film. Da ≪ 1: the film stays uniform "
    "as it loses material; Da ≫ 1: the loss is limited by transport to the outer face."
)


def film_groups_frame(groups: dict) -> pd.DataFrame:
    """w, κ and Λ_f per couple, from surface.film_groups (one sweep) or a fit card's
    {file: groups} (one row per file and couple); files without groups are left out."""
    per_file = groups if "w" not in groups else {None: groups}
    rows = []
    for name, g in per_file.items():
        if not g:
            continue
        for j, (w, kappa, lam) in enumerate(zip(g["w"], g["kappa"], g["Lambda_f"]), start=1):
            rows.append({**({"file": name} if name is not None else {}), "couple": j,
                         "w": f"{float(w):.3g}", "κ": f"{float(kappa):.3g}",
                         "Λ_f": f"{float(lam):.3g}"})  # fmt: skip  # "inf" from a manifest
    return pd.DataFrame(rows)


def surface_step_references(model: SurfaceModel, electrode: Electrode, wave: Waveform):
    """Closed forms of a potential step of one Langmuir couple, as (Q_∞ in C, κ in s⁻¹),
    or None where none is exact.

    The layer rests at equilibrium at E_rest; at E_step its reduced fraction relaxes at the
    first-order rate κ = k_s·(e^{(1−α)nfη} + e^{−αnfη}), η = E_step − E⁰′ (Butler–Volmer,
    Laviron 1979, the rate law of surface.py at one couple), towards its Nernst value, so
    q(t) = Q_∞·(1 − e^{−κt}) and i(t) = κ·Q_∞·e^{−κt}, Q_∞ = nFAΓ·[θ_red(E_rest) −
    θ_red(E_step)], θ_red = 1/(1 + e^{nf(E−E⁰′)}) (anodic positive). A Nernstian couple
    has κ = ∞: its charge is Q_∞ at once. Not for R_u > 0 (the step is then an RC
    relaxation coupled to the layer), several couples, a square scheme, interactions,
    dispersion, a film or Marcus kinetics, nor past surface.EXP_CAP, where the engine caps
    the rates' common prefactor.
    """
    c = model.couples[0]
    if (model.Ru_ohm > 0 or len(model.couples) > 1 or model.square is not None
            or model.has_interactions or model.sigma_E0_V or model.tau_film_s is not None
            or c.lambda_eV is not None):  # fmt: skip
        return None
    nf = c.n * surface.FARADAY / (surface.GAS_CONSTANT * model.T_K)
    gamma = model.Gamma_mol_cm2 * surface.MOL_CM2_TO_MOL_M2
    q0 = c.n * surface.FARADAY * engine.electrode_area_m2(electrode) * gamma
    # θ_red = expit(−nf(E−E⁰′)): no overflow, and its small tails kept (1 − tanh would lose
    # a step between two potentials far past E⁰′)
    x_rest, x_step = nf * (wave.E_start - c.E0), nf * (wave.E_step - c.E0)
    # θ_red(a) − θ_red(b) = θ_ox(b) − θ_ox(a): take the pair nearer 0, so both tails keep
    # their digits (a step from −0.9 to −1.0 V, past an E⁰′ of 0.1 V, would read 0)
    if x_rest + x_step > 0:
        q_inf = q0 * float(expit(-x_rest) - expit(-x_step))
    else:
        q_inf = q0 * float(expit(x_step) - expit(x_rest))
    if c.reversible:
        return q_inf, math.inf
    a_ox, a_red = (1 - c.alpha) * x_step, -c.alpha * x_step
    if max(a_ox, a_red) > surface.EXP_CAP:  # the engine caps the rates there: not exact
        return None
    return q_inf, c.ks_s * (math.exp(a_ox) + math.exp(a_red))


def surface_step_checks(model: SurfaceModel, electrode: Electrode, wave: Waveform, sim) -> None:
    """Simulate's checks of a layer's CA or chronocoulometry against
    surface_step_references, at the step's end (charge) or its middle (current)."""
    refs = surface_step_references(model, electrode, wave)
    if refs is None:
        st.caption(
            "No closed-form check for this layer's step: the first-order relaxation holds "
            "for one Langmuir couple without R_u, interactions or dispersion."
        )
        return
    q_inf, kappa = refs
    # read at an output time (no interpolation error): the step's end, or its middle
    k = int(
        np.argmin(np.abs(sim.time - wave.duration_s * (1.0 if sim.charge is not None else 0.5)))
    )
    t = float(sim.time[k])
    if sim.charge is not None:
        want = q_inf if math.isinf(kappa) else q_inf * -math.expm1(-kappa * t)
        dsp.check_metric(st, "Charge at the step's end, Q_∞·(1 − e^{−κt}) (C)", want,
                         float(sim.charge[k]), applies=True)  # fmt: skip
    else:  # a CA of currents: a Nernstian layer's is refused (a Dirac)
        dsp.check_metric(st, "Current at mid-step, κ·Q_∞·e^{−κt} (A)",
                         kappa * q_inf * math.exp(-kappa * t), float(sim.current[k]),
                         applies=True)  # fmt: skip
    rate = "∞ (Nernstian: converted at once)" if math.isinf(kappa) else f"{kappa:.4g} s⁻¹"
    st.caption(
        f"Q_∞ = nFAΓ·Δθ_red = {dsp.fmt_si(q_inf, 'C')}, κ = {rate}: the first-order "
        "relaxation of one Langmuir couple stepped from equilibrium at E_rest (exact here)."
    )


# Why a surface run with the cell or a library CPE shows no closed-form check.
UNCHECKED_NOTE = (
    "No closed-form check with the cell's R_u law or R_p, or a CPE inside the library's "
    "current: the current is not the layer's alone."
)


def tab_simulate_surface(model: SurfaceModel, electrode: Electrode, wave: Waveform) -> None:
    """Simulate a surface-confined layer or film, check it, export curve and manifest."""
    cell = cp.current()
    lib = cp.in_library(model, cell)  # the capacitance goes to the library (not added after)
    cap = capacitance_now(wave, cp.behind(model, cell))
    noise = noise_controls(curve_parameters(model, electrode, wave, cap, cell))
    if cp.error():  # the sidebar's cell group says why
        st.error(f"Nothing simulated: the cell resistance is refused ({cp.error()}).")
        return
    if wave.is_pulse:  # the cell's law and R_p reach the pulse run too
        show_pulse(model, electrode, wave,
                   lambda w: simulate_surface(model, electrode, w, None, cell),
                   noise=noise, cell=cell)  # fmt: skip
        return
    try:
        wave.validate()
        sim = simulate_surface(model, electrode, wave, library_cpe(cap, lib), cell)
    except (ValueError, RuntimeError) as exc:
        st.error(str(exc))
        return
    df = pd.DataFrame({"time_s": sim.time, "potential_V": sim.potential, "current_A": sim.current})
    df = add_sim_noise(add_cpe(df, wave, None if lib else cap), noise)
    # the closed forms read the layer's own current: not with a law, R_p or a CPE inside
    # the library's total
    unchecked = cell is not None or (lib and cap is not None)
    step = wave.technique == "CA"
    x = "time_s" if step else "potential_V"
    left, right = st.columns([3, 2])
    if sim.charge is not None:  # chronocoulometry: q(t) − q(0⁻) against t
        df["charge_C"] = sim.charge
        left.line_chart(df, x="time_s", y="charge_C", x_label="t (s)", y_label="q (C)")
        left.caption(sim.metadata.get("observation", ""))
    else:
        left.altair_chart(curve_chart(df, x, "current_A"), width="stretch")
    if not wave.is_ramp and not step:  # a staircase: one datum per step
        left.caption(sim.metadata.get("solution_current", ""))
    if "phase_constant_legs" in sim.metadata:  # not validated on constant legs
        left.warning(sim.metadata["phase_constant_legs"])
    if step:  # a CA or chronocoulometry: its own checks, no sweep to read
        with right:
            st.subheader("Sanity check")
            if unchecked:
                st.caption(UNCHECKED_NOTE)
            else:
                surface_step_checks(model, electrode, wave, sim)
            model_card(sim.metadata)
        surface_exports(model, electrode, wave, cap, noise, df, sim, x)
        return
    with right:
        st.subheader("Sanity check")
        # the closed forms are a ramp's: a staircase's datum is a step's
        refs = surface_references(model, electrode, wave) if wave.is_ramp else {}
        if unchecked:
            refs = {}
            st.caption(UNCHECKED_NOTE)
        elif not refs:
            st.caption("No closed-form check for a staircase here (the test suite checks "
                       "it against Montella 2018, Part III).")  # fmt: skip
        # The first sweep only: on a CV the reverse sweep returns the same charge.
        sweep_end = abs(wave.E_vertex - wave.E_start) / wave.scan_rate_V_s  # first leg
        first = sim.time <= sweep_end * (1 + 1e-12)
        charge = abs(np.trapezoid(sim.current[first], sim.time[first]))
        clears = surface_window_clears(model, wave)
        for name, val in refs.items():
            if name.startswith("Complete"):
                simulated = charge
            elif name.startswith("Peak potential"):
                simulated = sim.potential[first][np.argmax(np.abs(sim.current[first]))]
            else:
                simulated = np.max(np.abs(sim.current[first]))
            # Only the reversible peak is exact whenever it is offered (surface_references
            # gates it); the charge needs full conversion and E_r equilibrated protonations.
            dsp.check_metric(st, name, val, float(simulated),
                             applies=name.startswith("Peak current") and clears)  # fmt: skip
        if model.square is not None and not model.reversible:
            square_kinetics_note(model)
        if model.Ru_ohm > 0:
            note = sim.metadata.get("ohmic_drop", "")
            if len(model.couples) == 1 and model.square is None:
                # Roullier & Laviron eq. (5): λ = (nF/RT)·Q₀·v·R_u, Q₀ = nFAΓ_T; a chain or a
                # square has no single n for it
                n = model.couples[0].n
                f = surface.FARADAY / (surface.GAS_CONSTANT * model.T_K)
                q0 = (n * surface.FARADAY * engine.electrode_area_m2(electrode)
                      * model.Gamma_mol_cm2 * surface.MOL_CM2_TO_MOL_M2)  # fmt: skip
                lam = n * f * q0 * wave.scan_rate_V_s * model.Ru_ohm
                note = (
                    f"Ohmic drop: λ = (nF/RT)·Q₀·v·R_u = {lam:.3g} V (Roullier & Laviron "
                    "1983; with negligible charging, λ ≈ 0.01 V already separates the "
                    "peaks by ~11 mV). " + note
                )
                if model.tau_film_s is not None:  # Roullier's λ is the diffusionless limit
                    note += (" For a film this is the thin-film limit: transport through "
                             "the film lowers the peak, and with it the drop.")  # fmt: skip
            elif note:
                note = "Ohmic drop: " + note
            if note:
                st.caption(note)
        st.caption(
            "The peak formula is exact only for one reversible couple without interactions "
            "or dispersion. ΣnFAΓ is the charge of the first sweep only if it converts the "
            "whole layer: the window must clear every E⁰′ by more than the peak width "
            "(wider with dispersion or repulsion, shifted by interactions), and k_s or "
            "1/τ must be fast against v·nF/RT. A slow layer or a thick film converts only "
            "part of it in one sweep, so a lower simulated charge is then physics, not error."
        )
        model_card(sim.metadata)
    surface_exports(model, electrode, wave, cap, noise, df, sim, "potential_V")


def surface_exports(model, electrode, wave, cap, noise, df, sim, x: str) -> None:
    """Curve, manifest and figure of a surface run (a sweep or a step)."""
    man = provenance.manifest(
        model, electrode, wave, kind="simulation",
        display=dsp.display_record(model=model, current=dsp.si_scale(df["current_A"])[0]),
    )  # fmt: skip
    cell = cp.current()
    man |= cpe_record(cap, cp.in_library(model, cell)) | cp.record(cell) | noise_record(noise, df)
    man |= lp.record(model)  # a surface case (Chidsey) carries its citation too
    if "engine_note" in sim.metadata:  # the native core ran it (a law or R_p)
        man["engine_note"] = sim.metadata["engine_note"]
    if "ohmic_drop" in sim.metadata:  # the negligible-R_u approximation travels with it
        man["ohmic_drop"] = sim.metadata["ohmic_drop"]
    if "film_groups" in sim.metadata:  # w, κ, Λ_f of a kinetic film
        man["film_groups"] = provenance._finite_json(sim.metadata["film_groups"])
    # a g > 2 layer on constant legs carries its flag
    for key in ("solution_current", "observation", "programme_path", "phase_constant_legs"):
        if key in sim.metadata:
            man[key] = sim.metadata[key]
    c1, c2, c3 = st.columns(3)
    c1.download_button("Curve (CSV)", curve_csv(df, noise), "simulation.csv", "text/csv")
    c2.download_button(
        "Manifest (JSON)",
        json.dumps(man, indent=2, ensure_ascii=False),
        "simulation_manifest.json",
        "application/json",
    )
    figures.download(
        c3,
        "Figure",
        figures.simulate_figure,
        (df, x, dsp.settings()),
        "simulation",
        {**man["display"], "data": "simulation.csv"} | noise_record(noise, df),
        key="fig_simulate",
    )
