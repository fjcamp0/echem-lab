"""Series tab: one input varied over a range, peaks (CV, LSV, DPV, SWV) or the Cottrell
line (CA) read and plotted, manifest."""

from __future__ import annotations

import json
import math

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app_parts import cell_panel as cp
from app_parts import display as dsp
from app_parts import figures
from app_parts.about import softpotato_notice
from app_parts.common import label
from app_parts.deltaep_panel import deltaep_estimate, deltaep_kind, deltaep_report
from app_parts.sidebar import current_numerics
from app_parts.simulate_tab import simulate, simulate_surface, surface_references
from echemlab import deltaep, edge, engine, io, provenance, pulse_peaks, series
from echemlab.mechanism import SECOND_ORDER_KINDS, MechanismSpec
from echemlab.params import Chemistry, Electrode, Numerics, Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceModel

CHEM_SERIES_LABELS = {
    "P.c_ox_mM": "c_Ox (mM)",
    "P.c_red_mM": "c_Red (mM)",
    "P.D_ox_cm2_s": "D_Ox (cm²/s)",
    "P.D_red_cm2_s": "D_Red (cm²/s)",
    "P.k0_cm_s": "k⁰ (cm/s)",
    "P.alpha": "α",
    "P.lambda_eV": "λ (eV)",
    "P.k_chem_s": "k_chem (s⁻¹)",
    "P.Ru_ohm": "R_u (Ω)",
}
# The pulse block's keys
PULSE_SERIES_LABELS = {
    series.FREQUENCY: "f (Hz)",
    series.AMPLITUDE: "ΔE_p (V)",
    series.T_PULSE: "t_p (s)",
    series.PULSE_V: "ΔE (V)",
    series.STEP_V: "ΔE_s (V)",
}


SERIES_CURVE_POINTS = 400  # per curve in the overlay chart; the CSV keeps every point


def series_label(key: str, model) -> str:
    """Readable name of a series key."""
    if key == series.SCAN_RATE:
        return "v (V/s)"
    if key == series.SWITCH:
        return "E_λ (V)"
    if key == series.STEP:
        return "E_step (V)"
    if key == series.PH:
        return "pH"
    if key in CHEM_SERIES_LABELS:
        return CHEM_SERIES_LABELS[key]
    if key in PULSE_SERIES_LABELS:
        return PULSE_SERIES_LABELS[key]
    if key.startswith("c."):
        return f"c of {key[2:]} (mM)"
    if key == "S.Ru_ohm":
        return "R_u (Ω)"
    return label(key, isinstance(model, SurfaceModel))


# What each series key means, shown next to its symbol in the parameter list.
SERIES_MEANING = {
    "W.scan_rate": "Scan rate",
    "W.E_vertex": "Switching potential (where the CV reverses)",
    "W.E_step": "Step potential (CA)",
    series.FREQUENCY: "SWV frequency, f = 1/(2t_p)",
    series.AMPLITUDE: "SWV amplitude (half the peak-to-peak)",
    series.T_PULSE: "Pulse width (SWV: the half-period)",
    series.PULSE_V: "DPV pulse height (signed, with the scan)",
    series.STEP_V: "Staircase step",
    "P.c_ox_mM": "Bulk concentration of Ox",
    "P.c_red_mM": "Bulk concentration of Red",
    "P.D_ox_cm2_s": "Diffusion coefficient of Ox",
    "P.D_red_cm2_s": "Diffusion coefficient of Red",
    "P.k0_cm_s": "Standard heterogeneous rate constant",
    "P.alpha": "Transfer coefficient (Butler–Volmer)",
    "P.lambda_eV": "Reorganisation energy (Marcus)",
    "P.k_chem_s": "Rate constant of the chemical step (EC decay, EC′ regeneration)",
    "P.Ru_ohm": "Uncompensated resistance",
    "S.Ru_ohm": "Uncompensated resistance",
    "S.Gamma": "Total surface coverage of electroactive species",
    "S.sigma_E0": "Spread of E⁰′ (Gaussian dispersion)",
    "S.tau_film": "Charge-transport time of the film, d²/D_ct",
    "S.beta": "Frumkin interaction coefficient β",
    "S.gamma": "Frumkin interaction coefficient γ",
    "S.lambda": "Frumkin interaction coefficient λ",
    "S.mu": "Frumkin interaction coefficient μ",
    "SQ.pKa_ox": "Acidity constant of the oxidised form, HOx",
    "SQ.pKa_red": "Acidity constant of the reduced form, HRed",
    "SQ.ks": "Standard rate constant of the protonated couple HOx/HRed",
    "SQ.alpha": "Transfer coefficient of the protonated couple HOx/HRed",
    "SQ.kH_ox": "Protonation rate constant of Ox",
    "SQ.kH_red": "Protonation rate constant of Red",
}


_STEP_MEANING = {
    "k0": "Standard heterogeneous rate constant",
    "alpha": "Transfer coefficient",
    "ks": "Standard rate constant",
    "lambda_eV": "Reorganisation energy (Marcus)",
    "k": "Forward rate constant",
    "kb": "Backward rate constant",
    "pKa": "pKa",
}


def series_meaning(key: str, model) -> str:
    """Plain-language meaning of a series key, naming the step or species it belongs to."""
    if key in SERIES_MEANING:
        return SERIES_MEANING[key]
    if key == series.PH:
        return "Surface pH (square scheme)" if isinstance(model, SurfaceModel) else "Solution pH"
    if key.startswith("c."):
        return f"Bulk concentration of {key[2:]}"
    if key == "D.all":
        return "Diffusion coefficient, the same for every species"
    if key.startswith("D."):
        return f"Diffusion coefficient of {key[2:]}"
    step, _, attr = key.partition(".")
    what = _STEP_MEANING.get(attr, attr)
    if isinstance(model, SurfaceModel):
        return f"{what} of couple {step[2:]}"
    if isinstance(model, MechanismSpec):
        if step.startswith("ET"):
            t = model.transfers[int(step[2:]) - 1]
            return f"{what} of electron transfer {step} ({t.ox}/{t.red})"
        c = model.chemistry[int(step[1:]) - 1]
        arrow = "⇌" if c.kind in ("reversible", "protonation") else "→"
        reaction = f"{' + '.join(c.reactants)} {arrow} {' + '.join(c.products) or '∅'}"
        if attr == "pKa":  # protonation: of its acid; otherwise of the reactant gating it
            what = "pKa of the acid" if c.kind == "protonation" else "pKa gating the rate"
        elif attr == "k" and c.kind == "protonation":
            what = "Protonation rate constant (by H⁺)"
        elif attr == "k" and c.kind != "reversible":
            what = "Rate constant"
        return f"{what} of chemical step {step} ({reaction})"
    return what


def series_unit(key: str, model) -> str:
    """Unit of a mechanism chemical-step rate constant, which depends on its order."""
    if not isinstance(model, MechanismSpec):
        return ""
    step, _, attr = key.partition(".")
    if not (step.startswith("C") and attr in ("k", "kb")):
        return ""
    c = model.chemistry[int(step[1:]) - 1]
    second = attr == "k" and (c.kind in SECOND_ORDER_KINDS or c.kind == "protonation")
    return " (M⁻¹ s⁻¹)" if second else " (s⁻¹)"


_STEP_SYMBOL = {
    "k0": "k⁰ (cm/s)",
    "alpha": "α",
    "ks": "k_s (s⁻¹)",
    "lambda_eV": "λ (eV)",
    "k": "k",
    "kb": "k_b",
    "pKa": "pKa",
}


_SQUARE_SYMBOL = {
    "SQ.pKa_ox": "pKa",
    "SQ.pKa_red": "pKa",
    "SQ.ks": "k_s (s⁻¹)",
    "SQ.alpha": "α",
    "SQ.kH_ox": "k_H (M⁻¹ s⁻¹)",
    "SQ.kH_red": "k_H (M⁻¹ s⁻¹)",
}


def series_symbol(key: str, model) -> str:
    """Symbol and unit alone; the meaning already names the step or species."""
    if key in _SQUARE_SYMBOL:
        return _SQUARE_SYMBOL[key]
    if key.startswith("c."):
        return f"c_{key[2:]} (mM)"
    if key == "D.all":
        return "D (cm²/s)"
    if key.startswith("D."):
        return f"D_{key[2:]} (cm²/s)"
    step, _, attr = key.partition(".")
    if step.startswith(("ET", "C")) and attr in _STEP_SYMBOL:
        return _STEP_SYMBOL[attr] + series_unit(key, model)
    return series_label(key, model)


def series_option(key: str, model) -> str:
    """Entry of the parameter list: what the parameter is, then its symbol and unit."""
    return f"{series_meaning(key, model)} — {series_symbol(key, model)}"


def model_E0(model) -> float:
    """E⁰′ of the model's first electron transfer, NaN if it has none yet."""
    if isinstance(model, Chemistry):
        return model.E0
    if isinstance(model, SurfaceModel):
        return model.couples[0].E0
    return model.transfers[0].E0 if model.transfers else math.nan


def series_default_range(
    key: str, current: float | None, model=None, wave: Waveform | None = None
) -> tuple[float, float, bool]:
    """From, to and log spacing offered for a key: a decade each side of its value."""
    if key == series.SCAN_RATE:
        return 0.01, 1.0, True
    if key == series.PULSE_V and current is not None and math.isfinite(current):
        return current / 5, current * 2, False  # signed: stays on the pulse's side
    if key == series.AMPLITUDE:
        return 0.005, 0.1, False
    if key == series.STEP_V and current is not None and current > 0:
        return current / 2, current * 2, True  # finer steps soon pass the leg limit
    if key == series.STEP and wave is not None:
        # From the foot of the wave to the diffusion-limited plateau, on the step's side
        side = 1.0 if wave.E_step >= wave.E_start else -1.0
        e0 = model_E0(model)
        if not math.isfinite(e0):
            e0 = (wave.E_start + wave.E_step) / 2
        return round(e0 - side * 0.1, 3), round(e0 + side * 0.3, 3), False
    if key == series.SWITCH and wave is not None:
        # From just past Nicholson's 90 mV limit to 0.5 V past E⁰′, on the sweep's side
        side = 1.0 if wave.E_vertex > wave.E_start else -1.0
        e0 = model_E0(model)
        if not math.isfinite(e0):
            e0 = (wave.E_start + wave.E_vertex) / 2
        return round(e0 + side * 0.1, 3), round(e0 + side * 0.5, 3), False
    if key == series.PH:
        base = 7.0 if current is None else float(current)
        return base - 3, base + 3, False
    if key.endswith("alpha"):
        return 0.3, 0.7, False
    if key.endswith("lambda_eV") and current is not None and math.isfinite(current):
        return max(current / 10, 0.01), min(current * 10, 100.0), True  # accepted range
    if current is None or not math.isfinite(current) or current <= 0:
        return (10.0, 1000.0, True) if key.endswith("Ru_ohm") else (0.0, 1.0, False)
    return current / 10, current * 10, True


def series_simulator(model, numerics: Numerics = Numerics()):
    """The cached simulate function for the model kind (same curves as Simulate)."""
    if isinstance(model, SurfaceModel):
        return simulate_surface
    return lambda m, e, w: simulate(m, e, w, numerics)


def peak_reference(model, electrode: Electrode, wave: Waveform) -> float | None:
    """Closed-form |i_p| for one point of a series, when one applies (else None)."""
    if isinstance(model, SurfaceModel):
        try:
            model.validate()
        except ValueError:
            return None
        refs = surface_references(model, electrode, wave)
        return refs.get("Peak current, n²F²vAΓ/4RT (A)")
    if (
        isinstance(model, Chemistry)
        and model.mechanism == "E"
        and model.kinetics == "nernst"
        and model.Ru_ohm == 0
        and electrode.geometry == "planar"
    ):
        try:
            model.validate()
        except ValueError:
            return None
        return engine.reference_values(model, electrode, wave).get(
            "Randles–Ševčík |ip| (reversible), A"
        )
    return None


def series_plots(key: str, technique: str = "CV") -> dict[str, tuple[str, str, str]]:
    """Diagnostic plots for a key: name -> (x transform, y quantity, line fit)."""
    if technique == "CA":
        return {
            "I vs t^-½ (Cottrell: line through zero)": ("tinv", "curves", "none"),
            "|slope| vs x": ("x", "slope", "line"),
            "|slope| vs √x (slope ∝ √D)": ("sqrt", "slope", "line"),
            "log|slope| vs log x (0.5 for D, 1 for c)": ("log", "logslope", "line"),
            "intercept vs x": ("x", "intercept", "none"),
        }
    if key == series.SCAN_RATE:
        return {
            "|i_p| vs v½ (diffusion: straight line)": ("sqrt", "ip", "line"),
            "|i_p| vs v (surface layer: straight line)": ("x", "ip", "line"),
            "log|i_p| vs log v (slope 0.5 or 1)": ("log", "logip", "line"),
            "E_p vs log v": ("log", "Ep", "none"),
            "ΔE_p vs log v": ("log", "dEp", "none"),
        }
    plots = {
        "|i_p| vs x": ("x", "ip", "line"),
        "log|i_p| vs log x": ("log", "logip", "line"),
        "E_p vs x": ("x", "Ep", "none"),
        "ΔE_p vs x": ("x", "dEp", "none"),
    }
    if key == series.PH:  # a Pourbaix slope is the line of E_p against pH
        plots["E_p vs x"] = ("x", "Ep", "line")
    if key == series.SWITCH:
        return {
            "ΔE_p vs E_λ": ("x", "dEp", "none"),
            "ipa/ipc vs E_λ": ("x", "ratio", "none"),
            "E_p vs E_λ": ("x", "Ep", "none"),
            "|i_p| vs E_λ": ("x", "ip", "none"),
        }
    return plots


def series_screen_frame(
    curves: pd.DataFrame, name: str, display: dsp.Display
) -> tuple[pd.DataFrame, str, list[str]]:
    """The series overlay as drawn: (thinned frame in display units, unit, value labels).

    The prefix comes from every point, before thinning, so the screen and the exported
    figure (built from all points) always share it.
    """
    scaled, unit = dsp.scaled_currents(curves, ["current_A"], display)
    step = scaled.groupby("value")["time_s"].transform("size") // SERIES_CURVE_POINTS + 1
    idx = scaled.groupby("value").cumcount()
    thin = scaled[idx % step == 0].copy()
    thin["idx"] = thin.groupby("value").cumcount()
    thin[name] = thin["value"].map(lambda v: f"{v:.4g}")
    return thin, unit, [f"{v:.4g}" for v in sorted(curves["value"].unique())]


def ca_curves_frame(result, points: int = SERIES_CURVE_POINTS) -> pd.DataFrame:
    """I against t^-½ of every value (after the step), thinned for the chart."""
    frames = []
    for v, c in sorted(result.curves.items()):
        c = c[c["time_s"] > 0]
        c = c.iloc[:: len(c) // points + 1]
        x, y = c["time_s"].to_numpy() ** -0.5, c["current_A"].to_numpy()
        frames.append(pd.DataFrame({"x": x, "y": y, "series": f"{v:.4g}"}))
    if not frames:
        return pd.DataFrame(columns=["x", "y", "series"])
    return pd.concat(frames, ignore_index=True)


def series_plot_frame(result, ref: list, x_tf: str, y_q: str) -> pd.DataFrame:
    """Long table of the points to plot: x, y and series (forward, reverse, closed form;
    on CA: simulated, Cottrell, disc)."""
    if y_q == "curves":
        return ca_curves_frame(result)
    t = result.table
    x = t["value"].to_numpy(float)
    xt = {
        "x": x,
        "sqrt": np.sqrt(np.clip(x, 0, None)),
        "log": np.log10(np.where(x > 0, x, np.nan)),
    }[x_tf]
    series = {}
    if y_q in ("slope", "logslope"):
        series = {"simulated": t["slope_A_s05"].abs(),
                  "Cottrell": t["cottrell_slope_A_s05"].abs(),
                  "disc (Shoup & Szabo)": t["disc_slope_A_s05"].abs()}  # fmt: skip
        if y_q == "logslope":
            series = {k: np.log10(v.where(v > 0)) for k, v in series.items()}
    elif y_q == "intercept":
        series = {"simulated": t["intercept_A"], "disc (Shoup & Szabo)": t["disc_intercept_A"]}
    elif y_q in ("ip", "logip"):
        series = {"forward": t["ip_f_A"].abs(), "reverse": t["ip_r_A"].abs(),
                  "closed form": pd.Series(ref, dtype=float)}  # fmt: skip
        if y_q == "logip":
            series = {k: np.log10(v.where(v > 0)) for k, v in series.items()}
    elif y_q == "Ep":
        series = {"forward": t["Ep_f_V"], "reverse": t["Ep_r_V"]}
    elif y_q == "ratio":
        series = {"ipa/ipc": t["ratio"]}
    else:
        series = {"ΔE_p": t["dEp_V"]}
    frames = [
        pd.DataFrame({"x": xt, "y": np.asarray(v, float), "series": k}) for k, v in series.items()
    ]
    df = pd.concat(frames, ignore_index=True)
    return df[np.isfinite(df["x"]) & np.isfinite(df["y"])]


# A series of steps reads Cottrell's line (series.ca_line), a solution model's.
# A layer's chronocoulometry series reads Anson's line instead; only the current
# (Cottrell) reading stays blocked.
LAYER_STEP_SERIES = (
    "A series of potential steps of currents reads Cottrell's line, which a surface layer "
    "has not: choose Chronocoulometry (its charge, read as q against t^½), run the layer's "
    "CA in Simulate, or choose CV or LSV for a series."
)


# DPV and SWV series read their peaks (pulse_peaks); an NPV is a wave, no peak.
NPV_SERIES = (
    "An NPV is a wave with no peak to read: a series reads DPV, SWV, CV, LSV or a step. "
    "Simulate each NPV in Simulate."
)


def tab_series(model, electrode: Electrode, wave: Waveform) -> None:
    """Simulate one model over a range of one parameter and plot its peaks or CA lines."""
    if (wave.technique == "CA" and wave.observation != "charge"
            and isinstance(model, SurfaceModel)):  # fmt: skip
        st.info(LAYER_STEP_SERIES)
        return
    if wave.is_pulse and wave.technique not in series.PULSE_TECHNIQUES:
        st.info(NPV_SERIES)
        return
    if cp.current() is not None:  # series.py takes no `resistance` or R_p (§12 row)
        st.info("This series runs without the cell group's R_u law and R_p, on the model's "
                "constant R_u only: Simulate and Fit data take them.")  # fmt: skip
    rows = current_numerics(model).equilibrium  # the form the fast steps run in
    keys = [k for k in series.variable_keys(model, wave.technique, rows)
            if k != series.SWITCH or wave.technique == "CV"]  # fmt: skip
    key = st.selectbox("Parameter to vary", keys, key="series_key",
                       format_func=lambda k: series_option(k, model))  # fmt: skip
    try:
        current = series.get(model, wave, key)
    except (AttributeError, KeyError, StopIteration):
        current = None
    lo, hi, log = series_default_range(key, current, model, wave)
    mode = st.radio("Values", ["Range", "List"], horizontal=True, key="series_mode")
    try:
        if mode == "Range":
            c1, c2, c3, c4 = st.columns(4)
            start = c1.number_input("From", value=float(lo), format="%.4g", key=f"sw_from_{key}")
            stop = c2.number_input("To", value=float(hi), format="%.4g", key=f"sw_to_{key}")
            n = c3.number_input("Points", min_value=2, max_value=series.MAX_POINTS, value=7,
                                key=f"sw_n_{key}")  # fmt: skip
            use_log = c4.checkbox("Log spacing", value=log, key=f"sw_log_{key}")
            vals = series.values(start, stop, int(n), use_log, key)
        else:
            preset = ", ".join(f"{v:.4g}" for v in series.values(lo, hi, 5, log, key))
            text = st.text_input("Values, comma-separated", value=preset, key=f"sw_list_{key}")
            vals = series.parse_values(text, key)
    except ValueError as exc:
        st.error(str(exc))
        return
    st.caption(f"{len(vals)} runs: " + ", ".join(f"{v:.4g}" for v in vals)
               + ". Every other input comes from the sidebar.")  # fmt: skip
    for w in series.ph_range_warnings(model, key, vals):  # pH outside a pKa range
        st.warning(w)
    numerics = current_numerics(model)
    inputs = repr((model, electrode, wave, key, vals.tolist(), numerics))
    if st.button("Run series", key="series_run", type="primary"):
        bar = st.progress(0.0, text="Simulating…")

        def tick(k: int, n: int) -> None:
            bar.progress(k / n, text=f"Run {k} of {n}")

        result = series.run(model, electrode, wave, key, vals,
                            series_simulator(model, numerics), tick,
                            numerics.equilibrium)  # fmt: skip
        bar.empty()
        refs = []
        for v in result.table["value"]:
            m, w = series.apply(model, wave, key, v)
            # CA: the closed form is in the table (cottrell_slope_A_s05), read per row
            ramp = wave.technique in ("CV", "LSV")  # CA, DPV, SWV: no |i_p| closed form here
            refs.append(peak_reference(m, electrode, w) if ramp else None)
        # The inputs travel with the result: after a sidebar change the curves, table and
        # manifest shown still describe the run that made them.
        st.session_state["series"] = (inputs, result, refs, model, electrode, wave, numerics)
    stored = st.session_state.get("series")
    if stored is None:
        return
    done_inputs, result, refs, run_model, run_electrode, run_wave, run_numerics = stored
    if done_inputs != inputs:
        st.warning(
            "The inputs changed since this series ran: what is shown and exported below is "
            "the earlier run, with its own inputs. Press Run series to update it."
        )
    show_series(run_model, run_electrode, run_wave, result, refs, run_numerics)


def series_manifest(
    model, electrode: Electrode, wave: Waveform, result, numerics: Numerics = Numerics()
) -> dict:
    """Provenance of a series: the run's own inputs, the swept key and its values (and on
    CA the line read, its closed form, the largest deviation and the disc's line): the
    block series.record builds, shared with echemlab.api.run_series."""
    # a series whose every run was refused computed nothing: no engine to cite
    man = provenance.manifest(model, electrode, wave, kind="series", numerics=numerics,
                              ran=None if result.curves else "native")  # fmt: skip
    man["series"] = series.record(model, electrode, wave, result,
                                  series_option(result.key, model))  # fmt: skip
    return man


def disc_exact_flags(model, wave: Waveform, result) -> list:
    """Per value: whether its disc line is exact (series.disc_exact_flags)."""
    return series.disc_exact_flags(model, wave, result)


def ca_captions(model, electrode: Electrode, wave: Waveform, result) -> None:
    """Cottrell deviation and, on a disc of known radius, what its rim does to the line."""
    t = result.table
    dev = t["deviation"].abs()
    zero = t["cottrell_slope_A_s05"].eq(0)
    if dev.notna().any():
        st.caption(f"Cottrell, nFAc√(D/π): largest deviation of the slope {dev.max():.3%}.")
    if zero.any():  # a closed form exists but is zero: no ratio to it
        st.caption(
            "Where the Cottrell slope is zero (a step to the rest potential) the deviation "
            "is undefined; compare the simulated slope with zero instead."
        )
    elif not dev.notna().any():
        st.caption(
            "No closed form for this model: Cottrell applies to a planar Nernstian E step. "
            "The line is shown as simulated."
        )
    if t["disc_slope_A_s05"].notna().any():
        ok = t[t["disc_slope_A_s05"].notna() & ~zero]
        dslope = (ok["disc_slope_A_s05"] / ok["cottrell_slope_A_s05"] - 1).abs().max()
        departs = (f" Over these times its line departs from Cottrell's slope by up to "
                   f"{dslope:.2%}." if np.isfinite(dslope) else "")  # fmt: skip
        flags = [f for f in disc_exact_flags(model, wave, result) if f is not None]
        scale = (" With unequal D short of the plateau the surface is not uniform: read "
                 "those rows as the scale." if not all(flags) else "")  # fmt: skip
        st.caption(
            f"Disc of radius {electrode.disc_radius_mm:g} mm: the simulation is 1D, so its "
            "line goes through zero. A real disc adds its rim (Shoup & Szabo 1982, eq. 8): "
            "an intercept ≈ πnFDca at short times and a tail bending toward the steady "
            f"state 4nFDca.{departs} Its intercepts are in disc_intercept_A.{scale}"
        )
    elif (est := edge.estimate(model, electrode, wave)) is not None:
        st.caption(
            f"Disc rim at the end of the step ({est.parameter}): {est.excess:.2%} more "
            "current than this 1D model, read it as the scale (Shoup & Szabo 1982)."
        )


def diagnostic_display(pts: pd.DataFrame, y_q: str, title: str, shown: dsp.Display):
    """Points of a diagnostic plot in one SI prefix, and the y title with its unit.

    Peak currents, CA slopes and intercepts are in A (A·s½ for slopes); |i_p| and |slope|
    are magnitudes, the intercept and the transients keep a sign, shown in the display
    convention. Logarithms and potentials are left as they are.
    """
    unit_of = {"ip": "A", "intercept": "A", "curves": "A", "slope": "A·s½"}
    if y_q == "Ep":
        return pts, dsp.potential_title(shown, "E_p")
    if y_q == "dEp":
        return pts, "ΔE_p / V"
    if y_q not in unit_of:
        return pts, title
    signed = y_q in ("intercept", "curves")
    unit, factor = dsp.si_scale(pts["y"], unit_of[y_q])
    pts = pts.assign(y=pts["y"] * ((shown.sign if signed else 1.0) / factor))
    if y_q == "curves":
        return pts, dsp.current_title(unit, shown)
    return pts, f"{title} / {unit}" + (" (cathodic positive)" if signed and shown.sign < 0
                                       else "")  # fmt: skip


def tick_values(curves: pd.DataFrame, x_col: str) -> tuple[pd.Series, pd.Series]:
    """(x, current in the shown unit) of every point, before thinning: what the overlay's
    tick format is chosen from, as the exported figure."""
    factor = dsp.si_scale(curves["current_A"].to_numpy(), "A")[1]
    return curves[x_col], curves["current_A"] / factor


def curves_chart(thin: pd.DataFrame, x_col: str, name: str, order: list, unit: str,
                 disp: dsp.Display, decide=None) -> alt.Chart:  # fmt: skip
    """The swept curves (series_screen_frame's thinned frame), one style per value.

    `decide` = (x values, y values in the shown unit) the tick format is chosen from: every
    point, before thinning, so a thinned-away extreme cannot make the screen disagree with
    the exported figure; None reads the thinned frame."""
    xs, ys = decide if decide is not None else (thin[x_col], thin["current_A"])
    return alt.Chart(thin).mark_line().encode(
        x=alt.X(x_col, title=dsp.x_title(x_col, disp), **dsp.axis_kw(xs)),
        y=alt.Y("current_A", title=dsp.current_title(unit, disp), **dsp.axis_kw(ys)),
        **dsp.trace_style(name, order, title=name),
        order="idx:Q",
    ).interactive()  # fmt: skip


def diagnostic_chart(plotted: pd.DataFrame, x_title: str, y_title: str,
                     lines: bool) -> alt.Chart:  # fmt: skip
    """The chosen diagnostic plot: points per series, or whole transients as lines (one
    value per colour)."""
    if lines:
        chart, marks = alt.Chart(plotted).mark_line(), {}
    else:
        chart = alt.Chart(plotted).mark_point(filled=True, size=60)
        marks = {"shape": alt.Shape("series:N", title=None)}
    return chart.encode(
        x=alt.X("x:Q", title=x_title, **dsp.axis_kw(plotted["x"])),
        y=alt.Y("y:Q", title=y_title, **dsp.axis_kw(plotted["y"])),
        color=alt.Color("series:N", title=None),
        **marks,
    ).properties(height=300).interactive()  # fmt: skip


def show_series(
    model, electrode: Electrode, wave: Waveform, result, refs: list,
    numerics: Numerics = Numerics(),
) -> None:  # fmt: skip
    """Curves, peak (or CA line) table, diagnostic plot with its line fit, and exports."""
    if result.observation == "charge":
        show_anson(model, electrode, wave, result, numerics)
        return
    if result.technique in series.PULSE_TECHNIQUES:
        show_pulse_series(model, electrode, wave, result, numerics)
        return
    key, t = result.key, result.table
    ca = result.technique == "CA"
    x_col = "time_s" if ca else "potential_V"
    name = series_label(key, model)
    left, right = st.columns([3, 2])
    disp, units_shown = dsp.settings(), {}
    curves = result.curves_frame()
    if not curves.empty:
        thin, unit, order = series_screen_frame(curves, name, disp)
        units_shown["current"] = unit
        chart = curves_chart(thin, x_col, name, order, unit, disp,
                             tick_values(curves, x_col))  # fmt: skip
        left.altair_chart(chart, width="stretch")
    with right:
        plots = series_plots(key, result.technique)
        # Its own key on CA: a CV choice kept under the same key is not among these options
        pkey = f"series_plot_CA_{key}" if ca else f"series_plot_{key}"
        choice = st.selectbox("Diagnostic plot", list(plots), key=pkey)
        x_tf, y_q, fit_kind = plots[choice]
        pts = series_plot_frame(result, refs, x_tf, y_q)
        y_title = choice.split(" vs ")[0]
        if pts.empty:
            st.caption("No lines to plot." if ca else "No peaks to plot.")
        else:
            plotted, y_title = diagnostic_display(pts, y_q, y_title, disp)
            units_shown["diagnostic_y"] = y_title
            st.altair_chart(
                diagnostic_chart(plotted, choice.split(" vs ")[1], y_title, y_q == "curves"),
                width="stretch",
            )
        # The line fit reads the SI points (A, A·s½): its caption is in base units.
        fwd = pts[pts["series"] == ("simulated" if ca else "forward")]
        if fit_kind == "line" and (lf := series.line_fit(fwd["x"], fwd["y"])) is not None:
            st.caption(
                f"{'Simulated slopes' if ca else 'Forward peaks'}, least-squares line "
                f"({lf.n} points, SI units): slope {lf.slope:.4g}, intercept {lf.intercept:.4g}, "
                f"R² {lf.r2:.5f}."
            )
            if y_q == "logslope":
                st.caption(
                    "Cottrell's slope is nFAc√(D/π): 0.5 against D, 1 against c. Against "
                    "E_step it follows (C_O* − θC_R*)/(1+ξθ), the sampled-current wave."
                )
            if y_q == "logip":
                st.caption(
                    "Slope 0.5: diffusing species (Randles–Ševčík). Slope 1: surface-confined "
                    "layer (i_p = n²F²vAΓ/4RT). In between: a film, kinetics, a following "
                    "chemical step or ohmic drop; read it with the model, not alone."
                )
        if any(r is not None for r in refs) and y_q in ("ip", "logip"):
            ok = [(abs(a), r) for a, r in zip(t["ip_f_A"], refs) if r and np.isfinite(a)]
            if ok:
                dev = max(abs(a / r - 1) for a, r in ok)
                st.caption(f"Closed form: largest deviation of the forward peak {dev:.2%}.")
        if ca:
            ca_captions(model, electrode, wave, result)
    if (
        key == series.SCAN_RATE
        and (dk := deltaep_kind(model, electrode))
        and wave.technique == "CV"
    ):
        name_k = "k_s" if dk == "surface" else "k⁰"
        with st.expander(f"{name_k} from ΔE_p of this series (Laviron / Nicholson, Matsuda–Ayabe)"):
            e0 = model.couples[0].E0 if dk == "surface" else model.E0
            n_el = model.couples[0].n if dk == "surface" else model.n
            true = model.couples[0].ks_s if dk == "surface" else (
                model.k0_cm_s if model.kinetics == "butler_volmer" else None)  # fmt: skip
            if dk == "surface":
                window = (n_el * (wave.E_start - e0), n_el * (wave.E_vertex - e0))
            else:  # the curve holds around E_1/2, which differs from E⁰′ when D_O ≠ D_R
                window = deltaep.window_from_E0(wave.E_start, wave.E_vertex, e0, n_el,
                                                model.D_ox_cm2_s, model.D_red_cm2_s)  # fmt: skip
            # A three-segment series is calibrated on the same path, shifted as the window.
            v2 = (window[0] + n_el * (wave.E_vertex2 - wave.E_start)
                  if wave.three_segment else None)  # fmt: skip
            with st.spinner("Simulating the working curve…"):
                est = deltaep_estimate(model, t["value"], t["dEp_V"], *window, v2)
            deltaep_report(model, est, true if true and math.isfinite(true) else None)
    signed = ["ip_f_A", "ip_r_A", "i_switch_A", "slope_A_s05", "intercept_A", "i_end_A",
              "cottrell_slope_A_s05", "disc_slope_A_s05", "disc_intercept_A"]  # fmt: skip
    shown = dsp.signed_columns(t, signed, disp)  # the CSV below keeps t, IUPAC
    shown.insert(0, name, shown.pop("value"))
    st.dataframe(shown, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.4g")
                                for c in shown.columns if c != "status"})  # fmt: skip
    if ca:
        st.caption(
            f"I against t^-½ by least squares over {series.CA_WINDOW}, A·s½ and A; "
            + (
                "cathodic positive on screen (reduction > 0), IUPAC in the CSV"
                if disp.sign < 0
                else "IUPAC sign (reduction < 0)"
            )
            + ". deviation = slope / Cottrell slope − 1."
        )
    else:
        st.caption(
            "First cycle. Forward peak from zero current. Reverse peak: "
            + (
                "from zero, the layer has no diffusion tail."
                if result.baseline == "zero"
                else "Nicholson's relation (1966), ipa/ipc = (ipa)₀/ipc + 0.485·(isp)₀/ipc + "
                "0.086; derived for EC (reversible transfer, then a chemical step) with kτ "
                "0.05–1.25, within 1–2 %; the E mechanism is its kτ → 0 end, where it reads "
                "1.00-1.04 as the switching potential moves 0.2-0.8 V past E⁰′. An estimate "
                "elsewhere."
            )
            + (
                " Currents in A, cathodic positive on screen; the CSV keeps IUPAC."
                if disp.sign < 0
                else ""
            )
        )
    man = series_manifest(model, electrode, wave, result, numerics)
    # In a pH series an RHE offset is evaluated at each run's pH
    run_pH = list(result.curves) if result.key == "pH" else None
    man["display"] = dsp.display_record(disp, model=model, run_pH=run_pH, **units_shown)
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button("CA lines (CSV)" if ca else "Peaks (CSV)", io.to_csv_bytes(t),
                       "series_ca_lines.csv" if ca else "series_peaks.csv", "text/csv")  # fmt: skip
    c2.download_button("Curves (CSV)", io.to_csv_bytes(result.curves_frame()), "series_curves.csv",
                       "text/csv")  # fmt: skip
    c3.download_button(
        "Manifest (JSON)",
        json.dumps(man, indent=2, ensure_ascii=False, default=float),
        "series_manifest.json",
        "application/json",
    )
    if result.curves:
        figures.download(
            c4, "Curves figure",
            figures.series_figure, (curves, x_col, name, disp),
            "series_curves", {**man["display"], "data": "series_curves.csv"}, key="fig_series",
        )  # fmt: skip
    # Soft Potato's notice under the series only if Soft Potato computed its runs
    softpotato_notice(provenance.cites_softpotato(man), "series")


# ------------------------------------------------------------------------ Anson
ANSON_PLOTS = {
    "intercept vs x (a layer converting whole: slope ±nFA against Γ)": (
        "intercept_C",
        "intercept_ref_C",
    ),
    "Γ_Anson vs x": ("Gamma_anson_mol_cm2", "Gamma_mol_cm2"),
    "slope vs x (solution: 2nFAc√(D/π))": ("slope_C_s05", "slope_ref_C_s05"),
}
ANSON_CAPTION = (
    "Anson's plot: the charge q(t) − q(0⁻) against t^½, a line least-squares fitted over "
    + series.ANSON_WINDOW
    + ". Its slope is 2nFAc√(D/π) (diffusion), its intercept Q_dl + nFAΓ (the double layer "
    "and the adsorbed layer, when the step converts it whole): Bard, Faulkner and White "
    "2022, eq. 6.6.2. Γ_Anson = ±(intercept − Q_dl)/nFA in mol cm⁻², signed so that the "
    "step's own direction is positive (a reduction's negative charge gives a positive Γ); "
    "this series runs without C_dl, so Q_dl = 0. Charges in C, IUPAC sign (a reduction is "
    "negative), on screen and in the CSV."
)


def _value_names(values) -> dict:
    """Legend name of each value: 4 significant digits, or the full repr where two values
    would share one (they merged into one trace)."""
    short = {v: f"{v:.4g}" for v in values}
    if len(set(short.values())) == len(short):
        return short
    return {v: repr(float(v)) for v in values}


def anson_curves_frame(result, points: int = SERIES_CURVE_POINTS) -> pd.DataFrame:
    """q against t^½ of every value (the t = 0 sample left out, as the fit), its fitted
    line over the window, the line's extrapolation to t^½ = 0 and the expected intercept:
    x, y, value and what each point is."""
    frames = []
    t = result.table.set_index("value")
    names = _value_names(sorted(result.curves))
    for v, c in sorted(result.curves.items()):
        c = c.iloc[1:]
        c = c.iloc[:: len(c) // points + 1]
        name = names[v]
        frames.append(pd.DataFrame({"x": np.sqrt(c["time_s"].to_numpy()),
                                    "y": c["charge_C"].to_numpy(), "value": name,
                                    "what": "simulated"}))  # fmt: skip
        row = t.loc[v]
        if np.isfinite(row["slope_C_s05"]):
            lo, hi = math.sqrt(row["t_min_s"]), math.sqrt(row["t_max_s"])
            for what, x in (("fitted line", np.array([lo, hi])),
                            ("extrapolation", np.array([0.0, lo]))):  # fmt: skip
                y = row["intercept_C"] + row["slope_C_s05"] * x
                frames.append(pd.DataFrame({"x": x, "y": y, "value": name, "what": what}))
        if np.isfinite(row["intercept_ref_C"]):
            frames.append(pd.DataFrame({"x": [0.0], "y": [row["intercept_ref_C"]],
                                        "value": name, "what": "expected intercept"}))  # fmt: skip
    if not frames:
        return pd.DataFrame(columns=["x", "y", "value", "what"])
    return pd.concat(frames, ignore_index=True)


def anson_chart(frame: pd.DataFrame, name: str) -> alt.Chart:
    """The q-against-t^½ figure: simulated charge as lines, the fitted line dashed over its
    window, its extrapolation to t^½ = 0 dotted, the expected intercept as a diamond there;
    one colour per value."""
    color = alt.Color("value:N", title=name, sort=None)
    base = alt.Chart(frame).encode(
        x=alt.X("x:Q", title="t^½ / s^½", **dsp.axis_kw(frame["x"])),
        y=alt.Y("y:Q", title="q / C", **dsp.axis_kw(frame["y"])),
        color=color,
    )
    sim = base.transform_filter(alt.datum.what == "simulated").mark_line()
    fit = base.transform_filter(alt.datum.what == "fitted line").mark_line(strokeDash=[6, 4])
    ext = base.transform_filter(alt.datum.what == "extrapolation").mark_line(
        strokeDash=[1, 3])  # fmt: skip
    ref = base.transform_filter(alt.datum.what == "expected intercept").mark_point(
        shape="diamond", size=90, filled=True)  # fmt: skip
    return (sim + fit + ext + ref).properties(height=320).interactive()


def show_anson(model, electrode: Electrode, wave: Waveform, result,
               numerics: Numerics = Numerics()) -> None:  # fmt: skip
    """A chronocoulometry series: the q-against-t^½ figure with each value's
    fitted line and expected intercept, one diagnostic against x, the Anson table, exports."""
    t = result.table
    name = series_label(result.key, model)
    left, right = st.columns([3, 2])
    frame = anson_curves_frame(result)
    if frame.empty:
        left.caption("No charge to plot.")
    else:
        left.altair_chart(anson_chart(frame, name), width="stretch")
        left.caption("Solid: simulated q. Dashed: the fitted line, over its window; "
                     "dotted: its extrapolation to t^½ = 0. Diamond: the expected "
                     "intercept, Q_dl + the layer's charge at equilibrium.")  # fmt: skip
    with right:
        choice = st.selectbox("Diagnostic plot", list(ANSON_PLOTS),
                              key=f"series_plot_anson_{result.key}")  # fmt: skip
        col, ref_col = ANSON_PLOTS[choice]
        pts = pd.concat([
            pd.DataFrame({"x": t["value"], "y": t[col], "series": "Anson"}),
            pd.DataFrame({"x": t["value"], "y": t[ref_col], "series": "input / closed form"}),
        ], ignore_index=True)  # fmt: skip
        pts = pts[np.isfinite(pts["x"].astype(float)) & np.isfinite(pts["y"].astype(float))]
        if pts.empty:
            st.caption("Nothing to plot.")
        else:
            st.altair_chart(diagnostic_chart(pts, name, choice.split(" vs ")[0], False),
                            width="stretch")  # fmt: skip
        own = pts[pts["series"] == "Anson"]
        if (lf := series.line_fit(own["x"], own["y"])) is not None:
            st.caption(f"Anson values, least-squares line ({lf.n} points, SI units): "
                       f"slope {lf.slope:.4g}, intercept {lf.intercept:.4g}, "
                       f"R² {lf.r2:.5f}.")  # fmt: skip
        for what, c in (("Γ_Anson/Γ − 1", "deviation_Gamma"), ("D_Anson/D − 1", "deviation_D")):
            dev = t[c].abs()
            if dev.notna().any():
                st.caption(f"Largest |{what}|: {dev.max():.3%}.")
        flagged = t["status"].astype(str).str.startswith("window too short").sum()
        if flagged:
            st.warning(f"{flagged} of {len(t)} values: window too short, either starting "
                       "before 5 relaxation times of the layer (or of R_u·C_dl) or leaving "
                       "too much of the relaxation for the line to extrapolate; their "
                       "intercepts fall short. Each row's `status` says which.")  # fmt: skip
    shown = t.copy()
    shown.insert(0, name, shown.pop("value"))
    st.dataframe(shown, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.4g")
                                for c in shown.columns if c != "status"})  # fmt: skip
    st.caption(ANSON_CAPTION)
    man = series_manifest(model, electrode, wave, result, numerics)
    man["display"] = dsp.display_record(dsp.settings(), model=model)
    c1, c2, c3 = st.columns(3)
    c1.download_button("Anson lines (CSV)", io.to_csv_bytes(t), "series_anson_lines.csv",
                       "text/csv")  # fmt: skip
    c2.download_button("Curves (CSV)", io.to_csv_bytes(result.curves_frame()), "series_curves.csv",
                       "text/csv")  # fmt: skip
    c3.download_button("Manifest (JSON)",
                       json.dumps(man, indent=2, ensure_ascii=False, default=float),
                       "series_manifest.json", "application/json")  # fmt: skip
    softpotato_notice(provenance.cites_softpotato(man), "series")


# ------------------------------------------------------------------------ DPV, SWV
QR_PLOT = "Δi_p/f vs log f (quasi-reversible maximum)"
PULSE_SIGNED = ["ip_A", "ip_return_A", "ip_faradaic_A", "ip_faradaic_return_A",
                "background_A", "background_return_A"]  # fmt: skip
PULSE_CAPTION = (
    "Each row read by the pulse peak reader (manual §3.2): E_p, i_p and the full width at "
    "half height W½ of the datum (DPV δi, SWV Δi) above a line drawn between two automatic "
    "windows, on the first sweep and, for a cyclic SWV, its return (the _return columns). "
    "ip_faradaic_A is the same reading on the faradaic datum alone; background_A the "
    "capacitive datum under it and signal_to_background their ratio. This tab runs without "
    "C_dl, as Simulate's pulses do, so background_A is 0 here: a C_dl series runs from a "
    "script (echemlab.api.run_series, Cdl_uF)."
)


def pulse_series_plots(key: str, technique: str, table: pd.DataFrame) -> dict:
    """Diagnostic plots of a DPV or SWV series: name -> (x transform, y quantity, fit);
    the quasi-reversible maximum first on an SWV frequency series, the background plots
    only when a row has a capacitive datum."""
    plots = {}
    if technique == "SWV" and key == series.FREQUENCY:
        plots[QR_PLOT] = ("log", "ipf", "none")
    plots |= {
        "|i_p| vs x (calibration: a line through zero in c)": ("x", "ip", "line"),
        "log|i_p| vs log x": ("log", "logip", "line"),
        "E_p vs x": ("x", "Ep", "none"),
        "W½ vs x": ("x", "W", "none"),
    }
    if table["background_A"].fillna(0).ne(0).any():
        plots["|i_p| faradaic and |background| vs x"] = ("x", "bg", "none")
        plots["signal/background vs x"] = ("x", "sb", "none")
    return plots


def pulse_plot_frame(result, x_tf: str, y_q: str) -> pd.DataFrame:
    """Long table (x, y, series) of a pulse series' diagnostic plot, in SI units: the first
    sweep ("out") and a cyclic SWV's return ("return")."""
    t = result.table
    x = t["value"].to_numpy(float)
    xt = {"x": x, "log": np.log10(np.where(x > 0, x, np.nan))}[x_tf]
    cols = {
        "ip": {"out": t["ip_A"].abs(), "return": t["ip_return_A"].abs()},
        "logip": {"out": np.log10(t["ip_A"].abs()), "return": np.log10(t["ip_return_A"].abs())},
        "Ep": {"out": t["Ep_V"], "return": t["Ep_return_V"]},
        "W": {"out": t["W_half_V"], "return": t["W_half_return_V"]},
        "ipf": {"out": t["ip_A"].abs() / t["value"], "return": t["ip_return_A"].abs() / t["value"]},
        "bg": {"faradaic i_p": t["ip_faradaic_A"].abs(), "background": t["background_A"].abs()},
        "sb": {"signal/background": t["signal_to_background"]},
    }[y_q]
    frames = [pd.DataFrame({"x": xt, "y": np.asarray(v, float), "series": k})
              for k, v in cols.items()]  # fmt: skip
    df = pd.concat(frames, ignore_index=True)
    return df[np.isfinite(df["x"]) & np.isfinite(df["y"])]


def pulse_curves_frame(result, wave: Waveform) -> pd.DataFrame:
    """The curves as plotted: the datum against x, a stacked SWV rebuilt to Δi."""
    frames = []
    for v, c in result.curves.items():
        _, w = series.apply(None, wave, result.key, v) if result.key.startswith("W.") else (
            None, wave)  # fmt: skip
        x, d = pulse_peaks.datum_of(c["potential_V"], c["current_A"], w)
        frames.append(pd.DataFrame({"value": v, "time_s": np.arange(x.size, dtype=float),
                                    "potential_V": x, "current_A": d}))  # fmt: skip
    if not frames:
        return pd.DataFrame(columns=["value", "time_s", "potential_V", "current_A"])
    return pd.concat(frames, ignore_index=True)


# Above this fraction of the layer already converted at E_start the caption says so (1 %:
# 0.12 V from E⁰′ at n = 1, 25 °C)
QR_START_CONVERTED = 0.01


def qr_ks_applies(model) -> bool:
    """True when Lovrić's κ_max (a Butler–Volmer couple on a Langmuir layer, no ohmic drop)
    describes the model: one couple, finite k_s, no square, film, interactions, E⁰′
    dispersion, Marcus kinetics or R_u (deltaep_kind's surface case, plus R_u = 0)."""
    if not isinstance(model, SurfaceModel) or len(model.couples) != 1:
        return False
    c = model.couples[0]
    return (model.square is None and model.tau_film_s is None and not model.has_interactions
            and model.sigma_E0_V == 0 and not c.marcus and math.isfinite(c.ks_s)
            and model.Ru_ohm == 0)  # fmt: skip


def qr_caption(model, wave: Waveform, result) -> str | None:
    """The quasi-reversible maximum read on an SWV frequency series (series.qr_maximum),
    and on a one-couple layer at a tabulated α and nE_sw the k_s it implies (Lovrić)."""
    top = series.qr_maximum(result.table["value"], result.table["ip_A"])
    if top is None:
        return ("No maximum inside the range (the largest Δi_p/f is at an end, or fewer than "
                "three peaks): widen the frequencies around k_s.")  # fmt: skip
    text = (f"Quasi-reversible maximum at f_max = {top['f_max_Hz']:.4g} Hz (parabola in log f "
            "through the largest Δi_p/f and its neighbours).")  # fmt: skip
    if not qr_ks_applies(model):
        return text + (" k_s = κ_max·f_max (Lovrić 2010, Table II.3.3) is given for one "
                       "Butler–Volmer couple on a Langmuir layer only: no square scheme, "
                       "film, interactions, E⁰′ dispersion, Marcus kinetics or R_u.")  # fmt: skip
    c = model.couples[0]
    s = wave.pulse.direction(wave.E_start)  # Lovrić's table is for a reduction (s < 0)
    k = series.kappa_max(c.alpha, c.n * wave.pulse.amplitude_V, s)
    row = series.kappa_row(c.alpha, s)
    if s < 0:
        why = "reductive scan, as in the table"
    elif abs(row - c.alpha) < 1e-9:  # α 0.5: the mirrored row is the same one
        why = "oxidative scan; at α 0.5 the mirrored row 1 − α is the same row"
    else:
        why = (f"oxidative scan: the table is for a reduction, and an oxidation at α "
               f"{c.alpha:g} is a reduction at 1 − α")  # fmt: skip
    if k is None:
        text += (" κ_max = k_s/f_max is tabulated (Lovrić 2010, Table II.3.3) for α 0.1-0.9 "
                 f"and nE_sw 15, 25, 30, 40, 50 mV only: this couple would need row α "
                 f"{row:g} ({why}), which the table does not have.")  # fmt: skip
    else:
        text += (f" With κ_max = {k:g} (row α {row:g}, {why}; nE_sw "
                 f"{c.n * wave.pulse.amplitude_V * 1e3:g} mV; Lovrić 2010, Table II.3.3), "
                 f"k_s = κ_max·f_max = {k * top['f_max_Hz']:.4g} s⁻¹; this model's k_s is "
                 f"{c.ks_s:g} s⁻¹. The table carries its book's step scheme: at α 0.5, "
                 "nE_sw 50 mV and 5 mV steps the exact layer peaks 2-5 % lower in κ "
                 "(manual §6.9); other settings have no measured bound.")  # fmt: skip
    return text + (qr_start_note(model, wave) if k is not None else "")


def qr_start_note(model, wave: Waveform) -> str:
    """A note when the layer starts partly converted: it starts at equilibrium at E_start,
    Lovrić's table starts it fully oxidised (fully reduced on an oxidative scan)."""
    c = model.couples[0]
    s = wave.pulse.direction(wave.E_start)
    # x = nf·(distance of E_start from E0′ on the side the scan starts from); the fraction
    # already in the scan's product form is the Nernst (Langmuir) 1/(1 + e^x)
    x = -s * c.n * FARADAY / (GAS_CONSTANT * model.T_K) * (wave.E_start - c.E0)
    done = 0.5 * (1.0 - math.tanh(0.5 * x))  # 1/(1 + e^x) without overflow
    if done <= QR_START_CONVERTED:
        return ""
    return (
        f" At E_start the layer is already {100 * done:.3g} % "
        f"{'reduced' if s < 0 else 'oxidised'} (it starts at equilibrium there); the "
        f"table assumes none: start the scan further from E⁰′ ({c.E0:g} V)."
    )


def show_pulse_series(model, electrode: Electrode, wave: Waveform, result,
                      numerics: Numerics = Numerics()) -> None:  # fmt: skip
    """A DPV or SWV series: the curves, the peak table, a diagnostic plot of the peak
    against the swept key (on an SWV frequency series Δi_p/f against log f), exports."""
    key, t = result.key, result.table
    name = series_label(key, model)
    disp, units_shown = dsp.settings(), {}
    curves = pulse_curves_frame(result, wave)
    left, right = st.columns([3, 2])
    if not curves.empty:
        thin, unit, order = series_screen_frame(curves, name, disp)
        units_shown["current"] = unit
        left.altair_chart(curves_chart(thin, "potential_V", name, order, unit, disp,
                                       tick_values(curves, "potential_V")),
                          width="stretch")  # fmt: skip
    with right:
        plots = pulse_series_plots(key, result.technique, t)
        choice = st.selectbox("Diagnostic plot", list(plots), key=f"series_plot_pulse_{key}")
        x_tf, y_q, fit_kind = plots[choice]
        pts = pulse_plot_frame(result, x_tf, y_q)
        y_title = choice.split(" vs ")[0]
        if pts.empty:
            st.caption("No peaks to plot.")
        else:
            plotted, y_title = pulse_display(pts, y_q, y_title, disp)
            units_shown["diagnostic_y"] = y_title
            x_title = "log f / Hz" if y_q == "ipf" else choice.split(" vs ")[1].split(" (")[0]
            st.altair_chart(diagnostic_chart(plotted, x_title, y_title, False),
                            width="stretch")  # fmt: skip
        out = pts[pts["series"] == "out"]
        if fit_kind == "line" and (lf := series.line_fit(out["x"], out["y"])) is not None:
            st.caption(
                f"First sweep's peaks, least-squares line ({lf.n} points, SI units): "
                f"slope {lf.slope:.4g}, intercept {lf.intercept:.4g}, R² {lf.r2:.5f}."
            )
        if y_q == "ipf" and (text := qr_caption(model, wave, result)):
            st.caption(text)
    shown = dsp.signed_columns(t, PULSE_SIGNED, disp)  # the CSV below keeps t, IUPAC
    shown.insert(0, name, shown.pop("value"))
    st.dataframe(shown, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.4g")
                                for c in shown.columns if c != "status"})  # fmt: skip
    st.caption(PULSE_CAPTION + (" Currents in A, cathodic positive on screen; the CSV keeps "
                                "IUPAC." if disp.sign < 0 else ""))  # fmt: skip
    man = series_manifest(model, electrode, wave, result, numerics)
    man["display"] = dsp.display_record(disp, model=model, **units_shown)
    c1, c2, c3, c4 = st.columns(4)
    c1.download_button("Peaks (CSV)", io.to_csv_bytes(t), "series_peaks.csv", "text/csv")
    c2.download_button("Curves (CSV)", io.to_csv_bytes(result.curves_frame()),
                       "series_curves.csv", "text/csv")  # fmt: skip
    c3.download_button("Manifest (JSON)", json.dumps(man, indent=2, ensure_ascii=False,
                                                     default=float),
                       "series_manifest.json", "application/json")  # fmt: skip
    if result.curves:
        figures.download(
            c4, "Curves figure", figures.series_figure, (curves, "potential_V", name, disp),
            "series_curves", {**man["display"], "data": "series_curves.csv"}, key="fig_series",
        )  # fmt: skip
    softpotato_notice(provenance.cites_softpotato(man), "series")


def pulse_display(pts: pd.DataFrame, y_q: str, title: str, shown: dsp.Display):
    """A pulse diagnostic's points in one SI prefix and its y title: |i_p| and the
    background in A, Δi_p/f in A s; potentials, widths, logarithms and ratios as they are."""
    if y_q == "Ep":
        return pts, dsp.potential_title(shown, "E_p")
    if y_q == "W":
        return pts, "W½ / V"
    unit_of = {"ip": "A", "bg": "A", "ipf": "A·s"}
    if y_q not in unit_of:
        return pts, title
    unit, factor = dsp.si_scale(pts["y"], unit_of[y_q])
    return pts.assign(y=pts["y"] / factor), f"{title} / {unit}"
