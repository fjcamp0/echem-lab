"""Step 2 of Fit data: suggested fit start values from the peak diagnostics.

A table (parameter, current start, suggested value, source) built by echemlab.start_values
from the peak table of the same step; *Read k⁰ / k_s from ΔE_p* runs the working curve for
the rate constant; *Refine νGθ_T and k_s by simulation* sharpens a Frumkin layer's phase
reading; *Use as fit start* writes the ticked rows into the model's start values (the
sidebar fields, or the mechanism builder's E⁰). Never applied automatically. What was
applied, with its sources, is kept (APPLIED) for the session file and the fit manifest,
which records only the entries the fit actually started from.
"""

from __future__ import annotations

import math

import pandas as pd
import streamlit as st

from app_parts.sidebar import HELD
from echemlab import fit, peaks, start_values
from echemlab.mechanism import MechanismSpec
from echemlab.params import Chemistry, Electrode
from echemlab.surface import SurfaceModel

APPLIED = "fit_start_applied"  # [Suggestion.record()] applied, newest per key
ESTIMATES = "fit_start_estimates"  # (signature, rate_estimates output)
REFINED = "fit_start_refined"  # start_values.phase_refine output (it carries its own key)
NOTICE = "fit_start_notice"  # what the last Use as fit start did, said once
TABLE_KEY = "fit_start_table"

# Chemistry's fit names → the sidebar fields that hold their start value
SIMPLE_FIELDS = {"E0": ("sol_E0",), "D_cm2_s": ("sol_Dox", "sol_Dred"), "k0_cm_s": ("sol_k0",)}


def fields(model, key: str) -> tuple[str, ...]:
    """The sidebar widget keys a suggested key is written to (() for the builder)."""
    if isinstance(model, Chemistry):
        return SIMPLE_FIELDS[key]
    if isinstance(model, SurfaceModel):
        return (f"s_{key}",)
    return ()


def apply(model, chosen: list[dict]) -> None:
    """Button callback: write the chosen start values, before the widgets are drawn again.

    Sidebar fields take the value through session state (and sidebar.HELD, their copy).
    The builder's E⁰ goes into its mechanism, under new editor keys, so its tables restart
    from the mechanism with the new value (the way a loaded file enters them).
    """
    ss = st.session_state
    held = ss.setdefault(HELD, {})
    spec = model
    for rec in chosen:
        # one row can write several keys (νGθ_T: β and λ together)
        for key, value in start_values.updates(model, rec["key"], float(rec["value"])).items():
            keys = fields(model, key)
            for k in keys:
                ss[k] = held[k] = value
            if not keys and isinstance(spec, MechanismSpec):
                spec = spec.with_value(key, value)
    if isinstance(model, MechanismSpec) and spec is not model:
        ss["tpl"] = spec
        ss["tpl_version"] = ss.get("tpl_version", 0) + 1
        ss.pop("tables_base", None)
    kind = type(model).__name__  # the same key means another thing in another model kind
    kept = {r["key"]: r for r in ss.get(APPLIED) or [] if r.get("model") == kind}
    kept.update({r["key"]: {**r, "model": kind} for r in chosen})
    ss[APPLIED] = list(kept.values())
    ss[NOTICE] = "Fit start set from the diagnostics: " + ", ".join(
        f"{r['parameter']} = {r['value']:.4g}" for r in chosen
    )


def still_applied(model, electrode: Electrode) -> list[dict]:
    """The applied entries the model still starts from (a value edited since is dropped)."""
    out = []
    for rec in st.session_state.get(APPLIED) or []:
        if rec.get("model") and rec["model"] != type(model).__name__:
            continue  # applied to another model kind; a record
            # without a kind (hand-written session) is matched by its key alone
        now = start_values.current_value(model, rec["key"])
        if isinstance(model, Chemistry) and rec["key"] == "D_cm2_s":
            same = math.isclose(model.D_ox_cm2_s, rec["value"], rel_tol=1e-9) and math.isclose(
                model.D_red_cm2_s, rec["value"], rel_tol=1e-9
            )
        else:
            same = now is not None and math.isclose(now, rec["value"], rel_tol=1e-9, abs_tol=1e-15)
        if same:
            out.append(rec)
    return out


def range_warning(model, electrode: Electrode, key: str, value: float) -> str:
    """Outside the model's range, or the user's narrower search range: say so, never clip."""
    parts = start_values.updates(model, key, value)
    if len(parts) > 1 or key not in parts:  # a row that writes several keys: each checked
        return "; ".join(
            f"{k}: {w}" for k, x in parts.items() if (w := range_warning(model, electrode, k, x))
        )
    try:
        _, lo, hi, _ = fit.search_range(model, key, electrode)
    except (KeyError, ValueError):
        return ""
    if not lo <= value <= hi:
        return f"outside the model's range [{lo:.3g}, {hi:.3g}]: the fit refuses it"
    ss = st.session_state
    a, b = ss.get(f"lim_lo_{key}"), ss.get(f"lim_hi_{key}")
    if a is not None and b is not None and not a <= value <= b:
        return f"outside your search range [{a:.3g}, {b:.3g}]: widen it or the fit refuses"
    return ""


def windows(chosen: pd.DataFrame) -> dict[str, tuple]:
    """{file: (E_start, E_vertex, E_vertex2 or None)} from the waveform table."""
    out = {}
    for _, r in chosen.iterrows():
        v2 = r.get("E_vertex2 (V)")
        out[r["file"]] = (
            float(r["E_start (V)"]),
            float(r["E_vertex (V)"]),
            float(v2) if v2 is not None and pd.notna(v2) else None,
        )
    return out


def _signature(model, good: list[dict], wins: dict) -> str:
    """What the working-curve readings depend on (not the start values themselves)."""
    if isinstance(model, SurfaceModel):
        c = model.couples[0]
        # τ picks a film's working curve (thin, thick or none) and enters its k_s
        core = ("surface", c.n, c.alpha, model.T_K, model.tau_film_s)
    else:
        core = ("solution", getattr(model, "n", None), getattr(model, "alpha", None),
                getattr(model, "T_K", None))  # fmt: skip
    rows = [(r.get("file"), r.get("E_half_V"), r.get("dEp_V"), r.get("v_Vs")) for r in good]
    return repr((core, rows, sorted(wins.items())))


def estimates_only(rows: list[dict] | None) -> None:
    """Without a model: what the peaks give on their own, shown, never applied.

    Only E₁/₂'s median stands without a model: D needs n and the concentrations, k⁰ or k_s
    n and α, Γ n; E⁰'s D and pH corrections need the model too. So E⁰ is shown as the
    plain median E₁/₂, and *Use as fit start* waits for a model, which maps the values to
    its own parameters (Solution, Surface or Mixed) when one exists.
    """
    good, left = start_values.split_rows(rows)
    if good:
        value, how = start_values.e0_value(good, n=1)  # no correction: n does not enter
    else:
        value, how = None, start_values._why_none(left)
    table = pd.DataFrame([
        {"estimate": "E₁/₂ (V), median", "value": value, "source": how},
        {"estimate": "D, k⁰ or k_s, Γ", "value": None,
         "source": "need the model (n, concentrations, kinetics): complete it to see them"},
    ])  # fmt: skip
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={"value": st.column_config.NumberColumn(format="%.4g")})  # fmt: skip
    st.button(
        "Use as fit start", key="fit_start_use", disabled=True,
        help="Complete the model first: the values go into its own start values.",
    )  # fmt: skip


def peak_measure(ps):
    """ΔE_p of a simulated CV measured as the peak table measures the data (wave 1, first
    cycle, the same baselines, range and smoothing; no R_u correction: the layer has none)."""
    if ps is None:
        return None

    def measure(E, i, v):
        rows = peaks.measure_waves(E, i, v, ps.specs, ps.ranges, smooth_V=ps.smooth_V,
                                   pair=ps.pair)  # fmt: skip
        return float(rows[0].get("dEp_V", math.nan))

    return measure


def start_panel(model, electrode: Electrode, chosen: pd.DataFrame, rows: list[dict] | None,
                peak_settings=None):  # fmt: skip
    """The suggested-start expander of step 2, under the peak table (model None: the
    estimates the peaks give alone). peak_settings: the peak table's (PeakSettings),
    which a refinement by simulation measures its curves with."""
    ss = st.session_state
    if model is None:
        with st.expander("Suggested fit start values (from the peaks)", expanded=False):
            st.caption(
                "Starting values for the fit come from the peak table above once the model "
                "is complete: they are mapped to its own parameters. Meanwhile, the "
                "estimates that need no model."
            )
            estimates_only(rows)
        return
    with st.expander("Suggested fit start values (from the peaks)", expanded=False):
        st.caption(
            "Starting values read from the peak table above, for the fit of step 4: E⁰ from "
            "E₁/₂, D from the forward I_p against v^½ (Randles–Ševčík), k⁰ or k_s from ΔE_p "
            "(working curve), Γ from the forward charge, a Frumkin layer's νGθ_T past 2 "
            "from ΔE_p (phase transition; *Refine νGθ_T and k_s by simulation* sharpens it). "
            "Only first-cycle, wave-1 rows with "
            "a clean pair and no baseline warning count. Tick the rows to use and press "
            "*Use as fit start*: the values go into the sidebar (or the builder's E⁰), "
            "nothing is applied by itself. They are starting values, not results."
        )
        if NOTICE in ss:
            st.success(ss.pop(NOTICE))
        good, _ = start_values.split_rows(rows)
        wins = windows(chosen)
        sig = _signature(model, good, wins)
        stored = ss.get(ESTIMATES)
        estimates = stored[1] if stored is not None and stored[0] == sig else None
        refined = ss.get(REFINED)
        sugg = start_values.suggest(model, electrode, rows, estimates, refined=refined)
        # past νGθ_T = 2 the closed form's k_s runs 15-20 % high, outside the fit's basin:
        # simulated ΔE_p sharpens it, on a button (seconds)
        if start_values.refinable(sugg) and st.button(
            "Refine νGθ_T and k_s by simulation", key="fit_start_refine",
            help="Simulates each used file's ΔE_p with the layer alone (no diffusion) and "
            "corrects the closed-form reading until it stops moving (a few seconds).",
        ):  # fmt: skip
            with st.spinner("Simulating the layer's ΔE_p…"):
                refined = start_values.phase_refine(model, good, wins, peak_measure(peak_settings))
            ss[REFINED] = refined
            if "status" in refined:
                st.warning(refined["status"])
            sugg = start_values.suggest(model, electrode, rows, estimates, refined=refined)
        # only when a k⁰ or k_s row waits for the working curve (not for EC, Nernst, …)
        if any(x.source == start_values.READ_HINT for x in sugg) and st.button(
            "Read k⁰ / k_s from ΔE_p", key="fit_start_read",
            help="Reads each usable file's ΔE_p on the working curve for this n and α "
            "(simulated once per waveform; seconds to minutes).",
        ):  # fmt: skip
            with st.spinner("Simulating the working curve…"):
                estimates = start_values.rate_estimates(model, good, wins)
            ss[ESTIMATES] = (sig, estimates)
            sugg = start_values.suggest(model, electrode, rows, estimates, refined=refined)
        table = pd.DataFrame(
            [
                {
                    "use": s.value is not None,
                    "parameter": s.parameter,
                    "current start": start_values.current_value(model, s.key),
                    "suggested": s.value,
                    "source": s.source,
                    "warning": "" if s.value is None
                    else range_warning(model, electrode, s.key, s.value),
                }
                for s in sugg
            ]
        )  # fmt: skip
        edited = st.data_editor(
            # keyed by which rows have a value: ticks made for other rows do not carry over
            table, key=f"{TABLE_KEY}_{[(x.key, x.value is not None) for x in sugg]}",
            hide_index=True, width="stretch",
            disabled=[c for c in table.columns if c != "use"],
            column_config={
                "use": st.column_config.CheckboxColumn("use", help="Apply this row."),
                "current start": st.column_config.NumberColumn(format="%.4g"),
                "suggested": st.column_config.NumberColumn(format="%.4g"),
            },
        )  # fmt: skip
        ticked = {s.key for s, on in zip(sugg, edited["use"]) if on and s.value is not None}
        chosen_rows = start_values.resolve(model, electrode, rows, estimates, ticked, refined)
        records = [s.record() for s in chosen_rows]
        # what is applied follows the ticks: D unticked moves E⁰'s correction and k⁰
        shown = {x.key: x.value for x in sugg}
        moved = [
            x
            for x in chosen_rows
            if not math.isclose(x.value, shown.get(x.key) or 0.0, rel_tol=1e-9, abs_tol=1e-15)
        ]
        if moved:
            applied_as = ", ".join(f"{x.parameter} = {x.value:.4g}" for x in moved)
            st.info(f"Without the D row these are applied as: {applied_as} (sidebar D).")
        # the table warns per row; this says what Use as fit start would apply
        warned = [x.parameter for x in chosen_rows
                  if range_warning(model, electrode, x.key, x.value)]  # fmt: skip
        if warned:
            st.warning(
                "Outside a search range: " + ", ".join(warned) + ". Applied as shown (never "
                "clipped), the fit refuses it until the range or the value moves."
            )
        st.button(
            "Use as fit start", key="fit_start_use", disabled=not records,
            on_click=apply, args=(model, records),
            help="Writes the ticked values into the model's start values."
            if records else "Nothing to apply: no ticked row has a suggested value.",
        )  # fmt: skip
