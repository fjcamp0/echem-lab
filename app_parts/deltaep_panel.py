"""ΔE_p → k⁰ estimate (Nicholson / Laviron), shared by the Series and Fit tabs."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from echemlab import deltaep
from echemlab.params import Chemistry, Electrode
from echemlab.surface import SurfaceModel


def deltaep_kind(model, electrode: Electrode) -> str | None:
    """'solution' or 'surface' when ΔE_p identifies a rate constant for this model, else None.

    Solution: simple E mechanism, planar (Nicholson's ψ is for semi-infinite linear
    diffusion). Surface: one Butler–Volmer couple on a Langmuir layer (Laviron 1979).
    """
    if isinstance(model, Chemistry):
        planar = electrode.geometry == "planar"
        # Nicholson's working curve is Butler–Volmer; a Marcus model would be read
        # against the wrong curve, so its ΔE_p estimate is not offered.
        plain = model.mechanism == "E" and planar and model.kinetics != "marcus"
        return "solution" if plain else None
    if isinstance(model, SurfaceModel):
        c = model.couples[0]
        plain = (
            len(model.couples) == 1
            and model.square is None
            and model.tau_film_s is None
            and not model.has_interactions
            and model.sigma_E0_V == 0
            and not c.marcus
        )
        return "surface" if plain else None
    return None


def deltaep_estimate(
    model, rates, dEp, n_start: float, n_vertex: float, n_vertex2: float | None = None
) -> pd.DataFrame:
    """Per-scan-rate k⁰ (solution) or k_s (surface) from ΔE_p, with the model's n and α.

    n_vertex2: a three-segment scan's second vertex (same units), so the working curve
    follows the measured path; None for a two-segment scan.
    """
    if isinstance(model, SurfaceModel):
        c = model.couples[0]
        return deltaep.estimate_surface(
            rates, dEp, n=c.n, alpha=c.alpha, n_start=n_start, n_vertex=n_vertex,
            T_K=model.T_K, n_vertex2=n_vertex2,
        )  # fmt: skip
    return deltaep.estimate_solution(
        rates,
        dEp,
        n=model.n,
        alpha=model.alpha,
        D_ox_cm2_s=model.D_ox_cm2_s,
        D_red_cm2_s=model.D_red_cm2_s,
        n_start=n_start,
        n_vertex=n_vertex,
        n_vertex2=n_vertex2,
    )


def deltaep_report(model, table: pd.DataFrame, true_value: float | None = None) -> None:
    """Estimates table, their geometric mean, and what limits them."""
    surface_kind = isinstance(model, SurfaceModel)
    col = "k_s (s⁻¹)" if surface_kind else "k⁰ (cm/s)"
    mean, spread, n_ok = deltaep.summary(table, col)
    st.dataframe(table, hide_index=True, width="stretch",
                 column_config={c: st.column_config.NumberColumn(format="%.4g")
                                for c in table.columns if table[c].dtype.kind == "f"})  # fmt: skip
    if n_ok:
        text = f"{col.split(' ')[0]} = {mean:.3g} {col.split(' ', 1)[1][1:-1]}"
        text += f" (geometric mean of {n_ok}" + (f", ×/÷ {spread:.2f})" if n_ok > 1 else ")")
        if true_value:
            text += f"; model value {true_value:.3g}, ratio {mean / true_value:.3f}"
        st.success(text)
    bound = table[table["status"] == "lower bound"]
    if not bound.empty:
        st.caption(
            f"{len(bound)} scan rate(s) give a ΔE_p too close to the reversible value: "
            f"there {col.split(' ')[0]} is only known to exceed the value shown. Faster "
            "scan rates move ΔE_p into the informative range."
        )
    method = (
        "Laviron 1979: n·ΔE_p is a function of 1/m, m = (RT/F)(k_s/nv)"
        if surface_kind
        else "Nicholson 1965: n·ΔE_p is a function of ψ = γ^α·k⁰/(π·D_O·nFv/RT)^½, "
        "γ = (D_O/D_R)^½; Λ = √π·ψ is Matsuda and Ayabe's parameter (1955), whose value "
        "sets the regime"
    )
    st.caption(
        f"{method}. The working curve is simulated here for this α, n and window, not read "
        "from a printed table; it reproduces Nicholson's Table I within 1.4 mV and Laviron's "
        "Table 1 within 0.3 mV. Matsuda and Ayabe's limits were derived for a single "
        "sweep's forward peak and are applied to the CV by extension. Uncompensated "
        "resistance widens ΔE_p and reads as slower kinetics. On measured curves E - i·R_u "
        "removes about 80 % of that widening, not all (the drop also bends the sweep): when "
        "R_u·i_p is a sizeable part of ΔE_p, fit with R_u in the global fit instead."
    )
