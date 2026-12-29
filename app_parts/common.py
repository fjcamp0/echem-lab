"""Shared constants and parameter labels used across the app's tabs."""

from __future__ import annotations

import math
import re

import streamlit as st

from echemlab import fit
from echemlab.mechanism import SIMPLE_KEYS, from_chemistry
from echemlab.mixed import MixedModel
from echemlab.params import Chemistry
from echemlab.surface import SurfaceModel

CURRENT_UNITS = {"A": 1.0, "mA": 1e-3, "µA": 1e-6, "nA": 1e-9}


FIT_LABELS = {
    "k0_cm_s": "k⁰ (cm/s)",
    "alpha": "α",
    "lambda_eV": "λ (eV)",
    "D_cm2_s": "D (cm²/s, Ox = Red)",
    "E0": "E⁰′ (V)",
    "k_chem_s": "k_chem (s⁻¹)",
    "Cdl_uF": "C_dl (µF)",
    "CPE.alpha": "CPE exponent α",
    "Ru_ohm": "R_u (Ω)",
    "S.Ru_ohm": "R_u (Ω)",
    "c_mM": "Analyte concentration (mM)",
    "S.c_mM": "Analyte concentration (mM)",
    "area_mm2": "Electrode area (mm²)",
    "E.area_mm2": "Electrode area (mm²)",
    # the cell's R_u law and R_p (elements.CELL_KEYS; the sidebar's cell group)
    "Ru.R_red": "R_u law: R_red (Ω)",
    "Ru.R_ox": "R_u law: R_ox (Ω)",
    "Ru.E_s": "R_u law: E_s (V)",
    "Ru.w": "R_u law: w (V)",
    "R_p": "R_p, parallel resistance (Ω)",
}


CUSTOM = "Custom (builder)"


SOLUTION_KINETICS = {
    "nernst": "Nernstian",
    "butler_volmer": "Butler–Volmer",
    "marcus": "Marcus–Hush–Chidsey",
}


_ATTR_LABEL = {
    "E0": "E⁰ (V)",
    "k0": "k⁰ (cm/s)",
    "alpha": "α",
    "lambda_eV": "λ (eV)",
    "k": "k",
    "kb": "k_b (s⁻¹)",
    "pKa": "pKa",
}


# The model kind, not the engine (the native engine also runs Solution models; the
# sidebar's Engine chooses). Sessions saved before 1.2 name it by its old label (OLD_KINDS).
SOLUTION = "Solution"
OLD_KINDS = {"Solution (Soft Potato)": SOLUTION}


SURFACE = "Surface-confined"


MIXED = "Mixed surface–solution"

# How the mechanism is defined, chosen above the page beside the model kind. Here,
# not in text_mode.py, so the sidebar and the session read them without an import cycle.
TEXT, TABLES = "Text", "Tables"
MECH_MODES = (TEXT, TABLES)
MODE_KEY = "mech_mode"  # the control's widget key
MODE_LAST = "mech_mode_last"  # the mode of the last run (kept while the control is not drawn)
KIND_PENDING = "model_kind_from_text"  # the kind a text asks for, applied before the control
# Why this run's model is incomplete or invalid, said by the form or text that found it;
# Fit data shows it on its blocked steps 3-5 (its steps 1-2 need no model)
MODEL_PROBLEM = "model_problem"
PROBLEM_CHARS = 160  # one line of a step header; the form above lists everything


def note_problem(problems: list[str]) -> None:
    """Record the first of a form's problems (and how many more) for Fit data's message."""
    items = [str(p).strip().rstrip(".") for p in problems if str(p).strip()]
    if not items:
        return
    more = len(items) - 1
    first = items[0] if len(items[0]) <= PROBLEM_CHARS else items[0][: PROBLEM_CHARS - 1] + "…"
    st.session_state[MODEL_PROBLEM] = first + (f" (and {more} more, listed above)" if more else "")


def model_kind(model) -> str:
    """The sidebar's model kind of a model object (SOLUTION, SURFACE or MIXED)."""
    if isinstance(model, MixedModel):
        return MIXED
    return SURFACE if isinstance(model, SurfaceModel) else SOLUTION


# Mixed-model keys outside the two sides' own (mixed.MixedModel.param_keys).
MIXED_LABELS = {
    "S.Gamma_max": "Γ_max, site density (mol/cm²)",
    "k_ads": "k_ads (M⁻¹ s⁻¹)",
    "k_des": "k_des (s⁻¹)",  # a film's release too: on Γ_T0·x_j at its outer face
    # a dissolution of a solid state (mixed.Dissolution)
    "k_dis": "k_dis (cm/s)",
    "S0": "S₀, solubility (mM)",
    "Ksp": "Ksp (M^(1+ν))",
}


# Surface regimes offered in the form. Each maps to the non-ideality it switches on; the
# fields shown are then the param_keys() of a model built in that regime (see
# surface_form), so the form never asks for a value the regime ignores.
SURFACE_REGIMES = {
    "Langmuir layer": "layer",
    "Frumkin interactions (one couple)": "frumkin",
    "Gaussian E⁰′ dispersion": "dispersion",
    "Finite film (Aoki)": "film",
    "1e⁻/1H⁺ square scheme (Laviron 1980)": "square",
}
# The film took Butler–Volmer and Marcus kinetics, so its label lost "Nernstian".
# Sessions saved before name it by the old label; the kinetics is its own field (s_kinetics),
# which those sessions hold as "nernst", so the film they restore is the same film.
OLD_REGIMES = {"Finite film (Aoki, Nernstian)": "Finite film (Aoki)"}


SQUARE_LABELS = {
    "pKa_ox": "pKa of HOx",
    "pKa_red": "pKa of HRed",
    "ks": "k_s of HOx/HRed (s⁻¹)",
    "alpha": "α of HOx/HRed",
    "kH_ox": "k_H, Ox + H⁺ → HOx (M⁻¹ s⁻¹)",
    "kH_red": "k_H, Red + H⁺ → HRed (M⁻¹ s⁻¹)",
}


SURFACE_LABELS = {
    "Gamma": "Γ_T (mol/cm²)",
    "sigma_E0": "σ(E⁰′) (V)",
    "beta": "β·θ_T",
    "gamma": "γ·θ_T",
    "lambda": "λ·θ_T",
    "mu": "μ·θ_T",
    "tau_film": "τ = d²/D_ct (s)",
    "E0": "E⁰′ (V)",
    "ks": "k_s (s⁻¹)",
    "alpha": "α",
    "lambda_eV": "λ, reorganisation energy (eV)",
    "Ru_ohm": "R_u, uncompensated resistance (Ω)",
}


SURFACE_KINETICS = {
    "nernst": "Nernstian",
    "butler_volmer": "Butler–Volmer (finite k_s)",
    "marcus": "Marcus–Hush–Chidsey (finite k_s, λ)",
}


def label(key: str, surface_model: bool = False) -> str:
    """Readable name of a fit parameter: simple ('k0_cm_s'), general or surface ('ET1.ks'),
    or a mixed model's namespaced key ('sol.ET1.k0', 'ads.ET1.ks', 'X1.k_des')."""
    if key in FIT_LABELS:
        return FIT_LABELS[key]
    if key.startswith("CPE.Q_uF["):  # a CPE's projected Q in progress reports
        return f"CPE Q of {key[len('CPE.Q_uF[') : -1]} (µF s^(α−1))"
    # Mixed-model keys carry their side in the name, whatever surface_model says.
    if key.startswith("sol."):
        return "solution: " + label(key[4:])
    if key.startswith("ads."):
        if key == "ads.S.Gamma":
            return "layer: Γ_T at the start (mol/cm²)"
        if key == "ads.S.tau_film":  # only a film has it
            return "film: τ = d²/D_ct (s)"
        return "layer: " + label(key[4:], surface_model=True)
    if key in MIXED_LABELS:
        return MIXED_LABELS[key]
    if m := re.fullmatch(r"X(\d+)\.(k_ads|k_des)", key):
        return f"exchange X{m[1]} {MIXED_LABELS[m[2]]}"
    if m := re.fullmatch(r"X(\d+)\.(k_dis|S0|Ksp)", key):
        return f"dissolution X{m[1]} {MIXED_LABELS[m[2]]}"
    if surface_model:
        if key.startswith("Cdl_uF["):  # per-file C_dl behind R_u: "Cdl_uF[2: file.csv]"
            return f"C_dl of {key[len('Cdl_uF[') : -1]} (µF)"
        step, _, attr = key.partition(".")
        if step == "SQ":
            return SQUARE_LABELS.get(attr, attr)
        name = SURFACE_LABELS.get(attr, attr)
        return name if step == "S" else f"couple {step[2:]} {name}"
    if key.startswith("Cdl_uF["):  # per-file C_dl behind R_u, as on the surface
        return f"C_dl of {key[len('Cdl_uF[') : -1]} (µF)"
    step, _, attr = key.partition(".")
    if step == "D":
        return "D, all species (cm²/s)" if attr == "all" else f"D of {attr} (cm²/s)"
    return f"{step} {_ATTR_LABEL.get(attr, attr)}"


def fixed_values(chem, options: list[str], names: list[str], surface_model: bool,
                 electrode=None) -> list[str]:  # fmt: skip
    """'label = value' for each fittable parameter left out of the fit, as it will be held."""
    if isinstance(chem, Chemistry):
        spec, keys = from_chemistry(chem), SIMPLE_KEYS
    else:
        spec, keys = chem, {}
    out = []
    for k in options:
        if k in names or k in (fit.CAPACITANCE, "CPE.alpha"):  # α: step 3 shows it
            continue
        key = keys.get(k, k)
        if key == fit.AREA_KEY:  # the electrode's, not the model's
            if electrode is not None:
                out.append(f"{label(k, surface_model=surface_model)} = {electrode.area_mm2:.4g}")
            continue
        try:
            v = spec.get(key)
        except (KeyError, ValueError, AttributeError):
            continue
        if v is not None and math.isfinite(v):
            out.append(f"{label(k, surface_model=surface_model)} = {v:.4g}")
    return out
