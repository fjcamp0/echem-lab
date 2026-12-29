"""Reference electrodes: offsets against SHE and conversion of potentials between them.

The app's *working reference* is what the user's files and typed potentials are against.
Changing it relabels; it never shifts a number already typed or loaded. Potentials that
arrive with a *different declared* reference (a mechanism file's `reference` key) are
converted once, on load, by `rebase_mechanism`, which says what it did.

Offsets are the potential of the reference electrode against SHE, so that
E(vs B) = E(vs A) + offset(A) - offset(B). Three kinds:

- SHE: 0 V by definition (a_H⁺ = 1, p_H₂ = 1 bar), pH-independent.
- RHE: the hydrogen electrode in the working solution, -(ln10·RT/F)·pH against SHE (the
  Nernst equation of 2H⁺ + 2e⁻ ⇌ H₂ at p_H₂ = 1 bar). It needs a pH and a temperature, and
  it is evaluated at the pH each potential refers to: a mechanism's E⁰ at its pH_ref, a run
  at that run's pH (MechanismSpec.at_pH, SurfaceModel.at_pH add the matching term).
- Custom: a label, with an offset the user gives; left empty there is no conversion (and
  never 0 V: 0 V against SHE is SHE).

- Tabulated (`TABULATED`): SCE, Ag/AgCl (saturated and 3 M KCl) and Hg/Hg₂SO₄ (saturated
  K₂SO₄), each read from Table 4.1 of Smith and Stevenson's chapter "Reference Electrodes"
  (ch. 4, pp. 73–110) in Zoski's *Handbook of Electrochemistry*, Elsevier, 2007, never
  typed from memory. That chapter tabulates no potential for Ag/AgCl in 3.5 M KCl, and
  gives Hg/HgO only as its standard potential under a "1 M NaOH" label that looks doubtful:
  both stay Custom.

Conversion is good to a few mV, not exact: the liquid-junction potential and the
temperature drift of the reference are not modelled (offsets are at 25 °C; `dE_dT_V_K`
records the chapter's drift, SCE −0.661 mV/K, but nothing applies it).

Inputs:  reference names, offsets in V vs SHE, pH, temperature in K.
Outputs: offsets, converted potentials, and a converted MechanismSpec with a note.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

FARADAY = 96485.33212  # C mol⁻¹
GAS_CONSTANT = 8.314462618  # J mol⁻¹ K⁻¹
T_25C = 298.15  # K: the solution models' fixed temperature (mechanism.F_RT_25C)

SHE = "SHE"
RHE = "RHE"
CUSTOM = "Custom"


@dataclass(frozen=True)
class Tabulated:
    """A reference electrode with a fixed offset from a published table."""

    offset_V: float  # vs SHE at 25 °C
    source: str  # citation, with table and page
    dE_dT_V_K: float | None = None  # temperature coefficient, when the source gives one


# Name → offset from Table 4.1 of Smith and Stevenson, "Reference Electrodes", ch. 4 (pp. 73–110) in
# Zoski (ed.), Handbook of Electrochemistry, Elsevier, 2007; an entry without a published
# table would be a constant typed from memory. SCE means saturated KCl in that table.
# dE/dT only where the chapter gives one for that electrode: Table 4.14's Ag|AgCl
# polynomial is the standard (unit-activity) electrode and its MSRE slope looks misprinted,
# so neither is attached.
TABULATED: dict[str, Tabulated] = {
    "SCE": Tabulated(
        0.241,
        (
            "Smith & Stevenson, ch. 4 in Zoski (ed.), Handbook of Electrochemistry, "
            "Elsevier 2007, Table 4.1, p. 75 (sat. KCl); dE/dT Table 4.14, p. 108"
        ),
        -6.61e-4,
    ),
    "Ag/AgCl (sat. KCl)": Tabulated(
        0.197,
        "Smith & Stevenson, ch. 4 in Zoski (ed.), Handbook of Electrochemistry, "
        "Elsevier 2007, Table 4.1, p. 75",
    ),
    "Ag/AgCl (3 M KCl)": Tabulated(
        0.209,
        "Smith & Stevenson, ch. 4 in Zoski (ed.), Handbook of Electrochemistry, "
        "Elsevier 2007, Table 4.1, p. 75",
    ),
    "Hg/Hg₂SO₄ (sat. K₂SO₄)": Tabulated(
        0.640,
        "Smith & Stevenson, ch. 4 in Zoski (ed.), Handbook of Electrochemistry, "
        "Elsevier 2007, Table 4.1, p. 75",
    ),
}

# What the selector offers, in this order; Custom last.
CHOICES: tuple[str, ...] = (SHE, *TABULATED, RHE, CUSTOM)

SOURCES = {
    SHE: "definition (a_H⁺ = 1, p_H₂ = 1 bar): 0 V",
    RHE: "Nernst equation of 2H⁺ + 2e⁻ ⇌ H₂ at p_H₂ = 1 bar: -(ln10·RT/F)·pH vs SHE",
}

# What every conversion note and the help text say about accuracy.
LIMITS = (
    "Conversion is good to a few mV, not exact: the liquid-junction potential and the "
    "temperature drift of the reference electrode are not modelled (tabulated offsets are "
    "at 25 °C; SCE drifts about −0.66 mV/K)."
)


def nernst_slope(T_K: float = T_25C) -> float:
    """ln10·RT/F in V per pH unit: 59.16 mV at 25 °C."""
    return math.log(10.0) * GAS_CONSTANT * T_K / FARADAY


def _key(name: str | None) -> str:
    """Comparison form of a reference name: stripped, case-folded."""
    return (name or "").strip().casefold()


def same(a: str | None, b: str | None) -> bool:
    """True when two reference names are the same electrode (case and spaces ignored)."""
    return _key(a) == _key(b)


def is_rhe(name: str | None) -> bool:
    """True for the reversible hydrogen electrode."""
    return same(name, RHE)


@dataclass(frozen=True)
class Working:
    """The app's working reference: its name and, for Custom, the offset the user gave.

    name: SHE, RHE, a TABULATED key, or a Custom label ("" = unspecified).
    custom_offset_V: Custom only; None = unknown, the reference only labels.
    """

    name: str = ""
    custom_offset_V: float | None = None
    custom: bool = True

    @property
    def label(self) -> str:
        """The name shown on axes and written to files ('' when unspecified)."""
        return self.name.strip()

    @property
    def declared(self) -> str:
        """The name a model or file built under this reference declares. A Custom label
        that reads like a built-in (`SHE`, `RHE`) is marked '(Custom)': it only labels, so
        it must not act as that electrode in a file or in the RHE term."""
        label = self.label
        if self.custom and label and any(same(label, c) for c in (SHE, RHE, *TABULATED)):
            return f"{label} (Custom)"
        return label

    @property
    def converts(self) -> bool:
        """True when potentials can be converted to and from this reference."""
        return offset_kind(self) != "unknown"


def named(name: str) -> Working:
    """The Working reference a declared name stands for: a built-in, else a Custom label
    without offset (a name written as 'X (Custom)' is the label X)."""
    name = (name or "").strip()
    builtin = next((c for c in CHOICES if c != CUSTOM and same(c, name)), None)
    if builtin is not None:
        return Working(name=builtin, custom=False)
    return Working(name=name.removesuffix(" (Custom)"))


def offset_kind(ref: Working | str | None) -> str:
    """'zero' (SHE), 'rhe', 'fixed' (tabulated or a Custom offset) or 'unknown'."""
    if isinstance(ref, Working):
        if ref.custom:  # a label; its offset is only ever the one typed
            off = ref.custom_offset_V
            return "fixed" if off is not None and math.isfinite(off) else "unknown"
        ref = ref.name
    if same(ref, SHE):
        return "zero"
    if is_rhe(ref):
        return "rhe"
    return "fixed" if _tabulated(ref) is not None else "unknown"


def _tabulated(name: str | None) -> Tabulated | None:
    """The TABULATED entry of a name, or None."""
    for key, entry in TABULATED.items():
        if same(key, name):
            return entry
    return None


def offset(ref: Working | str | None, pH: float | None = None, T_K: float = T_25C) -> float:
    """Potential of the reference against SHE, V. RHE needs the pH the potential refers to.

    Raises ValueError for an unknown offset (a Custom label without one) or RHE without a
    pH; callers turn that into a note or a refusal.
    """
    kind = offset_kind(ref)
    name = ref.label if isinstance(ref, Working) else (ref or "").strip()
    if kind == "zero":
        return 0.0
    if kind == "rhe":
        if pH is None or not math.isfinite(pH):
            raise ValueError("RHE: no pH set, so no offset against SHE (set a pH)")
        return -nernst_slope(T_K) * float(pH)
    if kind == "fixed":
        if isinstance(ref, Working) and ref.custom:
            return float(ref.custom_offset_V)
        return _tabulated(name).offset_V
    raise ValueError(f"no offset known for reference '{name or 'unspecified'}'")


def convert(
    E: float, src: Working | str, dst: Working | str, pH: float | None = None,
    T_K: float = T_25C,
) -> float:  # fmt: skip
    """E against `src` expressed against `dst`, both offsets evaluated at the same pH."""
    if _same_ref(src, dst):
        return float(E)
    return float(E) + offset(src, pH, T_K) - offset(dst, pH, T_K)


def _same_ref(a: Working | str | None, b: Working | str | None) -> bool:
    """Same electrode by name (a Custom label equal to a declared name counts as it)."""
    na = a.declared if isinstance(a, Working) else a
    nb = b.declared if isinstance(b, Working) else b
    return bool(_key(na)) and same(na, nb)


def source(ref: Working | str | None) -> str:
    """Where the offset comes from, for manifests."""
    kind = offset_kind(ref)
    name = ref.label if isinstance(ref, Working) else (ref or "")
    if kind in ("zero", "rhe"):
        return SOURCES[SHE if kind == "zero" else RHE]
    if kind == "fixed":
        if isinstance(ref, Working) and ref.custom:
            return "typed by the user (Custom)"
        return _tabulated(name).source
    return "none: label only, nothing converted"


def record(ref: Working, pH: float | None = None, T_K: float = T_25C) -> dict:
    """What a manifest records about the working reference: name, offset vs SHE (or why
    there is none), its source and the temperature; for RHE the pH the offset used."""
    out: dict = {"name": ref.label or "unspecified", "source": source(ref), "T_K": T_K}
    kind = offset_kind(ref)
    if kind == "rhe":
        out["pH"] = pH
        out["note"] = ("RHE: offset -(ln10·RT/F)·pH, evaluated at the pH of each run or "
                       "file; E⁰ values refer to the mechanism's pH_ref")  # fmt: skip
    try:
        out["offset_V_vs_SHE"] = offset(ref, pH, T_K)
    except ValueError as exc:
        out["offset_V_vs_SHE"] = None
        out["why_no_offset"] = str(exc)
    if kind != "unknown":
        out["limits"] = LIMITS
    return out


def vs_she(E: float, ref: Working, pH: float | None, T_K: float = T_25C) -> float | None:
    """E against the working reference expressed against SHE; None when unknown."""
    try:
        return float(E) + offset(ref, pH, T_K)
    except ValueError:
        return None


def rebase_mechanism(spec, working: Working):
    """A model whose file declares `reference`, converted to the working reference.

    Works on a MechanismSpec (its transfers' E⁰) and a SurfaceModel (its couples' E⁰′).
    Returns (model, note). The E⁰ values refer to `anchor(model)`: pH_ref of a pH-dependent
    mechanism, a square scheme's own pH, else the model's pH; an RHE offset is evaluated
    there. No declared reference, or the same as the working one: unchanged, no note. An
    offset unknown on either side, or RHE without a pH: unchanged, and the note says the
    values were loaded as written. The result declares the working reference (or keeps
    its own when nothing was converted and the working one is unspecified).
    """
    declared = (spec.reference or "").strip()
    target = working.declared
    if not declared or _same_ref(declared, working):
        return replace(spec, reference=target or spec.reference), None
    pH, T_K = anchor(spec)
    shown = target or "unspecified"
    try:
        delta = offset(declared, pH, T_K) - offset(working, pH, T_K)
    except ValueError as exc:
        hint = f" Set the working reference to {declared} to keep its label." if not target else ""
        return replace(spec, reference=target or declared), (
            f"The file's potentials are against {declared}; the working reference is "
            f"{shown}. Not converted ({exc}): E⁰ values loaded as written.{hint}"
        )
    if hasattr(spec, "transfers"):
        spec = replace(spec, transfers=tuple(replace(t, E0=t.E0 + delta) for t in spec.transfers))
    else:
        spec = replace(spec, couples=tuple(replace(c, E0=c.E0 + delta) for c in spec.couples))
    at = ""
    if is_rhe(declared) or offset_kind(working) == "rhe":
        at = f", RHE evaluated at pH {pH:g}" + (
            " (pH_ref)" if getattr(spec, "pH_dependent", False) else ""
        )
    note = (
        f"E⁰ values converted from {declared} to {shown}: {delta * 1e3:+.1f} mV each{at}. " + LIMITS
    )
    return replace(spec, reference=target), note


def rebase_mixed(model, working: Working):
    """A mixed model's two sides converted as rebase_mechanism does; (model, notes)."""
    sol, a = rebase_mechanism(model.solution, working)
    lay, b = rebase_mechanism(model.surface, working)
    notes = [f"{side}: {n}" for side, n in (("Solution", a), ("Surface", b)) if n]
    return replace(model, solution=sol, surface=lay), notes


def anchor(model) -> tuple[float | None, float]:
    """(pH, T_K) the model's E⁰ values refer to: pH_ref of a pH-dependent mechanism, else
    its pH; a surface square scheme's own pH (a mixed model's layer's: its solution
    side has no pH, mixed.validate); None when there is none."""
    model = getattr(model, "surface", model)  # a MixedModel: its layer holds the square
    T_K = float(getattr(model, "T_K", T_25C))
    square = getattr(model, "square", None)
    if square is not None:
        return float(square.pH), T_K
    if getattr(model, "pH_dependent", False):
        return float(model.pH_ref), T_K
    pH = getattr(model, "pH", None)
    return (None if pH is None else float(pH)), T_K


def e0_vs_she(values: dict, model, working: Working) -> dict:
    """Fitted E⁰ values ('ETi.E0' keys) against SHE; {} when the offset is unknown (a
    Custom label without one, RHE without a pH)."""
    pH, T_K = anchor(model)
    out = {}
    for key, value in values.items():
        if key == "E0" or str(key).endswith(".E0"):  # simple mode, mechanism, surface
            she = vs_she(value, working, pH, T_K)
            if she is None:
                return {}
            out[key] = she
    return out
