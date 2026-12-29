"""
sense.py — chemical-sense warnings for proton-coupled models: guidance, never refusals.

A square scheme accepts input that runs and still makes no chemical sense: a pKa that water
cannot show, a protonation faster than the encounter of H⁺ with its base, an E⁰ the solvent
would never let you reach. `notes(model)` names each such value, with the threshold it
crossed and the source of that threshold. Nothing here changes a model or stops a run;
validate() keeps its own, much wider, numerical bounds (mechanism.PH_RANGE,
surface.SQUARE_PH_RANGE).

Checked, on a pH-dependent solution mechanism (MechanismSpec with a pH) and on a surface
square scheme (SurfaceModel.square, alone or inside a MixedModel):
- every pKa, given or deduced from a thermodynamic cycle, against PKA_WATER (the deduced
  one shown with the cycle relation that produced it);
- every protonation rate constant k_f (M⁻¹ s⁻¹) against K_PROTONATION_MAX, and the
  deprotonation rate k_b = k_f·10^(−pKa) (s⁻¹) it implies against k_first_order_max() (k_B·T/h);
- every E⁰ (and a surface square's E⁰′ of HOx/HRed, which the cycle fixes) against the
  indicative aqueous window WATER_WINDOW_SCE_V widened by WINDOW_MARGIN_V;
- the run's pH against PH_WATER.

The thresholds live here and only here, each with its source; manual chapter 3 (*Chemical-
sense warnings*) explains them. A value still to be filled in (NaN) is never warned about.

Inputs:  a library model (MechanismSpec, SurfaceModel, MixedModel; anything else gives []).
Outputs: a list of one-line warnings, each naming the value, the threshold and its source.
"""

from __future__ import annotations

import math
import numbers

from . import reference as refel

# pKa a protic acid or base can show in water: acids stronger than H₃O⁺ (pKa ≈ −1.7) and
# bases stronger than OH⁻ (pKa of H₂O ≈ 15.7) are levelled by the solvent, so a pKa well
# beyond either is not observable in water. Rounded outward (about −2…16), and the same
# bounds as the surface square's fit bounds (surface.SURFACE_BOUNDS).
PKA_WATER = (-2.0, 16.0)
PKA_SOURCE = "levelling by water, H₃O⁺ pKa ≈ −1.7 and H₂O pKa ≈ 15.7 (textbook values)"

# Protonation by H⁺ cannot be faster than the encounter of H⁺ with its base: diffusion-
# controlled proton transfer runs at 10¹⁰–10¹¹ M⁻¹ s⁻¹ in water, the encounter constant
# being the maximum for recombination (Eigen, Angew. Chem. Int. Ed. Engl. 3 (1964) 1, p. 5;
# "normal" acids 10⁹–10¹¹, p. 10). Bard 2022 §3.5.4(g), p. 162 anticipates
# 10¹¹–10¹² M⁻¹ s⁻¹ for the pre-exponential factor of an electron self-exchange reaction,
# the same order (the book's no-barrier bimolecular prefactor is k_B·T/h, p. 125 fn. 4,
# about 6e12). 1e11 is the upper end of Eigen's range, not his largest value:
# H⁺ + HO⁻ is 1.4e11 (Table 4a, p. 8). The bound is 1e11 with a strict >;
# H⁺ + HO⁻, faster, is flagged too and the message names it.
K_PROTONATION_MAX = 1e11  # M⁻¹ s⁻¹
K_PROTONATION_SOURCE = (
    "diffusion-controlled proton transfer, 10¹⁰–10¹¹ M⁻¹ s⁻¹ for most bases, Eigen 1964 "
    "p. 5 and Table 4; H⁺ + HO⁻, 1.4e11 (Table 4a), is a known faster case and is flagged "
    "too; Bard 2022 §3.5.4(g), p. 162: pre-exponential factor anticipated for electron "
    "self-exchange, 10¹¹–10¹² M⁻¹ s⁻¹"
)

# A first-order step (the deprotonation HA → A⁻ + H⁺ that k_f and the pKa imply) cannot be
# faster than k_B·T/h, the transition-state rate constant with no barrier and κ = 1:
# 6.2e12 s⁻¹ at 25 °C (Bard 2022 §3.1.3, eq. 3.1.14, pp. 124–125).
BOLTZMANN = 1.380649e-23  # J K⁻¹ (SI, exact)
PLANCK = 6.62607015e-34  # J s (SI, exact)
K_FIRST_ORDER_SOURCE = "k_B·T/h with no barrier, Bard 2022 §3.1.3, eq. 3.1.14, p. 125"

# Indicative potential window of water, vs SCE: the union of the H₂O pH 0, 7 and 14 bars
# for Pt, Hg and C in Creager, ch. 3 in Zoski (ed.), Handbook of Electrochemistry (2007),
# Fig. 3.2, p. 63 (read off the rendered figure: about +1.6 V on C at pH 0 to −1.9 V on C
# or Hg at pH 14). An E⁰ is warned about only beyond the window by WINDOW_MARGIN_V ("far
# outside"): the window depends on electrode, electrolyte and pH, and the reference may be
# undeclared.
WATER_WINDOW_SCE_V = (-1.9, 1.6)
WINDOW_MARGIN_V = 0.5
WINDOW_SOURCE = (
    "Creager, ch. 3 in Zoski (ed.), Handbook of Electrochemistry 2007, Fig. 3.2, p. 63 "
    "(water, pH 0–14, Pt/Hg/C); indicative"
)

# pH of an aqueous run: outside 0–14 the activity of H⁺ (or OH⁻) is above 1 M and the pH
# scale of dilute solutions no longer applies.
PH_WATER = (0.0, 14.0)
PH_SOURCE = "the pH scale of dilute aqueous solutions, a_H⁺ or a_OH⁻ ≤ 1"


def k_first_order_max(T_K: float = refel.T_25C) -> float:
    """k_B·T/h in s⁻¹: the fastest a first-order step can run (no barrier, κ = 1)."""
    return BOLTZMANN * T_K / PLANCK


def _number(x) -> float | None:
    """x as a finite float; None for None, NaN (still to fill in), ±inf or a non-number."""
    if x is None or isinstance(x, bool) or not isinstance(x, numbers.Real):
        return None
    x = float(x)
    return x if math.isfinite(x) else None


def _window_she(
    reference: str | None, pH: float | None, T_K: float = refel.T_25C
) -> tuple[float, float, str]:
    """The warning window (window ± margin) against the model's reference, and how the
    reference was read: the window is vs SCE; an undeclared or unknown reference is read
    as SHE, which common references move by at most ~0.25 V (inside the margin). RHE is
    taken at `pH` and the model's temperature."""
    lo, hi = WATER_WINDOW_SCE_V
    lo, hi = lo - WINDOW_MARGIN_V, hi + WINDOW_MARGIN_V
    sce = refel.offset("SCE")
    try:
        shift = sce - refel.offset(reference or refel.SHE, pH, T_K)
        label = f"vs {reference}" if reference else "vs SHE (reference not declared)"
    except ValueError:  # a Custom label without offset, or RHE without a pH
        shift, label = sce, f"read as vs SHE ({reference}: offset unknown)"
    return lo + shift, hi + shift, label


def _temperature(T_K) -> float:
    """A model's temperature if finite and positive, else 25 °C (validate() names a bad one;
    the warnings must not fail on it)."""
    T = _number(T_K)
    return T if T is not None and T > 0 else refel.T_25C


# What a malformed or half-built model raises when a field is not what it should be: the
# entry is skipped, never the run
_MALFORMED = (AttributeError, TypeError, ValueError, KeyError, IndexError, OverflowError)


def _pka_note(where: str, pKa: float, cycle: str | None = None) -> str | None:
    """A pKa outside PKA_WATER; `cycle` says how a deduced one was deduced."""
    lo, hi = PKA_WATER
    if lo <= pKa <= hi:
        return None
    how = f" (deduced from the cycle {cycle})" if cycle else ""
    return (f"{where}: pKa {pKa:.3g}{how} lies outside {lo:g}…{hi:g}, the range water can "
            f"show ({PKA_SOURCE})")  # fmt: skip


def _rate_notes(where: str, k: float | None, pKa: float | None, T_K: float) -> list[str]:
    """A protonation k_f above K_PROTONATION_MAX, and the k_b it implies above k_B·T/h."""
    out = []
    if k is None:
        return out
    if k > K_PROTONATION_MAX:
        out.append(f"{where}: protonation k = {k:.3g} M⁻¹ s⁻¹ is above the usual diffusion limit "
                   f"{K_PROTONATION_MAX:.0e} M⁻¹ s⁻¹ ({K_PROTONATION_SOURCE})")  # fmt: skip
    if pKa is not None:
        kb_max = k_first_order_max(T_K)
        log_kb = math.log10(k) - pKa if k > 0 else -math.inf
        if log_kb > math.log10(kb_max):
            out.append(f"{where}: deprotonation k_b = k·10^(−pKa) = 10^{log_kb:.3g} s⁻¹ is "
                       f"above k_B·T/h = {kb_max:.2g} s⁻¹ ({K_FIRST_ORDER_SOURCE})")  # fmt: skip
    return out


def _e0_note(where: str, E0: float | None, window) -> str | None:
    """An E⁰ beyond the indicative window by more than its margin."""
    lo, hi, label = window
    if E0 is None or lo <= E0 <= hi:
        return None
    return (f"{where}: E⁰ {E0:+.3g} V is far outside the aqueous window: beyond "
            f"{lo:+.2f}…{hi:+.2f} V {label}, i.e. the window ± {WINDOW_MARGIN_V:g} V "
            f"({WINDOW_SOURCE})")  # fmt: skip


def _ph_note(where: str, pH: float | None) -> str | None:
    """A run pH outside PH_WATER."""
    lo, hi = PH_WATER
    if pH is None or lo <= pH <= hi:
        return None
    return f"{where}: pH {pH:g} lies outside {lo:g}–{hi:g} for an aqueous run ({PH_SOURCE})"


# The 1e⁻/1H⁺ square's cycle (Laviron 1980 eq. 30), as the notes quote it
CYCLE_RELATION = "E⁰_H − E⁰ = (RT/F)·ln10·(pKa_red − pKa_ox)"


def mechanism_notes(spec) -> list[str]:
    """Chemical-sense warnings of a pH-dependent solution mechanism; [] for one that is not
    pH-dependent (nothing says it is aqueous). A malformed entry is skipped."""
    spec = spec.unresolved
    if not _ph_dependent(spec):
        return []
    out = []
    pH = _number(spec.pH)
    if (note := _ph_note("run", pH)) is not None:
        out.append(note)
    window = _window_she(spec.reference, _number(spec.pH_ref), float(spec.T_K))
    for i, t in enumerate(spec.transfers, 1):
        try:
            where = f"ET{i} ({t.ox}/{t.red})"
            if (note := _e0_note(where, _number(t.E0), window)) is not None:
                out.append(note)
            # a transfer's declared validity range is a pair of pKa too
            for label, pk in (("pKa Ox", t.pKa_ox), ("pKa Red", t.pKa_red)):
                pk = _number(pk)
                if pk is not None and (note := _pka_note(f"{where} {label}", pk)) is not None:
                    out.append(note)
        except _MALFORMED:
            continue
    for i, c in enumerate(spec.chemistry, 1):
        try:
            out += _step_notes(spec, i, c)
        except _MALFORMED:
            continue
    return out


def _ph_dependent(spec) -> bool:
    """MechanismSpec.pH_dependent, entry by entry, so a malformed entry does not hide the others."""
    for t in spec.transfers:
        try:
            if t.protons:
                return True
        except _MALFORMED:
            continue
    for c in spec.chemistry:
        try:
            if c.pKa is not None or c.kind == "protonation":
                return True
        except _MALFORMED:
            continue
    return False


def _step_notes(spec, i: int, c) -> list[str]:
    """The notes of chemical step i (1-based): its pKa, given or deduced, and for a
    protonation its rates. A step gated by a pKa (active_form) has its pKa checked too."""
    out = []
    names = "/".join(map(str, c.reactants)), "/".join(map(str, c.products))
    if c.kind != "protonation":
        pKa = _number(c.pKa)
        if pKa is not None and (note := _pka_note(f"C{i} (gate)", pKa)) is not None:
            out.append(note)
        return out
    where = f"C{i} ({names[0]} + H⁺ ⇌ {names[1]})"
    try:
        pKa = _number(c.pKa) if c.pKa is not None else _number(spec.cycle_pKa(i - 1))
    except _MALFORMED:  # a network the cycle analysis refuses
        pKa = None
    if pKa is not None:
        cycle = None
        if c.pKa is None:
            cycle = f"{CYCLE_RELATION} for a 1e⁻/1H⁺ square; in general the cycle this step closes"
        if (note := _pka_note(where, pKa, cycle)) is not None:
            out.append(note)
    if not c.fast:  # a fast step runs as an equilibrium: its k plays no part
        out += _rate_notes(where, _number(c.k), pKa, float(spec.T_K))
    return out


def surface_notes(model) -> list[str]:
    """Chemical-sense warnings of a surface square scheme; [] without a square."""
    sq = model.square
    if sq is None or not model.couples:
        return []
    out = []
    pH = _number(sq.pH)
    if (note := _ph_note("square", pH)) is not None:
        out.append(note)
    pka_ox, pka_red = _number(sq.pKa_ox), _number(sq.pKa_red)
    for label, pk in (("pKa Ox (HOx)", pka_ox), ("pKa Red (HRed)", pka_red)):
        if pk is not None and (note := _pka_note(f"square {label}", pk)) is not None:
            out.append(note)
    T = _temperature(model.T_K)
    for label, k, pk in (("kH_ox", sq.kH_ox, pka_ox), ("kH_red", sq.kH_red, pka_red)):
        out += _rate_notes(f"square {label}", _number(k), pk, T)
    window = _window_she(model.reference, pH, T)
    E0 = _number(model.couples[0].E0)
    if (note := _e0_note("square Ox/Red", E0, window)) is not None:
        out.append(note)
    if E0 is not None and pka_ox is not None and pka_red is not None:
        # surface.square_E0_H at the sanitised temperature
        slope = refel.nernst_slope(T)
        E0_H = E0 + slope * (pka_red - pka_ox)
        if (note := _e0_note("square HOx/HRed", E0_H, window)) is not None:
            out.append(f"{note}; this E⁰′ is deduced from the cycle {CYCLE_RELATION} "
                       f"= {E0:+.3g} V + {1e3 * slope:.1f} mV × ({pka_red:g} − "
                       f"{pka_ox:g})")  # fmt: skip
    return out


def notes(model) -> list[str]:
    """Every chemical-sense warning of a library model (solution, surface or mixed); []
    for a model these checks do not cover (simple E/EC/EC′, a layer without a square)."""
    from .mechanism import MechanismSpec
    from .mixed import MixedModel
    from .surface import SurfaceModel

    parts = []
    if isinstance(model, MechanismSpec):
        parts = [(mechanism_notes, model)]
    elif isinstance(model, SurfaceModel):
        parts = [(surface_notes, model)]
    elif isinstance(model, MixedModel):
        parts = [(mechanism_notes, model.solution), (surface_notes, model.surface)]
    out = []
    for check, part in parts:
        try:
            out += check(part)
        except _MALFORMED:  # guidance only: a model the checks cannot read gets none
            continue
    return out
