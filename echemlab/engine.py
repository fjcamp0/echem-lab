"""
engine.py — runs one simulation of a solution model on echem-lab's native core.

Turns the lab-unit parameter objects of params.py (or a MechanismSpec) into a run of
solution.py's core, picks the path a cell needs (R_u, a CPE, an R_u law, R_p, a programme
or pulse) and returns plain numpy arrays. echem-lab was built on and validated against Soft
Potato (Rodríguez, 2022); it does not run it: this module and the rest of
the package import it nowhere. Its 3.4.2 curves are frozen test fixtures, and the
cross-check tests run it live only with the `crosscheck` extra (tests/softpotato_live.py).

Inputs:  a MechanismSpec (mechanism.py) or a simple Chemistry, Electrode, Waveform
         (params.py); optional evaluation times, pH and double-layer capacitance (F).
Current observed per technique: a sweep (CV, LSV) returns the faradaic current averaged
over each output interval, as integrating acquisition reports it and as surface and mixed
models do; a potential step
(CA) returns the current sampled at each output time, because averaging from the step would
put the t^-1/2 fall into the datum (a Cottrell transient's first interval averages to twice
its end-point current). The charging current C_dl·dE/dt stays sampled. The average is Δq/Δt
from the core's charge states (solution.simulate(charge=True)). `average=False` gives the
sampled current for any technique.

Engine choice: Numerics.engine "auto" (the default) and "native" both run the native core
(solution.py), for every model; run records both, metadata["engine_choice"] =
{"requested", "ran"}. "softpotato" is retired (params.RETIRED_ENGINES: a saved file that
names it reads as "auto").

Outputs: SimResult with time (s), potential (V), current (A, IUPAC: anodic > 0),
         concentration profiles (mM) on the spatial grid (m); behind R_u also E_eff.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from . import analytical, lumping, solution
from .background import cpe_column
from .elements import PROGRAMME_BRANCH_ATOL_FACTOR, CPELadderElement, cell_parts, cpe_ladder
from .mechanism import F_RT_25C, MechanismSpec, from_chemistry  # noqa: F401 (F_RT_25C: tests)
from .params import (
    CM2_S_TO_M2_S,
    MM2_TO_M2,
    UM_TO_M,
    Chemistry,
    Electrode,
    Numerics,
    Waveform,
)
from .solution import REVERSIBLE_K0_M_S, SimResult  # noqa: F401 (REVERSIBLE_K0_M_S: tests)
from .surface import SINGLE_TIME_NOTE, _interval_average, _output_dt, duration

# Relative tolerance of the integrator (Soft Potato's default was 1e-6). At
# 1e-6 a window wide in n·E broke the reverse wave: n·E = ±1 V read ΔE_p = 1.0 mV instead of
# 59.85 at ψ = 10, and an n = 2 CV over ±0.5 V read 74.1 mV instead of 77.0; 1e-8 is
# converged (1e-9 gives the same): 1e-8 for every run.
# Numerics().rtol defaults to it; Fast/Strict presets (params.NUMERICS_PRESETS) move it.
# The absolute tolerance (solution.solver_atol) scales with the largest bulk concentration
# (guarded by test_reverse_wave_is_converged_at_any_concentration).
SOLVER_RTOL = 1e-8


Model = Chemistry | MechanismSpec


def resolve(model: Model, pH: float | None = None, equilibrium: str = "lumped") -> MechanismSpec:
    """Validated MechanismSpec resolved at a pH (simple Chemistry is converted first), its
    fast steps still in place; validated for the form `equilibrium` (Numerics.equilibrium)
    runs them in (MechanismSpec.problems)."""
    if isinstance(model, Chemistry):
        model.validate()
        model = from_chemistry(model)
    model = model.unresolved  # a resolved copy: resolve its original (mechanism.at_pH)
    if pH is not None:  # a per-file pH (pH series) overrides the mechanism's own
        model = replace(model, pH=pH)
    model.validate(equilibrium=equilibrium)
    return model.at_pH()


def as_spec(model: Model, pH: float | None = None) -> MechanismSpec:
    """The MechanismSpec the engines run: resolved at a pH, fast steps lumped
    (lumping.reduce). `model` may also be a loaded network file
    (model_file.NetworkFile), read as the mechanism it is; a surface or mixed network
    is refused by name, as it has no MechanismSpec."""
    # model_file imports config, which imports this module: imported here
    from .model_file import NetworkFile, to_mechanism

    if isinstance(model, NetworkFile):
        model = to_mechanism(model)
    return lumping.reduce(resolve(model, pH)).spec


def resolve_engine(model, numerics: Numerics) -> str:
    """The engine a run of `model` asks for: "native", the only engine.

    "auto" and "native" both resolve to the native core, for every model (second-order
    steps included); the Soft Potato engine is retired. `model` and `numerics`
    are kept in the signature for the callers and for a rule that may depend on them.
    """
    del model, numerics  # one engine
    return "native"


def rows_numerics(model, numerics: Numerics) -> Numerics:
    """The numerics a run of `model` reports, its engine resolved (resolve_engine: "auto" to
    the engine that runs). A solution model whose steps marked fast run as algebraic rows
    (numerics.equilibrium "algebraic") runs on the native core whatever
    numerics.engine (run notes it), so fits, cards, manifests, warnings and the app's
    captions name native; any other model or choice, `numerics` with its engine resolved."""
    if numerics.engine == "auto":
        numerics = replace(numerics, engine=resolve_engine(model, numerics))
    if numerics.equilibrium != "algebraic":
        return numerics
    if isinstance(model, Chemistry) or not isinstance(model, MechanismSpec):
        return numerics  # simple mode has no fast step; surface and mixed: none either
    if any(c.fast for c in model.chemistry):
        return replace(numerics, engine="native")
    return numerics


def native_refusal(model: Model | None, electrode: Electrode, wave: Waveform) -> str | None:
    """Why the native engine cannot run this model, electrode and programme; None if it can.

    Judged on structure only (kinds of chemical step), the scope solution.validate_native
    enforces at run time, so an incomplete model (a value still to fill in) is judged too.
    Fast and protonation steps are not refused: they are lumped or resolve to reversible
    steps before the engine sees them. Values (e.g. a negative k) are validate()'s business,
    not the engine's. Every geometry runs (radial included), and
    so every electrode and programme: they are kept in the signature for the callers, and
    for a scope that may depend on them. model None (not built yet): None.
    """
    return _structure_refusal(model)


def _steps(model: Model | None) -> tuple:
    """The chemical steps of a model (none for None)."""
    if model is None:
        return ()
    if isinstance(model, Chemistry):
        return from_chemistry(model).chemistry
    return model.chemistry


def _structure_refusal(model: Model | None) -> str | None:
    """native_refusal's judgement, on the model's steps alone. Nothing in a
    solution model's chemistry is refused by structure (second-order steps run natively);
    kept as the one place a structural refusal would go."""
    del model  # nothing structural is refused
    return None


# Interim accuracy warning, narrowed to what the C_dl = 0 root-path step cap
# (solution.ROOT_MAX_STEP_RT_F) does not cover. On the native engine at the Normal preset a
# fast first-order step can err by more than 1e-4 of i_p with no error raised: the current's
# node-0 dc/dt comes from the dense output, which no error estimate controls. Behind R_u at
# C_dl = 0 the cap fixes it (≤ 3e-7 of i_p from 1 Ω to 1 MΩ, k up to 1e6); behind R_u with
# any C_dl > 0 tried (1 pF-100 nF) it reads ≤ 8e-6. Left: R_u = 0, not the root path (scan:
# EC′ CV 0.4 → −0.8 V at 0.1 V/s, BV k0 0.01 cm/s, against BDF at rtol 1e-10):
#     R_u = 0, k (s⁻¹)   1e4     1e5     1e6
#     Normal             1.6e-5  1.6e-5  2.9e-4
#     Strict             -       1.2e-6  1.1e-5
# Warned from 1e5 at Normal (at or below the first case past 1e-4, never above; 1e5 itself
# read 1.6e-5): errs on the side of warning too often.
FAST_STEP_WARN_K_S = 1e5
# Strict (rtol 1e-10, refine 2) read 1.1e-5 at 1e6, the largest k measured: it lifts the
# threshold to just past that (beyond 1e6 is not measured).
FAST_STEP_STRICT_RTOL, FAST_STEP_STRICT_K_S = 1e-10, 2e6
FAST_STEP_KINDS = ("first_order", "reversible")  # the native engine's homogeneous steps


def fast_step_threshold_s(ru_ohm: float, rtol: float) -> float:
    """First-order rate (s⁻¹) from which the native engine's interim accuracy warning fires.

    Infinite behind R_u > 0 (the root path's step cap covers it); at R_u = 0,
    FAST_STEP_WARN_K_S at Normal's rtol, one decade lower per decade of a looser rtol (Fast;
    not measured: conservative), FAST_STEP_STRICT_K_S at Strict's.
    """
    if float(ru_ohm) > 0:
        return math.inf
    k = FAST_STEP_WARN_K_S
    if rtol > SOLVER_RTOL:
        k *= SOLVER_RTOL / rtol
    elif rtol <= FAST_STEP_STRICT_RTOL:
        k = FAST_STEP_STRICT_K_S
    return k


def _fastest_step_s(model, pH: float | None = None) -> float:
    """The largest relaxation rate (s⁻¹) of the model's first-order and reversible steps
    (k, or k + k_b) as the native engine runs them; 0 with none, or none still to fill in.

    A mixed model's solution steps as given (it does not lump); a solution model's after
    pH resolution (at `pH`, a sweep's own, else the model's) and lumping (as_spec), or as
    written when it cannot be resolved yet (an incomplete draft: never raises).
    """
    solution_part = getattr(model, "solution", None)
    if solution_part is not None:  # MixedModel
        steps = solution_part.chemistry
    elif isinstance(model, Chemistry):
        steps = from_chemistry(model).chemistry
    elif isinstance(model, MechanismSpec):
        try:
            steps = as_spec(model, pH).chemistry
        # not complete (validate raises ValueError, or TypeError on an empty field): the
        # steps as written (a protonation's k is then M⁻¹ s⁻¹)
        except (ValueError, TypeError, KeyError, ArithmeticError):
            steps = model.chemistry
    else:  # a surface model has no homogeneous chemistry
        return 0.0
    rates = [
        (c.k or 0.0) + (c.kb or 0.0 if c.kind == "reversible" else 0.0)
        for c in steps
        if c.kind in FAST_STEP_KINDS and not c.fast
    ]
    rates = [r for r in rates if math.isfinite(r)]
    return max(rates, default=0.0)


def native_accuracy_warning(
    model, numerics: Numerics, Cdl_F: float = 0.0, pH: float | None = None
) -> str | None:
    """Interim warning text when the native engine may err silently on this run; None if not.

    The region: native engine, R_u = 0, a first-order or reversible step with k (or
    k + k_b) at or above fast_step_threshold_s(0, rtol). Behind R_u nothing is warned:
    at C_dl = 0 the root path's step cap covers it, and with C_dl > 0 every case tried was
    ≤ 8e-6 of i_p. `Cdl_F` does not enter (at R_u = 0 the double layer is not integrated);
    it is kept for the callers. A mixed model always runs native, whatever
    numerics.engine says; `pH` is a sweep's own (a pH series), else the model's. Remove it with
    the constants above once the core fixes the R_u = 0 case.
    """
    mixed_model = getattr(model, "solution", None) is not None  # MixedModel: always native
    if model is None or (resolve_engine(model, numerics) != "native" and not mixed_model):
        return None
    ru = float(getattr(model, "Ru_ohm", 0.0) or 0.0)
    k = _fastest_step_s(model, pH)
    if not k >= fast_step_threshold_s(ru, numerics.rtol):
        return None
    return (
        f"Accuracy: on the native engine a homogeneous step this fast (k = {k:.3g} s⁻¹) "
        "with R_u = 0 can put the current off by more than 1e-4 of the peak (2.9e-4 at "
        "k = 1e6 s⁻¹), with no error raised: the integrator's step control does not watch "
        "the current. Remedy: the Strict preset (1.1e-5 at k = 1e6 s⁻¹). An interim warning "
        "until the native solver is fixed."
    )


def electrode_area_m2(electrode: Electrode) -> float:
    """Active area in m², whatever the geometry (Electrode.area_m2)."""
    electrode.validate()
    return float(electrode.area_m2)


def run(
    model: Model,
    electrode: Electrode,
    wave: Waveform,
    t_eval: np.ndarray | None = None,
    pH: float | None = None,
    Cdl_F: float = 0.0,
    guess: np.ndarray | None = None,
    numerics: Numerics = Numerics(),
    average: bool = True,
    cpe: tuple[float, float] | None = None,
    resistance=None,
    R_p_ohm: float = math.inf,
) -> SimResult:
    """Run one simulation and return arrays; t_eval pins the output times (fitting).

    numerics.engine "auto" (the default) is resolved first (resolve_engine): the native
    core for every model (second-order steps included). The run records what
    was asked and what ran, metadata["engine_choice"] = {"requested": ..., "ran": ...}
    ("ran" is "native" also where a path runs the core whatever the engine: rows, a CPE or
    a law behind R_u, programmes). The rest is _run_model's docstring.
    """
    numerics.validate()
    requested = numerics.engine
    numerics = replace(numerics, engine=resolve_engine(model, numerics))
    out = _run_model(model, electrode, wave, t_eval, pH, Cdl_F, guess, numerics, average, cpe,
                     resistance, R_p_ohm)  # fmt: skip
    ran = "native"  # the only engine
    out.metadata["engine_choice"] = {"requested": requested, "ran": ran}
    return out


def _run_model(
    model: Model,
    electrode: Electrode,
    wave: Waveform,
    t_eval: np.ndarray | None = None,
    pH: float | None = None,
    Cdl_F: float = 0.0,
    guess: np.ndarray | None = None,
    numerics: Numerics = Numerics(),
    average: bool = True,
    cpe: tuple[float, float] | None = None,
    resistance=None,
    R_p_ohm: float = math.inf,
) -> SimResult:
    """One simulation on the native core (`numerics` resolved by run).

    t_eval pins the output times (fitting). The current includes the double-layer current
    Cdl_F·dE_eff/dt (0 by default: then it is faradaic only, as fits that project C_dl
    expect). With model.Ru_ohm > 0 both flow through R_u (in the core's boundary, one run;
    `guess` is ignored); otherwise E_eff = E. A sweep's
    faradaic current is the average over each output interval, a step's the value at each
    time (module docstring); `average=False` samples every technique (tests against
    sampled closed forms).

    `cpe` = (Q in F s^(α−1), α) puts a constant phase element in C_dl's place (then
    Cdl_F must be 0), as surface.simulate's: Q·ψ_α added at R_u = 0 (background.cpe_column),
    behind R_u its R–C ladder as a series element on the native core's Kirchhoff row,
    whatever `numerics.engine` (noted in the metadata). Its current is
    sampled. α = 1 is the capacitor C_dl = Q. A staircase, a CA or
    chronocoulometry takes it too (`_run_programme`: behind R_u the ladder, resolved
    to the programme's shortest leg, window or sample lag; at R_u = 0 the closed form
    programme.cpe_rows); a pulse with a CPE is refused (CPE_PULSE_REFUSAL).

    `resistance` (elements.SeriesResistance): an R_u law in place of
    model.Ru_ohm (then 0; a ConstantResistance(R) is Ru_ohm = R). A solution model has no
    block content to read, so only a law that reads none (SigmoidResistance, in E_eff)
    applies here; mixed and surface models take MixingResistance too. `R_p_ohm`: a parallel
    resistance from E_eff to ground (inf = none), its current sampled. Behind R_u (or with a
    law) both run on the native core whatever `numerics.engine` (the only engine),
    with a CPE's ladder too; without R_u, R_p is E/R_p added to the run (exact). Every
    technique takes them, programmes and pulses included (engine._run_programme).
    """
    if not (np.isfinite(Cdl_F) and Cdl_F >= 0):
        raise ValueError("C_dl must be finite and ≥ 0")
    if cpe is not None:
        Q, alpha = (float(x) for x in cpe)
        if not (math.isfinite(Q) and Q >= 0 and 0.5 <= alpha <= 1.0):
            raise ValueError("a CPE needs a finite Q ≥ 0 and 0.5 ≤ α ≤ 1")
        if Cdl_F > 0:
            raise ValueError("a CPE replaces C_dl: give one or the other")
        if alpha == 1.0 or Q == 0.0:  # the capacitor C = Q (or nothing)
            Cdl_F, cpe = Q, None
        elif wave.is_pulse:
            raise ValueError(CPE_PULSE_REFUSAL)
    numerics.validate()
    ru, law, R_p = cell_parts(float(getattr(model, "Ru_ohm", 0.0) or 0.0), resistance, R_p_ohm)
    if resistance is not None and law is None:  # a ConstantResistance: model.Ru_ohm = R
        model = replace(model, Ru_ohm=ru)
    wave.validate(ru if law is None else float(law.r_max))
    resolved = resolve(model, pH, numerics.equilibrium)
    rows = numerics.equilibrium == "algebraic" and any(c.fast for c in resolved.chemistry)
    given, chosen = numerics, numerics.engine
    if rows:
        # the fast steps as equilibrium rows, on the native core whatever
        # numerics.engine (as a CPE or an R_u law behind R_u); solution.simulate reads
        # numerics.equilibrium on every path below
        refusal = native_refusal(model, electrode, wave)
        if refusal:
            raise ValueError(f"fast equilibria as algebraic rows run on the native engine "
                             f"only, and {refusal}")  # fmt: skip
        lumped = lumping.Lumped(resolved)  # nothing merged: every form keeps its state
        numerics = replace(numerics, engine="native")
    else:
        lumped = lumping.reduce(resolved)
    if not wave.is_ramp:  # a staircase or chronocoulometry: the native core's rows
        refusal = native_refusal(model, electrode, wave)
        if refusal:
            raise ValueError(f"{technique_label(wave)} runs on the native engine only, and "
                             f"{refusal}")  # fmt: skip
        out = _run_programme(lumped.spec, electrode, wave, t_eval, Cdl_F, numerics, cpe=cpe,
                             resistance=law, R_p_ohm=R_p)  # fmt: skip
        if lumped.groups:
            out.profiles = lumped.expand(out.profiles)
            out.metadata["lumped"] = lumped.describe()
        if rows:
            _note_rows(out, resolved, wave, chosen)
        return out
    averaged = average and wave.technique != "CA"  # a step is sampled (module docstring)
    step_cpe = cpe is not None and wave.technique == "CA"
    behind = lumped.spec.Ru_ohm > 0 or law is not None  # something drops across R_u
    if R_p < math.inf and not behind:
        # R_p without R_u: E_eff = E, so its current E/R_p is exact on every engine (the
        # numerics as given: the inner run settles the rows and notes them itself)
        out = _run_model(model, electrode, wave, t_eval, pH, Cdl_F, guess, given, average, cpe)
        return with_parallel(out, R_p)
    if (law is not None or R_p < math.inf) and wave.technique == "CA":
        # a CA of currents with a law or R_p behind R_u: the core's rows (as a CPE's)
        out = _run_programme(lumped.spec, electrode, wave, t_eval, Cdl_F, numerics, cpe=cpe,
                             resistance=law, R_p_ohm=R_p)  # fmt: skip
    elif law is not None or R_p < math.inf:
        out = _run_cell(lumped.spec, electrode, wave, t_eval, Cdl_F, cpe, law, R_p, numerics,
                        averaged)  # fmt: skip
    elif step_cpe and lumped.spec.Ru_ohm > 0:
        # a CA of currents behind R_u: the core's rows, its ladder resolved to the first
        # sample's lag from the step (_run_cpe resolves a sweep's output interval)
        out = _run_programme(lumped.spec, electrode, wave, t_eval, Cdl_F, numerics, cpe=cpe)
    elif cpe is not None and lumped.spec.Ru_ohm > 0:
        out = _run_cpe(lumped.spec, electrode, wave, t_eval, cpe, numerics, averaged)
    elif step_cpe:  # R_u = 0: the step's closed form Q·ΔE·t^−α/Γ(1 − α), sampled
        out = _run(lumped.spec, electrode, wave, t_eval, Cdl_F, guess, numerics, averaged)
        out.current = out.current + cpe[0] * cpe_programme_column(wave, out.time, cpe[1])
        out.metadata["cpe"] = {"Q": cpe[0], "alpha": cpe[1], "form": CPE_STEP_NOTE}
    else:
        out = _run(lumped.spec, electrode, wave, t_eval, Cdl_F, guess, numerics, averaged)
        if cpe is not None:  # R_u = 0: the closed form, exact (sampled, as C_dl·dE/dt)
            out.current = out.current + cpe[0] * cpe_column(wave, out.time, cpe[1])
            out.metadata["cpe"] = {"Q": cpe[0], "alpha": cpe[1], "form": CPE_COLUMN_NOTE}
    out.metadata.setdefault("solution_current", CURRENT_AVERAGED if averaged else CURRENT_SAMPLED)
    if lumped.groups:  # the forms, not the lumped species, are what the user named
        out.profiles = lumped.expand(out.profiles)
        out.metadata["lumped"] = lumped.describe()
        # K·√(k·τ), not k alone, decides (Rudolph 1991): recorded, warned, not refused
        out.metadata["lumping_screen"] = lumping.screen(resolved, wave)
    if rows:
        _note_rows(out, resolved, wave, chosen)
    return out


def _note_rows(out, resolved: MechanismSpec, wave, chosen: str) -> None:
    """A run with the fast steps as equilibrium rows: Rudolph's screen recorded as
    on the lumped path (the rows hold the same equilibrium: Λ says whether it keeps up). A
    screen that cannot be formed is left out, its reason kept ("lumping_screen_error"),
    never raised: the run stands. `chosen` (the engine asked for) is kept for the callers."""
    del chosen  # one engine: no engine note
    try:
        out.metadata["lumping_screen"] = lumping.screen(resolved, wave)
    except (ValueError, ArithmeticError) as exc:
        out.metadata["lumping_screen_error"] = str(exc)


# A CPE runs on staircases and steps; pulses are refused.
CPE_PULSE_REFUSAL = "a CPE under a pulse technique (NPV, DPV, SWV) is not modelled yet: use C_dl"
CPE_COLUMN_NOTE = "R_u = 0: Q·ψ_α added, sampled (background.cpe_column)"
CPE_STEP_NOTE = (
    "R_u = 0: the CPE's closed form on the programme added (programme.cpe_rows): "
    "windows and charges from its charge Q·D^(α−1)(E − E_start), points from its current, "
    "sampled; a sample at a jump reads 0"
)
CPE_PROGRAMME_LADDER_NOTE = (
    "behind R_u: R–C ladder of the CPE as a series element on the native core's Kirchhoff "
    "row, resolved to the programme's shortest leg, window or sample lag "
    "(programme.cpe_resolution), from rest; observed 'total' with its charge q_S"
)
CPE_LADDER_NOTE = (
    "behind R_u: R–C ladder of the CPE as a series element on the native core's Kirchhoff "
    "row (elements.CPELadderElement), from rest; its current sampled"
)
PARALLEL_NOTE = "R_p without R_u: E_eff = E, its current E/R_p added exactly (sampled)"


def with_parallel(out, R_p: float):
    """A run's result with R_p's current E/R_p added (no R_u: E_eff = E exactly), sampled at
    its output times, and noted (as surface._with_parallel). A staircase or pulse datum is
    not one potential: those runs pass R_p to the core instead (_run_programme)."""
    out.current = out.current + np.asarray(out.potential, float) / R_p
    out.metadata = {**out.metadata, "R_p_ohm": R_p, "parallel": PARALLEL_NOTE}
    return out


def _run_cell(spec, electrode, wave, t_eval, Cdl_F, cpe, law, R_p, numerics, average):
    """A sweep with an R_u law or R_p behind R_u: the native core, with a CPE's
    ladder as the series element when there is one (as _run_cpe builds it); the faradaic
    part averaged as _native_averaged does, the rest (C_dl or the ladder, i_p) sampled."""
    native = replace(numerics, engine="native")
    extra = {}
    if cpe is not None:
        t_out = solution._output_times(wave, solution._programme(wave), t_eval)
        ladder = cpe_ladder(cpe[0], cpe[1], duration(wave), _output_dt(t_out, wave))
        extra["series"] = CPELadderElement(ladder)
    sim = solution.simulate(spec, electrode, wave, t_eval, Cdl_F, native, charge=average,
                            resistance=law, R_p_ohm=R_p, **extra)  # fmt: skip
    out = _native_averaged(sim, wave) if average else sim
    if cpe is not None:
        lad = extra["series"].ladder
        out.metadata["cpe"] = {"Q": cpe[0], "alpha": cpe[1], "branches": lad.n,
                               "C_inf_F": lad.c_inf, "form": CPE_LADDER_NOTE}  # fmt: skip
    return out


def _run_cpe(spec, electrode, wave, t_eval, cpe, numerics, average) -> SimResult:
    """A sweep behind R_u with a CPE (Q, α < 1): its ladder (cpe_ladder, resolved to the
    shortest output interval over the whole programme, as surface.simulate's) as the series
    element of the native core; the faradaic part averaged as _native_averaged does, the
    ladder's current sampled with C_∞·dE_eff/dt."""
    Q, alpha = cpe
    t_out = solution._output_times(wave, solution._programme(wave), t_eval)
    ladder = cpe_ladder(Q, alpha, duration(wave), _output_dt(t_out, wave))
    native = replace(numerics, engine="native")
    sim = solution.simulate(spec, electrode, wave, t_eval, 0.0, native, charge=average,
                            series=CPELadderElement(ladder))  # fmt: skip
    out = _native_averaged(sim, wave) if average else sim
    out.metadata["cpe"] = {"Q": Q, "alpha": alpha, "branches": ladder.n,
                           "C_inf_F": ladder.c_inf, "form": CPE_LADDER_NOTE}  # fmt: skip
    return out


STAIRCASE_CURRENT = (
    "staircase: one datum per step, {sampling} (programme.staircase_rows), the double "
    "layer's charge included (q_C = C_dl·(E_eff − E_start)); reported at each step's "
    "sampling time and step potential"
)
CHARGE_OBSERVATION = (
    "chronocoulometry: charge q(t) − q(0⁻) since the rest before the step (SimResult.charge, "
    "with C_dl·ΔE when C_dl > 0); `current` is the current sampled at the same times"
)


def technique_label(wave: Waveform) -> str:
    """The name a user knows the programme and its acquisition by: "Staircase CV",
    "Chronocoulometry", or the technique (the labels map onto the
    structured fields; they are not stored)."""
    if wave.acquisition.mode == "staircase":
        return f"Staircase {wave.technique}"
    if wave.observation == "charge":
        return "Chronocoulometry"
    return wave.technique


def staircase_index(prog, t: np.ndarray) -> np.ndarray:
    """Step of each time t (s): the step whose end is nearest, so a datum stamped at its
    step's nominal end (n·Δt from the start of the programme) reads that step whatever γ;
    -1 for a time nearer t = 0 than the first step's end (the rest at E_start)."""
    ends = np.array([leg.t1 for leg in prog.legs])
    dt = ends[0]
    n = np.rint(np.asarray(t, float) / dt).astype(int) - 1
    return np.clip(n, -1, len(ends) - 1)


def staircase_charging(wave: Waveform, t: np.ndarray) -> np.ndarray:
    """The charging current per farad (V/s) of a staircase's datum at each time t, at
    R_u = 0: a jump moves C_dl·ΔE at its step's start, so a window that starts there reads
    ΔE/w (averaged: ΔE/Δt, the first step and the reversal included) and a point or a
    later window reads 0. A fit's C_dl column for a staircase; the
    rest reads 0."""
    from . import programme as pg

    prog, rows, _ = pg.compile_waveform(wave)
    prev = np.array([prog.E_start] + [leg.E0 for leg in prog.legs[:-1]])
    per_step = np.zeros(len(rows))
    for k, (row, leg) in enumerate(zip(rows, prog.legs)):
        if isinstance(row, pg.Window) and row.start == leg.t0:
            per_step[k] = (leg.E0 - prev[k]) / (row.end - row.start)
    n = staircase_index(prog, t)
    return np.where(n < 0, 0.0, per_step[np.maximum(n, 0)])


def _run_programme(spec, electrode, wave, t_eval, Cdl_F, numerics, boundary=None,
                   cpe=None, resistance=None, R_p_ohm=math.inf, *, sens_keys=None,
                   sens_block=None) -> SimResult:  # fmt: skip
    """A staircase CV/LSV or a chronocoulometry on the native core: the technique's
    programme and observation rows (programme.compile_waveform), observed "total" (the
    double layer as a charge; faradaic alone when C_dl = 0).

    Staircase: one datum per step (time = its sampling time, or its end when averaged;
    potential = the step's E_n). With `t_eval` (a fit's data times), each time reads the
    step `staircase_index` gives it, a time at the rest 0 A. Chronocoulometry: at `t_eval`
    (default CA_POINTS), `charge` the charge and `current` the sampled current.

    `boundary`: a BoundaryBlock (a surface layer: surface and mixed models), whose
    own rows are observed too (current_boundary, "block"); a CA of currents then runs here
    as well (its `charge` stays None), since the layer paths read ramps only.

    `cpe` = (Q, α < 1) in C_dl's place (then Cdl_F = 0): behind R_u its ladder
    (programme_cpe_ladder) is the core's series element, observed "total" with its charge;
    at R_u = 0 the closed form Q·programme.cpe_rows is added to each total datum (the
    faradaic data stay without it). Pulses refuse it (CPE_PULSE_REFUSAL).

    `resistance` and `R_p_ohm`: solution.simulate's R_u law (spec.Ru_ohm then 0)
    and parallel resistance, on every programme and pulse; the CPE's ladder sits behind a
    law as behind a constant R_u. "total" includes R_p's charge (q_p, ChargeReader).

    `sens_keys` and `sens_block`: solution.simulate's; the result's `sens` is then
    ∂(its current)/∂key, the data as observed and picked (Sensitivities.routed), on a
    staircase or pulse without a CPE (else `sens` None: the fit differences). A CA's
    current is sampled: the core's own sensitivities, picked alike.
    """
    from . import programme as pg

    native = replace(numerics, engine="native")
    if cpe is not None and wave.is_pulse:
        raise ValueError(CPE_PULSE_REFUSAL)
    cell = {}
    if resistance is not None:
        cell["resistance"] = resistance
    if math.isfinite(R_p_ohm):
        cell["R_p_ohm"] = float(R_p_ohm)
    if sens_keys and cpe is None:
        cell["sens_keys"] = tuple(sens_keys)
        if sens_block is not None:
            cell["sens_block"] = sens_block
    if wave.is_pulse:
        return _run_pulse(spec, electrode, wave, t_eval, Cdl_F, native, boundary, **cell)
    # behind R_u: a constant R_u or a law (a ConstantResistance is the constant path)
    ohmic_cpe = cpe is not None and (spec.Ru_ohm > 0 or resistance is not None)
    if wave.technique == "CA":
        t = solution._output_times(wave, solution._programme(wave), t_eval)
        prog, rows, _ = pg.compile_waveform(wave, t)
        extra, ladder = _cpe_series_kwargs(prog, rows, cpe) if ohmic_cpe else ({}, None)
        q, sim = pg.run(spec, electrode, prog, rows, "total", t_eval=t, Cdl_F=Cdl_F,
                        numerics=native, boundary=boundary, **extra, **cell)  # fmt: skip
        if sim.sens is not None:  # the current sampled at t: the core's own columns
            sim.sens = sim.sens.routed(sim.sens.current, sim.metadata.get("integrator"))
        sim.charge_at = None
        if cpe is not None:
            q = _with_programme_cpe(sim, prog, rows, q, cpe, ladder)
        sim.metadata["solution_current"] = CURRENT_SAMPLED
        if wave.observation == "charge":
            sim.charge = q
            sim.metadata["observation"] = CHARGE_OBSERVATION
            sim.sens = None  # a charge fit reads `charge`: not wired (differences)
        return sim
    acq = wave.acquisition
    prog, rows, x = pg.compile_waveform(wave)
    when = np.array([r.end if isinstance(r, pg.Window) else r.t for r in rows])
    legs = np.arange(len(rows))
    extra, ladder = _cpe_series_kwargs(prog, rows, cpe) if ohmic_cpe else ({}, None)
    values, sim = pg.run(spec, electrode, prog, rows, "total", t_eval=when, out_legs=legs,
                         Cdl_F=Cdl_F, numerics=native, boundary=boundary,
                         **extra, **cell)  # fmt: skip
    faradaic = pg.observe(sim, rows, "faradaic")
    if cpe is not None:
        values = _with_programme_cpe(sim, prog, rows, values, cpe, ladder)
    if boundary is not None:  # the layer's own datum per step, as observed (not sampled)
        sim.current_boundary = pg.observe(sim, rows, "block")
    d_values = None
    if sim.sens is not None:  # each step's datum differentiated as it is observed
        d_values = sim.sens.observe(sim, rows, "total")
        sim.sens = sim.sens.routed(d_values, sim.metadata.get("integrator"))
    sim.charge_at = None
    sim.current, sim.current_faradaic, sim.potential = values, faradaic, x
    sim.metadata["solution_current"] = STAIRCASE_CURRENT.format(
        sampling="averaged over the whole step" if acq.sampling == "averaged"
        else f"sampled at γ = {acq.gamma:g} of the step"
        + (f" over {acq.window_s:g} s" if acq.window_s else "")
    )  # fmt: skip
    if t_eval is None:
        return sim
    n = staircase_index(prog, t_eval)
    rest = n < 0
    k = np.maximum(n, 0)

    def pick(a):
        """Each output time's datum: its step's, 0 A at the rest."""
        return None if a is None else np.where(rest, 0.0, np.asarray(a)[k])

    E = np.where(rest, prog.E_start, x[k])
    bulk = {sp.name: sp.c_mM for sp in spec.species}  # the rest: the bulk as entered

    def profile(name, v):
        """A species' profiles at the output times, the bulk at the rest."""
        out = np.asarray(v)[k].copy()
        out[rest] = bulk.get(name, np.nan)
        return out

    profiles = {name: profile(name, v) for name, v in sim.profiles.items()}
    eff = None if sim.potential_eff is None else np.where(rest, prog.E_start,
                                                            sim.potential_eff[k])  # fmt: skip
    states = None
    if boundary is not None and sim.boundary_states is not None:
        # a layer's states at each datum's step end; NaN at the rest (not output)
        states = np.asarray(sim.boundary_states, float)[k].copy()
        states[rest] = np.nan
    sens = None
    if d_values is not None:
        d = np.where(rest[:, None], 0.0, d_values[k])
        sens = sim.sens.routed(d, sim.sens.stats.get("integrator"))
    return replace(
        sim, time=np.asarray(t_eval, float), potential=E, current=pick(values),
        current_faradaic=pick(faradaic), profiles=profiles, potential_eff=eff, nodes=None,
        out_legs=None, boundary_states=states, current_boundary=pick(sim.current_boundary),
        sens=sens,
    )  # fmt: skip


def programme_cpe_ladder(prog, rows, Q: float, alpha: float):
    """The CPE ladder (elements.cpe_ladder) a programme needs: its history the whole
    programme, its resolution programme.cpe_resolution. C_∞ carries the
    trapezoid's end correction C_∞·h²(1 − α)²/12, which matters here (a jump excites
    every frequency: a blank step behind R_u vs Mittag-Leffler, charge 6.3e-5 → 7.4e-6,
    current 1.5e-4 → 5.1e-5 of the largest) and which elements.cpe_ladder applies to every
    ladder."""
    from . import programme as pg

    return cpe_ladder(Q, alpha, prog.duration, pg.cpe_resolution(prog, rows))


def _cpe_series_kwargs(prog, rows, cpe) -> tuple[dict, object]:
    """(solution.simulate kwargs, ladder) of a CPE behind R_u on a programme: its ladder as
    the series element, which takes C_dl's place (Cdl_F 0)."""
    ladder = programme_cpe_ladder(prog, rows, *cpe)
    return {"series": CPELadderElement(ladder, PROGRAMME_BRANCH_ATOL_FACTOR)}, ladder


def _with_programme_cpe(sim, prog, rows, values, cpe, ladder) -> np.ndarray:
    """The total data of a programme with a CPE, and its metadata "cpe": behind R_u the
    ladder's charge and current are already in them (the series element); at R_u = 0
    Q·programme.cpe_rows is added to the data and to sim.current at the outputs."""
    from . import programme as pg

    Q, alpha = cpe
    if ladder is not None:
        sim.metadata["cpe"] = {"Q": Q, "alpha": alpha, "branches": ladder.n,
                               "C_inf_F": ladder.c_inf,
                               "form": CPE_PROGRAMME_LADDER_NOTE}  # fmt: skip
        return values
    sim.metadata["cpe"] = {"Q": Q, "alpha": alpha, "form": CPE_STEP_NOTE}
    legs = sim.out_legs if sim.out_legs is not None else prog.leg_of(sim.time)
    sim.current = sim.current + Q * pg.cpe_current(prog, sim.time, legs, alpha)
    return np.asarray(values, float) + Q * pg.cpe_rows(prog, rows, alpha)


def cpe_programme_column(wave: Waveform, t: np.ndarray, alpha: float) -> np.ndarray:
    """A CPE's datum per unit Q at each time t of a staircase or a CA at R_u = 0
    (programme.cpe_rows): a fit's CPE column, as staircase_charging is C_dl's. A staircase
    reads its step's datum (staircase_index; the rest 0), a CA its point (or, for
    chronocoulometry, its charge) at t."""
    from . import programme as pg

    t = np.asarray(t, float)
    if wave.technique == "CA":
        prog, rows, _ = pg.compile_waveform(wave, t)
        return pg.cpe_rows(prog, rows, alpha)
    prog, rows, _ = pg.compile_waveform(wave)
    per_step = pg.cpe_rows(prog, rows, alpha)
    n = staircase_index(prog, t)
    return np.where(n < 0, 0.0, per_step[np.maximum(n, 0)])


PULSE_CURRENT = (
    "{technique}: one datum per {what}, each sample {sampling} (echemlab.pulse), the double "
    "layer's charge included (q_C = C_dl·(E_eff − E_rest)); IUPAC sign (Bard plots cathodic "
    "up); reported at the time each datum is complete and at its x-axis potential ({x})"
)
PULSE_X = {"NPV": "the pulse potential", "DPV": "the base potential", "SWV": "the tread"}


def pulse_note(wave: Waveform) -> str:
    """The metadata "solution_current" of a pulse run (PULSE_CURRENT for this wave)."""
    p = wave.pulse
    what = {"NPV": "pulse", "DPV": "pulse (pulse − base)", "SWV": "tread (forward − reverse)"}
    sampling = (f"averaged over its last {p.window_s:g} s" if p.sampling == "averaged"
                else "sampled at its leg's end")  # fmt: skip
    return PULSE_CURRENT.format(technique=wave.technique, what=what[wave.technique],
                                sampling=sampling, x=PULSE_X[wave.technique])  # fmt: skip


def _run_pulse(spec, electrode, wave, t_eval, Cdl_F, numerics, boundary=None,
               **cell) -> SimResult:  # fmt: skip
    """An NPV, DPV or SWV on the core (echemlab.pulse.run): `current` the datum (NPV i,
    DPV δi, SWV Δi; SWV with a stacked residual: i_f then i_r), `current_faradaic` its
    faradaic part, `potential` x, `time` when each datum is complete. With `t_eval` (a
    fit's data times, stamped by fit._prepare), each time reads the datum whose sample
    time is nearest. No profiles: the data are differences of samples, not one instant.

    `boundary`: a layer or film block (surface and mixed models); its own part of
    each datum is `current_boundary` (observed "block"), as the staircase's. `cell`: an
    R_u law (`resistance`) and `R_p_ohm` for solution.simulate."""
    from . import programme as pg
    from . import pulse

    res = pulse.run(spec, electrode, wave, Cdl_F, numerics, boundary=boundary, **cell)
    _, rows, x0 = pulse.compile_pulse(wave)
    leaves = pg.leaves(rows)

    def data(quantity):
        """(time, data, x) of one observed quantity, arranged as the technique reports."""
        return pulse.arrange(wave, rows, x0, pg.observe(res.sim, leaves, quantity))

    times, cur, x = data("total")
    far = data("faradaic")[1]
    blk = None if boundary is None else data("block")[1]
    meta = {**res.sim.metadata, "solution_current": pulse_note(wave)}
    sens = res.sim.sens
    d = None
    if sens is not None:  # each datum's columns observed and arranged as it is
        obs = sens.observe(res.sim, leaves, "total")
        d = np.zeros((len(cur), len(sens.keys)))
        for j in range(len(sens.keys)):
            d[:, j] = pulse.arrange(wave, rows, x0, obs[:, j])[1]
    if t_eval is not None:
        k = pulse.datum_index(times, t_eval)
        times, cur, far, x = np.asarray(t_eval, float), cur[k], far[k], x[k]
        blk = None if blk is None else blk[k]
        d = None if d is None else d[k]
    if sens is not None:
        sens = sens.routed(d, res.sim.metadata.get("integrator"))
    return replace(
        res.sim, time=times, potential=x, current=cur, current_faradaic=far, profiles={},
        potential_eff=None, nodes=None, out_legs=None, boundary_states=None,
        current_boundary=blk, charge_at=None, metadata=meta, sens=sens,
    )  # fmt: skip


def _run(spec, electrode, wave, t_eval, Cdl_F, guess, numerics, average=False) -> SimResult:
    """One run of a resolved (and lumped) spec on the native core (R_u in its boundary, one
    run); `average` (a sweep, from run) returns the interval-averaged faradaic current.
    `guess` is kept in the signature for the callers; it is ignored."""
    del guess  # the core solves R_u in its boundary: nothing to iterate from
    sim = solution.simulate(spec, electrode, wave, t_eval, Cdl_F, numerics, charge=average)
    return _native_averaged(sim, wave) if average else sim


# ------------------------------------------------------------- interval-averaged current

CURRENT_AVERAGED = (
    "sweep: faradaic current averaged over each output interval (charge passed / interval, "
    "as integrating acquisition reports it); charging current C_dl·dE/dt sampled"
)
CURRENT_SAMPLED = (
    "current sampled at each output time (a potential step, or average=False): averaging "
    "from the step would put the t^-1/2 fall into the datum (Cottrell: 2× in the first "
    "interval)"
)


def _native_averaged(sim: SimResult, wave: Waveform) -> SimResult:
    """A native run's current with the faradaic part averaged over each output interval
    (Δq_F/Δt from its charge state, as mixed._averaged); the rest (C_dl·dE/dt, or behind
    R_u the reported current less i_F) sampled. One output time: sampled, with a note."""
    i_avg = _interval_average(sim.time, lambda tq: sim.charge_at(tq)[0], wave)
    if i_avg is None:
        sim.metadata["solution_current"] = SINGLE_TIME_NOTE
    else:
        sim.current = sim.current - sim.current_faradaic + i_avg
    sim.charge_at = None  # the legs' dense outputs: not kept past this point
    return sim


def reference_values(chem: Chemistry, electrode: Electrode, wave: Waveform) -> dict[str, float]:
    """Closed-form limits the simulation should approach, as a sanity check in the UI."""
    D = (chem.D_red_cm2_s if chem.starts_reduced else chem.D_ox_cm2_s) * CM2_S_TO_M2_S
    c = chem.c_red_mM if chem.starts_reduced else chem.c_ox_mM
    out: dict[str, float] = {}
    if electrode.geometry == "planar":
        area = electrode.area_mm2 * MM2_TO_M2
        if wave.technique in ("CV", "LSV"):
            # Reversible E only: kinetics or a chemical step make this an upper bound.
            ip = analytical.randles_sevcik(wave.scan_rate_V_s, c_bulk=c, D=D, area=area, n=chem.n,
                                         T=chem.T_K)  # fmt: skip
            out["Randles–Ševčík |ip| (reversible), A"] = abs(float(ip))
        else:
            t_half = wave.duration_s / 2
            i = analytical.cottrell(t_half, n=chem.n, D=D, c_bulk=c, area=area)
            out[f"Cottrell |I| at t = {t_half:g} s, A"] = abs(float(i))
    elif electrode.geometry in ("sphere", "hemisphere"):
        r0 = electrode.radius_um * UM_TO_M
        fn = (
            analytical.microsphere_limiting_current
            if electrode.geometry == "sphere"
            else analytical.microhemisphere_limiting_current
        )
        out["Steady-state |I_lim|, A"] = abs(float(fn(r0, n=chem.n, D=D, c_bulk=c)))
    return out
