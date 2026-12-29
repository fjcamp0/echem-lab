"""
api.py — echem-lab's public Python API (2.0): the one module scripts should import.

Seven functions, their argument and result types and their exceptions are the whole public
surface, together with the file format `schema: 2`; SemVer covers them and nothing else.
Every other module of the package is internal and may change in any release.

    load_model(text=None, path=None)            -> Model
    simulate(model, waveform, electrode, ...)   -> SimulationResult
    run_series(model, waveform, electrode, key, values, ...) -> SeriesResult
    fit(model, datasets, spec, ...)             -> FitResult
    calibrate(folder_or_datasets, ...)          -> CalibrationResult
    predict_lod(model, waveform, electrode, key, concentrations_mM, noise, ...)
                                                -> LODPrediction
    write_manifest(result, path, overwrite=False, *, include=()) -> Path

The facade adds no physics: `simulate` dispatches to engine.run (solution models),
surface.simulate (surface models) or mixed.simulate (mixed models); `run_series` is
series.run with that same dispatch; `fit` is fit.fit_sweeps (or fit.fit_cottrell_transient
for a CA step), the same function the app's Fit data tab and fit_folder.py call. Every
result carries its provenance manifest (provenance.manifest, with the resolution-check
block as the library records it); nothing is written to disk unless
write_manifest is called.

Manifests: what they record about input files is a whitelist (base names and
SHA-256; the instrument's identity and paths only with write_manifest's `include`), and
their `untrusted_text` block names where they hold text from an input; every result's
`untrusted` lists that text apart from the numbers. write_manifest writes atomically and
never over an existing file by default.

What is inside SemVer (manual chapter 14): the seven functions' names, arguments and
defaults; the fields of Model (kind, source_sha256), Dataset, FitSpec, ConstantPhase,
SimulationResult, SeriesResult, FitResult, DatasetFit, CalibrationResult and LODPrediction,
except those documented as internal (`Model.model`, `*.raw`, `FitResult.outcome`); the exception
classes; and the re-exported parameter types (Electrode, Waveform, Pulse, Acquisition,
Numerics, CPE, Background, CellResistance, BaselineSpec, NoiseSpec) with their constructor
fields;
and the manifest's documented keys, its dataset whitelist and its redaction defaults
(manual 14.7): keys may be added
in a minor release, not renamed or removed, and the defaults are not loosened.

Inputs:  YAML text or a path (models), arrays in SI or a named current unit (datasets).
Outputs: frozen result objects, each with its manifest dict; JSON files via write_manifest.
"""

from __future__ import annotations

import copy
import hashlib
import itertools
import json
import math
import threading
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass, field, replace
from numbers import Integral, Real
from pathlib import Path

import numpy as np
import pandas as pd

from . import calibrate as _calibrate_mod
from . import (
    config,
    convergence,
    engine,
    films,
    mixed,
    provenance,
    sense,
    series,
    solution,
    surface,
)
from . import fit as _fit
from . import limits as _limits
from . import peak_charge as _peak_charge
from . import pulse_peaks as _pulse_peaks_mod
from . import virtual_lod as _virtual_lod
from .background import CPE, Background
from .elements import CellResistance, cpe_ladder
from .limits import EchemLabError, LimitError, Limits
from .mechanism import MechanismSpec, from_chemistry
from .mixed import MixedModel
from .model_file import NetworkFile
from .noise import NoiseSpec
from .params import Acquisition, Chemistry, Electrode, Numerics, Pulse, Waveform
from .peaks import BaselineSpec
from .surface import SurfaceModel

__all__ = [
    # functions
    "load_model",
    "simulate",
    "run_series",
    "fit",
    "calibrate",
    "predict_lod",
    "write_manifest",
    # types
    "Model",
    "ConstantPhase",
    "Dataset",
    "FitSpec",
    "SimulationResult",
    "SeriesResult",
    "FitResult",
    "DatasetFit",
    "CalibrationResult",
    "LODPrediction",
    "UntrustedText",
    # re-exported parameter types
    "Electrode",
    "Waveform",
    "Pulse",
    "Acquisition",
    "Numerics",
    "CPE",
    "Background",
    "CellResistance",
    "BaselineSpec",
    "NoiseSpec",
    # budgets
    "Limits",
    # exceptions
    "EchemLabError",
    "ModelError",
    "InputError",
    "LimitError",
    "SimulationError",
    "FitStoppedError",
    "TimeoutExceededError",
    # constants
    "MODEL_KINDS",
    "CURRENT_UNITS",
    "CAPACITANCE",
    "MANIFEST_INCLUDE",
]

MODEL_KINDS = ("simple", "mechanism", "surface", "mixed")
# A dataset's current unit → A (the same factors as fit_folder.py's read.current_unit)
CURRENT_UNITS = {"A": 1.0, "mA": 1e-3, "µA": 1e-6, "uA": 1e-6, "nA": 1e-9}
# The fit name of the capacitive term: a C_dl per dataset, or a CPE's Q (fit.CAPACITANCE)
CAPACITANCE = _fit.CAPACITANCE
UF_TO_F = 1e-6  # µF → F (C_dl), and µF s^(α−1) → F s^(α−1) (a CPE's Q)
# What write_manifest's `include` may add to a manifest's whitelist (provenance.INCLUDE):
# "instrument" (serial number, start time, measurement title), "paths" (folders)
MANIFEST_INCLUDE = provenance.INCLUDE


# ------------------------------------------------------------------------ exceptions
class ModelError(EchemLabError, ValueError):
    """A model file that cannot be read, or a model that cannot run (validate refuses it).
    A ValueError, as the internal readers' errors were, so existing handlers still work."""


class InputError(EchemLabError, ValueError):
    """An argument the API refuses: a wrong type, a combination the library does not run
    (a pulse with a CPE, numerics on a surface model), malformed data. A ValueError."""


def _applied(limits):
    """limits.applied, with a `limits` that is not an api.Limits (a dict, say) refused as
    an InputError, as every wrong-typed argument is."""
    if limits is not None and not isinstance(limits, Limits):
        raise InputError(f"limits must be an echemlab.api.Limits, not {type(limits).__name__}")
    return _limits.applied(limits)


# EchemLabError and LimitError live in limits.py (the readers raise LimitError too) and
# are this module's: `api.LimitError is limits.LimitError`.


class TimeoutExceededError(EchemLabError, TimeoutError):
    """`timeout_s` passed: the deadline is cooperative, checked between units of work
    (a simulation, a series point, a fit's round), so it is noticed at most one unit late.
    `timeout_s`, `elapsed_s` and `stage` (where it was noticed) name it; for a fit
    `best_values` holds the best point so far in lab units (empty before the first round
    or after the fit's own end)."""

    def __init__(self, timeout_s: float, elapsed_s: float, stage: str,
                 best_values: dict[str, float] | None = None):  # fmt: skip
        self.timeout_s, self.elapsed_s, self.stage = timeout_s, elapsed_s, stage
        self.best_values = dict(best_values or {})
        super().__init__(f"timeout_s of {timeout_s:g} s passed after {elapsed_s:.3g} s "
                         f"({stage}; checked between units of work)")  # fmt: skip

    def __reduce__(self):
        """Pickled with its fields."""
        return (TimeoutExceededError, (self.timeout_s, self.elapsed_s, self.stage,
                                       self.best_values))  # fmt: skip


class _Deadline:
    """A cooperative deadline: started when an API call begins, so reading, preprocessing
    and budget checks count; `check` raises TimeoutExceededError once it has passed."""

    def __init__(self, timeout_s):
        if timeout_s is not None:
            if isinstance(timeout_s, bool) or not isinstance(timeout_s, Real):
                raise InputError(f"timeout_s must be a number of seconds, not {timeout_s!r}")
            t = float(timeout_s)
            if not (math.isfinite(t) and t > 0):
                raise InputError(f"timeout_s must be a finite number of seconds > 0, not "
                                 f"{timeout_s!r}")  # fmt: skip
            timeout_s = t
        self.timeout_s, self.t0 = timeout_s, time.monotonic()

    def check(self, stage: str, best_values: dict | None = None) -> None:
        """Raise TimeoutExceededError when the deadline has passed."""
        if self.timeout_s is None:
            return
        elapsed = time.monotonic() - self.t0
        if elapsed > self.timeout_s:
            raise TimeoutExceededError(self.timeout_s, elapsed, stage, best_values)


class SimulationError(EchemLabError, RuntimeError):
    """The solver failed on inputs it accepted (an integrator that did not converge)."""


class FitStoppedError(EchemLabError, RuntimeError):
    """A fit stopped before it converged (its time limit); `best_values` holds the best
    point so far in lab units (empty when no round finished)."""

    def __init__(self, reason: str, best_values: dict[str, float]):
        super().__init__(reason)
        self.best_values = best_values


# ------------------------------------------------------------------------ untrusted text
@dataclass(frozen=True)
class UntrustedText:
    """One piece of text a result holds that came from an input, or repeats it:
    `where` a JSON pointer into the result ("/manifest/data/0/file", "/datasets/1/name",
    "/table/status/3"), `text` the text, `part` "value", or "key" when the text is a
    mapping's key (a dataset name keying a model card's groups, a parameter name keying
    the fitted values): `where` then points at that member. Data, never instructions
    (manual 15.8): trimming or labelling it does not make it safe to put in a prompt."""

    where: str
    text: str
    part: str = "value"


def _texts(obj, where: str):
    """Every string in obj, values and mapping keys (part "key"), with its JSON pointer."""
    if isinstance(obj, str):
        yield UntrustedText(where, obj)
    elif isinstance(obj, dict):
        for k, v in obj.items():
            at = where + provenance._pointer(k)
            if isinstance(k, str):
                yield UntrustedText(at, k, "key")
            yield from _texts(v, at)
    elif isinstance(obj, (list, tuple)):
        for n, v in enumerate(obj):
            yield from _texts(v, f"{where}/{n}")


def _resolve(man: dict, pointer: str):
    """The part of a manifest a JSON pointer names (None when absent)."""
    obj = man
    for raw in pointer.split("/")[1:]:
        key = raw.replace("~1", "/").replace("~0", "~")
        if isinstance(obj, dict):
            obj = obj.get(key)
        elif isinstance(obj, (list, tuple)) and key.isdigit() and int(key) < len(obj):
            obj = obj[int(key)]
        else:
            return None
    return obj


def _manifest_texts(man: dict) -> list[UntrustedText]:
    """The untrusted text of a manifest: the strings under its untrusted_text pointers."""
    out = []
    for ptr in (man.get("untrusted_text") or {}).get("fields", []):
        out += _texts(_resolve(man, ptr), "/manifest" + ptr)
    return out


def _publish(man: dict, include=()) -> dict:
    """A manifest as the API hands it out or writes it: cut to the whitelist
    (provenance.redact; `include` adds the instrument's identity or paths) and marked
    (provenance.mark_untrusted)."""
    try:
        return provenance.mark_untrusted(provenance.redact(man, include))
    except ValueError as exc:  # an `include` name not offered
        raise InputError(str(exc)) from None


# ------------------------------------------------------------------------ models
_KIND_OF = {Chemistry: "simple", MechanismSpec: "mechanism", SurfaceModel: "surface",
            MixedModel: "mixed"}  # fmt: skip


@dataclass(frozen=True, eq=False)
class Model:
    """A validated model ready to run: `kind` is one of MODEL_KINDS; `source_sha256` the
    SHA-256 of the text it was loaded from (None when built from an object).

    `model` is the library object (Chemistry, MechanismSpec, SurfaceModel or MixedModel):
    internal, outside SemVer. A parsed model_file.NetworkFile is not a Model: it is the
    file's network before it is turned into a model, and the API refuses it.
    """

    kind: str
    model: object
    source_sha256: str | None = None

    def __post_init__(self) -> None:
        """Refuse an object that is not a model, a kind that is not its own, or a model
        that cannot run (a Model built by hand is checked too)."""
        if isinstance(self.model, NetworkFile):
            raise InputError(
                "a NetworkFile is a parsed network, not a model: load its YAML text with "
                "load_model(text=...)"
            )
        kind = _KIND_OF.get(type(self.model))
        if kind is None:
            raise InputError(f"not a model: {type(self.model).__name__}")
        if self.kind != kind:
            raise InputError(f"a {type(self.model).__name__} is a {kind!r} model, "
                             f"not {self.kind!r}")  # fmt: skip
        _validate(self.model)

    @classmethod
    def from_object(cls, obj) -> Model:
        """A Model from a library model object, validated (ModelError if it cannot run)."""
        if isinstance(obj, Model):
            return obj
        if isinstance(obj, NetworkFile) or type(obj) not in _KIND_OF:
            return cls("", obj)  # __post_init__ names what it is
        return cls(_KIND_OF[type(obj)], obj)

    @property
    def notes(self) -> tuple[str, ...]:
        """Chemical-sense warnings of this model (sense.notes): a pKa water cannot
        show, a protonation above the diffusion limit, an E⁰ far outside the aqueous
        window, a pH outside 0–14. Guidance only: a model with notes still runs."""
        return tuple(sense.notes(self.model))

    def fit_keys(self, equilibrium: str = "lumped") -> list[str]:
        """Every name fit() accepts for this model: its parameters, plus CAPACITANCE."""
        return _fit.fit_keys(self.model, equilibrium)


# What a value of the wrong kind raises inside a model's validate() (config._MALFORMED)
_MALFORMED = (KeyError, TypeError, AttributeError, IndexError, OverflowError)


def _validate(obj) -> None:
    """The model's own validate(), its refusal as ModelError. A mechanism is valid when it
    runs in either form of its fast steps (Numerics.equilibrium): some run only as
    algebraic rows; the run checks the form its numerics ask for."""
    try:
        obj.validate()
    except ValueError as exc:
        if isinstance(obj, MechanismSpec):
            try:
                obj.validate("algebraic")
                return
            except ValueError:
                pass
        raise ModelError(str(exc)) from exc
    except _MALFORMED as exc:  # a null where validate compares a number (fuzzing)
        raise ModelError(f"a value of the wrong kind ({type(exc).__name__}: {exc})") from exc


def _read_text(path) -> str:
    """A model file's text: read through one descriptor (a regular file, at most
    Limits.max_model_bytes), UTF-8, with universal newlines as Path.read_text reads it.
    The caller named the path, so a symbolic link is followed."""
    name = Path(path).name
    try:
        raw = _limits.read_file(path, _limits.current().max_model_bytes, "max_model_bytes")
        return _limits.universal_newlines(raw.decode("utf-8"))
    except UnicodeDecodeError as exc:
        raise ModelError(f"{name}: not UTF-8 text ({exc.reason})") from None
    except LimitError:
        raise
    except ValueError as exc:  # not a regular file (a folder, a pipe, a device)
        raise ModelError(f"{name}: cannot be read ({exc})") from None
    except OSError as exc:  # missing, a folder, no permission
        raise ModelError(f"{name}: cannot be read ({exc.strerror or exc})") from exc


def load_model(text: str | None = None, path=None, *, limits: Limits | None = None) -> Model:
    """The model of an echem-lab file, from its YAML `text` or from a `path`: exactly one.

    Every file kind that holds a model reads: a network file (`schema: 2`, `network:`), a
    mechanism or mixed-model file, a fit.yaml or a session (their model only). The model
    is validated (ModelError otherwise): a template with values still to fill in does not
    load. A file is never guessed from: text and path are separate arguments.

    Bounded: the file's bytes, the YAML's size, nesting, nodes and aliases, and the
    model's species, reactions and states, against `limits` (None: Limits()); past one,
    LimitError naming it. A key twice in one mapping is a ModelError.
    """
    if (text is None) == (path is None):
        raise InputError("give text or path, exactly one")
    with _applied(limits) as budget:
        if path is not None:
            text = _read_text(path)
        if not isinstance(text, str):
            what = "a NetworkFile" if isinstance(text, NetworkFile) else type(text).__name__
            raise InputError(f"text is the file's YAML text, not {what}")
        try:
            data = config.load_yaml(text)
            if not isinstance(data, dict):
                raise ValueError("not an echem-lab file: its top level is not a mapping")
            config.schema_of(data)
            obj = config.model_from_data(data)
        except LimitError:
            raise
        except ValueError as exc:
            raise ModelError(str(exc)) from exc
        if obj is None:
            raise ModelError("this file holds no model")
        if type(obj) not in _KIND_OF:
            raise ModelError(f"not a model: {type(obj).__name__}")
        _model_budget(obj, budget)
        return Model(_KIND_OF[type(obj)], obj, hashlib.sha256(text.encode("utf-8")).hexdigest())


# ------------------------------------------------------------------------ budgets
def _sizes(obj) -> tuple[int, int, int]:
    """(species, reactions, surface states) of a library model, as written: before lumping,
    the template's own counts. A surface model's states: its couples' oxidation states (and
    a square's two protonated forms)."""
    if isinstance(obj, Chemistry):
        spec = from_chemistry(obj)
        return len(spec.species), len(spec.transfers) + len(spec.chemistry), 0
    if isinstance(obj, MechanismSpec):
        return len(obj.species), len(obj.transfers) + len(obj.chemistry), 0
    if isinstance(obj, SurfaceModel):
        sq = 2 if obj.square is not None else 0
        return len(obj.couples) + 1 + sq, len(obj.couples) + sq, len(obj.couples) + 1 + sq
    if isinstance(obj, MixedModel):
        a, b, _ = _sizes(obj.solution)
        c, d, e = _sizes(obj.surface)
        return a + c, b + d + len(obj.exchanges), e
    return 0, 0, 0


def _model_budget(obj, budget: Limits) -> None:
    """A model's species and reactions within the budget (LimitError otherwise)."""
    n_species, n_reactions, _ = _sizes(obj)
    budget.check("max_species", n_species, "species in the model")
    budget.check("max_reactions", n_reactions, "reactions in the model")


def _site_nodes(layer: SurfaceModel) -> int:
    """Nodes of a layer's E0' dispersion, counted without building them; an upper bound
    (surface._dispersion_nodes with the couples' total n in place of effective_n, which
    can only be smaller)."""
    if not layer.sigma_E0_V:
        return 1
    n_tot = sum(c.n for c in layer.couples)
    spacing = surface.GAS_CONSTANT * layer.T_K / (4 * n_tot * surface.FARADAY)
    half = surface.DISPERSION_SPAN * float(layer.sigma_E0_V)
    return max(surface.MIN_DISPERSION_NODES, 2 * math.ceil(half / spacing) + 1)


def _film_states(layer: SurfaceModel | None, segs, t_out=None) -> int:
    """States of a surface layer: its oxidation states × E0' dispersion nodes × film cells
    (1 for a diffusionless layer). The film grid as the film blocks build it
    (films.FilmLawBlock, transport_films): w = n_max·τ/t_g with t_scale = 1/(f·|v|max) on a
    sweep (the shortest leg on holds) and t_g the shorter of t_scale and the first output
    time after 0 (a step's grid, programme_grid), × √max(r, 1/r) for D(θ) (tau_ratio r)."""
    if layer is None:
        return 0
    states = _sizes(layer)[2] * _site_nodes(layer)
    if layer.tau_film_s:
        n_max = max(c.n for c in layer.couples)
        f = surface.FARADAY / (surface.GAS_CONSTANT * float(layer.T_K))
        slopes = [abs(s[3]) for s in segs]
        t_scale = (1.0 / (f * max(slopes)) if any(slopes)
                   else min(s[1] - s[0] for s in segs))  # fmt: skip
        t_g = t_scale
        if t_out is not None:
            after = np.asarray(t_out, float)
            after = after[after > 0]
            if after.size:
                t_g = min(t_scale, float(after.min()))
        r = float(getattr(layer, "tau_ratio", 1.0) or 1.0)
        w = n_max * float(layer.tau_film_s) / t_g * math.sqrt(max(r, 1.0 / r))
        states *= len(films.film_grid(w)[0])
    return states


def _travel_V(wave: Waveform) -> float:
    """The potential a ramp of this waveform travels, V (Σ|ΔE| over its legs)."""
    ramp = solution._programme(replace(wave, acquisition=Acquisition()))
    return sum(abs(s[3]) * (s[1] - s[0]) for s in ramp)


def _run_budget(obj, kind: str, electrode: Electrode, wave: Waveform, num: Numerics | None,
                times, cpe: tuple | None, budget: Limits) -> None:  # fmt: skip
    """A run's size within the budget, counted before anything is simulated:
    the model's species and reactions, the cycles and programme legs, the output times,
    the CPE branches, the surface states and states × output times (memory). The engine's
    own numbers are used where they are cheap (its programme, output times and mesh). An
    estimate that cannot be made (a waveform or model the run refuses anyway) is skipped:
    the run then refuses it with its own message."""
    _model_budget(obj, budget)
    if wave.technique in ("CV", "LSV") and isinstance(wave.n_cycles, Integral):
        budget.check("max_cycles", int(wave.n_cycles), "cycles of the waveform")
    try:
        wave.validate()
        _run_sizes(obj, kind, electrode, wave, num, times, cpe, budget)
    except LimitError:
        raise
    except (ValueError, ArithmeticError, *_MALFORMED):
        return


def _run_sizes(obj, kind, electrode, wave, num, times, cpe, budget: Limits) -> None:
    """_run_budget's counts past the model and the cycles (any error but LimitError means
    the estimate cannot be made)."""
    if not wave.is_pulse and wave.acquisition.mode == "staircase":
        steps = _travel_V(wave) / float(wave.acquisition.step_V)
        budget.check("max_programme_legs", math.ceil(steps), "staircase steps")
    segs = solution._programme(wave)
    budget.check("max_programme_legs", len(segs), "legs of the programme")
    if times is not None:
        n_t = int(np.size(times))
    elif all(s[3] == 0 for s in segs):
        n_t = solution.CA_POINTS
    else:  # _output_times: POINTS_PER_V of travel, at least 50, plus the vertices
        travel = sum(abs(s[3]) * (s[1] - s[0]) for s in segs)
        n_t = max(int(solution.POINTS_PER_V * travel), 50) + 1 + len(segs)
    budget.check("max_output_times", n_t, "output times of the run")
    end = segs[-1][1]
    t_out = np.asarray(times, float) if times is not None else None
    if cpe is not None and cpe[1] < 1.0:
        t_out = solution._output_times(wave, segs, None) if t_out is None else t_out
        steps = np.diff(np.unique(t_out))
        dt = float(steps.min()) if steps.size else end / 1000.0
        n_b = cpe_ladder(float(cpe[0]), float(cpe[1]), end, dt).n
        budget.check("max_cpe_branches", n_b, "R–C branches of the CPE ladder")
    layer = obj if kind == "surface" else obj.surface if kind == "mixed" else None
    if layer is not None and layer.tau_film_s and t_out is None:
        t_out = solution._output_times(wave, segs, None)
    states = _film_states(layer, segs, t_out)
    budget.check("max_film_states", states, "surface states: oxidation states × E0' "
                 "dispersion nodes × film cells")  # fmt: skip
    nodes = 0
    if kind in ("simple", "mechanism", "mixed"):
        equilibrium = (num or Numerics()).equilibrium
        spec = _mesh_spec(obj.solution if kind == "mixed" else obj, equilibrium)
        t_out = solution._output_times(wave, segs, None) if t_out is None else t_out
        n_max = max((tr.n for tr in spec.transfers), default=1)
        t_first = solution.step_first_time(wave, segs, t_out, n_max, f=spec.f)
        x = solution._mesh(spec, electrode, end, num or Numerics(), t_first)
        nodes = len(spec.species) * len(x)
    budget.check("max_state_values", (nodes + states + 1) * n_t, "states × output times "
                 "(the memory a run's solution takes, 8 bytes each)")  # fmt: skip


def _mesh_spec(part, equilibrium: str = "lumped") -> MechanismSpec:
    """The MechanismSpec whose species the solution mesh is built for: the engine's own
    (engine.as_spec: resolved, fast steps lumped) when it can be made and the run lumps;
    resolved but not lumped when the fast steps run as algebraic rows (every species is a
    state then); else the model as written (a mixed model's
    solution side may have no bulk species, which the engine refuses alone): unlumped, it
    can only count more species."""
    try:
        if equilibrium == "algebraic":
            return engine.resolve(part, None, "algebraic")
        return engine.as_spec(part)
    except ValueError:
        return from_chemistry(part) if isinstance(part, Chemistry) else part


def _as_model(model) -> Model:
    """The Model an API function was given (a library object is wrapped and validated)."""
    return Model.from_object(model)


# ------------------------------------------------------------------------ simulate
@dataclass(frozen=True)
class ConstantPhase:
    """A constant phase element in place of C_dl: Q in µF s^(α−1), 0.5 ≤ α ≤ 1 (α = 1 is
    the capacitor C_dl = Q)."""

    Q_uF: float
    alpha: float


@dataclass(frozen=True, eq=False)
class SimulationResult:
    """One run: time (s), applied potential (V), total current (A, IUPAC: anodic positive),
    the run's notes (`metadata`) and its manifest; for chronocoulometry (a CA with
    Waveform.observation "charge") `charge_C`, the charge passed since the step, else None;
    for a DPV or SWV `pulse_peaks`, one dict per sweep (pulse_peaks.COLUMNS), else None.
    Arrays are read-only copies. `raw` is the library's result object (internal, outside
    SemVer). `metadata["sense_notes"]`, when present, lists the model's chemical-sense
    warnings at the run's pH (Model.notes)."""

    time_s: np.ndarray
    potential_V: np.ndarray
    current_A: np.ndarray
    metadata: dict
    manifest: dict
    raw: object = None
    charge_C: np.ndarray | None = None  # chronocoulometry: q(t) − q(0⁻) in C
    # a DPV or SWV run's peak per sweep (pulse_peaks.measure: E_p, i_p, W½ above
    # a line between two windows; a cyclic SWV has two), else None
    pulse_peaks: tuple[dict, ...] | None = None

    @property
    def untrusted(self) -> tuple[UntrustedText, ...]:
        """The text this result holds from its inputs (the model's names and labels, and the
        run's notes that name its species and steps), apart from the numbers."""
        return tuple(_manifest_texts(self.manifest) + list(_texts(self.metadata, "/metadata")))


def _numerics_for(model: Model, numerics: Numerics | None) -> Numerics | None:
    """The numerics a run takes: passed through unchanged for solution and mixed models
    (Numerics() when None); for a surface model None, and anything but the default
    refused: surface.simulate integrates at fixed internal tolerances."""
    if numerics is not None and not isinstance(numerics, Numerics):
        raise InputError(f"numerics must be a Numerics, not {type(numerics).__name__}")
    if model.kind == "surface":
        if numerics is not None and numerics != Numerics():
            raise InputError(
                "a surface model integrates at fixed internal tolerances and takes no "
                "numerics (convergence.SURFACE_NOT_COVERED): leave numerics out"
            )
        return None
    return Numerics() if numerics is None else numerics


def _at_pH(model: Model, pH: float | None):
    """The library model at a pH: a mechanism's own pH, a surface or mixed model's square
    scheme; refused where no pH reaches the run (a simple model, a surface model without
    a square scheme)."""
    obj = model.model
    if pH is None:
        return obj
    if model.kind == "mechanism":
        if not obj.pH_dependent:
            raise InputError("pH reaches a mechanism with a pH-dependent step only; this one "
                             "has none: leave pH out")  # fmt: skip
        return series.apply(obj, Waveform(), series.PH, pH)[0]
    layer = obj.surface if model.kind == "mixed" else obj if model.kind == "surface" else None
    if layer is None or getattr(layer, "square", None) is None:
        raise InputError(
            f"pH reaches a mechanism or a square scheme only; this {model.kind} model has "
            "none: leave pH out"
        )
    return obj.at_pH(pH)


def _capacitance(Cdl_uF: float, cpe: ConstantPhase | None) -> tuple[float, tuple | None]:
    """(C_dl in F, the library's cpe pair in F s^(α−1)) of the arguments."""
    if cpe is not None:
        if not isinstance(cpe, ConstantPhase):
            raise InputError("cpe must be a ConstantPhase(Q_uF, alpha)")
        if Cdl_uF:
            raise InputError("a CPE replaces C_dl: give Cdl_uF or cpe, not both")
        return 0.0, (_number(cpe.Q_uF, "cpe.Q_uF") * UF_TO_F, _number(cpe.alpha, "cpe.alpha"))
    c = _number(Cdl_uF, "Cdl_uF")
    if not (math.isfinite(c) and c >= 0):
        raise InputError(f"Cdl_uF must be finite and ≥ 0, not {Cdl_uF!r}")
    return c * UF_TO_F, None


def _number(x, what: str) -> float:
    """float(x), or InputError naming the argument (a bool is not a number)."""
    if isinstance(x, bool):
        raise InputError(f"{what} must be a number, not {x!r}")
    try:
        return float(x)
    except (TypeError, ValueError):
        raise InputError(f"{what} must be a number, not {x!r}") from None


def _array(x, what: str) -> np.ndarray:
    """A 1-D float array, or InputError naming the argument."""
    try:
        a = np.asarray(x, float)
    except (TypeError, ValueError):
        raise InputError(f"{what} must be an array of numbers") from None
    if a.ndim != 1:
        raise InputError(f"{what} must be one-dimensional, not of shape {a.shape}")
    return a


def _frozen(a) -> np.ndarray | None:
    """A read-only copy of an array (None stays None): a result's arrays cannot be changed
    under its manifest, nor alias the library's object."""
    if a is None:
        return None
    out = np.array(a, float, copy=True)
    out.setflags(write=False)
    return out


def _jsonable(x):
    """A metadata record as JSON values: infinities as strings, numpy numbers as floats."""

    def default(o):
        if isinstance(o, np.generic):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        return str(o)

    return json.loads(json.dumps(provenance._finite_json(x), default=default))


def _cell(resistance: CellResistance | None) -> dict:
    """The run keywords of a cell record ({} without one); refused if malformed."""
    if resistance is None:
        return {}
    if not isinstance(resistance, CellResistance):
        raise InputError("resistance must be a CellResistance")
    try:
        resistance.validate()
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    return resistance.kwargs() if resistance.active else {}


def _runner(kind: str, electrode: Electrode, *, times=None, Cdl_F: float = 0.0, cpe=None,
            cell: dict | None = None):  # fmt: skip
    """run(obj, wave, numerics) for a model kind: the library function that runs it, as
    the app's Simulate, Series and Fit data call it."""
    cell = cell or {}

    def run(obj, wave: Waveform, numerics: Numerics | None):
        if kind == "surface":
            return surface.simulate(obj, engine.electrode_area_m2(electrode), wave,
                                    t_eval=times, Cdl_F=Cdl_F, cpe=cpe, **cell)  # fmt: skip
        if kind == "mixed":
            return mixed.simulate(obj, electrode, wave, t_eval=times, Cdl_F=Cdl_F,
                                  numerics=numerics, cpe=cpe, **cell)  # fmt: skip
        return engine.run(obj, electrode, wave, t_eval=times, Cdl_F=Cdl_F, numerics=numerics,
                          cpe=cpe, **cell)  # fmt: skip

    return run


def _call(fn, *args, **kwargs):
    """fn(...) with the library's refusals as the API's: ValueError → InputError,
    RuntimeError → SimulationError (the cause chained)."""
    try:
        return fn(*args, **kwargs)
    except EchemLabError:
        raise
    except ValueError as exc:
        raise InputError(str(exc)) from exc
    except RuntimeError as exc:
        raise SimulationError(str(exc)) from exc


def _check_types(electrode, waveform) -> None:
    """Refuse an electrode or waveform of the wrong type before anything runs."""
    if not isinstance(electrode, Electrode):
        raise InputError(f"electrode must be an Electrode, not {type(electrode).__name__}")
    if not isinstance(waveform, Waveform):
        raise InputError(f"waveform must be a Waveform, not {type(waveform).__name__}")
    _call(electrode.validate)


# What a run's notes add to its manifest, as the app's exports add them
_METADATA_KEYS = provenance.RUN_NOTE_KEYS


def simulate(
    model,
    waveform: Waveform,
    electrode: Electrode,
    *,
    numerics: Numerics | None = None,
    pH: float | None = None,
    times=None,
    Cdl_uF: float = 0.0,
    cpe: ConstantPhase | None = None,
    resistance: CellResistance | None = None,
    resolution_check: bool = False,
    limits: Limits | None = None,
    timeout_s: float | None = None,
) -> SimulationResult:
    """One run of any model kind (solution, surface or mixed), with its manifest.

    `waveform` is the technique (CV, LSV, CA, chronocoulometry, staircase, NPV, DPV, SWV)
    and how its data are sampled (Waveform.acquisition); `times` pins the output times
    (s; None: the library's own sampling). `numerics` goes through unchanged to a solution
    or mixed model (None: Numerics()); a surface model takes none (InputError unless it
    is None or the default). `pH`: a mechanism's pH, or a square scheme's (surface or
    mixed). `Cdl_uF` a double-layer capacitance, or `cpe` a ConstantPhase in its place;
    `resistance` an R_u law and R_p (CellResistance). `resolution_check` reruns at
    numerics.refined() and records the result (convergence.record) in the manifest, as the
    app's Check convergence button does; off, the manifest says no check was run. A
    surface model is not covered (fixed tolerances); a pulse technique is not offered here.
    `limits` (None: Limits()) bounds the run's size before it starts (LimitError).
    `timeout_s`: a cooperative deadline (TimeoutExceededError), checked before and after
    the run and the resolution check's run; a run in progress is not interrupted.
    """
    deadline = _Deadline(timeout_s)
    with _applied(limits) as budget:
        return _simulate(model, waveform, electrode, numerics, pH, times, Cdl_uF, cpe,
                         resistance, resolution_check, budget, deadline)  # fmt: skip


def _simulate(model, waveform, electrode, numerics, pH, times, Cdl_uF, cpe, resistance,
              resolution_check, budget: Limits, deadline: _Deadline):  # fmt: skip
    """simulate() under its budgets and deadline."""
    model = _as_model(model)
    _check_types(electrode, waveform)
    num = _numerics_for(model, numerics)
    obj = _at_pH(model, pH)
    Cdl_F, cpe_pair = _capacitance(Cdl_uF, cpe)
    cell = _cell(resistance)
    if times is not None:
        times = _array(times, "times")
    _run_budget(obj, model.kind, electrode, waveform, num, times, cpe_pair, budget)
    if resolution_check and num is not None:  # the check's run is the finer, larger one
        try:
            finer = convergence.finer_than(num)
        except ValueError:
            finer = None
        if finer is not None:
            _run_budget(obj, model.kind, electrode, waveform, finer, times, cpe_pair, budget)
    run = _runner(model.kind, electrode, times=times, Cdl_F=Cdl_F, cpe=cpe_pair, cell=cell)
    deadline.check("before the run")
    sim = _call(run, obj, waveform, num)
    deadline.check("after the run")
    check = None
    if resolution_check:
        covered, scope = convergence.coverage(obj)
        if not covered:
            check = convergence.not_checked(f"not checked: {scope}")
        elif waveform.is_pulse:
            raise InputError(
                "the resolution check of a pulse technique is offered in the app only "
                "(it compares the plotted datum): run it there, or leave it off"
            )
        else:
            baseline = "zero" if model.kind == "surface" else "nicholson"
            finer = _call(run, obj, waveform, _call(convergence.finer_than, num))
            deadline.check("after the resolution check's run")
            table = _call(convergence.compare, sim, finer, waveform, baseline)
            key = convergence.fingerprint(obj, electrode, waveform, num)
            check = convergence.record(table, num, scope, inputs=key)
    ran = (getattr(sim, "metadata", None) or {}).get("engine_choice", {}).get("ran")
    man = _call(provenance.manifest, obj, electrode, waveform, kind="simulation",
                numerics=num, ran=ran, check=check)  # fmt: skip
    if resistance is not None:
        man["resistance"] = resistance.record()
    # the record and field names of the app's Simulate, shared with it
    if cpe is not None:
        man["capacitance"] = provenance.capacitance_record("cpe", cpe_pair[0], cpe_pair[1],
                                                           "library")  # fmt: skip
    elif Cdl_uF:
        man["capacitance"] = provenance.capacitance_record("cdl", Cdl_F, 1.0, "library")
    if times is not None:  # pinned output times shape the averaging: recorded
        man["output_times"] = {"n": int(times.size), "first_s": _json_float(times[0]) if
                               times.size else None, "last_s": _json_float(times[-1]) if
                               times.size else None,
                               "sha256": provenance.sha256(np.ascontiguousarray(times, "<f8")
                                                           .tobytes())}  # fmt: skip
    meta = dict(getattr(sim, "metadata", None) or {})
    # The chemical-sense notes (sense.notes): at the run's pH, never a refusal. A mechanism
    # is checked as written with the run's pH, not as its resolved copy: that copy has the
    # deduced pKa written in and would lose "deduced from the cycle"
    checked = obj
    if model.kind == "mechanism" and pH is not None:
        checked = replace(model.model, pH=float(pH))
    sense_notes = sense.notes(checked)
    if sense_notes:
        meta["sense_notes"] = sense_notes
    for key in _METADATA_KEYS:
        if key in meta:
            man[key] = _jsonable(meta[key])
    return SimulationResult(
        time_s=_frozen(sim.time),
        potential_V=_frozen(sim.potential),
        current_A=_frozen(sim.current),
        charge_C=_frozen(getattr(sim, "charge", None)),
        pulse_peaks=None if times is not None else _pulse_peaks(sim, waveform),
        metadata=meta,
        manifest=_publish(man),
        raw=sim,
    )


def _pulse_peaks(sim, waveform: Waveform) -> tuple[dict, ...] | None:
    """The peaks of a DPV or SWV run, None for any other technique. (A run on
    pinned output times has none either: each time reads its nearest datum, which is not
    a voltammogram; the caller skips it.)"""
    if waveform.technique not in _pulse_peaks_mod.TECHNIQUES:
        return None
    try:
        return tuple(_pulse_peaks_mod.measure_run(sim, waveform))
    except ValueError:
        return None


# ------------------------------------------------------------------------ series
@dataclass(frozen=True, eq=False)
class SeriesResult:
    """A series: the key varied, its values, the table (one row per value: peaks on CV and
    LSV, the Cottrell line on CA, and a `status`), each run's curve (time_s, potential_V,
    current_A) by value, the values whose run failed, and one manifest for the series."""

    key: str
    values: tuple[float, ...]
    table: pd.DataFrame
    curves: dict[float, pd.DataFrame]
    failed: tuple[float, ...]
    manifest: dict

    @property
    def untrusted(self) -> tuple[UntrustedText, ...]:
        """The text this result holds from its inputs, apart from the numbers: the
        model's names and labels, and every row's `status` (a failed point's error repeats
        what the model or the library said of it)."""
        rows = [UntrustedText("/key", str(self.key))]  # may name a species
        rows += [UntrustedText(f"/table/status/{n}", str(s))
                 for n, s in enumerate(self.table["status"])]  # fmt: skip
        return tuple(_manifest_texts(self.manifest) + rows)


def run_series(
    model,
    waveform: Waveform,
    electrode: Electrode,
    key: str,
    values: Sequence[float],
    *,
    numerics: Numerics | None = None,
    limits: Limits | None = None,
    timeout_s: float | None = None,
    Cdl_uF: float = 0.0,
) -> SeriesResult:
    """Simulate `model` once per value of `key` and read every curve (series.run).

    Techniques: CV, LSV (peaks), CA (I against t^-½; with the waveform's observation
    "charge", chronocoulometry, q against t^½: series.anson_line), DPV and SWV
    (pulse_peaks: series.PULSE_COLUMNS). Keys: series.variable_keys
    ("W.scan_rate" on a ramp; a pulse's own keys, "W.frequency_Hz", "W.amplitude_V",
    "W.pulse_V", "W.t_pulse_s", "W.step_V", on DPV and SWV). Up to series.MAX_POINTS
    distinct finite values. `Cdl_uF`: a double-layer capacitance every DPV or SWV point
    runs with, its capacitive datum read beside the faradaic peak (background_A); refused
    on the other techniques, whose readers take the total current from zero. A point the
    model refuses, or whose run fails, does not stop the series: its
    row's `status` says why and its value is in `failed`. One manifest for the whole
    series. Solution and surface models; a mixed model is refused (the series module does
    not vary one).
    `limits` (None: Limits()) bounds every point's run before the series starts.
    `timeout_s`: a cooperative deadline (TimeoutExceededError), checked between points.
    """
    deadline = _Deadline(timeout_s)
    with _applied(limits) as budget:
        return _run_series(model, waveform, electrode, key, values, numerics, budget,
                           deadline, Cdl_uF)  # fmt: skip


def _run_series(model, waveform, electrode, key, values, numerics, budget: Limits,
                deadline: _Deadline, Cdl_uF: float = 0.0) -> SeriesResult:  # fmt: skip
    """run_series() under its budgets and deadline."""
    model = _as_model(model)
    _check_types(electrode, waveform)
    Cdl_F = _capacitance(Cdl_uF, None)[0]
    if Cdl_F and waveform.technique not in series.PULSE_TECHNIQUES:
        raise InputError("Cdl_uF applies to a DPV or SWV series (the capacitive datum is "
                         "read beside the pulse peak); CV and LSV peaks and the CA lines "
                         "are read on the total current, so a series of them runs "
                         "without")  # fmt: skip
    if model.kind == "mixed":
        raise InputError("a series varies a solution or surface model; a mixed model is "
                         "not supported (simulate each value with simulate())")  # fmt: skip
    num = _numerics_for(model, numerics)
    _series_budget(model, waveform, electrode, key, values, num, budget)
    run = _runner(model.kind, electrode, Cdl_F=Cdl_F)
    equilibrium = (num or Numerics()).equilibrium
    deadline.check("before the first point")
    result = _call(series.run, model.model, electrode, waveform, key, values,
                   lambda m, e, w: run(m, w, num),
                   lambda n, total: deadline.check(f"after point {n} of {total}"),
                   equilibrium)  # fmt: skip
    # numerics as the app's series records them: the run's own (a surface model's none)
    man = _call(provenance.manifest, model.model, electrode, waveform, kind="series",
                numerics=num, ran=None if not result.curves else "native")  # fmt: skip
    failed = tuple(float(v) for v, s in zip(result.table["value"], result.table["status"])
                   if str(s).startswith("error"))  # fmt: skip
    # the app's Series block (series.record), plus every point's status and the failed
    if Cdl_F:  # the record of simulate()'s C_dl, the same field names
        man["capacitance"] = provenance.capacitance_record("cdl", Cdl_F, 1.0, "library")
    man["series"] = series.record(model.model, electrode, waveform, result)
    man["series"]["failed"] = list(failed)
    man["series"]["status"] = [str(s) for s in result.table["status"]]
    return SeriesResult(
        key=result.key,
        values=tuple(float(v) for v in result.table["value"]),
        table=result.table,
        curves=result.curves,
        failed=failed,
        manifest=_publish(man),
    )


def _series_budget(model: Model, waveform, electrode, key, values, num, budget) -> None:
    """Every point of a series within the run budgets: the point as series.apply builds
    it (a value the model refuses is skipped here: the series reports it as failed)."""
    try:
        vals = [float(v) for v in values]
    except (TypeError, ValueError):
        return  # series.run refuses them by name
    if len(vals) > series.MAX_POINTS:
        return  # series.run refuses more than MAX_POINTS
    for v in vals:
        try:
            obj, wave = series.apply(model.model, waveform, key, v)[:2]
        except (ValueError, TypeError, KeyError):
            continue
        _run_budget(obj, model.kind, electrode, wave, num, None, None, budget)


def _json_float(x) -> float | None:
    """A float for a manifest, NaN as None (strict JSON)."""
    x = float(x)
    return x if math.isfinite(x) else None


# ------------------------------------------------------------------------ fit
@dataclass(frozen=True, eq=False)
class Dataset:
    """One measured curve to fit.

    potential_V and current (in `current_unit`, one of CURRENT_UNITS) are arrays of the
    same length; time_s the recorded times (None: rebuilt from the scan rate, as the app
    does). `waveform` is the programme it was recorded with (its scan rate, vertices,
    n_cycles, acquisition). `pH` this dataset's pH (a pH series: a mechanism's pH or a
    square scheme's; None: the model's own). Preprocessing, as fit.Sweep: `segments`
    fitted (1, 2, ... in recording order; None all), `windows` {segment: (E_low, E_high)},
    `window` one (E_low, E_high) on every segment, `background` fitted with the model,
    `cycles_before` cycles of the same programme recorded before this one when it is a
    cycle cut from a longer file. `source_bytes` the file's bytes, hashed into the manifest
    (None: the arrays are hashed); `columns` how it was read (recorded as given).
    """

    name: str
    potential_V: np.ndarray | None
    current: np.ndarray
    waveform: Waveform
    time_s: np.ndarray | None = None
    current_unit: str = "A"
    pH: float | None = None
    segments: tuple[int, ...] | None = None
    windows: dict[int, tuple[float, float]] | None = None
    window: tuple[float, float] | None = None
    background: Background | None = None
    cycles_before: int = 0
    source_bytes: bytes | None = None
    columns: dict | None = None

    def current_A(self) -> np.ndarray:
        """The current in A."""
        if self.current_unit not in CURRENT_UNITS:
            raise InputError(f"{self.name}: current_unit must be one of "
                             f"{', '.join(CURRENT_UNITS)}, not {self.current_unit!r}")  # fmt: skip
        i = np.asarray(self.current, float)
        factor = CURRENT_UNITS[self.current_unit]
        return i if factor == 1.0 else i * factor  # A as given: the very same numbers

    def digest_bytes(self) -> bytes:
        """What the manifest hashes: the file's bytes, else the float64 arrays."""
        if self.source_bytes is not None:
            return bytes(self.source_bytes)
        parts = [self.potential_V, self.current, self.time_s]
        return b"".join(np.ascontiguousarray(np.asarray(a, "<f8")).tobytes()
                        for a in parts if a is not None)  # fmt: skip


@dataclass(frozen=True)
class FitSpec:
    """What a fit moves, and how.

    `shared`: the parameters fitted, one value for every dataset (Model.fit_keys(), the
    cell's keys, "CPE.alpha"; CAPACITANCE too for a CPE with share_Q, one Q for all).
    `per_dataset`: what takes its own value in each dataset; only CAPACITANCE ("Cdl_uF": a
    C_dl per dataset, or with `capacitance` a CPE's Q per dataset) may. A model parameter
    that differs between datasets cannot be fitted: give each its own fit. `limits` narrows a
    parameter's search range ({name: (lower, upper)}, lab units). `max_evaluations`,
    `workers` (processes; None all CPUs), `time_limit_s` (FitStoppedError past it),
    `cdl_start_uF` and `resolution_check` are fit.fit_sweeps' own.
    """

    shared: tuple[str, ...]
    per_dataset: tuple[str, ...] = ()
    capacitance: CPE | None = None
    resistance: CellResistance | None = None
    limits: dict[str, tuple[float, float]] | None = None
    max_evaluations: int = 80
    workers: int | None = None
    time_limit_s: float | None = None
    cdl_start_uF: float | None = None
    resolution_check: bool = True

    def names(self) -> list[str]:
        """The fit names, in fit.fit_sweeps' form: shared first, then per dataset."""
        shared, per = list(self.shared), list(self.per_dataset)
        if isinstance(self.shared, str) or isinstance(self.per_dataset, str):
            raise InputError("shared and per_dataset are sequences of names, not one string")
        # where the capacitance goes says what CPE.share_Q says
        one_q = self.capacitance is not None and bool(self.capacitance.share_Q)
        if CAPACITANCE in shared and not one_q:
            raise InputError(f"'{CAPACITANCE}' is per dataset: put it in per_dataset (shared "
                             "only for a CPE with share_Q=True: one Q for all)")  # fmt: skip
        if CAPACITANCE in per and one_q:
            raise InputError(f"a CPE with share_Q=True fits one Q for every dataset: put "
                             f"'{CAPACITANCE}' in shared")  # fmt: skip
        stray = [n for n in per if n != CAPACITANCE]
        if stray:
            raise InputError(f"only '{CAPACITANCE}' can differ between datasets, not {stray}: "
                             "model parameters are shared (fit datasets apart to compare "
                             "them)")  # fmt: skip
        names = [*shared, *per]
        if len(set(names)) != len(names):
            raise InputError(f"a name is given twice: {names}")
        return names


@dataclass(frozen=True, eq=False)
class DatasetFit:
    """One dataset's part of a fit: its capacitance (C_dl in µF, or a CPE's Q in
    µF s^(α−1); NaN when not fitted) and its σ (conditional on the shared parameters),
    quality, points fitted, and the curves (fitted_A is the model at the best fit;
    background_A the fitted background, or None). Arrays are read-only copies. A CA dataset
    (Cottrell): measured_A and fitted_A are |I|, as the fit runs on magnitudes, fitted_A NaN
    where t ≤ 0; its capacitance NaN."""

    name: str
    potential_V: np.ndarray | None
    measured_A: np.ndarray
    fitted_A: np.ndarray
    capacitance: float
    capacitance_err: float
    r2: float
    rmse_A: float
    n_points: int
    background_A: np.ndarray | None = None
    background_coef: dict[str, float] | None = None
    time_s: np.ndarray | None = None  # a CA dataset: its times (fitted where t > 0)


@dataclass(frozen=True, eq=False)
class FitResult:
    """A fit: the shared values and their 1σ (lower bounds: white noise and a correct
    model), quality over every dataset, the per-dataset parts, the identifiability and
    accuracy warnings, the resolution check's block and the manifest. `outcome` is the
    library's fit.FitOutcome (internal, outside SemVer)."""

    values: dict[str, float]
    errors: dict[str, float]
    success: bool
    message: str
    r2: float
    rmse_A: float
    n_points: int
    n_evaluations: int
    datasets: tuple[DatasetFit, ...]
    warnings: tuple[str, ...]
    correlation: dict | None
    convergence: dict | None
    manifest: dict
    outcome: object = field(default=None, repr=False)
    # Peak charge and electroactive amount per dataset (peak_charge.report; also
    # the manifest's fit.peak_charge block), or why it is not available
    peak_charge: dict | None = None
    # the manifest before redaction, which write_manifest's `include` reads (internal)
    _full_manifest: dict | None = field(default=None, repr=False)

    @property
    def untrusted(self) -> tuple[UntrustedText, ...]:
        """The text this result holds from its inputs, apart from the numbers: the
        model's names, the dataset records (names, headers, columns), the per-file names,
        the parameter names and warnings; each dataset's name and every warning."""
        own = [UntrustedText(f"/datasets/{n}/name", str(d.name))
               for n, d in enumerate(self.datasets)]  # fmt: skip
        own += [UntrustedText(f"/warnings/{n}", str(w)) for n, w in enumerate(self.warnings)]
        # parameter names key the values, errors and correlations; the check's rows name
        # the datasets; the peak charge's sweeps too
        for name in ("values", "errors", "correlation", "convergence", "peak_charge"):
            own += _texts(getattr(self, name) or {}, f"/{name}")
        return tuple(_manifest_texts(self.manifest) + own)


ERRORS_MEANING = (
    "lower bound, not a full uncertainty: 1 sigma assuming white noise and a correct "
    "model; capacitance errors are conditional on the shared parameters"
)


def _sweep(ds: Dataset) -> _fit.Sweep:
    """The fit.Sweep of a Dataset."""
    if not isinstance(ds, Dataset):
        raise InputError(f"datasets are Dataset objects, not {type(ds).__name__}")
    if not isinstance(ds.waveform, Waveform):
        raise InputError(f"{ds.name}: waveform must be a Waveform")
    _check_arrays(ds)
    segs = None if ds.segments is None else tuple(ds.segments)
    return _fit.Sweep(ds.name, ds.potential_V, ds.current_A(), ds.waveform, ds.time_s, ds.pH,
                      window=ds.window, segments=segs, windows=ds.windows or None,
                      background=ds.background, cycles_before=ds.cycles_before)  # fmt: skip


def _check_arrays(ds: Dataset) -> None:
    """A dataset's arrays: one-dimensional and of one length; too few points is
    the library's own refusal, with its message (fit_folder.py's rows keep it)."""
    i = _array(ds.current, f"{ds.name}: current")
    for a, what in ((ds.potential_V, "potential_V"), (ds.time_s, "time_s")):
        if a is not None and _array(a, f"{ds.name}: {what}").size != i.size:
            raise InputError(f"{ds.name}: {what} and current differ in length")


def _fit_ca(model: Model, ds: Dataset, electrode: Electrode, spec: FitSpec):
    """The Cottrell fit of one CA step, its resolution-check block set as fit_folder.py
    sets it (a closed form: nothing to refine)."""
    if model.kind != "simple":
        raise InputError(
            "a CA fit is the closed-form Cottrell fit of a simple model (E, planar): "
            "surface, mixed and mechanism models refuse CA fits"
        )
    if ds.time_s is None:
        raise InputError(f"{ds.name}: a CA dataset needs its times")
    _check_arrays(ds)
    # What the Cottrell fit does not take is refused, not silently ignored
    unused = [what for what, given in (
        ("shared names other than D_cm2_s", set(spec.shared) - {"D_cm2_s"}),
        ("per_dataset", spec.per_dataset), ("limits", spec.limits),
        ("capacitance", spec.capacitance), ("resistance", spec.resistance),
        ("segments", ds.segments), ("windows", ds.windows), ("window", ds.window),
        ("background", ds.background), ("cycles_before", ds.cycles_before),
        ("pH", ds.pH)) if given]  # fmt: skip
    if unused:
        raise InputError(f"{ds.name}: a CA dataset is the Cottrell fit of D and a constant "
                         f"background, which takes no {', '.join(unused)}")  # fmt: skip
    out = _call(_fit.fit_cottrell_transient, ds.time_s, ds.current_A(), model.model, electrode)
    out.convergence = (
        convergence.not_checked(f"not checked: {convergence.CLOSED_FORM}")
        if spec.resolution_check
        else convergence.not_checked(convergence.TURNED_OFF, turned_off=True)
    )
    return out


def _outcome(model: Model, datasets: list[Dataset], electrode: Electrode, spec: FitSpec,
             numerics: Numerics, deadline: _Deadline):  # fmt: skip
    """fit.fit_sweeps (or the Cottrell fit) of the datasets: the library's FitOutcome."""
    ca = [ds.waveform.technique == "CA" for ds in datasets]
    if any(ca):
        if len(datasets) != 1:
            raise InputError("a CA fit takes one dataset (a Cottrell fit per step)")
        # a closed form, no simulation: the model and the data are what it holds
        budget = _limits.current()
        _model_budget(model.model, budget)
        budget.check("max_rows", int(np.size(datasets[0].current)),
                     f"points of dataset {datasets[0].name!r}")  # fmt: skip
        deadline.check("before the Cottrell fit")
        return _fit_ca(model, datasets[0], electrode, spec)
    sweeps = [_sweep(ds) for ds in datasets]
    budget = _limits.current()
    names = spec.names()
    _fit_budget(model, datasets, electrode, spec, names, numerics, budget)

    def count(p: _fit.FitProgress) -> None:
        """fit_sweeps' progress callback: every round simulates each dataset once, the
        Jacobian's rounds included (least_squares does not count those in max_evaluations),
        so the simulations run are counted here and refused past the budget."""
        budget.check("max_fit_simulations", p.rounds * len(sweeps),
                     "simulations run by the fit, the Jacobian's included")  # fmt: skip
        deadline.check(f"after round {p.rounds} of the fit", p.best_values)

    deadline.check("before the fit")

    n_proc = _fit_processes(spec, len(sweeps), names)
    _lease_processes(n_proc, budget)
    try:
        return _call(
            _fit.fit_sweeps, sweeps, model.model, electrode, names,
            max_evaluations=spec.max_evaluations, workers=spec.workers, limits=spec.limits,
            numerics=numerics, progress=count, time_limit_s=spec.time_limit_s,
            cdl_start_uF=spec.cdl_start_uF, capacitance=spec.capacitance,
            resistance=spec.resistance, resolution_check=spec.resolution_check,
        )  # fmt: skip
    except SimulationError as exc:
        cause = exc.__cause__
        if isinstance(cause, _fit.FitStopped):
            best = dict(cause.progress.best_values) if cause.progress is not None else {}
            raise FitStoppedError(str(cause), best) from cause
        raise
    finally:
        _release_processes(n_proc)


def _fit_budget(model: Model, datasets, electrode, spec: FitSpec, names, numerics,
                budget: Limits) -> None:  # fmt: skip
    """A fit's size within the budget before it starts: datasets, optimiser
    variables, the simulations it may run (Jacobian included), and every dataset's run
    (its programme, output times, states)."""
    n = len(datasets)
    budget.check("max_datasets", n, "datasets in one fit")
    n_vars = _optimiser_variables(model, spec, names, n)
    budget.check("max_optimiser_variables", n_vars, "variables of the optimiser")
    if isinstance(spec.max_evaluations, bool) or not isinstance(spec.max_evaluations, Integral):
        raise InputError(f"max_evaluations must be an integer, not {spec.max_evaluations!r}")
    # least_squares runs up to about max_evaluations × (1 + variables) rounds (its Jacobian's
    # forward differences are not counted in max_evaluations: fit.FitProgress), each round
    # one simulation per dataset, plus one resolution-check run per dataset
    budget.check("max_fit_simulations", spec.max_evaluations * (1 + n_vars) * n + n,
                 "simulations the fit may run: max_evaluations × (1 + variables) × "
                 "datasets, the Jacobian's included")  # fmt: skip
    # a CPE's branches depend on the run's length and finest interval, not on Q or α; a
    # malformed CPE is the library's refusal
    cpe = spec.capacitance
    pair = None
    if cpe is not None:
        _call(cpe.validate)
        pair = (1.0, 0.5) if float(cpe.alpha) < 1.0 else None
    # the end-of-fit resolution check reruns every dataset at refined numerics (a finer
    # mesh): its runs are the largest the fit makes
    num = numerics
    if spec.resolution_check and isinstance(numerics, Numerics) and model.kind != "surface":
        try:
            num = convergence.finer_than(numerics)
        except ValueError:
            num = numerics
    for ds in datasets:
        n_pts = int(np.size(ds.current))
        budget.check("max_rows", n_pts, f"points of dataset {ds.name!r}")
        try:
            obj = model.model if ds.pH is None else _at_pH(model, ds.pH)
        except InputError:  # a pH this model does not read: fit_sweeps decides
            obj = model.model
        _run_budget(obj, model.kind, electrode, ds.waveform, num, _fit_times(ds, n_pts),
                    pair, budget)  # fmt: skip


def _optimiser_variables(model: Model, spec: FitSpec, names, n: int) -> int:
    """The optimiser's variables: the shared names but the capacitance, plus the
    capacitance where it is a variable: behind R_u (the model's Ru_ohm, or an R_u law),
    one per dataset (or one shared Q); otherwise each dataset's C_dl or Q is projected
    linearly and is no variable."""
    base = len([k for k in names if k != CAPACITANCE])
    cell = spec.resistance
    behind = float(getattr(model.model, "Ru_ohm", 0.0) or 0.0) > 0 or (
        cell is not None and getattr(cell, "law", None) is not None
    )
    if not behind:
        return base
    return base + (n if CAPACITANCE in spec.per_dataset else int(CAPACITANCE in names))


def _fit_times(ds: Dataset, n_pts: int):
    """The times a fit simulates a dataset at: its recorded times, else as many as its
    points over its programme (the fit rebuilds them from the scan rate), so the run's
    output times, CPE ladder and memory are counted on the fit's grid, not on a
    default one."""
    if ds.time_s is not None:
        return np.asarray(ds.time_s, float)
    try:
        end = solution._programme(ds.waveform)[-1][1]
    except (ValueError, ArithmeticError, *_MALFORMED):
        return None
    return np.linspace(0.0, end, max(n_pts, 2))


_PROCESS_LOCK = threading.Lock()
_processes_in_use = 0  # worker processes of the API fits running now, in this process


def _fit_processes(spec: FitSpec, n_datasets: int, names) -> int:
    """Worker processes a fit's pool may start: fit._pool_size's count (one per simulation
    of the largest batch, at most `workers`); 0 for a serial fit."""
    n_model = len([k for k in names if k != CAPACITANCE])
    # the larger of fit_sweeps' batch and _fit_coupled's (behind R_u a shared Q column and
    # one column per dataset's own capacitance join it)
    batch = (max(n_model, 1) + 1) * n_datasets + n_datasets
    size = _fit._pool_size(spec.workers, n_datasets, batch)
    return size if size > 1 else 0


def _lease_processes(n: int, budget: Limits) -> None:
    """Count a fit's worker processes against max_fit_processes, over every API fit running
    at once in this process (threads: two app sessions, a script's thread pool). The fit
    module keeps one pool and gives a concurrent fit a private one; this budget is what
    stops private pools from growing without bound."""
    global _processes_in_use
    if not n:
        return
    with _PROCESS_LOCK:
        total = _processes_in_use + n
        budget.check("max_fit_processes", total, "worker processes of the fits running at "
                     "once")  # fmt: skip
        _processes_in_use = total


def _release_processes(n: int) -> None:
    """Give back what _lease_processes counted."""
    global _processes_in_use
    if not n:
        return
    with _PROCESS_LOCK:
        _processes_in_use -= n


def _dataset_fit(sf, cpe: bool) -> DatasetFit:
    """A DatasetFit of a fit.SweepFit."""
    cap, err = (sf.cpe_Q_uF, sf.cpe_Q_err_uF) if cpe else (sf.cdl_uF, sf.cdl_err_uF)
    return DatasetFit(
        name=sf.name, potential_V=_frozen(sf.potential), measured_A=_frozen(sf.measured_A),
        fitted_A=_frozen(sf.simulated_A),
        capacitance=math.nan if cap is None else float(cap),
        capacitance_err=math.nan if err is None else float(err),
        r2=float(sf.r2), rmse_A=float(sf.rmse_A), n_points=int(sf.n_points),
        background_A=_frozen(sf.background_A),
        background_coef=None if sf.background_coef is None else dict(sf.background_coef),
    )  # fmt: skip


def _ca_fit(ds: Dataset, out) -> DatasetFit:
    """A DatasetFit of a Cottrell fit: |I| measured and fitted on the
    dataset's times, the points with t > 0 counted."""
    t = np.asarray(ds.time_s, float)
    return DatasetFit(
        name=ds.name, potential_V=None, measured_A=_frozen(np.abs(ds.current_A())),
        fitted_A=_frozen(out.simulated_current), capacitance=math.nan,
        capacitance_err=math.nan, r2=float(out.r2), rmse_A=float(out.rmse_A),
        n_points=int(np.count_nonzero(t > 0)), time_s=_frozen(t),
    )  # fmt: skip


def _fit_manifest(model: Model, datasets, electrode, spec: FitSpec, numerics, out) -> dict:
    """The fit's manifest: as the app's Fit data writes it (datasets with their hash, how
    they were read and what was fitted; shared values, 1σ, per-dataset parts)."""
    by_name = {sf.name: sf for sf in out.sweeps}
    records = []
    for ds in datasets:
        sf = by_name.get(ds.name)
        extra = {"waveform": asdict(ds.waveform), "pH": ds.pH, "current_unit": ds.current_unit}
        if ds.waveform.technique != "CA":
            n = None if sf is None else sf.n_points
            extra |= provenance.fit_choice_record(ds.segments, ds.windows, n, ds.background)
            if ds.window is not None:  # one window on every segment
                extra["fit_window_V"] = [float(min(ds.window)), float(max(ds.window))]
        if ds.cycles_before:
            extra["cycles_before"] = ds.cycles_before
        hashed = "file bytes" if ds.source_bytes is not None else "float64 arrays"
        records.append(provenance.dataset_record(ds.name, ds.digest_bytes(), columns=ds.columns,
                                                 hashed=hashed, **extra))  # fmt: skip
    cpe = out.capacitance is not None
    record = {
        "parameters": spec.names() if datasets[0].waveform.technique != "CA" else ["D_cm2_s"],
        "shared": out.values,
        "errors_1sigma": out.errors,
        "errors_1sigma_meaning": ERRORS_MEANING,
        "bounds": {k: list(v) for k, v in (spec.limits or {}).items()},
        "identifiability_warnings": out.warnings,
        "correlation": out.correlation,
        "model": out.model,
        "per_file": [
            {"file": sf.name,
             "scan_rate_V_s": None if _wave_of(datasets, sf.name).is_pulse
             else sf.scan_rate_V_s,
             **({"CPE_Q_uF": sf.cpe_Q_uF, "CPE_Q_err_uF": sf.cpe_Q_err_uF} if cpe
                else {"Cdl_uF": sf.cdl_uF, "Cdl_err_uF": sf.cdl_err_uF}),
             "rmse_A": sf.rmse_A, "r2": sf.r2, "n_points": sf.n_points,
             **({"background_coef": sf.background_coef} if sf.background_coef else {})}
            for sf in out.sweeps
        ],
        **({"capacitance": out.capacitance} if cpe else {}),
        **({"resistance": out.resistance} if out.resistance is not None else {}),
        "n_points": out.n_points,
        "rmse_A": out.rmse_A,
        "r2": out.r2,
        "simulation_rounds": out.n_evaluations,
        "max_evaluations": spec.max_evaluations,
        "time_limit_s": spec.time_limit_s,
        "message": out.message,
        "weighting": "each file scaled by its own max |I|",
        "via": "echemlab.api.fit",
    }  # fmt: skip
    wave = datasets[0].waveform
    ran = "native" if wave.technique == "CA" else None
    return _call(provenance.manifest, model.model, electrode, wave, kind="fit",
                 datasets=records, fit=record, numerics=numerics, ran=ran,
                 check=out.convergence)  # fmt: skip


def _wave_of(datasets, name: str) -> Waveform:
    """The waveform of the dataset called `name`."""
    return next(ds.waveform for ds in datasets if ds.name == name)


def fit(
    model,
    datasets: Sequence[Dataset],
    spec: FitSpec,
    electrode: Electrode,
    *,
    numerics: Numerics | None = None,
    limits: Limits | None = None,
    timeout_s: float | None = None,
) -> FitResult:
    """Fit one dataset, or several together (a global fit), with its manifest.

    Several datasets (a scan-rate series, a pH series) are fitted together: every
    parameter in spec.shared takes one value for all of them, CAPACITANCE (spec
    .per_dataset) one per dataset, each dataset weighted by its own peak current; this is
    fit.fit_sweeps, the same fit as the app's Fit data tab. A CA dataset is fitted alone
    by the closed-form Cottrell fit of D and a constant background: spec.shared empty or
    ("D_cm2_s",), and no limits, capacitance, resistance or preprocessing (refused, not
    ignored). `numerics` as simulate's (a surface model takes none). `limits` (None:
    Limits()) bounds the fit before it starts and counts its simulations as it runs
    (LimitError). `timeout_s`: a cooperative deadline over the whole call
    (TimeoutExceededError with the best point so far), checked before the fit, after each
    round (also while a parallel batch runs) and after the resolution check and the pool's
    shutdown; unlike spec.time_limit_s, which bounds the optimisation alone.
    """
    deadline = _Deadline(timeout_s)
    with _applied(limits):
        return _fit_api(model, datasets, spec, electrode, numerics, deadline)


def _fit_api(model, datasets, spec, electrode, numerics, deadline: _Deadline) -> FitResult:
    """fit() under its budgets and deadline."""
    model = _as_model(model)
    if not isinstance(spec, FitSpec):
        raise InputError(f"spec must be a FitSpec, not {type(spec).__name__}")
    if isinstance(datasets, Dataset):
        datasets = [datasets]
    datasets = list(datasets)
    if not datasets:
        raise InputError("no datasets to fit")
    for ds in datasets:
        if not isinstance(ds, Dataset):
            raise InputError(f"datasets are Dataset objects, not {type(ds).__name__}")
    names = [ds.name for ds in datasets]
    if len(set(names)) != len(names):
        raise InputError(f"dataset names must be distinct: {names}")
    _check_types(electrode, datasets[0].waveform)
    num = _numerics_for(model, numerics)
    # fit_sweeps takes a Numerics for every model (a surface model's is unused)
    out = _outcome(model, datasets, electrode, spec, num or Numerics(), deadline)
    # the end-of-fit resolution check and the pool's shutdown run inside fit_sweeps
    # after its last round: the deadline is checked again once they are done
    deadline.check("after the fit's resolution check and pool shutdown", out.values)
    cpe = out.capacitance is not None
    man = _fit_manifest(model, datasets, electrode, spec, num, out)
    # Post-processing of the fit's own parts, added to the manifest's fit block
    waves = [ds.waveform for ds in datasets]
    charge = _peak_charge.report_or_reason(model.model, electrode, out, waves)
    man["fit"]["peak_charge"] = charge
    if datasets[0].waveform.technique == "CA":
        parts = (_ca_fit(datasets[0], out),)
    else:
        parts = tuple(_dataset_fit(sf, cpe) for sf in out.sweeps)
    return FitResult(
        values=dict(out.values),
        errors=dict(out.errors),
        success=bool(out.success),
        message=str(out.message),
        r2=float(out.r2),
        rmse_A=float(out.rmse_A),
        n_points=sum(d.n_points for d in parts) if not out.sweeps else int(out.n_points),
        n_evaluations=int(out.n_evaluations),
        datasets=parts,
        warnings=tuple(out.warnings),
        correlation=copy.deepcopy(out.correlation),
        convergence=copy.deepcopy(out.convergence),
        manifest=_publish(man),
        outcome=out,
        _full_manifest=man,
        peak_charge=copy.deepcopy(charge),
    )


# ------------------------------------------------------------------------ calibration
@dataclass(frozen=True, eq=False)
class CalibrationResult:
    """A calibration line from measured peaks (manual chapter 16).

    `mode` "calibration" or "standard_addition"; `technique` DPV, SWV or CV. The line of
    |i_p| (A) on c (M): `sensitivity_A_per_M` (its slope b) with its 1σ standard error,
    per unit area when `area_cm2` was given (else None), `intercept_A` and its 1σ, `r2`,
    `weighted`. `s_A` the standard deviation the LOD and LOQ rest on and `s_source`
    "blank" (the blanks' responses) or "residual" (s_y/x of the line); `lod_M` = 3.3·s/b
    and `loq_M` = 10·s/b (ICH Q2(R1)); NaN for a standard addition. `linear_range_M`
    (low, high) of the standards fitted, from the LOQ up; None for a standard addition.
    `lack_of_fit` the F test's record, or None without replicates at ≥ 3 levels.
    `standard_addition` c_x, its 1σ and 95 % interval (and for the original sample), or
    None. `table` one row per file (concentration, role, E_p, i_p, signal, used, fitted,
    residual, standardised residual, status). `warnings`, and the manifest."""

    mode: str
    technique: str
    sensitivity_A_per_M: float
    sensitivity_err_A_per_M: float
    sensitivity_A_per_M_cm2: float | None
    intercept_A: float
    intercept_err_A: float
    r2: float
    weighted: bool
    s_A: float
    s_source: str | None
    lod_M: float
    loq_M: float
    linear_range_M: tuple[float, float] | None
    lack_of_fit: dict | None
    standard_addition: dict | None
    table: pd.DataFrame
    warnings: tuple[str, ...]
    manifest: dict
    # the manifest before redaction, which write_manifest's `include` reads (internal)
    _full_manifest: dict | None = field(default=None, repr=False)

    @property
    def untrusted(self) -> tuple[UntrustedText, ...]:
        """The text this result holds from its inputs, apart from the numbers: the
        dataset records, every file's name and status, the warnings."""
        own = [UntrustedText(f"/table/{col}/{n}", str(v))
               for col in ("file", "status", "warning") if col in self.table
               for n, v in enumerate(self.table[col]) if isinstance(v, str)]  # fmt: skip
        own += [UntrustedText(f"/warnings/{n}", str(w)) for n, w in enumerate(self.warnings)]
        return tuple(_manifest_texts(self.manifest) + own)


def calibrate(
    source,
    *,
    technique: str | None = None,
    concentrations=None,
    mode: str = "calibration",
    sweep: str = "out",
    baseline: BaselineSpec | None = None,
    smooth_V: float | None = None,
    area_cm2: float | None = None,
    weights: str = "auto",
    range_M: tuple[float, float] | None = None,
    dilution: float = 1.0,
    pattern: str = "*.txt",
    potential_column: int | None = None,
    current_column: int | None = None,
    current_unit: str | None = None,
    sign: float | None = None,
    limits: Limits | None = None,
) -> CalibrationResult:
    """A calibration line (or a standard addition) from measured DPV, SWV or CV peaks.

    `source`: a folder (str or Path) of text exports, read with the bounded readers (the
    files `pattern` finds; `technique` required; columns by name unless given; the
    current unit from the column's name unless `current_unit`; a DPV's peak sign from the
    data unless `sign`), or a sequence of Dataset (technique, peak sign and scan rate from
    each one's waveform). The concentration of each file comes from its name
    (`calibrate.detect_conc`: '10uM', 'c=0.5mM', '2.5 µM', '1e-6M'; 'blank' or 0 is a
    blank) unless `concentrations` gives one per Dataset, in M.

    The peak: `pulse_peaks.measure` (DPV, SWV) or `peaks.measure_cv` (CV), on `sweep`
    "out" (a CV's forward sweep) or "return", with `baseline` (BaselineSpec; None the
    reader's default) and `smooth_V`. `mode` "calibration" or "standard_addition" (x the
    added concentration; `dilution` the factor back to the sample). `weights` "auto"
    ("model" when every level has ≥ 3 replicates and there are ≥ 3 levels, else none),
    "none", "model" (1/s² from a line of the levels' SDs against their mean signal) or
    "replicates" (each level's own 1/s²). `range_M` (low,
    high) the standards fitted; `area_cm2` for the sensitivity per area. `limits`: the
    budgets (max_calibration_files and the readers' own); LimitError past one."""
    with _applied(limits):
        try:
            return _calibrate(source, technique, concentrations, mode, sweep, baseline,
                              smooth_V, area_cm2, weights, range_M, dilution, pattern,
                              potential_column, current_column, current_unit, sign)  # fmt: skip
        except (LimitError, EchemLabError):
            raise
        except ValueError as exc:
            raise InputError(str(exc)) from exc


def _calibrate(source, technique, concentrations, mode, sweep, baseline, smooth_V, area_cm2,
               weights, range_M, dilution, pattern, potential_column, current_column,
               current_unit, sign) -> CalibrationResult:  # fmt: skip
    """calibrate() under its budgets."""
    if sign is not None and (isinstance(sign, bool) or sign not in (1, -1)):
        raise InputError(f"sign is +1, −1 or None, not {sign!r}")
    # argument types checked here, so a wrong one is an InputError, not a TypeError from
    # deep inside
    smooth_V = None if smooth_V is None else _number(smooth_V, "smooth_V")
    area_cm2 = None if area_cm2 is None else _number(area_cm2, "area_cm2")
    dilution = _number(dilution, "dilution")
    if range_M is not None:
        if not isinstance(range_M, (tuple, list, np.ndarray)) or len(range_M) != 2:
            raise InputError(f"range_M is (low, high) in M, not {range_M!r}")
        range_M = (_number(range_M[0], "range_M"), _number(range_M[1], "range_M"))
    if current_unit is not None and not isinstance(current_unit, str):
        raise InputError(f"current_unit is one of {', '.join(CURRENT_UNITS)}, not "
                         f"{current_unit!r}")  # fmt: skip
    for what, text, allowed in (("mode", mode, _calibrate_mod.MODES),
                                ("sweep", sweep, _calibrate_mod.SWEEPS),
                                ("weights", weights, _calibrate_mod.WEIGHTS)):  # fmt: skip
        if not isinstance(text, str) or text not in allowed:
            raise InputError(f"{what} must be one of {allowed}, not {text!r}")
    if not isinstance(pattern, str):
        raise InputError(f"pattern is a glob string, not {pattern!r}")
    if baseline is not None and not isinstance(baseline, BaselineSpec):
        raise InputError(f"baseline must be a BaselineSpec, not {type(baseline).__name__}")
    unread: list[dict] = []
    if isinstance(source, (str, Path)):
        if technique is None:
            raise InputError("a folder needs its technique: DPV, SWV or CV")
        if concentrations is not None:
            raise InputError("concentrations go with Datasets; a folder's come from its names")
        if current_unit is not None and current_unit not in _calibrate_mod.UNIT_FACTORS:
            raise InputError(f"current_unit must be one of {', '.join(CURRENT_UNITS)}, not "
                             f"{current_unit!r}")  # fmt: skip
        for what, col in (("potential_column", potential_column),
                          ("current_column", current_column)):  # fmt: skip
            if col is not None and (isinstance(col, bool) or not isinstance(col, Integral)
                                    or col < 0):  # fmt: skip
                raise InputError(f"{what} is a column index ≥ 0, not {col!r}")
        how = _calibrate_mod.ReadSettings(pattern, potential_column, current_column,
                                          current_unit, sign)  # fmt: skip
        curves, refused, unread = _calibrate_mod.read_folder(Path(source), technique, how)
        via = "echemlab.api.calibrate (folder)"
    else:
        curves, technique = _calibration_curves(source, technique, concentrations, sign)
        refused, via = [], "echemlab.api.calibrate (datasets)"
    _limits.current().check("max_calibration_files", len(curves) + len(unread),
                            "files in one calibration")  # fmt: skip
    if not curves:
        raise InputError("no file could be read: " + "; ".join(f"{n}: {w}" for n, w in refused))
    how = _calibrate_mod.PeakSettings(technique, sweep, baseline, smooth_V)
    summary, table = _calibrate_mod.analyse(curves, how, mode=mode, weights=weights,
                                            range_M=range_M, area_cm2=area_cm2,
                                            dilution=dilution, refused=refused)  # fmt: skip
    man = _calibrate_mod.manifest(curves, summary, table, unread, via)
    fit_rec, det = summary["fit"], summary.get("detection") or {}
    nan = math.nan
    lr = summary.get("linear_range_M")
    sa = summary.get("standard_addition")
    return CalibrationResult(
        mode=mode,
        technique=technique,
        sensitivity_A_per_M=float(summary["sensitivity_A_per_M"]),
        sensitivity_err_A_per_M=float(summary["sensitivity_err_A_per_M"]),
        sensitivity_A_per_M_cm2=summary["sensitivity_A_per_M_cm2"],
        intercept_A=float(fit_rec["intercept_A"]),
        intercept_err_A=float(fit_rec["intercept_err_A"]),
        r2=float(fit_rec["r2"]),
        weighted=fit_rec["weights"].startswith("weighted"),
        s_A=float(det.get("s_A", nan)),
        s_source=det.get("s_source"),
        lod_M=float(det.get("LOD_M", nan)),
        loq_M=float(det.get("LOQ_M", nan)),
        linear_range_M=None if lr is None else (float(lr[0]), float(lr[1])),
        lack_of_fit=copy.deepcopy(summary["lack_of_fit"]),
        standard_addition=copy.deepcopy(sa),
        table=table.copy(),
        warnings=tuple(summary["warnings"]),
        manifest=_publish(man),
        _full_manifest=man,
    )


def _calibration_curves(datasets, technique, concentrations, sign):
    """Datasets as calibrate.Curve objects, and their one technique."""
    if isinstance(datasets, Dataset):
        datasets = [datasets]
    # at most the budget + 1 taken before anything is converted or hashed:
    # an oversized iterable is refused by its count, not by memory
    cap = _limits.current().max_calibration_files
    try:
        datasets = list(itertools.islice(datasets, cap + 1))
    except TypeError:
        raise InputError("source is a folder or a sequence of Dataset") from None
    _limits.current().check("max_calibration_files", len(datasets), "files in one calibration")
    if not datasets:
        raise InputError("no datasets to calibrate")
    if not all(isinstance(ds, Dataset) for ds in datasets):
        raise InputError("source is a folder or a sequence of Dataset")
    techs = {ds.waveform.technique for ds in datasets}
    if len(techs) != 1:
        raise InputError(f"one technique per calibration, not {sorted(techs)}")
    tech = techs.pop()
    if technique is not None and technique != tech:
        raise InputError(f"technique {technique!r} but the datasets are {tech}")
    if concentrations is not None:
        if isinstance(concentrations, (str, bytes)) or not hasattr(concentrations, "__iter__"):
            raise InputError("concentrations is a sequence of numbers (M), one per dataset")
        concentrations = list(itertools.islice(concentrations, cap + 1))
        if len(concentrations) != len(datasets):
            raise InputError(f"{len(concentrations)} concentrations for {len(datasets)} datasets")
    names = [ds.name for ds in datasets]
    if len(set(names)) != len(names):
        raise InputError(f"dataset names must be distinct: {names}")
    curves = []
    for k, ds in enumerate(datasets):
        if ds.potential_V is None:
            raise InputError(f"{ds.name}: a calibration reads peaks against potential")
        _check_arrays(ds)
        s = sign
        if s is None and tech in ("DPV", "SWV") and ds.waveform.pulse is not None:
            s = _pulse_peaks_mod.peak_sign(ds.waveform)
        curves.append(_calibrate_mod.Curve(
            name=ds.name, x=np.asarray(ds.potential_V, float), current=ds.current_A(),
            digest=ds.digest_bytes(),
            hashed="file bytes" if ds.source_bytes is not None else "float64 arrays",
            conc_M=None if concentrations is None else _number(concentrations[k],
                                                               f"{ds.name}: concentration"),
            sign=s, scan_rate_V_s=ds.waveform.scan_rate_V_s, columns=ds.columns,
            current_unit=ds.current_unit))  # fmt: skip
    return curves, tech


# ------------------------------------------------------------------------ predicted LOD
@dataclass(frozen=True, eq=False)
class LODPrediction:
    """A predicted (a-priori) LOD from a simulation (manual 16.8).

    `technique` CV, DPV or SWV; `key` the concentration varied and `concentrations_mM` its
    values (the blank, c = 0, added). `sensitivity_A_per_M` b, the noise-free series' slope
    of |i_p| on c, read as the noisy curves are. `sigma_noise_A` the white σ given;
    `sigma_blank_A` the SD of every simulated blank's reading (pooled over the trials).
    `lod_M` = 3.3·σ_blank/b and `loq_M` = 10·σ_blank/b (ICH Q2(R1)): the limits at a known
    σ; `linear_range_M` (low, high) from the LOQ up, or None. For the design's N
    (`n_replicates` per level, `n_blanks` blanks, `n_trials` experiments) the LODs one
    experiment gave: `lod_median_M`, `lod_p05_M`, `lod_p95_M`, `lod_rel_sd`. `by_n` one row
    per N (the headline first), `trials` one row per experiment, `series_table` the
    noise-free series (series.run's table, the blank's row first). `blank_curve` how the
    blank was made. `warnings`, and the manifest."""

    technique: str
    key: str
    concentrations_mM: tuple[float, ...]
    sensitivity_A_per_M: float
    sigma_noise_A: float
    sigma_blank_A: float
    lod_M: float
    loq_M: float
    linear_range_M: tuple[float, float] | None
    n_replicates: int
    n_blanks: int
    n_trials: int
    lod_median_M: float
    lod_p05_M: float
    lod_p95_M: float
    lod_rel_sd: float
    by_n: pd.DataFrame
    trials: pd.DataFrame
    series_table: pd.DataFrame
    blank_curve: str
    warnings: tuple[str, ...]
    manifest: dict

    @property
    def untrusted(self) -> tuple[UntrustedText, ...]:
        """The text this result holds from its inputs, apart from the numbers: the
        key (it may name a species), the blank's note and every status (they may quote the
        model), and the warnings."""
        own = [UntrustedText("/key", str(self.key)), UntrustedText("/blank_curve",
                                                                    self.blank_curve)]  # fmt: skip
        own += [UntrustedText(f"/trials/status/{n}", str(s))
                for n, s in enumerate(self.trials["status"])]  # fmt: skip
        own += [UntrustedText(f"/series_table/status/{n}", str(s))
                for n, s in enumerate(self.series_table["status"])]  # fmt: skip
        own += [UntrustedText(f"/warnings/{n}", str(w)) for n, w in enumerate(self.warnings)]
        return tuple(_manifest_texts(self.manifest) + own)


def predict_lod(
    model,
    waveform: Waveform,
    electrode: Electrode,
    key: str,
    concentrations_mM: Sequence[float],
    noise: NoiseSpec,
    *,
    n_replicates: int = 5,
    n_blanks: int | None = None,
    n_trials: int = 50,
    compare_n: Sequence[int] = (),
    weights: str = "none",
    sweep: str = "out",
    baseline: BaselineSpec | None = None,
    smooth_V: float | None = None,
    numerics: Numerics | None = None,
    limits: Limits | None = None,
    timeout_s: float | None = None,
) -> LODPrediction:
    """The LOD, LOQ, sensitivity and linear range `model` would give on `waveform` (CV, DPV
    or SWV) with a potentiostat's noise, before anything is measured (virtual_lod.predict).

    `key` a concentration (c.<species> of a mechanism, P.c_ox_mM or P.c_red_mM of a simple
    model) and `concentrations_mM` its values above zero; the blank (c = 0) is added.
    `noise` a NoiseSpec with scale "absolute" (σ in A; "relative" is refused), its seed the
    root of every replicate's own curve_seed. Each of `n_trials` simulated experiments has
    `n_replicates` noisy curves per concentration and `n_blanks` blanks (None: as many as
    replicates), read and calibrated as calibrate() reads measured files (`sweep`,
    `baseline`, `smooth_V`, `weights`). `compare_n` adds rows for other N (replicates and
    blanks both N) to `by_n`. Solution models; a surface or mixed model has no bulk
    concentration to vary. `limits` bounds every run (as run_series) and the curves read
    (max_lod_readings); `timeout_s` is checked between runs and between experiments."""
    deadline = _Deadline(timeout_s)
    with _applied(limits) as budget:
        return _predict_lod(model, waveform, electrode, key, concentrations_mM, noise,
                            n_replicates, n_blanks, n_trials, compare_n, weights, sweep,
                            baseline, smooth_V, numerics, budget, deadline)  # fmt: skip


MAX_COMPARE_N = 64  # N values in one predict_lod's compare_n


def _lod_inputs(waveform, concentrations_mM, noise, n_replicates, n_blanks, n_trials,
                compare_n, weights, sweep, baseline, smooth_V):  # fmt: skip
    """predict_lod's arguments checked: (concentrations as floats, Design, PeakSettings);
    InputError naming the one refused."""

    def numbers(seq, what: str, cap: int) -> list:
        if isinstance(seq, (str, bytes)) or not hasattr(seq, "__iter__"):
            raise InputError(f"{what} is a sequence, not {seq!r}")
        out = list(itertools.islice(seq, cap + 1))
        if len(out) > cap:
            raise InputError(f"{what}: at most {cap} values")
        if any(isinstance(v, (bool, np.bool_)) for v in out):  # True is a typo, not a value
            raise InputError(f"{what}: a boolean is not a number")
        return out

    conc = numbers(concentrations_mM, "concentrations_mM", series.MAX_POINTS)
    try:
        conc = [float(v) for v in conc]
    except (TypeError, ValueError):
        raise InputError("concentrations_mM is a sequence of numbers (mM)") from None
    compare = tuple(numbers(compare_n, "compare_n", MAX_COMPARE_N))
    for what, text, allowed in (("sweep", sweep, _calibrate_mod.SWEEPS),
                                ("weights", weights, _calibrate_mod.WEIGHTS)):  # fmt: skip
        if not isinstance(text, str) or text not in allowed:
            raise InputError(f"{what} must be one of {allowed}, not {text!r}")
    if baseline is not None and not isinstance(baseline, BaselineSpec):
        raise InputError(f"baseline must be a BaselineSpec, not {type(baseline).__name__}")
    if isinstance(smooth_V, np.bool_):
        raise InputError(f"smooth_V must be a number, not {smooth_V!r}")
    smooth_V = None if smooth_V is None else _number(smooth_V, "smooth_V")
    _call(_virtual_lod.check_noise, noise)
    design = _virtual_lod.Design(n_replicates, n_blanks, n_trials, compare, weights)
    how = _call(_calibrate_mod.PeakSettings, waveform.technique, sweep, baseline, smooth_V)
    if waveform.technique in _virtual_lod.TECHNIQUES:
        _call(how.validate)
    return conc, design, how


def _predict_lod(model, waveform, electrode, key, concentrations_mM, noise, n_replicates,
                 n_blanks, n_trials, compare_n, weights, sweep, baseline, smooth_V, numerics,
                 budget: Limits, deadline: _Deadline) -> LODPrediction:  # fmt: skip
    """predict_lod() under its budgets and deadline."""
    model = _as_model(model)
    _check_types(electrode, waveform)
    if model.kind not in ("simple", "mechanism"):
        raise InputError(f"a predicted LOD varies a bulk concentration: a simple or mechanism "
                         f"model, not a {model.kind} one")  # fmt: skip
    if not isinstance(key, str):
        raise InputError(f"key is a concentration key (str), not {key!r}")
    # malformed arguments (a 0-d array, a huge int, a baseline with a wrong field type) are
    # InputError, not a TypeError or OverflowError from deep inside
    try:
        conc, design, how = _lod_inputs(waveform, concentrations_mM, noise, n_replicates,
                                        n_blanks, n_trials, compare_n, weights, sweep,
                                        baseline, smooth_V)  # fmt: skip
    except (TypeError, OverflowError) as exc:
        raise InputError(f"a predicted LOD's arguments: {exc}") from exc
    num = _numerics_for(model, numerics)
    _series_budget(model, waveform, electrode, key, [0.0, *conc], num, budget)
    run = _runner(model.kind, electrode)
    equilibrium = (num or Numerics()).equilibrium
    deadline.check("before the first run")
    summary, by_n, trials, res = _call(
        _virtual_lod.predict, model.model, electrode, waveform, key, conc, noise,
        lambda m, e, w: run(m, w, num), design=design, peak=how, equilibrium=equilibrium,
        progress=lambda n, total: deadline.check(f"after run {n} of {total}"),
        between=lambda stage: deadline.check(f"before {stage}"))  # fmt: skip
    deadline.check("after the last experiment")
    man = _call(provenance.manifest, model.model, electrode, waveform, kind="virtual_lod",
                numerics=num, ran="native")  # fmt: skip
    man["series"] = series.record(model.model, electrode, waveform, res)
    man["series"]["status"] = [str(s) for s in res.table["status"]]
    man["virtual_lod"] = _jsonable(summary)
    head = by_n.iloc[0]
    lin = summary["linear_range_M"]
    return LODPrediction(
        technique=waveform.technique,
        key=key,
        concentrations_mM=tuple(summary["concentrations_mM"]),
        sensitivity_A_per_M=float(summary["sensitivity_A_per_M"]),
        sigma_noise_A=float(noise.level),
        sigma_blank_A=float(summary["sigma_blank_A"]),
        lod_M=float(summary["LOD_M"]),
        loq_M=float(summary["LOQ_M"]),
        linear_range_M=None if lin is None else (float(lin[0]), float(lin[1])),
        n_replicates=int(head["n_replicates"]),
        n_blanks=int(head["n_blanks"]),
        n_trials=int(head["n_trials"]),
        lod_median_M=float(head["lod_median_M"]),
        lod_p05_M=float(head["lod_p05_M"]),
        lod_p95_M=float(head["lod_p95_M"]),
        lod_rel_sd=float(head["lod_rel_sd"]),
        by_n=by_n.copy(),
        trials=trials.copy(),
        series_table=res.table.copy(),
        blank_curve=str(summary["blank_curve"]),
        warnings=tuple(summary["warnings"]),
        manifest=_publish(man),
    )


# ------------------------------------------------------------------------ manifests
def _valid_include(include) -> bool:
    """True when `include` names only what MANIFEST_INCLUDE offers (else _publish refuses
    it by name)."""
    try:
        provenance.include_set(include)
        return True
    except (ValueError, TypeError):
        return False


def _write_json(path: Path, data: dict, overwrite: bool) -> Path:
    """The one place the API writes a file: provenance.write_json, atomic and exclusive."""
    return provenance.write_json(path, data, overwrite)


def write_manifest(result, path, overwrite: bool = False, *, include=()) -> Path:
    """Write a result's manifest (or a manifest dict) as JSON at `path`; returns the path.

    Never over an existing file unless `overwrite` (FileExistsError); written atomically (a
    file beside it, flushed, then given the name in one step), so a reader never sees half
    a manifest. What it records about the input files is the whitelist (manual 14.7): base
    names and SHA-256. `include` adds what is withheld by default: "instrument" (an
    instrument's serial number, start time and measurement title), "paths" (the folders of
    a dataset's name); either, both, or none (MANIFEST_INCLUDE). Without `include` the
    result's `manifest` is written as it stands; with it, a FitResult's full record (kept
    privately) is cut again. A dict given is cut to the whitelist and marked the same
    way: `include` keeps only what that dict still holds."""
    inc = provenance.include_set(include) if _valid_include(include) else include
    if isinstance(result, dict):
        man = result
    elif inc:  # what the default withheld is only in the full record (a FitResult's)
        man = getattr(result, "_full_manifest", None) or getattr(result, "manifest", None)
    else:  # the result's manifest as it stands, a caller's edits included
        man = getattr(result, "manifest", None)
    if not isinstance(man, dict):
        raise InputError("give a result of simulate, run_series or fit, or its manifest")
    if not isinstance(overwrite, bool):
        raise InputError(f"overwrite must be True or False, not {overwrite!r}")
    published = _publish(man, include)
    try:
        return _write_json(Path(path), published, overwrite)
    except (TypeError, ValueError) as exc:  # a value JSON cannot hold: nothing was written
        raise InputError(f"the manifest cannot be written as JSON: {exc}") from exc
