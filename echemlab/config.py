"""
config.py — a fit setup saved as YAML, shared by the app and the batch runner.

The intended workflow is: characterise one system interactively in the app, press
"Export config", then apply exactly that setup to a whole folder of files with
`echem-fit-folder`. The file holds the model (chemistry, electrode), the technique,
what to fit, and how to read the files; per-file scan rates and potential limits are
detected from each file, as in the app.

The model is one of four top-level keys: `chemistry` (simple E/EC/EC'), `mechanism` (general
builder mechanism), `mixed` (mixed.MixedModel: a `solution:` mechanism, a `surface:` layer,
`exchanges:` between them, `Gamma_max_mol_cm2` and one cell `Ru_ohm`; run on the native
engine, so its `numerics.engine` is `native` (or `auto`, which resolves there); an exchange
with `kind: solubility` or `kind: ksp` is a solid state dissolving at its solubility,
mixed.Dissolution; without `kind`, a Langmuir mixed.Exchange) or `surface`
(surface.SurfaceModel: couples, Γ_T, interaction coefficients, σ(E0'), τ_film, T; a
reversible couple has `ks_s: .inf`; optional `square:` for the 1e⁻/1H⁺ surface square
scheme, surface.SurfaceSquare; a couple with `lambda_eV` uses Marcus–Hush–Chidsey kinetics
instead of Butler–Volmer; `Ru_ohm` > 0 puts the layer and each file's C_dl behind an
uncompensated resistance). `chemistry` and `mechanism` take `Ru_ohm` too: species in
solution behind R_u (engine.py). Marcus kinetics in solution: `kinetics: marcus` with
`lambda_eV` (chemistry), or `lambda_eV` on a transfer (mechanism); Butler–Volmer files carry
no `lambda_eV`.
`numerics.engine` names the solver of a solution model: `auto` (the default;
files without it read so: the native core, echemlab.solution, for every solution model,
second-order steps included, engine.resolve_engine) or `native`; a file that names
`softpotato`, the 1.x engine retired in echem-lab 2.0, reads as `auto`
(params.retired_engine); a `native` file outside that engine's scope is refused at load.
`numerics.equilibrium` says how steps marked `fast` run: `lumped` (the default; files without
it read so, and it is not written) or `algebraic` (equilibrium rows on the native core
whatever `numerics.engine`), which runs what lumping refuses.
`numerics.grid` is the native core's spatial grid: `fixed` (the default; not written) or
`adaptive` (echemlab.grid: a first run, then a refined static patch where it needs one).
Its values are the starting values of the fit. Optional `bounds` narrows the search
range of fitted parameters, `{name: [lower, upper]}` in lab units, always inside the
model's own table (mechanism.BOUNDS / surface.SURFACE_BOUNDS, see fit.check_limits).
Optional `segments` (CV/LSV) lists the segments fitted, numbered 1, 2, ... in recording
order (a two-segment CV: 1 forward, 2 reverse), and `windows` a potential window per
segment, `{segment: [E_low, E_high]}` in V (fit.Sweep.segments, .windows); a file without
them fits every point, as before. Optional `background` (CV/LSV) is a background the
model does not contain, fitted with it (echemlab.background): `faradaic` (none, constant,
linear, quadratic), `capacitive` (none, linear, quadratic; never a constant term, C_dl is
that), `windows_V` `{segment: [[E_low, E_high], ...]}` outside the waves, `after_blank`.
Optional `capacitance` (CV/LSV) replaces C_dl by a constant phase element:
`{kind: cpe, alpha: 0.85, share_Q: false}` (background.CPE; `kind: double_layer` or no key is
the plain C_dl). `Cdl_uF` in `fit` then fits its Q, and `CPE.alpha` in `fit` its exponent
(else held at `alpha`). Behind R_u it runs as its R–C ladder (on surface models;
on solution and mixed models, the native core's series element).
Optional `resistance` is the cell's R_u law and parallel resistance, beside the
model as `capacitance` is (elements.CellResistance): `{law: mixing, R_red_ohm: 300, R_ox_ohm:
150, reads: S1}` (R_u = R_red·(1 − θ) + R_ox·θ, θ the layer's oxidised fraction), `{law:
sigmoid, R_red_ohm, R_ox_ohm, E_s_V, w_V}` (in E_eff), and/or `R_p_ohm` (from E_eff to ground).
A law takes the model's `Ru_ohm` place (then 0 or absent). `fit` may name its keys
`Ru.R_red`, `Ru.R_ox`, `Ru.E_s`, `Ru.w`, `R_p`, and `bounds` narrow them. Files without it
read as before; the model blocks never hold a law.
Optional `cycles` (CV) says how a file with several cycles is fitted: `all` (the
default, and what a file without the key reads as) fits every complete cycle at once,
simulated with as many cycles; `each` fits each cycle on its own, one results row per cycle;
an integer k fits cycle k alone. A cycle fitted alone is simulated from rest at its start
(batch.py). `segments` and `windows` number the segments of what is fitted: the whole
recording with `all`, the cycle with `each` or k.

A session file (the app's *Save session*, 1.1) is a superset of fit.yaml: the same `schema`
and, when the model is complete, the same body, plus `session` (its own version,
SESSION_VERSION), `app` (the app's inputs, which the app restores from) and `files` (the
name, size and SHA-256 of each data file: never its contents). from_yaml reads a session
file as the fit.yaml it contains; read_session reads it, or a 1.0 fit.yaml or mechanism
file, for the app.

Every file echem-lab 2.0 writes says `schema: 2` (SCHEMA_VERSION); files of echem-lab 1.x
say `schema: 1` (or nothing) and are read as before. A version-2 file holds the same legacy
keys as version 1 for every model kind not yet run from a reaction network (read both; the
legacy format is written until each path migrates), or a `network` key, the 2.0 saved
format, read by model_file.py: every reader loads it into the model it is (a builder
mechanism, a surface, film or mixed model, or the simple E/EC/EC′ form, its network marked
`simple`), and the writers save a mechanism, surface, mixed or
simple-mode model as its network whenever it reads back to the very same model
(model_file.network_form), else as its legacy body.

The waveform may hold an `acquisition` block (params.Acquisition): `mode`
ramp | staircase, `sampling` averaged | sampled, `step_V`, `gamma`, `window_s`, and the
provenance flag `end_of_step_sampling`. It is written only when it differs from 1.x's ramp
with bin averages, which is what a file without it reads as (legacy waveform files load
unchanged). The translator flags a CV/LSV whose data are PalmSens sessions
(`read.pattern`, or a session's data files, ending in .pssession): still read as a ramp,
results unchanged, `end_of_step_sampling: true` written back (flag_end_of_step).
A CA's waveform may say `observation: charge` (chronocoulometry): a charge observation
of the CA programme, q(t) − q(0⁻) from the rest before the step; written only then, a file
without it reads as currents. An unknown key or value is refused by name (Waveform).

Inputs:  parameter objects and fit choices, or a YAML file.
Outputs: YAML text, or a FitConfig.
"""

from __future__ import annotations

import functools
import math
import typing
from dataclasses import asdict, dataclass, field, fields, replace

import numpy as np
import yaml

from . import background as bgm
from . import limits as _limits
from .elements import CELL_KEYS, CellResistance, cell_from_record
from .engine import native_refusal
from .fit import CAPACITANCE, check_limits, fit_keys
from .mechanism import ChemicalStep, ElectronTransfer, MechanismSpec, SpeciesSpec
from .mixed import (
    DISSOLUTION_CITATIONS,
    DISSOLUTION_KINDS,
    FILM_CITATIONS,
    MIXED_CITATIONS,
    Dissolution,
    Exchange,
    MixedModel,
)
from .params import Acquisition, Chemistry, Electrode, Numerics, Pulse, Waveform, retired_engine
from .surface import SurfaceCouple, SurfaceModel, SurfaceSquare

# Version of the saved format, written by every file echem-lab writes. 1: echem-lab
# 1.x (and a file without the key). 2: echem-lab 2.0, whose files hold either a legacy
# model body (chemistry, mechanism, surface or mixed, the same keys as version 1) or a
# reaction network (`network`, model_file.py). A 1.x reader refuses version 2 (files
# saved by 2.0 need not open in 1.x).
SCHEMA_VERSION = 2
READABLE_SCHEMAS = (1, 2)
# The keys a file holds its model under: a legacy body, or the reaction network,
# which every reader loads into the model it is (model_file.to_model: a MechanismSpec, a
# SurfaceModel, a MixedModel or the simple-mode Chemistry).
DEFAULT_T_K = 298.15  # K, 25 °C: a model file without T_K reads at this temperature
MODEL_KEYS = ("chemistry", "mechanism", "surface", "mixed", "network")
# Version of a session file's own keys (`session`, `app`, `files`): it moves when they
# change, independently of SCHEMA_VERSION, which a session file shares with fit.yaml.
SESSION_VERSION = 1
SESSION_KEYS = ("session", "app", "files")
# A literature case (echemlab/literature.py) is a fit.yaml plus this block: its
# citation, the paper's targets and their tolerances. The fit.yaml readers skip it, so the
# same file loads in the app, in fit_folder.py and through echemlab.api.
CASE_KEY = "case"
# Data files that carry their instrument: PalmSens PSTrace sessions (palmsens.py). A PSTrace
# CSV export carries none, so a fit made from one cannot be flagged.
PALMSENS_SUFFIX = ".pssession"
END_OF_STEP_NOTE = (
    "Data from a PalmSens session (.pssession): PalmSens samples the current at the end of "
    "each potential step, and this file reads them as a ramp with bin averages, as "
    "echem-lab 1.x did, so its curves and fitted values are unchanged. A refit on the "
    "staircase model (sampled at the end of each step, ΔE from the method) may move them; "
    "it comes with the staircase technique and is never automatic. Only .pssession files "
    "carry their instrument: a fit made from a PSTrace CSV export is not flagged."
)


@dataclass
class ReadSpec:
    """How to read each data file: columns by position (0-based) and the current unit."""

    potential: int | None = 0
    current: int = 1
    time: int | None = None
    current_unit: str | None = None  # None: detect from the column name, else "A", "mA"...
    pattern: str = "*.txt"  # glob inside the data folder


@dataclass
class FitConfig:
    """Everything needed to rerun a fit on other files."""

    # simple E/EC/EC', a general mechanism, a surface-confined layer/film, or a mixed model
    chemistry: Chemistry | MechanismSpec | SurfaceModel | MixedModel
    electrode: Electrode
    waveform: Waveform  # technique and fallback scan rate / limits when not detected
    fit: list[str]
    max_iterations: int = 80
    read: ReadSpec = field(default_factory=ReadSpec)
    bounds: dict[str, tuple[float, float]] = field(default_factory=dict)  # narrows the search
    # Soft Potato accuracy (params.NUMERICS_PRESETS); raw values allowed here, for scripts.
    numerics: Numerics = field(default_factory=Numerics)
    # Segments of each CV/LSV fitted (1, 2, ... in recording order; None = all) and a window
    # per segment ({segment: [E_low, E_high]} in V); see fit.Sweep. Written only when set.
    segments: list[int] | None = None
    windows: dict[int, tuple[float, float]] = field(default_factory=dict)
    # A background fitted with the model (background.Background); written only when set.
    background: bgm.Background | None = None
    # A constant phase element in place of C_dl (background.CPE); None = C_dl.
    capacitance: bgm.CPE | None = None
    # The cell's R_u law and R_p (elements.CellResistance); None = the model's Ru_ohm.
    resistance: CellResistance | None = None
    # Which cycles of a multi-cycle CV are fitted: "all", "each" or a cycle number.
    cycles: str | int = "all"


def _build(cls, data: dict | None):
    """Dataclass from a dict, rejecting unknown keys so typos fail loudly, and a value of a
    kind its field can never hold (_check_kinds)."""
    data = data or {}
    if not isinstance(data, dict):
        raise ValueError(f"{cls.__name__}: a mapping of its keys to values, not {data!r}")
    if cls is Numerics and "grid_plan" in data:
        # internal (a fit's frozen grid, an adaptive run's first-run marker): never
        # read from a file (`grid_plan: first run` would load silently)
        raise ValueError("numerics.grid_plan is internal and cannot be set in a file")
    known = {f.name for f in fields(cls)}
    unknown = set(data) - known
    if unknown:
        raise ValueError(f"unknown {cls.__name__} keys: {sorted(unknown, key=str)}")
    _check_kinds(cls, data)
    return cls(**data)


# What a value of the wrong kind raises inside a builder (model_file's _MALFORMED)
_MALFORMED = (KeyError, TypeError, AttributeError, IndexError, OverflowError)


def _readable(fn):
    """The loader's boundary: a malformed file whose value of the wrong kind slipped
    past the per-field checks (a None where a list or a number is read) is a ValueError
    naming what failed, as every other refusal of a file is, never a TypeError or a
    KeyError from inside a builder."""

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            return fn(*args, **kwargs)
        except _MALFORMED as exc:
            raise ValueError(f"cannot be read: a value of the wrong kind "
                             f"({type(exc).__name__}: {exc})") from None  # fmt: skip

    return wrapper


_HINTS: dict[type, dict] = {}
# The largest number a float field can hold: an integer past it (YAML reads 1e400 as a
# string but 10**400 written out as an integer) would be an OverflowError at float()
_FLOAT_MAX = 1.7976931348623157e308


def _check_kinds(cls, data: dict) -> None:
    """Per-field validation of the legacy readers: a number field
    (float or int) refuses text, a bool, a list or a mapping, and an integer too large for
    a float; a bool field refuses anything but true/false. None, NaN and ±inf pass here:
    whether they are meaningful is the field's own validate() (a reversible couple's
    k_s = .inf is, surface.py; a template's .nan is "still to fill in"), and a None that
    validate cannot read is refused at the loader's boundary (_readable)."""
    if cls is Chemistry:
        # the simple form keeps a dormant value as written (a Nernstian file's
        # `lambda_eV: ''` or a huge integer k⁰ loads and round-trips);
        # its validate() reads the fields its kinetics use, and the loader's boundary
        # (_readable) turns any failure there into a ValueError
        return
    if cls not in _HINTS:
        try:
            _HINTS[cls] = {k: str(v) for k, v in typing.get_type_hints(cls).items()}
        except (NameError, TypeError):  # an annotation that does not resolve: no check
            _HINTS[cls] = {}
    hints = _HINTS[cls]
    for key, value in data.items():
        hint = hints.get(key, "")
        number = hint in ("<class 'float'>", "<class 'int'>", "float | None", "int | None")
        if number and value is not None:
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{cls.__name__}.{key} must be a number, not {value!r}")
            if isinstance(value, int) and abs(value) > _FLOAT_MAX:
                raise ValueError(f"{cls.__name__}.{key}: an integer of {len(str(abs(value)))} "
                                 "digits is too large for a number")  # fmt: skip
        elif hint == "<class 'bool'>" and value is not None and not isinstance(value, bool):
            raise ValueError(f"{cls.__name__}.{key} must be true or false, not {value!r}")


# Pulse keys every file writes, default or not: the scan and its timing
PULSE_ALWAYS = ("E_end", "step_V", "t_pulse_s", "sampling")


def _acquisition_body(acq: Acquisition) -> dict:
    """The keys of an acquisition block that differ from the default ramp (what a file
    without the block reads as), so a flagged ramp writes only its flag."""
    default = asdict(Acquisition())
    return {k: v for k, v in asdict(acq).items() if v != default[k]}


def palmsens_origin(data: dict) -> bool:
    """True when a fit.yaml's or session's data are PalmSens sessions: its `read.pattern`,
    or a session's listed data files, end in .pssession (the only files that record
    their instrument)."""
    read = data.get("read")
    pattern = read.get("pattern") if isinstance(read, dict) else None
    if isinstance(pattern, str) and pattern.lower().endswith(PALMSENS_SUFFIX):
        return True
    files = data.get("files")
    listed = files.get("data") if isinstance(files, dict) else None
    return isinstance(listed, list) and any(
        isinstance(e, dict) and str(e.get("name", "")).lower().endswith(PALMSENS_SUFFIX)
        for e in listed
    )


REFIT_NOTE_CLI = (
    "These data come from PalmSens sessions (end-of-step sampling) and this fit.yaml reads "
    "them as a ramp, as echem-lab 1.x did: results unchanged. To refit on the staircase "
    "model, write a new fit.yaml with waveform.acquisition: {{mode: staircase, sampling: "
    "sampled, step_V: <the method's E step, V>}} (solution, surface and mixed models; not a "
    "finite film; Frumkin past g = 2 runs, flagged as not validated on constant "
    "legs) and run it into a new results folder; "
    "nothing is refitted automatically."
)


def refit_note(cfg: FitConfig) -> str | None:
    """The CLI/batch offer to refit flagged PalmSens data on the staircase model:
    never applied, only said; None for unflagged data."""
    if not cfg.waveform.acquisition.end_of_step_sampling:
        return None
    return REFIT_NOTE_CLI.format()


def flag_end_of_step(data: dict) -> bool:
    """The translator's PalmSens rule, in place on a
    parsed fit.yaml or session: a CV or LSV whose waveform has no `acquisition` block and
    whose data are PalmSens sessions keeps 1.x's ramp reading (results unchanged) and gets
    `end_of_step_sampling: true`, so the file written back carries the flag. Returns
    whether the waveform carries the flag afterwards."""
    wave = data.get("waveform")
    if wave is None:
        # omitted or null: from_yaml builds the default CV, which the rule covers too;
        # a mapping is made only when the flag goes in
        if not palmsens_origin(data):
            return False
        wave = data["waveform"] = {}
    if not isinstance(wave, dict):
        return False
    if "acquisition" not in wave:
        if wave.get("technique", "CV") not in ("CV", "LSV") or not palmsens_origin(data):
            return False
        wave["acquisition"] = {"end_of_step_sampling": True}
    acq = wave["acquisition"]
    return isinstance(acq, dict) and acq.get("end_of_step_sampling") is True


def _electrode(data: dict | None) -> Electrode:
    """Electrode from its YAML dict; a disc radius and an area together are ambiguous."""
    data = data or {}
    if "disc_radius_mm" in data and "area_mm2" in data:
        raise ValueError("electrode: give disc_radius_mm or area_mm2, not both")
    return _build(Electrode, data)


def _mechanism(data: dict) -> MechanismSpec:
    """MechanismSpec from its YAML dict (lists back to tuples)."""
    data = dict(data)
    species = tuple(_build(SpeciesSpec, d) for d in data.pop("species", []))
    transfers = tuple(_build(ElectronTransfer, d) for d in data.pop("transfers", []))
    chemistry = []
    for d in data.pop("chemistry", []):
        d = dict(d)
        d["reactants"] = tuple(d.get("reactants", ()))
        d["products"] = tuple(d.get("products", ()))
        chemistry.append(_build(ChemicalStep, d))
    return _build(MechanismSpec, {**data, "species": species, "transfers": transfers,
                                  "chemistry": tuple(chemistry)})  # fmt: skip


def _surface(data: dict) -> SurfaceModel:
    """SurfaceModel from its YAML dict (couples list back to a tuple)."""
    data = dict(data)
    couples = tuple(_build(SurfaceCouple, d) for d in data.pop("couples", []))
    if not couples:
        raise ValueError("surface: give at least one couple")
    square = data.pop("square", None)
    if square is not None:
        data["square"] = _build(SurfaceSquare, dict(square))
    model = _build(SurfaceModel, {**data, "couples": couples})
    model.validate()  # an unsupported regime fails at load, not once per file
    return model


def _mixed(data: dict) -> MixedModel:
    """MixedModel from its YAML dict: solution mechanism, surface layer, exchanges."""
    data = dict(data)
    if "solution" not in data or "surface" not in data:
        raise ValueError("mixed: give both 'solution' (a mechanism) and 'surface' (a layer)")
    sol_data = data.pop("solution")
    sol = _mechanism(sol_data)
    lay = _surface(data.pop("surface"))
    # the file gives the cell's temperature once, on the layer
    if isinstance(sol_data, dict) and "T_K" not in sol_data:
        sol = replace(sol, T_K=lay.T_K)
    exchanges = tuple(_exchange(d) for d in data.pop("exchanges", None) or [])
    model = _build(MixedModel, {**data, "solution": sol, "surface": lay,
                                "exchanges": exchanges})  # fmt: skip
    model.validate()  # an unsupported combination fails at load, not once per file
    return model


def _exchange(data) -> Exchange | Dissolution:
    """One `exchanges:` entry: a Dissolution when it names `kind: solubility | ksp`,
    else a Langmuir Exchange, so every file without `kind` reads as before."""
    if not isinstance(data, dict):
        raise ValueError("mixed: each exchange is a mapping of its keys")
    data = dict(data)
    if "kind" not in data:
        return _build(Exchange, data)
    if data["kind"] not in DISSOLUTION_KINDS:
        raise ValueError(
            f"mixed: exchange kind {data['kind']!r} is not one of {list(DISSOLUTION_KINDS)} "
            "(leave kind out for a Langmuir exchange)"
        )
    return _build(Dissolution, data)


def _plain_scalar(v: np.generic) -> bool | int | float | str:
    """A numpy scalar as the Python scalar YAML can write."""
    if isinstance(v, np.bool_):
        return bool(v)
    if isinstance(v, np.integer):
        return int(v)
    if isinstance(v, np.floating):
        return float(v)
    return v.item()


def _exchange_body(entry: dict) -> dict:
    """A Dissolution's dict without the keys its kind leaves unset (S0_mM of a salt, Ksp
    and counter_mM of a plain solid, ν = 1 of a plain solid, reprecipitate false), its
    kind right after the state and species, where a reader looks for the law."""
    # numpy scalars (nu = np.int64(2), reprecipitate = np.bool_) pass validate but not
    # yaml.safe_dump, nor the `is False` test
    # (.item() keeps np.longdouble as numpy: convert by kind)
    entry.update({k: _plain_scalar(v) for k, v in entry.items() if isinstance(v, np.generic)})
    if "kind" not in entry:  # a Langmuir exchange: as always
        return entry
    entry = {"state": entry.pop("state"), "species": entry.pop("species"),
             "kind": entry.pop("kind"), **entry}  # fmt: skip
    for key in ("S0_mM", "Ksp", "counter_mM"):
        if entry.get(key) is None:
            entry.pop(key, None)
    if entry["kind"] == "solubility" and entry.get("nu") == 1:
        entry.pop("nu", None)
    if entry.get("reprecipitate") is False:
        entry.pop("reprecipitate", None)
    return entry


def _surface_body(model: dict) -> dict:
    """A SurfaceModel's dict without the keys a plain layer leaves at their defaults."""
    if not model.get("notes"):  # kept when there are any; an empty dict is noise
        model.pop("notes", None)
    if model.get("square") is None:  # only a square scheme writes the key
        model.pop("square", None)
    if not model.get("Ru_ohm"):  # only a model behind R_u writes the key
        model.pop("Ru_ohm", None)
    if model.get("reference") is None:  # written only when declared
        model.pop("reference", None)
    if model.get("tau_ratio", 1.0) == 1.0:  # only a film with D(θ) writes the key
        model.pop("tau_ratio", None)
    for couple in model["couples"]:  # only Marcus couples write lambda_eV
        if couple.get("lambda_eV") is None:
            couple.pop("lambda_eV", None)
    return model


def _mixed_body(model: dict) -> dict:
    """A MixedModel's dict as fit.yaml writes it: each side trimmed as on its own."""
    _surface_body(model["surface"])
    _drop_mechanism_defaults(model["solution"])
    model["solution"].pop("Ru_ohm", None)  # the cell's R_u is the mixed model's own
    model["solution"].pop("T_K", None)  # one cell, one temperature: the layer's T_K
    if model.get("exchanges"):
        model["exchanges"] = [_exchange_body(entry) for entry in model["exchanges"]]
    if not model.get("notes"):
        model.pop("notes", None)
    return model


def _drop_mechanism_defaults(mechanism: dict) -> None:
    """Remove the optional keys left unset (lambda_eV of non-Marcus transfers, a transfer's
    pKa range, the reference electrode) and `fast: false` from chemical steps, so files
    that do not use them read as before, in older versions too."""
    # New optional keys stay under
    # `schema: 1`, written only when set, as Ru_ohm and lambda_eV were. An older echem-lab
    # refuses a file that carries one, naming the key.
    if mechanism.get("reference") is None:
        mechanism.pop("reference", None)
    if mechanism.get("T_K") == DEFAULT_T_K:  # only a run away from 25 °C writes it
        mechanism.pop("T_K", None)
    for t in mechanism.get("transfers", []):
        for key in ("lambda_eV", "pKa_ox", "pKa_red"):
            if t.get(key) is None:
                t.pop(key, None)
    for c in mechanism.get("chemistry", []):
        if not c.get("fast"):
            c.pop("fast", None)


# fit.yaml's header on the native solver: cite echem-lab, and Soft Potato only for runs it
# computes. A comment no reader parses, so 1.0 files, which carry NATIVE_NOTE_1_0, load as
# before and only the text written for them changes
# (test_session.py::test_the_1_0_files_still_load).
NATIVE_NOTE = (
    "# Units: V, cm²/s, mM, cm/s, mm², µm. Simulated by echem-lab's native solver\n"
    "# (echemlab.solution, numerics.engine: native), not Soft Potato. Cite echem-lab\n"
    "# (see echem-lab/CITATION.md).\n"
)
NATIVE_NOTE_1_0 = (
    "# Units: V, cm²/s, mM, cm/s, mm², µm. Simulated by echem-lab's native solver\n"
    "# (echemlab.solution, numerics.engine: native), not Soft Potato; echem-lab is\n"
    "# built on Soft Potato: cite it as its author asks (see echem-lab/CITATION.md).\n"
)
# The last line of a mixed model's header: echem-lab, not Soft Potato, computes it;
# 1.0 files named Soft Potato there (MIXED_CITE_LINE_1_0, for the same test's swap)
MIXED_CITE_LINE = "# and echem-lab itself (see echem-lab/CITATION.md).\n"
MIXED_CITE_LINE_1_0 = "# and Soft Potato, as its author asks (see echem-lab/CITATION.md).\n"


def to_yaml(cfg: FitConfig) -> str:
    """Serialise a FitConfig with a header saying what it is: its model as its network when
    that reads back to the very same model, else as its legacy body."""
    return _to_yaml(cfg, network=True)


def legacy_to_yaml(cfg: FitConfig) -> str:
    """The fit.yaml with its model as the legacy body (`mechanism:`, `surface:`, `mixed:`),
    the form echem-lab 2.0 wrote before network files; every reader still loads it."""
    return _to_yaml(cfg, network=False)


def _to_yaml(cfg: FitConfig, network: bool) -> str:
    """to_yaml, with the network form (`network`) or the legacy body only."""
    body = asdict(cfg)
    model = body.pop("chemistry")
    # General mechanisms, surface and mixed models live under their own key, or as their
    # network when it reads back to this very model (mechanisms, surface, mixed and
    # simple-mode models); simple mode's legacy body is `chemistry:`
    nf = _network_form(cfg.chemistry) if network else None
    if nf is not None:
        from .model_file import network_body

        model, key = network_body(nf), "network"
    elif isinstance(cfg.chemistry, SurfaceModel):
        _surface_body(model)
        key = "surface"
    elif isinstance(cfg.chemistry, MixedModel):
        _mixed_body(model)
        key = "mixed"
    elif isinstance(cfg.chemistry, MechanismSpec):
        _drop_mechanism_defaults(model)
        key = "mechanism"
    else:
        if model.get("kinetics") != "marcus":  # only Marcus files write lambda_eV
            model.pop("lambda_eV", None)
        if model.get("T_K") == DEFAULT_T_K:  # only a run away from 25 °C writes it
            model.pop("T_K", None)
        key = "chemistry"
    # only a model behind R_u writes it (a legacy mixed model's R_u is always written)
    if key not in ("surface", "mixed") and not model.get("Ru_ohm"):
        model.pop("Ru_ohm", None)
    # A disc written by its radius reloads by its radius; area-given files read as before.
    if body["waveform"].get("E_vertex2") is None:  # two-segment files read as before
        body["waveform"].pop("E_vertex2", None)
    # 1.x's ramp with bin averages is what a file without the block reads as: written only
    # when it says something else (a staircase, or the end-of-step flag)
    if cfg.waveform.acquisition == Acquisition():
        body["waveform"].pop("acquisition", None)
    else:
        body["waveform"]["acquisition"] = _acquisition_body(cfg.waveform.acquisition)
    # the pulse block: written for NPV/DPV/SWV only, without the keys that do not
    # apply to the technique (None) or keep their default
    if cfg.waveform.pulse is None:
        body["waveform"].pop("pulse", None)
    else:
        default = asdict(Pulse())
        body["waveform"]["pulse"] = {
            k: v for k, v in asdict(cfg.waveform.pulse).items()
            if v is not None and (k in PULSE_ALWAYS or v != default[k])
        }  # fmt: skip
    # the observation: a current unless said otherwise, so only "charge" is written
    if body["waveform"].get("observation", "current") == "current":
        body["waveform"].pop("observation", None)
    electrode = body["electrode"]
    if electrode["disc_radius_mm"] is None:
        del electrode["disc_radius_mm"]
    else:
        del electrode["area_mm2"]
    body = {"schema": SCHEMA_VERSION, key: model, **body}
    if body["numerics"].get("equilibrium") == "lumped":
        # the default, left out: a file without it reads as lumped, and files
        # written before the option stay byte for byte as they were
        del body["numerics"]["equilibrium"]
    body["numerics"].pop("grid_plan", None)  # a fit's internal frozen grid, never written
    if body["numerics"].get("grid") == "fixed":
        # the default grid, left out as the equilibrium form: older files unchanged
        del body["numerics"]["grid"]
    if isinstance(cfg.chemistry, SurfaceModel):  # its own integrator: numerics do not apply
        del body["numerics"]
    if isinstance(cfg.chemistry, MixedModel) and body["numerics"]["engine"] != "auto":
        # mixed.py runs only on the native engine: "auto" (which resolves there) is written
        # as asked, any other value as native, so a file reads back as it ran
        body["numerics"]["engine"] = "native"
    if not body["bounds"]:
        del body["bounds"]
    else:
        body["bounds"] = {k: list(v) for k, v in body["bounds"].items()}
    if body["segments"] is None:  # files without a segment choice read as before
        del body["segments"]
    else:
        body["segments"] = [int(k) for k in body["segments"]]
    if not body["windows"]:
        del body["windows"]
    else:
        body["windows"] = {int(k): [float(x) for x in v] for k, v in body["windows"].items()}
    if cfg.background is None:  # files without a background read as before
        del body["background"]
    else:
        body["background"] = cfg.background.record()
    if cfg.capacitance is None:  # C_dl files read as before
        del body["capacitance"]
    else:
        body["capacitance"] = cfg.capacitance.record()
    if cfg.resistance is None:  # files without a law or R_p read as before
        del body["resistance"]
    else:
        body["resistance"] = cfg.resistance.record()
    if cfg.cycles == "all":  # the default: a file without the key reads the same
        del body["cycles"]
    if isinstance(cfg.chemistry, SurfaceModel):
        engine_note = (
            "# Units: V, s⁻¹, mol/cm², s, mm². Simulated by echemlab.surface (not Soft\n"
            "# Potato): cite the papers in surface.SURFACE_CITATIONS.\n"
        )
    elif isinstance(cfg.chemistry, MixedModel):
        engine_note = (
            "# Units: V, cm²/s, mM, cm/s, s⁻¹, mol/cm², M⁻¹ s⁻¹, Ω, mm². Simulated by\n"
            "# echemlab.mixed on echem-lab's native solver (not Soft Potato). Cite the\n"
            "# papers in mixed.MIXED_CITATIONS:\n"
            f"#   {', '.join(MIXED_CITATIONS)};\n"
            + (
                "# a dissolution (kind solubility/ksp) also mixed.DISSOLUTION_CITATIONS:\n"
                f"#   {', '.join(DISSOLUTION_CITATIONS)};\n"
                if any(isinstance(x, Dissolution) for x in cfg.chemistry.exchanges)
                else ""
            )
            + (  # a finite film in place of the layer
                "# a finite film (tau_film_s) also mixed.FILM_CITATIONS:\n"
                f"#   {', '.join(FILM_CITATIONS)};\n"
                if cfg.chemistry.surface.tau_film_s is not None
                else ""
            )
            + MIXED_CITE_LINE
        )
    else:  # a solution model: the native core, the only engine
        engine_note = NATIVE_NOTE
    header = (
        "# echem-lab fit configuration. Apply it to a folder with:\n"
        "#   cd echem-lab && uv run python fit_folder.py --data-dir <folder> --config <this file>\n"
        + engine_note
    )
    return header + yaml.safe_dump(body, sort_keys=False, allow_unicode=True)


def _network_form(model):
    """model_file.network_form (the NetworkFile a writer saves, or None to stay legacy);
    model_file imports this module, hence the import here."""
    from .model_file import network_form

    return network_form(model)


def mechanism_to_yaml(spec: MechanismSpec) -> str:
    """A mechanism alone, to share between people or load into the builder: its network
    file when the network reads back to this mechanism, else the legacy file."""
    nf = _network_form(spec)
    if nf is not None:
        from .model_file import network_to_yaml

        return network_to_yaml(nf)
    return legacy_mechanism_to_yaml(spec)


def legacy_mechanism_to_yaml(spec: MechanismSpec) -> str:
    """The legacy mechanism file (`mechanism:` body): the form echem-lab wrote before network
    files, and what mechanism_to_yaml still writes for a mechanism its network cannot hold
    exactly."""
    header = (
        "# echem-lab mechanism. Load it in the app's mechanism builder.\n"
        "# Units: D cm²/s, c mM, E0 V (at pH_ref when H⁺ > 0), k0 cm/s,\n"
        "# k s⁻¹ (first order) or M⁻¹ s⁻¹ (second order). .nan = still to fill in.\n"
    )
    return header + yaml.safe_dump(
        {"schema": SCHEMA_VERSION, "mechanism": mechanism_body(spec)},
        sort_keys=False,
        allow_unicode=True,
    )


def mixed_to_yaml(model: MixedModel) -> str:
    """A mixed model alone, to share or to load back into the app's mixed-model form: its
    network file when the network reads back to this very model, else the legacy
    `mixed:` file."""
    nf = _network_form(model)
    if nf is not None:
        from .model_file import network_to_yaml

        return network_to_yaml(nf)
    return legacy_mixed_to_yaml(model)


def legacy_mixed_to_yaml(model: MixedModel) -> str:
    """The legacy mixed-model file (`mixed:` body): the form echem-lab wrote before network
    files, and what mixed_to_yaml still writes for a model its network cannot hold exactly."""
    header = (
        "# echem-lab mixed surface–solution model. Load it in the app's mixed-model form.\n"
        "# Units: D cm²/s, c mM, E0 V, k0 cm/s, ks_s s⁻¹, Γ mol/cm², k_ads M⁻¹ s⁻¹,\n"
        "# k_des s⁻¹, Ru Ω. ks_s .inf = reversible couple.\n"
    )
    body = _mixed_body(asdict(model))
    return header + yaml.safe_dump(
        {"schema": SCHEMA_VERSION, "mixed": body}, sort_keys=False, allow_unicode=True
    )


class _BoundedLoader(yaml.SafeLoader):
    """yaml.SafeLoader under a budget: the composer counts nodes, aliases and nesting
    as it builds the node graph, and refuses past the budget before anything is constructed;
    the constructor refuses a key given twice in one mapping (PyYAML keeps the last)."""

    def __init__(self, stream, budget: _limits.Limits):
        super().__init__(stream)
        self._budget, self._depth, self._nodes, self._aliases = budget, 0, 0, 0

    def compose_node(self, parent, index):
        """One node, counted: an alias against max_yaml_aliases, any other node against
        max_yaml_nodes and its nesting against max_yaml_depth (the composer recurses, so
        the depth is refused here, long before Python's recursion limit)."""
        if self.check_event(yaml.AliasEvent):
            self._aliases += 1
            self._budget.check("max_yaml_aliases", self._aliases, "YAML aliases")
            return super().compose_node(parent, index)
        self._nodes += 1
        self._budget.check("max_yaml_nodes", self._nodes, "YAML nodes")
        self._depth += 1
        try:
            self._budget.check("max_yaml_depth", self._depth, "YAML nesting")
            return super().compose_node(parent, index)
        finally:
            self._depth -= 1

    def check_keys(self, node) -> None:
        """Refuse a mapping one of whose own keys is given twice. Run on every mapping of
        the composed graph before anything is constructed: PyYAML's merge (flatten_mapping)
        rewrites a merged mapping's node in place, so checking during construction would
        see inherited keys as repeated. Keys merged in by `<<` are
        not a mapping's own: a key beside a merge overrides it, as YAML says. Only scalar
        keys are compared (a list or mapping as a key is refused by construction)."""
        seen = set()
        for key_node, _ in node.value:
            if key_node.tag == "tag:yaml.org,2002:merge" or not isinstance(
                key_node, yaml.ScalarNode
            ):
                continue
            key = self.construct_object(key_node)
            try:
                hash(key)
            except TypeError:
                continue
            # equal as dict keys is the same key (1 and true, 1 and 1.0): the dict would
            # keep one of them silently
            if key in seen:
                raise yaml.constructor.ConstructorError(
                    "while constructing a mapping", node.start_mark,
                    f"found the key {key!r} twice (a duplicate key)", key_node.start_mark,
                )  # fmt: skip
            seen.add(key)


def _expanded(root, budget: _limits.Limits) -> list:
    """Refuse a node graph whose aliases and merges expand past the budget, walked without
    recursion. Aliases share nodes, so a small file can stand for a huge tree (nested
    anchors used ten times each: 10^9 nodes from a few hundred bytes); every consumer that
    walks the loaded data walks the expanded tree. Counts each node once per path that
    reaches it (max_yaml_expanded_nodes) and the deepest path (max_yaml_depth), memoised
    per node. An alias to a node that contains it (a cycle) is refused by name. Returns
    every mapping node of the graph, once each (for the duplicate-key check)."""
    size: dict[int, int] = {}
    depth: dict[int, int] = {}
    on_path: dict[int, str] = {}  # the nodes being walked, by where they are
    mappings = []
    stack = [(root, False, "")]
    while stack:
        node, done, where = stack.pop()
        key = id(node)
        if done:
            del on_path[key]
            kids = _children(node)
            size[key] = 1 + sum(size[id(k)] for k, _ in kids)
            depth[key] = 1 + max((depth[id(k)] for k, _ in kids), default=0)
            budget.check("max_yaml_expanded_nodes", size[key], "YAML nodes once aliases and "
                         "merges are expanded")  # fmt: skip
            budget.check("max_yaml_depth", depth[key], "YAML nesting once aliases and merges "
                         "are expanded")  # fmt: skip
            continue
        if key in size:
            continue
        if isinstance(node, yaml.MappingNode):
            mappings.append(node)
        on_path[key] = where
        stack.append((node, True, where))
        for kid, label in _children(node):
            if id(kid) in on_path:  # a cycle: named where its anchor is
                raise ValueError(f"{on_path[id(kid)] or 'the document'} contains itself (a "
                                 "YAML alias to its own anchor)")  # fmt: skip
            if id(kid) not in size:
                stack.append((kid, False, f"{where}.{label}" if where else label))
    return mappings


def _children(node) -> list[tuple[object, str]]:
    """A node's children with a label for messages: a mapping's keys and values, a list's
    items."""
    if isinstance(node, yaml.MappingNode):
        out = []
        for k, v in node.value:
            label = str(k.value) if isinstance(k, yaml.ScalarNode) else "?"
            out += [(k, label), (v, label)]
        return out
    if isinstance(node, yaml.SequenceNode):
        return [(v, f"[{i}]") for i, v in enumerate(node.value)]
    return []


def load_yaml(text: str, limits: _limits.Limits | None = None) -> object:
    """yaml.safe_load under a budget, its parse errors as the readers' ValueError:
    bad indentation, a tab, an unclosed bracket, a list as a key (yaml.YAMLError), and
    PyYAML's native errors on a malformed explicit tag (`!!bool x` KeyError, `!!int ""`
    IndexError, `!!timestamp x` AttributeError).

    Before anything is constructed: the text's length (max_model_bytes, in characters),
    the nodes, aliases and nesting as they are composed, then the node graph once aliases
    and merges are expanded (`_expanded`, no recursion). A key twice in one mapping is
    refused (PyYAML kept the last). A budget exceeded is LimitError (a ValueError); the
    budgets are `limits`, else those in force (limits.current): never the file's own.
    """
    budget = limits if limits is not None else _limits.current()
    if isinstance(text, str):
        budget.check("max_model_bytes", len(text), "characters of YAML text")
    loader = None
    try:
        loader = _BoundedLoader(text, budget)  # reads the stream: a ReaderError here too
        node = loader.get_single_node()
        if node is None:
            return None
        for mapping in _expanded(node, budget):
            loader.check_keys(mapping)
        return loader.construct_document(node)
    except _limits.LimitError:
        raise
    # ValueError too: `!!int xyz` or a bad date is int()'s or date()'s message alone
    # OverflowError: a sexagesimal !!float too long for a float
    except (yaml.YAMLError, ValueError, TypeError, KeyError, IndexError, AttributeError,
            OverflowError, RecursionError) as exc:  # fmt: skip
        raise ValueError(f"not a readable YAML file: {type(exc).__name__}: {exc}") from None
    finally:
        if loader is not None:
            loader.dispose()


def schema_of(data: dict) -> int:
    """The format version of a loaded file's dict (absent: 1, a 1.x file), refused when
    this echem-lab cannot read it."""
    version = data.get("schema", 1)
    if version not in READABLE_SCHEMAS or isinstance(version, bool):
        raise ValueError(
            f"config schema must be one of {', '.join(map(str, READABLE_SCHEMAS))}, not "
            f"{version!r}: a newer echem-lab wrote this file"
        )
    return version


def _network(body):
    """The model a file's `network` mapping is: a MechanismSpec, a SurfaceModel or a
    MixedModel, model_file.to_model. model_file imports this module, hence the
    import here."""
    from .model_file import network_from_body, to_model

    try:
        return to_model(network_from_body(body))
    except OverflowError as exc:  # a huge integer anywhere: a bad file, not a crash
        raise ValueError(f"network: a number is too large ({exc})") from None


# What a network that is not the model a loader wants is, and where it loads
_NETWORK_HOME = {
    MechanismSpec: "a solution mechanism, which loads in the mechanism builder",
    SurfaceModel: "a surface model, which loads with its fit.yaml or session (Session → Load)",
    MixedModel: "a mixed model, which loads in the mixed-model form",
    # a simple-mode network, as a simple-mode fit.yaml has no mechanism for the builder
    Chemistry: "the simple E/EC/EC′ form, which loads with its fit.yaml or session "
    "(Session → Load)",
}


def _network_as(body, cls, what: str):
    """The model a `network` mapping is, refused by name unless it is a `cls`."""
    model = _network(body)
    if not isinstance(model, cls):
        raise ValueError(f"no {what} in this file: it holds a reaction network of "
                         f"{_NETWORK_HOME[type(model)]}")  # fmt: skip
    return model


def _one_model(data: dict) -> None:
    """Refuse a file that holds two models (a legacy body and a network count alike)."""
    given = [k for k in MODEL_KEYS if k in data]
    if len(given) > 1:
        raise ValueError(
            f"give one model ('chemistry', 'mechanism', 'surface', 'mixed' or 'network'), "
            f"not {given}"
        )


@_readable
def model_from_data(data: dict):
    """The legacy model a loaded file's dict holds (chemistry, mechanism, surface or mixed
    key; not validated: drafts load), or None when it holds none. The container is checked
    first, as from_yaml and read_session check it: a session's version, and one model key
    at most (`session: 999` and a file with two models must not be accepted)."""
    if "session" in data:
        _session_version(data)
    _one_model(data)
    if "network" in data:
        return _network(data["network"])
    if "surface" in data:
        return _surface(data["surface"])
    if "mixed" in data:
        return _mixed(data["mixed"])
    if "mechanism" in data:
        return _mechanism(data["mechanism"])
    if "chemistry" in data:
        return _build(Chemistry, data["chemistry"])
    return None


@_readable
def mixed_from_yaml(text: str) -> MixedModel:
    """Mixed model from a mixed-model file or from a full fit.yaml (its 'mixed' key), or
    from the network of a mixed model, alone or as a fit.yaml's model."""
    data = load_yaml(text) or {}
    if isinstance(data, dict):
        schema_of(data)
        _one_model(data)
        if "network" in data:  # a mixed model's network; any other is named
            return _network_as(data["network"], MixedModel, "'mixed' model")
    if not isinstance(data, dict) or "mixed" not in data:
        raise ValueError("no 'mixed' model in this file")
    return _mixed(data["mixed"])


@_readable
def mechanism_from_yaml(text: str) -> MechanismSpec:
    """Mechanism from a mechanism file, a network file, or a full fit.yaml (its 'mechanism'
    or 'network' key; a network is loaded into the mechanism it is)."""
    data = load_yaml(text) or {}
    if isinstance(data, dict):
        schema_of(data)
        _one_model(data)
        if "network" in data:
            return _network_as(data["network"], MechanismSpec, "'mechanism'")
    if not isinstance(data, dict) or "mechanism" not in data:
        raise ValueError("no 'mechanism' in this file (a simple-mode fit.yaml has none)")
    return _mechanism(data["mechanism"])


def _session_version(data: dict) -> int:
    """The `session` version of a session file's dict, refused if this echem-lab cannot
    read it (a newer one, or not a positive whole number)."""
    version = data.get("session")
    if isinstance(version, bool) or not isinstance(version, int) or version < 1:
        raise ValueError(f"session must be a version number, not {version!r}")
    if version > SESSION_VERSION:
        raise ValueError(
            f"this session file is version {version}; this echem-lab reads up to "
            f"{SESSION_VERSION}: update echem-lab to load it"
        )
    return version


@_readable
def from_yaml(text: str) -> FitConfig:
    """Parse and validate a FitConfig (also the fit.yaml inside a session file)."""
    data = load_yaml(text) or {}
    if not isinstance(data, dict):
        raise ValueError("a fit configuration is a mapping of keys to values")
    schema_of(data)
    flag_end_of_step(data)  # reads a session's file list: before its keys go
    if "session" in data:
        # A session file: its version first, then its own keys go; every other key is
        # checked as strictly as in a plain fit.yaml.
        _session_version(data)
        for key in SESSION_KEYS:
            data.pop(key, None)
        if not any(k in data for k in MODEL_KEYS):
            raise ValueError(
                "this session was saved with an incomplete model: it holds no fit "
                "configuration (load it in the app, complete the model, save again)"
            )
    data.pop("schema", None)  # checked above: version 1 and 2 bodies are the same keys
    data.pop(CASE_KEY, None)  # a literature case's own block: read by literature.py
    _one_model(data)
    numerics = retired_engine(data.pop("numerics", None))  # a 1.x "softpotato" file
    if "network" in data:
        model = _network(data.pop("network"))
    elif "surface" in data:
        model = _surface(data.pop("surface"))
    elif "mixed" in data:
        model = _mixed(data.pop("mixed"))
    elif "mechanism" in data:
        model = _mechanism(data.pop("mechanism"))
    else:
        model = _build(Chemistry, data.pop("chemistry", None))
    if isinstance(model, MixedModel):  # its `mixed:` body or its network
        # mixed.py always runs on the native engine: a file that names Soft Potato is wrong
        # ("auto" resolves to native for a mixed model, engine.resolve_engine)
        numerics = {"engine": "native", **(numerics or {})}
        if numerics["engine"] not in ("native", "auto"):
            raise ValueError("a mixed model runs on the native engine: numerics.engine native")
    bounds = data.pop("bounds", None) or {}
    if not isinstance(bounds, dict):
        raise ValueError("bounds must map a fitted parameter to [lower, upper]")
    segments, windows = _segment_choice(data.pop("segments", None), data.pop("windows", None))
    bg_body = data.pop("background", None)
    background = None if bg_body is None else bgm.from_record(bg_body)
    cap_body = data.pop("capacitance", None)
    capacitance = None if cap_body is None else bgm.cpe_from_record(cap_body)
    res_body = data.pop("resistance", None)
    resistance = None if res_body is None else cell_from_record(res_body)
    cfg = FitConfig(
        chemistry=model,
        electrode=_electrode(data.pop("electrode", None)),
        waveform=_build(Waveform, data.pop("waveform", None)),
        fit=list(data.pop("fit", [])),
        max_iterations=int(data.pop("max_iterations", 80)),
        read=_build(ReadSpec, data.pop("read", None)),
        bounds={k: tuple(float(x) for x in v) for k, v in bounds.items()},
        numerics=_build(Numerics, numerics),
        segments=segments,
        windows=windows,
        background=background,
        capacitance=capacitance,
        resistance=resistance,
        cycles=cycle_choice(data.pop("cycles", "all")),
    )
    if data:
        raise ValueError(f"unknown config keys: {sorted(data)}")
    if (segments is not None or windows) and cfg.waveform.technique not in ("CV", "LSV"):
        raise ValueError("segments and windows apply to a CV or LSV fit only")
    if background is not None and cfg.waveform.technique not in ("CV", "LSV"):
        raise ValueError("a background applies to a CV or LSV fit only")
    _check_capacitance(cfg)
    _check_resistance(cfg)
    if cfg.cycles != "all" and cfg.waveform.technique != "CV":
        raise ValueError(f"cycles: {cfg.cycles} applies to a CV fit only")
    if cfg.waveform.is_pulse and (CAPACITANCE in cfg.fit or cfg.capacitance is not None):
        # refused at load, as fit_sweeps refuses it file by file
        what = "a CPE" if cfg.capacitance is not None else f"a projected C_dl ({CAPACITANCE})"
        raise ValueError(f"{what} applies to a CV or LSV fit: a pulse fit holds C_dl in the "
                         "model (q_C), not as a projection")  # fmt: skip
    # A general mechanism is validated when it runs (engine.as_spec), where a value still
    # to be filled in gets a message naming it; simple mode is checked here.
    if isinstance(cfg.chemistry, Chemistry):
        cfg.chemistry.validate()
    cfg.electrode.validate()
    cfg.waveform.validate()
    cfg.numerics.validate()
    if not cfg.fit:
        raise ValueError("config lists no parameters to fit")
    if isinstance(cfg.chemistry, SurfaceModel) and cfg.waveform.technique == "CA":
        raise ValueError("surface models are fitted to CV or LSV, not CA")
    if (isinstance(cfg.chemistry, MixedModel) and cfg.waveform.technique not in ("CV", "LSV")
            and not cfg.waveform.is_pulse):  # fmt: skip
        # a CA is not fitted for mixed models (an SWV would load, then fail); a
        # pulse runs through mixed.simulate
        raise ValueError(f"mixed models are fitted to CV or LSV, not {cfg.waveform.technique}")
    rows = (cfg.numerics.equilibrium == "algebraic" and isinstance(cfg.chemistry, MechanismSpec)
            and any(c.fast for c in cfg.chemistry.chemistry))  # fmt: skip
    if (cfg.numerics.engine == "native" or rows) and isinstance(
        cfg.chemistry, (Chemistry, MechanismSpec)
    ):
        # Outside the native engine's scope every file would fail: refused at load instead
        # (equilibrium rows run there whatever numerics.engine)
        refusal = native_refusal(cfg.chemistry, cfg.electrode, cfg.waveform)
        if refusal:
            what = "numerics.equilibrium algebraic" if rows else "numerics.engine native"
            raise ValueError(f"{what} cannot run this model: {refusal}")
    if not isinstance(cfg.chemistry, Chemistry):
        # Caught here, before a whole folder fails file by file (simple-mode names are
        # checked by fit_sweeps against FITTABLE, which depends on the kinetics chosen).
        allowed = fit_keys(cfg.chemistry, cfg.numerics.equilibrium)
        if cfg.capacitance is not None:
            allowed = [*allowed, bgm.ALPHA_KEY]
        if cfg.resistance is not None:
            allowed = [*allowed, *cfg.resistance.param_keys()]
        unknown = sorted(set(cfg.fit) - set(allowed))
        if unknown:
            kind = (
                "surface regime"
                if isinstance(cfg.chemistry, SurfaceModel)
                else "mixed model"
                if isinstance(cfg.chemistry, MixedModel)
                else "mechanism"
            )
            raise ValueError(f"cannot fit {unknown} in this {kind}; choose from {allowed}")
    model_fit = [n for n in cfg.fit if n != bgm.ALPHA_KEY]
    check_limits(cfg.chemistry, model_fit, cfg.bounds, cfg.electrode, cfg.resistance,
                 cfg.numerics.equilibrium)  # fmt: skip
    return cfg


def _check_resistance(cfg: FitConfig) -> None:
    """An R_u law and R_p at load, as fit.fit_sweeps would refuse them file by
    file: one R_u, and only the record's own keys fitted (simple mode too)."""
    cell = cfg.resistance
    own = set(cell.param_keys()) if cell is not None else set()
    stray = sorted({n for n in cfg.fit if n in CELL_KEYS} - own)
    if stray:
        raise ValueError(f"cannot fit {stray}: not a key of `resistance` "
                         f"({', '.join(sorted(own)) or 'none given'})")  # fmt: skip
    if cell is not None and cell.active and cfg.waveform.technique == "CA":
        # batch fits a CA with Cottrell's closed form (fit.fit_cottrell_transient), which has
        # no R_u: a law or R_p there would be read and silently ignored
        raise ValueError("`resistance` (an R_u law or R_p) applies to a CV or LSV fit: a CA "
                         "fit is Cottrell's closed form, without R_u")  # fmt: skip
    ru = float(getattr(cfg.chemistry, "Ru_ohm", 0.0) or 0.0)
    if cell is not None and cell.law is not None and ru > 0:
        raise ValueError("an R_u law (`resistance: law`) replaces the model's Ru_ohm: give one "
                         "or the other")  # fmt: skip


def _check_capacitance(cfg: FitConfig) -> None:
    """A CPE at load, as fit.fit_sweeps would refuse it file by file."""
    cpe = cfg.capacitance
    if cpe is None:
        if bgm.ALPHA_KEY in cfg.fit:
            raise ValueError(f"{bgm.ALPHA_KEY} is fitted only with `capacitance: {{kind: cpe}}`")
        return
    if cfg.waveform.technique not in ("CV", "LSV"):
        raise ValueError("a CPE capacitance applies to a CV or LSV fit only")
    if "Cdl_uF" not in cfg.fit:
        raise ValueError("a CPE capacitance is fitted through Cdl_uF (its Q): add it to `fit`")
    if bgm.ALPHA_KEY in cfg.bounds:
        lo, hi = bgm.ALPHA_BOUNDS
        raise ValueError(f"{bgm.ALPHA_KEY} takes no bounds: its range is [{lo:g}, {hi:g}]")


CYCLE_MODES = ("all", "each")


def cycle_choice(value) -> str | int:
    """`cycles` of a fit.yaml, checked: "all", "each" or a cycle number k ≥ 1."""
    if isinstance(value, str) and value.strip().lower() in CYCLE_MODES:
        return value.strip().lower()
    if isinstance(value, int) and not isinstance(value, bool) and value >= 1:
        return value
    raise ValueError(f"cycles is `all`, `each` or a cycle number (1, 2, ...), not {value!r}")


def _segment_number(k) -> int:
    """A segment number from YAML: a whole number ≥ 1."""
    if isinstance(k, bool) or not isinstance(k, (int, float, str)):
        raise ValueError(f"a segment is a whole number ≥ 1, not {k!r}")
    try:
        n = int(k)
    except ValueError:
        raise ValueError(f"a segment is a whole number ≥ 1, not {k!r}") from None
    if n != float(k) or n < 1:
        raise ValueError(f"a segment is a whole number ≥ 1, not {k!r}")
    return n


def _segment_choice(segments, windows) -> tuple[list[int] | None, dict]:
    """`segments` and `windows` of a fit.yaml, checked: (list or None, {segment: (lo, hi)})."""
    if segments is not None:
        if not isinstance(segments, list) or not segments:
            raise ValueError("segments is a non-empty list of segment numbers (1, 2, ...)")
        segments = sorted({_segment_number(k) for k in segments})
    out = {}
    if windows is not None:
        if not isinstance(windows, dict):
            raise ValueError("windows maps a segment number to [E_low, E_high]")
        for k, w in windows.items():
            n = _segment_number(k)
            if not isinstance(w, (list, tuple)) or len(w) != 2:
                raise ValueError(f"windows: segment {n} needs [E_low, E_high] in V")
            lo, hi = (float(x) for x in w)
            if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi):
                raise ValueError(f"windows: segment {n} needs E_low < E_high, finite, in V")
            out[n] = (lo, hi)
    return segments, out


def mechanism_body(spec: MechanismSpec) -> dict:
    """A MechanismSpec as the dict mechanism files hold (NaN: still to fill in)."""
    body = asdict(spec)
    if not body.get("Ru_ohm"):  # files without R_u read as before
        body.pop("Ru_ohm", None)
    _drop_mechanism_defaults(body)
    return body


def mechanism_from_body(body: dict) -> MechanismSpec:
    """MechanismSpec from mechanism_body's dict (not validated: drafts load)."""
    if not isinstance(body, dict):
        raise ValueError("a mechanism is a mapping of keys to values")
    return _mechanism(body)


@dataclass
class SessionFile:
    """What the app's session loader read: a session, or a 1.0 fit.yaml or model file.

    kind: "session", "fit" (a fit.yaml), "mechanism" or "mixed" (a model file alone).
    app, files: a session's own blocks ({} otherwise). config: the fit.yaml part as written
    (model key, electrode, waveform, numerics...; {} for a session saved with an incomplete
    model). model: the FitConfig, MechanismSpec or MixedModel of a 1.0 file (None for a
    session, which the app restores from `app`).
    """

    kind: str
    app: dict = field(default_factory=dict)
    files: dict = field(default_factory=dict)
    config: dict = field(default_factory=dict)
    model: object = None
    # its waveform carries the PalmSens end-of-step flag (set by the translator, or saved)
    end_of_step: bool = False


def session_to_yaml(app: dict, files: dict, cfg: FitConfig | None = None) -> str:
    """A session file: the fit.yaml of `cfg` (None: the model is incomplete), then the app's
    inputs and the data files' names, sizes and hashes."""
    header = (
        "# echem-lab session. Load it with the app's sidebar → Session → Load. It holds\n"
        "# the app's inputs (models, builder tables, fit choices) and, for each data file,\n"
        "# its name, size and SHA-256 hash: never the data. Re-attach the files after\n"
        "# loading; a file whose hash differs is reported.\n"
    )
    if cfg is not None:
        # fit_folder.py reads this part as a plain fit.yaml (from_yaml skips the rest)
        top = to_yaml(cfg)
    else:
        top = (
            "# No fit configuration: the model was incomplete when the session was saved.\n"
            "# Cite echem-lab (see echem-lab/CITATION.md).\n"
            + yaml.safe_dump({"schema": SCHEMA_VERSION}, sort_keys=False)
        )
    extra = {"session": SESSION_VERSION, "app": app, "files": files}
    # flow style for lists of scalars: a table row, a fit list, stays on one line
    return (
        header
        + top
        + yaml.safe_dump(extra, sort_keys=False, allow_unicode=True, default_flow_style=None)
    )


@_readable
def read_session(text: str) -> SessionFile:
    """A session file, or a 1.0 fit.yaml, mechanism or mixed-model file, for the app.

    A session is not validated as a fit configuration (it may hold a draft); a 1.0 file is
    parsed as its own loader parses it, with that loader's error messages.
    """
    data = load_yaml(text)
    if not isinstance(data, dict):
        raise ValueError("not an echem-lab session, fit.yaml or model file")
    schema_of(data)
    end_of_step = flag_end_of_step(data)
    if "session" in data:
        _session_version(data)
        app, files = data.get("app") or {}, data.get("files") or {}
        if not isinstance(app, dict) or not isinstance(files, dict):
            raise ValueError("a session's app and files are mappings of keys to values")
        config = {k: v for k, v in data.items() if k not in (*SESSION_KEYS, "schema")}
        return SessionFile("session", app, files, config, end_of_step=end_of_step)
    config = {k: v for k, v in data.items() if k != "schema"}
    if "fit" in data:
        return SessionFile("fit", config=config, model=from_yaml(text), end_of_step=end_of_step)
    if "network" in data:  # a network file alone: the model it is
        _one_model(data)
        model = _network(data["network"])
        if isinstance(model, SurfaceModel):
            # no surface model file exists: a layer travels in its fit.yaml or session
            raise ValueError("this network is a surface model alone: load the fit.yaml or "
                             "session that holds it (a layer needs its electrode and "
                             "technique)")  # fmt: skip
        if isinstance(model, Chemistry):
            # nor a simple-mode model file: the form travels in its fit.yaml or session
            raise ValueError("this network is the simple E/EC/EC′ form alone: load the "
                             "fit.yaml or session that holds it")  # fmt: skip
        kind = "mixed" if isinstance(model, MixedModel) else "mechanism"
        return SessionFile(kind, config=config, model=model)
    if "mechanism" in data:  # a mechanism file alone
        return SessionFile("mechanism", config=config, model=mechanism_from_yaml(text))
    if "mixed" in data:
        return SessionFile("mixed", config=config, model=mixed_from_yaml(text))
    return SessionFile("fit", config=config, model=from_yaml(text),  # its own message
                       end_of_step=end_of_step)  # fmt: skip


MODEL_PARTS = (*MODEL_KEYS, "electrode", "waveform", "numerics")


def model_parts(data: dict) -> dict:
    """The model, electrode, waveform and numerics of a fit.yaml's dict, as to_yaml writes
    them (defaults filled in, not validated), to compare two files part by part; {} when
    the dict holds no model. The model is returned under the key `data` holds it under,
    whichever form to_yaml writes it in (a legacy mechanism file and a network compare
    as the same model)."""
    numerics = retired_engine(data.get("numerics"))
    model = model_from_data(data)
    if model is None:
        return {}
    if isinstance(model, MixedModel):
        numerics = {"engine": "native", **(numerics or {})}
    cfg = FitConfig(
        chemistry=model,
        electrode=_electrode(data.get("electrode")),
        waveform=_build(Waveform, data.get("waveform")),
        fit=[],
        numerics=_build(Numerics, numerics),
    )
    body = yaml.safe_load(to_yaml(cfg))
    written = next(k for k in MODEL_KEYS if k in body)
    asked = next(k for k in MODEL_KEYS if k in data)
    body[asked] = body.pop(written)
    return {k: body[k] for k in MODEL_PARTS if k in body}
