"""
model_file.py — the reaction network as a saved file, and the translator into it.

echem-lab 2.0 stores a model as its reaction network (network.Network: species with a
phase, reactions with integer stoichiometry, rate-law parameters as variable keys) and the
values of those keys. This module writes and reads that file and
translates every legacy model kind into it:

- `network_to_yaml` / `network_from_yaml`: the network file, `schema: 2` with a `network`
  key (config.SCHEMA_VERSION). It declares its rate convention: `IUPAC`, the rate of
  reaction r = k_f Π c^ν − k_b Π c^ν with dc/dt = N·r, so `2 B = B2` at k gives
  dc_B/dt = −2k c_B² (1.x's dimerisation k, kept unchanged). A file may instead declare
  `loss`, k given by the rate of loss of the reaction's first reactant (−dc_A/dt = k Π c^ν,
  common for radical recombination in the literature); the reader converts it to IUPAC,
  k/ν_A (k_b by the first product, k_b/ν_P), and the writer always writes IUPAC.
  Model-level settings that are not network structure (name, notes, R_u, reference) and
  per-reaction settings (a step marked fast for lumping, a transfer's pKa validity
  range) travel with it as `meta`, so a network file holds everything its legacy
  model held.
- `translate(model)`: legacy model → NetworkFile, the same network and values that
  network.from_mechanism builds from the in-memory model. Chemistry (simple
  E/EC/EC′) goes through mechanism.from_chemistry; a notation.Scheme through the model
  notation.build makes. SurfaceModel and MixedModel as the network of their
  states: see *Surface, film and mixed models* below.
- `read_network(text)`: any file kind (FILE_KINDS) → NetworkFile.
- `to_mechanism(nf)`, `to_model(nf)` / `as_model(x)`, `to_chemistry(nf)`: the model a
  network is (MechanismSpec, SurfaceModel, MixedModel, or the simple E/EC/EC′ Chemistry of
  a network marked `simple`), the one view through which every reader
  (config's loaders, engine.as_spec, fit.py) loads a network; a network that is not exactly
  one of them is refused by name.
- `network_form(model)`: what the writers save. A builder mechanism, a
  surface model or a mixed model is written as its network when the network reads back to
  the very same model; anything else stays in its legacy form (config.to_yaml and friends,
  `schema: 2`).

Surface, film and mixed models. A layer's states are `ads`
species (a film's `film` species): S0 (most reduced) … Sk for a chain, Red, Ox, HRed, HOx
for the 1e⁻/1H⁺ square (layers.SQUARE_NAMES). Couple j is the reaction ETj, S_j + n e⁻ =
S_(j−1), `bv` (no k0: Nernstian; k0 and alpha: Butler–Volmer) or `marcus`; on a surface k0
is k_s in s⁻¹. A square adds ET2 (HOx + e⁻ = HRed, its E0 null: the cycle fixes it) and the
protonations C1 (Ox + H⁺ = HOx) and C2 (Red + H⁺ = HRed), mass_action with kf (kH) and pKa,
at the network's pH. What is not a reaction is the phase's (`phases: {ads: {...}}`, a
network.Phase): Γ_T, Frumkin's β γ λ μ, σ(E0'), a film's τ and τ ratio, and a mixed model's
Γ_max. A mixed model joins the solution mechanism's network (labels and keys prefixed
`sol.`), the surface's (prefixed `ads.`) and its exchanges X1…: `langmuir` (dissolved
species = surface state; k_ads, k_des) or `dissolution` (surface state = dissolved species;
k_dis and S0, or Ksp and counter, with nu and reprecipitate as per-reaction settings). The
variable keys are the model's own fit keys (S.Gamma, ET1.E0, ads.ET1.ks, X1.k_des…).

Simple E/EC/EC′ mode. Its network is from_chemistry's (Ox + n e⁻ ⇌ Red as
ET1; EC: Red → P as C1, P with D of Red; EC′: back to the starting species), keys ET1.E0,
ET1.k0, ET1.alpha, ET1.lambda_eV, C1.k. The meta key `simple` marks it and holds what the
network does not: the form's `mechanism` and `kinetics`, and the values it keeps unused
(SIMPLE_UNUSED). Its fit names are the form's (E0, k0_cm_s, D_cm2_s…, mechanism.SIMPLE_KEYS),
since it reads back into the Chemistry, not into a builder mechanism.

Inputs:  legacy models, or YAML text of any echem-lab file kind.
Outputs: NetworkFile (network, values, meta), the network file's YAML text, or the
MechanismSpec a network is.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, fields, is_dataclass, replace
from difflib import get_close_matches
from typing import get_args

import yaml

from . import config
from .layers import SQUARE_NAMES
from .mechanism import (
    CHEMICAL_KINDS,
    ChemicalStep,
    ElectronTransfer,
    MechanismSpec,
    SpeciesSpec,
    from_chemistry,
)
from .mixed import Dissolution, Exchange, MixedModel
from .network import (
    BOUNDARY_LAWS,
    LAWS,
    PHASES,
    Network,
    Phase,
    Reaction,
    Species,
    from_mechanism,
)
from .params import Chemistry, Kinetics, Mechanism
from .surface import SurfaceCouple, SurfaceModel, SurfaceSquare

RATE_CONVENTIONS = ("IUPAC", "loss")
# Model-level settings a network file keeps beside the network (MechanismSpec fields that
# are not structure), and per-reaction ones (ChemicalStep.fast, ElectronTransfer.pKa_ox/red).
# T_K: the model's temperature (any kind), written only when it is not 25 °C.
# simple: the app's simple E/EC/EC′ form: its two selectors and the values the
# form keeps that its network does not use (SIMPLE_UNUSED).
META_KEYS = ("name", "notes", "Ru_ohm", "reference", "T_K", "simple")
# nu and reprecipitate: a dissolution's salt stoichiometry and regrowth (mixed.Dissolution)
REACTION_META_KEYS = ("fast", "pKa_ox", "pKa_red", "nu", "reprecipitate")
REACTION_KEYS = ("label", "lhs", "rhs", "electrons", "protons", "law", "params", "gate")
# Law parameters a network file may name (network.Reaction): (required, optional). Of
# mass_action's kb, pKa and K at most one is given (each fixes k_b); gate_pKa goes with a
# gate and only with one. bv takes k0 and alpha together (Butler–Volmer) or neither
# (Nernstian). Anything else is refused: an unknown name was silently a rate of 0.
LAW_PARAMS = {
    "mass_action": (("kf",), ("kb", "pKa", "K", "gate_pKa")),
    "bv": (("E0",), ("k0", "alpha")),
    "marcus": (("E0", "k0", "lambda"), ()),
    # exchanges of a mixed model: Langmuir uptake and release, and the dissolution
    # of a solid state at its solubility S0, or at Ksp with the counter-ion held at counter
    "langmuir": (("k_ads", "k_des"), ()),
    "dissolution": (("k_dis",), ("S0", "Ksp", "counter")),
}
# The laws of a surface phase that are not reactions (network.Phase): (required, optional)
PHASE_PARAMS = {
    "ads": (("Gamma",), ("Gamma_max", "beta", "gamma", "lambda", "mu", "sigma_E0")),
    "film": (("Gamma", "tau"), ("tau_ratio",)),
}
# The defaults a model holds when its file says nothing (a surface model at 25 °C, no R_u)
DEFAULT_T_K = SurfaceModel().T_K
EQUILIBRIUM_PARAMS = ("kb", "pKa", "K")
# Simple-mode values a network may leave unused, and when it does: k⁰ of a Nernstian
# couple, α unless Butler–Volmer, λ unless Marcus, k_c of an E mechanism. The form keeps
# them (switching kinetics back shows the value typed before), so the file keeps them too.
SIMPLE_UNUSED = {
    "k0_cm_s": lambda kinetics, mechanism: kinetics == "nernst",
    "alpha": lambda kinetics, mechanism: kinetics != "butler_volmer",
    "lambda_eV": lambda kinetics, mechanism: kinetics != "marcus",
    "k_chem_s": lambda kinetics, mechanism: mechanism == "E",
}

# Every file kind the translator reads (every kind the repository holds). Key: the kind,
# value: (what identifies it, the legacy model it holds, where it lives in the repository).
FILE_KINDS = {
    "fit_chemistry": ("fit.yaml with `chemistry:`", "Chemistry (simple E/EC/EC′)",
                      "tests/fixtures/v1_0/fit_simple_ec.yaml; app Export config (legacy "
                      "form of simple mode); "
                      "tests/fixtures/v2_0/legacy_examples/synthetic_swv.yaml"),
    "fit_mechanism": ("fit.yaml with `mechanism:`", "MechanismSpec",
                      "tests/fixtures/v1_0/fit_builder_ece.yaml; gallery 09_dissolved"),
    "fit_surface": ("fit.yaml with `surface:`", "SurfaceModel",
                    "fixtures fit_surface_*; gallery 01–07; synthetic series fit.yaml"),
    "fit_mixed": ("fit.yaml with `mixed:`", "MixedModel",
                  "fixtures fit_mixed; gallery 08a/08b; synthetic dissolution series"),
    "mechanism_file": ("`schema` + `mechanism` only", "MechanismSpec",
                       "examples/mechanisms; fixtures mechanism_*; manual ch. 3–5 blocks"),
    "mixed_file": ("`schema` + `mixed` only", "MixedModel",
                   "tests/fixtures/v1_0/mixed_model.yaml; app Save mixed model"),
    "session": ("`session` + `app` + `files` over a fit.yaml", "any of the above",
                "app Save session (none stored in the repository; tests build them)"),
    "session_draft": ("`session` with no model key", "none: refused",
                      "app Save session with an incomplete model"),
    "template": ("mechanism.TEMPLATES (in code, not a file)", "MechanismSpec",
                 "ECE, EE, dopamine, square; written as mechanism files"),
    "scheme": ("notation.Scheme (app text mode, kept in a session's `app.text`)",
               "the model notation.build makes", "a session's fit.yaml part holds it"),
    "network": ("`network` (alone, or the model of a fit.yaml or session)",
                "network itself (read as the MechanismSpec, SurfaceModel, MixedModel or, "
                "marked `simple`, the Chemistry it is)",
                "network_to_yaml; config.to_yaml for a builder mechanism, a surface "
                "or mixed model, simple mode; config.mixed_to_yaml"),
}  # fmt: skip


@dataclass
class NetworkFile:
    """A network, the values of its variable keys, and the settings that travel with it.

    values: key → float (NaN = still to fill in) or None (empty: derived when a cycle fixes
    it). meta: model-level settings (META_KEYS). reaction_meta: label → per-reaction
    settings (REACTION_META_KEYS).
    """

    network: Network
    values: dict[str, float | None]
    meta: dict = field(default_factory=dict)
    reaction_meta: dict[str, dict] = field(default_factory=dict)


# ---------------------------------------------------------------------- translator
def translate(model) -> NetworkFile:
    """A legacy model as a NetworkFile: the network and values network.from_mechanism
    builds from it, with its non-structural settings as meta."""
    # notation.Scheme is not imported here: build it first (notation.build(...).model).
    if isinstance(model, SurfaceModel):
        return _translate_surface(model)
    if isinstance(model, MixedModel):
        return _translate_mixed(model)
    if isinstance(model, Chemistry):
        _check_selectors(model)
        nf = translate(from_chemistry(model))
        nf.meta["simple"] = _simple_block(model)
        return nf
    if not isinstance(model, MechanismSpec):
        raise TypeError(f"{type(model).__name__} is not a model echem-lab saves")
    problems = _structure_problems(model)
    if problems:
        raise ValueError(f"mechanism '{model.name}' cannot be translated: " + "; ".join(problems))
    net, values = from_mechanism(model)
    meta: dict = {"name": model.name}
    if model.notes:
        meta["notes"] = model.notes
    if model.Ru_ohm:
        meta["Ru_ohm"] = float(model.Ru_ohm)
    if model.reference is not None:
        meta["reference"] = model.reference
    if model.T_K != DEFAULT_T_K:
        meta["T_K"] = float(model.T_K)
    rmeta: dict[str, dict] = {}
    labels = {rx.label for rx in net.reactions}
    for i, t in enumerate(model.transfers, 1):
        extra = {k: getattr(t, k) for k in ("pKa_ox", "pKa_red") if getattr(t, k) is not None}
        if extra and f"ET{i}" in labels:
            rmeta[f"ET{i}"] = extra
    for i, c in enumerate(model.chemistry, 1):
        if c.fast and f"C{i}" in labels:
            rmeta[f"C{i}"] = {"fast": True}
    return NetworkFile(net, dict(values), meta, rmeta)


def _simple_unused(kinetics: str, mechanism: str) -> list[str]:
    """The simple-mode fields the network of this kinetics and mechanism does not hold."""
    return [f for f, unused in SIMPLE_UNUSED.items() if unused(kinetics, mechanism)]


def _simple_block(chem: Chemistry) -> dict:
    """The `simple` meta of a simple-mode model: its selectors, then the values the
    form holds that its network leaves unused (None stays None, numbers as floats)."""
    block = {"mechanism": chem.mechanism, "kinetics": chem.kinetics}
    for f in _simple_unused(chem.kinetics, chem.mechanism):
        v = getattr(chem, f)
        # a float as a plain float (numpy's float64 too); anything else as written: an int
        # (2**53 + 1 or 10**400 would round or overflow as a float, and the reader refuses
        # what it cannot hold exactly) or a legacy file's `lambda_eV: ""`, which the legacy
        # reader loads as a dormant value. read_network still translates such a file and
        # the writer keeps it legacy
        block[f] = float(v) if isinstance(v, float) else v
    return block


def _surface_part(lay: SurfaceModel, p: str = "") -> tuple[list, list, dict, Phase]:
    """A SurfaceModel's states, reactions, values and phase (module docstring), every
    label and key prefixed with p ("ads." in a mixed model)."""
    film = lay.tau_film_s is not None
    phase = "film" if film else "ads"
    sq = lay.square
    if sq is not None and len(lay.couples) != 1:
        raise ValueError("a square scheme takes one couple (Ox/Red)")
    names = list(SQUARE_NAMES) if sq is not None else [f"S{j}" for j in range(len(lay.couples) + 1)]
    values: dict = {}

    def key(name: str, value) -> str:
        """Record a value under its prefixed key and return the key."""
        values[p + name] = value
        return p + name

    def couple(label: str, ox: str, red: str, n, E0: tuple, ks: tuple, alpha: tuple, lam):
        """ox + n e⁻ = red: E0, ks and alpha are (key, value); lam the Marcus λ or None."""
        params = {"E0": key(*E0)}
        if lam is not None:  # Marcus: k_s and λ, no α
            params.update(k0=key(*ks), **{"lambda": key(f"{label}.lambda_eV", lam)})
            law = "marcus"
        else:
            law = "bv"
            if ks[1] != math.inf:  # +inf is the Nernstian couple: no rate parameters
                params.update(k0=key(*ks), alpha=key(*alpha))
        return Reaction(((ox, 1),), ((red, 1),), n, 0, law, tuple(params.items()), p + label)

    reactions = []
    for j, c in enumerate(lay.couples, 1):
        ox, red = ("Ox", "Red") if sq is not None else (names[j], names[j - 1])
        reactions.append(couple(f"ET{j}", ox, red, c.n, (f"ET{j}.E0", c.E0), (f"ET{j}.ks", c.ks_s),
                                (f"ET{j}.alpha", c.alpha), c.lambda_eV))  # fmt: skip
    if sq is not None:
        # E0' of HOx/HRed is not a parameter: null, fixed by the cycle (Laviron 1980, eq. 30)
        reactions.append(couple("ET2", "HOx", "HRed", 1, ("SQ.E0", None), ("SQ.ks", sq.ks_s),
                                ("SQ.alpha", sq.alpha), None))  # fmt: skip
        for label, base, acid, side in (("C1", "Ox", "HOx", "ox"), ("C2", "Red", "HRed", "red")):
            params = (("kf", key(f"SQ.kH_{side}", getattr(sq, f"kH_{side}"))),
                      ("pKa", key(f"SQ.pKa_{side}", getattr(sq, f"pKa_{side}"))))  # fmt: skip
            reactions.append(Reaction(((base, 1),), ((acid, 1),), 0, 1, "mass_action", params,
                                      p + label))  # fmt: skip
    params = {"Gamma": key("S.Gamma", lay.Gamma_mol_cm2)}
    if lay.has_interactions:  # Frumkin: the four coefficients together
        for par, attr in (("beta", "beta"), ("gamma", "gamma"), ("lambda", "lam"), ("mu", "mu")):
            params[par] = key(f"S.{par}", getattr(lay, attr))
    if lay.sigma_E0_V != 0.0:
        params["sigma_E0"] = key("S.sigma_E0", lay.sigma_E0_V)
    if film:
        params["tau"] = key("S.tau_film", lay.tau_film_s)
    if lay.tau_ratio != 1.0:
        params["tau_ratio"] = key("S.tau_ratio", lay.tau_ratio)
    species = [Species(n, phase) for n in names]
    return species, reactions, values, Phase(phase, tuple(params.items()))


def _surface_meta(lay: SurfaceModel) -> dict:
    """A SurfaceModel's settings that are not network structure, those it states only."""
    meta: dict = {}
    if lay.notes:
        meta["notes"] = lay.notes
    if lay.Ru_ohm:
        meta["Ru_ohm"] = lay.Ru_ohm
    if lay.reference is not None:
        meta["reference"] = lay.reference
    if lay.T_K != DEFAULT_T_K:
        meta["T_K"] = lay.T_K
    return meta


def _translate_surface(lay: SurfaceModel) -> NetworkFile:
    """A layer or film (SurfaceModel) as its network (module docstring)."""
    species, reactions, values, phase = _surface_part(lay)
    pH = None if lay.square is None else lay.square.pH
    net = Network(tuple(species), tuple(reactions), pH, 0.0, (phase,))
    return NetworkFile(net, values, _surface_meta(lay), {})


def _prefixed(nf: NetworkFile, p: str) -> tuple[list, dict, dict]:
    """A NetworkFile's reactions, values and per-reaction settings, labels and keys prefixed."""
    reactions = [replace(rx, label=p + rx.label,
                         params=tuple((par, p + k) for par, k in rx.params))
                 for rx in nf.network.reactions]  # fmt: skip
    values = {p + k: v for k, v in nf.values.items()}
    return reactions, values, {p + k: dict(v) for k, v in nf.reaction_meta.items()}


def _exchange_reaction(j: int, x, states: list[str], values: dict, rmeta: dict) -> Reaction:
    """Exchange or Dissolution j (1-based) as reaction Xj, its values and settings recorded."""
    label = f"X{j}"
    if isinstance(x.state, bool) or not isinstance(x.state, int) or not 0 <= x.state < len(states):
        raise ValueError(f"{label}: state must be 0..{len(states) - 1}, not {x.state!r}")
    state = states[x.state]
    if isinstance(x, Exchange):
        # uptake is the forward direction: dissolved species = surface state
        values.update({f"{label}.k_ads": x.k_ads_M_s, f"{label}.k_des": x.k_des_s})
        params = (("k_ads", f"{label}.k_ads"), ("k_des", f"{label}.k_des"))
        return Reaction(((x.species, 1),), ((state, 1),), 0, 0, "langmuir", params, label)
    if x.kind == "ksp":
        own = {"Ksp": ("Ksp", x.Ksp), "counter": ("counter_mM", x.counter_mM)}
    elif x.kind == "solubility":
        own = {"S0": ("S0", x.S0_mM)}
    else:
        raise ValueError(f"{label}: dissolution kind {x.kind!r} has no network law")
    # YAML writes plain Python only (a numpy ν passes validate, not safe_dump): numpy stays
    # in the legacy file, whose writer converts it
    if type(x.nu) is not int or type(x.reprecipitate) is not bool:
        raise ValueError(f"{label}: nu and reprecipitate must be a plain int and bool")
    params = [("k_dis", f"{label}.k_dis")]
    values[f"{label}.k_dis"] = x.k_dis_cm_s
    for par, (name, value) in own.items():
        params.append((par, f"{label}.{name}"))
        values[f"{label}.{name}"] = value
    extra = {}
    if x.nu != 1:
        extra["nu"] = x.nu
    if x.reprecipitate:
        extra["reprecipitate"] = True
    if extra:
        rmeta[label] = extra
    return Reaction(((state, 1),), ((x.species, 1),), 0, 0, "dissolution", tuple(params), label)


def _translate_mixed(model: MixedModel) -> NetworkFile:
    """A mixed model as one network: the solution's (`sol.`), the surface's (`ads.`) and
    the exchanges X1…; what one network cannot hold exactly is a ValueError (the writer then
    keeps the legacy file)."""
    sol, lay = model.solution, model.surface
    if sol.Ru_ohm or lay.Ru_ohm:
        raise ValueError("a mixed model's R_u is the cell's (MixedModel.Ru_ohm), not a side's")
    if lay.notes or model.notes:
        raise ValueError("notes of a mixed model or of its surface side have no network key")
    if lay.reference != sol.reference:
        raise ValueError("the two sides of a mixed model declare different references")
    snf = translate(sol)
    if lay.square is not None and snf.network.pH is not None:
        raise ValueError("a mixed model with a square holds one pH: the surface's")
    reactions, values, rmeta = _prefixed(snf, "sol.")
    species, s_rx, s_values, phase = _surface_part(lay, "ads.")
    states = [s.name for s in species]
    if set(states) & set(snf.network.names):
        raise ValueError(f"a dissolved species is named as a surface state ({states})")
    reactions += s_rx
    values.update(s_values)
    reactions += [_exchange_reaction(j, x, states, values, rmeta)
                  for j, x in enumerate(model.exchanges, 1)]  # fmt: skip
    if model.Gamma_max_mol_cm2 is not None:
        values["S.Gamma_max"] = model.Gamma_max_mol_cm2
        phase = Phase(phase.name, (*phase.params, ("Gamma_max", "S.Gamma_max")))
    pH = snf.network.pH if lay.square is None else lay.square.pH
    net = Network((*snf.network.species, *species), tuple(reactions), pH,
                  snf.network.pH_ref, (phase,), T_K=float(lay.T_K))  # fmt: skip
    meta = {k: snf.meta[k] for k in ("name", "notes", "reference") if k in snf.meta}
    if model.Ru_ohm:
        meta["Ru_ohm"] = model.Ru_ohm
    if lay.T_K != DEFAULT_T_K:
        meta["T_K"] = lay.T_K
    return NetworkFile(net, values, meta, rmeta)


def _whole(n) -> bool:
    """True for an electron count ≥ 1 that is a whole number (2.0 from YAML counts)."""
    return (
        not isinstance(n, bool)
        and isinstance(n, (int, float))
        and math.isfinite(n)
        and n >= 1
        and n == int(n)
    )


def _check_selectors(chem: Chemistry) -> None:
    """Refuse a simple-mode selector from_chemistry would read as its default (an unknown
    mechanism became E, an unknown kinetics Nernstian). Values are not checked: drafts
    translate."""
    for name, allowed in (("mechanism", get_args(Mechanism)), ("kinetics", get_args(Kinetics))):
        if getattr(chem, name) not in allowed:
            raise ValueError(
                f"chemistry: {name} must be one of {', '.join(allowed)}, not "
                f"{getattr(chem, name)!r}"
            )
    if not _whole(chem.n):
        raise ValueError(f"chemistry: n must be a whole number ≥ 1, not {chem.n!r}")


def _structure_problems(spec: MechanismSpec) -> list[str]:
    """Structural faults from_mechanism would drop or misread (a step left out, a gate's
    unknown active form read as base), worded as MechanismSpec.problems words them. Draft
    values (NaN, an empty pKa or kb) are not structure: they translate."""
    names = [s.name for s in spec.species]
    known = set(names)
    out = []
    if len(known) != len(names):
        out.append("species names must be unique")
    for i, t in enumerate(spec.transfers, 1):
        out += [f"ET{i}: unknown species '{r}'" for r in (t.ox, t.red) if r not in known]
        if t.ox == t.red:
            out.append(f"ET{i}: ox and red must differ")
        if not _whole(t.n):
            out.append(f"ET{i}: n must be a whole number ≥ 1")
        p = t.protons  # from_mechanism takes int(): 1.5 became 1, −1 an unreadable file
        if isinstance(p, bool) or not isinstance(p, (int, float)) or p < 0 or p != int(p):
            out.append(f"ET{i}: protons must be a whole number ≥ 0, not {p!r}")
        if t.lambda_eV is not None and t.k0_cm_s is None:  # a marcus law with no k0
            out.append(f"ET{i}: Marcus kinetics needs a finite k0 (not reversible)")
    for i, c in enumerate(spec.chemistry, 1):
        if c.kind not in CHEMICAL_KINDS:
            out.append(f"C{i}: unknown kind '{c.kind}', use {sorted(CHEMICAL_KINDS)}")
            continue
        n_r, n_p, _ = CHEMICAL_KINDS[c.kind]
        if len(c.reactants) != n_r or len(c.products) not in n_p:
            out.append(
                f"C{i} ({c.kind}): needs {n_r} reactant(s) and {' or '.join(map(str, n_p))} "
                f"product(s), got {len(c.reactants)} and {len(c.products)}"
            )
        out += [f"C{i}: unknown species '{r}'" for r in (*c.reactants, *c.products)
                if r not in known]  # fmt: skip
        if c.kind == "protonation" and c.reactants == c.products:
            out.append(f"C{i}: base and acid must differ")
        if c.pKa is not None and c.kind != "protonation" and c.active_form not in ("base", "acid"):
            out.append(f"C{i}: active_form must be 'base' or 'acid', not {c.active_form!r}")
    return out


# ---------------------------------------------------------------------- writer
def _number(x):
    """A value as YAML writes it: None stays None, every number a plain float."""
    return None if x is None else float(x)


def network_body(nf: NetworkFile) -> dict:
    """The `network` mapping of a network file (always the IUPAC convention)."""
    net = nf.network
    body: dict = {"rate_convention": "IUPAC"}
    for k in META_KEYS:
        if k in nf.meta:
            body[k] = nf.meta[k]
    body["pH"] = _number(net.pH)
    body["pH_ref"] = float(net.pH_ref)
    body["species"] = [_species_entry(s) for s in net.species]
    if net.phases:  # a surface, film or mixed model; solution files as before
        body["phases"] = {ph.name: dict(ph.params) for ph in net.phases}
    reactions = []
    for rx in net.reactions:
        entry = {
            "label": rx.label,
            "lhs": {n: int(nu) for n, nu in rx.lhs},
            "rhs": {n: int(nu) for n, nu in rx.rhs},
            "electrons": int(rx.electrons),
            "protons": int(rx.protons),
            "law": rx.law,
            "params": dict(rx.params),
        }
        if rx.gate is not None:
            entry["gate"] = rx.gate
        entry.update(nf.reaction_meta.get(rx.label, {}))
        reactions.append(entry)
    body["reactions"] = reactions
    body["values"] = {k: _number(v) for k, v in nf.values.items()}
    return body


SURFACE_HEADER = (
    "# echem-lab reaction network of a surface or mixed model (echem-lab 2.0 saved format).\n"
    "# Load it in the app's mixed-model form or Session → Load. Rates: IUPAC rate of\n"
    "# reaction, dc/dt = N·r. Units: D cm²/s, amount mM (sol), E0 V, k0 cm/s (sol) or s⁻¹\n"
    "# (ads, film), k M^(1−order) s⁻¹, Gamma mol/cm², tau s, sigma_E0 V, k_ads M⁻¹ s⁻¹,\n"
    "# k_des s⁻¹, k_dis cm/s, S0 and counter mM, Ksp M^(1+nu), lambda eV, Ru Ω.\n"
    "# null = empty (derived from its cycle).\n"
)


SIMPLE_HEADER = (
    "# echem-lab reaction network of the app's simple E/EC/EC′ form (echem-lab 2.0 saved\n"
    "# format). It loads with its fit.yaml or session (Session → Load) back into that form.\n"
    "# Units: D cm²/s, amount mM, E0 V, k0 cm/s, k s⁻¹, lambda eV, Ru Ω. `simple` holds\n"
    "# the form's mechanism and kinetics and the values it keeps but does not use.\n"
)


def _species_entry(s: Species) -> dict:
    """One species as the file holds it. A surface state has no D and its amount is the
    phase's Γ_T: name and phase only, unless a D or a share was given (kept, so a file the
    reader refuses for them is not made loadable by saving it again)."""
    if s.phase == "sol":
        return {"name": s.name, "phase": s.phase, "D_cm2_s": float(s.D_cm2_s),
                "amount": float(s.amount)}  # fmt: skip
    entry = {"name": s.name, "phase": s.phase}
    if not math.isnan(s.D_cm2_s):
        entry["D_cm2_s"] = float(s.D_cm2_s)
    if not _same(s.amount, 0.0):
        entry["amount"] = float(s.amount)
    return entry


def network_to_yaml(nf: NetworkFile) -> str:
    """A network file: `schema: 2` and the `network` mapping, with a header on units (a
    surface or mixed model's own)."""
    header = (
        "# echem-lab reaction network (echem-lab 2.0 saved format). Load it in the app's\n"
        "# mechanism builder or Session → Load. Rates: IUPAC rate of reaction, dc/dt = N·r.\n"
        "# Units: D cm²/s, amount mM (sol), E0 V (at pH_ref), k0 cm/s, k M^(1−order) s⁻¹,\n"
        "# lambda eV. .nan = still to fill in; null = empty (derived from its cycle).\n"
    )
    if nf.network.phases:
        header = SURFACE_HEADER
    elif "simple" in nf.meta:
        header = SIMPLE_HEADER
    return header + yaml.safe_dump(
        {"schema": config.SCHEMA_VERSION, "network": network_body(nf)},
        sort_keys=False,
        allow_unicode=True,
        default_flow_style=None,  # a species, a side, a params map: one line each
    )


# ---------------------------------------------------------------------- reader
def _mapping(x, what: str, empty: bool = False) -> dict:
    """x if it is a mapping, else a ValueError naming what was expected. With empty, null is
    an empty mapping; `x or {}` also let 0, false or [] through as one."""
    if empty and x is None:
        return {}
    if not isinstance(x, dict):
        raise ValueError(f"network file: {what} must be a mapping")
    return x


def _sequence(x, what: str) -> list:
    """x (null: empty) if it is a list, else a ValueError naming the key: `species: 1`
    was a TypeError, a mapping or a string iterated over its keys or letters."""
    if x is None:
        return []
    if not isinstance(x, list):
        raise ValueError(f"network file: {what} must be a list, not {x!r}")
    return x


def _required(x, key: str) -> float:
    """A required number (pH_ref): `_value` without its null, which would be a TypeError."""
    if x is None:
        raise ValueError(f"network file: {key} must be a number, not null")
    return _value(x, key)


def _load(text: str) -> object:
    """config.load_yaml: parse errors as the readers' ValueError."""
    return config.load_yaml(text)


def _count(x, what: str) -> int:
    """A whole number ≥ 0 from YAML (a stoichiometry, an electron or proton count)."""
    if isinstance(x, bool) or not isinstance(x, int) or x < 0:
        raise ValueError(f"network file: {what} must be a whole number ≥ 0, not {x!r}")
    return x


def _value(x, key: str) -> float | None:
    """A variable's value: null (empty) or a number (.nan = to fill in)."""
    if x is None:
        return None
    if isinstance(x, bool) or not isinstance(x, (int, float)):
        raise ValueError(f"network file: value of {key} must be a number or null, not {x!r}")
    try:
        return float(x)
    except OverflowError:  # an integer past a float's range
        raise ValueError(f"network file: value of {key} is too large for a number") from None


def _side(x, what: str, names: set[str]) -> tuple[tuple[str, int], ...]:
    """One side of a reaction, {species: stoichiometry}, species checked."""
    out = []
    for name, nu in _mapping(x, what, empty=True).items():
        if name not in names:
            raise ValueError(f"network file: {what} names unknown species {name!r}")
        nu = _count(nu, f"{what} {name}")
        if nu == 0:
            raise ValueError(f"network file: {what} {name} has stoichiometry 0")
        out.append((str(name), nu))
    return tuple(out)


def _species(entry) -> Species:
    """One species entry."""
    e = _mapping(entry, "a species")
    unknown = set(e) - {"name", "phase", "D_cm2_s", "amount"}
    if unknown or "name" not in e:
        raise ValueError(f"network file: species keys are name, phase, D_cm2_s, amount: {e}")
    # YAML reads NO, ON, Y or 1 as a bool or a number: str() would make a species False
    if not isinstance(e["name"], str) or not e["name"]:
        raise ValueError(
            f"network file: species name {e['name']!r} must be text: YAML reads a bare NO, "
            "ON, yes or number as something else, so put the name in quotes"
        )
    phase = e.get("phase", "sol")
    if phase not in PHASES:
        raise ValueError(f"network file: species {e['name']} phase {phase!r} not in {PHASES}")
    D = _value(e.get("D_cm2_s", math.nan), f"D of {e['name']}")
    amount = _value(e.get("amount", 0.0), f"amount of {e['name']}")
    # An explicit None check: `amount or 0.0` would turn a written -0.0 into 0.0
    amount = 0.0 if amount is None else amount
    return Species(str(e["name"]), phase, math.nan if D is None else D, amount)


def _convert_loss(reactions: list[Reaction], values: dict) -> None:
    """k given by the loss of the first reactant (first product for k_b) → IUPAC, in place."""
    done: dict[str, int] = {}
    for rx in reactions:
        if rx.law != "mass_action":
            continue
        for par, side in (("kf", rx.lhs), ("kb", rx.rhs)):
            key = rx.keys.get(par)
            if key is None or not side:
                continue
            nu = side[0][1]
            if done.setdefault(key, nu) != nu:
                raise ValueError(
                    f"network file: {key} is shared by reactions whose first species have "
                    "different stoichiometry: give it per reaction or in the IUPAC convention"
                )
    for key, nu in done.items():
        if values.get(key) is not None:
            try:
                values[key] = values[key] / nu
            except OverflowError:  # a stoichiometry past a float's range
                raise ValueError(
                    f"network file: the stoichiometry under {key} is too large for a number"
                ) from None


def _check_params(label: str, law: str, params: dict, gate: str | None) -> None:
    """The law parameters of one reaction against LAW_PARAMS: misspellings named, required
    ones present, kb/pKa/K exclusive, gate_pKa with a gate, bv's k0 with its alpha."""
    required, optional = LAW_PARAMS[law]
    allowed = (*required, *optional)
    for p in params:
        if p not in allowed:
            close = get_close_matches(p, allowed, n=1, cutoff=0.5)
            hint = f" (did you mean {close[0]!r}?)" if close else ""
            raise ValueError(
                f"network file: reaction {label} ({law}) has unknown parameter {p!r}{hint}; "
                f"{law} takes {', '.join(allowed)}"
            )
    missing = [p for p in required if p not in params]
    if missing:
        raise ValueError(f"network file: reaction {label} ({law}) needs {', '.join(missing)}")
    if sum(p in params for p in EQUILIBRIUM_PARAMS) > 1:
        raise ValueError(
            f"network file: reaction {label} gives at most one of kb, pKa, K (each fixes k_b)"
        )
    if law == "mass_action" and (gate is None) != ("gate_pKa" not in params):
        raise ValueError(
            f"network file: reaction {label}: gate_pKa and a gate (base or acid) go together"
            if gate is None
            else f"network file: reaction {label}: gate {gate} needs gate_pKa"
        )
    if law == "bv" and ("k0" in params) != ("alpha" in params):
        raise ValueError(
            f"network file: reaction {label} (bv) takes k0 and alpha together "
            "(Butler–Volmer) or neither (Nernstian)"
        )
    if law == "dissolution" and ("S0" in params) == ("Ksp" in params or "counter" in params):
        raise ValueError(
            f"network file: reaction {label} (dissolution) takes S0 (a solubility) or Ksp "
            "with counter (a salt), not both or neither"
        )
    if law == "dissolution" and ("Ksp" in params) != ("counter" in params):
        raise ValueError(f"network file: reaction {label} (dissolution) takes Ksp with counter")


def _phases(raw, values: dict, species: tuple) -> tuple[Phase, ...]:
    """The `phases` mapping: one entry per surface phase its species use, each
    parameter one of PHASE_PARAMS (misspellings named) with a value."""
    out = []
    for name, params in _mapping(raw, "phases", empty=True).items():
        if name not in PHASE_PARAMS:
            raise ValueError(f"network file: phase {name!r} not in {list(PHASE_PARAMS)}")
        params = {str(k): str(v) for k, v in _mapping(params, f"phase {name}", empty=True).items()}
        required, optional = PHASE_PARAMS[name]
        allowed = (*required, *optional)
        for par in params:
            if par not in allowed:
                close = get_close_matches(par, allowed, n=1, cutoff=0.5)
                hint = f" (did you mean {close[0]!r}?)" if close else ""
                raise ValueError(f"network file: phase {name} has unknown parameter {par!r}"
                                 f"{hint}; it takes {', '.join(allowed)}")  # fmt: skip
        missing = [par for par in required if par not in params]
        if missing:
            raise ValueError(f"network file: phase {name} needs {', '.join(missing)}")
        absent = sorted(k for k in params.values() if k not in values)
        if absent:
            raise ValueError(f"network file: phase {name} needs values for {absent}")
        out.append(Phase(name, tuple(params.items())))
    used = {s.phase for s in species} - {"sol"}
    given = {ph.name for ph in out}
    if used != given:
        raise ValueError(
            f"network file: species in phases {sorted(used)} need exactly those `phases` "
            f"entries (Γ_T and the phase's laws), not {sorted(given)}"
        )
    return tuple(out)


def network_from_body(body) -> NetworkFile:
    """NetworkFile from a network file's `network` mapping, checked; IUPAC on return."""
    b = dict(_mapping(body, "network"))
    convention = b.pop("rate_convention", None)
    if convention not in RATE_CONVENTIONS:
        raise ValueError(
            f"network file: rate_convention must be one of {RATE_CONVENTIONS}, not "
            f"{convention!r} (the file must declare how its k are defined)"
        )
    meta = {k: b.pop(k) for k in META_KEYS if k in b}
    pH = b.pop("pH", None)
    pH_ref = b.pop("pH_ref", 0.0)
    species = tuple(_species(e) for e in _sequence(b.pop("species", None), "species"))
    names = {s.name for s in species}
    if len(names) != len(species):
        raise ValueError("network file: species names must be unique")
    raw_values = _mapping(b.pop("values", None), "values", empty=True)
    values = {str(k): _value(v, str(k)) for k, v in raw_values.items()}
    phases = _phases(b.pop("phases", None), values, species)
    reactions, rmeta, labels = [], {}, set()
    for entry in _sequence(b.pop("reactions", None), "reactions"):
        e = dict(_mapping(entry, "a reaction"))
        unknown = set(e) - set(REACTION_KEYS) - set(REACTION_META_KEYS)
        if unknown:
            raise ValueError(f"network file: unknown reaction keys {sorted(unknown, key=str)}")
        # Labels key the per-reaction meta: one shared label gave two reactions one entry
        label = e.get("label")
        if label is None or str(label) == "":
            raise ValueError("network file: every reaction needs a label")
        label = str(label)
        if label in labels:
            raise ValueError(f"network file: reaction label {label} is used twice")
        labels.add(label)
        law = e.get("law", "mass_action")
        if law not in (*LAWS, *BOUNDARY_LAWS):
            raise ValueError(f"network file: reaction {label} law {law!r} not in "
                             f"{(*LAWS, *BOUNDARY_LAWS)}")  # fmt: skip
        raw_params = _mapping(e.get("params"), "params", empty=True)
        params = {str(p): str(k) for p, k in raw_params.items()}
        missing = sorted(k for k in params.values() if k not in values)
        if missing:
            raise ValueError(f"network file: reaction {label} needs values for {missing}")
        gate = e.get("gate")
        if gate not in (None, "base", "acid"):
            raise ValueError(f"network file: reaction {label} gate must be base or acid")
        _check_params(label, law, params, gate)
        rx = Reaction(
            _side(e.get("lhs"), f"reaction {label} lhs", names),
            _side(e.get("rhs"), f"reaction {label} rhs", names),
            _count(e.get("electrons", 0), f"reaction {label} electrons"),
            _count(e.get("protons", 0), f"reaction {label} protons"),
            law,
            tuple(params.items()),
            label,
            gate,
        )
        reactions.append(rx)
        extra = {k: e[k] for k in REACTION_META_KEYS if k in e}
        if extra:
            rmeta[label] = extra
    if b:
        raise ValueError(f"network file: unknown keys {sorted(b, key=str)}")
    if convention == "loss":
        _convert_loss(reactions, values)
    pH, pH_ref = _value(pH, "pH"), _required(pH_ref, "pH_ref")
    net = Network(species, tuple(reactions), pH, pH_ref, phases,
                  T_K=float(meta.get("T_K", DEFAULT_T_K)))  # fmt: skip
    return NetworkFile(net, values, meta, rmeta)


# ---------------------------------------------------------------------- the model view
# A network file is loaded into the model the simulators, fit.py and the app take:
# a solution network back to the MechanismSpec it is. Only a network that is one is
# read this way; anything else is refused by name (surface and film species, a K or a
# proton count a MechanismSpec has no field for, a key shared by two reactions).
def _one_key(net: Network) -> str | None:
    """A variable key two reactions share (a MechanismSpec holds one value per step), or
    None."""
    owner: dict[str, str] = {}
    for rx in net.reactions:
        for key in set(rx.keys.values()):
            if owner.setdefault(key, rx.label) != rx.label:
                return key
    return None


def _expand(side) -> tuple[str, ...]:
    """A side {species: ν} as the list of names a ChemicalStep holds (2 B → B, B)."""
    return tuple(name for name, nu in side for _ in range(nu))


def _transfer(rx: Reaction, values: dict, rmeta: dict) -> ElectronTransfer:
    """An electrode reaction as an ElectronTransfer (ox + n e⁻ (+ m H⁺) ⇌ red)."""
    if rx.law not in ("bv", "marcus") or len(rx.lhs) != 1 or len(rx.rhs) != 1:
        raise ValueError(
            f"network: reaction {rx.label} moves electrons but is not one species ⇌ one "
            "species under bv or marcus: no electron transfer of a mechanism holds it"
        )
    (ox, nu_o), (red, nu_r) = rx.lhs[0], rx.rhs[0]
    if nu_o != 1 or nu_r != 1:
        raise ValueError(f"network: reaction {rx.label}: an electron transfer is 1 ox ⇌ 1 red")
    keys = rx.keys
    k0 = values[keys["k0"]] if "k0" in keys else None
    kw: dict = {}
    if rx.law == "marcus":
        kw["lambda_eV"] = values[keys["lambda"]]
    elif "alpha" in keys:
        kw["alpha"] = values[keys["alpha"]]
    meta = rmeta.get(rx.label, {})
    for k in ("pKa_ox", "pKa_red"):
        if k in meta:
            kw[k] = meta[k]
    return ElectronTransfer(ox, red, values[keys["E0"]], rx.electrons, k0,
                            protons=rx.protons, **kw)  # fmt: skip


def _step(rx: Reaction, values: dict, rmeta: dict) -> ChemicalStep:
    """A volume reaction as the ChemicalStep network.from_mechanism makes it from."""
    keys = rx.keys
    if rx.law != "mass_action" or "K" in keys:
        raise ValueError(
            f"network: reaction {rx.label} ({rx.law}{', K' if 'K' in keys else ''}) has no "
            "chemical-step form in a mechanism"
        )
    order = sum(nu for _, nu in rx.lhs)
    products = _expand(rx.rhs)
    kw: dict = {"k": values[keys["kf"]]}
    if "kb" in keys:
        kw["kb"] = values[keys["kb"]]
    if rx.protons:
        if rx.protons != 1 or "pKa" not in keys or order != 1 or len(products) != 1:
            raise ValueError(
                f"network: reaction {rx.label} takes {rx.protons} H⁺: only base + H⁺ ⇌ acid "
                "with a pKa is a mechanism's protonation step"
            )
        kind = "protonation"
        kw["pKa"] = values[keys["pKa"]]
    elif "pKa" in keys:
        raise ValueError(f"network: reaction {rx.label} has a pKa but takes no H⁺")
    elif order == 1:
        kind = "reversible" if "kb" in keys else "first_order"
    elif order == 2 and len(rx.lhs) == 1:
        # 2 A → ...: a dimerization (to 0 or 1 product) or a disproportionation (to two)
        kind = "disproportionation" if len(products) == 2 else "dimerization"
    elif order == 2:
        kind = "second_order"
    else:
        raise ValueError(f"network: reaction {rx.label} is of order {order}: a mechanism "
                         "holds first- and second-order steps only")  # fmt: skip
    reactants = _expand(rx.lhs)
    if kind in ("dimerization", "disproportionation"):
        reactants = reactants[:1]  # the step names its one reactant once
    if rx.gate is not None:
        kw["pKa"] = values[keys["gate_pKa"]]
        kw["active_form"] = rx.gate
    if rmeta.get(rx.label, {}).get("fast"):
        kw["fast"] = True
    return ChemicalStep(kind, reactants, products, **kw)


def to_mechanism(nf: NetworkFile) -> MechanismSpec:
    """The MechanismSpec a solution network is; see _to_mechanism. A simple-mode
    network gives the MechanismSpec its Chemistry runs as (from_chemistry), as
    engine.resolve converts a Chemistry. A malformed NetworkFile given in Python (a missing
    value, a non-numeric R_u) is a ValueError too, so every reader reports it as it reports
    a bad file."""
    try:
        if "simple" in nf.meta:
            return from_chemistry(to_chemistry(nf))
        return _to_mechanism(nf)
    except (KeyError, TypeError, AttributeError, OverflowError) as exc:
        raise ValueError(f"network: cannot be read as a mechanism ({exc!r})") from None


def _to_mechanism(nf: NetworkFile) -> MechanismSpec:
    """The MechanismSpec a solution network is: the model every reader takes.

    Electrode reactions become transfers and volume reactions chemical steps, each in file
    order, so a network written from a mechanism (network.from_mechanism, labels ET1…,
    C1…) reads back to that mechanism, and its fit keys (ET1.E0, C1.k…) are the
    mechanism's. A network that is not a mechanism is refused, naming why.
    """
    net = nf.network
    surface = [s.name for s in net.species if s.phase != "sol"]
    if surface or net.phases:
        raise ValueError(
            f"network: species {', '.join(surface) or '(none)'} are not dissolved, or it has "
            "surface phases: it is a surface or mixed model, not a solution mechanism"
        )
    shared = _one_key(net)
    if shared is not None:
        raise ValueError(f"network: key {shared} is shared by two reactions; a mechanism "
                         "holds one value per step")  # fmt: skip
    values = nf.values
    transfers, steps = [], []
    for r, rx in enumerate(net.reactions):
        if rx.electrons:
            transfers.append(_transfer(rx, values, nf.reaction_meta))
        elif not net.is_volume(r):
            raise ValueError(f"network: reaction {rx.label} has no electron and is not in "
                             "solution")  # fmt: skip
        else:
            steps.append(_step(rx, values, nf.reaction_meta))
    meta = nf.meta
    spec = MechanismSpec(
        name=str(meta.get("name", "network")),
        species=tuple(SpeciesSpec(s.name, s.D_cm2_s, s.amount) for s in net.species),
        transfers=tuple(transfers),
        chemistry=tuple(steps),
        pH=net.pH,
        pH_ref=net.pH_ref,
        notes=str(meta.get("notes", "")),
        # as written, like the legacy reader: R_u is checked where it is used (the builder
        # names a null or overflowing R_u; float() here crashed or hid it)
        Ru_ohm=meta.get("Ru_ohm", 0.0),
        reference=meta.get("reference"),
        T_K=meta.get("T_K", DEFAULT_T_K),
    )
    # a step of a kind with the wrong number of products (2 A → nothing is a dimerization,
    # A → B + C is no step of a mechanism): refused, never loaded as a broken draft
    problems = _structure_problems(spec)
    if problems:
        raise ValueError("network: no mechanism holds it: " + "; ".join(problems))
    _check_inverse(nf, spec)
    return spec


def _set_meta(rmeta: dict) -> dict:
    """Per-reaction settings that say something (fast: false and a null pKa say nothing)."""
    out = {}
    for label, entry in rmeta.items():
        kept = {k: v for k, v in entry.items() if v is not None and v is not False}
        if kept:
            out[label] = kept
    return out


def _sorted_params(net: Network) -> Network:
    """The network with each reaction's and phase's params in key order (and its phases by
    name), to compare two networks: a mapping's order in the file is not structure."""
    rx = tuple(replace(r, params=tuple(sorted(r.params))) for r in net.reactions)
    phases = tuple(sorted((replace(ph, params=tuple(sorted(ph.params))) for ph in net.phases),
                          key=lambda ph: ph.name))  # fmt: skip
    return replace(net, reactions=rx, phases=phases)


def _check_inverse(nf: NetworkFile, spec: MechanismSpec) -> None:
    """Refuse a network unless it is exactly the network of the mechanism read from it.

    Without this a network loaded into a mechanism with other physics or
    other fit keys (a gated protonation lost its gate, `k0: null` made a transfer
    Nernstian, a parameter named `potential` became ET1.E0, two parameters sharing one key
    became two). With it, to_mechanism is the inverse of translate: the network, its values
    and its per-reaction settings are what translate(spec) writes, so labels and keys are
    the mechanism's own (ET1…, C1…, ET1.E0…), transfers come before chemical steps, and a
    value is null only where a mechanism holds None (a protonation's pKa, derived by its
    cycle)."""
    back = translate(replace(spec, Ru_ohm=0.0))  # R_u is a setting, not network structure
    # a reaction's params are a mapping: their order in the file is not structure
    net, mine = _sorted_params(nf.network), _sorted_params(back.network)
    why = None
    if [rx.label for rx in net.reactions] != [rx.label for rx in mine.reactions]:
        why = (f"reaction labels {[rx.label for rx in net.reactions]} are not the "
               f"mechanism's {[rx.label for rx in mine.reactions]}")  # fmt: skip
    elif not _same(net, mine):
        bad = next((a.label for a, b in zip(net.reactions, mine.reactions) if not _same(a, b)),
                   "species")  # fmt: skip
        why = f"{bad} is not as a mechanism writes it (its parameters, keys or law)"
    elif not _same(nf.values, back.values):
        keys = sorted(k for k in set(nf.values) | set(back.values)
                      if not _same(nf.values.get(k, "?"), back.values.get(k, "?")))  # fmt: skip
        why = f"values {keys} are not a mechanism's (a null a mechanism cannot hold, or unused)"
    elif _set_meta(nf.reaction_meta) != _set_meta(back.reaction_meta):
        why = "per-reaction settings (fast, pKa_ox, pKa_red) on a reaction that cannot hold them"
    if why is not None:
        raise ValueError(f"network: not the network of a mechanism: {why}")


# ---------------------------------------------------------------- surface and mixed
def _couple_of(rx: Reaction, values: dict) -> SurfaceCouple:
    """A surface couple from its reaction (ox + n e⁻ = red, bv or marcus)."""
    if not rx.electrons or rx.law not in ("bv", "marcus"):
        raise ValueError(f"network: reaction {rx.label} is not a couple of a surface model "
                         "(an electron transfer under bv or marcus)")  # fmt: skip
    keys = rx.keys
    kw: dict = {}
    if "k0" in keys:
        kw["ks_s"] = values[keys["k0"]]
    if "alpha" in keys:
        kw["alpha"] = values[keys["alpha"]]
    if rx.law == "marcus":
        kw["lambda_eV"] = values[keys["lambda"]]
    return SurfaceCouple(E0=values[keys["E0"]], n=rx.electrons, **kw)


# phase parameter → SurfaceModel field (Γ_max is the mixed model's)
_PHASE_FIELDS = {"Gamma": "Gamma_mol_cm2", "beta": "beta", "gamma": "gamma", "lambda": "lam",
                 "mu": "mu", "sigma_E0": "sigma_E0_V", "tau": "tau_film_s",
                 "tau_ratio": "tau_ratio"}  # fmt: skip


def _surface_from(nf: NetworkFile) -> SurfaceModel:
    """The SurfaceModel a surface network describes (not checked: see to_surface)."""
    net, values, meta = nf.network, nf.values, nf.meta
    kinds = {s.phase for s in net.species}
    if len(kinds) != 1 or kinds & {"sol"} or len(net.phases) != 1:
        raise ValueError("network: a surface model's states are of one phase, ads or film, "
                         "with that phase's laws")  # fmt: skip
    phase = net.phases[0].keys
    kw = {_PHASE_FIELDS[par]: values[key] for par, key in phase.items() if par in _PHASE_FIELDS}
    transfers = [rx for rx in net.reactions if rx.electrons]
    protonations = [rx for rx in net.reactions if not rx.electrons]
    square = None
    if protonations:
        # the 1e⁻/1H⁺ square: ET1 Ox/Red, ET2 HOx/HRed, C1 of Ox, C2 of Red (translate)
        if len(transfers) != 2 or len(protonations) != 2 or net.pH is None:
            raise ValueError("network: a surface network with protonations is the 1e⁻/1H⁺ "
                             "square: two couples, two protonations and a pH")  # fmt: skip
        h, (c1, c2) = _couple_of(transfers[1], values), protonations
        if any(c.law != "mass_action" or set(c.keys) != {"kf", "pKa"} for c in protonations):
            raise ValueError("network: a square's protonations are mass_action with kf and pKa")
        square = SurfaceSquare(
            pH=net.pH,
            pKa_ox=values[c1.keys["pKa"]],
            pKa_red=values[c2.keys["pKa"]],
            ks_s=h.ks_s,
            alpha=h.alpha,
            kH_ox=values[c1.keys["kf"]],
            kH_red=values[c2.keys["kf"]],
        )
        transfers = transfers[:1]
    return SurfaceModel(
        couples=tuple(_couple_of(rx, values) for rx in transfers),
        square=square,
        notes=meta.get("notes", {}),
        Ru_ohm=meta.get("Ru_ohm", 0.0),
        reference=meta.get("reference"),
        T_K=meta.get("T_K", DEFAULT_T_K),
        **kw,
    )


def _said(meta: dict) -> dict:
    """Model-level settings that say something: R_u 0, no notes, no reference and 25 °C are
    what a file without them reads as."""
    out = {}
    for k, v in meta.items():
        # only R_u and T_K have a default to drop: a written reference '?' is a setting
        # (a "?" sentinel must not vanish from the comparison)
        if v is None or (k == "notes" and not v):
            continue
        if k in ("Ru_ohm", "T_K") and _same(v, {"Ru_ohm": 0.0, "T_K": DEFAULT_T_K}[k]):
            continue
        out[k] = v
    return out


def _check_exact(nf: NetworkFile, model, what: str) -> None:
    """Refuse a network unless it is exactly the network of the model read from it
    (as _check_inverse does for a mechanism): states, reactions, labels, keys, phase laws,
    values and settings are what translate(model) writes, mappings in any order."""
    back = translate(model)
    net, mine = _sorted_params(nf.network), _sorted_params(back.network)
    why = None
    if [rx.label for rx in net.reactions] != [rx.label for rx in mine.reactions]:
        why = (f"reaction labels {[rx.label for rx in net.reactions]} are not the "
               f"{what}'s {[rx.label for rx in mine.reactions]}")  # fmt: skip
    elif not _same(net.species, mine.species):
        why = "its species (names, phases, order, D, amounts) are not the model's states"
    elif not _same(net.phases, mine.phases):
        why = "its phase laws (Γ_T, Frumkin, σ(E0'), film τ, Γ_max) are not as it writes them"
    elif not _same(net.reactions, mine.reactions):
        bad = next(a.label for a, b in zip(net.reactions, mine.reactions) if not _same(a, b))
        why = f"{bad} is not as it writes it (its sides, parameters, keys or law)"
    elif not (_same(net.pH, mine.pH) and _same(net.pH_ref, mine.pH_ref)):
        why = "its pH or pH_ref is not the model's"
    elif not _same(nf.values, back.values):
        keys = sorted(k for k in set(nf.values) | set(back.values)
                      if not _same(nf.values.get(k, "?"), back.values.get(k, "?")))  # fmt: skip
        why = f"values {keys} are not the model's (a null it cannot hold, or unused)"
    elif not _same(_said(nf.meta), _said(back.meta)):
        why = "its settings (name, notes, R_u, reference, T_K) are not ones it holds"
    elif _set_meta(nf.reaction_meta) != _set_meta(back.reaction_meta):
        why = "per-reaction settings on a reaction that cannot hold them"
    if why is not None:
        raise ValueError(f"network: not the network of a {what}: {why}")


# what a malformed NetworkFile given in Python raises inside the readers (a null value where
# a number goes, an exchange written backwards): reported as ValueError, as a bad file is
_MALFORMED = (KeyError, TypeError, AttributeError, IndexError, OverflowError)


def to_surface(nf: NetworkFile) -> SurfaceModel:
    """The SurfaceModel a layer or film network is, exactly (_check_exact), validated as
    the legacy reader validates it; anything else a ValueError."""
    try:
        return _to_surface(nf)
    except _MALFORMED as exc:
        raise ValueError(f"network: cannot be read as a surface model ({exc!r})") from None


def _to_surface(nf: NetworkFile) -> SurfaceModel:
    """to_surface without its exception boundary."""
    model = _surface_from(nf)
    _check_exact(nf, model, "surface model")
    model.validate()
    return model


def _strip(name: str, p: str, what: str) -> str:
    """A label or key of one side of a mixed network without its side's prefix."""
    if not name.startswith(p):
        raise ValueError(f"network: {what} {name} of a mixed model lacks its side's prefix {p!r}")
    return name.removeprefix(p)


def _mixed_side(nf: NetworkFile, species, reactions, p: str, phases=(), pH=None, meta=None):
    """One side of a mixed network as its own NetworkFile, prefixes removed."""
    rx = [replace(r, label=_strip(r.label, p, "label"),
                  params=tuple((par, _strip(k, p, "key")) for par, k in r.params))
          for r in reactions]  # fmt: skip
    keys = [k for r in reactions for _, k in r.params]
    keys += [k for ph in phases for _, k in ph.params]
    values = {_strip(k, p, "key"): nf.values[k] for k in keys}
    phases = tuple(replace(ph, params=tuple((par, _strip(k, p, "key")) for par, k in ph.params))
                   for ph in phases)  # fmt: skip
    rmeta = {_strip(r.label, p, "label"): nf.reaction_meta[r.label]
             for r in reactions if r.label in nf.reaction_meta}  # fmt: skip
    net = Network(tuple(species), tuple(rx), pH, nf.network.pH_ref if p == "sol." else 0.0, phases,
                  T_K=nf.network.T_K)  # fmt: skip
    return NetworkFile(net, values, meta or {}, rmeta)


def _exchange_of(rx: Reaction, values: dict, rmeta: dict, states: dict[str, int]):
    """A mixed model's Exchange (langmuir) or Dissolution from its reaction."""
    if len(rx.lhs) != 1 or len(rx.rhs) != 1 or rx.electrons or rx.protons:
        raise ValueError(f"network: exchange {rx.label} is one species = one species, no "
                         "electron or H⁺")  # fmt: skip
    keys = rx.keys
    if rx.law == "langmuir":  # dissolved species = surface state
        (species, _), (state, _) = rx.lhs[0], rx.rhs[0]
        return Exchange(states[state], species, values[keys["k_ads"]], values[keys["k_des"]])
    if rx.law == "dissolution":  # surface state = dissolved species
        (state, _), (species, _) = rx.lhs[0], rx.rhs[0]
        extra = rmeta.get(rx.label, {})
        return Dissolution(
            states[state], species, values[keys["k_dis"]],
            S0_mM=values[keys["S0"]] if "S0" in keys else None,
            kind="ksp" if "Ksp" in keys else "solubility",
            Ksp=values[keys["Ksp"]] if "Ksp" in keys else None,
            counter_mM=values[keys["counter"]] if "counter" in keys else None,
            nu=extra.get("nu", 1),
            reprecipitate=extra.get("reprecipitate", False),
        )  # fmt: skip
    raise ValueError(f"network: reaction {rx.label} joins a surface state and a dissolved "
                     f"species: its law is langmuir or dissolution, not {rx.law}")  # fmt: skip


def to_mixed(nf: NetworkFile) -> MixedModel:
    """The MixedModel a network of dissolved species, one surface phase and their exchanges
    is, exactly (_check_exact), validated as the legacy reader validates it; anything else
    a ValueError."""
    try:
        return _to_mixed(nf)
    except _MALFORMED as exc:
        raise ValueError(f"network: cannot be read as a mixed model ({exc!r})") from None


def _to_mixed(nf: NetworkFile) -> MixedModel:
    """to_mixed without its exception boundary."""
    net = nf.network
    dissolved = {s.name for s in net.species if s.phase == "sol"}
    surface = [s for s in net.species if s.phase != "sol"]
    if not surface or len(net.phases) != 1:
        raise ValueError("network: a mixed model has dissolved species and one surface phase")
    sol_rx, lay_rx, ex_rx = [], [], []
    for rx in net.reactions:
        names = {n for n, _ in rx.lhs + rx.rhs}
        (sol_rx if names <= dissolved else ex_rx if names & dissolved else lay_rx).append(rx)
    square = any(rx.protons for rx in lay_rx)
    phase = net.phases[0]
    meta = nf.meta
    sol = to_mechanism(_mixed_side(
        nf, [s for s in net.species if s.phase == "sol"], sol_rx, "sol.",
        pH=None if square else net.pH,
        meta={k: meta[k] for k in ("name", "notes", "reference", "T_K") if k in meta},
    ))  # fmt: skip
    gm = phase.keys.get("Gamma_max")
    own = replace(phase, params=tuple((par, k) for par, k in phase.params if par != "Gamma_max"))
    lay = _surface_from(_mixed_side(
        nf, surface, lay_rx, "ads.", (own,), pH=net.pH if square else None,
        meta={k: meta[k] for k in ("reference", "T_K") if k in meta},
    ))  # fmt: skip
    states = {s.name: j for j, s in enumerate(surface)}
    exchanges = tuple(_exchange_of(rx, nf.values, nf.reaction_meta, states) for rx in ex_rx)
    model = MixedModel(sol, lay, exchanges, None if gm is None else nf.values[gm],
                       meta.get("Ru_ohm", 0.0))  # fmt: skip
    _check_exact(nf, model, "mixed model")
    model.validate()
    return model


# ---------------------------------------------------------------- simple mode
def to_chemistry(nf: NetworkFile) -> Chemistry:
    """The simple-mode Chemistry a network marked `simple` is, exactly (_check_exact); not
    validated, as the legacy `chemistry:` reader does not validate (from_yaml does). Anything
    else a ValueError."""
    try:
        return _to_chemistry(nf)
    except _MALFORMED as exc:
        raise ValueError(f"network: cannot be read as a simple-mode model ({exc!r})") from None


def _to_chemistry(nf: NetworkFile) -> Chemistry:
    """to_chemistry without its exception boundary.

    The selectors come from the `simple` block, every value the network uses from the
    network (E⁰ and the rate constants from `values`, n from ET1's electrons, D and bulk
    concentrations from Ox and Red), the unused ones from the block (a value left out there
    is the form's default). The network must then be exactly what translate writes for that
    Chemistry: Ox ⇌ Red as ET1, the EC step to P (D of Red) or the EC′ step back as C1."""
    block = _mapping(nf.meta["simple"], "simple")
    for name, allowed in (("mechanism", get_args(Mechanism)), ("kinetics", get_args(Kinetics))):
        if block.get(name) not in allowed:
            raise ValueError(f"network: simple: {name} must be one of {', '.join(allowed)}, "
                             f"not {block.get(name)!r}")  # fmt: skip
    kinetics, mechanism = block["kinetics"], block["mechanism"]
    unused = _simple_unused(kinetics, mechanism)
    stray = sorted(set(block) - {"mechanism", "kinetics", *unused})
    if stray:
        # a value the network holds, or no field at all: two places for one number, or a typo
        raise ValueError(f"network: simple: {stray} are not values a {kinetics} "
                         f"{mechanism} model leaves unused (those are {unused})")  # fmt: skip
    net, values = nf.network, nf.values
    species = {s.name: s for s in net.species}
    if "Ox" not in species or "Red" not in species or not net.reactions:
        raise ValueError("network: a simple-mode model is Ox + n e⁻ ⇌ Red (ET1)")
    et = net.reactions[0].keys
    ox, red = species["Ox"], species["Red"]
    kw: dict = {
        "E0": values[et["E0"]],
        "n": net.reactions[0].electrons,
        "D_ox_cm2_s": ox.D_cm2_s,
        "D_red_cm2_s": red.D_cm2_s,
        "c_ox_mM": ox.amount,
        "c_red_mM": red.amount,
        "kinetics": kinetics,
        "mechanism": mechanism,
        "Ru_ohm": nf.meta.get("Ru_ohm", 0.0),  # as written, as the legacy reader keeps it
        "T_K": nf.meta.get("T_K", DEFAULT_T_K),
    }
    used = {"k0_cm_s": "k0", "alpha": "alpha", "lambda_eV": "lambda"}
    for f, par in used.items():
        if f not in unused:
            kw[f] = values[et[par]]
    if "k_chem_s" not in unused:
        if len(net.reactions) < 2:
            raise ValueError(f"network: a simple {mechanism} model has its step C1")
        kw["k_chem_s"] = values[net.reactions[1].keys["kf"]]
    for f in unused:
        if f in block:
            kw[f] = _value(block[f], f"simple.{f}")
            # exactly the number written: 2**53 + 1 becomes 2**53 as a float
            if not _same(block[f], kw[f]):
                raise ValueError(f"network: simple: {f} = {block[f]!r} is not a number a "
                                 "model holds exactly")  # fmt: skip
    chem = Chemistry(**kw)
    # the block is the model's by construction (selectors and unused values read from it);
    # what is left to check is that the network is that model's own
    full = replace(nf, meta={**nf.meta, "simple": _simple_block(chem)})
    _check_exact(full, chem, "simple-mode model")
    return chem


# The types of the settings that travel as meta: what the model fields
# they fill hold. Only the type is checked here; a value (R_u ≥ 0, T > 0, a pKa in range) is
# left to each model's validate(), as the legacy readers leave it, so a mechanism with a
# null R_u still loads as a draft the builder names. notes are text in a mechanism (and a
# mixed model's solution side, which takes them) and a mapping in a surface model.
def _real(v) -> bool:
    """A number a model field can hold (int or float, not a bool)."""
    return not isinstance(v, bool) and isinstance(v, (int, float))


_META_TYPES = {
    "name": (lambda v: isinstance(v, str), "text"),
    "reference": (lambda v: v is None or isinstance(v, str), "text or null"),
    "Ru_ohm": (_real, "a number (Ω)"),
    "T_K": (_real, "a number (K)"),
}
_REACTION_META_TYPES = {
    "fast": (lambda v: isinstance(v, bool), "true or false"),
    "reprecipitate": (lambda v: isinstance(v, bool), "true or false"),
    "pKa_ox": (lambda v: v is None or _real(v), "a number or null"),
    "pKa_red": (lambda v: v is None or _real(v), "a number or null"),
    "nu": (lambda v: isinstance(v, int) and not isinstance(v, bool), "a whole number"),
}


# Deeper than any setting a model holds (notes are a flat mapping): a value nested past it
# (a long chain of YAML aliases) would exhaust the recursion of the comparisons downstream
_META_DEPTH = 50


def _acyclic(x, key: str) -> None:
    """A ValueError if a YAML alias makes x contain itself (`reference: &r [*r]`, also
    through the tuples !!omap and !!pairs build) or nests it past _META_DEPTH: comparing or
    copying it would raise RecursionError. Walked with a stack, not recursion; a
    container shared by two aliases is walked once."""
    containers = (list, tuple, dict)
    if not isinstance(x, containers):
        return
    path: set[int] = {id(x)}  # the containers from x down to the one being walked
    done: set[int] = set()  # containers already walked whole: no cycle below them
    stack = [(x, iter(x.values() if isinstance(x, dict) else x))]
    while stack:
        node, items = stack[-1]
        for child in items:
            if isinstance(child, containers) and id(child) not in done:
                break
        else:
            stack.pop()
            path.discard(id(node))
            done.add(id(node))
            continue
        if id(child) in path:
            raise ValueError(f"network: {key} contains itself (a YAML alias to its own anchor)")
        if len(stack) >= _META_DEPTH:
            raise ValueError(f"network: {key} is nested more than {_META_DEPTH} levels deep")
        path.add(id(child))
        stack.append((child, iter(child.values() if isinstance(child, dict) else child)))


def _check_meta(nf: NetworkFile, kind: str) -> None:
    """The meta and per-reaction meta of a network against the types the model of `kind`
    (mechanism, surface, mixed, simple) holds, each refusal naming the key."""
    for key, v in nf.meta.items():
        _acyclic(v, key)
        if key == "notes":
            ok, what = (
                (isinstance(v, dict), "a mapping")
                if kind == "surface"
                else (isinstance(v, str), "text")
            )
        elif key == "Ru_ohm" and v is None and kind == "mechanism":
            continue  # a mechanism draft: the builder names a null R_u
        elif key in _META_TYPES:
            check, what = _META_TYPES[key]
            ok = check(v)
        else:
            continue  # simple: its block is checked by to_chemistry
        if not ok:
            raise ValueError(f"network: {key} must be {what}, not {v!r}")
    for label, entry in nf.reaction_meta.items():
        for key, v in entry.items():
            _acyclic(v, f"reaction {label} {key}")
            check, what = _REACTION_META_TYPES.get(key, (lambda v: True, ""))
            if not check(v):
                raise ValueError(f"network: reaction {label} {key} must be {what}, not {v!r}")


def to_model(nf: NetworkFile):
    """The model a network is: a solution network the MechanismSpec it is
    (to_mechanism), a network of one surface phase the SurfaceModel (to_surface), and one
    joining dissolved species and a surface phase the MixedModel (to_mixed). A network
    marked `simple` is the app's simple-mode Chemistry (to_chemistry). A malformed
    NetworkFile is a ValueError, as a bad file is."""
    try:  # the dispatch reads meta and species: inside the boundary
        simple = "simple" in nf.meta
        kinds = {s.phase for s in nf.network.species}
        net = nf.network
        if simple:
            kind = "simple"
        elif kinds <= {"sol"} and not net.phases:
            kind = "mechanism"
        else:
            kind = "mixed" if "sol" in kinds else "surface"
        _check_meta(nf, kind)
    except _MALFORMED as exc:
        raise ValueError(f"network: cannot be read as a model ({exc!r})") from None
    if kind == "simple":
        return to_chemistry(nf)
    if kind == "mechanism":
        return to_mechanism(nf)
    return to_mixed(nf) if kind == "mixed" else to_surface(nf)


def as_model(model):
    """A NetworkFile as the model it is (to_model); any other model as given. The one
    place a reader (engine.as_spec, fit.py) turns a network into its model."""
    return to_model(model) if isinstance(model, NetworkFile) else model


def _same(a, b) -> bool:
    """Exact equality of two model trees: numbers by exact value with NaN equal to NaN and
    the sign of zero kept (int 1 and float 1.0 are the same value); sequences of the
    same type and order, mappings of the same type in any order; bool, str and None by
    value and type."""
    if is_dataclass(a) or is_dataclass(b):
        if type(a) is not type(b):
            return False
        return all(_same(getattr(a, f.name), getattr(b, f.name)) for f in fields(a))
    if isinstance(a, (tuple, list)) or isinstance(b, (tuple, list)):
        # the same sequence type: a list read back as a tuple is not the same object
        return type(a) is type(b) and len(a) == len(b) and all(map(_same, a, b))
    if isinstance(a, dict) or isinstance(b, dict):
        # a mapping's order says nothing (a YAML file re-sorted by hand is the same file)
        return (type(a) is type(b) and set(a) == set(b)
                and all(_same(a[k], b[k]) for k in a))  # fmt: skip
    num = (int, float)
    if (isinstance(a, num) and not isinstance(a, bool) and isinstance(b, num)
            and not isinstance(b, bool)):  # fmt: skip
        if a != a or b != b:  # NaN
            return a != a and b != b
        # exact comparison (2**53 + 1 is not 2**53 as a float), then the sign of a zero
        # (only a zero has one to compare: copysign overflowed on a huge int)
        return a == b and (a != 0 or math.copysign(1.0, a) == math.copysign(1.0, b))
    return type(a) is type(b) and a == b


def network_form(model) -> NetworkFile | None:
    """The NetworkFile a writer saves for `model`, or None when its file stays legacy.

    A MechanismSpec is written as its network when the network reads back to the same
    mechanism, field by field (to_mechanism, _same): so no file is written that a reader
    cannot load back exactly. A SurfaceModel or MixedModel likewise (_surface_form).
    A simple-mode Chemistry too: its network marked `simple`, read back by
    to_chemistry. Legacy stays a model whose network loses something (a draft step, a dormant value
    such as α of a Nernstian transfer, a k_b on a first-order step, A + A read back as a
    dimerization, notes on a mixed model's sides, a numpy ν...).
    """
    if type(model) in (SurfaceModel, MixedModel, Chemistry):
        return _surface_form(model)
    if type(model) is not MechanismSpec:
        return None
    if model.unresolved is not model:
        # a copy resolved at a pH (mechanism.at_pH) remembers its original, which no file
        # holds: resolving the reloaded copy at another pH would move E⁰ differently.
        # The legacy writer keeps 2.0's behaviour for it.
        return None
    try:
        nf = translate(model)
        back = network_from_body(network_body(nf))  # through the file's own text form
        return nf if _same(to_mechanism(back), model) else None
    except (ValueError, TypeError, KeyError):
        return None


def _surface_form(model) -> NetworkFile | None:
    """network_form of a SurfaceModel or MixedModel, or a simple-mode Chemistry:
    its network when that reads back, through the file's own form, to the very same
    model; else None (legacy)."""
    if isinstance(model, MixedModel) and model.solution.unresolved is not model.solution:
        return None  # a solution side resolved at a pH (as network_form's mechanism case)
    try:
        nf = translate(model)
        # through the YAML text itself: a tuple in notes becomes a list there
        back = network_from_yaml(network_to_yaml(nf))
        return nf if _same(to_model(back), model) else None
    except (ValueError, TypeError, KeyError, AttributeError, IndexError, OverflowError,
            yaml.YAMLError):  # fmt: skip
        return None


def network_from_yaml(text: str) -> NetworkFile:
    """NetworkFile from a network file's text."""
    data = _load(text) or {}
    if not isinstance(data, dict) or "network" not in data:
        raise ValueError("no 'network' in this file")
    if config.schema_of(data) < 2:
        raise ValueError("a network file says schema: 2 (echem-lab 2.0)")
    extra = set(data) - {"schema", "network"}
    if extra:
        raise ValueError(
            f"a network file holds schema and network only, not {sorted(extra, key=str)}"
        )
    return network_from_body(data["network"])


def read_network(text: str) -> NetworkFile:
    """Any echem-lab file kind (FILE_KINDS) as a NetworkFile: a network file as written,
    a legacy file (fit.yaml, session, mechanism or mixed file, version 1 or 2) through the
    model it holds and `translate`."""
    data = _load(text) or {}
    if not isinstance(data, dict):
        raise ValueError("not an echem-lab file")
    config.schema_of(data)
    if "network" in data:
        if set(data) <= {"schema", "network"}:
            return network_from_yaml(text)
        # a fit.yaml or session holding a network: the container checked first
        # (session version, one model), then the network as stored, not rebuilt
        config.model_from_data(data)
        return network_from_body(data["network"])
    model = config.model_from_data(data)
    if model is None:
        raise ValueError(
            "this file holds no model (a session saved with an incomplete model): "
            "nothing to translate"
        )
    return translate(model)


__all__ = [
    "FILE_KINDS",
    "LAW_PARAMS",
    "META_KEYS",
    "RATE_CONVENTIONS",
    "REACTION_META_KEYS",
    "NetworkFile",
    "as_model",
    "network_body",
    "network_form",
    "network_from_body",
    "network_from_yaml",
    "network_to_yaml",
    "PHASE_PARAMS",
    "read_network",
    "to_mechanism",
    "to_chemistry",
    "to_mixed",
    "to_model",
    "to_surface",
    "translate",
]
