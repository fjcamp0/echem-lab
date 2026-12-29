"""
test_network_parser_malformed.py — a malformed network file is a ValueError naming the key.

Every network file, alone or inside a fit.yaml or session, goes through
model_file.network_from_body. Its readers' contract is a ValueError the callers (the app's
loaders, fit_folder.py) catch and show; some malformed bodies once escaped as a
TypeError, an OverflowError or a yaml.YAMLError and crashed the caller. Each case here
edits a real network (a solution template and a surface layer) and checks the error
type and that the message names the offending key. Valid files are
untouched: the round-trip and fixture tests in test_model_file.py and
test_network_readers.py prove that.
"""

from __future__ import annotations

import pytest
import yaml

from echemlab import config
from echemlab import model_file as mf
from echemlab.mechanism import TEMPLATES
from echemlab.params import Chemistry

SURFACE = "examples/surface_model_gallery/models/05_kinetic_layer/fit.yaml"


def _solution() -> dict:
    """The network body of the ECE template (mass_action and bv reactions, solution species)."""
    return mf.network_body(mf.translate(TEMPLATES["ECE"]()))


def _surface() -> dict:
    """The network body of a gallery surface layer (ads species, a phases block)."""
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / SURFACE
    return yaml.safe_load(path.read_text(encoding="utf-8"))["network"]


BODIES = {"solution": _solution, "surface": _surface}

# (edit of the body, text the message must contain)
CASES = {
    "species_int": (lambda b: b.update(species=1), "species must be a list"),
    "species_mapping": (lambda b: b.update(species={"name": "A"}), "species must be a list"),
    "species_text": (lambda b: b.update(species="A"), "species must be a list"),
    "reactions_int": (lambda b: b.update(reactions=1), "reactions must be a list"),
    "reactions_text": (lambda b: b.update(reactions="abc"), "reactions must be a list"),
    "pH_ref_null": (lambda b: b.update(pH_ref=None), "pH_ref must be a number, not null"),
    "pH_ref_huge": (lambda b: b.update(pH_ref=10**400), "pH_ref is too large"),
    "pH_ref_text": (lambda b: b.update(pH_ref="seven"), "pH_ref must be a number"),
    "pH_ref_bool": (lambda b: b.update(pH_ref=True), "pH_ref must be a number"),
    "pH_huge": (lambda b: b.update(pH=10**400), "pH is too large"),
    "value_huge": (
        lambda b: b["values"].update({next(iter(b["values"])): 10**400}),
        "too large",
    ),
    "species_name_bool": (lambda b: b["species"][0].update(name=False), "species name False"),
    "species_name_int": (lambda b: b["species"][0].update(name=1), "species name 1"),
    "species_name_empty": (lambda b: b["species"][0].update(name=""), "species name ''"),
    "stoichiometry_negative": (
        lambda b: b["reactions"][0].update(lhs={b["species"][0]["name"]: -1}),
        "whole number",
    ),
    "stoichiometry_fraction": (
        lambda b: b["reactions"][0].update(lhs={b["species"][0]["name"]: 1.5}),
        "whole number",
    ),
    "body_list": (lambda b: [1], "network must be a mapping"),
}


@pytest.mark.parametrize("kind", BODIES)
@pytest.mark.parametrize("case", CASES)
def test_a_malformed_body_is_a_value_error_naming_the_key(kind, case):
    """network_from_body refuses each malformed body with a ValueError naming the key."""
    edit, message = CASES[case]
    body = BODIES[kind]()
    replaced = edit(body)
    if isinstance(replaced, list):  # the case replaces the whole body
        body = replaced
    with pytest.raises(ValueError, match=message):
        mf.network_from_body(body)


@pytest.mark.parametrize("case", ["species_int", "pH_ref_null", "pH_ref_huge", "species_name_bool"])
@pytest.mark.parametrize(
    "reader",
    [
        mf.read_network,
        mf.network_from_yaml,
        config.from_yaml,
        config.read_session,
        config.mechanism_from_yaml,
    ],  # fmt: skip
)
def test_every_reader_gives_the_parser_error(case, reader):
    """The same bodies inside a network file reach every reader as that ValueError (`species: 1`
    and `pH_ref: null` once escaped config.from_yaml and read_session)."""
    edit, message = CASES[case]
    body = _solution()
    edit(body)
    text = yaml.safe_dump({"schema": 2, "network": body}, sort_keys=False)
    with pytest.raises(ValueError, match=message):
        reader(text)


def test_a_bare_no_species_name_is_refused_from_yaml_text():
    """YAML reads `name: NO` (nitric oxide) as False: refused, not a species called False."""
    body = _solution()
    body["species"][0]["name"] = "PLACEHOLDER"
    text = yaml.safe_dump({"schema": 2, "network": body}, sort_keys=False)
    text = text.replace("name: PLACEHOLDER", "name: NO", 1)
    assert yaml.safe_load(text)["network"]["species"][0]["name"] is False
    with pytest.raises(ValueError, match="put the name in quotes"):
        mf.network_from_yaml(text)


@pytest.mark.parametrize(
    "text",
    [
        "network: [",  # an unclosed bracket (ParserError)
        "schema: 2\nnetwork:\n\t- a\n",  # a tab indent (ScannerError)
        "schema: 2\n? [a, b]\n: 1\n",  # a list as a key (ConstructorError)
        "schema: 2\nnetwork: *x\n",  # an undefined alias (ComposerError)
        "schema: 2\nnetwork: {values: {? [a] : 1}}\n",  # a list key inside the network
    ],
)
@pytest.mark.parametrize("reader", [mf.read_network, mf.network_from_yaml])
def test_unreadable_yaml_is_a_value_error(text, reader):
    """A YAML parse error is the readers' ValueError, not a yaml.YAMLError."""
    with pytest.raises(ValueError, match="not a readable YAML file"):
        reader(text)


def test_null_species_and_reactions_still_read_as_empty():
    """`species: null` and `reactions: null` keep meaning none, as before: the refusal
    is for a wrong type only. A missing pH_ref is still 0."""
    nf = mf.network_from_body({"rate_convention": "IUPAC", "species": None, "reactions": None})
    assert nf.network.species == () and nf.network.reactions == ()
    assert nf.network.pH_ref == 0.0


# ------------------------------------------------------------- bodies that once escaped
@pytest.mark.parametrize(
    "body, message",
    [
        # keys of mixed types: sorting them for the message was a TypeError
        ({"rate_convention": "IUPAC", 1: 0, "oops": 0}, "unknown keys"),
        (
            {"rate_convention": "IUPAC", "reactions": [{"label": "x", 1: 0, "oops": 0}]},
            "unknown reaction keys",
        ),  # fmt: skip
        # a falsey non-mapping was read as empty
        ({"rate_convention": "IUPAC", "values": 0}, "values must be a mapping"),
        ({"rate_convention": "IUPAC", "phases": False}, "phases must be a mapping"),
        ({"rate_convention": "IUPAC", "values": []}, "values must be a mapping"),
        # a loss-convention stoichiometry past a float's range was an OverflowError
        (
            {
                "rate_convention": "loss",
                "species": [{"name": "A"}],
                "values": {"k": 1.0},
                "reactions": [{"label": "C1", "lhs": {"A": 10**400}, "params": {"kf": "k"}}],
            },
            "stoichiometry under k is too large",
        ),  # fmt: skip
    ],
)
def test_bodies_are_value_errors(body, message):
    """The bodies that once escaped are ValueErrors naming the key."""
    with pytest.raises(ValueError, match=message):
        mf.network_from_body(body)


def test_a_falsey_lhs_or_params_is_refused():
    """`lhs: 0` and `params: false` are not an empty side or parameter set."""
    for key, bad, message in (("lhs", 0, "lhs must be a mapping"),
                              ("params", False, "params must be a mapping")):  # fmt: skip
        body = _solution()
        body["reactions"][0][key] = bad
        with pytest.raises(ValueError, match=message):
            mf.network_from_body(body)


@pytest.mark.parametrize(
    "text",
    [
        "schema: 2\nnetwork: {rate_convention: IUPAC, pH: !!timestamp x}\n",  # AttributeError
        "schema: 2\nnetwork: {rate_convention: IUPAC, pH: !!bool x}\n",  # KeyError
        'schema: 2\nnetwork: {rate_convention: IUPAC, pH: !!int ""}\n',  # IndexError
        'schema: 2\nnetwork: {rate_convention: IUPAC, pH: !!float ""}\n',  # IndexError
        "schema: 2\nnetwork: " + "[" * 5000 + "]" * 5000 + "\n",  # RecursionError
    ],
)
@pytest.mark.parametrize("reader", [mf.read_network, mf.network_from_yaml])
def test_yaml_constructor_failures_are_value_errors(text, reader):
    """PyYAML's native errors on a malformed explicit tag or deep nesting are ValueErrors
    (deep nesting: the LimitError of max_yaml_depth, a ValueError)."""
    with pytest.raises(ValueError, match="not a readable YAML file|max_yaml_depth"):
        reader(text)


def test_mixed_type_top_level_keys_of_a_network_file_are_named():
    """`1: 0` beside `oops: 0` at the top of a network file: named, not a TypeError."""
    with pytest.raises(ValueError, match="schema and network only"):
        mf.network_from_yaml("schema: 2\nnetwork: {rate_convention: IUPAC}\n1: 0\noops: 0\n")


# --------------------------------------------- meta types, config loaders
def _surface_body() -> dict:
    """The network body of the default surface layer (notes is a mapping there)."""
    from echemlab.surface import SurfaceModel

    return mf.network_body(mf.translate(SurfaceModel()))


def _with_meta(body: dict, key: str, value) -> dict:
    """body with model-level setting key set to value."""
    body[key] = value
    return body


def _with_reaction_meta(body: dict, label: str, key: str, value) -> dict:
    """body with reaction `label`'s setting key set to value."""
    next(r for r in body["reactions"] if r["label"] == label)[key] = value
    return body


META_CASES = {
    "mech_name_list": (lambda: _with_meta(_solution(), "name", []), "name must be text"),
    "mech_notes_list": (lambda: _with_meta(_solution(), "notes", []), "notes must be text"),
    "mech_Ru_list": (lambda: _with_meta(_solution(), "Ru_ohm", []), r"Ru_ohm must be a number"),
    "mech_Ru_text": (lambda: _with_meta(_solution(), "Ru_ohm", "10"), "Ru_ohm must be a number"),
    "mech_Ru_bool": (lambda: _with_meta(_solution(), "Ru_ohm", True), "Ru_ohm must be a number"),
    "mech_reference_list": (
        lambda: _with_meta(_solution(), "reference", []),
        "reference must be text or null",
    ),
    "mech_pKa_list": (
        lambda: _with_reaction_meta(_solution(), "ET1", "pKa_ox", []),
        "reaction ET1 pKa_ox must be a number or null",
    ),
    "mech_fast_one": (
        lambda: _with_reaction_meta(_solution(), "C1", "fast", 1),
        "reaction C1 fast must be true or false",
    ),
    "surf_notes_text": (
        lambda: _with_meta(_surface_body(), "notes", "x"),
        "notes must be a mapping",
    ),
    "surf_T_bool": (lambda: _with_meta(_surface_body(), "T_K", True), "T_K must be a number"),
    "surf_reference_dict": (
        lambda: _with_meta(_surface_body(), "reference", {"a": 1}),
        "reference must be text or null",
    ),
}


@pytest.mark.parametrize("case", META_CASES)
def test_a_meta_value_of_the_wrong_type_is_refused_by_name(case):
    """A model-level or per-reaction setting of a type its model field cannot hold is a
    ValueError naming it (it was once kept as given, or `fast: 1` made True)."""
    make, message = META_CASES[case]
    with pytest.raises(ValueError, match=message):
        mf.to_model(mf.network_from_body(make()))


def test_a_mechanism_with_a_null_ru_still_loads_as_a_draft():
    """Only the type is checked: a null R_u loads, for the builder to name (legacy rule)."""
    spec = mf.to_model(mf.network_from_body(_with_meta(_solution(), "Ru_ohm", None)))
    assert spec.Ru_ohm is None


@pytest.mark.parametrize("key", ["reference", "notes"])
def test_a_self_referencing_alias_in_meta_is_a_value_error(key):
    """`reference: &r [*r]` (a YAML alias to its own anchor) is named, not a RecursionError."""
    body = _surface_body() if key == "notes" else _solution()
    body[key] = "PLACEHOLDER"
    text = yaml.safe_dump({"schema": 2, "network": body}, sort_keys=False)
    alias = "&r {a: *r}" if key == "notes" else "&r [*r]"
    text = text.replace(f"{key}: PLACEHOLDER", f"{key}: {alias}", 1)
    with pytest.raises(ValueError, match=f"{key} contains itself"):
        mf.to_model(mf.read_network(text))
    with pytest.raises(ValueError, match=f"{key} contains itself"):
        config.read_session(text) if key == "notes" else config.mechanism_from_yaml(text)


@pytest.mark.parametrize(
    "text",
    [
        "chemistry: [",  # ParserError
        "schema: 2\nchemistry:\n\t- a\n",  # ScannerError
        "schema: 2\nchemistry: {E0: !!bool x}\n",  # KeyError inside PyYAML
        "schema: 2\nmechanism: " + "[" * 5000 + "]" * 5000 + "\n",  # RecursionError
    ],
)
@pytest.mark.parametrize(
    "reader",
    [config.from_yaml, config.read_session, config.mechanism_from_yaml, config.mixed_from_yaml],
)
def test_configs_loaders_give_the_same_yaml_error(text, reader):
    """config's own loaders route through config.load_yaml: the same readable ValueError
    (deep nesting: the LimitError of max_yaml_depth, a ValueError)."""
    with pytest.raises(ValueError, match="not a readable YAML file|max_yaml_depth"):
        reader(text)


# ------------------------------------------------------- further malformed bodies
def _surface_text_with_notes(alias: str) -> str:
    """A surface network file whose notes are the YAML `alias` text."""
    body = _surface_body()
    body["notes"] = "PLACEHOLDER"
    text = yaml.safe_dump({"schema": 2, "network": body}, sort_keys=False)
    return text.replace("notes: PLACEHOLDER", f"notes: {alias}", 1)


def test_a_self_reference_through_an_omap_is_named():
    """!!omap builds tuples: the walk follows them too (it was a RecursionError)."""
    text = _surface_text_with_notes("&r {a: !!omap [{b: *r}]}")
    with pytest.raises(ValueError, match="notes contains itself"):
        mf.to_model(mf.read_network(text))


def test_a_long_alias_chain_in_meta_is_named_not_a_recursion_error():
    """3000 aliases each wrapping the last: refused as too deep, not a RecursionError."""
    body = _solution()
    body["reference"] = "PLACEHOLDER"
    text = yaml.safe_dump({"schema": 2, "network": body}, sort_keys=False)
    chain = "  a0: &a0 [1]\n" + "".join(f"  a{i}: &a{i} [*a{i - 1}]\n" for i in range(1, 3000))
    network = yaml.safe_load(text)["network"]
    data = yaml.safe_load("x:\n" + chain + "r: *a2999\n")
    network["reference"] = data["r"]
    with pytest.raises(ValueError, match="reference is nested more than"):
        mf.to_model(mf.network_from_body(network))


def test_a_shared_alias_is_not_a_cycle():
    """The same anchor used twice (a DAG, no cycle) is a valid mapping of notes."""
    text = _surface_text_with_notes("{a: &s [1, 2], b: *s}")
    model = mf.to_model(mf.read_network(text))
    assert model.notes == {"a": [1, 2], "b": [1, 2]}


@pytest.mark.parametrize(
    "make, message",
    [
        (
            lambda: _with_meta(mf.network_body(mf.translate(Chemistry())), "Ru_ohm", None),
            "Ru_ohm must be a number",
        ),  # fmt: skip
        (lambda: _with_reaction_meta(_solution(), "C1", "fast", None), "C1 fast must be true"),
    ],
)
def test_a_null_is_only_a_mechanism_drafts_ru(make, message):
    """A null R_u is a draft only in a mechanism; a simple model's null R_u and a null
    `fast` are refused (they were kept as None and read as False)."""
    with pytest.raises(ValueError, match=message):
        mf.to_model(mf.network_from_body(make()))


def test_meta_that_is_not_a_mapping_is_a_value_error():
    """A NetworkFile whose meta is a list: the check sits inside to_model's boundary."""
    from dataclasses import replace

    with pytest.raises(ValueError, match="cannot be read as a model"):
        mf.to_model(replace(mf.translate(TEMPLATES["ECE"]()), meta=[]))


@pytest.mark.parametrize(
    "text", ["!!int xyz\n", "schema: 2\nchemistry: {E0: !!timestamp 2024-13-45}\n"]
)
def test_a_constructor_value_error_has_the_yaml_message(text):
    """`!!int xyz` and a bad date were int()'s or date()'s message alone."""
    with pytest.raises(ValueError, match="not a readable YAML file"):
        config.from_yaml(text)
