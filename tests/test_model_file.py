"""
test_model_file.py — the saved format of echem-lab 2.0 and the translator into the network.

Every model file in the repository (tests/fixtures/v1_0, examples, the manual's valid yaml
blocks) and every mechanism template:
- is classified into one of model_file.FILE_KINDS (the enumeration of file kinds);
- old file → save → reload gives the same legacy object, every kind (still written as
  legacy), and the file 2.0 writes says `schema: 2`;
- a solution model (Chemistry, MechanismSpec; any container) translates into exactly the
  network and values network.from_mechanism builds from the in-memory model, and the
  network file written from it reads back to the same network (repr: NaN-safe and exact);
- simulated: the native core with its network passed through the saved file gives the
  legacy path's curve bit for bit (complete files and filled templates);
- surface, film and mixed models translate into their network too and read back the same.
Versioning (1 and none read, 3 refused by every reader; legacy readers refuse a network
file by name) and the rate convention (IUPAC kept; `loss` converted by 1/ν) close it.
"""

from __future__ import annotations

import math
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import yaml
from _drafts import blank
from test_manual import MARKER_RE, yaml_blocks

from echemlab import config, engine, notation, solution
from echemlab import model_file as mf
from echemlab.mechanism import TEMPLATES, ChemicalStep, MechanismSpec, from_chemistry
from echemlab.mixed import MixedModel
from echemlab.network import compile_network, from_mechanism
from echemlab.params import Chemistry, Electrode, Numerics, Waveform
from echemlab.surface import SurfaceModel

ROOT = Path(__file__).resolve().parents[1]
# The two Miles & Compton cases (built on digitised figures) are kept out of the public
# repository; counts below drop what they add when their folders are absent.
SWV_ABSENT = sum(
    not (Path(__file__).resolve().parents[1] / "examples/literature" / key / "case.yaml").is_file()
    for key in ("miles_compton2000_swv_ec", "miles_compton2000_swv_ece")
)
REPO_FILES = sorted(
    [*ROOT.glob("examples/**/*.yaml"), *(ROOT / "tests" / "fixtures" / "v1_0").glob("*.yaml")]
)
NATIVE = Numerics(engine="native")


def _manual_blocks() -> list[tuple[str, str]]:
    """(id, text) of the manual's valid model blocks (mechanism, fit, mixed)."""
    out = []
    for ident, text in yaml_blocks():
        m = MARKER_RE.match(text.splitlines()[0])
        if m and m.group(1) in ("mechanism", "fit", "mixed") and m.group(2) is None:
            out.append((ident, text))
    return out


MANUAL = _manual_blocks()
TEXTS = [
    (p.relative_to(ROOT).as_posix(), p.read_text(encoding="utf-8")) for p in REPO_FILES
] + MANUAL
IDS = [i for i, _ in TEXTS]


def _kind(data: dict) -> str:
    """The FILE_KINDS key of a loaded file's dict."""
    if "network" in data:
        return "network"
    if "session" in data:
        return "session" if any(k in data for k in config.MODEL_KEYS) else "session_draft"
    model = next(k for k in config.MODEL_KEYS if k in data)
    if "fit" in data or "electrode" in data or "waveform" in data:
        return f"fit_{model}"
    return f"{model}_file"


def _legacy(text: str):
    """The legacy model a file holds, read by the reader its kind has."""
    data = yaml.safe_load(text)
    kind = _kind(data)
    if kind == "mechanism_file":
        return config.mechanism_from_yaml(text)
    if kind == "mixed_file":
        return config.mixed_from_yaml(text)
    if kind == "network" and set(data) <= {"schema", "network"}:  # a network file alone
        return mf.to_model(mf.network_from_yaml(text))
    return config.from_yaml(text).chemistry


def _same(a, b) -> bool:
    """Exact equality, NaN equal to NaN (repr of floats is exact)."""
    return repr(a) == repr(b)


# ------------------------------------------------------------------ enumeration of kinds
def test_every_repository_model_file_has_a_kind():
    """Each file is one of FILE_KINDS; the kinds found include every expected kind."""
    found = {}
    for ident, text in TEXTS:
        kind = _kind(yaml.safe_load(text))
        assert kind in mf.FILE_KINDS, ident
        found.setdefault(kind, []).append(ident)
    expected = {"fit_chemistry", "fit_mechanism", "fit_surface", "fit_mixed"}
    expected |= {"mechanism_file", "mixed_file"}
    assert expected <= set(found), sorted(found)
    # 19 examples (+2 fit_mixed, +1 SWV) + 9 fixtures, + 8 literature cases (fit.yaml
    # files with a `case:` block): a new file needs a kind
    assert len(REPO_FILES) == 42 - SWV_ABSENT  # + five more literature cases, + dopamine


# ------------------------------------------------------------------ legacy round trip
@pytest.mark.parametrize("text", [t for _, t in TEXTS], ids=IDS)
def test_old_file_saves_and_reloads_as_the_same_legacy_object(text):
    """Every kind saves (as its network or its legacy body) and reloads as the same object,
    and the file 2.0 writes says schema: 2."""
    data = yaml.safe_load(text)
    kind = _kind(data)
    if kind == "mechanism_file":
        spec = config.mechanism_from_yaml(text)
        again = config.mechanism_to_yaml(spec)
        assert _same(config.mechanism_from_yaml(again), spec)
    elif kind == "mixed_file" or (kind == "network" and set(data) <= {"schema", "network"}
                                  and isinstance(_legacy(text), MixedModel)):  # fmt: skip
        model = config.mixed_from_yaml(text)
        again = config.mixed_to_yaml(model)
        assert _same(config.mixed_from_yaml(again), model)
    else:
        cfg = config.from_yaml(text)
        again = config.to_yaml(cfg)
        assert _same(config.from_yaml(again), cfg)
        session = config.session_to_yaml({"model_kind": "x"}, {}, cfg)
        assert _same(config.from_yaml(session), cfg)
        assert yaml.safe_load(session)["schema"] == 2
    assert yaml.safe_load(again)["schema"] == config.SCHEMA_VERSION == 2


# ------------------------------------------------------------------ translator
def _solution_texts():
    """The texts whose model is a solution model (Chemistry or MechanismSpec)."""
    return [(i, t) for i, t in TEXTS if isinstance(_legacy(t), (Chemistry, MechanismSpec))]


SOLUTION = _solution_texts()


@pytest.mark.parametrize("text", [t for _, t in SOLUTION], ids=[i for i, _ in SOLUTION])
def test_a_solution_file_translates_into_the_in_memory_network(text):
    """read_network(file) = from_mechanism(the model the legacy reader gives), and its
    network file reads back to the same network, values and settings."""
    model = _legacy(text)
    spec = from_chemistry(model) if isinstance(model, Chemistry) else model
    net, values = from_mechanism(spec)
    nf = mf.read_network(text)
    assert _same(nf.network, net) and _same(nf.values, values)
    assert nf.meta["name"] == spec.name
    back = mf.read_network(mf.network_to_yaml(nf))
    assert _same(back, nf)
    # the session that holds it translates the same
    if "fit" in yaml.safe_load(text):
        session = config.session_to_yaml({}, {}, config.from_yaml(text))
        assert _same(mf.read_network(session), nf)


@pytest.mark.parametrize("draft", [False, True], ids=["shipped", "draft"])
@pytest.mark.parametrize("name", list(TEMPLATES))
def test_every_template_translates_and_round_trips(name, draft):
    """Templates as shipped and as empty drafts (empty constants), with a gate, a
    cycle-derived pKa and pH, as a mechanism file and as a network file."""
    spec = TEMPLATES[name]()
    spec = blank(spec) if draft else spec
    text = config.mechanism_to_yaml(spec)
    nf = mf.read_network(text)
    assert _same((nf.network, nf.values), from_mechanism(spec))
    assert _same(mf.network_from_yaml(mf.network_to_yaml(nf)), nf)


def test_settings_that_are_not_structure_travel_with_the_network():
    """Name, notes, R_u, reference, a fast step and a transfer's pKa range are kept."""
    spec = TEMPLATES["Square scheme (1e⁻/1H⁺)"]()
    t = replace(spec.transfers[0], pKa_ox=4.0, pKa_red=9.0)
    c = replace(spec.chemistry[0], fast=True)
    spec = replace(spec, transfers=(t, *spec.transfers[1:]), chemistry=(c, *spec.chemistry[1:]),
                   Ru_ohm=25.0, reference="RHE")  # fmt: skip
    nf = mf.translate(spec)
    assert nf.meta == {"name": spec.name, "notes": spec.notes, "Ru_ohm": 25.0,
                       "reference": "RHE"}  # fmt: skip
    assert nf.reaction_meta == {"ET1": {"pKa_ox": 4.0, "pKa_red": 9.0}, "C1": {"fast": True}}
    assert _same(mf.network_from_yaml(mf.network_to_yaml(nf)), nf)


def test_a_text_mode_scheme_translates_through_its_model():
    """notation.Scheme → notation.build(...).model → the same network."""
    parsed = notation.parse("A + e = B\nB = C [irreversible]")
    assert parsed.ok
    built = notation.build(parsed.scheme, notation.defaults(parsed.scheme))
    assert isinstance(built.model, MechanismSpec)
    nf = mf.translate(built.model)
    assert _same((nf.network, nf.values), from_mechanism(built.model))


SURFACE_TEXTS = [(i, t) for i, t in TEXTS if isinstance(_legacy(t), (SurfaceModel, MixedModel))]


@pytest.mark.parametrize("text", [t for _, t in SURFACE_TEXTS], ids=[i for i, _ in SURFACE_TEXTS])
def test_every_surface_and_mixed_file_reads_back_through_its_network(text):
    """Every repository surface, film and mixed file (examples, gallery, fixtures,
    manual blocks) translates into its network, which reads back to the very same model and
    is what the writer saves."""
    model = _legacy(text)
    nf = mf.read_network(text)
    assert _same(mf.to_model(nf), model)
    assert _same(mf.to_model(mf.network_from_yaml(mf.network_to_yaml(nf))), model)
    assert mf.network_form(model) is not None


def test_a_draft_session_has_nothing_to_translate():
    """A session saved with an incomplete model holds no model key."""
    text = config.session_to_yaml({"model_kind": "x"}, {})
    with pytest.raises(ValueError, match="holds no model"):
        mf.read_network(text)


# ------------------------------------------------------------------ same curve
def _filled(spec: MechanismSpec) -> MechanismSpec:
    """A template with every empty constant given a value (k⁰ fast, small k)."""
    species = tuple(replace(s, D_cm2_s=1e-5) if math.isnan(s.D_cm2_s) else s
                    for s in spec.species)  # fmt: skip
    transfers = tuple(
        replace(t, E0=0.1 * i) if math.isnan(t.E0) else t for i, t in enumerate(spec.transfers)
    )
    steps = []
    for c in spec.chemistry:
        c = replace(c, k=1e8 if c.kind == "protonation" else 1.0) if math.isnan(c.k) else c
        if c.pKa is not None and math.isnan(c.pKa):
            c = replace(c, pKa=6.0)
        if c.kb is not None and math.isnan(c.kb):  # DISP's B ⇌ C
            c = replace(c, kb=1.0)
        steps.append(c)
    return replace(spec, species=species, transfers=transfers, chemistry=tuple(steps))


def _through_the_file(spec):
    """from_mechanism, with the network written to a network file and read back."""
    nf = mf.network_from_yaml(mf.network_to_yaml(mf.translate(spec)))
    return nf.network, nf.values


def _cases():
    """(id, model, electrode, waveform) of every complete planar solution case."""
    out = []
    for ident, text in SOLUTION:
        data = yaml.safe_load(text)
        model = _legacy(text)
        if "fit" in data:
            cfg = config.from_yaml(text)
            electrode, wave = cfg.electrode, cfg.waveform
        else:
            electrode, wave = Electrode(), Waveform()
        spec = from_chemistry(model) if isinstance(model, Chemistry) else model
        if spec.missing() or engine.native_refusal(model, electrode, wave):
            continue
        out.append((ident, model, electrode, wave))
    for name, make in TEMPLATES.items():
        spec = _filled(make())
        assert not spec.missing(), name
        out.append((f"template {name}", spec, Electrode(), Waveform()))
    return out


CASES = _cases()


@pytest.mark.parametrize("model, electrode, wave", [c[1:] for c in CASES],
                         ids=[c[0] for c in CASES])  # fmt: skip
def test_the_network_through_its_file_simulates_the_same_curve(monkeypatch, model, electrode,
                                                               wave):  # fmt: skip
    """The core run from the network read back from its file gives the legacy path's
    curve bit for bit (the format loses nothing the core uses)."""
    before = engine.run(model, electrode, wave, numerics=NATIVE)
    monkeypatch.setattr(solution, "from_mechanism", _through_the_file)
    after = engine.run(model, electrode, wave, numerics=NATIVE)
    assert np.array_equal(before.current, after.current)
    assert np.array_equal(before.time, after.time)


def test_there_are_enough_simulated_cases():
    """Every complete file case and every template is simulated (not silently skipped)."""
    ids = [c[0] for c in CASES]
    assert "tests/fixtures/v1_0/fit_simple_ec.yaml" in ids
    assert "tests/fixtures/v1_0/fit_builder_ece.yaml" in ids
    assert sum(i.startswith("template") for i in ids) == len(TEMPLATES)


# ------------------------------------------------------------------ versioning
READERS = [config.from_yaml, config.read_session, config.mechanism_from_yaml,
           config.mixed_from_yaml, mf.read_network]  # fmt: skip
OLD = (ROOT / "tests" / "fixtures" / "v1_0" / "mechanism_ece.yaml").read_text(encoding="utf-8")


@pytest.mark.parametrize("reader", READERS, ids=lambda r: r.__name__)
def test_a_newer_schema_is_refused_by_every_reader(reader):
    """schema: 3 is a newer echem-lab's file: refused before anything else is read."""
    with pytest.raises(ValueError, match="schema must be one of 1, 2"):
        reader(OLD.replace("schema: 1", "schema: 3"))


def test_version_1_and_no_version_read_the_same():
    """A 1.x file (schema 1) and one without the key read as before."""
    spec = config.mechanism_from_yaml(OLD)
    bare = OLD.replace("schema: 1\n", "")
    assert _same(config.mechanism_from_yaml(bare), spec)
    assert _same(mf.read_network(bare), mf.read_network(OLD))


def test_the_readers_load_a_network_file():
    """The builder's and the
    Session loader's readers load it as its mechanism; a fit.yaml reader asks for its fit
    list, the mixed loader says what it is (tests/test_network_readers.py: the full set)."""
    text = mf.network_to_yaml(mf.read_network(OLD))
    spec = config.mechanism_from_yaml(OLD)
    assert mf._same(config.mechanism_from_yaml(text), spec)
    assert mf._same(config.read_session(text).model, spec)
    with pytest.raises(ValueError, match="lists no parameters to fit"):
        config.from_yaml(text)
    with pytest.raises(ValueError, match="reaction network"):
        config.mixed_from_yaml(text)


# ------------------------------------------------------------------ rate convention
def _dimer(k: float) -> MechanismSpec:
    """A + e ⇌ B, 2 B → B2 at k (1.x dimerization: k by dimer formation)."""
    spec = from_chemistry(Chemistry(D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5))
    species = (*spec.species, replace(spec.species[1], name="B2", c_mM=0.0))
    step = ChemicalStep("dimerization", ("Red",), ("B2",), k)
    return replace(spec, species=species, chemistry=(step,))


def test_old_dimerization_k_is_kept_as_the_iupac_rate():
    """v = k·c², dc_B/dt = −2k c_B² (1.x's k unchanged by the translator)."""
    nf = mf.translate(_dimer(3.0))
    assert nf.values["C1.k"] == 3.0
    comp = compile_network(nf.network, nf.values)
    c = np.array([0.0, 2.0, 0.0])  # mM = mol/m³
    src = comp.volume_source(c)
    k_si = 3.0 / 1e3  # M⁻¹ s⁻¹ → m³ mol⁻¹ s⁻¹
    assert src[1] == pytest.approx(-2 * k_si * 4.0, rel=1e-15)
    assert src[2] == pytest.approx(k_si * 4.0, rel=1e-15)


def test_a_loss_convention_file_is_converted_to_iupac():
    """k given by the loss of the first reactant: k/ν on reading (2 B → B2: halved); first
    order and k_b of a first-order product unchanged; the written file says IUPAC."""
    nf = mf.translate(_dimer(3.0))
    text = mf.network_to_yaml(nf).replace("rate_convention: IUPAC", "rate_convention: loss")
    got = mf.network_from_yaml(text)
    assert got.values["C1.k"] == 1.5
    assert "rate_convention: IUPAC" in mf.network_to_yaml(got)
    plain = mf.translate(TEMPLATES["ECE"]())
    text = mf.network_to_yaml(plain).replace("rate_convention: IUPAC", "rate_convention: loss")
    assert _same(mf.network_from_yaml(text).values, plain.values)


def test_a_loss_key_shared_across_stoichiometries_is_refused():
    """One k for a first-order and a dimerization step cannot be converted by one ν."""
    body = mf.network_body(mf.translate(_dimer(3.0)))
    extra = dict(body["reactions"][-1], label="C2", lhs={"Ox": 1}, rhs={"B2": 1})
    body["reactions"].append(extra)
    body["rate_convention"] = "loss"
    with pytest.raises(ValueError, match="different stoichiometry"):
        mf.network_from_body(body)


# ------------------------------------------------------------------ malformed files
@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda b: b.pop("rate_convention"), "rate_convention"),
        (lambda b: b.update(rate_convention="per_dimer"), "rate_convention"),
        (lambda b: b.update(colour="red"), "unknown keys"),
        (lambda b: b["species"][0].update(phase="gas"), "phase"),
        (lambda b: b["reactions"][0].update(law="tafel"), "law"),
        (lambda b: b["reactions"][0].update(lhs={"Q": 1}), "unknown species"),
        (lambda b: b["reactions"][0].update(electrons=-1), "whole number"),
        (lambda b: b["reactions"][0].update(colour=1), "unknown reaction keys"),
        (lambda b: b["values"].pop("ET1.E0"), "needs values"),
        (lambda b: b["values"].update({"ET1.E0": "0.1"}), "number or null"),
        (lambda b: b["species"].append(dict(b["species"][0])), "unique"),
    ],
)
def test_a_malformed_network_file_is_refused(edit, message):
    """Typos and impossible structure fail loudly, naming what is wrong."""
    body = mf.network_body(mf.read_network(OLD))
    edit(body)
    with pytest.raises(ValueError, match=message):
        mf.network_from_body(body)


def test_a_network_file_holds_schema_and_network_only():
    """Another top-level key is refused."""
    text = mf.network_to_yaml(mf.read_network(OLD)) + "fit: [ET1.E0]\n"
    with pytest.raises(ValueError, match="schema and network only"):
        mf.network_from_yaml(text)


# ------------------------------------------------------------------ translator edge cases
def _ece_text(**edit) -> str:
    """The ECE fixture with its C1 step edited (product, kind, ...)."""
    data = yaml.safe_load(OLD)
    data["mechanism"]["chemistry"][0].update(edit)
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


@pytest.mark.parametrize(
    "edit, message",
    [
        ({"products": ["TYPO"]}, "C1: unknown species 'TYPO'"),
        ({"kind": "first_ordr"}, "C1: unknown kind"),
        ({"reactants": ["B", "C"]}, "C1 \\(first_order\\): needs 1 reactant"),
        ({"pKa": 5.0, "active_form": "basic"}, "C1: active_form"),
    ],
)
def test_a_malformed_mechanism_is_refused_not_truncated(edit, message):
    """A step from_mechanism cannot build used to vanish from the
    network (ECE with a C1 product typo became EE); the translator now names it."""
    with pytest.raises(ValueError, match=message):
        mf.read_network(_ece_text(**edit))


def test_a_malformed_transfer_or_species_list_is_refused():
    """An ET to an unknown species, ox = red, n < 1, bad protons, Marcus with
    no k0, a repeated species. Built on the blank template: the shipped one carries a k0, and
    a Marcus transfer with a k0 is valid."""
    spec = blank(TEMPLATES["ECE"]())
    bad = [
        replace(spec, transfers=(replace(spec.transfers[0], red="Q"), spec.transfers[1])),
        replace(spec, transfers=(replace(spec.transfers[0], red="A"), spec.transfers[1])),
        replace(spec, transfers=(replace(spec.transfers[0], n=0), spec.transfers[1])),
        replace(spec, species=(*spec.species, spec.species[0])),
        # half or negative protons: int() rounded them, or wrote a file the reader refuses
        replace(spec, transfers=(replace(spec.transfers[0], protons=1.5), spec.transfers[1])),
        replace(spec, transfers=(replace(spec.transfers[0], protons=-1), spec.transfers[1])),
        # Marcus with no k0: from_mechanism wrote a marcus law the reader cannot take back
        replace(spec, transfers=(replace(spec.transfers[0], lambda_eV=1.0), spec.transfers[1])),
    ]
    for model in bad:
        with pytest.raises(ValueError, match="mechanism 'ECE' cannot be translated"):
            mf.translate(model)


def test_draft_constants_still_translate():
    """Empty (NaN) values and an empty pKa a cycle derives are drafts, not structure."""
    for name in TEMPLATES:
        mf.translate(blank(TEMPLATES[name]()))  # every blank template is a draft: no refusal


@pytest.mark.parametrize(
    "edit, message",
    [
        ({"mechanism": "ECC"}, "mechanism must be one of"),
        ({"kinetics": "butler-volmer"}, "kinetics must be one of"),
        ({"n": 0}, "n must be a whole number ≥ 1"),
    ],
)
def test_an_unsupported_simple_mode_selector_is_refused(edit, message):
    """`mechanism: ECC` silently became E, a misspelt kinetics
    Nernstian."""
    data = {"schema": 2, "chemistry": {"E0": 0.1, **edit}, "fit": ["E0"]}
    with pytest.raises(ValueError, match=message):
        mf.read_network(yaml.safe_dump(data))


def _reversible_body() -> dict:
    """A network body with one reversible step A ⇌ B (kf, kb)."""
    spec = TEMPLATES["ECE"]()
    c1 = replace(spec.chemistry[0], kind="reversible", k=2.0, kb=3.0)
    return mf.network_body(mf.translate(replace(spec, chemistry=(c1,))))


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda r: r["params"].update(k_b=r["params"].pop("kb")), "k_b.*did you mean 'kb'"),
        (lambda r: r["params"].pop("kf"), "needs kf"),
        (lambda r: r["params"].update(K="C1.kb"), "at most one of kb, pKa, K"),
        (lambda r: r["params"].update(gate_pKa="C1.kb"), "gate_pKa.*gate"),
        (lambda r: r.update(gate="base"), "gate.*gate_pKa"),
    ],
)
def test_law_parameters_are_checked_per_law(edit, message):
    """`k_b` for `kb` loaded and compiled with k_b = 0 (an
    irreversible step); unknown, missing and conflicting parameters are refused."""
    body = _reversible_body()
    edit(next(r for r in body["reactions"] if r["label"] == "C1"))
    with pytest.raises(ValueError, match=message):
        mf.network_from_body(body)


@pytest.mark.parametrize(
    "law, params, message",
    [
        ("bv", {"E0": "ET1.E0", "k0": "ET1.E0"}, "k0 and alpha together"),
        ("bv", {"E0": "ET1.E0", "lambda": "ET1.E0"}, "lambda"),
        ("marcus", {"E0": "ET1.E0", "k0": "ET1.E0"}, "needs lambda"),
        ("bv", {"k0": "ET1.E0", "alpha": "ET1.E0"}, "needs E0"),
    ],
)
def test_transfer_law_parameters_are_checked(law, params, message):
    """bv: E0, with k0 and alpha together or neither (Nernstian); marcus: E0, k0, lambda."""
    body = mf.network_body(mf.read_network(OLD))
    body["reactions"][0].update(law=law, params=params)
    with pytest.raises(ValueError, match=message):
        mf.network_from_body(body)


def test_reaction_labels_are_unique():
    """Two reactions sharing a label shared one metadata entry (the
    last pKa_ox won on rewrite); labels are now required and unique."""
    body = mf.network_body(mf.read_network(OLD))
    body["reactions"][1]["label"] = body["reactions"][0]["label"]
    with pytest.raises(ValueError, match="label ET1 is used twice"):
        mf.network_from_body(body)
    body = mf.network_body(mf.read_network(OLD))
    body["reactions"][0].pop("label")
    with pytest.raises(ValueError, match="needs a label"):
        mf.network_from_body(body)


def test_the_container_is_checked_before_its_model():
    """`session: 999` and two model keys in one file are refused as
    config.read_session and config.from_yaml refuse them."""
    data = yaml.safe_load(OLD)
    session = {"session": 999, "app": {}, "files": {}, **data}
    with pytest.raises(ValueError, match="session file is version 999"):
        mf.read_network(yaml.safe_dump(session))
    both = {**data, "chemistry": {"E0": 0.1}}
    with pytest.raises(ValueError, match="give one model"):
        mf.read_network(yaml.safe_dump(both))


def test_signed_zero_survives_a_second_write():
    """`amount: -0.0` was read back as 0.0 (`amount or 0.0`)."""
    spec = TEMPLATES["ECE"]()
    spec = replace(spec, species=(spec.species[0], replace(spec.species[1], c_mM=-0.0),
                                  *spec.species[2:]))  # fmt: skip
    once = mf.network_to_yaml(mf.translate(spec))
    assert mf.network_to_yaml(mf.network_from_yaml(once)) == once


# 17 significant digits: a %g or float32 writer would lose them.
PRECISE = (0.12345678901234567, 1.2345678901234567e-7, 9.8765432109876543e3)


def _precise_spec() -> MechanismSpec:
    """ECE with 17-digit constants and C1 a reversible B ⇌ C (k_f, k_b)."""
    e0, k0, k = PRECISE
    spec = TEMPLATES["ECE"]()
    t = replace(spec.transfers[0], E0=e0, k0_cm_s=k0, alpha=0.4321098765432109)
    species = tuple(replace(s, D_cm2_s=1.0000000000000002e-5) for s in spec.species)
    species = (replace(species[0], c_mM=0.30000000000000004), *species[1:])
    c = ChemicalStep("reversible", ("B",), ("C",), k, kb=2.7182818284590451)
    return replace(spec, species=species, transfers=(t, spec.transfers[1]), chemistry=(c,))


@pytest.mark.parametrize("constant", ["kb", "K", "pKa"])
def test_the_network_file_is_byte_stable_and_exact(constant):
    """Write → read → write is byte-equal; every 17-digit value
    comes back bit for bit, checked against fields written out here (not the adapter);
    kf/kb, K and pKa forms; the conserved total is unchanged."""
    nf = mf.translate(_precise_spec())
    if constant != "kb":  # the same step written with K or pKa (a network file's own forms)
        body = mf.network_body(nf)
        c1 = next(r for r in body["reactions"] if r["label"] == "C1")
        c1["params"] = {"kf": "C1.k", constant: f"C1.{constant}"}
        if constant == "pKa":
            c1["protons"] = 1
            body["pH"] = 7.0
        body["values"].pop("C1.kb")
        body["values"][f"C1.{constant}"] = 4.4408920985006262e-16 + 1.2345678901234567
        nf = mf.network_from_body(body)
    once = mf.network_to_yaml(nf)
    back = mf.network_from_yaml(once)
    assert mf.network_to_yaml(back) == once
    e0, k0, k = PRECISE
    assert back.values["ET1.E0"] == e0 and back.values["ET1.k0"] == k0
    assert back.values["ET1.alpha"] == 0.4321098765432109 and back.values["C1.k"] == k
    if constant == "kb":
        assert back.values["C1.kb"] == 2.7182818284590451
    else:
        assert back.values[f"C1.{constant}"] == 4.4408920985006262e-16 + 1.2345678901234567
    c1 = next(r for r in back.network.reactions if r.label == "C1")
    assert c1.lhs == (("B", 1),) and c1.rhs == (("C", 1),)
    assert c1.keys == ({"kf": "C1.k", "kb": "C1.kb"} if constant == "kb"
                       else {"kf": "C1.k", constant: f"C1.{constant}"})  # fmt: skip
    assert [s.D_cm2_s for s in back.network.species] == [1.0000000000000002e-5] * 4
    assert back.network.species[0].amount == 0.30000000000000004
    # one conserved total, A + B + C + D, equal to the written bulk of A
    L = compile_network(back.network, back.values).conservation
    c0 = np.array([s.amount for s in back.network.species])
    assert L.shape[0] == 1 and np.array_equal(np.abs(L[0]), np.ones(4))
    assert abs(L[0] @ c0) == 0.30000000000000004


def test_a_translated_ece_has_its_chemistry():
    """Independent of the adapter: the fixture's ECE has ET1, ET2 and C1 = B → C."""
    nf = mf.read_network(OLD)
    labels = [rx.label for rx in nf.network.reactions]
    assert sorted(labels) == ["C1", "ET1", "ET2"]
    c1 = next(rx for rx in nf.network.reactions if rx.label == "C1")
    assert (c1.lhs, c1.rhs, c1.law) == ((("B", 1),), (("C", 1),), "mass_action")
