"""
test_network_readers.py — every reader loads a network file.

A network file (`schema: 2` + `network`, model_file.network_to_yaml) and a fit.yaml or session
whose model is a `network` mapping load through every reader into the MechanismSpec the
network is (model_file.to_mechanism): config.from_yaml (fit_folder.py / batch), read_session
(the app's Session loader), mechanism_from_yaml (the builder's and the mixed form's
mechanism loaders), engine.as_spec and fit.py (a loaded NetworkFile). Each gives the model
the legacy file gives, field by field, and the same curve bit for bit. A network that is not
a mechanism (surface species, a K, a key two reactions share) is refused by name.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import yaml
from _drafts import blank
from test_model_file import CASES, SOLUTION, _legacy
from test_second_order_forms import STEPS, ee

from echemlab import config, engine, fit
from echemlab import model_file as mf
from echemlab.config import FitConfig, ReadSpec
from echemlab.elements import CellResistance
from echemlab.mechanism import (
    TEMPLATES,
    ChemicalStep,
    ElectronTransfer,
    MechanismSpec,
    SpeciesSpec,
    from_chemistry,
)
from echemlab.params import Chemistry, Electrode, Numerics, Waveform

NATIVE = Numerics(engine="native")


# ------------------------------------------------------------------ the models
def _ec(**kw) -> MechanismSpec:
    """A + e ⇌ B (k⁰ 0.01 cm/s), B → C at 1 s⁻¹: a complete planar first-order case."""
    species = (SpeciesSpec("A", 1e-5, 1.0), SpeciesSpec("B", 1e-5), SpeciesSpec("C", 1e-5))
    return MechanismSpec("EC", species, (ElectronTransfer("A", "B", 0.0, k0_cm_s=0.01),),
                         (ChemicalStep("first_order", ("B",), ("C",), 1.0),), **kw)  # fmt: skip


def _square() -> MechanismSpec:
    """A 1e⁻/1H⁺ square with gated and protonation steps, a Marcus transfer and pKa range."""
    species = tuple(SpeciesSpec(n, 1e-5, 1.0 if n in "AX" else 0.0) for n in "ABCDPXY")
    transfers = (
        ElectronTransfer("A", "B", 0.3, k0_cm_s=0.1, alpha=0.4, pKa_ox=3.0),
        ElectronTransfer("C", "D", 0.5, protons=1, pKa_red=11.0),
        ElectronTransfer("X", "Y", -0.2, k0_cm_s=0.01, lambda_eV=0.8),
    )
    chemistry = (
        ChemicalStep("protonation", ("B",), ("D",), 1e8, pKa=7.0, fast=True),
        ChemicalStep("first_order", ("D",), ("P",), 2.0, pKa=6.0, active_form="acid"),
        ChemicalStep("reversible", ("P",), ("C",), 3.0, kb=4.0),
    )
    return MechanismSpec("square", species, transfers, chemistry, pH=7.0, pH_ref=0.0,
                         notes="a note", reference="RHE")  # fmt: skip


# id → model: first order, second order (every form written), a cell behind R_u, and the
# settings that travel as meta
MODELS = {
    "first order": _ec(),
    "first order behind R_u": _ec(Ru_ohm=150.0),
    "square, Marcus, gates, fast, RHE": _square(),
    **{f"second order: {k}": ee(s) for k, s in STEPS.items()},
    "second order: dimerization one-way": ee(ChemicalStep("dimerization", ("B",), ("D",), 1e5)),
    "second order: dimerization to nothing": ee(ChemicalStep("dimerization", ("B",), (), 1e5)),
    "second order: A + B → C": ee(ChemicalStep("second_order", ("A", "C"), ("B",), 1e4)),
    **{f"template {k}": make() for k, make in TEMPLATES.items()},  # as shipped: complete
    **{f"draft {k}": blank(make()) for k, make in TEMPLATES.items()},  # NaN values
}


def _network_text(spec: MechanismSpec) -> str:
    """The network file of a mechanism."""
    return mf.network_to_yaml(mf.translate(spec))


def _fit_text(cfg: FitConfig) -> str:
    """cfg's fit.yaml with its mechanism given as the network (as a hand edit would)."""
    data = yaml.safe_load(config.to_yaml(cfg))
    model_key = next(k for k in config.MODEL_KEYS if k in data)
    body = mf.network_body(mf.translate(cfg.chemistry))
    data = {"schema": 2, "network": body, **{k: v for k, v in data.items()
                                              if k not in ("schema", model_key)}}  # fmt: skip
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


def _cfg(spec: MechanismSpec, **kw) -> FitConfig:
    """A fit.yaml around a mechanism: its D fitted, CV on a 1 mm² disc."""
    return FitConfig(spec, Electrode(area_mm2=1.0), Waveform(technique="CV"), ["D.all"], 20,
                     ReadSpec(), **kw)  # fmt: skip


# ------------------------------------------------------------------ readers
@pytest.mark.parametrize("spec", list(MODELS.values()), ids=list(MODELS))
def test_a_network_file_loads_in_every_mechanism_reader(spec):
    """mechanism_from_yaml (builder, mixed form), read_session (Session → Load) and
    model_file.read_network give the mechanism the network was written from."""
    text = _network_text(spec)
    assert "network:" in text and "mechanism:" not in text
    assert mf._same(config.mechanism_from_yaml(text), spec)
    sf = config.read_session(text)
    assert sf.kind == "mechanism" and mf._same(sf.model, spec)
    assert mf._same(mf.to_mechanism(mf.read_network(text)), spec)
    assert config.model_parts(yaml.safe_load(text))  # the app's comparison reads it too


@pytest.mark.parametrize("spec", list(MODELS.values())[:8], ids=list(MODELS)[:8])
def test_a_fit_yaml_and_a_session_holding_a_network_load(spec):
    """from_yaml (fit_folder.py) and read_session read a fit.yaml whose model is a network,
    and a session around it, as the fit.yaml with the mechanism."""
    cfg = _cfg(spec)
    text = _fit_text(cfg)
    assert config.from_yaml(text) == config.from_yaml(config.to_yaml(cfg))
    assert mf._same(config.from_yaml(text).chemistry, spec)
    sf = config.read_session(text)
    assert sf.kind == "fit" and mf._same(sf.model.chemistry, spec)
    session = text + yaml.safe_dump({"session": 1, "app": {"model_kind": "x"}, "files": {}})
    assert mf._same(config.from_yaml(session).chemistry, spec)
    assert mf._same(config.mechanism_from_yaml(session), spec)
    got = config.read_session(session)
    assert got.kind == "session" and "network" in got.config
    assert set(config.model_parts(got.config)) == {"network", "electrode", "waveform",
                                                   "numerics"}  # fmt: skip


def test_a_cell_behind_an_r_u_law_loads_with_its_network():
    """The cell's own record (an R_u law and R_p) stays beside the network in a fit.yaml."""
    cfg = _cfg(_ec(), resistance=CellResistance(R_p_ohm=1e5))
    cfg = replace(cfg, fit=["D.all", "Cdl_uF"])
    got = config.from_yaml(_fit_text(cfg))
    assert got.resistance == cfg.resistance and mf._same(got.chemistry, cfg.chemistry)


@pytest.mark.parametrize("spec", list(MODELS.values()), ids=list(MODELS))
def test_as_spec_and_fit_take_a_loaded_network(spec):
    """engine.as_spec, fit.fit_keys and fit.check_limits read a NetworkFile as its mechanism."""
    nf = mf.network_from_yaml(_network_text(spec))
    assert fit.fit_keys(nf) == fit.fit_keys(spec)
    assert fit.fit_keys(nf, "algebraic") == fit.fit_keys(spec, "algebraic")
    if spec.missing():
        return
    assert mf._same(engine.as_spec(nf), engine.as_spec(spec))
    key = "D.all"  # every case has one D (a cycle may fix an E⁰, never D)
    lim = {key: (1e-6, 1e-4)}
    assert fit.check_limits(nf, [key], lim) == fit.check_limits(spec, [key], lim)


COMPLETE = {k: v for k, v in MODELS.items() if not v.missing()}


def _slow(cases: dict) -> list:
    """pytest params of `cases`, the ones whose run takes ≥ 5 s here (second order, the
    square with its Marcus couple) marked slow."""
    slow = ("second", "square", "marcus")  # matched against the lowercased id
    return [
        pytest.param(v, id=k, marks=[pytest.mark.slow] if any(w in k.lower() for w in slow) else [])
        for k, v in cases.items()
    ]


@pytest.mark.parametrize("spec", _slow(COMPLETE))
def test_a_network_read_back_simulates_the_same_curve(spec):
    """The mechanism a network file loads into runs to the legacy model's curve, bit for bit."""
    back = config.mechanism_from_yaml(_network_text(spec))
    wave = Waveform(technique="CV", E_start=0.6, E_vertex=-0.6, scan_rate_V_s=0.1)
    before = engine.run(spec, Electrode(), wave, numerics=NATIVE)
    after = engine.run(back, Electrode(), wave, numerics=NATIVE)
    assert np.array_equal(before.current, after.current)
    assert np.array_equal(before.time, after.time)


@pytest.mark.parametrize("text", [t for _, t in SOLUTION], ids=[i for i, _ in SOLUTION])
def test_every_repository_solution_file_reads_back_through_its_network(text):
    """Every solution file of the repository (examples, 1.0 fixtures, the manual's blocks):
    its mechanism as a network file loads back to that mechanism."""
    model = _legacy(text)
    spec = model if isinstance(model, MechanismSpec) else from_chemistry(model)
    assert mf._same(config.mechanism_from_yaml(_network_text(spec)), spec)


def test_the_repository_cases_simulate_through_the_network_reader():
    """Every complete repository case (test_model_file.CASES) has a network that reads back."""
    assert CASES
    for _, model, _, _ in CASES:
        spec = model if isinstance(model, MechanismSpec) else from_chemistry(model)
        assert mf._same(config.mechanism_from_yaml(_network_text(spec)), spec)


# ------------------------------------------------------------------ refusals
def _body(spec=None) -> dict:
    """The network mapping of the EC case (or of spec)."""
    return mf.network_body(mf.translate(spec or _ec()))


def _text(body: dict) -> str:
    """A network file from its mapping."""
    return yaml.safe_dump({"schema": 2, "network": body}, sort_keys=False)


def test_a_surface_species_needs_its_phase():
    """An adsorbed or film species without its phase's laws (Γ_T...) is refused by name."""
    body = _body()
    body["species"][2]["phase"] = "ads"
    with pytest.raises(ValueError, match="`phases` entries"):
        config.mechanism_from_yaml(_text(body))


def test_a_key_shared_by_two_reactions_is_refused():
    """A mechanism holds one value per step: a shared k is not silently split in two."""
    spec = _ec()
    spec = replace(spec, chemistry=(*spec.chemistry,
                                    ChemicalStep("first_order", ("C",), ("A",), 1.0)))  # fmt: skip
    body = _body(spec)
    body["reactions"][2]["params"]["kf"] = "C1.k"
    del body["values"]["C2.k"]
    with pytest.raises(ValueError, match="C1.k is shared by two reactions"):
        config.mechanism_from_yaml(_text(body))


@pytest.mark.parametrize(
    "edit, message",
    [
        (lambda b: b["reactions"][1]["params"].update(K=b["reactions"][1]["params"].pop("kf")),
         "needs kf"),
        (lambda b: (b["reactions"][1].update(params={"kf": "C1.k", "K": "C1.K"}),
                    b["values"].update({"C1.K": 2.0})), "no chemical-step form"),
        (lambda b: b["reactions"][1].update(protons=2), "takes 2 H⁺"),
        (lambda b: b["reactions"][1].update(lhs={"B": 3}), "order 3"),
        (lambda b: b["reactions"][0].update(lhs={"A": 2}), "1 ox ⇌ 1 red"),
        (lambda b: b["reactions"][0].update(rhs={"B": 1, "C": 1}), "not one species"),
    ],
    ids=["unknown law key", "K", "two protons", "third order", "2 ox", "two reds"],
)  # fmt: skip
def test_a_network_without_a_mechanism_form_is_refused(edit, message):
    """Reactions a MechanismSpec has no field for are named, never read as something else."""
    body = _body()
    edit(body)
    with pytest.raises(ValueError, match=message):
        config.mechanism_from_yaml(_text(body))


def test_the_mixed_loader_says_a_network_is_a_mechanism():
    """The mixed form's loader names what a network is and where it loads."""
    with pytest.raises(ValueError, match="reaction network.*mechanism builder"):
        config.mixed_from_yaml(_network_text(_ec()))


def test_a_file_with_a_network_and_a_legacy_model_is_refused():
    """One model per file: a network beside a mechanism is ambiguous."""
    data = yaml.safe_load(config.to_yaml(_cfg(_ec())))
    data.pop("network", None)
    data["mechanism"] = config.mechanism_body(_ec())
    data["network"] = _body()
    text = yaml.safe_dump(data, sort_keys=False)
    for reader in (config.from_yaml, config.mechanism_from_yaml):
        with pytest.raises(ValueError, match="give one model"):
            reader(text)
    with pytest.raises(ValueError, match="give one model"):
        config.model_from_data(data)


def test_the_view_needs_nothing_the_network_does_not_hold():
    """to_mechanism names a network without labels' meta by its defaults (no name: network)."""
    body = _body()
    del body["name"]
    spec = config.mechanism_from_yaml(_text(body))
    assert spec.name == "network" and spec.Ru_ohm == 0.0 and spec.reference is None
    assert math.isnan(mf.to_mechanism(mf.network_from_body(_body(blank(TEMPLATES["ECE"]())))
                                      ).species[1].D_cm2_s)  # fmt: skip


# ------------------------------------------------------------------ the writer
def _released() -> MechanismSpec:
    """P/Q in solution, empty bulk, electro-inactive in the window: what a layer releases."""
    species = (SpeciesSpec("P", 1e-5, 0.0), SpeciesSpec("Q", 1e-5, 0.0))
    return MechanismSpec("released P", species, (ElectronTransfer("P", "Q", -0.8),))


def _surface_kinds() -> dict:
    """Surface, film and mixed kinds, each with what its laws carry (Frumkin,
    dispersion, Marcus, a chain, the square, film transport, exchanges, dissolutions) and
    the cell around them (R_u, a CPE, an R_u law)."""
    from echemlab.background import CPE
    from echemlab.mixed import Dissolution, Exchange, MixedModel
    from echemlab.surface import SurfaceCouple, SurfaceModel, SurfaceSquare

    def layer(**kw) -> SurfaceModel:
        return SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=5.0),), Gamma_mol_cm2=2e-10,
                            **kw)  # fmt: skip

    nernst = SurfaceModel(couples=(SurfaceCouple(E0=0.2),), Gamma_mol_cm2=1e-10)
    square = SurfaceModel(
        couples=(SurfaceCouple(E0=0.15, ks_s=40.0, alpha=0.55),), Gamma_mol_cm2=2e-10,
        square=SurfaceSquare(pH=6.5, pKa_ox=4.5, pKa_red=8.5, ks_s=30.0, kH_ox=1e9, kH_red=1e9),
    )  # fmt: skip
    film = SurfaceModel(tau_film_s=0.5, Gamma_mol_cm2=3e-9)
    quiet = from_chemistry(Chemistry(E0=-2.0, c_ox_mM=1e-9, kinetics="butler_volmer",
                                     k0_cm_s=1e-7))  # fmt: skip
    sigmoid = CellResistance("sigmoid", 300.0, 150.0, E_s_V=0.0, w_V=0.02)
    cpe = {"capacitance": CPE(alpha=0.85)}
    release = (Exchange(1, "P", 0.0, 0.01),)
    salt = Dissolution(0, "P", 1e-3, kind="ksp", Ksp=1e-10, counter_mM=100.0, nu=2,
                       reprecipitate=True)  # fmt: skip
    return {
        "surface layer": (layer(), ["ET1.E0"], {}),
        "surface layer, Nernstian, notes, RHE, 37 °C": (
            replace(nernst, notes={"source": "a note"}, reference="RHE", T_K=310.15),
            ["S.Gamma"], {}),
        "surface Frumkin": (replace(nernst, lam=1.0, beta=0.25), ["S.beta"], {}),
        "surface Frumkin phase": (layer(lam=7.0), ["S.lambda"], {}),
        "surface dispersion": (layer(sigma_E0_V=0.05), ["S.sigma_E0"], {}),
        "surface Marcus": (SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=10.0,
                                                               lambda_eV=0.8),)),
                           ["ET1.lambda_eV"], {}),
        "surface chain": (SurfaceModel(couples=(SurfaceCouple(0.3, ks_s=50.0),
                                                SurfaceCouple(0.6, n=2, ks_s=20.0, alpha=0.4))),
                          ["ET2.E0"], {}),
        "surface square": (replace(square, reference="RHE"), ["SQ.pKa_ox"], {}),
        "surface square, reversible": (
            replace(nernst, square=SurfaceSquare(pH=5.0)), ["ET1.E0"], {}),
        "surface film": (film, ["S.Gamma"], {}),
        "surface film, kinetic": (replace(film, couples=(SurfaceCouple(0.2, ks_s=30.0),)),
                                  ["ET1.ks"], {}),
        "surface film, D(θ)": (replace(film, tau_ratio=2.0), ["S.tau_film"], {}),
        "cell: surface behind R_u with a CPE": (
            layer(Ru_ohm=50.0), ["S.Ru_ohm", "Cdl_uF"], cpe),
        "cell: surface, R_u law": (layer(), ["Cdl_uF", "Ru.w"], {"resistance": sigmoid}),
        "mixed": (MixedModel(quiet, layer()), ["Cdl_uF"], {}),
        "mixed: layer releases": (MixedModel(_released(), nernst, release),
                                  ["X1.k_des"], {}),
        "mixed: uptake onto Γ_max": (
            MixedModel(_released(), nernst, (Exchange(1, "P", 1e3, 0.1),), 2e-10),
            ["X1.k_ads", "S.Gamma_max"], {}),
        "mixed: Frumkin layer releases": (
            MixedModel(_released(), layer(lam=1.0), release), ["ads.S.lambda"], {}),
        "mixed: square releases HOx": (
            MixedModel(_released(), square, (Exchange(3, "P", 0.0, 0.5),)), ["X1.k_des"], {}),
        "mixed: film releases": (MixedModel(_released(), replace(film, couples=nernst.couples),
                                            release), ["ads.S.tau_film"], {}),
        "mixed: film dissolves": (
            MixedModel(_released(), replace(film, couples=nernst.couples),
                       (Dissolution(0, "P", 1e-3, S0_mM=0.005),)), ["X1.k_dis", "X1.S0"], {}),
        "mixed: salt dissolves and regrows": (MixedModel(_released(), nernst, (salt,)),
                                              ["X1.Ksp"], {}),
        "cell: mixed behind R_u with a CPE": (
            MixedModel(_released(), nernst, release, Ru_ohm=30.0), ["S.Ru_ohm", "Cdl_uF"], cpe),
        "cell: mixed, R_u law": (MixedModel(_released(), nernst, release),
                                 ["Cdl_uF", "Ru.w"], {"resistance": sigmoid}),
    }  # fmt: skip


def _kinds() -> dict:
    """Every model kind the writer saves: (model, fit names, FitConfig extras)."""
    sigmoid = CellResistance("sigmoid", 300.0, 150.0, E_s_V=0.0, w_V=0.02)
    return {
        "solution first order": (_ec(), ["D.all"], {}),
        "solution second order": (ee(STEPS["comproportionation"]), ["D.all"], {}),
        "solution second order, two products": (ee(STEPS["two products"]), ["D.all"], {}),
        "solution, gates, fast, Marcus, RHE": (_square(), ["D.all"], {}),
        "cell: model R_u": (_ec(Ru_ohm=150.0), ["D.all", "Cdl_uF"], {}),
        "cell: R_u law": (_ec(), ["D.all", "Cdl_uF", "Ru.w"], {"resistance": sigmoid}),
        **_surface_kinds(),
        **_simple_kinds(),
    }


def _simple_kinds() -> dict:
    """Simple E/EC/EC′ mode, each kinetics, an oxidation (EC′ from Red), n = 2, every
    unused value away from its default (so a dropped one shows), and the cell around it (R_u,
    an R_u law, a CPE)."""
    from echemlab.background import CPE

    sigmoid = CellResistance("sigmoid", 300.0, 150.0, E_s_V=0.0, w_V=0.02)
    odd = {"k0_cm_s": 0.037, "alpha": 0.43, "lambda_eV": 0.61, "k_chem_s": 7.5}
    base = {"E0": 0.12, "D_ox_cm2_s": 8e-6, "D_red_cm2_s": 6e-6, **odd}

    def chem(**kw) -> Chemistry:
        return Chemistry(**{**base, **kw})

    return {
        "simple E, Nernstian": (chem(), ["E0", "D_cm2_s"], {}),
        "simple E, Butler–Volmer": (chem(kinetics="butler_volmer"), ["E0", "k0_cm_s", "alpha"],
                                    {}),
        "simple E, Marcus": (chem(kinetics="marcus"), ["k0_cm_s", "lambda_eV"], {}),
        "simple EC, Butler–Volmer": (chem(kinetics="butler_volmer", mechanism="EC"),
                                     ["k0_cm_s", "k_chem_s"], {}),
        "simple EC′ from Red, Nernstian": (chem(mechanism="EC'", c_ox_mM=0.0, c_red_mM=2.0),
                                           ["k_chem_s"], {}),
        "simple EC, n = 2, Nernstian": (
            chem(mechanism="EC", n=2), ["E0", "k_chem_s"], {}),
        "simple cell: model R_u": (chem(kinetics="butler_volmer", Ru_ohm=120.0),
                                   ["k0_cm_s", "Ru_ohm", "Cdl_uF"], {}),
        "simple cell: R_u law": (chem(kinetics="butler_volmer"), ["k0_cm_s", "Cdl_uF", "Ru.w"],
                                 {"resistance": sigmoid}),
        "simple cell: CPE": (chem(kinetics="butler_volmer", mechanism="EC"),
                             ["k0_cm_s", "Cdl_uF"], {"capacitance": CPE(alpha=0.85)}),
    }  # fmt: skip


KINDS = _kinds()
MECHANISM_KINDS = {k for k, (m, _, _) in KINDS.items() if isinstance(m, MechanismSpec)}
MIXED_KINDS = {k for k, (m, _, _) in KINDS.items() if type(m).__name__ == "MixedModel"}
SIMPLE_KINDS = {k for k, (m, _, _) in KINDS.items() if isinstance(m, Chemistry)}
SURFACE_KINDS = set(KINDS) - MECHANISM_KINDS - MIXED_KINDS - SIMPLE_KINDS


def _kind_cfg(kind: str) -> FitConfig:
    """The fit.yaml of a kind (CV, 1 mm² disc)."""
    model, names, extra = KINDS[kind]
    return replace(_cfg(model), fit=names, **extra)


@pytest.mark.parametrize("kind", list(KINDS))
def test_the_writer_saves_each_kind_and_every_reader_loads_it_back(kind):
    """The round-trip matrix: fit.yaml, session and model file, written, then read by every
    reader, give the same model (field by field) and the same fit.yaml back byte for byte.
    Every kind is written as its network: solution mechanisms (first and second order, a
    cell behind R_u) and surface layers, films and mixed models (their
    laws, the cell's R_u, a CPE and an R_u law beside them) and simple mode."""
    cfg = _kind_cfg(kind)
    text = config.to_yaml(cfg)
    data = yaml.safe_load(text)
    written = next(k for k in config.MODEL_KEYS if k in data)
    assert written == "network"
    back = config.from_yaml(text)
    assert back == cfg and mf._same(back.chemistry, cfg.chemistry)
    assert config.to_yaml(back) == text  # byte-stable
    assert config.read_session(text).model == cfg
    session = config.session_to_yaml({"model_kind": "x"}, {}, cfg)
    assert written in yaml.safe_load(session)
    assert config.from_yaml(session) == cfg
    assert config.read_session(session).kind == "session"
    assert config.model_parts(yaml.safe_load(session)) == config.model_parts(data)
    nf = mf.read_network(text)
    assert fit.fit_keys(nf) == fit.fit_keys(cfg.chemistry)
    assert mf._same(mf.to_model(nf), cfg.chemistry)
    if kind in MIXED_KINDS:  # the mixed form's loader and Save mixed model
        model_text = config.mixed_to_yaml(cfg.chemistry)
        assert "network:" in model_text
        for t in (model_text, text, session):
            assert mf._same(config.mixed_from_yaml(t), cfg.chemistry)
        got = config.read_session(model_text)
        assert got.kind == "mixed" and mf._same(got.model, cfg.chemistry)
        assert config.mixed_to_yaml(config.mixed_from_yaml(model_text)) == model_text
    if kind not in MECHANISM_KINDS:
        return
    spec = cfg.chemistry
    model_text = config.mechanism_to_yaml(spec)
    assert "network:" in model_text
    for reader in (config.mechanism_from_yaml, lambda t: mf.to_mechanism(mf.read_network(t))):
        assert mf._same(reader(model_text), spec)
        assert mf._same(reader(text), spec)
    assert mf._same(config.read_session(model_text).model, spec)
    assert mf._same(config.read_session(text).model.chemistry, spec)
    assert mf._same(config.mechanism_from_yaml(session), spec)
    assert mf._same(engine.as_spec(nf), engine.as_spec(spec))


@pytest.mark.parametrize("kind", _slow({k: k for k in sorted(MECHANISM_KINDS)}))
def test_a_written_network_simulates_the_same_curve_through_each_reader(kind):
    """The curve of the model each reader loads from the written files is the curve of the
    model written, bit for bit (behind R_u too)."""
    cfg = _kind_cfg(kind)
    wave = Waveform(technique="CV", E_start=0.6, E_vertex=-0.6, scan_rate_V_s=0.1)
    text, model_text = config.to_yaml(cfg), config.mechanism_to_yaml(cfg.chemistry)
    loaded = [config.from_yaml(text).chemistry, config.read_session(text).model.chemistry,
              config.mechanism_from_yaml(model_text), config.read_session(model_text).model,
              engine.as_spec(mf.read_network(text))]  # fmt: skip

    def curve(model):
        sim = engine.run(model, Electrode(), wave, numerics=NATIVE, Cdl_F=1e-6)
        return sim.time, sim.current

    t0, i0 = curve(cfg.chemistry)
    for model in loaded:
        t, i = curve(model)
        assert np.array_equal(t, t0) and np.array_equal(i, i0)


@pytest.mark.parametrize(
    "spec, why",
    [
        (ee(ChemicalStep("second_order", ("B", "B"), ("D",), 1e5)), "A + A: a dimerization"),
        (replace(_ec(), transfers=(ElectronTransfer("A", "B", 0.0, alpha=0.3),)),
         "α of a Nernstian transfer"),
        (replace(_ec(), chemistry=(ChemicalStep("first_order", ("B",), ("C",), 1.0, kb=2.0),)),
         "k_b on a first-order step"),
        (replace(_ec(), chemistry=(ChemicalStep("reversible", ("B",), ("C",), 1.0),)),
         "a draft k_b (None)"),
        (replace(_ec(), chemistry=(ChemicalStep("first_order", ("B",), ("X",), 1.0),)),
         "a step naming an unknown species"),
    ],
    ids=["A + A", "dormant alpha", "first-order kb", "draft kb", "draft structure"],
)  # fmt: skip
def test_a_mechanism_its_network_cannot_hold_exactly_stays_legacy(spec, why):
    """The writer writes a network only when it reads back to the very mechanism: these
    lose something in the network, so their files stay legacy and reload unchanged."""
    assert mf.network_form(spec) is None, why
    text = config.mechanism_to_yaml(spec)
    assert "mechanism:" in text and "network:" not in text
    assert mf._same(config.mechanism_from_yaml(text), spec)
    fit_text = config.to_yaml(replace(_cfg(spec), fit=["Cdl_uF"]))
    assert "\nmechanism:\n" in fit_text


# ------------------------------------------------------------------ simple mode
@pytest.mark.parametrize("kind", sorted(SIMPLE_KINDS))
def test_a_simple_mode_network_loads_back_into_the_simple_form(kind):
    """Simple mode is written as its network marked `simple`, holding the form's
    selectors and every value it keeps unused; each reader gives the Chemistry back (not a
    builder mechanism), its fit names are the form's, and the runners take the mechanism
    from_chemistry makes of it. The builder's and the mixed form's loaders, and Session →
    Load of the network alone, name it as the simple form."""
    cfg = _kind_cfg(kind)
    chem = cfg.chemistry
    text = config.to_yaml(cfg)
    body = yaml.safe_load(text)["network"]
    unused = {f for f, used in mf.SIMPLE_UNUSED.items() if used(chem.kinetics, chem.mechanism)}
    assert body["simple"] == {"mechanism": chem.mechanism, "kinetics": chem.kinetics,
                              **{f: getattr(chem, f) for f in unused}}  # fmt: skip
    for loaded in (
        config.from_yaml(text).chemistry,
        config.read_session(text).model.chemistry,
        mf.to_model(mf.read_network(text)),
        mf.as_model(mf.read_network(text)),
    ):
        assert type(loaded) is Chemistry and mf._same(loaded, chem)
    nf = mf.read_network(text)
    assert fit.fit_keys(nf) == list(fit.FITTABLE)
    assert mf._same(mf.to_mechanism(nf), from_chemistry(chem))
    assert mf._same(engine.as_spec(nf), engine.as_spec(chem))
    alone = mf.network_to_yaml(nf)
    assert "simple E/EC/EC′ form" in alone and mf._same(mf.to_model(mf.network_from_yaml(alone)),
                                                         chem)  # fmt: skip
    for reader, what in ((config.mechanism_from_yaml, "mechanism"),
                         (config.mixed_from_yaml, "mixed")):  # fmt: skip
        with pytest.raises(ValueError, match="simple E/EC/EC′ form"):
            reader(text)
        with pytest.raises(ValueError, match="simple E/EC/EC′ form"):
            reader(alone)
    with pytest.raises(ValueError, match="simple E/EC/EC′ form alone"):
        config.read_session(alone)


def _simple_body(**chem) -> dict:
    """The network mapping of a simple-mode model."""
    return mf.network_body(mf.translate(Chemistry(**chem)))


def _simple_fit(body: dict) -> str:
    """A fit.yaml (E0 fitted) whose model is `body` (a hand edit)."""
    data = yaml.safe_load(config.to_yaml(replace(_cfg(_ec()), chemistry=Chemistry(),
                                                 fit=["E0"])))  # fmt: skip
    data["network"] = body
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


def _edit(body: dict, path: str, value) -> dict:
    """body with the entry at a dotted path set (or removed, value ...)."""
    import copy

    body = copy.deepcopy(body)
    *head, last = path.split("/")
    node = body
    for k in head:
        node = node[int(k)] if isinstance(node, list) else node[k]
    if value is ...:
        del node[last]
    else:
        node[last] = value
    return body


@pytest.mark.parametrize(
    "chem, path, value, message",
    [
        ({}, "simple/mechanism", "ECC", "mechanism must be one of"),
        ({}, "simple/kinetics", "butler-volmer", "kinetics must be one of"),
        ({}, "simple/kinetics", ..., "kinetics must be one of"),
        # a value the network holds, given again in the block: two places for one number
        ({"kinetics": "butler_volmer"}, "simple/k0_cm_s", 0.02, "not values a butler_volmer"),
        ({}, "simple/k0_cms", 0.02, "not values a nernst"),  # a typo is named
        # the selectors against the network: BV's k0 and α on a couple called Nernstian
        ({"kinetics": "butler_volmer"}, "simple/kinetics", "nernst", "ET1 is not as it"),
        ({}, "simple/mechanism", "EC", "not values a nernst EC"),  # E's k_c is not EC's
        ({"mechanism": "EC"}, "simple/mechanism", "EC'", "species"),  # EC′ has no P
        ({"mechanism": "EC"}, "species/2/D_cm2_s", 1e-5, "species"),  # P's D is Red's
        ({}, "name", "my couple", "settings"),
        ({}, "notes", "a note", "settings"),
        ({}, "pH", 7.0, "pH"),
        ({}, "simple", [1, 2], "simple must be a mapping"),
    ],
)
def test_a_simple_mode_network_that_is_not_exactly_the_forms_is_refused(chem, path, value,
                                                                         message):  # fmt: skip
    """The rule for the simple form: a network loads as the Chemistry only when it is
    exactly what that Chemistry writes; anything else is refused by name (never read as
    another model)."""
    text = _simple_fit(_edit(_simple_body(**chem), path, value))
    with pytest.raises(ValueError, match=message):
        config.from_yaml(text)
    with pytest.raises(ValueError, match=message):
        mf.to_model(mf.read_network(text))


def test_a_simple_mode_network_may_leave_out_unused_values():
    """An unused value left out of `simple` is the form's default (a hand-written file need
    not list them); a re-sorted file loads too."""
    body = _simple_body(k0_cm_s=0.05, kinetics="nernst")
    full = config.from_yaml(_simple_fit(body)).chemistry
    assert full.k0_cm_s == 0.05
    short = _edit(body, "simple/k0_cm_s", ...)
    assert config.from_yaml(_simple_fit(short)).chemistry == replace(full, k0_cm_s=0.01)
    resorted = {k: body[k] for k in reversed(body)}
    resorted["simple"] = {k: body["simple"][k] for k in reversed(body["simple"])}
    assert config.from_yaml(_simple_fit(resorted)).chemistry == full


def test_a_simple_mode_network_without_the_mark_is_a_builder_mechanism():
    """Without `simple` the same network is the mechanism from_chemistry makes (the
    reading as a mechanism): the mark is what restores the simple form."""
    body = _edit(_simple_body(kinetics="butler_volmer"), "simple", ...)
    model = mf.to_model(mf.network_from_body(body))
    assert isinstance(model, MechanismSpec)
    with pytest.raises(ValueError, match="cannot fit \\['E0'\\] in this mechanism"):
        config.from_yaml(_simple_fit(body))  # nor do the form's fit names apply
    assert mf._same(model, from_chemistry(Chemistry(kinetics="butler_volmer")))


@pytest.mark.parametrize(
    "chem, why",
    [
        (Chemistry(Ru_ohm=None), "a null R_u reads back as 0"),
        (Chemistry(mechanism="ECC"), "an unknown mechanism (translate refuses it)"),
    ],
)
def test_a_simple_model_its_network_cannot_hold_exactly_stays_legacy(chem, why):
    """network_form is None, so to_yaml keeps the `chemistry:` body: no file is written that
    reads back to another model."""
    assert mf.network_form(chem) is None, why
    text = config.to_yaml(replace(_cfg(_ec()), chemistry=chem, fit=["E0"]))
    assert "\nchemistry:\n" in text and "\nnetwork:\n" not in text


def test_simple_mode_legacy_files_load_as_before():
    """A `chemistry:` file (1.0 fixture, the SWV example as 2.0 wrote it) loads to the very
    Chemistry the legacy reader gives, and saved again is its network."""
    for path in (ROOT / "tests" / "fixtures" / "v1_0" / "fit_simple_ec.yaml",
                 LEGACY_EXAMPLES / "synthetic_swv.yaml"):  # fmt: skip
        text = path.read_text(encoding="utf-8")
        data = yaml.safe_load(text)
        legacy = config._build(Chemistry, data["chemistry"])
        cfg = config.from_yaml(text)
        assert type(cfg.chemistry) is Chemistry and cfg.chemistry == legacy
        again = config.to_yaml(cfg)
        assert "simple" in yaml.safe_load(again)["network"]
        assert config.from_yaml(again) == cfg
        assert config.from_yaml(config.legacy_to_yaml(cfg)) == cfg


SIMPLE_CURVES = [
    "simple E, Butler–Volmer",
    "simple EC, Butler–Volmer",
    "simple EC′ from Red, Nernstian",
    "simple E, Marcus",
    "simple cell: model R_u",
]


@pytest.mark.slow
@pytest.mark.parametrize("kind", SIMPLE_CURVES)
def test_a_written_simple_network_simulates_the_same_curve_through_each_reader(kind):
    """The simple-mode model each reader loads from the written fit.yaml and session (and
    engine.as_spec from the network) runs to the written model's curve, bit for bit."""
    cfg = _kind_cfg(kind)
    text = config.to_yaml(cfg)
    session = config.session_to_yaml({"model_kind": "x"}, {}, cfg)
    loaded = [config.from_yaml(text).chemistry, config.read_session(text).model.chemistry,
              config.from_yaml(session).chemistry, mf.to_model(mf.read_network(text)),
              engine.as_spec(mf.read_network(text))]  # fmt: skip
    wave = Waveform(technique="CV", E_start=0.6, E_vertex=-0.4, scan_rate_V_s=0.1)

    def curve(model):
        sim = engine.run(model, Electrode(), wave, numerics=NATIVE, Cdl_F=1e-6)
        return sim.time, sim.current

    t0, i0 = curve(cfg.chemistry)
    for model in loaded:
        t, i = curve(model)
        assert np.array_equal(t, t0) and np.array_equal(i, i0)


@pytest.mark.slow
def test_the_app_saves_and_loads_a_network(monkeypatch):
    """The app: a network file loads through Session → Load and the builder's own loader
    into Custom with its mechanism; Save mechanism and Save session write the network; the
    saved session reloads with no difference reported."""
    from test_app import capture_downloads
    from test_session import SAVE, _app, _load

    from app_parts.common import CUSTOM

    spec = _ec()
    text = _network_text(spec)
    downloads = capture_downloads(monkeypatch)
    at = _load(_app(), "net.yaml", text)
    assert not at.exception and not at.sidebar.error
    assert at.sidebar.selectbox(key="sol_mechanism").value == CUSTOM
    assert mf._same(at.session_state["tpl"], spec)
    assert "network:" in downloads["Save mechanism (.yaml)"]
    session = downloads[SAVE]
    assert "network" in yaml.safe_load(session)
    again = _load(_app(), "s.yaml", session)
    assert not again.exception and not again.sidebar.error
    assert not [w for w in again.sidebar.warning if "differ" in w.value]
    assert mf._same(again.session_state["tpl"], spec)
    fresh = _app()
    fresh.sidebar.selectbox(key="sol_mechanism").set_value(CUSTOM).run()
    fresh.file_uploader(key="mech_upload").set_value(
        [("net.yaml", text.encode(), "application/x-yaml")]
    ).run()
    assert not fresh.exception
    assert mf._same(fresh.session_state["tpl"], spec)


# ------------------------------------------------------------------ mechanism round-trip edge cases
def _gated_protonation() -> dict:
    """The square's body with its protonation step given a gate as well."""
    body = _body(_square())
    rx = next(r for r in body["reactions"] if r["protons"] == 1 and r["electrons"] == 0)
    rx["gate"] = "base"
    rx["params"]["gate_pKa"] = "C1.gate"
    body["values"]["C1.gate"] = 9.0
    return body


@pytest.mark.parametrize(
    "edit",
    [
        lambda b: b.update(_gated_protonation()),
        lambda b: b["values"].update({"ET1.k0": None}),
        lambda b: (b["reactions"][0]["params"].update(E0="potential"),
                   b["values"].update(potential=b["values"].pop("ET1.E0"))),
        lambda b: (b["reactions"][1]["params"].update(kb="C1.k"),),
        lambda b: b["reactions"][1].update(rhs={"C": 1, "A": 1}),
        lambda b: b["reactions"].reverse(),
        lambda b: b["reactions"][1].update(label="decay"),
    ],
    ids=["gated protonation", "k0 null", "renamed key", "kf and kb one key",
         "A to two products", "chemistry before transfers", "label not C1"],
)  # fmt: skip
def test_a_network_that_is_not_exactly_a_mechanisms_is_refused(edit):
    """A network loads only if it is the very network of the
    mechanism read from it (to_mechanism is translate's inverse); else a named ValueError,
    never a model with other physics or other fit keys."""
    body = _body()
    edit(body)
    with pytest.raises(ValueError, match="network"):
        config.mechanism_from_yaml(_text(body))


def test_a_resolved_copy_is_not_written_as_a_network():
    """A copy resolved at a pH remembers its original, which a file
    does not hold; it stays legacy (as 2.0 wrote it), its original is written as a network."""
    spec = replace(_ec(), pH=7.0, transfers=(ElectronTransfer("A", "B", 0.0, k0_cm_s=0.01,
                                                                 protons=1),))  # fmt: skip
    assert mf.network_form(spec) is not None
    assert mf.network_form(spec.at_pH()) is None


def test_exactness_keeps_sequence_types_and_integer_precision():
    """A list is not the tuple read back; 2**53 + 1 is not 2**53."""
    spec = _ec()
    assert mf.network_form(replace(spec, species=list(spec.species))) is None
    big = replace(spec, transfers=(replace(spec.transfers[0], E0=2**53 + 1),))
    assert mf.network_form(big) is None
    assert mf._same(1, 1.0) and not mf._same(0.0, -0.0) and mf._same(math.nan, math.nan)


def test_a_malformed_network_file_object_is_a_value_error():
    """A missing value is a ValueError, as a bad file; a null R_u loads
    as written, as from a legacy file, for the builder to name (test_app)."""
    body = _body()
    body["Ru_ohm"] = None  # loaded as written; the builder names it (test_app)
    assert config.mechanism_from_yaml(_text(body)).Ru_ohm is None
    nf = mf.translate(_ec())
    del nf.values["ET1.E0"]
    with pytest.raises(ValueError, match="network"):
        mf.to_mechanism(nf)


def test_a_network_file_re_sorted_by_hand_still_loads():
    """Mappings (params, values) in another order are the same file."""
    spec = _square()
    text = _network_text(spec)
    resorted = yaml.safe_dump(yaml.safe_load(text))  # every mapping's keys sorted
    assert resorted != text
    assert mf._same(config.mechanism_from_yaml(resorted), spec)


def test_an_old_softpotato_fit_yaml_is_rewritten_as_a_network_on_auto():
    """A fit.yaml naming the retired Soft Potato engine loads as "auto", and the
    network writer saves it with that engine, never "softpotato"."""
    data = yaml.safe_load(config.to_yaml(_cfg(_ec())))
    data.pop("network")
    data["mechanism"] = config.mechanism_body(_ec())
    data["numerics"]["engine"] = "softpotato"
    cfg = config.from_yaml(yaml.safe_dump(data, sort_keys=False))
    assert cfg.numerics.engine == "auto"
    text = config.to_yaml(cfg)
    assert "network" in yaml.safe_load(text) and "softpotato" not in text
    assert yaml.safe_load(text)["numerics"]["engine"] == "auto"
    assert mf._same(config.from_yaml(text).chemistry, _ec())


def test_the_gallery_09_file_as_2_0_wrote_it_still_loads_to_the_same_fit():
    """The surface gallery's 09_dissolved is a solution mechanism, so make_gallery.py
    writes its network. The file as echem-lab 2.0 once wrote it
    (`mechanism:`, kept in tests/fixtures/v2_0) loads to the same fit configuration."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    old = root / "tests" / "fixtures" / "v2_0" / "gallery_09_dissolved_mechanism.yaml"
    new = root / "examples" / "surface_model_gallery" / "models" / "09_dissolved" / "fit.yaml"
    assert "\nmechanism:\n" in old.read_text(encoding="utf-8") and "\nnetwork:\n" in new.read_text(
        encoding="utf-8"
    )
    assert config.from_yaml(old.read_text(encoding="utf-8")) == config.from_yaml(
        new.read_text(encoding="utf-8")
    )
    # saved again, the old file is written as the new one's network
    assert config.to_yaml(config.from_yaml(old.read_text(encoding="utf-8"))) in new.read_text(
        encoding="utf-8"
    )


# ------------------------------------------------------------------ surface, film, mixed
ROOT = __import__("pathlib").Path(__file__).resolve().parents[1]
LEGACY_EXAMPLES = ROOT / "tests" / "fixtures" / "v2_0" / "legacy_examples"


def _example_of(fixture) -> object:
    """The committed example a legacy_examples fixture was copied from."""
    name = fixture.stem
    if name.startswith("gallery_"):
        slug = name.removeprefix("gallery_")
        return ROOT / "examples" / "surface_model_gallery" / "models" / slug / "fit.yaml"
    return ROOT / "examples" / name / "fit.yaml"


@pytest.mark.parametrize("old", sorted(LEGACY_EXAMPLES.glob("*.yaml")), ids=lambda p: p.stem)
def test_an_example_as_2_0_wrote_it_still_loads_to_the_same_fit(old):
    """The surface gallery's 01–08b and the synthetic surface and mixed series are written by
    their scripts as networks. Each file as echem-lab 2.0 once wrote it
    (`surface:` or `mixed:`, kept in tests/fixtures/v2_0/legacy_examples) loads to the same
    fit configuration, and saved again is the new file. The SWV example likewise, its
    simple-mode `chemistry:` now written as its network."""
    text, new = old.read_text(encoding="utf-8"), _example_of(old).read_text(encoding="utf-8")
    assert any(f"\n{k}:\n" in text for k in ("surface", "mixed", "chemistry"))
    assert "\nnetwork:\n" in new
    assert config.from_yaml(text) == config.from_yaml(new)
    assert mf._same(config.from_yaml(text).chemistry, config.from_yaml(new).chemistry)
    assert new.endswith(config.to_yaml(config.from_yaml(text)))
    # the head a script writes above the fit.yaml header is kept as it was
    head = "# echem-lab fit configuration."
    assert text[: text.index(head)] == new[: new.index(head)]


def _surface_body(kind: str) -> dict:
    """The network mapping of a matrix kind."""
    return mf.network_body(mf.translate(KINDS[kind][0]))


def _surface_fit(kind: str, body: dict) -> str:
    """The kind's fit.yaml with its network replaced by `body` (a hand edit)."""
    data = yaml.safe_load(config.to_yaml(_kind_cfg(kind)))
    data["network"] = body
    return yaml.safe_dump(data, sort_keys=False, allow_unicode=True)


@pytest.mark.parametrize(
    "kind, edit, message",
    [
        ("surface layer", lambda b: b["phases"]["ads"].update(Gama="S.Gamma"),
         "did you mean 'Gamma'"),
        ("surface film", lambda b: b["phases"].update(ads=b["phases"].pop("film")),
         "phase ads has unknown parameter 'tau'"),
        ("surface film", lambda b: b["phases"].update(ads={"Gamma": "S.Gamma"}),
         "need exactly those `phases`"),
        ("surface layer", lambda b: b["species"][0].update(amount=0.5), "species"),
        ("surface layer", lambda b: (b["phases"]["ads"].update(beta="S.beta"),
                                     b["values"].update({"S.beta": 0.5})), "phase laws"),
        ("surface layer", lambda b: (b["phases"]["ads"].update(Gamma_max="S.Gamma_max"),
                                     b["values"].update({"S.Gamma_max": 5e-10})), "phase laws"),
        ("surface layer", lambda b: b["reactions"][0].update(lhs={"S0": 1}, rhs={"S1": 1}),
         "ET1 is not as it writes it"),
        ("surface layer", lambda b: b["reactions"][0].update(label="E1"), "reaction labels"),
        ("surface layer", lambda b: b.update(name="a layer"), "settings"),
        ("surface layer", lambda b: b["values"].update({"ET1.ks": float("nan")}),
         "ks must be positive"),
        ("surface square", lambda b: b["values"].update({"SQ.E0": 0.3}), "values"),
        ("surface square", lambda b: b.update(pH=None), "square: two couples"),
        ("surface film", lambda b: b["phases"]["film"].pop("tau"), "film needs tau"),
        ("mixed: layer releases", lambda b: b["reactions"][2].update(law="mass_action",
                                                                     params={"kf": "X1.k_des"}),
         "langmuir or dissolution"),
        ("mixed: layer releases", lambda b: (b["reactions"][1].update(
            label="ET1", params={"E0": "ET1.E0"}),
            b["values"].update({"ET1.E0": b["values"].pop("ads.ET1.E0")})),
         "lacks its side's prefix"),
        ("mixed: layer releases", lambda b: b["reactions"].insert(1, b["reactions"].pop(2)),
         "reaction labels"),
        ("mixed: film dissolves", lambda b: (b["reactions"][2]["params"].update(Ksp="X1.Ksp"),
                                             b["values"].update({"X1.Ksp": 1.0})),
         "not both or neither"),
        ("mixed: layer releases", lambda b: b["reactions"][2].update(nu=2),
         "per-reaction settings"),
    ],
    ids=["misspelt phase key", "wrong phase", "a phase without species", "a share",
         "Frumkin β alone",
         "Γ_max on a layer alone", "a couple reversed", "a renamed couple", "a name",
         "a NaN k_s", "the cycle's E0 given", "a square without pH", "a film without τ",
         "an exchange by mass action", "a solution key without prefix", "exchanges first",
         "S0 and Ksp", "ν on a Langmuir exchange"],
)  # fmt: skip
def test_a_surface_network_that_is_not_exactly_a_models_is_refused(kind, edit, message):
    """The rule for surface, film and mixed networks: loaded only when the file is exactly
    what the model writes; anything else is refused with a reason, never read as another
    model."""
    body = _surface_body(kind)
    edit(body)
    with pytest.raises(ValueError, match=message):
        config.from_yaml(_surface_fit(kind, body))


def test_a_surface_network_re_sorted_by_hand_still_loads():
    """The order of keys inside a mapping (phases, params, values) is not structure."""
    kind = "mixed: uptake onto Γ_max"
    body = _surface_body(kind)
    body["phases"]["ads"] = dict(reversed(list(body["phases"]["ads"].items())))
    body["values"] = dict(reversed(list(body["values"].items())))
    for rx in body["reactions"]:
        rx["params"] = dict(reversed(list(rx["params"].items())))
    assert mf._same(config.from_yaml(_surface_fit(kind, body)).chemistry, KINDS[kind][0])


def test_each_loader_names_the_model_a_network_is():
    """A network that is not the model a loader takes is refused naming what it is and where
    it loads: never read as another model."""
    mixed = config.mixed_to_yaml(KINDS["mixed: layer releases"][0])
    with pytest.raises(ValueError, match="mixed model, which loads in the mixed-model form"):
        config.mechanism_from_yaml(mixed)
    surface = config.to_yaml(_kind_cfg("surface layer"))
    with pytest.raises(ValueError, match="surface model"):
        config.mixed_from_yaml(surface)
    with pytest.raises(ValueError, match="surface model alone"):
        config.read_session(mf.network_to_yaml(mf.translate(KINDS["surface layer"][0])))
    with pytest.raises(ValueError, match="not a solution mechanism"):
        engine.as_spec(mf.read_network(surface))


def _fallbacks() -> dict:
    """Surface and mixed models whose network cannot hold them exactly: (model, why)."""
    from echemlab.mixed import Dissolution, Exchange, MixedModel
    from echemlab.surface import SurfaceCouple, SurfaceModel, SurfaceSquare

    nernst = SurfaceModel(couples=(SurfaceCouple(E0=0.2),))
    release = (Exchange(1, "P", 0.0, 0.01),)
    return {
        "a dormant α": (SurfaceModel(couples=(SurfaceCouple(0.2, alpha=0.3),)),
                        "α of a Nernstian couple"),
        "notes on the surface side": (MixedModel(_released(), replace(nernst, notes={"a": 1}),
                                                 release), "no network key"),
        "mixed notes": (MixedModel(_released(), nernst, release, notes={"a": 1}),
                        "no network key"),
        "two references": (MixedModel(_released(), replace(nernst, reference="RHE"), release),
                           "different references"),
        "a state named as a species": (
            MixedModel(replace(_released(), species=(SpeciesSpec("S1", 1e-5),
                                                     SpeciesSpec("Q", 1e-5)),
                               transfers=(ElectronTransfer("S1", "Q", -0.8),)),
                       nernst, (Exchange(1, "S1", 0.0, 0.01),)), "named as a surface state"),
        "two pHs": (MixedModel(replace(_released(), pH=7.0),
                               replace(nernst, square=SurfaceSquare(pH=5.0)), release),
                    "one pH"),
        "a numpy ν": (MixedModel(_released(), nernst, (Dissolution(
            0, "P", 1e-3, kind="ksp", Ksp=1e-10, counter_mM=100.0, nu=np.int64(2)),)),
            "plain int"),
    }  # fmt: skip


FALLBACKS = _fallbacks()


@pytest.mark.parametrize("model, why", list(FALLBACKS.values()), ids=list(FALLBACKS))
def test_a_surface_model_its_network_cannot_hold_exactly_stays_legacy(model, why):
    """The writer saves the legacy body when the network would not read back to the very
    same model (as for mechanisms); that file reloads to the same model."""
    from echemlab.mixed import MixedModel

    assert mf.network_form(model) is None
    if why != "α of a Nernstian couple":
        with pytest.raises(ValueError, match=why):
            mf.translate(model)
    cfg = replace(_cfg(model), fit=["Cdl_uF"])
    text = config.to_yaml(cfg)
    key = "mixed" if isinstance(model, MixedModel) else "surface"
    assert key in yaml.safe_load(text)
    assert config.from_yaml(text).chemistry == model  # the legacy reader: a numpy ν as int
    if isinstance(model, MixedModel):
        assert "mixed:" in config.mixed_to_yaml(model)


def _surface_curve(model, cfg: FitConfig):
    """The current of a surface or mixed model on a CV, as the fit runs it."""
    from echemlab import mixed, surface

    wave = Waveform(technique="CV", E_start=-0.3, E_vertex=0.6, scan_rate_V_s=0.1)
    if isinstance(model, surface.SurfaceModel):
        res = surface.simulate(model, cfg.electrode.area_m2, wave, Cdl_F=1e-7)
    else:
        res = mixed.simulate(model, cfg.electrode, wave, Cdl_F=1e-7)
    return res.time, res.current


CURVE_KINDS = ["surface layer", "surface Frumkin", "surface square", "surface film, kinetic",
               "mixed: layer releases", "mixed: film dissolves",
               "cell: mixed behind R_u with a CPE"]  # fmt: skip


@pytest.mark.slow
@pytest.mark.parametrize("kind", CURVE_KINDS)
def test_a_written_surface_network_simulates_the_same_curve_through_each_reader(kind):
    """The model each reader loads from the written network runs to the written model's
    curve, bit for bit (fit.yaml, session, the mixed-model file, read_network)."""
    cfg = _kind_cfg(kind)
    text = config.to_yaml(cfg)
    session = config.session_to_yaml({"model_kind": "x"}, {}, cfg)
    loaded = [config.from_yaml(text).chemistry, config.read_session(text).model.chemistry,
              config.from_yaml(session).chemistry, mf.to_model(mf.read_network(text))]  # fmt: skip
    if kind in MIXED_KINDS:
        loaded.append(config.mixed_from_yaml(config.mixed_to_yaml(cfg.chemistry)))
    t0, i0 = _surface_curve(cfg.chemistry, cfg)
    for model in loaded:
        t, i = _surface_curve(model, cfg)
        assert np.array_equal(t, t0) and np.array_equal(i, i0)


@pytest.mark.slow
def test_the_app_saves_and_loads_surface_and_mixed_networks(monkeypatch):
    """The app: a mixed model's network loads through the mixed form's uploader,
    Save mixed model and Save session write the network, and the saved session reloads with
    no difference reported; a surface fit.yaml written as its network loads through
    Session → Load into the surface form, with no difference reported either."""
    from test_app import capture_downloads, mixed_app
    from test_session import SAVE, _app, _load

    model = KINDS["mixed: layer releases"][0]
    downloads = capture_downloads(monkeypatch)
    at = mixed_app(model)
    assert not at.exception
    assert mf._same(at.session_state["mixed_tpl"], model)
    assert "network:" in downloads["Save mixed model (.yaml)"]
    session = downloads[SAVE]
    assert "network" in yaml.safe_load(session)
    again = _load(_app(), "s.yaml", session)
    assert not again.exception and not again.sidebar.error
    assert not [w for w in again.sidebar.warning if "differ" in w.value]
    cfg = _kind_cfg("surface Frumkin")
    text = config.to_yaml(cfg)
    assert "network" in yaml.safe_load(text)
    surf = _load(_app(), "fit.yaml", text)
    assert not surf.exception and not surf.sidebar.error
    assert not [w for w in surf.sidebar.warning if "differ" in w.value]
    assert "network" in yaml.safe_load(downloads[SAVE])


# ------------------------------------------------------------------ surface and mixed edge cases
def test_saving_a_refused_surface_network_keeps_what_made_it_refused():
    """A D or a share given to a surface state is written back, so a file the reader
    refuses for it does not become loadable by saving it again."""
    from echemlab.surface import SurfaceModel

    body = mf.network_body(mf.translate(SurfaceModel()))
    body["species"][0].update(D_cm2_s=1e-5, amount=0.5)
    nf = mf.network_from_body(body)
    with pytest.raises(ValueError, match="species"):
        mf.to_model(nf)
    again = mf.network_from_yaml(mf.network_to_yaml(nf))
    assert mf._same(again.network.species, nf.network.species)
    with pytest.raises(ValueError, match="species"):
        mf.to_model(again)
    plain = mf.network_body(mf.translate(SurfaceModel()))["species"][0]
    assert plain == {"name": "S0", "phase": "ads"}


def test_the_writer_judges_a_surface_network_through_its_yaml_text():
    """A notes tuple becomes a list in YAML: such a model stays legacy rather than reload
    different."""
    from echemlab.surface import SurfaceModel

    assert mf.network_form(SurfaceModel(notes={"range": [1, 2]})) is not None
    assert mf.network_form(SurfaceModel(notes={"range": (1, 2)})) is None


@pytest.mark.parametrize(
    "kind, edit",
    [
        ("surface layer", lambda b: b["values"].update({"ET1.E0": None})),
        ("mixed: layer releases",
         lambda b: b["reactions"][2].update(lhs=b["reactions"][2]["rhs"],
                                            rhs=b["reactions"][2]["lhs"])),
    ],
    ids=["a null E0", "an exchange written backwards"],
)  # fmt: skip
def test_the_public_surface_readers_raise_value_errors(kind, edit):
    """to_surface and to_mixed, called directly, report a malformed NetworkFile as a
    ValueError, as to_model does."""
    body = _surface_body(kind)
    edit(body)
    nf = mf.network_from_body(body)
    reader = mf.to_mixed if kind in MIXED_KINDS else mf.to_surface
    with pytest.raises(ValueError, match="cannot be read"):
        reader(nf)


def test_a_huge_integer_in_a_mixed_network_is_a_value_error():
    """An integer past a float's range is a bad file (ValueError), never an OverflowError
    the app's loaders do not catch."""
    model = KINDS["mixed: layer releases"][0]
    data = yaml.safe_load(config.mixed_to_yaml(model))
    data["network"]["values"]["ads.S.Gamma"] = 10**400
    text = yaml.safe_dump(data)
    for reader in (config.mixed_from_yaml, config.read_session):
        with pytest.raises(ValueError, match="too large"):
            reader(text)


def test_a_huge_integer_in_surface_notes_falls_back_to_the_legacy_writer():
    """Notes holding a huge integer: the exactness check does not overflow; such a model
    is written and reloads."""
    from echemlab.surface import SurfaceModel

    cfg = FitConfig(SurfaceModel(notes={"id": 10**400}), Electrode(), Waveform(), ["S.Gamma"])
    text = config.to_yaml(config.from_yaml(config.legacy_to_yaml(cfg)))
    assert config.from_yaml(text) == cfg
    assert mf._same(10**400, 10**400) and not mf._same(0.0, -0.0)


@pytest.mark.slow
def test_the_app_restores_the_simple_form_from_a_simple_network(monkeypatch):
    """A fit.yaml whose model is a simple-mode network loads through Session → Load into
    the simple form (its mechanism, kinetics and values, unused ones included, in their
    fields), not into the builder; Save session writes the network marked `simple`, and the
    saved session reloads with no difference reported."""
    from test_app import capture_downloads
    from test_session import SAVE, _app, _load

    chem = Chemistry(E0=0.12, kinetics="butler_volmer", mechanism="EC", k0_cm_s=0.037,
                     alpha=0.43, k_chem_s=7.5, D_ox_cm2_s=8e-6, D_red_cm2_s=6e-6,
                     Ru_ohm=120.0)  # fmt: skip
    cfg = replace(_cfg(_ec()), chemistry=chem, fit=["E0", "k0_cm_s"])
    text = config.to_yaml(cfg)
    assert "simple" in yaml.safe_load(text)["network"]
    downloads = capture_downloads(monkeypatch)
    at = _load(_app(), "fit.yaml", text)
    assert not at.exception and not at.sidebar.error
    side = at.sidebar
    assert side.selectbox(key="sol_mechanism").value == "EC"
    assert side.radio(key="sol_kinetics").value == "butler_volmer"
    for key, want in (("sol_E0", 0.12), ("sol_k0", 0.037), ("sol_alpha", 0.43),
                      ("sol_kchem", 7.5), ("sol_Dox", 8e-6), ("sol_Dred", 6e-6)):  # fmt: skip
        assert side.number_input(key=key).value == pytest.approx(want, rel=1e-12), key
    assert not [w for w in side.warning if "differ" in w.value]
    session = downloads[SAVE]
    saved = yaml.safe_load(session)["network"]
    assert saved["simple"]["mechanism"] == "EC" and saved["values"]["ET1.k0"] == 0.037
    again = _load(_app(), "s.yaml", session)
    assert not again.exception and not again.sidebar.error
    assert not [w for w in again.sidebar.warning if "differ" in w.value]
    assert again.sidebar.selectbox(key="sol_mechanism").value == "EC"
    assert yaml.safe_load(downloads[SAVE])["network"] == saved  # saved again: the same model


@pytest.mark.slow
def test_the_app_keeps_the_simple_forms_unused_values(monkeypatch):
    """Values the simple form keeps but does not use (k⁰ of a Nernstian couple, α, λ,
    k_chem of E) load into their fields, are in the model the app builds (so the file
    reloads with no difference reported) and in the session it saves; switching the
    kinetics shows the loaded k⁰."""
    from test_app import capture_downloads
    from test_session import SAVE, _app, _load

    chem = Chemistry(E0=0.1, k0_cm_s=0.037, alpha=0.43, lambda_eV=0.61, k_chem_s=7.5)
    cfg = replace(_cfg(_ec()), chemistry=chem, fit=["E0"])
    downloads = capture_downloads(monkeypatch)
    at = _load(_app(), "fit.yaml", config.to_yaml(cfg))
    assert not at.exception and not at.sidebar.error
    assert not [w for w in at.sidebar.warning if "differ" in w.value]
    saved = yaml.safe_load(downloads[SAVE])["network"]["simple"]
    assert saved == {"mechanism": "E", "kinetics": "nernst", "k0_cm_s": 0.037,
                     "alpha": 0.43, "lambda_eV": 0.61, "k_chem_s": 7.5}  # fmt: skip
    at.sidebar.radio(key="sol_kinetics").set_value("butler_volmer").run()
    assert at.sidebar.number_input(key="sol_k0").value == pytest.approx(0.037, rel=1e-12)
    assert at.sidebar.number_input(key="sol_alpha").value == pytest.approx(0.43, rel=1e-12)


# ------------------------------------------------------------------ simple-mode edge cases
def test_an_unused_value_a_float_cannot_hold_is_refused():
    """2**53 + 1 as an unused k⁰ was rounded to 2**53, then the block was
    replaced by the model's and the comparison saw nothing."""
    body = _simple_body()
    body["simple"]["k0_cm_s"] = 2**53 + 1
    with pytest.raises(ValueError, match="k0_cm_s .* not a number a model holds exactly"):
        mf.to_model(mf.network_from_body(body))


def test_a_legacy_file_with_a_dormant_non_number_still_translates():
    """`lambda_eV: ""` on a Nernstian chemistry loads in the legacy reader; read_network
    translates it, and the writer keeps it legacy."""
    text = "schema: 2\nchemistry:\n  lambda_eV: ''\n  k_chem_s: ''\nfit: [E0]\n"
    cfg = config.from_yaml(text)
    nf = mf.read_network(text)
    assert nf.meta["simple"]["lambda_eV"] == "" and nf.meta["simple"]["k_chem_s"] == ""
    assert mf.network_form(cfg.chemistry) is None
    assert "\nchemistry:\n" in config.to_yaml(cfg)
    # as before (the legacy writer drops a non-Marcus λ; the rest comes back)
    assert config.from_yaml(config.to_yaml(cfg)).chemistry.k_chem_s == ""


def test_a_reference_written_as_a_question_mark_is_compared():
    """`reference: '?'` matched _said's old sentinel and vanished from the
    comparison, so a simple network carrying it loaded and lost it."""
    body = _simple_body()
    body["reference"] = "?"
    with pytest.raises(ValueError, match="settings"):
        mf.to_model(mf.network_from_body(body))


def test_a_malformed_simple_network_object_is_a_value_error():
    """meta None escaped the dispatch as TypeError, a huge electron count the
    simple reader as OverflowError."""
    nf = mf.translate(Chemistry())
    for reader in (mf.to_model, mf.to_mechanism):
        with pytest.raises(ValueError):
            reader(replace(nf, meta=None))
    rx = replace(nf.network.reactions[0], electrons=10**400)
    bad = replace(nf, network=replace(nf.network, reactions=(rx,)))
    for reader in (mf.to_model, mf.to_chemistry, mf.to_mechanism):
        with pytest.raises(ValueError):
            reader(bad)


@pytest.mark.parametrize("k0", [2**53 + 1, 10**400])
def test_a_legacy_dormant_integer_is_translated_as_written(k0):
    """A Nernstian legacy file's dormant integer k⁰ was made a float in
    the simple block (rounded, or OverflowError); it is kept as written, the reader refuses
    it by name, and the writer keeps the file legacy."""
    text = f"schema: 2\nchemistry:\n  k0_cm_s: {k0}\nfit: [E0]\n"
    nf = mf.read_network(text)
    assert nf.meta["simple"]["k0_cm_s"] == k0
    with pytest.raises(ValueError, match="k0_cm_s"):
        mf.to_model(nf)
    cfg = config.from_yaml(text)
    assert mf.network_form(cfg.chemistry) is None
    assert config.from_yaml(config.to_yaml(cfg)) == cfg
