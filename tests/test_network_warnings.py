"""The reaction network's compiler warnings reach the user and the manifest (2.0):
the mechanism builder shows each one, a manifest records them under `network_warnings`
(left out when there are none), and nothing a run computes changes."""

import json
from dataclasses import replace
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

from echemlab import provenance
from echemlab.config import mechanism_to_yaml
from echemlab.mechanism import ChemicalStep, ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import Chemistry, Electrode, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

APP = str(Path(__file__).resolve().parents[1] / "app.py")
D = 1e-5  # cm²/s
LOOP = "C1/C2/C3: illegal loop (Bieniasz 1996a §3.1): the one-way step(s) C2 all run"
# the loop's bulk equilibrates to A = B = C = 1/3 mM before the run, so B → C runs at once
BULK = "C2: irreversible with every reactant in the bulk, so the bulk is not stationary"


def _loop_spec() -> MechanismSpec:
    """Bieniasz 1996a eq. 28 (A ⇌ B → C ⇌ A, p. 38) beside a couple A + e⁻ ⇌ D: complete,
    runnable, and its loop illegal (one one-way step in a loop of finite constants)."""
    return MechanismSpec(
        "eq28",
        (SpeciesSpec("A", D, 1.0), SpeciesSpec("B", D), SpeciesSpec("C", D),
         SpeciesSpec("D", D)),
        (ElectronTransfer("A", "D", 0.0, k0_cm_s=1e-2),),
        (ChemicalStep("reversible", ("A",), ("B",), 1.0, kb=1.0),
         ChemicalStep("first_order", ("B",), ("C",), 1.0),
         ChemicalStep("reversible", ("C",), ("A",), 1.0, kb=1.0)),
    )  # fmt: skip


def _legal_spec() -> MechanismSpec:
    """E + dimerization: no warning."""
    return MechanismSpec(
        "dimer",
        (SpeciesSpec("Ox", D, 1.0), SpeciesSpec("Red", D), SpeciesSpec("P", D)),
        (ElectronTransfer("Ox", "Red", 0.0, k0_cm_s=1e-2),),
        (ChemicalStep("dimerization", ("Red",), ("P",), 1e3),),
    )


def _load(spec: MechanismSpec) -> AppTest:
    """The app with `spec` loaded into the solution builder from a file."""
    at = AppTest.from_file(APP, default_timeout=600).run()
    at.sidebar.selectbox[0].set_value("Custom (builder)").run()
    at.file_uploader(key="mech_upload").set_value(
        [("m.yaml", mechanism_to_yaml(spec).encode(), "application/x-yaml")]
    ).run()
    assert not at.exception and not at.error
    return at


def test_the_specs_warnings_are_the_compilers():
    """The loop is warned, once, and its bulk (equilibrated as the run starts it) is not
    stationary; the legal mechanism and the simple models are not warned."""
    loop, bulk = _loop_spec().network_warnings()
    assert loop.startswith(LOOP) and "the warning can be ignored" in loop
    assert bulk == BULK
    assert _legal_spec().network_warnings() == []
    assert provenance.network_warnings(Chemistry(mechanism="EC")) == []


@pytest.mark.slow
def test_the_builder_shows_an_illegal_loop_and_does_not_block():
    """A loaded mechanism with an illegal loop: a warning naming the loop and its one-way
    step, and the mechanism still complete (a warning, never a refusal)."""
    at = _load(_loop_spec())
    shown = [w.value for w in at.warning if "Reaction network" in w.value]
    assert len(shown) == 2 and LOOP in shown[0] and BULK in shown[1]
    assert "the warning can be ignored" in shown[0]
    assert any("Mechanism complete" in s.value for s in at.success)


@pytest.mark.slow
def test_the_builder_shows_no_network_warning_for_a_legal_mechanism():
    """E + dimerization: no network warning, no warning at all."""
    at = _load(_legal_spec())
    assert not at.warning
    assert any("Mechanism complete" in s.value for s in at.success)


@pytest.mark.parametrize("kind", ["simulation", "fit"])
def test_a_manifest_records_the_warnings_and_marks_them_untrusted(kind):
    """The warnings under `network_warnings`, listed among the untrusted fields (they name
    the model's steps) and kept by redact()."""
    fit = {"shared": {}} if kind == "fit" else None
    man = provenance.manifest(_loop_spec(), Electrode(), Waveform(), kind=kind, fit=fit)
    assert man["network_warnings"] == _loop_spec().network_warnings()
    assert "/network_warnings" in provenance.untrusted_fields(man)
    assert provenance.redact(man)["network_warnings"] == man["network_warnings"]
    json.dumps(man, allow_nan=False)  # strict JSON


@pytest.mark.parametrize(
    "model",
    [_legal_spec(), Chemistry(), Chemistry(mechanism="EC'"),
     SurfaceModel(couples=(SurfaceCouple(),))],
)  # fmt: skip
def test_a_manifest_without_warnings_has_no_key(model):
    """No warning, no key: such a manifest reads as before (and a surface model compiles no
    network)."""
    man = provenance.manifest(model, Electrode(), Waveform(), kind="simulation")
    assert "network_warnings" not in man
    assert "/network_warnings" not in provenance.untrusted_fields(man)


def _acid_spec(**kw) -> MechanismSpec:
    """A + H⁺ ⇌ AH (pKa 7) at pH 7, AH → A one-way, beside a couple A + e⁻ ⇌ R; AH typed 0."""
    return MechanismSpec(
        "acid",
        (SpeciesSpec("A", D, 1.0), SpeciesSpec("AH", D), SpeciesSpec("R", D)),
        (ElectronTransfer("A", "R", 0.0, k0_cm_s=1e-2),),
        (ChemicalStep("protonation", ("A",), ("AH",), 1e6, pKa=7.0),
         ChemicalStep("first_order", ("AH",), ("A",), 1.0)),
        pH=7.0, **kw,
    )  # fmt: skip


def test_loops_are_judged_before_ph_resolution_and_the_bulk_as_the_run_starts():
    """With H⁺ counted, A + H⁺ ⇌ AH and AH → A are no loop (as EC′): not warned, though the
    resolved network (H⁺ folded into the rates) would call it one. The bulk is the one the
    run starts from: AH = 0.5 mM at pH = pKa, so AH → A runs at once. A resolved copy is
    judged as its original."""
    from echemlab.network import compile_network, from_mechanism

    spec = _acid_spec()
    resolved = compile_network(*from_mechanism(spec.at_pH()), check_cycles=False).warnings
    assert any("illegal loop" in w for w in resolved)  # what is not shown
    assert spec.network_warnings() == [
        "C2: irreversible with every reactant in the bulk, so the bulk is not stationary"
    ]
    assert spec.at_pH().network_warnings() == spec.network_warnings()


def test_the_bulk_is_judged_as_the_run_starts_it():
    """A ⇌ B, B → C with B typed 0: the run starts from A = B = 0.5 mM, so B → C makes the
    bulk non-stationary; with B → C's reactant out of reach (no A ⇌ B), no
    warning."""
    steps = (ChemicalStep("reversible", ("A",), ("B",), 1.0, kb=1.0),
             ChemicalStep("first_order", ("B",), ("C",), 1.0))  # fmt: skip
    species = (SpeciesSpec("A", D, 1.0), SpeciesSpec("B", D), SpeciesSpec("C", D),
               SpeciesSpec("R", D))  # fmt: skip
    couple = (ElectronTransfer("A", "R", 0.0, k0_cm_s=1e-2),)
    spec = MechanismSpec("feed", species, couple, steps)
    assert spec.network_warnings() == [
        "C2: irreversible with every reactant in the bulk, so the bulk is not stationary"
    ]
    assert MechanismSpec("nofeed", species, couple, steps[1:]).network_warnings() == []
    # the same with A ⇌ B lumped as a fast equilibrium
    fast = MechanismSpec("fast", species, couple, (replace(steps[0], fast=True), steps[1]))
    assert fast.network_warnings() == spec.network_warnings()


def test_a_failure_computing_the_warnings_is_not_read_as_none(monkeypatch):
    """Only a network that does not compile gives []; an error while the warnings are
    computed propagates instead of leaving a manifest that reads as clean."""
    from echemlab import network

    def broken(*_):
        raise ValueError("linprog: malformed input")

    monkeypatch.setattr(network, "_warnings", broken)
    with pytest.raises(ValueError, match="malformed"):
        _loop_spec().network_warnings()


@pytest.mark.slow
def test_the_quick_form_shows_its_warnings_too():
    """EC with both forms in the bulk: the manifest's warning is shown in the sidebar too."""
    at = AppTest.from_file(APP, default_timeout=600).run()
    at.sidebar.selectbox(key="sol_mechanism").set_value("EC").run()
    at.sidebar.number_input(key="sol_cred").set_value(1.0).run()
    assert not at.exception
    shown = [w.value for w in at.sidebar.warning if "Reaction network" in w.value]
    assert len(shown) == 1 and "C1: irreversible with every reactant in the bulk" in shown[0]
    chem = provenance.network_warnings(Chemistry(mechanism="EC", c_red_mM=1.0))
    assert chem and chem[0] in shown[0]


@pytest.mark.slow
def test_text_mode_shows_the_illegal_loop_too():
    """The same loop typed as text: the same warning above "Mechanism complete"."""
    from test_text_mode import _app, _fill, _mode, _type

    at = _type(_mode(_app(), "Text"), "A + e = D\nA = B\nB = C [irreversible]\nC = A")
    values = {"D[A]": D, "D[B]": D, "D[C]": D, "D[D]": D, "c[A]": 1.0, "ET[A/D].E0": 0.0,
              "C[A > B].k": 1.0, "C[A > B].kb": 1.0, "C[B > C].k": 1.0,
              "C[C > A].k": 1.0, "C[C > A].kb": 1.0}  # fmt: skip
    at = _fill(at, values)
    assert not at.exception
    shown = [w.value for w in at.warning if "Reaction network" in w.value]
    assert len(shown) == 2 and LOOP in shown[0] and BULK in shown[1]
    assert "Mechanism complete." in [s.value for s in at.success]


def test_api_simulate_records_them_and_marks_them_untrusted():
    """The library's simulation manifest records them, and returns them among the text
    to keep apart from instructions."""
    from echemlab import api

    wave = Waveform("CV", E_start=0.3, E_vertex=-0.3, scan_rate_V_s=0.1)
    sim = api.simulate(_loop_spec(), wave, Electrode())
    assert sim.manifest["network_warnings"] == _loop_spec().network_warnings()
    assert "/network_warnings" in sim.manifest["untrusted_text"]["fields"]
    assert any(u.where.startswith("/manifest/network_warnings") for u in sim.untrusted)
