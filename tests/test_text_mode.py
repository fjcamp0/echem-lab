"""The mechanism as text in the app: the Text | Tables control, the variables list,
the model kind following the text, switching without loss, renames, errors, sessions.

AppTest cannot type into a data_editor, so values are put into the editor's state (as
test_app does with the builder's tables) and the editor restarts from them.
"""

from __future__ import annotations

import math

import pytest
import yaml
from streamlit.testing.v1 import AppTest
from test_app import APP, APP_TIMEOUT, capture_downloads

from app_parts.common import MIXED, SOLUTION, SURFACE
from echemlab import mixed, notation
from echemlab.mechanism import TEMPLATES, ChemicalStep, ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.tables import spec_to_tables

ECE = "A + e = B\nB = C [irreversible]\nC + e = D"
MED = "Med(ads) = Med+(ads) + e\nMed+(ads) = Med+(sol)\nMed+(sol) = Med2+(sol) + e"
SAVE = "Save session (.yaml)"


def _app() -> AppTest:
    return AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()


def _mode(at: AppTest, mode: str) -> AppTest:
    at.segmented_control(key="mech_mode").set_value(mode).run()
    return at


def _type(at: AppTest, text: str) -> AppTest:
    at.text_area(key="mech_text").input(text).run()
    return at


def _fill(at: AppTest, values: dict) -> AppTest:
    """Values into the variables list, which restarts from them (a new widget version)."""
    state = at.session_state["text_state"]
    state["values"].update(values)
    state["v"] += 1
    return at.run()


def _ece_values() -> dict:
    return {
        "D[A]": 1e-5, "D[B]": 1e-5, "D[C]": 1e-5, "D[D]": 1e-5, "c[A]": 1.0,
        "ET[A/B].E0": 0.1, "ET[C/D].E0": -0.2, "C[B > C].k": 1.0,
    }  # fmt: skip


def _texts(at: AppTest, what) -> list[str]:
    return [e.value for e in what]


def test_text_mode_renders_the_quick_form_and_an_untouched_trip_changes_nothing():
    """E in the sidebar becomes 'Ox + e = Red' with its values; back to Tables untouched,
    the quick form stays (nothing is written into the builder)."""
    at = _mode(_app(), "Text")
    assert not at.exception
    assert at.text_area(key="mech_text").value.strip() == "Ox + e = Red"
    values = at.session_state["text_state"]["values"]
    assert values["D[Ox]"] == pytest.approx(7e-6) and values["c[Ox]"] == 1.0
    assert "Mechanism complete." in _texts(at, at.success)
    _mode(at, "Tables")
    assert not at.exception
    assert at.sidebar.selectbox(key="sol_mechanism").value == "E"


def test_ece_text_fills_the_builder_with_its_values():
    """ECE as text, values in the list, then Tables: the builder holds the same mechanism
    (Custom), with the template's structure and the values typed."""
    at = _type(_mode(_app(), "Text"), ECE)
    assert not at.exception
    assert at.session_state["model_kind"] == SOLUTION
    missing = "\n".join(_texts(at, at.warning))
    assert "Still to fill in" in missing
    at = _fill(at, _ece_values())
    assert "Mechanism complete." in _texts(at, at.success)
    _mode(at, "Tables")
    assert not at.exception
    assert at.sidebar.selectbox(key="sol_mechanism").value == "Custom (builder)"
    assert "Mechanism complete." in _texts(at, at.success)
    spec = at.session_state["tpl"]
    template = TEMPLATES["ECE"]()
    for got, want in zip(spec_to_tables(spec), spec_to_tables(template), strict=True):
        assert list(got.columns) == list(want.columns)
        assert len(got) == len(want)
    assert [s.name for s in spec.species] == [s.name for s in template.species]
    assert [(c.kind, c.reactants, c.products) for c in spec.chemistry] == [
        (c.kind, c.reactants, c.products) for c in template.chemistry
    ]
    assert spec.species[0].D_cm2_s == 1e-5 and spec.transfers[1].E0 == -0.2
    # and back to Text: the same text (structure unchanged) and the same values
    _mode(at, "Text")
    assert at.text_area(key="mech_text").value == ECE
    assert at.session_state["text_state"]["values"]["C[B > C].k"] == 1.0


def test_the_model_kind_follows_the_text_with_a_notice():
    """(sol) with (ads) → Mixed; only (ads) → Surface; only (film) → the finite film."""
    at = _type(_mode(_app(), "Text"), MED)
    assert not at.exception
    assert at.session_state["model_kind"] == MIXED
    assert any("Model set to Mixed" in m for m in _texts(at, at.info))
    _type(at, "X(ads) = Y(ads) + e")
    assert at.session_state["model_kind"] == SURFACE
    assert any("Model set to Surface" in m for m in _texts(at, at.info))
    assert any("Still to fill in" in w and "E⁰′" in w for w in _texts(at, at.warning))
    _type(at, "X(film) = Y(film) + e")
    assert at.session_state["text_state"]["scheme"].regime == notation.FILM_REGIME
    _type(at, "A = B + e")
    assert at.session_state["model_kind"] == SOLUTION


def test_bad_lines_are_named_and_keep_the_last_valid_mechanism():
    """A line error points to the line; (solid) is refused with its message; the last
    valid mechanism, its diagram and its values stay."""
    at = _fill(_type(_mode(_app(), "Text"), ECE), _ece_values())
    scheme = at.session_state["text_state"]["scheme"]
    _type(at, ECE + "\nfoo")
    assert any("line 4: no '='" in e for e in _texts(at, at.error))
    assert at.session_state["text_state"]["scheme"] == scheme
    assert at.session_state["text_state"]["values"]["ET[C/D].E0"] == -0.2
    assert "Mechanism complete." in _texts(at, at.success)  # the last valid one still runs
    _type(at, "X(solid) = Y(ads) + e")
    assert any("line 1: (solid) is reserved" in e for e in _texts(at, at.error))
    for junk in ("= = =", "2 2 A = B", "A + = B", "[fast]", "A(ads) = B(film) + e"):
        _type(at, junk)
        assert not at.exception, junk


def test_a_renamed_species_is_asked_about_never_moved_silently():
    """B renamed Bx: a warning asks; No leaves Bx empty, Yes moves B's values."""
    at = _fill(_type(_mode(_app(), "Text"), ECE), _ece_values())
    renamed = ECE.replace("B", "Bx")
    _type(at, renamed)
    assert any("Is Bx B renamed?" in w for w in _texts(at, at.warning))
    assert math.isnan(at.session_state["text_state"]["values"]["D[Bx]"])
    no = next(b for b in at.button if b.key and b.key.startswith("txt_ren_n"))
    no.click().run()
    assert not any("renamed?" in w for w in _texts(at, at.warning))
    assert math.isnan(at.session_state["text_state"]["values"]["D[Bx]"])
    # the same edit again, answered Yes
    _type(at, ECE)
    _fill(at, _ece_values())
    _type(at, renamed)
    yes = next(b for b in at.button if b.key and b.key.startswith("txt_ren_y"))
    yes.click().run()
    values = at.session_state["text_state"]["values"]
    assert values["D[Bx]"] == 1e-5 and values["C[Bx > C].k"] == 1.0
    assert "Mechanism complete." in _texts(at, at.success)


def test_the_med_text_gives_the_mixed_model_and_the_forms_take_it():
    """The mediator text (species named Med, Med+ and Med2+, as in mixed.med_model) with the
    values of mixed.med_model builds that model; Tables puts it
    into the mixed form, which finds it complete."""
    target = mixed.med_model(E0_1=0.32, Gamma0_mol_cm2=1e-10, Gamma_max_mol_cm2=2e-10)
    at = _type(_mode(_app(), "Text"), MED)
    values = notation.from_model(target, previous=MED).values
    at = _fill(at, values)
    assert "Mixed model complete." in _texts(at, at.success), _texts(at, at.warning)
    _mode(at, "Tables")
    assert not at.exception
    model = at.session_state["mixed_tpl"]
    assert model.exchanges == target.exchanges
    assert model.surface.couples == target.surface.couples
    assert model.Gamma_max_mol_cm2 == target.Gamma_max_mol_cm2
    assert [s.name for s in model.solution.species] == [s.name for s in target.solution.species]
    assert any(s.startswith("Mixed model complete") for s in _texts(at, at.success))


@pytest.mark.slow
def test_a_dissolution_text_fills_the_forms_dissolution_table():
    """A mediator (species Med) with its solid dissolving ([solubility], reprecipitation chosen in
    the text) builds the model; Tables puts the dissolution in the form's own table, and back
    in Text the same line comes out."""
    from dataclasses import replace

    from app_parts.mixed_form import dissolutions_from_table

    text = MED + "\nMed(ads) = Med(sol)  [solubility]"
    base = mixed.med_model(E0_1=0.32, Gamma0_mol_cm2=1e-10, Gamma_max_mol_cm2=None,
                           K_M=0.0)  # fmt: skip
    sol = replace(
        base.solution,
        species=(*base.solution.species, replace(base.solution.species[0], name="Med")),
    )
    target = replace(
        base,
        solution=sol,
        exchanges=(*base.exchanges, mixed.Dissolution(0, "Med", 1e-2, 5e-3, reprecipitate=True)),
    )
    at = _type(_mode(_app(), "Text"), text)
    assert not at.exception
    labels = [s.label for s in at.selectbox]
    assert any(lb.endswith("[solubility]: reprecipitation") for lb in labels), labels
    at = _fill(at, notation.from_model(target, previous=text).values)
    assert any(s.startswith("Mixed model complete") for s in _texts(at, at.success)), _texts(
        at, at.warning
    )
    _mode(at, "Tables")
    assert not at.exception
    xs, problems = dissolutions_from_table(at.session_state["mixed_held"]["dissolutions"])
    assert not problems and xs == target.exchanges[1:]
    assert at.session_state["mixed_held"]["exchanges"].shape[0] == 1
    _mode(at, "Text")
    assert at.text_area(key="mech_text").value == text


def test_surface_settings_and_frumkin_survive_a_round_trip():
    """A Frumkin layer in the form → Text (interactions kept, said so) → Tables: the form
    is Frumkin again with the values; the text's T is the form's."""
    at = _app()
    at.segmented_control(key="model_kind").set_value(SURFACE).run()
    at.sidebar.selectbox(key="s_regime").set_value("Frumkin interactions (one couple)").run()
    at.sidebar.number_input(key="s_ET1.E0").set_value(0.21).run()
    lam = at.sidebar.number_input(key="s_S.lambda").value
    _mode(at, "Text")
    assert not at.exception
    assert any("Frumkin" in c for c in _texts(at, at.caption))
    t = next(n for n in at.number_input if n.key.startswith("txt_T"))
    t.set_value(310.0).run()
    values = at.session_state["text_state"]["values"]
    assert values["SC[S1/S0].E0"] == pytest.approx(0.21)
    _fill(at, {"SC[S1/S0].E0": 0.25})
    _mode(at, "Tables")
    assert not at.exception
    assert at.sidebar.selectbox(key="s_regime").value.startswith("Frumkin")
    assert at.sidebar.number_input(key="s_ET1.E0").value == pytest.approx(0.25)
    assert at.sidebar.number_input(key="s_S.lambda").value == pytest.approx(lam)
    assert at.sidebar.number_input(key="s_T").value == pytest.approx(310.0)


def test_switching_the_model_by_hand_in_text_shows_that_kinds_tables():
    """In Text, choosing another model kind writes the text to its own kind's tables and
    shows the chosen kind's model as text (empty for a kind never drawn)."""
    at = _app()
    at.segmented_control(key="model_kind").set_value(SURFACE).run()  # its form drawn once
    at.segmented_control(key="model_kind").set_value(SOLUTION).run()
    at = _fill(_type(_mode(at, "Text"), ECE), _ece_values())
    at.segmented_control(key="model_kind").set_value(SURFACE).run()
    assert not at.exception
    assert at.session_state["model_kind"] == SURFACE
    assert "(ads)" in at.text_area(key="mech_text").value
    at.segmented_control(key="model_kind").set_value(SOLUTION).run()
    assert at.text_area(key="mech_text").value == ECE  # from the builder it was written to
    assert at.session_state["text_state"]["values"]["ET[C/D].E0"] == -0.2
    at.segmented_control(key="model_kind").set_value(MIXED).run()  # never drawn
    assert not at.exception
    assert at.text_area(key="mech_text").value == ""
    assert any("Write the mechanism" in m for m in _texts(at, at.info))


def test_a_mechanism_the_text_cannot_express_stays_in_tables():
    """A species name with a space has no text form: the switch is refused, with why."""
    at = _app()
    at.sidebar.selectbox(key="sol_mechanism").set_value("Custom (builder)").run()
    spec = MechanismSpec(
        "spaced",
        (SpeciesSpec("my A", 1e-5, 1.0), SpeciesSpec("B", 1e-5, 0.0)),
        (ElectronTransfer("my A", "B", 0.1),),
        (ChemicalStep("first_order", ("B",), ()),),
    )
    at.session_state["tpl"] = spec
    at.session_state["tpl_version"] = at.session_state["tpl_version"] + 1
    at.session_state["tpl_from"] = "Custom (builder)"
    at.run()
    _mode(at, "Text")
    assert not at.exception
    assert at.segmented_control(key="mech_mode").value == "Tables"
    assert any("stays in the tables" in e for e in _texts(at, at.error))


@pytest.mark.slow
def test_a_session_saved_in_text_mode_comes_back_in_text_mode(monkeypatch):
    """Mode, text and values are saved; a fresh app loading the file is in Text with the
    same text, kind and values, and builds the same model (no difference reported)."""
    downloads = capture_downloads(monkeypatch)
    at = _type(_mode(_app(), "Text"), MED)
    target = mixed.med_model(E0_1=0.32, Gamma0_mol_cm2=1e-10, Gamma_max_mol_cm2=2e-10)
    at = _fill(at, notation.from_model(target, previous=MED).values)
    ru = next(n for n in at.number_input if n.key.startswith("txt_mRu"))
    ru.set_value(12.0).run()
    saved = downloads[SAVE]
    block = yaml.safe_load(saved)["app"]["text"]
    assert block["mode"] == "Text" and block["text"] == MED
    assert block["settings"]["Ru_ohm"] == 12.0
    fresh = _app()
    fresh.sidebar.file_uploader(key="session_upload").set_value(
        [("s.yaml", saved.encode(), "application/x-yaml")]
    ).run()
    fresh.run()
    assert not fresh.exception
    assert fresh.segmented_control(key="mech_mode").value == "Text"
    assert fresh.session_state["model_kind"] == MIXED
    assert fresh.text_area(key="mech_text").value == MED
    assert "Mixed model complete." in _texts(fresh, fresh.success)
    assert not any("differ" in w.lower() for w in _texts(fresh, fresh.warning))
    again = capture_downloads(monkeypatch)
    fresh.run()
    assert yaml.safe_load(again[SAVE])["app"]["text"] == block


def test_session_text_blocks_are_checked():
    """A hand-edited text block never crashes the restore; what is wrong is named."""
    from app_parts import text_mode as tm

    notes: list[str] = []
    for block in ("junk", {"mode": "Both"}, {"mode": "Text", "text": 5},
                  {"mode": "Text", "text": "A + e = B", "values": {"D[A]": [1]},
                   "settings": {"pH": "x"}}):  # fmt: skip
        try:
            tm.restore_block(block, SOLUTION, notes)
        except Exception as exc:  # pragma: no cover - the assertion says which
            pytest.fail(f"{block!r}: {exc!r}")
    text = " | ".join(notes)
    assert "not a mapping" in text and "'Both' not known" in text and "not text" in text
    assert "D[A] not restored" in text and "settings of the mechanism text" in text


def _notation_blocks() -> list[str]:
    """The ```text blocks of the manual that start with '# notation' (ch. 4, 4.6)."""
    import re
    from pathlib import Path

    manual = Path(__file__).resolve().parents[1] / "docs" / "manual"
    out = []
    for path in sorted(manual.glob("[0-9][0-9]_*.md")):
        for body in re.findall(r"```text\n(.*?)```", path.read_text(encoding="utf-8"), re.S):
            if body.startswith("# notation"):
                out.append(body)
    return out


def test_the_manual_has_notation_examples():
    """Section 4.6 shows checked text examples (and errors)."""
    blocks = _notation_blocks()
    assert len(blocks) >= 5
    assert any(b.startswith("# notation error:") for b in blocks)


@pytest.mark.parametrize("block", _notation_blocks())
def test_manual_notation_block(block):
    """'# notation': the text parses; '# notation error: <message>': exactly that error."""
    first, _, text = block.partition(
        "\n"
    )  # the marker is not part of the text: lines count after it
    parsed = notation.parse(text)
    if first.strip() == "# notation":
        assert parsed.ok, [str(e) for e in parsed.errors]
    else:
        message = first.removeprefix("# notation error:").strip()
        assert [str(e) for e in parsed.errors] == [message]


# ------------------------------------------------------------------ Regressions
def _save_and_load(at: AppTest, downloads: dict, into: AppTest | None = None) -> AppTest:
    """Save the session of `at` and load it into `into` (default: `at` itself)."""
    saved = downloads[SAVE]
    target = into if into is not None else at
    target.sidebar.file_uploader(key="session_upload").set_value(
        [("s.yaml", saved.encode(), "application/x-yaml")]
    ).run()
    return target.run()


@pytest.mark.slow
def test_reloading_a_session_does_not_replay_the_editors_old_widgets(monkeypatch):
    """A Text session saved at pH 7, then the pH changed to 9, loaded again: pH 7."""
    downloads = capture_downloads(monkeypatch)
    at = _fill(_type(_mode(_app(), "Text"), ECE), _ece_values())
    next(c for c in at.checkbox if c.key.startswith("txt_ph_on")).check().run()
    saved = dict(downloads)
    next(n for n in at.number_input if n.key.startswith("txt_ph") and "ref" not in n.key and
         "on" not in n.key).set_value(9.0).run()  # fmt: skip
    _save_and_load(at, saved)
    ph = next(n for n in at.number_input if n.key.startswith("txt_ph") and "ref" not in n.key
              and "on" not in n.key)  # fmt: skip
    assert ph.value == pytest.approx(7.0)


def test_a_surface_text_the_form_cannot_hold_stays_in_text():
    """Couples with different kinetics, or more than three, or n > 1: Tables is refused."""
    two = "A(ads) = B(ads) + e\nB(ads) = C(ads) + e"
    at = _type(_mode(_app(), "Text"), two)
    state = at.session_state["text_state"]
    keys = [k for k in state["values"] if k.endswith(".kinetics")]
    _fill(at, {keys[0]: "Butler–Volmer", keys[1]: "Marcus–Hush–Chidsey"})
    _mode(at, "Tables")
    assert not at.exception
    assert at.segmented_control(key="mech_mode").value == "Text"
    assert any("cannot hold this model" in e for e in _texts(at, at.error))
    four = "A(ads) = B(ads) + e\nB(ads) = C(ads) + e\nC(ads) = D(ads) + e\nD(ads) = E(ads) + e"
    _mode(_type(at, four), "Tables")
    assert at.segmented_control(key="mech_mode").value == "Text"
    _mode(_type(at, "A(ads) = B(ads) + 2e"), "Tables")
    assert at.segmented_control(key="mech_mode").value == "Text"
    assert any("n > 1" in e for e in _texts(at, at.error))


def test_following_the_text_into_mixed_keeps_the_cells_ru():
    """R_u 12 Ω in the solution sidebar, then a text that becomes mixed: R_u 12 Ω there."""
    at = _app()
    at.sidebar.number_input(key="sol_Ru").set_value(12.0).run()
    _type(_mode(at, "Text"), MED)
    ru = next(n for n in at.number_input if n.key.startswith("txt_mRu"))
    assert ru.value == pytest.approx(12.0)


@pytest.mark.slow
def test_a_session_saved_with_a_text_error_keeps_the_last_valid_mechanism(monkeypatch):
    """Saved while a line is wrong: the loaded app shows that text and still runs the last
    valid mechanism."""
    downloads = capture_downloads(monkeypatch)
    at = _fill(_type(_mode(_app(), "Text"), ECE), _ece_values())
    _type(at, ECE + "\nfoo")
    block = yaml.safe_load(downloads[SAVE])["app"]["text"]
    assert block["valid_text"] == ECE
    saved = dict(downloads)  # a fresh app's first run records its own session
    fresh = _save_and_load(at, saved, into=_app())
    assert not fresh.exception
    assert fresh.text_area(key="mech_text").value == ECE + "\nfoo"
    assert "Mechanism complete." in _texts(fresh, fresh.success)


def test_a_value_typed_while_unused_survives_a_trip_to_the_tables():
    """k⁰ typed under Nernstian kinetics has no cell in the tables; Text → Tables → Text
    keeps it."""
    at = _fill(_type(_mode(_app(), "Text"), ECE), {**_ece_values(), "ET[A/B].k0": 0.01})
    _mode(_mode(at, "Tables"), "Text")
    assert at.session_state["text_state"]["values"]["ET[A/B].k0"] == 0.01


def test_restored_settings_outside_their_fields_are_refused():
    """pH 20 or T 1000 in a hand-edited session: named, not drawn into a 0–14 field."""
    from app_parts import text_mode as tm

    for settings in ({"pH": 20}, {"pH_ref": -1}):
        with pytest.raises(ValueError, match="must be from"):
            tm._base_of(SOLUTION, settings)
    with pytest.raises(ValueError, match="must be from"):
        tm._base_of(SURFACE, {"T_K": 1000})


def test_a_surface_alpha_typed_while_unused_survives_a_trip_to_the_form():
    """α of a Nernstian layer couple comes back as typed, not the form's 0.5."""
    at = _type(_mode(_app(), "Text"), "A(ads) = B(ads) + e")
    key = next(k for k in at.session_state["text_state"]["values"] if k.endswith(".alpha"))
    _fill(at, {key: 0.3})
    _mode(_mode(at, "Tables"), "Text")
    assert at.session_state["text_state"]["values"][key] == 0.3
