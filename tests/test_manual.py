"""
test_manual.py — keeps the user manual (docs/manual/) true to the code.

Every fenced yaml block in docs/manual/*.md is read with the app's own reader. The
block's first line is a marker comment that says which reader, and whether the block
must be valid or must fail:

    # manual: <reader>                   the block must load and validate
    # manual: <reader> error: <message>  loading or validating must fail with <message>

<reader> is one of READERS below:
- mechanism: a mechanism file (top-level keys `schema: 2` and `mechanism` only), read by
  config.mechanism_from_yaml, then checked twice: by MechanismSpec.validate() and by the
  builder's path (tables.spec_to_tables -> tables_to_spec, as the builder loads a file).
  A valid block must pass both and come back from the builder unchanged. An error block's
  <message> must be the whole error: the reader's message, or validate()'s without its
  "mechanism '<name>': " prefix, and the builder's own problems must say the same. So a
  block cannot hide a second fault, and the builder cannot read it differently unnoticed.
- mixed, fit: config.mixed_from_yaml / config.from_yaml, which validate the model on
  reading; <message> must be contained in the error.
- session: config.read_session, as the app's Session → Load reads a file. It checks the
  file's shape only, not the inputs a session restores; <message> must be contained.

A yaml block without a marker fails the test: every example in the manual is checked, so
a format change breaks this test instead of leaving the manual wrong. Blocks fenced as
text (or anything but yaml) are not read. A fence may be indented (inside a list item);
it is dedented first.

The links that lead to the manual are checked too: index.md lists every chapter file that
exists, every chapter link in it resolves, and the About tab, README.md and docs/README.md
point to it.

Chapter 7's quote of the Soft Potato notice is compared with the footer's own text.

Inputs:  docs/manual/*.md, app_parts/about.py, README.md, docs/README.md.
Outputs: pytest results.
"""

from __future__ import annotations

import re
import textwrap
from pathlib import Path

import pytest
import yaml

from echemlab.config import (
    SCHEMA_VERSION,
    from_yaml,
    mechanism_body,
    mechanism_from_yaml,
    mixed_from_yaml,
    read_session,
)
from echemlab.tables import spec_to_tables, tables_to_spec

ROOT = Path(__file__).resolve().parent.parent  # echem-lab/
MANUAL = ROOT / "docs" / "manual"
CHAPTER_RE = re.compile(r"^\d\d_.+\.md$")  # 04_mechanism_files.md; index.md is not one
# An opening fence of three or more backticks and the language yaml/yml (any case), up to
# a closing fence of the same backticks at the same indentation.
FENCE_RE = re.compile(
    r"^([ \t]*)(`{3,})[ \t]*ya?ml[ \t]*\n(.*?)^\1\2[ \t]*$", re.MULTILINE | re.DOTALL | re.I
)
OPENING_RE = re.compile(r"^[ \t]*`{3,}[ \t]*ya?ml[ \t]*$", re.MULTILINE | re.I)
MARKER_RE = re.compile(r"^#\s*manual:\s*(\w+)(?:\s+error:\s*(.+?))?\s*$")
TEXT_FIELDS = {"name", "ox", "red", "kind", "active_form", "notes"}


def _no_text_numbers(spec) -> None:
    """Fail on a number the YAML reader took as text: YAML 1.1 reads 1e-5 and 1.0e10 as
    strings, and validate() does not catch every one."""
    for item in (spec, *spec.species, *spec.transfers, *spec.chemistry):
        for name, value in vars(item).items():
            if name not in TEXT_FIELDS:
                assert not isinstance(value, str), f"{name}: {value!r} read as text"


def _builder(spec):
    """The mechanism as the builder holds it after loading the file, and the builder's
    problems in validate()'s words (table problems first, then validate's)."""
    tables = spec_to_tables(spec)
    # As mechanism_builder sets its pH fields from a loaded file (app_parts/sidebar.py).
    pH = (spec.pH or 7.0) if spec.pH is not None else None
    held, problems = tables_to_spec(
        spec.name, *tables, pH, spec.pH_ref, spec.notes, Ru_ohm=spec.Ru_ohm
    )
    return held, problems + held.problems()


def _mechanism(text: str) -> None:
    """Mechanism file: read, validated, and loaded as the builder loads it."""
    data = yaml.safe_load(text)
    assert set(data) <= {"schema", "mechanism"}, f"not a mechanism file: {sorted(data)}"
    assert data.get("schema") == SCHEMA_VERSION, "a mechanism file says schema: 2"
    spec = mechanism_from_yaml(text)
    _no_text_numbers(spec)
    held, builder_problems = _builder(spec)
    try:
        spec.validate()
    except ValueError as exc:
        prefix = f"mechanism '{spec.name}': "
        message = str(exc).removeprefix(prefix)
        builder = "; ".join(builder_problems)
        assert builder == message, f"builder says {builder!r}, validate() {message!r}"
        raise ValueError(message) from exc
    assert not builder_problems, f"the builder reports {builder_problems}"
    # The builder must hold what the file says (NaN-safe: compared as written).
    assert yaml.safe_dump(mechanism_body(held)) == yaml.safe_dump(mechanism_body(spec))


# marker name -> (callable that raises on an invalid block, whole message required). Later
# chapters add a reader here only if none of these fits their format.
READERS = {
    "mechanism": (_mechanism, True),
    "mixed": (mixed_from_yaml, False),
    "fit": (from_yaml, False),  # validates the model, electrode, waveform and numerics
    "session": (read_session, False),  # the file's shape only
}


def yaml_blocks() -> list[tuple[str, str]]:
    """(id, block text) of every yaml block in the manual, id = file:line."""
    out = []
    for path in sorted(MANUAL.glob("*.md")):
        text = path.read_text(encoding="utf-8")
        for m in FENCE_RE.finditer(text):
            line = text.count("\n", 0, m.start()) + 1
            out.append((f"{path.name}:{line}", textwrap.dedent(m.group(3))))
    return out


BLOCKS = yaml_blocks()


@pytest.mark.parametrize("text", [b for _, b in BLOCKS], ids=[i for i, _ in BLOCKS])
def test_yaml_block(text):
    """Each block loads with its reader, or fails with the message the manual quotes."""
    first = text.splitlines()[0] if text.strip() else ""
    m = MARKER_RE.match(first)
    assert m, f"first line must be '# manual: <reader>[ error: <message>]', got {first!r}"
    name, expected = m.group(1), m.group(2)
    assert name in READERS, f"unknown reader {name!r}; use one of {sorted(READERS)}"
    reader, whole = READERS[name]
    if expected is None:
        reader(text)
        return
    with pytest.raises((ValueError, yaml.YAMLError)) as exc:
        reader(text)
    if whole:
        assert str(exc.value) == expected
    else:
        assert expected in str(exc.value)


def test_every_yaml_fence_is_found():
    """The fence pattern finds every ```yaml block (none skipped by an odd indentation)."""
    opened = sum(
        len(OPENING_RE.findall(p.read_text(encoding="utf-8"))) for p in MANUAL.glob("*.md")
    )
    assert opened == len(BLOCKS) > 0


def test_chapter_four_examples_are_checked():
    """Chapter 4 keeps its tutorial, error and worked-example blocks under test."""
    ids = [i for i, _ in BLOCKS if i.startswith("04_mechanism_files.md:")]
    assert len(ids) >= 10


def test_index_lists_every_chapter():
    """index.md links every chapter file present, and every chapter it links exists."""
    index = (MANUAL / "index.md").read_text(encoding="utf-8")
    linked = set(re.findall(r"\]\((\d\d_[^)#]+\.md)\)", index))
    present = {p.name for p in MANUAL.glob("*.md") if CHAPTER_RE.match(p.name)}
    assert present <= linked, f"not in index.md: {sorted(present - linked)}"
    assert linked <= present, f"linked but missing: {sorted(linked - present)}"


def test_links_point_to_the_manual():
    """The About tab, README.md and docs/README.md lead to the manual."""
    from app_parts import about

    assert about.MANUAL_INDEX == MANUAL / "index.md"
    assert about.MANUAL_INDEX.is_file()
    assert "docs/manual/index.md" in (ROOT / "README.md").read_text(encoding="utf-8")
    assert "manual/index.md" in (ROOT / "docs" / "README.md").read_text(encoding="utf-8")


def test_chapter_seven_quotes_the_citation_notice_verbatim():
    """Chapter 7 gives echem-lab's credit in the approved wording and quotes Soft Potato's
    notice, as about.softpotato_text writes it under a result Soft Potato computed, word
    for word (never paraphrase the author's request)."""
    from app_parts import about
    from echemlab import ECHEMLAB_ACKNOWLEDGEMENT, ECHEMLAB_CREDIT

    text = (MANUAL / "07_traceability.md").read_text(encoding="utf-8")
    quoted = {
        line.removeprefix("> ").removesuffix("\\")
        for line in text.splitlines()
        if line.startswith("> ")
    }
    for line in about.softpotato_text().split("  \n"):
        assert line in quoted, f"notice line not quoted verbatim in chapter 7: {line!r}"
    flat = " ".join(text.split())
    assert ECHEMLAB_CREDIT in flat and ECHEMLAB_ACKNOWLEDGEMENT in flat
    assert flat.index(ECHEMLAB_CREDIT) < flat.index("Soft Potato**, by Oliver")
    # the footer and the pointer lines are gone (M6a-1d)
    assert "Line under the title" not in text and "page footer" not in text


def test_marker_parser():
    """The marker grammar the chapters rely on."""
    assert MARKER_RE.match("# manual: mechanism").groups() == ("mechanism", None)
    m = MARKER_RE.match("# manual: mechanism error: fill in: D.A, ET1.E0")
    assert m.groups() == ("mechanism", "fill in: D.A, ET1.E0")
    assert MARKER_RE.match("# a plain comment") is None


GOOD = """\
schema: 2
mechanism:
  name: E
  species:
  - {name: A, D_cm2_s: 1.0e-05, c_mM: 1.0}
  - {name: B, D_cm2_s: 1.0e-05}
  transfers:
  - {ox: A, red: B, E0: 0.1}
"""


@pytest.mark.parametrize(
    "block, why",
    [
        (GOOD.replace("schema: 2", "schema: 2\nmechansim: x"), "top-level typo"),
        (GOOD.replace("schema: 2", "schema: 3"), "wrong schema"),
        (GOOD.replace("E0: 0.1}", "E0: 0.1, lambda_eV: 0.8}"), "Marcus without k0"),
        (GOOD + "  pH: 0.0\n", "the builder reads pH 0 as 7"),
        (GOOD.replace("1.0e-05, c_mM", "1e-5, c_mM"), "a number read as text"),
    ],
)
def test_harness_refuses(block, why):
    """Audit regressions: blocks the first harness let through."""
    with pytest.raises((AssertionError, ValueError)):
        _mechanism(block)


def test_error_marker_is_the_whole_message():
    """A block cannot hide a second fault behind the one its marker names."""
    block = GOOD.replace("c_mM: 1.0", "c_mM: -1.0")
    assert "concentrations cannot be negative" in _message(block)
    with pytest.raises(AssertionError):
        test_yaml_block("# manual: mechanism error: no species has a bulk concentration\n" + block)


def test_four_backtick_fence_is_read():
    """A yaml block fenced with four backticks is found like a three-backtick one."""
    text = "````yaml\n# manual: mechanism\nschema: 1\n````\n"
    assert [m.group(3) for m in FENCE_RE.finditer(text)] == ["# manual: mechanism\nschema: 1\n"]
    assert len(OPENING_RE.findall(text)) == 1


def _message(block: str) -> str:
    """The error the mechanism reader raises on a block."""
    with pytest.raises(ValueError) as exc:
        _mechanism(block)
    return str(exc.value)
