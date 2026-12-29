"""
test_manual_tab.py — the Manual tab (app_parts/manual_tab.py).

Checks that the tab sits between *Fit data* and *About* in every tab layout app.py builds,
that every page index.md lists renders without an exception or an error element, that the
`# manual: <reader>` marker lines stay in the files but not on the page, that every anchor
link of the manual lands on a heading id the tab gives, how links are rewritten, and that
a chapter missing on disk says it is to be written.

Inputs:  app.py, app_parts/manual_tab.py, docs/manual/*.md.
Outputs: pytest results.
"""

from __future__ import annotations

import re
from pathlib import Path
from types import SimpleNamespace

import pytest
from streamlit.testing.v1 import AppTest
from test_app import APP, APP_TIMEOUT, MIXED_KIND

from app_parts import manual_tab as mt

MARKER_LINE = re.compile(r"^\s*#\s*manual:")  # a marker line as it stands in a yaml block


def _manual_script():
    """The Manual tab alone, without the model above it."""
    from app_parts.manual_tab import tab_manual

    tab_manual()


def _manual_app() -> AppTest:
    """An AppTest of the Manual tab alone, run once."""
    return AppTest.from_function(_manual_script, default_timeout=APP_TIMEOUT).run()


def _ids(page: str) -> set[str]:
    """The heading ids the tab gives one page."""
    text = (mt.MANUAL_DIR / page).read_text(encoding="utf-8")
    return {b[3] for b in mt.blocks(text) if b[0] == "heading"}


def test_entries_follow_the_index():
    """The selector lists Contents, then every chapter of index.md, in its order; every
    chapter is written, chapter 8 included (a chapter without a link would read 'to be
    written', test_a_chapter_missing_on_disk_is_to_be_written)."""
    pages = mt.entries()
    assert pages[0].page == mt.INDEX and pages[0].label == "Contents"
    numbers = [e.number for e in pages[1:]]
    assert numbers == sorted(numbers) and numbers[0] == 1
    on_disk = sorted(p.name for p in mt.MANUAL_DIR.glob("[0-9][0-9]_*.md"))
    assert [e.file for e in pages if e.written] == on_disk
    eight = next(e for e in pages if e.number == 8)
    assert eight.written and eight.label == "8. Literature cases"


def test_every_anchor_link_lands_on_a_heading():
    """Each '#anchor' in the manual, in its own chapter or another, is an id the tab gives
    (GitHub's slug rule: ½ and ⁰ dropped, δ kept, repeats numbered)."""
    pages = [mt.INDEX] + [e.file for e in mt.entries() if e.written]
    ids = {page: _ids(page) for page in pages}
    missing = []
    for page in pages:
        text = (mt.MANUAL_DIR / page).read_text(encoding="utf-8")
        for target in re.findall(r"\]\(([^)\s]+)\)", text):
            path, _, anchor = target.partition("#")
            if anchor and not target.startswith("http") and anchor not in ids[path or page]:
                missing.append(f"{page}: {target}")
    assert not missing
    assert "65-ca-series-i-against-t-" in ids["06_series.md"]
    assert "66-k-and-k_s-from-δe_p" in ids["06_series.md"]


def test_github_slug_and_repeats():
    """The slug rule on the cases checked against GitHub, and repeated headings."""
    assert mt.github_slug("6.5 CA series: I against t^-½") == "65-ca-series-i-against-t-"
    assert mt.github_slug("3.4 Mixed surface–solution models") == "34-mixed-surfacesolution-models"
    assert mt.github_slug("`.nan` and `null`") == "nan-and-null"
    heads = [
        b[3] for b in mt.blocks("# A\n## Downloads\ntext\n## Downloads\n") if b[0] == "heading"
    ]
    assert heads == ["a", "downloads", "downloads-1"]


def test_blocks_skip_code_and_drop_only_the_marker():
    """'#' lines inside a fence are not headings; the yaml marker goes, the yaml stays; a
    text block's first line is kept even if it looks like a marker."""
    text = (
        "# T\n```yaml\n# manual: mechanism\nschema: 1\n# a comment\n```\n"
        "```text\n# manual: x\n```\n"
    )
    out = mt.blocks(text)
    assert [b[0] for b in out] == ["heading", "body"]
    body = out[1][1]
    assert "schema: 1" in body and "# a comment" in body
    assert body.count("# manual:") == 1 and "```text\n# manual: x" in body


def test_blocks_drop_html_comments_outside_code_only():
    """A one-line and a multi-line HTML comment go from the page; one inside a fence stays,
    and the text after the comment is kept."""
    text = (
        "<!-- case-tables:x:begin (generated) -->\nTable\n<!-- case-tables:x:end -->\n"
        "<!-- two\nlines -->\nafter\n```html\n<!-- kept -->\n```\n"
    )
    body = mt.blocks(text)[0][1]
    assert "case-tables" not in body and "two" not in body and "lines -->" not in body
    assert "Table" in body and "after" in body and "<!-- kept -->" in body


@pytest.mark.parametrize(
    ("target", "expected"),
    [
        ("05_fit_data.md#53-step-1-data", "#echemlab-manual/05_fit_data.md/53-step-1-data"),
        ("05_fit_data.md", "#echemlab-manual/05_fit_data.md"),
        ("#11-get-a-copy", "#11-get-a-copy"),
        ("01_getting_started.md#12-first-start", "#12-first-start"),  # same chapter
        ("index.md", "#echemlab-manual/index.md"),
        ("https://docs.astral.sh/uv/", "https://docs.astral.sh/uv/"),
        ("../../CHANGELOG.md", mt.REPO_BLOB + "CHANGELOG.md"),
        ("../../no_such_file.md", None),
        ("16_not_written.md", None),  # a chapter not written yet: plain text
        ("../../../../outside.md", None),
    ],
)
def test_rewrite_link(target, expected):
    """Chapter, anchor, index, external and repo-file links, as the tab rewrites them."""
    assert mt.rewrite_link(target, "01_getting_started.md") == expected


def test_rewrite_links_leaves_code_alone():
    """A link inside a code span or a fence is not touched; one outside is."""
    text = "`[a](05_fit_data.md)` and [b](05_fit_data.md)\n```text\n[c](index.md)\n```"
    out = mt.rewrite_links(text, "01_getting_started.md")
    assert "`[a](05_fit_data.md)`" in out and "[c](index.md)" in out
    assert "[b](#echemlab-manual/05_fit_data.md)" in out
    assert mt.rewrite_links("[x](16_not_written.md)", "index.md") == "x"


def test_heading_html_carries_the_id():
    """A heading drawn one level down, with GitHub's id and its code and emphasis."""
    out = mt.heading_html(3, "`chemistry` <and> *more*", "chemistry-and-more")
    assert out == (
        '<h4 data-anchor="chemistry-and-more"><code>chemistry</code> &lt;and&gt; <em>more</em></h4>'
    )


def test_following_a_link_switches_the_chapter(monkeypatch):
    """The navigation component's 'goto' switches the selector and asks for a scroll to the
    section, or to the chapter's title when the link has no anchor; unknown pages do
    nothing."""
    state = {mt.NAV_KEY: SimpleNamespace(goto="06_series.md/65-ca-series-i-against-t-")}
    monkeypatch.setattr(mt, "st", SimpleNamespace(session_state=state))
    mt._follow_link()
    assert state[mt.PAGE_KEY] == "06_series.md"
    assert state[mt.SCROLL_KEY] == ("65-ca-series-i-against-t-", 1)
    state[mt.NAV_KEY] = SimpleNamespace(goto="index.md")
    mt._follow_link()
    assert state[mt.PAGE_KEY] == "index.md"
    assert state[mt.SCROLL_KEY] == ("echem-lab-user-manual", 2)
    state[mt.NAV_KEY] = SimpleNamespace(goto="99_nothing.md")
    mt._follow_link()
    assert state[mt.PAGE_KEY] == "index.md"


def test_every_page_renders_without_markers():
    """Every page of the selector renders with no exception and no error element; marker
    lines are in the files but not on the page; a chapter not written yet says so."""
    at = _manual_app()
    assert not at.exception
    pages = at.selectbox(key=mt.PAGE_KEY).options
    assert len(pages) == len(mt.entries())
    for label, entry in zip(pages, mt.entries(), strict=True):
        assert label == entry.label
        at.selectbox(key=mt.PAGE_KEY).set_value(entry.page).run()
        assert not at.exception and not at.error, entry.page
        shown = "\n".join(m.value for m in at.markdown)
        assert not any(MARKER_LINE.match(line) for line in shown.splitlines()), entry.page
        assert "<!--" not in shown and "-->" not in shown, entry.page
        if entry.written:
            assert entry.title.split(",")[0] in shown
        elif entry.page != mt.INDEX:
            assert any("is to be written" in i.value for i in at.info)
    marked = (mt.MANUAL_DIR / "04_mechanism_files.md").read_text(encoding="utf-8")
    assert sum(bool(MARKER_LINE.match(line)) for line in marked.splitlines()) > 5


def test_a_chapter_missing_on_disk_is_to_be_written(monkeypatch, tmp_path: Path):
    """A chapter index.md links but the folder lacks reads 'to be written', not an error."""
    (tmp_path / "index.md").write_text(
        "# Manual\n\n1. [Getting started](01_start.md): x.\n2. [Gone](02_gone.md): y.\n",
        encoding="utf-8",
    )
    (tmp_path / "01_start.md").write_text("# 1. Getting started\n\nSee [2](02_gone.md).\n")
    monkeypatch.setattr(mt, "MANUAL_DIR", tmp_path)
    pages = mt.entries()
    assert [e.label for e in pages] == ["Contents", "1. Getting started", "2. Gone (to be written)"]
    at = _manual_app()
    at.selectbox(key=mt.PAGE_KEY).set_value("02_gone.md").run()
    assert not at.exception and not at.error
    assert any("Chapter 2, *Gone*, is to be written." in i.value for i in at.info)
    at.selectbox(key=mt.PAGE_KEY).set_value("01_start.md").run()
    assert any("See 2." in m.value for m in at.markdown)  # the dead link is plain text


def _manual_tab_index(at: AppTest) -> int:
    """The Manual tab's position, after checking it sits between Fit data and About."""
    labels = [t.label for t in at.tabs]
    i = labels.index("Manual")
    assert labels[i - 1] == "Fit data" and labels[i + 1] == "About" and labels[-1] == "About"
    return i


@pytest.mark.slow
def test_manual_tab_in_every_layout():
    """Solution, surface, mixed (incomplete) and builder (incomplete) layouts all carry the
    Manual tab between Fit data and About, and it shows the contents and the selector."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    assert not at.exception
    i = _manual_tab_index(at)
    assert any("echem-lab user manual" in m.value for m in at.tabs[i].markdown)
    assert at.tabs[i].selectbox(key=mt.PAGE_KEY).value == mt.INDEX
    at.segmented_control(key="model_kind").set_value("Surface-confined").run()
    assert not at.exception
    _manual_tab_index(at)
    at.segmented_control(key="model_kind").set_value(MIXED_KIND).run()
    assert not at.exception
    i = _manual_tab_index(at)
    assert [t.label for t in at.tabs] == ["Simulate", "Fit data", "Manual", "About"]
    assert any("echem-lab user manual" in m.value for m in at.tabs[i].markdown)
    at.segmented_control(key="model_kind").set_value("Solution").run()
    at.sidebar.selectbox[0].set_value("Custom (builder)").run()
    assert not at.exception
    i = _manual_tab_index(at)
    assert any("echem-lab user manual" in m.value for m in at.tabs[i].markdown)
    about = " ".join(m.value for m in at.tabs[i + 1].markdown)
    assert "the *Manual* tab" in about


def test_fence_and_link_variants(monkeypatch):
    """A ``` line inside a ```` block, or '~~~ x' inside ~~~, stays
    code; links with a title and protocol-relative links are kept; without the navigation
    component a chapter link is plain text, not a link that does nothing."""
    four = "````text\n```\n[a](05_fit_data.md)\n````\n[b](05_fit_data.md)"
    out = mt.rewrite_links(four, "index.md")
    assert "[a](05_fit_data.md)" in out and "[b](#echemlab-manual/05_fit_data.md)" in out
    tilde = "~~~text\n~~~ not a close\n[a](index.md)\n~~~"
    assert mt.rewrite_links(tilde, "01_getting_started.md") == tilde
    heads = mt.blocks("````text\n```\n# not a heading\n````\n  ## Indented\n")
    assert [b[0] for b in heads] == ["body", "heading"] and heads[1][3] == "indented"
    titled = mt.rewrite_links('[F](05_fit_data.md "Fit")', "index.md")
    assert titled == '[F](#echemlab-manual/05_fit_data.md "Fit")'
    assert mt.rewrite_link("//example.org/a", "index.md") == "//example.org/a"
    monkeypatch.setattr(mt, "_NAV", None)
    assert mt.rewrite_links("[F](05_fit_data.md#53-step-1-data)", "index.md") == "F"
    assert mt.rewrite_links("[s](01_getting_started.md#11-get-a-copy)",
                            "01_getting_started.md") == "[s](#11-get-a-copy)"  # fmt: skip


def test_slug_collisions_and_bold():
    """foo, foo, foo-1 get three distinct ids, as GitHub's slugger
    gives; bold in a heading is bold, not nested emphasis."""
    heads = [b[3] for b in mt.blocks("# foo\n# foo\n# foo-1\n") if b[0] == "heading"]
    assert heads == ["foo", "foo-1", "foo-1-1"]
    assert mt.heading_html(2, "**B** and *e*", "b") == (
        '<h3 data-anchor="b"><strong>B</strong> and <em>e</em></h3>'
    )


def test_indented_fences_and_code_in_headings():
    """Four spaces is indented code, not a fence (the headings and
    links after it still work), and every fence of the manual is indented at most three
    spaces, so none escapes the splitter; '*' inside a heading's code stays literal."""
    out = mt.blocks("    ```\n\n## Section\n\n[F](05_fit_data.md)")
    assert [b[0] for b in out] == ["body", "heading", "body"]
    deep = [
        f"{p.name}:{n}"
        for p in mt.MANUAL_DIR.glob("*.md")
        for n, line in enumerate(p.read_text(encoding="utf-8").splitlines(), 1)
        if re.match(r"^ {4,}(`{3,}|~{3,})", line)
    ]
    assert not deep, f"fence indented 4+ spaces (the Manual tab would not hide its marker): {deep}"
    assert mt.heading_html(1, "`a*b*c` *d*", "x") == (
        '<h2 data-anchor="x"><code>a*b*c</code> <em>d</em></h2>'
    )
