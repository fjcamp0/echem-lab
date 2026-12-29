"""
test_surface_model_guide.py — manual chapter 10 and its "Which model?" button.

Checks that the chapter's signature table is the gallery's (signatures.md, row for row),
that its figures resolve to the gallery's files and are drawn as images in the Manual tab,
how image lines are split from the text, and that the *Which model?* button beside the
Model selector opens chapter 10 in the Manual tab, which then stays open across a switch of
model kind (whose tab set differs).

Inputs:  docs/manual/10_surface_models.md, examples/surface_model_gallery/, app.py,
         app_parts/manual_tab.py.
Outputs: pytest results.
"""

from __future__ import annotations

from streamlit.testing.v1 import AppTest
from test_app import APP, APP_TIMEOUT, MIXED_KIND

from app_parts import manual_tab as mt

GUIDE = mt.MANUAL_DIR / mt.GUIDE_PAGE
GALLERY = mt.ECHEM_LAB / "examples" / "surface_model_gallery"


def _guide_script():
    """The Manual tab alone, opened on chapter 10."""
    import streamlit as st

    from app_parts.manual_tab import GUIDE_PAGE, PAGE_KEY, tab_manual

    st.session_state.setdefault(PAGE_KEY, GUIDE_PAGE)
    tab_manual()


def test_guide_is_in_the_index():
    """Chapter 10 is the page the button opens, listed in index.md and written."""
    entry = next(e for e in mt.entries() if e.page == mt.GUIDE_PAGE)
    assert entry.number == 10 and entry.written
    assert entry.title == "Choosing and defining a surface model"


def test_signature_table_is_the_gallery_s():
    """Every line of the gallery's signatures.md stands in the chapter as it is, so a
    regenerated gallery that changes a number fails here until the page follows."""
    page = GUIDE.read_text(encoding="utf-8").splitlines()
    table = (GALLERY / "signatures.md").read_text(encoding="utf-8").splitlines()
    missing = [row for row in table if row.strip() and row not in page]
    assert not missing


def test_every_manual_image_is_a_local_file():
    """Each image line of the manual points at an image file inside echem-lab/; chapter 10
    shows the gallery's three figures."""
    targets = []
    for path in sorted(mt.MANUAL_DIR.glob("*.md")):
        for block in mt.blocks(path.read_text(encoding="utf-8")):
            if block[0] == "body":
                targets += [p[2] for p in mt.split_images(block[1]) if p[0] == "image"]
    assert [t for t in targets if mt.image_path(t) is None] == []
    shown = {mt.image_path(t).name for t in targets}
    assert {"cvs_by_rate.png", "overlay_100mVs.png", "cycles_loss.png"} <= shown


def test_split_images_and_image_path():
    """An image counts only on a line of its own outside code; a web image, a missing file
    and a file that is not an image give no path."""
    text = "a\n![cap](x.png)\nb\n```text\n![in code](y.png)\n```\nsee ![inline](z.png)"
    parts = mt.split_images(text)
    assert parts[0] == ("md", "a") and parts[1] == ("image", "cap", "x.png")
    assert parts[2][0] == "md" and "![in code](y.png)" in parts[2][1]
    assert "see ![inline](z.png)" in parts[2][1] and len(parts) == 3
    fig = "../../examples/surface_model_gallery/cvs_by_rate.png"
    assert mt.image_path(fig) == GALLERY / "cvs_by_rate.png"
    assert mt.image_path("https://example.org/a.png") is None
    assert mt.image_path("../../examples/surface_model_gallery/none.png") is None
    assert mt.image_path("../../examples/surface_model_gallery/README.md") is None


def test_guide_renders_its_figures():
    """Chapter 10 in the Manual tab: no exception or error, its title, and three images."""
    at = AppTest.from_function(_guide_script, default_timeout=APP_TIMEOUT).run()
    assert not at.exception and not at.error
    assert at.selectbox(key=mt.PAGE_KEY).value == mt.GUIDE_PAGE
    assert any("Choosing and defining a surface model" in m.value for m in at.markdown)
    assert len(at.get("image")) == 3


def test_which_model_opens_the_guide_in_the_manual_tab():
    """*Which model?* in the header row selects chapter 10 and the Manual tab; the Manual
    tab stays open when the kind switches to Mixed (no Series tab) and back."""
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    assert not at.exception
    button = at.button(key="which_model")
    assert button.label == "Which model?"
    button.click().run()
    assert not at.exception
    assert at.session_state[mt.PAGE_KEY] == mt.GUIDE_PAGE
    if not mt.TABS_KEYED:  # an older Streamlit: the chapter is selected, the tab is not
        return
    assert at.session_state[mt.TABS_KEY] == mt.MANUAL_TAB
    manual = at.tabs[[t.label for t in at.tabs].index(mt.MANUAL_TAB)]
    assert manual.selectbox(key=mt.PAGE_KEY).value == mt.GUIDE_PAGE
    assert any("Choosing and defining a surface model" in m.value for m in manual.markdown)
    for kind in (MIXED_KIND, "Solution"):
        at.segmented_control(key="model_kind").set_value(kind).run()
        assert not at.exception
        assert at.session_state[mt.TABS_KEY] == mt.MANUAL_TAB, kind
