"""The Manual tab: the user manual (docs/manual/) read inside the app.

Inputs:  docs/manual/index.md (chapter order and titles) and the chapter files it links,
         found from this file's location, so any launcher that runs app.py finds them.
Outputs: the chosen chapter drawn with st.markdown; nothing is written.

Rendering rules, so a chapter reads in the browser as it does on GitHub:
- Headings carry GitHub's ids (``65-ca-series-i-against-t-``), so the manual's own anchor
  links land; Streamlit's automatic ids follow another slug rule.
- The ``# manual: <reader>`` marker line that opens each yaml block (read by
  tests/test_manual.py) stays in the file and is dropped from the page.
- An HTML comment outside code (``<!-- case-tables:...:begin ... -->``, the markers
  literature.case_tables writes around its generated tables) is dropped from the page:
  st.markdown escapes HTML, so it would show as text where GitHub hides it.
- A link to another chapter or to the index becomes an in-page ``#echemlab-manual/...``
  link that a small script (an ``st.components.v2`` component, part of Streamlit) turns
  into a chapter switch plus a scroll to the section; Streamlit opens every other relative
  link in a new browser tab, which would start a new session and lose the user's inputs.
- A link to a file of the repository outside the manual becomes a GitHub link; a link to a
  chapter not yet written, or to a file that is not there, becomes plain text.
- An image on a line of its own (``![caption](../../examples/.../figure.png)``) that is a
  file of echem-lab/ is drawn with st.image from disk, so it shows without a network; one
  that is not there shows its caption in italics.

open_page() and which_model_link() let another part of the page open a chapter here: the
"Which model?" button beside the Model selector opens chapter 10.
"""

from __future__ import annotations

import html
import inspect
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

import streamlit as st

ECHEM_LAB = Path(__file__).resolve().parent.parent  # echem-lab/, whichever launcher ran
MANUAL_DIR = ECHEM_LAB / "docs" / "manual"
INDEX = "index.md"
# Files of echem-lab/ outside the manual are shown on GitHub: a page served from localhost
# cannot open a local file. The repository is the one ch. 1 tells the reader to clone.
REPO_BLOB = "https://github.com/fjcamp0/echem-lab/blob/main/"
LINK_PREFIX = "#echemlab-manual/"  # in-page href the navigation script intercepts

PAGE_KEY = "manual_page"  # the chapter selector
TABS_KEY = "main_tab"  # app.py's tabs, keyed so a button can switch to the Manual tab
TABS_LAST = "main_tab_last"  # the tab open on the last run, kept across a change of tab set
MANUAL_TAB = "Manual"
GUIDE_PAGE = "10_surface_models.md"  # "Choosing and defining a surface model"
# st.tabs tracks the open tab, and lets session state set it, from Streamlit 1.5x on; an
# older one keeps plain tabs and the button only selects the chapter.
TABS_KEYED = {"key", "on_change"} <= set(inspect.signature(st.tabs).parameters)
NAV_KEY = "manual_nav"  # the navigation component
SCROLL_KEY = "manual_scroll"  # (anchor, sequence) of the last link followed

MARKER_RE = re.compile(r"^#\s*manual:")  # same opening as tests/test_manual.py's MARKER_RE
# Up to three spaces, as CommonMark; tests/test_manual_tab.py keeps the manual within that
FENCE_RE = re.compile(r"^ {0,3}(`{3,}|~{3,})(.*)$")
COMMENT_OPEN, COMMENT_CLOSE = "<!--", "-->"  # an HTML comment, kept in the file only
HEADING_RE = re.compile(r"^ {0,3}(#{1,6})[ \t]+(.+?)[ \t]*#*[ \t]*$")
# [text](target), not an image; text may hold one level of brackets
LINK_RE = re.compile(r"(?<!!)\[((?:[^\[\]]|\[[^\]]*\])*)\]\(([^()\s]+)(\s+\"[^\"]*\")?\)")
CODE_SPAN_RE = re.compile(r"(`+)(.+?)\1")
CODE_OR_LINK_RE = re.compile(CODE_SPAN_RE.pattern + "|" + LINK_RE.pattern)  # code wins
ITEM_RE = re.compile(r"^(\d+)\.\s+(.*)$")  # a numbered line of the index's chapter list
LINKED_RE = re.compile(r"^\[([^\]]+)\]\(([^)#\s]+\.md)\)")
IMAGE_LINE_RE = re.compile(r"^ {0,3}!\[([^\]]*)\]\(([^()\s]+)\)\s*$")  # an image alone
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".gif", ".svg")

NAV_JS = """
export default function (component) {
  const { data, setTriggerValue } = component;
  const prefix = "#echemlab-manual/";
  // One listener for the page, always calling this run's setTriggerValue.
  window.__echemlabManualGo = setTriggerValue;
  if (!window.__echemlabManualClick) {
    window.__echemlabManualClick = (event) => {
      const link = event.target.closest ? event.target.closest("a[href]") : null;
      if (!link || !link.getAttribute("href").startsWith(prefix)) return;
      event.preventDefault();
      event.stopPropagation();
      window.__echemlabManualGo("goto", link.getAttribute("href").slice(prefix.length));
    };
    document.addEventListener("click", window.__echemlabManualClick, true);
  }
  // Scroll once per link followed; the chapter may be drawn after this script runs.
  if (data && data.anchor && data.seq !== window.__echemlabManualSeq) {
    window.__echemlabManualSeq = data.seq;
    let tries = 0;
    const look = () => {
      const target = document.getElementById(data.anchor);
      if (target) {
        target.scrollIntoView({ block: "start" });
      } else if (++tries < 60) {
        setTimeout(look, 50);
      }
    };
    look();
  }
}
"""

try:  # st.components.v2 is part of Streamlit (1.51+); without it links do not switch
    _NAV = st.components.v2.component("echemlab_manual_nav", js=NAV_JS)
except Exception:  # noqa: BLE001 - an older or headless Streamlit: the manual still reads
    _NAV = None


@dataclass(frozen=True)
class Entry:
    """One page of the manual: the index, or a chapter as index.md lists it."""

    page: str  # the selector's value: the file name, or "chapter-N" when not linked
    title: str
    number: int | None = None
    file: str | None = None  # None: index.md lists the chapter without a link

    @property
    def written(self) -> bool:
        """True when the chapter's file is linked and on disk."""
        return self.file is not None and (MANUAL_DIR / self.file).is_file()

    @property
    def label(self) -> str:
        """The selector's text: '5. Fit data', or '16. Topic (to be written)' for a
        chapter index.md lists without a file."""
        if self.number is None:
            return self.title
        text = f"{self.number}. {self.title}"
        return text if self.written else f"{text} (to be written)"


def entries(index_text: str | None = None) -> list[Entry]:
    """The index, then every chapter of index.md's numbered list, in its order."""
    if index_text is None:
        index_text = (MANUAL_DIR / INDEX).read_text(encoding="utf-8")
    pages = [Entry(INDEX, "Contents")]
    for line in index_text.splitlines():
        item = ITEM_RE.match(line)  # chapter lines start at column 0; wrapped lines do not
        if not item:
            continue
        number, rest = int(item.group(1)), item.group(2)
        linked = LINKED_RE.match(rest)
        if linked:
            pages.append(Entry(linked.group(2), linked.group(1), number, linked.group(2)))
        else:  # "Literature cases. *To be written.*"
            title = re.sub(r"\*?to be written\.?\*?", "", rest, flags=re.I).strip(" .:")
            pages.append(Entry(f"chapter-{number}", title, number))
    return pages


def _plain(text: str) -> str:
    """Heading text as GitHub renders it, before slugging: no code ticks, emphasis, links."""
    text = LINK_RE.sub(r"\1", text)
    return re.sub(r"[`*]", "", text)


def github_slug(text: str) -> str:
    """The id GitHub gives a heading: lower case; letters, marks, digits, '_', '-' kept;
    spaces to '-'. Superscripts and fractions (k⁰, ½) are dropped, as GitHub drops them."""
    kept = []
    for char in _plain(text).lower():
        cat = unicodedata.category(char)
        if char in " -_" or cat[0] in "LM" or cat in ("Nd", "Nl"):
            kept.append(char)
    return "".join(kept).replace(" ", "-")


def _fence_step(line: str, fence: tuple[str, int] | None) -> tuple[tuple[str, int] | None, bool]:
    """The fence state after `line`, and whether `line` opens or closes a fence.

    A fence closes only on a run of its own character at least as long, with nothing after
    it (CommonMark), so a ``` line inside a ```` block stays code.
    """
    opened = FENCE_RE.match(line)
    if not opened:
        return fence, False
    run, info = opened.group(1), opened.group(2).strip()
    if fence is None:
        if run[0] == "`" and "`" in info:  # not a fence: an inline code span
            return fence, False
        return (run[0], len(run)), True
    if run[0] == fence[0] and len(run) >= fence[1] and not info:
        return None, True
    return fence, False


def blocks(text: str) -> list[tuple]:
    """A chapter split into ('heading', level, text, id) and ('body', markdown) blocks.

    Heading ids follow GitHub (repeats get -1, -2, ...); '#' lines inside code fences are not
    headings; the marker line that opens a yaml (or python) block is dropped, and so are
    HTML comments outside fences (a comment that opens a line runs to its closing '-->').
    """
    out: list[tuple] = []
    body: list[str] = []
    seen: dict[str, int] = {}
    fence: tuple[str, int] | None = None  # (character, length) of the open fence
    drop_marker = False
    in_comment = False  # inside an HTML comment that spans lines

    def flush() -> None:
        if any(line.strip() for line in body):
            out.append(("body", "\n".join(body).strip("\n")))
        body.clear()

    for line in text.splitlines():
        if in_comment or (fence is None and line.lstrip().startswith(COMMENT_OPEN)):
            in_comment = COMMENT_CLOSE not in line
            continue
        was_open = fence is not None
        fence, edge = _fence_step(line, fence)
        if not was_open and edge:
            # a yaml block's marker, and a python one's (chapter 14's example)
            drop_marker = FENCE_RE.match(line).group(2).strip().lower() in ("yaml", "yml",
                                                                            "python")  # fmt: skip
            body.append(line)
            continue
        if was_open:
            if not edge and drop_marker and MARKER_RE.match(line.strip()):
                drop_marker = False
                continue
            drop_marker = False
            body.append(line)
            continue
        heading = HEADING_RE.match(line)
        if heading:
            flush()
            words = heading.group(2)
            slug = github_slug(words)
            out.append(("heading", len(heading.group(1)), words, _unique(slug, seen)))
            continue
        body.append(line)
    flush()
    return out


def _unique(slug: str, seen: dict[str, int]) -> str:
    """GitHub's rule for repeated ids: foo, foo-1, foo-2, never one already given."""
    unique = slug
    while unique in seen:
        seen[slug] += 1
        unique = f"{slug}-{seen[slug]}"
    seen[unique] = 0
    return unique


def rewrite_link(
    target: str, current: str, manual_dir: Path | None = None, navigable: bool = True
) -> str | None:
    """Where a manual link points inside the app; None means show its text only.

    https/mailto links stay (Streamlit opens them in a new tab); '#anchor' stays in the
    page; a chapter or the index becomes LINK_PREFIX + 'file/anchor' (the chapter
    switch; plain text when `navigable` is False, i.e. no script to follow it); a file of
    echem-lab/ outside the manual becomes its GitHub page.
    """
    manual_dir = (manual_dir or MANUAL_DIR).resolve()
    if re.match(r"^([a-z][a-z0-9+.-]*:|//)", target, re.I):  # scheme or protocol-relative
        return target
    path, _, anchor = target.partition("#")
    if not path:
        return f"#{anchor}" if anchor else None
    resolved = (manual_dir / path).resolve()
    if resolved.parent == manual_dir and resolved.suffix == ".md":
        if not resolved.is_file():
            return None  # a chapter still to be written
        if resolved.name == current and anchor:
            return f"#{anchor}"
        if not navigable:
            return None
        return f"{LINK_PREFIX}{resolved.name}" + (f"/{anchor}" if anchor else "")
    root = manual_dir.parent.parent  # echem-lab/
    if resolved.exists() and resolved.is_relative_to(root):
        url = REPO_BLOB + resolved.relative_to(root).as_posix()
        return url + (f"#{anchor}" if anchor else "")
    return None


def rewrite_links(markdown: str, current: str, manual_dir: Path | None = None) -> str:
    """Every link of a body block rewritten by rewrite_link; code is left alone."""
    out: list[str] = []
    fence = None
    for line in markdown.split("\n"):
        was_open = fence is not None
        fence, edge = _fence_step(line, fence)
        if was_open or edge:
            out.append(line)
            continue
        out.append(CODE_OR_LINK_RE.sub(lambda m: _link(m, current, manual_dir), line))
    return "\n".join(out)


def _link(match: re.Match, current: str, manual_dir: Path | None) -> str:
    """One rewritten [text](target); a code span comes back as it was."""
    if match.group(1):
        return match.group(0)
    text, target, title = match.group(3), match.group(4), match.group(5) or ""
    href = rewrite_link(target, current, manual_dir, navigable=_NAV is not None)
    return text if href is None else f"[{text}]({href}{title})"


def image_path(target: str, manual_dir: Path | None = None) -> Path | None:
    """The file an image link of the manual points at, if it is an image inside echem-lab/."""
    manual_dir = (manual_dir or MANUAL_DIR).resolve()
    if re.match(r"^([a-z][a-z0-9+.-]*:|//)", target, re.I):
        return None  # a web image would need a network; the manual keeps its figures local
    resolved = (manual_dir / target.partition("#")[0]).resolve()
    root = manual_dir.parent.parent  # echem-lab/
    ok = resolved.suffix.lower() in IMAGE_SUFFIXES and resolved.is_relative_to(root)
    return resolved if ok and resolved.is_file() else None


def split_images(markdown: str) -> list[tuple[str, ...]]:
    """A body block as ('md', text) and ('image', caption, target) parts, in order; an image
    counts only on a line of its own and outside code fences."""
    parts: list[tuple[str, ...]] = []
    text: list[str] = []
    fence = None
    for line in markdown.split("\n"):
        was_open = fence is not None
        fence, edge = _fence_step(line, fence)
        image = None if (was_open or edge) else IMAGE_LINE_RE.match(line)
        if image is None:
            text.append(line)
            continue
        if any(t.strip() for t in text):
            parts.append(("md", "\n".join(text).strip("\n")))
        text = []
        parts.append(("image", image.group(1), image.group(2)))
    if any(t.strip() for t in text):
        parts.append(("md", "\n".join(text).strip("\n")))
    return parts


def _emphasis(text: str) -> str:
    """**bold** and *emphasis* of a heading's text outside code."""
    text = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", text)
    return re.sub(r"\*([^*]+)\*", r"<em>\1</em>", text)


def heading_html(level: int, text: str, anchor: str) -> str:
    """A heading one level below the page's (the app's title is the h1), with GitHub's id."""
    parts = CODE_SPAN_RE.split(text)  # text, ticks, code, ticks, code, ..., text
    inner = "".join(
        _emphasis(html.escape(p)) if i % 3 == 0 else f"<code>{html.escape(parts[i + 1])}</code>"
        for i, p in enumerate(parts)
        if i % 3 != 2
    )
    tag = f"h{min(level + 1, 6)}"
    return f'<{tag} data-anchor="{html.escape(anchor)}">{inner}</{tag}>'


def first_anchor(page: str) -> str | None:
    """The id of a page's first heading: where a link without an anchor lands."""
    path = MANUAL_DIR / page
    if not path.is_file():
        return None
    return next((b[3] for b in blocks(path.read_text(encoding="utf-8")) if b[0] == "heading"), None)


def _follow_link() -> None:
    """A chapter link was clicked: switch the selector and ask for a scroll to its anchor."""
    result = st.session_state.get(NAV_KEY)
    target = getattr(result, "goto", None) if result is not None else None
    if not target:
        return
    page, _, anchor = str(target).partition("/")
    if page not in {e.page for e in entries()}:
        return
    st.session_state[PAGE_KEY] = page
    seq = st.session_state.get(SCROLL_KEY, ("", 0))[1] + 1
    st.session_state[SCROLL_KEY] = (anchor or first_anchor(page) or "", seq)


def render_page(entry: Entry) -> None:
    """One page of the manual, or a note that the chapter is still to be written."""
    if not (entry.page == INDEX or entry.written):
        st.info(f"Chapter {entry.number}, *{entry.title}*, is to be written.")
        return
    text = (MANUAL_DIR / entry.file if entry.file else MANUAL_DIR / INDEX).read_text(
        encoding="utf-8"
    )
    current = entry.file or INDEX
    for block in blocks(text):
        if block[0] == "heading":
            st.markdown(heading_html(block[1], block[2], block[3]), unsafe_allow_html=True)
            continue
        for part in split_images(block[1]):
            if part[0] == "md":
                st.markdown(rewrite_links(part[1], current))
                continue
            path = image_path(part[2])
            if path is None:
                st.markdown(f"*{part[1]}*")
            else:
                st.image(str(path), caption=part[1] or None)


def open_page(page: str, anchor: str = "") -> None:
    """Show manual page `page` (at `anchor`, else its top) in the Manual tab, opening the
    tab where Streamlit allows it. A widget callback: it runs before the page is drawn."""
    st.session_state[PAGE_KEY] = page
    seq = st.session_state.get(SCROLL_KEY, ("", 0))[1] + 1
    st.session_state[SCROLL_KEY] = (anchor or first_anchor(page) or "", seq)
    if TABS_KEYED:
        st.session_state[TABS_KEY] = MANUAL_TAB
    else:
        st.toast("Chapter 10 is selected in the Manual tab: open the tab to read it.")


def which_model_link(box) -> None:
    """The *Which model?* button beside the Model selector: chapter 10 in the Manual tab."""
    box.button(
        "Which model?", key="which_model", type="tertiary", icon=":material/help:",
        on_click=open_page, args=(GUIDE_PAGE,),
        help="Choosing and defining a surface model: what each model assumes, what it does "
        "to a CV, and how to decide between candidates by fitting them. Opens chapter 10 "
        "in the Manual tab.",
    )  # fmt: skip


def tab_manual() -> None:
    """The Manual tab: a chapter selector in the index's order and the chosen chapter."""
    pages = entries()
    by_page = {e.page: e for e in pages}
    if st.session_state.get(PAGE_KEY) not in by_page:  # a chapter renamed since last run
        st.session_state[PAGE_KEY] = INDEX
    if _NAV is not None:
        anchor, seq = st.session_state.get(SCROLL_KEY, ("", 0))
        _NAV(key=NAV_KEY, data={"anchor": anchor, "seq": seq}, on_goto_change=_follow_link)
    page = st.selectbox(
        "Chapter",
        list(by_page),
        format_func=lambda p: by_page[p].label,
        key=PAGE_KEY,
        help="The manual in this copy's docs/manual/ folder. A link to another chapter "
        "switches the chapter here.",
    )
    render_page(by_page[page])
