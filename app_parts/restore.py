"""What a loaded session hands to the Fit tab, and what the Fit tab records for the next save.

A session file (app_parts/session.py) is applied before the sidebar is drawn, but the Fit
tab's widgets exist only once data files are attached again, perhaps several runs later,
and Streamlit drops the state of a widget a run does not draw. So their values wait here
and each is taken by its widget's first draw (take). The data files themselves are never in
a session: the Fit tab records what is attached (reattach) and says, file by file, what is
still missing or is not the file the session was saved with.

Kept apart from session.py so that fit_tab and fit_cv, which session.py reads, do not
import it back.
"""

from __future__ import annotations

import streamlit as st

from echemlab import provenance

FIT_PENDING = "session_fit"  # {widget key: value} of the Fit tab, each taken at its draw
COLUMNS = "session_columns"  # the column mapping to start from (a session's or a fit.yaml's)
EXPECTED = "session_expected"  # {"data": [...], "blanks": [...]}: files still to re-attach
ATTACHED = "session_attached"  # {"data": [...], "blanks": [...]}: this run's attachments
COLUMNS_NOW = "fit_columns_now"  # this run's column mapping, by column name
COLUMNS_KEPT = "fit_columns_kept"  # the last mapping shown, while no data are attached
READ_KEPT = "fit_read_kept"  # the ReadSpec Fit data last built (for a save without data)
FIT_KEPT = "fit_kept"  # {key: value} of the Fit widgets as last drawn (held, like the sidebar)
CONFIG_NOW = "fit_config_now"  # the FitConfig Fit data built this run (its Export config)


def take(key: str) -> None:
    """Right before widget `key` is drawn: a loaded session's value, once; else, when
    Streamlit dropped the widget's state (no data on some run), its last drawn value
    (FIT_KEPT, written by keep_fit), as sidebar.held() does for the sidebar."""
    ss = st.session_state
    pending = ss.get(FIT_PENDING)
    if pending and key in pending:
        ss[key] = pending.pop(key)
    elif key not in ss and key in ss.get(FIT_KEPT, {}):
        ss[key] = ss[FIT_KEPT][key]


def keep_fit(is_fit_key) -> None:
    """At the end of a run: copy the Fit widgets drawn in it (keys for which is_fit_key is
    true) into FIT_KEPT, and the column mapping into COLUMNS_KEPT."""
    ss = st.session_state
    kept = ss.setdefault(FIT_KEPT, {})
    for key in list(ss.keys()):
        if isinstance(key, str) and is_fit_key(key):
            kept[key] = ss[key]
    if ss.get(COLUMNS_NOW) is not None:
        ss[COLUMNS_KEPT] = ss[COLUMNS_NOW]
        # the loaded mapping has been drawn: from now on the user's latest one counts
        ss.pop(COLUMNS, None)
    if ss.get(CONFIG_NOW) is not None:
        ss[READ_KEPT] = ss[CONFIG_NOW].read


def file_records(uploads: list[tuple[str, bytes]]) -> list[dict]:
    """Name, SHA-256 and size of each (name, bytes): what a session keeps of a data file."""
    return [
        {"name": name, "sha256": provenance.sha256(raw), "size_bytes": len(raw)}
        for name, raw in uploads
    ]


def reattach(role: str, uploads: list[tuple[str, bytes]]) -> None:
    """Record this run's files of `role` ("data" or "blanks") and report them against the
    loaded session's list: a file still missing, or one whose bytes differ (by name).

    A file with the session's name but other bytes does not count as re-attached: its
    waveform edits (kept by name and hash) do not apply, and it is named in an error. Once
    every file is back with its hash, the list is done and nothing more is said.
    """
    records = file_records(uploads)
    st.session_state.setdefault(ATTACHED, {})[role] = records
    expected = st.session_state.get(EXPECTED, {}).get(role)
    if not expected:
        return
    got = {r["name"]: r for r in records}
    missing = [e["name"] for e in expected if e["name"] not in got]
    wrong = [(e, got[e["name"]]) for e in expected
             if e["name"] in got and got[e["name"]]["sha256"] != e["sha256"]]  # fmt: skip
    what = "data file" if role == "data" else "blank"
    for e, r in wrong:
        st.error(
            f"{e['name']}: not the {what} the session was saved with (SHA-256 "
            f"{r['sha256'][:12]}…, {r['size_bytes']} bytes; saved: {e['sha256'][:12]}…, "
            f"{e['size_bytes']} bytes). Its edits in the waveform table are not applied: "
            "check that it is the right file."
        )
    if missing:
        st.info(f"From the loaded session, {what}s still to attach: " + ", ".join(missing))
    if not missing and not wrong:
        st.caption(f"Every {what} of the loaded session is attached again; hashes match.")
        st.session_state[EXPECTED].pop(role, None)


COLUMN_KEYS = ("fit_col_potential", "fit_col_current", "fit_col_time", "fit_unit")


def apply_columns(cols: list, ca: bool) -> None:
    """Once data are drawn: a loaded mapping (COLUMNS) into the column and unit widgets,
    each only if this file has it; then it is used up (later choices are the user's)."""
    ss = st.session_state
    saved = ss.pop(COLUMNS, None)
    if not saved:
        return
    by_position = saved.get("by") == "position"
    for quantity in ("potential", "current", "time"):
        if quantity not in saved:
            continue
        value = saved[quantity]
        if value is None:
            if quantity == "time" and not ca:
                ss["fit_col_time"] = "—"  # the session read no time column
            continue
        if by_position:
            ok = isinstance(value, int) and not isinstance(value, bool) and 0 <= value < len(cols)
            name = cols[value] if ok else None
        else:
            name = next((c for c in cols if str(c) == str(value)), None)
        if name is not None:
            ss[f"fit_col_{quantity}"] = name
    if saved.get("unit") is not None:
        ss["fit_unit"] = saved["unit"]


def choice(box, label: str, options: list, key: str, default: int, **kwargs):
    """Keyed selectbox in `box`, starting from a loaded or last drawn value (take) when the
    options still hold it, else from option `default`."""
    ss = st.session_state
    take(key)
    if key in ss and ss[key] not in options:  # another file's column: Streamlit would raise
        del ss[key]
    return box.selectbox(label, options, index=default, key=key, **kwargs)
