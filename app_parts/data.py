"""Reading uploaded data files into tables for the Fit tab."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from echemlab import io, palmsens, spelec


@st.cache_data(show_spinner=False, max_entries=64)
def read_file(name: str, raw: bytes) -> list[tuple[str, pd.DataFrame]]:
    """Parse an upload once; reruns reuse the tables. One table per curve it holds.

    A text export is one curve. A PalmSens session or a DropView SPELEC .exp holds one
    per measurement and scan, named "<file> › <measurement> · scan k"; its table carries
    the technique and the instrument's method values in .attrs.
    """
    reader = None
    if name.lower().endswith(".pssession"):
        reader = palmsens.read_session
    elif spelec.is_exp(name):
        reader = spelec.read_exp
    if reader is not None:
        out = []
        for c in reader(raw):
            df = c.table
            df.attrs = {"technique": c.technique, "meta": c.meta}
            out.append((f"{name} › {c.label}", df))
        return out
    return [(name, io.read_numeric_table(raw))]


def _column_index(cols: list, quantity: str, fallback: int) -> int:
    """Index of the column named like `quantity` (io.find_column), else fallback."""
    hit = io.find_column(cols, quantity)
    return hit if hit is not None else min(fallback, len(cols) - 1)
