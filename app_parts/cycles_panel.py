"""Which cycles of a multi-cycle CV the Fit data tab fits, under step 1.

The batch fitter fits a multi-cycle file in three ways, fit.yaml's `cycles`: `all`,
`each`, a cycle k. The app offers the same, through the same code (batch.count_cycles and
batch._cycle_cut: cycles counted on the recorded potential, the first cycle's programme),
plus its own default, **cycle 1**, which is what the tab always did: the whole file
simulated with one cycle, the points past it dropped by fit._prepare.

- cycle 1 (default): unchanged, the file as it is, `n_cycles = 1`.
- cycle k: cycle k cut from each file, time from 0, simulated from rest at E_start (only a
  CPE keeps the earlier cycles' memory, fit.Sweep.cycles_before).
- all cycles: one fit of every complete cycle, simulated with as many cycles.
- each cycle: one fit per cycle k, every ticked file's cycle k fitted together (the tab's
  shared parameters), results listed per cycle.

The selector is drawn only when a ticked CV file holds more than one complete cycle: with
single-cycle files every mode is the old path, so the choice is inert and hidden (its value
is kept for the session; the exported fit.yaml keeps `all` and `each` and says cycle 1 for
a cycle k, which these files do not hold).

fit.yaml: the app writes `cycles: 1` for its default and `cycles: all` explicitly, because
a file without the key means `all` to fit_folder.py and cycle 1 to the app (app_yaml,
widgets).

Inputs:  the ticked files' arrays. Outputs: a Choice, and the fit.Sweep of a file in it.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from types import SimpleNamespace

import numpy as np
import streamlit as st

from app_parts import restore as rs
from echemlab import batch, fit
from echemlab.config import FitConfig
from echemlab.config import to_yaml as config_to_yaml

MODE_KEY = "fit_cycles"
K_KEY = "fit_cycle_k"
DEFAULT = "1"
MODES = {
    "1": "Cycle 1",
    "k": "Cycle k",
    "all": "All cycles, one fit",
    "each": "Each cycle, one fit per cycle",
}
K_RANGE = (2, 100_000)  # cycle k ≥ 2: cycle 1 is the default mode
# Between a file and its cycle in a fitted curve's name, as batch.fit_one writes it.
SEP = " › cycle"


@dataclass(frozen=True)
class Choice:
    """The cycle mode of this run: what is fitted (`mode`, `k`) and what was found."""

    mode: str = DEFAULT  # a key of MODES; DEFAULT when the selector is hidden
    k: int = 2  # with mode "k"
    counts: dict = field(default_factory=dict)  # file -> complete cycles found
    notes: dict = field(default_factory=dict)  # file -> what cycle counting left out
    stored: str | int = 1  # fit.yaml's `cycles` (kept while the selector is hidden)

    @property
    def cycles(self) -> list[int | None]:
        """The fits to run: [None] for one fit, [1, ..., N] for each cycle."""
        if self.mode != "each":
            return [None]
        return list(range(1, max(max(self.counts.values(), default=1), 1) + 1))

    def files_in(self, cycle: int | None) -> list[str] | None:
        """The files that hold cycle `cycle`; None (every file) for one fit or cycle 1."""
        if cycle is None or cycle == 1:
            return None
        return [f for f, n in self.counts.items() if n >= cycle]


def config_value(mode: str, k: int) -> str | int:
    """fit.yaml's `cycles` for a mode of the selector."""
    return {"1": 1, "k": int(k), "all": "all", "each": "each"}[mode]


def widgets(cycles) -> dict:
    """A fit.yaml's `cycles` (None: no key) as the selector's values; {} for the default."""
    if cycles is None or cycles == 1:
        return {}
    if cycles in ("all", "each"):
        return {MODE_KEY: cycles}
    return {MODE_KEY: "k", K_KEY: int(cycles)}


def stored_value(known: dict) -> str | int:
    """fit.yaml's `cycles` from the selector's values as last drawn or loaded."""
    mode = known.get(MODE_KEY, DEFAULT)
    if mode not in MODES:
        mode = DEFAULT
    return config_value(mode, int(known.get(K_KEY, K_RANGE[0])))


def app_yaml(cfg: FitConfig) -> str:
    """The fit.yaml the app exports: config.to_yaml, plus `cycles: all` written out (to_yaml
    leaves the default out, and the app reads a file without the key as cycle 1)."""
    text = config_to_yaml(cfg)
    if cfg.waveform.technique == "CV" and cfg.cycles == "all":
        text += "cycles: all\n"
    return text


def file_of(name: str) -> str:
    """The file a fitted curve's name belongs to ("a.txt › cycle 2" → "a.txt")."""
    return name.split(SEP, 1)[0]


def label(name: str, record: dict | None) -> str:
    """The fitted curve's name: the file, and the cycle(s) fitted (record from sweep; None
    in the default mode, which keeps the file's name)."""
    if record is None:
        return name
    if "fitted" in record:
        return f"{name}{SEP} {record['fitted']}"
    n = record["in_file"]
    return f"{name}{SEP} 1" if n <= 1 else f"{name}{SEP}s 1–{n}"


def count(E) -> tuple[int, str]:
    """Complete cycles of one recorded CV and what was left out (batch.count_cycles)."""
    bounds, note = batch.count_cycles(np.asarray(E, float))
    return len(bounds), note


def controls(files: dict, technique: str) -> tuple[Choice, list[str]]:
    """The selector under the waveform table, for `files` {name: E}; (choice, errors).

    Drawn only for a CV with a file holding several complete cycles; otherwise the choice
    is the default and the stored value waits for the next draw.
    """
    ss = st.session_state
    known = {**(ss.get(rs.FIT_KEPT) or {}), **(ss.get(rs.FIT_PENDING) or {})}
    if technique != "CV":
        return Choice(stored="all"), []
    counts, notes = {}, {}
    for name, E in files.items():
        counts[name], note = count(E)
        if note:
            notes[name] = note
    n_max = max(counts.values(), default=0)
    if n_max <= 1:  # nothing to choose: the old path, whatever is stored
        # A cycle k ≥ 2 kept from a multi-cycle file is not in these files: fit_folder would
        # refuse every one, so the export says cycle 1, what is fitted. `all` and `each` fit
        # any file and are kept. The session keeps k for the next multi-cycle file.
        stored = stored_value(known)
        return Choice(
            counts=counts, notes=notes, stored=stored if stored in ("all", "each") else 1
        ), []
    rs.take(MODE_KEY)
    rs.take(K_KEY)
    if ss.get(MODE_KEY) not in MODES:
        ss[MODE_KEY] = DEFAULT
    mode = st.radio(
        "Cycles to fit",
        list(MODES),
        key=MODE_KEY,
        format_func=MODES.get,
        horizontal=True,
        help="Cycle 1 is what this tab has always fitted. Cycle k fits that cycle alone, "
        "cut from each file and simulated from rest. All cycles: one fit of every complete "
        "cycle, the model carrying its state from one to the next. Each cycle: one fit per "
        "cycle, the files' same cycle fitted together; the results are listed per cycle.",
    )  # fmt: skip
    k = K_RANGE[0]
    if mode == "k":
        # a loaded k past what these files hold: Streamlit would raise
        ss[K_KEY] = min(max(int(ss.get(K_KEY, K_RANGE[0])), K_RANGE[0]), n_max)
        k = int(st.number_input("Cycle k", K_RANGE[0], n_max, step=1, key=K_KEY))
    found = ", ".join(f"{f}: {n}" for f, n in counts.items())
    st.caption(
        f"Complete cycles found (programme of the first cycle): {found}."
        + {
            "1": " Each file is simulated with one cycle; later points are not fitted.",
            "k": f" Cycle {k} is cut from each file, its time from 0, and simulated from "
            "rest: earlier cycles' history is not carried over (a CPE keeps it).",
            "all": " Every complete cycle is fitted, simulated with as many cycles.",
            "each": " One fit per cycle; a file takes part in the cycles it holds.",
        }[mode]
    )  # fmt: skip
    for f, note in notes.items():
        st.caption(f"{f}: {note}.")
    errors = []
    if mode == "k":
        errors = [f"{f} holds {n} complete cycle(s): no cycle {k}. Untick it or choose "
                  "another cycle." for f, n in counts.items() if n < k]  # fmt: skip
        for e in errors:
            st.error(e)
    choice = Choice(mode, k, counts, notes, config_value(mode, k))
    return choice, errors


def sweep(
    name: str, E, i, t, wave, pH, choice: Choice, cycle: int | None = None
) -> tuple[fit.Sweep, dict | None]:
    """The fit.Sweep of one file in `choice` (cycle: which one, with `each`) and its cycles
    record for the manifest (None in the default mode: the old path, nothing cut)."""
    if choice.mode == DEFAULT:
        return fit.Sweep(name, E, i, wave, t, pH=pH), None
    which = {"k": choice.k, "all": None, "each": cycle or 1}[choice.mode]
    how = SimpleNamespace(cycles=choice.stored)  # _cycle_cut records the mode from it
    E2, i2, t2, n, before, record = batch._cycle_cut(np.asarray(E), np.asarray(i), t, how, which)
    if record.get("note") == "":
        record.pop("note")
    sw = fit.Sweep(name, E2, i2, replace(wave, n_cycles=n), t2, pH=pH, cycles_before=before)
    return sw, record
