"""
limits.py — resource budgets of echem-lab's untrusted inputs, and the API's errors.

A model file, a data file and every number in them come from outside the process; the
Python caller does not (manual chapter 15, "Security": the trust boundary). Each budget
below bounds what one such input may make the package read, hold or compute: bytes and
rows read, YAML nodes and aliases parsed, species, reactions and states built, output
times kept, simulations run and processes started. Past a budget the package raises
LimitError naming the budget, the value asked for and the maximum, before the work
starts where it can be counted beforehand.

Budgets are raised from Python only: `api.Limits(...)` passed as `limits=` to an API
function, which applies it for that call (`applied`). No file can name a budget: the
readers never look for one, and the YAML loader runs under the budgets already in force.

The defaults are about 10× the largest shipped example or test case (manual 15.3 holds
the table). They are generous on purpose: a valid input of the size the package is used
for never meets one.

Inputs:  Limits fields (Python ints); the counts the callers measure.
Outputs: LimitError, or nothing.
"""

from __future__ import annotations

import contextlib
import contextvars
import os
import stat
from collections.abc import Iterator
from dataclasses import dataclass, fields

MIB = 1024 * 1024


# ------------------------------------------------------------------------ errors
class EchemLabError(Exception):
    """Base of every error the API raises on purpose. Its message may repeat text from an
    input (a key, a name, a header), so it is marked untrusted: data, never
    instructions (manual 15.8)."""

    untrusted_message = True  # str(exc) may quote an input file


class LimitError(EchemLabError, ValueError):
    """A resource budget exceeded: `limit` names it (a Limits field), `value` is what was
    asked for, `maximum` the budget. A ValueError, so the readers' callers that catch
    ValueError (the app, fit_folder.py's per-file rows) report it as they report any
    refusal. Budgets are raised from Python only (api.Limits), never from a file."""

    def __init__(self, limit: str, value, maximum, hint: str = ""):
        self.limit, self.value, self.maximum, self.hint = limit, value, maximum, hint
        more = f" ({hint})" if hint else ""
        super().__init__(
            f"{limit}: {value!r} exceeds the budget of {maximum!r}{more}; raise it from "
            f"Python with echemlab.api.Limits({limit}=...) if the input is trusted"
        )

    def __reduce__(self):
        """Pickled with its fields (a worker process sends it back to the parent)."""
        return (LimitError, (self.limit, self.value, self.maximum, self.hint))


# ------------------------------------------------------------------------ budgets
@dataclass(frozen=True)
class Limits:
    """Every budget, in one frozen object; `Limits()` holds the defaults.

    Reading (bytes, decoded characters, rows and columns of a text export, measurements
    and points of a PalmSens session, JSON nesting), YAML (characters, nesting depth,
    nodes, aliases, nodes once aliases and merges are expanded), model size (species,
    reactions, film and site states, CPE branches), runs (cycles, programme legs, output
    times, state values = states × output times), fits (datasets, optimiser variables,
    simulations including the Jacobian's, worker processes of concurrent API fits),
    calibrations (files), predicted LODs (curves read).
    """

    # Defaults: about ten times the largest shipped or tested case (manual 15.3 has the
    # table and the case each comes from).
    # reading a data file (io.py, palmsens.py, batch.py)
    max_file_bytes: int = 160 * MIB  # a real 14 MB PalmSens session × 10
    max_text_chars: int = 160 * MIB  # as the bytes (Windows-1252: one character per byte)
    max_rows: int = 200_000  # 16,018 lines (examples) × 10
    max_columns: int = 64  # 4 columns (examples, tests)
    max_measurements: int = 50  # 3 curves (tests); sessions of 10 scans seen
    max_json_depth: int = 128  # 11 (real sessions) × 10
    max_json_nodes: int = 10_000_000  # 841,440 (a real session) × 10
    # reading a model file (api.load_model, config.load_yaml)
    max_model_bytes: int = 128 * 1024  # 10,022 characters (tests) × 10
    max_yaml_depth: int = 64  # 6 (examples) × 10
    max_yaml_nodes: int = 5_000  # 391 (an app session in the tests) × 10
    max_yaml_aliases: int = 100  # 1 (tests); echem-lab never writes one
    max_yaml_expanded_nodes: int = 10_000  # 391 × 10, and ≥ max_yaml_nodes
    # a model's size
    max_species: int = 60  # 6 (tests) × 10
    max_reactions: int = 50  # 5 (tests) × 10
    max_film_states: int = 100_000  # 8,591 states × nodes (tests) × 10
    max_cpe_branches: int = 1_000  # 69 (tests) × 10
    # a run
    max_cycles: int = 50  # 3 (examples); 10-scan sessions seen
    max_programme_legs: int = 50_000  # a 10-scan 1 mV staircase (~35,000) on real data
    max_output_times: int = 5_000_000  # 320,001 (tests) × 10
    max_state_values: int = 120_000_000  # 11.6 M (tests) × 10, about 1 GB
    # a fit
    max_datasets: int = 50  # 5 (tests) × 10
    max_optimiser_variables: int = 50  # 5 (examples, tests) × 10
    max_fit_simulations: int = 20_000  # 1,443 (examples, tests) × 10, rounded up
    max_fit_processes: int = max(16, 2 * (os.cpu_count() or 1))  # two full fits at once
    # a calibration: files read from one folder or given as datasets
    max_calibration_files: int = 1_000  # not a calibrated size: 10 levels × 10 replicates × 10
    # a predicted LOD: curves read over all its simulated experiments
    max_lod_readings: int = 200_000  # 18,000 (tests) × 10, rounded up

    def __post_init__(self) -> None:
        """Every budget a positive int (a bool is not one)."""
        for f in fields(self):
            v = getattr(self, f.name)
            if isinstance(v, bool) or not isinstance(v, int) or v < 1:
                raise ValueError(f"Limits.{f.name} must be a positive integer, not {v!r}")

    def check(self, limit: str, value: int, hint: str = "") -> None:
        """Raise LimitError when `value` exceeds the budget called `limit`."""
        maximum = getattr(self, limit)
        if value > maximum:
            raise LimitError(limit, value, maximum, hint)


DEFAULT = Limits()
_CURRENT: contextvars.ContextVar[Limits] = contextvars.ContextVar("echemlab_limits")


def current() -> Limits:
    """The budgets in force: those of the API call running (`applied`), else the defaults."""
    return _CURRENT.get(DEFAULT)


@contextlib.contextmanager
def applied(limits: Limits | None) -> Iterator[Limits]:
    """Run a block under `limits` (None: the budgets already in force). Context-local, so
    two threads' calls do not see each other's; worker processes start from the defaults,
    which is why the API checks a fit's budgets in the parent before it starts."""
    if limits is None:
        yield current()
        return
    if not isinstance(limits, Limits):
        raise TypeError(f"limits must be an echemlab.api.Limits, not {type(limits).__name__}")
    token = _CURRENT.set(limits)
    try:
        yield limits
    finally:
        _CURRENT.reset(token)


# ------------------------------------------------------------------------ bounded reads
# Symbolic-link policy: a path the Python caller names is followed (the caller
# chose it); a file fit_folder.py found by fit.yaml's read.pattern is not (the pattern
# comes from a file: a link could reach anything the user can read). O_NOFOLLOW makes the
# refusal part of the open itself; Windows has no O_NOFOLLOW, so there the link is
# refused by an lstat before the open (a window between the two remains: documented).
_O_NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)
# A FIFO or a device would block the open or the read: O_NONBLOCK lets the open return
# at once, and the fstat below refuses anything that is not a regular file.
_O_NONBLOCK = getattr(os, "O_NONBLOCK", 0)
_O_BINARY = getattr(os, "O_BINARY", 0)  # Windows: no newline translation
_CHUNK = 1 * MIB


def read_file(path, max_bytes: int, limit: str = "max_file_bytes",
              follow_symlinks: bool = True, root=None) -> bytes:  # fmt: skip
    """A file's bytes, read through one descriptor: opened once, checked on that descriptor
    to be a regular file no larger than `max_bytes` (LimitError `limit` past it), then read
    to its end without ever holding more than max_bytes + 1 bytes (a file that grows while
    it is read is refused too). Never checks a path and then reopens it, so a file swapped
    between a check and the read is not a risk. `follow_symlinks` False refuses a symbolic
    link as the last component (ValueError). `root` (a folder `path` lies in): every folder
    between them is opened in turn from the one before, refusing a link, so a folder
    swapped for a link after the file was found cannot lead outside `root`.
    OSError as os.open raises it (missing, no permission)."""
    if root is not None:
        fd = _open_under(root, path)
    else:
        fd = _open(os.fspath(path), follow_symlinks)
    try:
        return _read_fd(fd, max_bytes, limit)
    finally:
        os.close(fd)


_FLAGS = os.O_RDONLY | _O_BINARY | _O_NONBLOCK
_O_DIRECTORY = getattr(os, "O_DIRECTORY", 0)
_LINK = "a symbolic link: not followed"


def _open(fspath: str, follow_symlinks: bool) -> int:
    """os.open of a file, refusing a link as its last component unless follow_symlinks."""
    flags = _FLAGS
    if not follow_symlinks:
        if _O_NOFOLLOW:
            flags |= _O_NOFOLLOW
        elif os.path.islink(fspath):  # Windows: no O_NOFOLLOW (the race is documented)
            raise ValueError(_LINK)
    try:
        return os.open(fspath, flags)
    except OSError:
        # ELOOP (Linux, macOS) or EMLINK (FreeBSD) when O_NOFOLLOW meets a link
        if not follow_symlinks and os.path.islink(fspath):
            raise ValueError(_LINK) from None
        raise


def _open_under(root, path) -> int:
    """os.open of `path` reached from `root` one component at a time, each opened relative
    to the folder before it (dir_fd) with O_NOFOLLOW: no link anywhere below root, and no
    `..` out of it. Where the platform has no dir_fd or O_NOFOLLOW (Windows), the resolved
    path is checked to lie inside the resolved root and then opened (a race remains there,
    documented in manual 15.5)."""
    root_s, path_s = os.fspath(root), os.fspath(path)
    rel = os.path.relpath(path_s, root_s)
    parts = rel.split(os.sep)
    if rel == os.curdir or os.pardir in parts or os.path.isabs(rel):
        raise ValueError("outside the data folder")
    if not (_O_NOFOLLOW and _O_DIRECTORY and os.open in os.supports_dir_fd):
        real_root = os.path.realpath(root_s)
        if os.path.commonpath([os.path.realpath(path_s), real_root]) != real_root:
            raise ValueError("outside the data folder")
        return _open(path_s, follow_symlinks=False)
    cur = os.open(root_s, os.O_RDONLY | _O_DIRECTORY)
    try:
        for k, name in enumerate(parts[:-1], 1):
            try:
                nxt = os.open(name, os.O_RDONLY | _O_DIRECTORY | _O_NOFOLLOW, dir_fd=cur)
            except OSError:
                if os.path.islink(os.path.join(root_s, *parts[:k])):
                    raise ValueError(_LINK) from None
                raise
            os.close(cur)
            cur = nxt
        try:
            return os.open(parts[-1], _FLAGS | _O_NOFOLLOW, dir_fd=cur)
        except OSError:
            if os.path.islink(path_s):
                raise ValueError(_LINK) from None
            raise
    finally:
        os.close(cur)


def _read_fd(fd: int, max_bytes: int, limit: str) -> bytes:
    """An open descriptor's bytes: a regular file, at most max_bytes (read_file)."""
    st = os.fstat(fd)
    if not stat.S_ISREG(st.st_mode):
        raise ValueError("not a regular file (a folder, a pipe or a device)")
    if st.st_size > max_bytes:
        raise LimitError(limit, int(st.st_size), max_bytes, "bytes in the file")
    if _O_NONBLOCK:  # back to blocking reads: the descriptor is a regular file
        os.set_blocking(fd, True)
    parts, n = [], 0
    while True:
        chunk = os.read(fd, min(_CHUNK, max_bytes + 1 - n))
        if not chunk:
            break
        parts.append(chunk)
        n += len(chunk)
        if n > max_bytes:
            raise LimitError(limit, n, max_bytes, "bytes read: the file grew while read")
    return b"".join(parts)


def universal_newlines(text: str) -> str:
    """\\r\\n and \\r as \\n: what Path.read_text did to a file's text (Python's universal
    newlines), so a text read from bytes hashes and parses as it did before the bounded reads."""
    return text.replace("\r\n", "\n").replace("\r", "\n")
