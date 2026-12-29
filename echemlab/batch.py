"""
batch.py — fit every file in a folder with one saved configuration.

Each file is fitted on its own (one set of parameters per file), which answers
"how do k0 and D vary between samples?". To fit several files *together* with shared
parameters (a scan-rate series of one electrode), use the app's Fit data tab, or
echemlab.api.fit with one Dataset per file. Each file's fit goes through that same public
facade (api.fit), so a script and this runner fit a file identically.

Per file, as in the app: the scan rate comes from the header, the time column or the
file name; the potential limits come from the data; the current unit comes from the
config or the column name. A file that cannot be read or fitted is reported in the
results table with its reason, and the run goes on.

A PalmSens session (.pssession) holds many curves, as does a DropView SPELEC file (.exp,
read alike by spelec.read_exp): each curve of the config's technique
is fitted on its own and gets its own row (`curve` names it, "Cyclic Voltammetry · scan
2"). Its columns are read by name and are already in SI, so read.potential, read.current,
read.time and read.current_unit do not apply to it; the scan rate is the instrument
method's (palmsens.scan_rate), and a CV is fitted on the potential alone, with time
rebuilt from the rate, as in the app. A scan stopped mid-way is reported as skipped.

A CV file may hold several cycles. They are counted on the recorded potential
(deltaep.cycle_bounds: complete cycles of the first cycle's programme; a stopped last cycle,
or one turning elsewhere, is left out and said in `warnings`), and fit.yaml's `cycles` says
how they are fitted: `all` (default) one fit of every complete cycle, simulated with that
many cycles, so the model carries its state from one to the next; `each` one fit and one
row per cycle (`cycle` column, outputs `<stem>__c<k>`); k, cycle k alone. A cycle fitted
alone is cut from the file, its time starts at 0 and it is simulated from rest at E_start:
solution profiles and dissolved material of earlier cycles are not carried over, so its
values are that cycle's own estimates; only a CPE column keeps the earlier cycles' memory
(fit.Sweep.cycles_before). A file with one complete cycle is fitted whole, as a single cycle,
whatever the mode. `cycles_in_file` reports the count.

The model may be a surface-confined layer or film (`surface:` in fit.yaml), or a mixed
surface–solution model (`mixed:`, native engine), fitted with the same per-file procedure;
its regime and assumptions go into results.csv
(`model_regime`, `model_assumptions`) and into every manifest.

Inputs:  --data-dir with the exported curves, --config fit.yaml (exported by the app).
Outputs, in --out (default <data-dir>/echem-lab_fits/<UTC time>/), never in this repo:
  results.csv        one row per file (per curve of a session, per cycle with `each`):
                     parameters, ±1σ, C_dl (or, with a CPE, CPE_Q_uF in µF s^(α−1)
                     and CPE.alpha), R², status, cycles_in_file (and `cycle`),
                     and `output`, the name of its curve and manifest files
  curves/<file>.csv  measured and fitted current per file
  manifests/<file>.json  provenance of each fit (inputs, hash, software, citation, and
                     numerics.convergence: the end-of-fit resolution check; its
                     verdict is results.csv's `resolution_check` column, "off" with
                     --no-resolution-check)
  run.json           the run itself: config, software versions, file list
  fit.yaml           copy of the configuration used

Manifests and run.json record the input files by whitelist (provenance.redact): base
names and SHA-256; a session's instrument serial number, start time and measurement title,
and run.json's data folder, only with --manifest-include instrument / paths. They are
written atomically (provenance.write_json). results.csv and the printed progress are not
filtered by that whitelist: they name each curve by its label (a session curve's label
holds its measurement title).

Run:  uv run python fit_folder.py --data-dir <folder> --config fit.yaml [--workers N]
      [--no-resolution-check] [--manifest-include instrument,paths]
"""

from __future__ import annotations

import argparse
import contextvars
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

from . import (
    ECHEMLAB_CITATION,
    ECHEMLAB_CREDIT,
    SOFTPOTATO_CITATION,
    SOFTPOTATO_CITATION_REQUEST,
    api,
    convergence,
    deltaep,
    fit,
    io,
    limits,
    mixed,
    palmsens,
    peak_charge,
    provenance,
    spelec,
)
from .config import FitConfig, from_yaml, refit_note
from .console import utf8_stdio
from .mixed import MixedModel
from .surface import SURFACE_CITATIONS, SurfaceModel

UNIT_FACTORS = {"A": 1.0, "mA": 1e-3, "µA": 1e-6, "nA": 1e-9}
# run.json's numerics.convergence: the check belongs to each fit, not to the run
BATCH_CHECKED = "checked per file: each file's manifest holds its own block"


class Skipped(Exception):
    """A curve deliberately left out (stopped mid-scan): reported, not an error."""

    def __init__(self, label: str, reason: str):
        super().__init__(reason)
        self.label = label


# The data folder a run's files were found in (run(), fit_one's `root`): reads walk down
# from it refusing links (limits.read_file). Context-local: a worker process sets it per job.
_ROOT: contextvars.ContextVar[str | None] = contextvars.ContextVar("batch_root", default=None)


def _bytes(path: Path) -> bytes:
    """A data file's bytes, bounded (io.read_path: one descriptor, a regular file, at most
    Limits.max_file_bytes); a symbolic link is not followed, as the file was found by
    fit.yaml's read.pattern, nor a link in a folder between the data folder and it."""
    return io.read_path(path, follow_symlinks=False, root=_ROOT.get())


def _discover(data_dir: Path, pattern: str) -> tuple[list[Path], list[tuple[Path, str]]]:
    """The files fit.yaml's read.pattern finds in data_dir, and those left out with why:
    only regular files inside data_dir are read; a symbolic link (to a file or
    through a folder) is left out, as is anything the pattern reaches outside data_dir
    (`..`). The pattern comes from a file, so it is not trusted to name what may be read."""
    root = data_dir.resolve()
    files, left = [], []
    for p in sorted(data_dir.glob(pattern)):
        parts = p.relative_to(data_dir).parts
        chain = [data_dir.joinpath(*parts[:k]) for k in range(1, len(parts) + 1)]
        if any(q.is_symlink() for q in chain):
            left.append((p, "a symbolic link: not followed"))
        elif not p.resolve().is_relative_to(root):
            left.append((p, "outside the data folder"))
        elif p.is_file():
            files.append(p)
    return files, left


def _record(p: Path) -> dict:
    """run.json's dataset record of a file; one that cannot be read says why, unhashed."""
    try:
        return provenance.dataset_record(p.name, _bytes(p))
    except (OSError, ValueError) as exc:
        return {"file": p.name, "sha256": None, "unread": f"{type(exc).__name__}: {exc}"}


def _is_session(path: Path) -> bool:
    """An instrument file of many curves (PalmSens session, DropView .exp), by extension."""
    return path.suffix.lower() in (".pssession", ".exp")


def _session_reader(path: Path):
    """The reader of an instrument file and the name its curves' source goes by."""
    if path.suffix.lower() == ".exp":
        return spelec.read_exp, "DropView SPELEC file"
    return palmsens.read_session, "PalmSens session"


def session_curves(path: Path, technique: str) -> list[int]:
    """1-based positions of the curves of `technique` in a session; [] when there are none."""
    curves = _session_reader(path)[0](_bytes(path))
    return [k for k, c in enumerate(curves, 1) if c.technique == technique]


def _read_session(path: Path, cfg: FitConfig, curve: int | None):
    """One curve of a session, as _read returns it, plus its label and instrument meta."""
    raw = _bytes(path)
    reader, source = _session_reader(path)
    curves = reader(raw)
    technique = cfg.waveform.technique
    if curve is None:  # run() found none of the config's technique
        held = sorted({c.technique for c in curves})
        raise ValueError(f"no {technique} curve in the session (it holds: {', '.join(held)})")
    c = curves[curve - 1]
    if c.technique != technique:
        raise ValueError(f"curve {curve} is {c.technique}, the config fits {technique}")
    if c.meta.get("incomplete"):
        raise Skipped(c.label, "scan stopped before it ended: not fitted")
    table = c.table
    E = table["Potential (V)"].to_numpy() if "Potential (V)" in table else None
    i = table["Current (A)"].to_numpy()
    # CA needs its times (sampling is not what the PalmSens3 step error touches); a CV
    # rebuilds them from the method's rate, since PSTrace 5.9 writes nominal times.
    t = table["Time (s)"].to_numpy() if technique == "CA" and "Time (s)" in table else None
    if technique == "CA" and t is None:
        raise ValueError(f"{c.label}: no time array")
    if technique != "CA" and E is None:
        raise ValueError(f"{c.label}: no potential array")
    how = {"source": source, "curve": c.label, "unit": "A",
           "time": "Time (s)" if t is not None else None}  # fmt: skip
    return raw, E, i, t, how, c


def _read(path: Path, cfg: FitConfig, curve: int | None = None):
    """Bytes, arrays in SI, how they were read and the session curve (None for text),
    or ValueError with the reason."""
    if _is_session(path):
        return _read_session(path, cfg, curve)
    raw = _bytes(path)
    table = io.read_numeric_table(raw)
    r = cfg.read
    needed = [i for i in (r.potential, r.current, r.time) if i is not None]
    if table.shape[1] <= max(needed):
        raise ValueError(f"has {table.shape[1]} columns, config needs index {max(needed)}")
    i_name = table.columns[r.current]
    unit = r.current_unit or io.detect_current_unit(i_name)
    if unit not in UNIT_FACTORS:
        raise ValueError(
            f"current unit not in column name '{i_name}': set read.current_unit in the config"
        )
    E = table.iloc[:, r.potential].to_numpy() if r.potential is not None else None
    t = table.iloc[:, r.time].to_numpy() if r.time is not None else None
    i = table.iloc[:, r.current].to_numpy() * UNIT_FACTORS[unit]
    how = {"potential": r.potential, "current": r.current, "time": r.time, "unit": unit}
    return raw, E, i, t, how, None


def count_cycles(E) -> tuple[list[tuple[int, int]], str]:
    """Complete cycles of a recorded CV, (first, last) index each into E, and what was left
    out (deltaep.cycle_bounds on the first cycle's programme, io.sweep_vertices; non-finite
    potentials are skipped)."""
    E = np.asarray(E, float)
    finite = np.flatnonzero(np.isfinite(E))
    if finite.size < 2:
        return [], ""
    bounds, note = deltaep.cycle_bounds(E[finite], *io.sweep_vertices(E[finite]))
    return [(int(finite[a]), int(finite[b])) for a, b in bounds], note


def file_cycles(path: Path, cfg: FitConfig, curve: int | None = None) -> int:
    """Complete cycles in one file (or session curve), for run() to make one job each."""
    E = _read(path, cfg, curve)[1]
    return len(count_cycles(E)[0]) if E is not None else 0


def _cycle_cut(E, i, t, cfg: FitConfig, cycle: int | None):
    """(E, i, t, n_cycles, cycles_before, record) of what is fitted, by `cycles`.

    cycle None: every complete cycle (`all`); k: cycle k alone. A file with at most one
    complete cycle goes through unchanged (the fit then keeps the first
    cycle's duration of the programme).
    """
    bounds, note = count_cycles(E)
    n = len(bounds)
    record = {"mode": cfg.cycles, "in_file": n, "note": note}
    if cycle is not None:
        if cycle > max(n, 1):
            raise ValueError(f"no cycle {cycle}: the file holds {n} complete cycle(s)")
        record["fitted"] = cycle
    if n <= 1:
        return E, i, t, 1, 0, record
    # `all` starts where cycle 1 does: past a hold at the start, which the programme lacks
    a, b = (bounds[0][0], bounds[-1][1]) if cycle is None else bounds[cycle - 1]
    if bounds[0][0]:  # a hold before cycle 1, left out of every cut
        record["rest_samples_dropped"] = bounds[0][0]
    keep = slice(a, b + 1)
    t = None if t is None else t[keep]
    if cycle is None:
        return E[keep], i[keep], t, n, 0, record
    return E[keep], i[keep], t, 1, cycle - 1, record


def _api_fit(cfg: FitConfig, datasets: list, check: bool, capacitance: bool = True):
    """One file's fit through the public facade (api.fit), as the config says; the
    library's FitOutcome back, which the row and the manifest below are read from. One
    process per file: parallelism is across files (workers=1). A pulse takes no
    capacitance (the config's CPE is not passed to its fit)."""
    if cfg.waveform.technique == "CA":  # the Cottrell fit takes none of the fit settings
        spec = api.FitSpec((), resolution_check=check)
    else:
        names = list(cfg.fit)
        cpe = cfg.capacitance if capacitance else None
        one_q = cpe is not None and cpe.share_Q  # one Q for every dataset: shared
        cap = [fit.CAPACITANCE] if fit.CAPACITANCE in names else []
        spec = api.FitSpec(
            shared=tuple([n for n in names if n != fit.CAPACITANCE] + (cap if one_q else [])),
            per_dataset=() if one_q else tuple(cap), capacitance=cpe,
            resistance=cfg.resistance, limits=cfg.bounds, max_evaluations=cfg.max_iterations,
            workers=1, resolution_check=check,
        )  # fmt: skip
    # a surface model integrates at its own tolerances: no numerics reach it (api's rule)
    numerics = None if isinstance(cfg.chemistry, SurfaceModel) else cfg.numerics
    return api.fit(cfg.chemistry, datasets, spec, cfg.electrode, numerics=numerics).outcome


def _reason(exc: Exception) -> str:
    """A failed file's message for results.csv: the library's own error (its type and
    text), also when the facade re-raised it as one of its own (api.EchemLabError)."""
    if isinstance(exc, api.EchemLabError) and exc.__cause__ is not None:
        exc = exc.__cause__
    return f"{type(exc).__name__}: {exc}"


def fit_one(
    path_str: str,
    cfg: FitConfig,
    curve: int | None = None,
    cycle: int | None = None,
    check: bool = True,
    root: str | None = None,
) -> dict:
    """Fit a single file, or one curve of a session, or one cycle of either (`cycle`, with
    fit.yaml's `cycles` each or k); never raises, failures come back as status='error' (or
    'skipped' for a curve deliberately left out). `check`: the end-of-fit resolution check
    (fit_sweeps' resolution_check); off, the manifest says it was turned off.
    `root`: the data folder the file was found in (reads walk down from it)."""
    token = _ROOT.set(root)
    try:
        return _fit_one(path_str, cfg, curve, cycle, check)
    finally:
        _ROOT.reset(token)


def _fit_one(path_str: str, cfg: FitConfig, curve, cycle, check: bool) -> dict:
    """fit_one under its data folder."""
    path = Path(path_str)
    row: dict = {"file": path.name, "status": "error"}
    if cycle is not None:
        row["cycle"] = cycle
    name = path.name
    cycles_record: dict = {}
    try:
        cfg.numerics.validate()  # a script's retired engine is refused here too
        if _is_session(path):
            row["curve"] = curve  # replaced by the label once the session is read
        raw, E, i, t, how, session = _read(path, cfg, curve)
        if session is not None:
            row["curve"] = session.label
            name = f"{path.name} › {session.label}"
        if cycle is not None:
            name = f"{name} › cycle {cycle}"
        # the engine for the manifest's cite: a CA fit is echem-lab's own Cottrell
        # fit (analytical.fit_cottrell); otherwise the
        # manifest decides from the numerics and the fit's model card
        ran = "native" if cfg.waveform.technique == "CA" else None
        if cfg.waveform.technique == "CA":
            # the Cottrell fit, its check block "closed form" (or off, as run.json says it),
            # set by api.fit
            out = _api_fit(cfg, [api.Dataset(name, None, i, cfg.waveform, t)], check)
            wave, curves = cfg.waveform, None
            rate_src, choice = None, {}
        elif cfg.waveform.is_pulse:
            # the config's programme as written (no scan rate or vertices to detect
            # in a pulse file); fit._prepare_pulse refuses a file that is not its programme
            wave, rate_src = cfg.waveform, None
            out = _api_fit(cfg, [api.Dataset(name, E, i, wave)], check, capacitance=False)
            sf = out.sweeps[0]
            choice = provenance.fit_choice_record(None, None, sf.n_points)
            curves = pd.DataFrame(
                {"potential_V": sf.potential, "measured_A": sf.measured_A, "fit_A": sf.simulated_A}
            )
        else:
            if session is not None:  # bytes are JSON, not a header to search
                rate, rate_src = palmsens.scan_rate(session.table, session.meta)
            else:
                rate, rate_src = io.detect_scan_rate(raw, path.name, t, E)
            if rate is None:
                rate, rate_src = cfg.waveform.scan_rate_V_s, "config (not detected)"
            e_start, e_vertex, e_vertex2 = io.sweep_vertices(E)
            n_cycles, before = 1, 0
            if cfg.waveform.technique != "CV":
                e_vertex2 = None
            else:  # the first cycle's programme, repeated over the cycles fitted
                E, i, t, n_cycles, before, cycles_record = _cycle_cut(E, i, t, cfg, cycle)
                row["cycles_in_file"] = cycles_record["in_file"]
            wave = replace(cfg.waveform, E_start=e_start, E_vertex=e_vertex,
                           E_vertex2=e_vertex2, scan_rate_V_s=rate,
                           n_cycles=n_cycles)  # fmt: skip
            dataset = api.Dataset(
                name, E, i, wave, t,
                segments=None if cfg.segments is None else tuple(cfg.segments),
                windows=cfg.windows or None, background=cfg.background, cycles_before=before,
            )  # fmt: skip
            out = _api_fit(cfg, [dataset], check)
            sf = out.sweeps[0]
            choice = provenance.fit_choice_record(
                cfg.segments, cfg.windows, sf.n_points, cfg.background
            )
            curves = pd.DataFrame(
                {"potential_V": sf.potential, "measured_A": sf.measured_A, "fit_A": sf.simulated_A}
            )
            if sf.background_A is not None:  # the fitted background, and the data without it
                curves["background_A"] = sf.background_A
                curves["corrected_A"] = sf.measured_A - sf.background_A
            if fit.CAPACITANCE in cfg.fit and cfg.capacitance is not None:
                # a CPE: Q in µF s^(α−1) beside where C_dl goes, and α when held
                row["CPE_Q_uF"], row["CPE_Q_uF_err"] = sf.cpe_Q_uF, sf.cpe_Q_err_uF
                row.setdefault("CPE.alpha", out.capacitance["alpha"])
            elif fit.CAPACITANCE in cfg.fit:
                row["Cdl_uF"], row["Cdl_uF_err"] = sf.cdl_uF, sf.cdl_err_uF
            for k, v in (sf.background_coef or {}).items():  # fitted background terms
                row[f"background_{k}"] = v
        row.update(status="ok" if out.success else "not converged", message=out.message)
        # the peak charge's columns, and its block in the manifest below
        charge = peak_charge.report_or_reason(cfg.chemistry, cfg.electrode, out, wave)
        row.update(peak_charge.csv_columns(charge))
        # a pulse has no scan rate (its Waveform's is an unused default)
        rate = None if wave.is_pulse else getattr(wave, "scan_rate_V_s", None)
        row.update(scan_rate_V_s=rate, scan_rate_from=rate_src)
        for k, v in out.values.items():
            row[k] = v
            if k in out.errors:
                row[f"{k}_err"] = out.errors[k]
        notes = [*out.warnings, *([cycles_record["note"]] if cycles_record.get("note") else [])]
        row.update(r2=out.r2, rmse_A=out.rmse_A, warnings="; ".join(notes))
        # the resolution check's verdict, or why there is none (the block's in the
        # manifest): "off" when turned off, so a results.csv says it too
        block = out.convergence or convergence.not_checked(convergence.NOT_RUN)
        off = "off" if block.get("turned_off") else "not checked"
        row["resolution_check"] = block["verdict"] if block["checked"] else off
        if out.model is not None:  # surface model: its regime and assumptions travel too
            row.update(
                model_regime=out.model["regime"],
                model_assumptions="; ".join(out.model["assumptions"]),
            )
        record = {k: v for k, v in row.items() if k not in ("file",)}
        instrument = {"instrument": session.meta} if session is not None else {}
        if out.model is not None:
            record["model"] = out.model
        if out.capacitance is not None:  # a CPE: α, share_Q, notes
            record["capacitance"] = out.capacitance
        if out.resistance is not None:  # an R_u law and R_p: the record and keys
            record["resistance"] = out.resistance
        if cycles_record:  # a CV: the mode, cycles found, which one was fitted
            record["cycles"] = cycles_record
        record["peak_charge"] = charge
        man = provenance.manifest(
            cfg.chemistry,
            cfg.electrode,
            wave,
            kind="fit",
            datasets=[
                provenance.dataset_record(path.name, raw, columns=how, **instrument, **choice)
            ],  # fmt: skip
            fit={"parameters": cfg.fit, **record},
            numerics=cfg.numerics,
            ran=ran,
            check=block,
        )
        return {"row": row, "manifest": man, "curves": curves}
    except Skipped as exc:
        row.update(curve=exc.label, status="skipped", message=str(exc))
        return {"row": row, "manifest": None, "curves": None}
    except Exception as exc:  # report per file and keep going: one bad export must not stop a lot
        row["message"] = _reason(exc)
        return {"row": row, "manifest": None, "curves": None}


def _output_stems(jobs: list[tuple[Path, int | None, int | None]]) -> list[str]:
    """A distinct output name per job: the file stem, `__<k>` for a session's curve k,
    `__c<k>` for cycle k, and `~<n>` when that is taken (foo__01.txt beside
    foo.pssession, or the same name in two subfolders), assigned in job order so a rerun
    names them the same."""
    out, used = [], set()
    for p, k, c in jobs:
        base = p.stem if k is None else f"{p.stem}__{k:02d}"
        base = base if c is None else f"{base}__c{c:02d}"
        stem, n = base, 1
        while stem.lower() in used:  # case-insensitive: macOS and Windows file systems
            n += 1
            stem = f"{base}~{n}"
        used.add(stem.lower())
        out.append(stem)
    return out


def _job_cycles(path: Path, cfg: FitConfig, curve: int | None) -> list[int | None]:
    """Cycles fitted as jobs of their own: [None] with `cycles: all` (one fit of the file),
    [k] for a chosen cycle, 1..N with `each` ([1] when the file cannot be read or holds at
    most one complete cycle: fit_one then fits it as a single cycle, or reports why)."""
    if cfg.cycles == "all" or cfg.waveform.technique != "CV":
        return [None]
    if cfg.cycles != "each":
        return [int(cfg.cycles)]
    try:
        n = file_cycles(path, cfg, curve)
    except Exception:  # unreadable, or a skipped curve: fit_one rereads it and says why
        n = 1
    return list(range(1, max(n, 1) + 1))


def run(data_dir: Path, cfg_text: str, out_dir: Path | None = None, workers: int | None = None,
        check: bool = True, include=()):  # fmt: skip
    """Fit all matching files in data_dir; return the output folder and the results table.
    `check`: the end-of-fit resolution check of every file, on by default; off
    (`--no-resolution-check`, for large batches) each manifest and run.json say so.
    `include` (provenance.INCLUDE): what the manifests record beyond the whitelist,
    "instrument" and/or "paths"; none by default."""
    include = provenance.include_set(include)  # refused by name before anything is fitted
    token = _ROOT.set(str(data_dir))  # this process's own reads walk down from data_dir
    try:
        return _run(data_dir, cfg_text, out_dir, workers, check, include)
    finally:
        _ROOT.reset(token)


def _run(data_dir: Path, cfg_text: str, out_dir: Path | None, workers: int | None,
         check: bool, include: frozenset[str]):  # fmt: skip
    """run() under its data folder."""
    cfg = from_yaml(cfg_text)
    offer = refit_note(cfg)
    if offer:  # flagged PalmSens data read as a ramp: the refit is offered, not made
        print(offer, flush=True)
    files, left = _discover(data_dir, cfg.read.pattern)
    for p, why in left:
        print(f"left out: {p.name}: {why}", flush=True)
    if not files:
        raise SystemExit(f"no files matching '{cfg.read.pattern}' in {data_dir}")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out_dir = out_dir or data_dir / "echem-lab_fits" / stamp
    (out_dir / "curves").mkdir(parents=True, exist_ok=True)
    (out_dir / "manifests").mkdir(exist_ok=True)

    # One job per text file, one per matching curve of a session (an unreadable session,
    # or one with no such curve, is still one job, which reports why).
    jobs: list[tuple[Path, int | None]] = []
    for p in files:
        found: list[int | None] = []
        if _is_session(p):
            try:
                found = list(session_curves(p, cfg.waveform.technique))
            except Exception:  # any malformed session: fit_one rereads it and reports why
                pass
        jobs += [(p, k, c) for k in (found or [None]) for c in _job_cycles(p, cfg, k)]
    stems = _output_stems(jobs)
    _check_writable(out_dir, stems)

    n_workers = fit.pool_cap(max(1, min(len(jobs), workers or os.cpu_count() or 1)))
    results = []
    softpotato = False  # did Soft Potato compute any fit: run.json cites it then
    fit.single_thread_blas_for_workers()  # as the fit's own pool: one BLAS thread per worker
    with ProcessPoolExecutor(n_workers) as pool:  # the OS default, not spawn on Linux
        futures = {
            pool.submit(fit_one, str(p), cfg, k, c, check, str(data_dir)): stem
            for (p, k, c), stem in zip(jobs, stems)
        }
        for n, fut in enumerate(as_completed(futures), 1):
            res = fut.result()
            row = res["row"]
            label = row["file"] + (f" › {row['curve']}" if row.get("curve") else "")
            label += f" › cycle {row['cycle']}" if row.get("cycle") else ""
            print(f"[{n}/{len(jobs)}] {label}: {row['status']}", flush=True)
            stem = row["output"] = futures[fut]
            if res["curves"] is not None:
                res["curves"].to_csv(
                    out_dir / "curves" / f"{stem}.csv", index=False, lineterminator="\n"
                )
            if res["manifest"] is not None:
                softpotato = softpotato or provenance.cites_softpotato(res["manifest"])
                # the whitelist; atomic, replacing a file of an earlier run
                provenance.write_json(out_dir / "manifests" / f"{stem}.json",
                                      provenance.redact(res["manifest"], include),
                                      overwrite=True)  # fmt: skip
            results.append(row)

    table = pd.DataFrame(results)
    table = table.sort_values(
        [c for c in ("scan_rate_V_s", "file", "curve", "cycle") if c in table]
    )
    # LF on every OS (pandas and write_text use os.linesep): a run's outputs are the same
    # bytes on Windows as on macOS
    table.to_csv(out_dir / "results.csv", index=False, lineterminator="\n")
    (out_dir / "fit.yaml").write_text(cfg_text, encoding="utf-8", newline="\n")
    run_record = provenance.manifest(
        cfg.chemistry, cfg.electrode, cfg.waveform, kind="batch fit",
        datasets=[_record(p) for p in files],
        fit={"parameters": cfg.fit, "bounds": {k: list(v) for k, v in cfg.bounds.items()},
             "read": asdict(cfg.read), "workers": n_workers, "data_dir": str(data_dir)},
        numerics=cfg.numerics, ran="softpotato" if softpotato else "native",
        check=convergence.not_checked(BATCH_CHECKED) if check
        else convergence.not_checked(convergence.TURNED_OFF, turned_off=True),
    )  # fmt: skip
    provenance.write_json(out_dir / "run.json", provenance.redact(run_record, include),
                          overwrite=True)  # fmt: skip
    return out_dir, table


def _check_writable(out_dir: Path, stems: list[str]) -> None:
    """Refuse, before any fit, a run whose outputs another program keeps open.

    Windows locks a file Excel has open: rewriting results.csv then raised PermissionError
    after every fit, leaving the new manifests and curves beside the old table and run.json.
    Each file this run will rewrite, if it exists, is opened for writing without changing it
    (its mtime stays), so the lock is found first. Only those files: anything else in --out
    (a read-only export when --out is the data folder) is not this run's concern, and a
    symbolic link is not followed.
    """
    targets = [out_dir / n for n in ("results.csv", "fit.yaml", "run.json")]
    targets += [out_dir / "curves" / f"{s}.csv" for s in stems]
    targets += [out_dir / "manifests" / f"{s}.json" for s in stems]
    for f in targets:
        if f.is_symlink() or not f.is_file():
            continue
        try:
            with open(f, "r+b"):
                pass
        except PermissionError:
            raise SystemExit(
                f"{f} cannot be written: it is open in another program (Excel?) or read-only. "
                "Close it, or choose another --out, and run again; nothing was fitted."
            ) from None
        except OSError as exc:
            raise SystemExit(f"{f} cannot be written ({exc}); nothing was fitted.") from None


def _config_text(path: Path) -> str:
    """fit.yaml's text, bounded (Limits.max_model_bytes; one descriptor, a regular file) and
    read as Path.read_text read it: UTF-8, universal newlines. The user named this path, so
    a symbolic link is followed."""
    budget = limits.current()
    raw = limits.read_file(path, budget.max_model_bytes, "max_model_bytes")
    # Windows PowerShell 5.1's `>` writes UTF-16 with a BOM; anything else not UTF-8 (an
    # "ANSI" save) is refused by name instead of a bare UnicodeDecodeError
    try:
        if raw.startswith((b"\xff\xfe\x00\x00", b"\x00\x00\xfe\xff")):  # UTF-32: not UTF-16
            raise UnicodeDecodeError("utf-8", raw, 0, 4, "UTF-32")
        text = raw.decode("utf-16" if raw.startswith((b"\xff\xfe", b"\xfe\xff")) else "utf-8")
        if "\x00" in text:  # UTF-16 or UTF-32 without a BOM: YAML would misread the NULs
            k = text.index("\x00")
            raise UnicodeDecodeError("utf-8", raw, k, k + 1, "NUL")
    except UnicodeDecodeError as exc:
        raise SystemExit(
            f"{path} is not UTF-8 text (byte {exc.start}): save it as UTF-8 and run again"
        ) from None
    return limits.universal_newlines(text)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (fit_folder.py)."""
    utf8_stdio()
    ap = argparse.ArgumentParser(
        prog="fit_folder.py",
        description="Fit every file in a folder with an echem-lab configuration.",
    )
    ap.add_argument("--data-dir", required=True, type=Path, help="folder with the curves")
    ap.add_argument("--config", required=True, type=Path, help="fit.yaml exported by the app")
    ap.add_argument("--out", type=Path, help="output folder (default: inside --data-dir)")
    ap.add_argument("--workers", type=int, help="parallel processes (default: all CPUs)")
    ap.add_argument(
        "--manifest-include", default="", metavar="instrument,paths",
        help="what the manifests record beyond the default whitelist (file base names and "
        "SHA-256): 'instrument' (a session's instrument serial number, start time and "
        "measurement title), 'paths' (the data folder); comma-separated. Default: neither.",
    )  # fmt: skip
    ap.add_argument(
        "--no-resolution-check", action="store_true",
        help="skip the end-of-fit resolution check (one more, finer simulation per file; "
        "on by default): for large batches. Each manifest records that it was off.",
    )  # fmt: skip
    args = ap.parse_args(argv)
    if not args.data_dir.is_dir():
        ap.error(f"{args.data_dir} is not a folder")
    if not args.config.is_file():
        ap.error(f"--config: {args.config} is not a file")
    try:
        include = provenance.include_set(
            [n.strip() for n in args.manifest_include.split(",") if n.strip()]
        )
    except ValueError as exc:
        ap.error(f"--manifest-include: {exc}")
    out_dir, table = run(
        args.data_dir, _config_text(args.config), args.out, args.workers,
        check=not args.no_resolution_check, include=include,
    )  # fmt: skip
    ok = int((table["status"] == "ok").sum())
    skipped = int((table["status"] == "skipped").sum())
    note = f" ({skipped} skipped)" if skipped else ""
    print(f"\n{ok}/{len(table)} curves fitted{note}. Results: {out_dir / 'results.csv'}")
    cfg = from_yaml(_config_text(args.config))
    # echem-lab first; the papers a surface or mixed model implements; Soft
    # Potato's citation only if it computed a fit (run.json says so, as the manifests do)
    print(f"\n{ECHEMLAB_CREDIT}\nPlease cite:\n  {ECHEMLAB_CITATION}")
    if isinstance(cfg.chemistry, MixedModel):
        # the model's own references: a film or a dissolution adds its papers
        refs = "\n  ".join(mixed.describe(cfg.chemistry)["references"].values())
        print(f"\nSimulated by echemlab.mixed (native solver). Cite the papers it implements:"
              f"\n  {refs}")  # fmt: skip
    elif isinstance(cfg.chemistry, SurfaceModel):
        refs = "\n  ".join(SURFACE_CITATIONS.values())
        print(f"\nSimulated by echemlab.surface. Cite the papers it implements:\n  {refs}")
    run_json = out_dir / "run.json"
    if run_json.is_file() and provenance.cites_softpotato(
        json.loads(run_json.read_text(encoding="utf-8"))
    ):
        print(f"\nComputed with Soft Potato. {SOFTPOTATO_CITATION_REQUEST}\n"
              f"  {SOFTPOTATO_CITATION}")  # fmt: skip
    return 0 if ok + skipped == len(table) else 1


if __name__ == "__main__":
    sys.exit(main())
