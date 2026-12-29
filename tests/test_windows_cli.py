"""Windows check of the command-line tools: each test fails on Windows with the earlier code
and passes with the fix on every OS (on macOS and Linux some of them pass with the earlier
code too: CRLF and backslashes are Windows-only).

What is checked: a redirected stdout in a narrow code page (cp1252) prints σ, ⁻, μ and Δ
(calibrate_folder.py --help and its report, a fit_folder.py progress line); a pool never
asks Windows for more than 61 workers; an output folder holding a file another program
keeps open is refused before any fit; calibrate --overwrite with a locked output says
"outputs not written" and keeps the earlier pair; a UTF-16 fit.yaml is read, and a
non-UTF-8 one is refused by name; calibrate's outputs end their lines with LF. And from
the app: a CSV download ends its lines with LF on every OS; a literature case
is named with forward slashes; a mechanism's name becomes a valid file name; spawned
workers inherit one BLAS thread; the example data check out with LF on every OS (examples
text files `text eol=lf`).
"""

import builtins
import io
import os
import subprocess
import sys
from pathlib import Path

import pandas as pd
import pytest
from test_calibrate import dpv_folder

from echemlab import batch, calibrate, fit, literature
from echemlab import io as eio

ROOT = Path(__file__).resolve().parents[1]


def _narrow_stdout(monkeypatch):
    """sys.stdout as Windows gives it to a pipe: cp1252, strict."""
    buf = io.BytesIO()
    stream = io.TextIOWrapper(buf, encoding="cp1252", errors="strict", write_through=True)
    monkeypatch.setattr(sys, "stdout", stream)
    return buf


def test_utf8_stdio_lets_a_cp1252_stream_print_greek(monkeypatch):
    """σ, ⁻, μ (U+03BC) and Δ raised UnicodeEncodeError on a cp1252 stream; after
    utf8_stdio() they are written as UTF-8."""
    from echemlab import console  # new module: imported here so the file collects on main

    buf = _narrow_stdout(monkeypatch)
    with pytest.raises(UnicodeEncodeError):
        print("σ = 1e⁻⁶ μA, ΔE")
    console.utf8_stdio()
    print("σ = 1e⁻⁶ μA, ΔE", flush=True)
    assert "σ = 1e⁻⁶ μA, ΔE" in buf.getvalue().decode("utf-8")


def test_utf8_stdio_leaves_a_utf8_stream_alone(monkeypatch):
    """A stream already in UTF-8 (macOS, Linux, the Windows console) is not reconfigured."""
    from echemlab import console

    stream = io.TextIOWrapper(io.BytesIO(), encoding="utf-8")
    monkeypatch.setattr(sys, "stdout", stream)
    console.utf8_stdio()
    assert sys.stdout is stream and stream.encoding == "utf-8" and stream.errors == "strict"


@pytest.mark.slow  # a fresh interpreter importing echemlab: ~20 s under load
def test_calibrate_help_prints_through_a_cp1252_pipe():
    """calibrate_folder.py --help has U+2212 and ⁻: through a cp1252 pipe it crashed."""
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    env.pop("PYTHONUTF8", None)
    run = subprocess.run([sys.executable, "calibrate_folder.py", "--help"], cwd=ROOT, env=env,
                         capture_output=True, timeout=120)  # fmt: skip
    assert run.returncode == 0, run.stderr.decode("utf-8", "replace")
    assert "−" in run.stdout.decode("utf-8")


def test_calibrate_report_prints_through_a_cp1252_stream(tmp_path, monkeypatch):
    """The report (σ, ≥) printed after the outputs were written made the run exit 1."""
    (tmp_path / "data").mkdir()
    data = dpv_folder(tmp_path / "data", reps=1, blanks=3)
    buf = _narrow_stdout(monkeypatch)
    argv = ["--data-dir", str(data), "--technique", "DPV", "--out", str(tmp_path / "out")]
    assert calibrate.main(argv) == 0
    assert "LOD =" in buf.getvalue().decode("utf-8")


def test_pool_cap_on_windows(monkeypatch):
    """Windows' ProcessPoolExecutor takes at most 61 workers: a pool asks for no more."""
    monkeypatch.setattr(fit, "MAX_POOL_WORKERS", 61)
    assert fit.pool_cap(100) == 61 and fit.pool_cap(8) == 8
    assert fit._pool_size(100, n_sweeps=200, batch=200) == 61
    monkeypatch.setattr(fit, "MAX_POOL_WORKERS", None)
    assert fit.pool_cap(100) == 100


def test_locked_output_is_refused_before_fitting(tmp_path, monkeypatch):
    """A results.csv open in Excel (Windows locks it) is found before any fit, by name."""
    out = tmp_path / "out"
    (out / "curves").mkdir(parents=True)
    (out / "results.csv").write_text("old", encoding="utf-8")
    (out / "curves" / "a.csv").write_text("old", encoding="utf-8")
    (out / "an_export.txt").write_text("data", encoding="utf-8")  # not an output of the run
    real_open = builtins.open
    locked = {"results.csv"}

    def locking_open(f, mode="r", *a, **k):
        if Path(f).name in locked and "+" in mode:
            raise PermissionError(13, "The process cannot access the file", str(f))
        return real_open(f, mode, *a, **k)

    monkeypatch.setattr(builtins, "open", locking_open)
    with pytest.raises(SystemExit) as err:
        batch._check_writable(out, ["a"])
    assert "results.csv" in str(err.value) and "nothing was fitted" in str(err.value)
    assert (out / "results.csv").read_text(encoding="utf-8") == "old"
    locked = {"a.csv"}  # a curve this run rewrites
    with pytest.raises(SystemExit, match="a.csv"):
        batch._check_writable(out, ["a"])
    locked = {"an_export.txt", "b.csv"}  # files this run does not write: not checked
    batch._check_writable(out, ["a"])


def test_calibrate_overwrite_with_a_locked_output_keeps_the_old_pair(tmp_path, capsys,
                                                                      monkeypatch):  # fmt: skip
    """--overwrite while results.csv is locked: the move aside fails; the rollback used to
    'restore' a backup that was never made (FileNotFoundError over the PermissionError)."""
    (tmp_path / "data").mkdir()
    data = dpv_folder(tmp_path / "data", reps=1, blanks=3)
    out = tmp_path / "out"
    argv = ["--data-dir", str(data), "--technique", "DPV", "--out", str(out), "--overwrite"]
    assert calibrate.main(argv) == 0
    before = {f: (out / f).read_bytes() for f in ("results.csv", "calibration.json")}
    capsys.readouterr()
    real_replace = os.replace

    def locked_replace(src, dst):
        if Path(src).name == "results.csv":
            raise PermissionError(13, "The process cannot access the file", str(src))
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", locked_replace)
    assert calibrate.main(argv) == 2
    err = capsys.readouterr().err
    assert "outputs not written: PermissionError" in err
    assert {f: (out / f).read_bytes() for f in before} == before
    assert not list(out.glob(".*.bak")) and not list(out.glob(".*.tmp"))


@pytest.mark.parametrize("encoding", ["utf-16", "utf-8-sig"])
def test_fit_yaml_in_utf16_or_with_a_bom_is_read(tmp_path, encoding):
    """Windows PowerShell 5.1 saves `>` as UTF-16 with a BOM; Notepad may add a UTF-8 BOM."""
    text = "# k⁰ in cm/s\nfit: [E0]\n"
    p = tmp_path / "fit.yaml"
    p.write_bytes(text.encode(encoding))
    assert batch._config_text(p).lstrip("﻿") == text


def test_fit_yaml_not_utf8_is_refused_by_name(tmp_path):
    """An "ANSI" (cp1252) fit.yaml with µ raised a bare UnicodeDecodeError."""
    p = tmp_path / "fit.yaml"
    p.write_bytes("# i in µA\nfit: [E0]\n".encode("cp1252"))
    with pytest.raises(SystemExit) as err:
        batch._config_text(p)
    assert "not UTF-8" in str(err.value) and "fit.yaml" in str(err.value)


@pytest.mark.parametrize("encoding", ["utf-16-le", "utf-32"])
def test_fit_yaml_with_nul_bytes_is_refused_by_name(tmp_path, encoding):
    """UTF-16 without a BOM, or UTF-32, failed later with YAML's misleading '#x0000' error."""
    p = tmp_path / "fit.yaml"
    p.write_bytes("fit: [E0]\n".encode(encoding))
    with pytest.raises(SystemExit, match="not UTF-8"):
        batch._config_text(p)


def test_csv_download_ends_lines_with_lf():
    """pandas used os.linesep: a CSV download had CRLF on Windows, another SHA-256 than on
    macOS for the same table."""
    data = eio.to_csv_bytes(pd.DataFrame({"E_V": [0.1, 0.2], "i_A": [1e-6, 2e-6]}))
    assert b"\r" not in data and data.count(b"\n") == 3


def test_calibrate_outputs_end_lines_with_lf(tmp_path, monkeypatch):
    """results.csv and calibration.json are the same bytes on every OS:
    pandas ends lines with os.linesep, so CRLF is forced here to catch that on any OS; the
    manifest goes through write_json, whose LF only Windows can show."""
    (tmp_path / "data").mkdir()
    data = dpv_folder(tmp_path / "data")
    out = tmp_path / "out"
    monkeypatch.setattr(os, "linesep", "\r\n")
    argv = ["--data-dir", str(data), "--technique", "DPV", "--area-cm2", "0.0707",
            "--out", str(out)]  # fmt: skip
    assert calibrate.main(argv) == 0
    for name in ("results.csv", "calibration.json"):
        raw = (out / name).read_bytes()
        assert b"\r" not in raw and raw.count(b"\n") > 1, name


def test_literature_case_named_with_forward_slashes():
    """The manifest named a case examples\\literature\\...\\case.yaml on Windows."""
    case = next(iter(literature.cases().values()))
    shown = literature._shown(case.path)
    assert (
        "\\" not in shown
        and shown.startswith("examples/literature/")
        and shown.endswith("case.yaml")
    )


@pytest.mark.slow  # the first Streamlit import: ~9 s
def test_mechanism_name_becomes_a_valid_file_name():
    """'GOx/glucose' and 'Cu(II)/Cu(I)/Cu(Hg)' made 'Save mechanism' offer an invalid name."""
    from app_parts.sidebar import _file_stem

    assert _file_stem("gox/glucose") == "gox_glucose"
    assert _file_stem('a\\b:c*d?e"f<g>h|i') == "a_b_c_d_e_f_g_h_i"
    assert _file_stem("cu(ii)") == "cu(ii)"
    assert _file_stem("NUL") == "NUL_" and _file_stem("com1") == "com1_"


def test_pool_workers_inherit_one_blas_thread(monkeypatch):
    """Each worker loaded OpenBLAS with a thread per CPU: out of memory with 14 workers."""
    for var in fit.BLAS_THREAD_VARS:
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("MKL_NUM_THREADS", "3")  # the user's own choice is kept
    fit.single_thread_blas_for_workers()
    assert os.environ["OPENBLAS_NUM_THREADS"] == "1" and os.environ["MKL_NUM_THREADS"] == "3"


def test_example_data_check_out_with_committed_bytes():
    """Example text files are `text eol=lf`: on disk they are the committed (LF) bytes on
    every OS, so they hash as on macOS. A checkout made before this rule keeps CRLF until
    its examples are checked out again (the recipe in the message)."""
    rel = "examples/synthetic_scan_rate_series/ferro_20mVs.txt"
    try:
        attr = subprocess.run(["git", "check-attr", "eol", "--", rel], cwd=ROOT,
                              capture_output=True, text=True).stdout  # fmt: skip
    except FileNotFoundError:
        pytest.skip("git not on PATH")
    if not attr:
        pytest.skip("not a git checkout")
    assert attr.strip().endswith("eol: lf")
    blob = subprocess.run(["git", "show", f"HEAD:./{rel}"], cwd=ROOT, capture_output=True).stdout
    assert (ROOT / rel).read_bytes() == blob, (
        "example data checked out before the eol=lf rule: from the repository root run "
        "git ls-files -z echem-lab/examples | xargs -0 rm -f -- && "
        "git checkout -- echem-lab/examples"
    )


def _text_io_without_encoding(path: Path) -> list[str]:
    """Calls in a source file that read or write text in the locale's encoding: read_text,
    write_text or open() in a text mode with no `encoding` (cp1252 on Windows)."""
    import ast

    found = []
    for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
        keys = {k.arg for k in node.keywords}
        if "encoding" in keys:
            continue
        if name == "read_text" and not node.args or name == "write_text" and len(node.args) < 2:
            found.append(f"{path.name}:{node.lineno} {name}")
        elif name == "open" and isinstance(func, ast.Name):  # os.open is bytes only
            mode = node.args[1] if len(node.args) > 1 else None
            mode = mode or next((k.value for k in node.keywords if k.arg == "mode"), None)
            text = mode.value if isinstance(mode, ast.Constant) else "r"
            if "b" not in text and len(node.args) < 4:
                found.append(f"{path.name}:{node.lineno} open {text!r}")
    return found


def test_library_scripts_and_benchmarks_name_their_text_encoding():
    """The package, the command-line scripts and the benchmark harnesses read and write text
    as UTF-8 by name. Without it Windows used cp1252: a benchmark script stopped writing its
    report on Ω and another could not read a UTF-8 fixture. macOS and Linux default to
    UTF-8, so the rule changes nothing there, and this check fails on every OS when a call
    leaves the encoding out."""
    paths = [*(ROOT / "echemlab").glob("*.py"), *ROOT.glob("*.py")]
    paths += [*(ROOT / "benchmarks").glob("*.py")]
    found = [hit for p in sorted(paths) for hit in _text_io_without_encoding(p)]
    assert not found, found
