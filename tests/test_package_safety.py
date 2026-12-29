"""
test_package_safety.py — a safety net, not a guarantee.

(1) No direct import of a network, foreign-code or serialisation module in the package
(socket, urllib, requests, ctypes, marshal, pickle and their kin), and no eval, exec,
compile, __import__, importlib or unsafe YAML load anywhere in the package, the app or the
command line. Transitive imports are not checked (NumPy, SciPy and multiprocessing bring
their own), and a source scan proves little about behaviour: manual 15.2 says so.
(2) The worker processes are where the manual says they are: fit.py and batch.py only.
(3) The manual's dependency table states pyproject.toml's ranges as they are; the public
API adds no dependency of its own.

Inputs:  the package's source (echemlab/, app_parts/, app.py, fit_folder.py), pyproject.toml,
         docs/manual/15_security.md.
Outputs: none (assertions only).
"""

from __future__ import annotations

import ast
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
PACKAGE = sorted((ROOT / "echemlab").rglob("*.py"))
RUNTIME = (
    PACKAGE + sorted((ROOT / "app_parts").rglob("*.py")) + [ROOT / "app.py", ROOT / "fit_folder.py"]
)
# Modules the package never imports directly: network, foreign code, code objects and
# deserialisation of objects (pickle reaches the worker processes through multiprocessing,
# never from a file)
FORBIDDEN_MODULES = {"socket", "ssl", "urllib", "http", "requests", "httpx", "aiohttp",
                     "ftplib", "smtplib", "telnetlib", "xmlrpc", "ctypes", "cffi", "marshal",
                     "pickle", "dill", "cloudpickle", "shelve", "subprocess", "importlib",
                     "code", "codeop", "runpy", "webbrowser"}  # fmt: skip
FORBIDDEN_CALLS = {"eval", "exec", "compile", "__import__", "breakpoint"}
UNSAFE_YAML = {"load", "load_all", "unsafe_load", "unsafe_load_all", "full_load",
               "full_load_all", "Loader", "UnsafeLoader", "FullLoader"}  # fmt: skip
# Calls that run another program or replace this one
EXEC_PREFIXES = ("os.system", "os.popen", "os.exec", "os.spawn", "os.posix_spawn", "os.fork",
                 "pty.spawn")  # fmt: skip
# What starts worker processes
PROCESS_NAMES = {"concurrent.futures.ProcessPoolExecutor", "multiprocessing.Process",
                 "multiprocessing.Pool", "multiprocessing.get_context"}  # fmt: skip
# Where worker processes start (manual 15.2)
PROCESS_MODULES = {"fit.py", "batch.py"}


def _tree(path: Path) -> ast.AST:
    """The parsed source of one file."""
    return ast.parse(path.read_text(encoding="utf-8"), filename=str(path))


def _imports(tree: ast.AST) -> list[str]:
    """Top-level names of every module a file imports (absolute imports only)."""
    out = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            out += [a.name.split(".")[0] for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            out.append(node.module.split(".")[0])
    return out


def _aliases(tree: ast.AST) -> dict[str, str]:
    """What each imported name stands for: `import yaml as y` → {"y": "yaml"}, `from os
    import system` → {"system": "os.system"}."""
    out = {}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for a in node.names:
                out[a.asname or a.name.split(".")[0]] = a.name if a.asname else a.name.split(".")[0]
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            for a in node.names:
                out[a.asname or a.name] = f"{node.module}.{a.name}"
    return out


def _dotted(node: ast.AST, aliases: dict[str, str]) -> str | None:
    """The dotted name an expression refers to, through the file's import aliases."""
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if not isinstance(node, ast.Name):
        return None
    return ".".join([aliases.get(node.id, node.id), *reversed(parts)])


def _unsafe(name: str) -> bool:
    """A dotted name the package must not use: code evaluation, an unsafe YAML load, a
    call that runs another program."""
    head, _, last = name.rpartition(".")
    if name in FORBIDDEN_CALLS or (head in ("builtins", "__builtins__") and
                                   last in FORBIDDEN_CALLS):  # fmt: skip
        return True
    if head == "yaml" and last in UNSAFE_YAML:
        return True
    return name.startswith(EXEC_PREFIXES)


def findings(tree: ast.AST) -> list[str]:
    """Every use of a forbidden construct in one parsed file: a name resolved through its
    import aliases (called or referenced) that _unsafe refuses, and getattr(x, "<name>")
    with a literal forbidden name. A safety net: computed names and transitive imports are
    out of its reach."""
    aliases = _aliases(tree)
    out = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
            name = _dotted(node, aliases)
            if name is not None and _unsafe(name):
                out.append(f"{node.lineno}: {name}")
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id == "getattr" and len(node.args) >= 2
                and isinstance(node.args[1], ast.Constant)
                and isinstance(node.args[1].value, str)):  # fmt: skip
            attr = node.args[1].value
            if attr in FORBIDDEN_CALLS | UNSAFE_YAML or f"os.{attr}".startswith(EXEC_PREFIXES):
                out.append(f"{node.lineno}: getattr(..., {attr!r})")
    return sorted(set(out))


def test_the_package_imports_no_network_or_foreign_code_module():
    """echemlab imports none of FORBIDDEN_MODULES directly (a safety net: a transitive
    import, through NumPy, SciPy or multiprocessing, is not and cannot be checked)."""
    found = {f"{p.relative_to(ROOT)}: {m}" for p in PACKAGE for m in _imports(_tree(p))
             if m in FORBIDDEN_MODULES}  # fmt: skip
    assert not found, sorted(found)


def test_no_code_is_evaluated_and_yaml_is_loaded_safely():
    """No eval, exec, compile, __import__ (directly, through an alias, or by a literal
    getattr) in the package, the app or the CLI; YAML only through safe_load or the bounded
    SafeLoader (config.load_yaml), never a full or unsafe loader; no call that runs another
    program (os.system, os.popen, os.exec*, os.spawn*, os.fork)."""
    found = [f"{p.relative_to(ROOT)}:{f}" for p in RUNTIME for f in findings(_tree(p))]
    assert not found, found


UNSAFE_SAMPLES = [
    "eval('1')", "exec(code)", "compile(s, 'f', 'exec')", "__import__('importlib')",
    "import builtins\nbuiltins.eval('1')", "getattr(__builtins__, 'eval')('1')",
    "import yaml\nyaml.load(x)", "import yaml as y\ny.load(x)",
    "from yaml import load\nload(x)", "from yaml import full_load as fl\nfl(x)",
    "import yaml\nyaml.safe_load(x, Loader=yaml.Loader)", "import os\nos.system('ls')",
    "from os import system\nsystem('ls')", "import os as o\no.execv('/bin/sh', [])",
    "import os\nos.posix_spawn('/bin/sh', [], {})", "import os\ngetattr(os, 'system')('ls')",
]  # fmt: skip
SAFE_SAMPLES = [
    "import yaml\nyaml.safe_load(x)", "import yaml\nclass L(yaml.SafeLoader): pass",
    "getattr(obj, 'name')", "import os\nos.open(p, os.O_RDONLY)", "x.load(y)",
    "import json\njson.load(f)", "evaluate(x)",
]  # fmt: skip


@pytest.mark.parametrize("source", UNSAFE_SAMPLES)
def test_the_scan_finds_each_unsafe_form(source):
    """The detector the package is checked with finds each form, aliases included."""
    assert findings(ast.parse(source)), source


@pytest.mark.parametrize("source", SAFE_SAMPLES)
def test_the_scan_leaves_safe_forms_alone(source):
    """...and does not flag safe ones (a safe load, a json load, an unrelated getattr)."""
    assert not findings(ast.parse(source)), source


def test_the_import_scan_sees_aliased_and_from_imports():
    """The forbidden-module scan sees `import x as y` and `from x import y` too."""
    sample = ast.parse("import socket as s\nfrom urllib import request\nimport pickle\n")
    assert {"socket", "urllib", "pickle"} <= set(_imports(sample))


def test_worker_processes_start_where_the_manual_says():
    """Only fit.py and batch.py reach a process-starting API (ProcessPoolExecutor,
    multiprocessing's Process, Pool or get_context), as manual 15.2 lists them."""
    starters = set()
    for p in PACKAGE:
        tree = _tree(p)
        aliases = _aliases(tree)
        for node in ast.walk(tree):
            if isinstance(node, (ast.Name, ast.Attribute)) and isinstance(node.ctx, ast.Load):
                if _dotted(node, aliases) in PROCESS_NAMES:
                    starters.add(p.name)
    assert starters == PROCESS_MODULES


def test_the_api_adds_no_dependency():
    """echemlab.api, limits.py and provenance.py import the standard library, NumPy,
    pandas, SciPy and the package only."""
    allowed = set(sys.stdlib_module_names) | {"numpy", "pandas", "scipy", "echemlab",
                                              "__future__"}  # fmt: skip
    for name in ("api.py", "limits.py", "provenance.py"):
        extra = set(_imports(_tree(ROOT / "echemlab" / name))) - allowed
        assert not extra, (name, extra)


def _requirements() -> dict[str, str]:
    """pyproject.toml's runtime dependencies: {name: specifier}."""
    tomllib = pytest.importorskip("tomllib")  # Python ≥ 3.11
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    out = {}
    for req in data["project"]["dependencies"]:
        m = re.match(r"([A-Za-z0-9_.-]+)\s*(.*)", req)
        out[m.group(1)] = m.group(2).strip()
    return out


def test_the_manual_states_the_dependency_ranges_as_they_are():
    """Manual 15.8's table lists every runtime dependency with pyproject.toml's own range
    (what a normal install uses; uv.lock pins the development environment only)."""
    text = (ROOT / "docs" / "manual" / "15_security.md").read_text(encoding="utf-8")
    rows = dict(re.findall(r"^\| `([A-Za-z0-9_.-]+)` \| `([^`]*)` \|", text, re.MULTILINE))
    assert rows == _requirements()
