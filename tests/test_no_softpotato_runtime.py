"""Soft Potato is out of echem-lab's runtime: no import of it in the package.

echem-lab was built on and validated against Soft Potato; since 2.0 the runtime package,
the app and fit_folder.py import it nowhere, and pyproject lists it only in the `crosscheck`
extra (pinned to the 3.4.2 the frozen fixtures and live cross-checks were set on). tests/
may import it (the cross-checks skip without the extra); this file scans the rest.
"""

import ast
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
RUNTIME = [ROOT / "echemlab", ROOT / "app_parts", ROOT / "app.py", ROOT / "fit_folder.py"]


def _python_files():
    """Every .py file of the runtime package, the app and the batch entry point."""
    for path in RUNTIME:
        yield from (sorted(path.rglob("*.py")) if path.is_dir() else [path])


def _is_import_call(func) -> bool:
    """importlib.import_module(...), import_module(...) or __import__(...)."""
    name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", "")
    return name in ("import_module", "__import__")


def _softpotato_imports(path: Path, root: Path = ROOT) -> list[str]:
    """`import softpotato…` / `from softpotato… import …` anywhere in the file (any scope),
    and importlib calls naming it, as 'file:line'."""
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    hits = []
    for node in ast.walk(tree):
        names = []
        if isinstance(node, ast.Import):
            names = [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module:
            names = [node.module]
        elif isinstance(node, ast.Call) and _is_import_call(node.func):
            values = [*node.args, *(k.value for k in node.keywords)]
            names = [a.value for a in values if isinstance(a, ast.Constant)
                     and isinstance(a.value, str)]  # fmt: skip
        if any(n == "softpotato" or n.startswith("softpotato.") for n in names):
            hits.append(f"{path.relative_to(root)}:{node.lineno}")
    return hits


def test_the_runtime_imports_soft_potato_nowhere():
    """No file of echemlab/, app_parts/, app.py or fit_folder.py imports softpotato."""
    files = list(_python_files())
    assert len(files) > 50  # the scan found the package
    hits = [h for f in files for h in _softpotato_imports(f)]
    assert hits == []


def test_the_scan_sees_an_import_in_any_form(tmp_path):
    """The scan is not blind: plain, dotted, from-, nested and importlib imports are caught."""
    src = tmp_path / "m.py"
    src.write_text(
        "import softpotato as sp\nfrom softpotato.reactions import X\n"
        "def f():\n    import softpotato.techniques\n"
        "import importlib\nimportlib.import_module('softpotato')\nimport softpotatoes\n"
        "importlib.import_module('softpotato.reactions')\n"
        "importlib.import_module(name='softpotato')\n__import__('softpotato')\n"
        "print('softpotato.bib')\n",
        encoding="utf-8",
    )
    hits = _softpotato_imports(src, tmp_path)
    assert [h.split(":")[1] for h in hits] == ["1", "2", "4", "6", "8", "9", "10"]


def test_soft_potato_is_only_the_crosscheck_extra():
    """pyproject: not a runtime dependency; the `crosscheck` extra pins 3.4.2; the lock
    file agrees (softpotato only under that extra)."""
    tomllib = pytest.importorskip("tomllib")  # Python ≥ 3.11

    meta = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))["project"]
    assert not any(re.match(r"softpotato\b", d) for d in meta["dependencies"])
    assert meta["optional-dependencies"]["crosscheck"] == ["softpotato==3.4.2"]
    assert not any("softpotato" in d for d in meta["optional-dependencies"]["test"])
    lock = (ROOT / "uv.lock").read_text(encoding="utf-8")
    assert '{ name = "softpotato", marker = "extra == \'crosscheck\'", specifier = "==3.4.2" }' in (
        lock
    )
