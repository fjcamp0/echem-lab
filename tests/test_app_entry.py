"""app.py imports nothing outside its __main__ guard, so a fit pool's workers stay light.

A fit pool is spawned (echemlab.fit.POOL_CONTEXT), and spawn re-runs the main script in each
worker as __mp_main__: under Streamlit that script is app.py. While the page lived there,
every worker imported Streamlit and all of app_parts, about 1.4 s per pool start on an
Apple M2 and 10-15 s per worker on Windows. The page is now app_parts/page.py.

Inputs:  app.py.
Outputs: none (assertions only).
"""

from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "app.py"


def test_app_py_has_only_a_docstring_and_the_main_guard():
    """Module level holds the docstring, the __future__ import at most, and the guard."""
    tree = ast.parse(APP.read_text(encoding="utf-8"))
    body = tree.body[1:] if ast.get_docstring(tree) else tree.body
    body = [n for n in body if not (isinstance(n, ast.ImportFrom) and n.module == "__future__")]
    assert len(body) == 1 and isinstance(body[0], ast.If), ast.dump(body[0])
    assert ast.unparse(body[0].test) == "__name__ == '__main__'"


def test_a_spawned_worker_rerunning_app_py_imports_no_streamlit():
    """What spawn does in a pool worker: run app.py as __mp_main__; Streamlit stays out."""
    code = (
        "import runpy, sys; runpy.run_path(sys.argv[1], run_name='__mp_main__'); "
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('streamlit', 'app_parts')))"
    )
    out = subprocess.run(
        [sys.executable, "-c", code, str(APP)], capture_output=True, text=True, check=True
    )
    assert out.stdout.strip() == "[]", out.stdout
