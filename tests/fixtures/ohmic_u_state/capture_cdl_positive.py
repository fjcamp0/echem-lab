"""Freeze C_dl > 0 runs behind R_u as they were before the algebraic row's drop state.

Purpose: the ohmic-drop state (2026-12-21) changes only the algebraic Kirchhoff row (C = 0
behind R_u); the ODE row (C_dl > 0) must keep its bits. This script runs the cases of
tests/test_ohmic_drop_state.py (CASES there) and writes their currents, with the platform
and library versions they were taken on, to cdl_positive.npz beside it. The test compares
bit for bit only on that platform and those versions (bits differ by OS and BLAS: the Mac's
are not Windows').

Run it against the code to be frozen, not necessarily this tree: the frozen file was taken
from the ξ row's last state (6cbeffe0's echemlab, identical to 5a4aa8dd's solution.py and
integrators.py) on Windows x86, by putting that tree's echem-lab first on the path:

    PYTHONPATH=<older tree>/echem-lab python tests/fixtures/ohmic_u_state/capture_cdl_positive.py

Inputs: none (the cases are in the test module). Outputs: cdl_positive.npz (overwritten).
Not part of the test suite.
"""

from __future__ import annotations

import json
import os
import platform
import sys
from pathlib import Path

# as conftest.py does before numpy loads, so the key's thread counts are the test's
for _var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
             "VECLIB_MAXIMUM_THREADS"):  # fmt: skip
    os.environ.setdefault(_var, "1")

import numpy as np  # noqa: E402
import scipy  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.append(str(HERE.parents[1]))  # tests/, after the frozen tree's echemlab

from test_ohmic_drop_state import CASES, platform_key  # noqa: E402

import echemlab  # noqa: E402


def main() -> None:
    """Run every case and write the npz."""
    out = {}
    for name, run in CASES.items():
        out[name] = run()
        print(name, out[name].size, flush=True)
    key = platform_key()
    np.savez(HERE / "cdl_positive.npz", key=json.dumps(key), **out)
    print("frozen with", Path(echemlab.__file__).parent, json.dumps(key))
    print("numpy", np.__version__, "scipy", scipy.__version__, platform.platform())


if __name__ == "__main__":
    main()
