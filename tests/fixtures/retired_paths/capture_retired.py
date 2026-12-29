"""Capture the curves of the surface paths M6b retires as frozen CSV fixtures (M6b, D-3).

Purpose: before M6b deletes surface.py's one-coefficient film integrators (paths 5, 6, 8, 9)
and the kinetic square at R_u = 0 (path 4), their J2/J3 curves are written next to this
file, so that the tests comparing a core block with them read frozen data. The case table,
the preset and the reader are in tests/_retired_fixtures.py.

It does not run on this tree, nor on any commit after 4d9624d: it calls the
integrators that commit deleted and sets surface.ROUTE_FILMS_TO_CORE, a switch deleted with
them (`_run` below). It is kept as the record of how the fixtures were made. To capture a
case again, check out a commit that still has the paths (6348766, the parent of 4d9624d, or
the one recorded as echemlab_commit in the fixture's header) in a separate worktree, copy
this tree's tests/_retired_fixtures.py into it, and run the script there; main() refuses a
tree without them. layer_square_r0 was captured that way at 6348766.

Usage (from echem-lab/ of that older checkout; it is NOT part of the test suite):

    env -u VIRTUAL_ENV uv run --frozen python tests/fixtures/retired_paths/capture_retired.py
    ... capture_retired.py --only square_r0 cpe_8     # some cases
    ... capture_retired.py --list

Outputs: one `<case>.csv` per case in this folder (format: tests/_retired_fixtures.py). For
each film case it also prints how far the core lands from the fixture on the same grid
(films.make_film_block(..., refine=4)), the check the consumers make.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))  # tests/, for _retired_fixtures

import _retired_fixtures as rf  # noqa: E402

from echemlab import films, surface  # noqa: E402
from echemlab.elements import CPELadderElement  # noqa: E402


@contextlib.contextmanager
def _patched(**attrs):
    """Set surface.<name> = value for the block, then restore."""
    old = {k: getattr(surface, k) for k in attrs}
    for k, v in attrs.items():
        setattr(surface, k, v)
    try:
        yield
    finally:
        for k, v in old.items():
            setattr(surface, k, v)


def _run(case: rf.Case, t_eval, refine=None, rtol=None):
    """surface.simulate of the case on its retired path: a film on films.film_grid(refine)
    at the fixture's rtol; the square with _on_core bypassed at (rtol, atol)."""
    kw = dict(t_eval=t_eval, Cdl_F=case.Cdl_F, cpe=case.cpe, **case.extra)
    if case.path == "_square_layer":
        with _patched(_on_core=lambda *a: False, KINETIC_RTOL=rtol[0], KINETIC_ATOL=rtol[1]):
            res = surface.simulate(case.model, case.area_m2, case.wave, **kw)
    else:
        grid = lambda w, outer=False: films.film_grid(w, refine)  # noqa: E731
        with _patched(_film_grid=grid, _film_atol=rf.film_atol(refine), FILM_RTOL=rf.FILM_RTOL,
                      OHMIC_FILM_RTOL=rf.OHMIC_FILM_RTOL, ROUTE_FILMS_TO_CORE=False):  # fmt: skip
            res = surface.simulate(case.model, case.area_m2, case.wave, **kw)
    assert "surface_path" not in res.metadata, "the run reached the core, not the old path"
    return res


def _core_dev(case: rf.Case, res) -> float:
    """max |core − fixture| / i_p, the core on the same grid (refine 4)."""
    series = None
    c_row = case.Cdl_F
    if case.cpe is not None:
        lad = surface.cpe_ladder(*case.cpe, surface.duration(case.wave),
                                 surface._output_dt(res.time, case.wave))  # fmt: skip
        series = CPELadderElement(lad)
        c_row = lad.c_inf
    blk = films.make_film_block(case.model, case.area_m2, case.wave, c_row, refine=rf.REFINE)
    got = films.simulate(case.model, case.area_m2, case.wave, t_eval=res.time,
                         Cdl_F=case.Cdl_F, block=blk, series=series)  # fmt: skip
    return float(np.max(np.abs(got.current - res.current)) / np.max(np.abs(res.current)))


def _commit() -> str:
    """HEAD of the checkout this runs in."""
    out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                         cwd=HERE)  # fmt: skip
    return out.stdout.strip() or "unknown"


def capture(name: str, commit: str) -> None:
    """Run one case at the fixture preset and its error reference, and write its CSV."""
    import scipy

    case = rf.CASES[name]
    t0 = time.perf_counter()
    if case.path == "_square_layer":
        fine = _run(case, None, rtol=(rf.SQUARE_RTOL, rf.SQUARE_ATOL))
        coarse = _run(case, fine.time, rtol=(rf.SQUARE_ERROR_RTOL, rf.SQUARE_ERROR_ATOL))
        preset = (f"KINETIC_RTOL {rf.SQUARE_RTOL:g}, KINETIC_ATOL {rf.SQUARE_ATOL:g} "
                  "(no mesh)")  # fmt: skip
        ref = {"KINETIC_RTOL": rf.SQUARE_ERROR_RTOL, "KINETIC_ATOL": rf.SQUARE_ERROR_ATOL}
        core = ""
    else:
        fine = _run(case, None, refine=rf.REFINE)
        coarse = _run(case, fine.time, refine=rf.ERROR_REFINE)
        preset = (
            f"P9 strict: FILM_RTOL {rf.FILM_RTOL:g}, OHMIC_FILM_RTOL {rf.OHMIC_FILM_RTOL:g}, "
            f"mesh_refine {rf.REFINE:g} (films.film_grid), atol as on the unrefined grid "
            f"floored at {rf.FILM_ATOL_FLOOR:g}"
        )
        ref = {"mesh_refine": rf.ERROR_REFINE}
        core = f", core on the same grid {_core_dev(case, fine):.2e}"
    own = coarse.current - fine.current
    ip = float(np.max(np.abs(fine.current)))
    header = {
        "fixture": name,
        "group": case.group,
        "note": case.note,
        "retired_path": f"surface.{case.path}",
        "echemlab_commit": commit,
        "scipy_version": scipy.__version__,
        "numpy_version": np.__version__,
        "python_version": sys.version.split()[0],
        "preset": preset,
        "parameters": json.dumps(case.parameters(), sort_keys=True),
        "error_reference": json.dumps(ref, sort_keys=True),
        "own_error_max_rel_ip": f"{np.max(np.abs(own)) / ip:.3e}",
        "own_error_definition": "max |i(error_reference) - i(preset)| / i_p, i_p = max "
        "|current_A|; per point in own_error_A",
        "units": "time_s s, potential_V V, current_A A (interval-averaged, as surface.simulate "
        "returns it), own_error_A A",
        "columns": ",".join(rf.COLUMNS),
    }
    assert tuple(header) == rf.HEADER_KEYS
    with rf.fixture_path(name).open("w", encoding="utf-8") as fh:
        for k, v in header.items():
            fh.write(f"# {k}: {v}\n")
        fh.write(",".join(rf.COLUMNS) + "\n")
        for row in zip(fine.time, fine.potential, fine.current, own):
            # repr of a Python float: shortest round-trip digits (a NumPy scalar's repr
            # is "np.float64(...)")
            fh.write(f"{float(row[0])!r},{float(row[1])!r},{float(row[2])!r},{row[3]:.6e}\n")
    print(f"{name}: own {header['own_error_max_rel_ip']}{core}, "
          f"{time.perf_counter() - t0:.1f} s", flush=True)  # fmt: skip


def main(argv=None) -> int:
    """Capture every case, or those named with --only."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--only", nargs="*", help="case names")
    ap.add_argument("--list", action="store_true", help="list the case names and stop")
    args = ap.parse_args(argv)
    if args.list:
        print("\n".join(rf.CASES))
        return 0
    if not hasattr(surface, "_film"):
        raise SystemExit("the retired paths are gone on this commit: check out its parent")
    commit = _commit()
    for name in args.only or list(rf.CASES):
        capture(name, commit)
    return 0


if __name__ == "__main__":
    sys.exit(main())
