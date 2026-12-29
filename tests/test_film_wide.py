"""echem-lab 2.0: wide windows on the film blocks finish (never hang).

The cases below each run in a child process under a wall guard (WALL_S): a run either
returns or the test fails naming the timeout, never hangs.

w 1 at 0.1 V/s (Γ 1e-9 mol cm⁻², A 1 mm²), R_u 0 and 200 Ω:
- ±2 V CVs at k_s·t_scale 1e6, n 1, n 2 and α 0.1;
- a 1 mV/s CV from −2 V at k_s 1e-3 s⁻¹ (w 0.01);
- ramps to ±2.0 V and a 5 s hold, k_s·t_scale 1e6 and 1e-2 (absolute form: a programme).
Checked: no spike (max |i| ≤ 1.01 i_rev on the CVs, i_rev = n²F²AΓv/4RT; on the holds
max |i| ≤ the ramp's i_rev bound), the charge bound (|Σ i·Δt| ≤ n·F·A·Γ·(1 + 1e-6)), and
agreement: at R_u 0 the old path on the same grid (FILM_RTOL 1e-10; frozen, its grid
refined 4×) within the R_u = 0 gate, 3e-6 of i_p; behind R_u (the old path took ~240 s to
> 300 s there) the other core form within the behind-R_u gate, 1e-5.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import _retired_fixtures as rf
import numpy as np
import pytest

from echemlab.surface import FARADAY, GAS_CONSTANT

WALL_S = 400.0  # per run, under a 4-worker load (core runs 5–36 s)
HERE = Path(__file__).parent
f = FARADAY / (GAS_CONSTANT * 298.15)
QFG = FARADAY * 1e-6 * 1e-9 * 1e4

CHILD = r"""
import json, math, sys
import numpy as np
from echemlab import films, surface
from echemlab.params import Waveform
from echemlab.programme import Programme
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel
a = json.loads(sys.argv[1])
f = FARADAY / (GAS_CONSTANT * 298.15)
v, n = a["v"], a["n"]
tau = a["w"] / (n * f * v)
ks = a["ks"] if a["ks"] is not None else a["kts"] * f * v
k = a.get("k", 1)  # a chain of k couples 0.1 V apart (M2b-c1)
model = SurfaceModel(couples=tuple(SurfaceCouple(ks_s=ks, alpha=a["alpha"], n=n,
                                                 E0=0.1 * j - 0.05 * (k - 1))
                                   for j in range(k)),
                     Gamma_mol_cm2=1e-9, tau_film_s=tau, Ru_ohm=a["Ru"])
cdl = a.get("Cdl", 0.0)
if a["hold"] is None:
    wave = Waveform("CV", E_start=a["lo"], E_vertex=a["hi"], scan_rate_V_s=v)
else:
    t1 = (a["hold"] - a["lo"]) / (v if a["hold"] > a["lo"] else -v)
    wave = Programme(legs=((0.0, t1, a["lo"], math.copysign(v, a["hold"] - a["lo"])),
                           (t1, t1 + 5.0, a["hold"], 0.0)), E_start=a["lo"])
if a["engine"] == "surface":  # routed through surface.simulate (dispatch, holds; M2b-c1)
    res = surface.simulate(model, 1e-6, wave, Cdl_F=cdl)
    t, i = res.time, res.current
    nfev = (res.metadata.get("surface_path"), res.metadata.get("film_form"))
else:
    if a["engine"] == "routed":
        blk = films.make_film_block(model, 1e-6, wave, cdl)
    elif a["engine"] == "refine4":  # the frozen old path's grid (M6b)
        blk = films.make_film_block(model, 1e-6, wave, cdl, refine=4.0)
    else:
        blk = {"dev": films.DeviationFilmBlock, "abs": films.FilmLawBlock,
               "kdev": films.KDeviationFilmBlock, "kabs": films.KFilmLawBlock}[a["engine"]](
            model, 1e-6, wave)
    t_eval = np.load(a["out"] + ".t.npy") if a["engine_ref"] else None
    res = films.simulate(model, 1e-6, wave, t_eval=t_eval, block=blk, Cdl_F=cdl)
    t, i = res.time, res.current
    nfev = res.metadata.get("integrator", {}).get("nfev")
    nfev = (nfev, "dev" if isinstance(blk, films.DeviationFilmBlock) else "abs")
np.save(a["out"] + ".t.npy", t)
np.save(a["out"] + "." + a["engine"] + ".npy", i)
print(json.dumps({"nfev": nfev}))
"""


def _run(tmp_path, engine, case, ref=False):
    """One run in a child process under WALL_S; (t, i, nfev)."""
    out = str(tmp_path / "run")
    args = {**case, "engine": engine, "engine_ref": ref, "out": out}
    try:
        proc = subprocess.run([sys.executable, "-c", CHILD, json.dumps(args)], timeout=WALL_S,
                              capture_output=True, text=True, cwd=HERE.parent)  # fmt: skip
    except subprocess.TimeoutExpired:
        pytest.fail(f"{engine} run of {case} did not finish in {WALL_S} s")
    assert proc.returncode == 0, proc.stderr[-2000:]
    nfev = json.loads(proc.stdout.strip().splitlines()[-1])["nfev"]
    return np.load(out + ".t.npy"), np.load(out + "." + engine + ".npy"), nfev


def _case(Ru, kts=1e6, n=1, alpha=0.5, w=1.0, v=0.1, lo=-2.0, hi=2.0, hold=None, ks=None):
    """A row as the child reads it."""
    return dict(Ru=Ru, kts=kts, n=n, alpha=alpha, w=w, v=v, lo=lo, hi=hi, hold=hold, ks=ks)


CVS = {
    "±2 V n 1": dict(),
    "±2 V n 2": dict(n=2),
    "±2 V α 0.1": dict(alpha=0.1),
    "1 mV/s from −2 V, k_s 1e-3": dict(ks=1e-3, w=0.01, v=1e-3, lo=-2.0, hi=0.5),
}


def _bounds(t, i, case):
    """No spike past i_rev and the charge bound."""
    n = case["n"]
    i_rev = n * n * f * case["v"] * QFG / 4
    assert np.max(np.abs(i)) <= 1.01 * i_rev
    mid = 0.5 * (t[1:] + t[:-1])
    dt = np.concatenate([mid, t[-1:]]) - np.concatenate([t[:1], mid])
    q = np.cumsum(i * dt)
    assert np.max(np.abs(q)) <= n * QFG * (1 + 1e-6)
    return i_rev


@pytest.mark.slow
@pytest.mark.parametrize("Ru", [0.0, 200.0])
@pytest.mark.parametrize("name", sorted(CVS))
def test_wide_window_cv_finishes_within_bounds(tmp_path, name, Ru):
    """±2 V CVs and the slow sweep from −2 V: the routed form (films.make_film_block)
    finishes, stays within the bounds, and agrees with the reference (module docstring)."""
    case = _case(Ru, **CVS[name])
    t, i, (_, form) = _run(tmp_path, "routed", case)
    _bounds(t, i, case)
    if Ru == 0:
        # the old path frozen (tests/_retired_fixtures.py, its grid refined 4×): the
        # routed form on that grid against it
        fx = rf.wide_name(name)
        model, wave = rf.wide_case(**CVS[name])
        assert (rf.CASES[fx].model, rf.CASES[fx].wave) == (model, wave)
        np.save(str(tmp_path / "run") + ".t.npy", rf.read(fx)[1]["time_s"].to_numpy())
        _, same_grid, _ = _run(tmp_path, "refine4", case, ref=True)
        assert rf.compare(fx, same_grid, 3e-6) < 3e-6
    else:
        _, ref, _ = _run(tmp_path, "abs" if form == "dev" else "dev", case, ref=True)
        assert np.max(np.abs(i - ref)) < 1e-5 * np.max(np.abs(ref))


@pytest.mark.slow
@pytest.mark.parametrize("Ru", [0.0, 200.0])
@pytest.mark.parametrize("kts", [1e6, 1e-2])
@pytest.mark.parametrize("hold", [2.0, -2.0])
def test_hold_far_past_e0_finishes(tmp_path, hold, kts, Ru):
    """Ramp to ±2.0 V at 0.1 V/s, hold 5 s (absolute form): finishes, ends near zero
    current, charge bound, and the deviation form agrees within 1e-5 of i_rev."""
    lo = -hold
    case = _case(Ru, kts=kts, lo=lo, hold=hold)
    t, i, (_, form) = _run(tmp_path, "routed", case)
    assert form == "abs"
    i_rev = _bounds(t, i, case)
    assert abs(i[-1]) < 1e-3 * i_rev
    _, ref, _ = _run(tmp_path, "dev", case, ref=True)
    assert np.max(np.abs(i - ref)) < 1e-5 * np.max(np.abs(ref))
    assert math.isfinite(float(np.sum(i)))


# the classes un-held by the k-field blocks, on ±2 V behind R_u (Nernst face)
UNHELD = {
    "thin, C_dl 0 (k abs)": dict(w=1e-2, Ru=200.0),
    "thin, C_dl 1e-9 (k dev)": dict(w=1e-2, Ru=200.0, Cdl=1e-9),
    "thin chain k 2, C_dl 0": dict(w=1e-2, Ru=200.0, k=2),
    "feedback, 2e4 Ω, C_dl 0": dict(w=1.0, Ru=2e4),
}


@pytest.mark.slow
@pytest.mark.parametrize("name", sorted(UNHELD))
def test_wide_window_unheld_nernst_behind_ru(tmp_path, name):
    """±2 V CVs of the classes now routed to the core (a Nernst face behind R_u, thin or at
    K_film > 300): surface.simulate routes them to the core in the k-field form the rule
    gives, the run finishes under the wall guard, keeps the bounds (k couples: |i| ≤
    k·i_rev, the cumulative charge ≤ k·n·FAΓ plus C_dl's ΔE·C_dl) and agrees with the
    two-field absolute block (the form that passed the behind-R_u gate on these rows)
    within that gate's 1e-5 of i_p."""
    from echemlab import films, surface

    row = dict(UNHELD[name])
    k = row.get("k", 1)
    case = {**_case(row.pop("Ru"), kts=None, ks=math.inf, **{"w": row.pop("w")}), **row}
    t, i, (path, note) = _run(tmp_path, "surface", case)
    cdl = case.get("Cdl", 0.0)
    assert path == surface.FILM_CORE_PATH_NOTE
    assert note == films.FORM_NOTE["kdev" if cdl > 0 else "kabs"]
    i_rev = case["n"] ** 2 * f * case["v"] * QFG / 4  # per couple: k 2 overlap 0.1 V apart
    assert np.max(np.abs(i)) <= 1.01 * k * i_rev
    mid = 0.5 * (t[1:] + t[:-1])
    dt = np.concatenate([mid, t[-1:]]) - np.concatenate([t[:1], mid])
    q = np.cumsum(i * dt)
    assert np.max(np.abs(q)) <= k * QFG * (1 + 1e-3) + cdl * (case["hi"] - case["lo"])
    _, ref, _ = _run(tmp_path, "abs", case, ref=True)
    assert np.max(np.abs(i - ref)) < 1e-5 * np.max(np.abs(ref))
