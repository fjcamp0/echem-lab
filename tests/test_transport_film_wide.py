"""Wide windows on the D(θ) film blocks finish: a run either returns or the test fails
naming the timeout, never hangs. A subset of the wide-window rows, each run in a child
process under a wall guard (WALL_S).

w 1 at 0.1 V/s (Γ 1e-9 mol cm⁻², A 1 mm²), r 0.01 and 100, R_u 0 and 200 Ω with C_dl 0 (the
class where the old D(θ) path behind R_u, surface._ohmic_transport_film, took 370 s /
978 k RHS at r 0.01):
- ±2 V CVs at k_s·t_scale 1e6, n 1, n 2 and α 0.1;
- a 1 mV/s CV from −2 V at k_s 1e-3 s⁻¹ (w 0.01);
- ramps to ±2.0 V and a 5 s hold, k_s·t_scale 1e6 and 1e-2 (absolute form: a programme).
Checked: no spike (max |i| ≤ 1.6 i_rev, i_rev = n²F²AΓv/4RT: the D(θ) peak at w 1 is 1.57
i_rev in every engine), the charge bound (|Σ i·Δt| ≤ n·F·A·Γ·(1 + 1e-6), no C_dl),
and agreement: at R_u 0 on a CV the old D(θ) path (surface._transport_film with routing
off) on the same grid (FILM_RTOL 1e-9) within 3e-6 of i_p; behind R_u and on the holds (no
old D(θ) programme path) the other block form within 1e-5. Routed: the same CVs through
surface.simulate reach the block (its metadata says so) and equal the block run to 1e-9 of
i_p; behind R_u, where surface may judge the drop negligible and run R_u 0, within 1e-5.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from echemlab.surface import FARADAY, GAS_CONSTANT

WALL_S = 400.0  # per run, under a 3-worker load (core runs take 1–17 s)
HERE = Path(__file__).parent
f = FARADAY / (GAS_CONSTANT * 298.15)
QFG = FARADAY * 1e-6 * 1e-9 * 1e4

CHILD = r"""
import json, math, sys
import numpy as np
from echemlab import films, surface
from echemlab import transport_films as tf
from echemlab.params import Waveform
from echemlab.programme import Programme
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel
a = json.loads(sys.argv[1])
f = FARADAY / (GAS_CONSTANT * 298.15)
v, n = a["v"], a["n"]
tau = a["w"] / (n * f * v)
ks = a["ks"] if a["ks"] is not None else a["kts"] * f * v
model = SurfaceModel(couples=(SurfaceCouple(ks_s=ks, alpha=a["alpha"], n=n),),
                     Gamma_mol_cm2=1e-9, tau_film_s=tau, tau_ratio=a["r"], Ru_ohm=a["Ru"])
if a["hold"] is None:
    wave = Waveform("CV", E_start=a["lo"], E_vertex=a["hi"], scan_rate_V_s=v)
else:
    t1 = (a["hold"] - a["lo"]) / (v if a["hold"] > a["lo"] else -v)
    wave = Programme(legs=((0.0, t1, a["lo"], math.copysign(v, a["hold"] - a["lo"])),
                           (t1, t1 + 5.0, a["hold"], 0.0)), E_start=a["lo"])
if a["engine"] == "old":
    surface.ROUTE_TRANSPORT_FILMS_TO_CORE = False  # M2b-b's switch, if present
    surface._film_grid = lambda w, outer=False: films.film_grid(w)
    surface.FILM_RTOL, surface.OHMIC_FILM_RTOL = 1e-9, 1e-10
    res = surface.simulate(model, 1e-6, wave, t_eval=np.load(a["out"] + ".t.npy"))
    assert "surface_path" not in res.metadata
    t, i, nfev = res.time, res.current, None
elif a["engine"] == "surface":
    res = surface.simulate(model, 1e-6, wave, t_eval=np.load(a["out"] + ".t.npy"))
    assert res.metadata["surface_path"] == surface.TRANSPORT_FILM_CORE_PATH_NOTE
    t, i = res.time, res.current
    nfev = (res.metadata.get("ohmic_drop"), res.metadata["film_form"])
else:
    if a["engine"] == "routed":
        blk = tf.make_transport_film_block(model, 1e-6, wave)
    else:
        blk = (tf.DeviationTransportFilmBlock if a["engine"] == "dev"
               else tf.TransportFilmBlock)(model, 1e-6, wave)
    t_eval = np.load(a["out"] + ".t.npy") if a["engine_ref"] else None
    res = tf.simulate(model, 1e-6, wave, t_eval=t_eval, block=blk)
    t, i = res.time, res.current
    nfev = res.metadata.get("integrator", {}).get("nfev")
    nfev = (nfev, "dev" if isinstance(blk, tf.DeviationTransportFilmBlock) else "abs")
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


def _case(Ru, r, kts=1e6, n=1, alpha=0.5, w=1.0, v=0.1, lo=-2.0, hi=2.0, hold=None, ks=None):
    """One wide-window row as the child reads it."""
    return dict(Ru=Ru, r=r, kts=kts, n=n, alpha=alpha, w=w, v=v, lo=lo, hi=hi, hold=hold, ks=ks)


CVS = {
    "±2 V n 1": dict(),
    "±2 V n 2": dict(n=2),
    "±2 V α 0.1": dict(alpha=0.1),
    "1 mV/s from −2 V, k_s 1e-3": dict(ks=1e-3, w=0.01, v=1e-3, lo=-2.0, hi=0.5),
}


def _bounds(t, i, case):
    """No spike past 1.6·i_rev and the charge bound."""
    n = case["n"]
    i_rev = n * n * f * case["v"] * QFG / 4
    assert np.max(np.abs(i)) <= 1.6 * i_rev
    mid = 0.5 * (t[1:] + t[:-1])
    dt = np.concatenate([mid, t[-1:]]) - np.concatenate([t[:1], mid])
    q = np.cumsum(i * dt)
    assert np.max(np.abs(q)) <= n * QFG * (1 + 1e-6)
    return i_rev


@pytest.mark.slow
@pytest.mark.parametrize("r", [0.01, 100.0])
@pytest.mark.parametrize("Ru", [0.0, 200.0])
@pytest.mark.parametrize("name", sorted(CVS))
def test_wide_window_d_theta_cv_finishes_within_bounds(tmp_path, name, Ru, r):
    """±2 V CVs and the slow sweep from −2 V: the routed form (make_transport_film_block)
    finishes, stays within the bounds, and agrees with the reference (module docstring)."""
    case = _case(Ru, r, **CVS[name])
    t, i, (_, form) = _run(tmp_path, "routed", case)
    _bounds(t, i, case)
    if Ru == 0:
        _, ref, _ = _run(tmp_path, "old", case)
        assert np.max(np.abs(i - ref)) < 3e-6 * np.max(np.abs(ref))
    else:
        _, ref, _ = _run(tmp_path, "abs" if form == "dev" else "dev", case, ref=True)
        assert np.max(np.abs(i - ref)) < 1e-5 * np.max(np.abs(ref))


@pytest.mark.slow
@pytest.mark.parametrize("Ru", [0.0, 200.0])
@pytest.mark.parametrize("kts", [1e6, 1e-2])
@pytest.mark.parametrize("hold", [2.0, -2.0])
def test_d_theta_hold_far_past_e0_finishes(tmp_path, hold, kts, Ru):
    """Ramp to ±2.0 V at 0.1 V/s, hold 5 s, r 0.01 (absolute form): finishes, ends near zero
    current, charge bound, and the deviation form agrees within 1e-5 of i_p."""
    case = _case(Ru, 0.01, kts=kts, lo=-hold, hold=hold)
    t, i, (_, form) = _run(tmp_path, "routed", case)
    assert form == "abs"
    i_rev = _bounds(t, i, case)
    assert abs(i[-1]) < 1e-3 * i_rev
    _, ref, _ = _run(tmp_path, "dev", case, ref=True)
    assert np.max(np.abs(i - ref)) < 1e-5 * np.max(np.abs(ref))
    assert math.isfinite(float(np.sum(i)))


@pytest.mark.slow
@pytest.mark.parametrize("r", [0.01, 100.0])
@pytest.mark.parametrize("Ru", [0.0, 200.0])
@pytest.mark.parametrize("name", sorted(CVS))
def test_wide_window_d_theta_cv_routed_through_surface(tmp_path, name, Ru, r):
    """surface.simulate routes the wide CVs to the block (no old path), within the
    bounds, and returns the block's own run (module docstring)."""
    case = _case(Ru, r, **CVS[name])
    _, ref, _ = _run(tmp_path, "routed", case)
    t, i, (drop, _) = _run(tmp_path, "surface", case, ref=True)
    _bounds(t, i, case)
    tol = 1e-9 if (Ru == 0 or drop is None) else 1e-5
    assert np.max(np.abs(i - ref)) < tol * np.max(np.abs(ref))
