"""echem-lab 2.0: radial films (geometry as construction data; tested at d/r0 ≥ 0.1, no
thin-coating cut).

A film on a sphere or cylinder of radius r0 with thickness d obeys
∂_t c = r^-P ∂_r(r^P D ∂_r c); films.FilmGeometry gives the block its cell volumes and face
areas (radial metric r^P, P 2 sphere, 1 cylinder). Checked here:

a. large r0 (d/r0 = 1e-7) is the planar film;
b. at d/r0 = 0.1 and 1 (sphere) and 0.5 (cylinder), the block on the one grid against
   the Richardson extrapolation of the same block refined 2× and 4×: ≤ 1e-5 of i_p;
c. charge conservation: a slow LSV that converts the whole film passes
   Q = n·F·A·Γ·ΣV, ΣV = ((1 + ε)^(P+1) − 1)/((P + 1)·ε) (the radial film's inventory per
   electrode area, Γ = c·d), from the sampled current by Simpson, and the averaged
   current's Σ i·Δt is the same charge;
d. the radial film carries more charge than the planar one by ΣV and its wave is not the
   planar wave scaled (the outer cells are larger: the shape changes).
"""

import math

import numpy as np
import pytest
from scipy.integrate import simpson

from echemlab import films
from echemlab.params import Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel

AREA = 1e-6
GAMMA = 1e-9
V = 0.1
f = FARADAY / (GAS_CONSTANT * 298.15)
CV = Waveform("CV", E_start=-0.4, E_vertex=0.4, scan_rate_V_s=V)
QFG = FARADAY * AREA * GAMMA * 1e4


def _film(kts, w, v=V):
    """One-couple film at w = f·v·τ ('nernst': reversible face)."""
    tau = w / (f * v)
    ks = math.inf if kts == "nernst" else kts * f * v
    return SurfaceModel(couples=(SurfaceCouple(ks_s=ks),), Gamma_mol_cm2=GAMMA, tau_film_s=tau)


def _run(model, wave, geom, refine=1.0, **kw):
    """films.simulate on the block in films.form's form with this geometry and grid."""
    cls = films.DeviationFilmBlock if films.form(model, wave) == "dev" else films.FilmLawBlock
    blk = cls(model, AREA, wave, geom, refine)
    return films.simulate(model, AREA, wave, block=blk, **kw)


def _inventory(geom):
    """ΣV of a radial film per electrode area (units of d)."""
    e = geom.d_over_r0  # ((1 + ε)^(P+1) − 1)/((P + 1)·ε), expanded (no cancellation)
    return {"sphere": 1 + e + e * e / 3, "cylinder": 1 + e / 2}[geom.kind]


@pytest.mark.parametrize("kts", ["nernst", 1e2])
def test_large_r0_is_the_planar_film(kts):
    """d/r0 = 1e-7: the sphere's film is the planar one to 1e-6 of i_p."""
    model = _film(kts, 1.0)
    plan = _run(model, CV, None)
    sph = _run(model, CV, films.FilmGeometry("sphere", 1e-7), t_eval=plan.time)
    ip = np.max(np.abs(plan.current))
    assert np.max(np.abs(sph.current - plan.current)) < 1e-6 * ip


@pytest.mark.slow
@pytest.mark.parametrize(
    "kts, w, kind, eps",
    [("nernst", 1.0, "sphere", 0.1), ("nernst", 10.0, "sphere", 1.0),
     (1e2, 1.0, "sphere", 0.1), (1.0, 10.0, "cylinder", 0.5)],
)  # fmt: skip
def test_radial_film_is_converged_on_the_one_grid(kts, w, kind, eps):
    """b: refine-1 against the Richardson value of refine 2 and 4, ≤ 1e-5 of i_p."""
    model = _film(kts, w)
    geom = films.FilmGeometry(kind, eps)
    got = _run(model, CV, geom)
    r2 = _run(model, CV, geom, 2.0, t_eval=got.time).current
    r4 = _run(model, CV, geom, 4.0, t_eval=got.time).current
    ref = r4 + (r4 - r2) / 3.0
    ip = np.max(np.abs(ref))
    assert np.max(np.abs(got.current - ref)) < 1e-5 * ip


@pytest.mark.parametrize("kind, eps", [("sphere", 0.1), ("sphere", 1.0), ("cylinder", 0.5)])
def test_radial_film_charge_is_its_inventory(kind, eps):
    """c: an LSV −0.4 → 0.5 V at w 0.1 converts the film (p(0.5 V) = 1 − 3e-9): the
    sampled current integrates to F·A·Γ·ΣV within 1e-5, the averaged one sums to it."""
    geom = films.FilmGeometry(kind, eps)
    model = _film("nernst", 0.1)
    wave = Waveform("LSV", E_start=-0.4, E_vertex=0.5, scan_rate_V_s=V)
    t = np.linspace(0, 0.9 / V, 9001)
    smp = _run(model, wave, geom, t_eval=t, average=False)
    q = simpson(smp.current, x=t) / QFG
    want = _inventory(geom)
    assert q == pytest.approx(want, rel=1e-5)
    avg = _run(model, wave, geom, t_eval=t)
    mid = 0.5 * (t[1:] + t[:-1])
    dt = np.concatenate([mid, t[-1:]]) - np.concatenate([t[:1], mid])
    assert np.sum(avg.current * dt) / QFG == pytest.approx(want, rel=1e-5)
    plan = _run(model, wave, None, t_eval=t, average=False)
    scaled = plan.current * want
    assert np.max(np.abs(smp.current - scaled)) < 0.05 * np.max(np.abs(scaled))


def test_radial_wave_is_not_the_planar_wave_scaled():
    """d: at w 10 (diffusion across the film matters) the sphere at d/r0 = 1 differs from
    ΣV × the planar wave by more than 1 % of i_p (the metric changes the shape)."""
    model = _film("nernst", 10.0)
    geom = films.FilmGeometry("sphere", 1.0)
    sph = _run(model, CV, geom)
    plan = _run(model, CV, None, t_eval=sph.time)
    scaled = plan.current * _inventory(geom)
    assert np.max(np.abs(sph.current - scaled)) > 0.01 * np.max(np.abs(sph.current))


@pytest.mark.parametrize("kind", ["sphere", "cylinder"])
@pytest.mark.parametrize("eps", [1e-14, 1e-3, 2.0])
def test_radial_volumes_are_exact_at_any_d_over_r0(kind, eps):
    """Cell volumes sum to the exact inventory and are positive down to d/r0 = 1e-14
    (differencing the primitive gave zero volumes there)."""
    h, xc = films.film_grid(1.0)
    geom = films.FilmGeometry(kind, eps)
    vol, a = geom.weights(h, xc)
    assert np.all(vol > 0) and np.all(a >= 1)
    assert vol.sum() == pytest.approx(_inventory(geom), rel=1e-13)
    assert np.allclose(vol / h, 1.0, rtol=0, atol=10 * eps)


@pytest.mark.parametrize("kind, eps", [("sphere", 0.5), ("cylinder", 1.0)])
def test_radial_weights_and_operator_are_the_metric(kind, eps):
    """Each cell volume is its own quadrature of (1 + ε·ξ)^P, each face area (1 + ε·ξ)^P at
    the face; and the block's operator leaves a small residual on the exact steady radial
    profiles c = a + b/r (sphere) or a + b·ln r (cylinder) in the interior, ≥ 10× below
    the planar operator's (first order on this graded grid: 2.7e-3 → 1.4e-3 → 6.9e-4 at
    refine 1, 2, 4; inventory alone does not pin the conductances)."""
    from scipy.integrate import quad

    P = films.RADIAL_P[kind]
    geom = films.FilmGeometry(kind, eps)
    blk = films.FilmLawBlock(_film("nernst", 1.0), AREA, CV, geom)
    h, xc = blk.h, blk.xc
    faces = np.concatenate([[0.0], np.cumsum(h)])
    want = [quad(lambda x: (1 + eps * x) ** P, a, b)[0] for a, b in zip(faces[:-1], faces[1:])]
    assert np.allclose(blk.vol, want, rtol=1e-13, atol=0)
    assert np.allclose(geom.weights(h, xc)[1], (1 + eps * faces[1:-1]) ** P, rtol=1e-14)
    r = 1 + eps * xc  # r/r0 at the centres
    c = 1.0 / r if P == 2 else np.log(r)
    A = blk.A_all[: blk.cells, : blk.cells]
    lap = (A @ c)[1:-1] * blk.tau  # interior cells, units of c per ξ²
    scale = np.max(np.abs(np.diff(c) / np.diff(xc))) / h[1:-1]
    assert np.max(np.abs(lap) / scale) < 5e-3
    planar = (films.FilmLawBlock(_film("nernst", 1.0), AREA, CV).A_all[: blk.cells, : blk.cells]
              @ c)[1:-1] * blk.tau  # fmt: skip
    assert np.max(np.abs(planar) / scale) > 10 * np.max(np.abs(lap) / scale)
