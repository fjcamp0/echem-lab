"""echem-lab 2.0: a CPE behind R_u on layers and films runs on the native core.

Validation logic. surface.simulate hands the CPE's ladder (elements.cpe_ladder, absolute
units) to layers.simulate / films.simulate as a series element on the Kirchhoff row
(elements.CPELadderElement) wherever the layer or film is routed; the old per-FΓ ladder
paths (_ohmic_layer, _ohmic_film, _ohmic_kinetic_film, _ohmic_transport_film) are retired
for those classes. Checked here:

a. per retired path: the routed run against the same call on its old path (routing off),
   within 1e-5 of i_p (J3_BOUND, the behind-R_u gate). Layers in deviation form (BV k_s
   1e3), in absolute form (a held class with ROUTE_HELD_LAYERS_TO_CORE: k_s·t_scale 0.26),
   Frumkin g 1 (absolute), the kinetic square and a two-couple chain. Films (the two
   frozen old film paths and the live D(θ) path) on one grid: the old path on
   films.film_grid at OHMIC_FILM_RTOL 1e-11, as the routing check's reference (on their
   own grids the two differ by the grid residual, 2.9e-5, with or without the ladder);
b. the routing reads C_∞: the ladder reaches the core with the nodes surface builds (the
   series element's), and the block form is the one films.form / layers.make_block pick
   at C_dl = C_∞;
c. the cost rule: a CPE run on the core takes ≤ 1.5× the RHS evaluations of the core's
   C_dl = Q run and ≤ 20,000 per cycle (in test_cpe_ru.py, over typical film values).
"""

from dataclasses import replace

import _retired_fixtures as rf
import numpy as np
import pytest

from echemlab import films, layers, solution, surface
from echemlab.elements import CPELadderElement
from echemlab.params import Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel, SurfaceSquare

AREA = 1e-5  # m²
GAMMA = 1e-9  # mol cm⁻²
CPE = (1e-5, 0.8)  # Q (F s^(α−1)), α
J3_BOUND = 1e-5  # of i_p
CV = Waveform("CV", -0.4, 0.6, 0.1)

LAYERS = {  # (model, wave, needs ROUTE_HELD_LAYERS_TO_CORE)
    "dev BV k_s 1e3": (
        SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=1e3),), Gamma_mol_cm2=GAMMA,
                     Ru_ohm=500.0), CV, False),
    "abs BV k_s 1 (held class)": (
        SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=1.0),), Gamma_mol_cm2=GAMMA,
                     Ru_ohm=500.0), CV, True),
    "Frumkin g 1": (
        SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=100.0),), Gamma_mol_cm2=GAMMA,
                     beta=0.5, lam=0.5, Ru_ohm=300.0), CV, False),
    "kinetic square": (
        SurfaceModel(couples=(SurfaceCouple(ks_s=50.0),), Gamma_mol_cm2=GAMMA,
                     square=SurfaceSquare(ks_s=200.0, kH_ox=1e6, kH_red=1e7), Ru_ohm=300.0),
        CV, False),
    "chain": (
        SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=100.0), SurfaceCouple(E0=0.3, ks_s=300.0)),
                     Gamma_mol_cm2=GAMMA, Ru_ohm=300.0), CV, False),
}  # fmt: skip
TAU = 5 / (surface.FARADAY / (surface.GAS_CONSTANT * 298.15) * 0.1)  # w = 5 at 0.1 V/s
FILMS = {
    "path 8 Nernstian film": SurfaceModel(Gamma_mol_cm2=1e-8, tau_film_s=TAU, Ru_ohm=500.0),
    "path 9 kinetic film": SurfaceModel(couples=(SurfaceCouple(ks_s=1.0),), Gamma_mol_cm2=1e-8,
                                        tau_film_s=TAU, Ru_ohm=500.0),
    "path 10 D(θ) film": SurfaceModel(Gamma_mol_cm2=1e-8, tau_film_s=TAU, tau_ratio=10.0,
                                      Ru_ohm=500.0),
}  # fmt: skip
FILM_CV = Waveform("CV", -0.4, 0.4, 0.1)


def _spy_series(monkeypatch):
    """Record the `series` element of every solution.simulate call."""
    seen = []
    real = solution.simulate

    def spy(*a, **k):
        seen.append(k.get("series"))
        return real(*a, **k)

    monkeypatch.setattr(solution, "simulate", spy)
    return seen


def _ladder_at(wave, t):
    """The absolute ladder surface.simulate builds for these output times."""
    return surface.cpe_ladder(*CPE, surface.duration(wave), surface._output_dt(t, wave))


# ------------------------------------------------- a. the behind-R_u gate per retired path
@pytest.mark.parametrize("name", list(LAYERS))
def test_j3_layers_with_a_cpe_behind_ru(name, monkeypatch):
    """Routed (the ladder a series element) against _ohmic_layer's ladder (routing off),
    within J3_BOUND (1e-5 of i_p); the core got the ladder's nodes in absolute units."""
    model, wave, held = LAYERS[name]
    monkeypatch.setattr(surface, "ROUTE_HELD_LAYERS_TO_CORE", held)
    assert surface._held_back(model, AREA, wave, 1e-6) is held
    with monkeypatch.context() as mp:
        mp.setattr(surface, "_on_core", lambda *a: False)
        old = surface.simulate(model, AREA, wave, cpe=CPE)
    assert "surface_path" not in old.metadata
    seen = _spy_series(monkeypatch)
    got = surface.simulate(model, AREA, wave, t_eval=old.time, cpe=CPE)
    assert got.metadata["surface_path"] == surface.CORE_PATH_NOTE
    assert len(seen) == 1 and isinstance(seen[0], CPELadderElement)
    lad = _ladder_at(wave, old.time)
    for attr in ("w", "lam", "c_inf"):
        np.testing.assert_allclose(getattr(seen[0].ladder, attr), getattr(lad, attr), rtol=1e-12)
    ip = np.max(np.abs(old.current))
    assert np.max(np.abs(got.current - old.current)) < J3_BOUND * ip


@pytest.mark.parametrize("name", list(FILMS))
def test_j3_films_with_a_cpe_behind_ru_on_one_grid(name, monkeypatch):
    """The two old film paths and the D(θ) path with the ladder, on films.film_grid at
    OHMIC_FILM_RTOL 1e-11 (the routing check's reference), against films.simulate through
    surface.simulate's routing, within J3_BOUND (1e-5 of i_p); the core got the ladder (its
    C_∞ on the row). The two old paths are frozen (tests/_retired_fixtures.py:
    films.film_grid refined 4×), and the core runs on that grid; the D(θ) path
    (_ohmic_transport_film) is live, as before."""
    model = FILMS[name]
    if "D(θ)" in name:
        with monkeypatch.context() as mp:
            mp.setattr(surface, "_film_grid", lambda w, outer=False: films.film_grid(w))
            mp.setattr(surface, "FILM_RTOL", 1e-10)
            mp.setattr(surface, "OHMIC_FILM_RTOL", 1e-11)
            mp.setattr(surface, "ROUTE_TRANSPORT_FILMS_TO_CORE", False)
            old = surface.simulate(model, AREA, FILM_CV, cpe=CPE)
        assert "surface_path" not in old.metadata
        t, ref, fixture = old.time, old.current, None
    else:
        fixture = rf.cpe_name(name)
        assert rf.CASES[fixture].model == model and rf.CASES[fixture].cpe == CPE
        t = rf.read(fixture)[1]["time_s"].to_numpy()
    seen = _spy_series(monkeypatch)
    got = surface.simulate(model, AREA, FILM_CV, t_eval=t, cpe=CPE)
    assert got.metadata["surface_path"] == surface._film_core_note(model)
    assert len(seen) == 1 and isinstance(seen[0], CPELadderElement)
    c_inf = _ladder_at(FILM_CV, t).c_inf
    assert seen[0].capacitance() == pytest.approx(c_inf, rel=1e-12)
    if fixture is None:
        ip = np.max(np.abs(ref))
        assert np.max(np.abs(got.current - ref)) < J3_BOUND * ip
        return
    lad = CPELadderElement(_ladder_at(FILM_CV, t))
    blk = films.make_film_block(model, AREA, FILM_CV, lad.capacitance(), refine=rf.REFINE)
    same_grid = films.simulate(model, AREA, FILM_CV, t_eval=t, block=blk, series=lad)
    assert rf.compare(fixture, same_grid.current, J3_BOUND) < J3_BOUND


# ------------------------------------------------------------------ b. C_∞ decides
def test_the_form_and_the_holds_are_judged_with_c_inf(monkeypatch):
    """A Nernst face behind R_u: films.form is absolute at C_dl = 0 and deviation at
    C_dl > 0; a CPE is its C_∞ > 0 there, so the routed run is in deviation
    form, as at C_dl = C_∞. The layer block likewise: make_block at C_∞ (deviation at
    C_dl > 0 whatever the feedback), and the C_dl = 0 K-hold of _held_back never applies
    to a CPE."""
    model = FILMS["path 8 Nernstian film"]
    assert films.form(model, FILM_CV, 0.0) == "abs"
    t = np.linspace(0.0, surface.duration(FILM_CV), 801)
    c_inf = _ladder_at(FILM_CV, t).c_inf
    assert films.form(model, FILM_CV, c_inf) == "dev"
    res = surface.simulate(model, AREA, FILM_CV, t_eval=t, cpe=CPE)
    cdl = surface.simulate(model, AREA, FILM_CV, t_eval=t, Cdl_F=c_inf)
    assert res.metadata["film_form"] == cdl.metadata["film_form"]
    assert "deviation" in res.metadata["film_form"]
    # a layer whose C_dl = 0 run is K-held (feedback_K > DEVIATION_MAX_K_CDL0) is routed
    # with a CPE: C_∞ > 0 (the C_dl > 0 rule)
    strong = SurfaceModel(couples=(SurfaceCouple(ks_s=1e5),), Gamma_mol_cm2=1e-8, Ru_ohm=2e3)
    wave = Waveform("CV", -0.4, 0.6, 1.0)
    assert surface._held_back(strong, AREA, wave, 0.0)
    assert not surface._held_back(strong, AREA, wave, c_inf)
    # through surface.simulate: the run reaches the core with the
    # ladder, in the deviation block that C_∞ > 0 picks (absolute at C_dl = 0)
    assert not isinstance(layers.make_block(strong, AREA, wave, 0.0), layers.DeviationLayerBlock)
    seen = []
    real = solution.simulate

    def spy(*a, **k):
        seen.append((k.get("boundary"), k.get("series")))
        return real(*a, **k)

    monkeypatch.setattr(solution, "simulate", spy)
    t = np.linspace(0.0, surface.duration(wave), 401)
    run = surface.simulate(strong, AREA, wave, t_eval=t, cpe=CPE)
    assert run.metadata["surface_path"] == surface.CORE_PATH_NOTE
    assert np.all(np.isfinite(run.current))
    assert len(seen) == 1 and isinstance(seen[0][1], CPELadderElement)
    assert isinstance(seen[0][0], layers.DeviationLayerBlock)


def test_the_series_pass_through_refuses_c_dl_beside_it():
    """layers.simulate / films.simulate hand `series` to the core unchanged: C_dl with a
    series element is refused there by name, as solution.simulate does."""
    model, wave, _ = LAYERS["dev BV k_s 1e3"]
    t = np.linspace(0.0, surface.duration(wave), 201)
    el = CPELadderElement(_ladder_at(wave, t))
    with pytest.raises(ValueError, match="replaces C_dl"):
        layers.simulate(model, AREA, wave, t_eval=t, Cdl_F=1e-6, series=el)
    with pytest.raises(ValueError, match="replaces C_dl"):
        films.simulate(FILMS["path 9 kinetic film"], AREA, FILM_CV, t_eval=t[:50], Cdl_F=1e-6,
                       series=el)  # fmt: skip
    with pytest.raises(ValueError, match="behind R_u"):
        layers.simulate(replace(model, Ru_ohm=0.0), AREA, wave, t_eval=t, series=el)
