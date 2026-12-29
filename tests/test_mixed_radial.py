"""Mixed models on sphere, hemisphere and cylinder.

Cases G1…G6, G8, G9 (the labels are in the test names). The core runs a mixed model's
solution on the radial grid (block fluxes and currents per unit A₀ at x = 0, where the
metric weight is 1); the layer's area is A₀ (`Electrode.area_m2`), not the planar
`area_mm2` field. The result is checked against:

- G1: an independent Laplace-domain reference for a coupled linear CA (layer couple, release
  of S1 into P, P/Q oxidised at the electrode; R_u 0, C_dl 0), with the geometry's surface
  kernel c̄(0) = K(s)·J̄ (J into the solution): planar 1/√(sD); sphere 1/(D(q + 1/r₀));
  cylinder K₀(qr₀)/(√(sD)K₁(qr₀)), q = √(s/D) (Carslaw & Jaeger 1959 §13.3 and §13.5; the
  cylinder's derivation in test_cylinder_oracle.py), inverted by fixed Talbot
  (`oracle_ie.talbot`, ~1e-12).
- G2: a hemisphere is the sphere's flux density on half its area.
- G3/G6: Γ → 0 is the solution model alone (`solution.simulate`, itself checked against
  the radial oracles), at R_u 0 and behind R_u.
- G4/G6: a spectator solution (its couple out of the window) leaves the layer alone at A₀
  (`surface.simulate(lay, A₀, …)`), at R_u 0 and behind R_u.
- G5/G8: r₀ → ∞ is the planar run per unit area (r₀ = 100 m: the curvature term √(Dt)/r₀
  is 2.7e-5 at 1 m over an 8 s CV, physics, not error), for a layer and a film.
- G9: `programme_refusal` is judged with A₀ (the feedback K ∝ A; the planar default area,
  5.6e3× a 10 µm sphere's, refused runs that are fine).
"""

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy import special

from echemlab import engine, mixed, solution, surface
from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.mixed import Exchange, MixedModel
from echemlab.params import Electrode, Numerics, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

sys.path.insert(0, str(Path(__file__).resolve().parent))
from oracle_ie import talbot  # noqa: E402

F = 96485.33212
NF = F / (8.314462618 * 298.15)
STRICT = Numerics(rtol=1e-10, mesh_refine=4.0)  # "strict" (not the Strict preset)
FAR = 2.5  # V: an E0' no sweep here reaches (a spectator couple)
CV = Waveform("CV", E_start=-0.4, E_vertex=0.4, scan_rate_V_s=0.1)

GEOMETRIES = [  # (geometry, r0 µm); planar uses area_mm2 = 1
    ("planar", 0.0),
    ("sphere", 10.0),
    ("hemisphere", 10.0),
    ("cylinder", 10.0),
    ("sphere", 1.0),
    ("cylinder", 1.0),
]
RADIAL = [("sphere", 10.0), ("hemisphere", 10.0), ("cylinder", 10.0)]


def _electrode(geo, r0_um):
    """A 1 mm² plane, or a radial electrode of radius r0_um (µm)."""
    if geo == "planar":
        return Electrode(area_mm2=1.0)
    return Electrode(geometry=geo, radius_um=r0_um)


def _rel(a, b):
    """max|a − b| / max|b|."""
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# ------------------------------------------------- G1: Laplace reference, coupled CA

D_SI = 1e-9  # m² s⁻¹ (1e-5 cm² s⁻¹) for P and Q
GT = 1e-6  # mol m⁻² (1e-10 mol cm⁻²)
KS, E0S, KDES = 10.0, 0.0, 5.0  # layer couple k_s (s⁻¹), E0' (V); release of S1 (s⁻¹)
K0P, E0P = 1e-5, -0.1  # P/Q: k0 (m s⁻¹), E0' (V)
E1, E2, TEND = -0.3, 0.1, 2.0  # step E1 → E2 held TEND s
G1_NORMAL = 5e-5  # of max|i_ref|, t ≥ 10 ms (measured ≤ 1.5e-6)
G1_STRICT = 2e-5  # measured ≤ 1e-7


def _g1_model():
    """S0 → S1 + e on the surface, S1 released into P (absent from the bulk), P → Q + e."""
    sol = MechanismSpec(
        "P",
        (SpeciesSpec("Q", D_SI * 1e4, 0.0), SpeciesSpec("P", D_SI * 1e4, 0.0)),
        (ElectronTransfer("Q", "P", E0P, 1, K0P * 100),),
    )
    lay = SurfaceModel(couples=(SurfaceCouple(E0=E0S, ks_s=KS, alpha=0.5),), Gamma_mol_cm2=1e-10)
    return MixedModel(sol, lay, (Exchange(1, "P", 0.0, KDES),))


def _kernel(geo, r0):
    """K(s): Laplace surface concentration per unit flux into the solution, r0 in m."""

    def K(s):
        q = np.sqrt(s / D_SI)
        if geo == "planar":
            return 1 / np.sqrt(s * D_SI)
        if geo in ("sphere", "hemisphere"):
            return 1 / (D_SI * (q + 1 / r0))
        z = q * r0
        # scaled Bessel functions: the exp(-z) factors cancel, no overflow at large |z|
        return special.kve(0, z) / (np.sqrt(s * D_SI) * special.kve(1, z))

    return K


def _current_bar(geo, r0):
    """Ī(s)/F per unit area (mol m⁻² s⁻¹ of electrons, anodic > 0) after the step to E2.

    Everything is linear at a held potential: the layer, dG0/dt = −kf G0 + kb G1,
    dG1/dt = kf G0 − (kb + k_des) G1 with G0(0) = GT, G1(0) = 0 (LawLayerBlock.initial: a
    state released into a species absent from the bulk starts empty); P fed by the release and
    oxidised, c̄_P = K(k_des Ḡ1 − kp c̄_P + kq c̄_Q), c̄_Q = K(kp c̄_P − kq c̄_Q).
    """
    a = 0.5  # transfer coefficients of both couples
    kf, kb = KS * math.exp(a * NF * (E2 - E0S)), KS * math.exp(-a * NF * (E2 - E0S))
    kp, kq = K0P * math.exp(a * NF * (E2 - E0P)), K0P * math.exp(-a * NF * (E2 - E0P))
    K = _kernel(geo, r0)

    def Ib(s):
        det = (s + kf) * (s + kb + KDES) - kf * kb
        G0 = GT * (s + kb + KDES) / det
        G1 = GT * kf / det
        k = K(s)
        x, y = k * kp, k * kq
        cP = k * KDES * G1 / (1 + x - y * x / (1 + y))
        cQ = x * cP / (1 + y)
        return (kf * G0 - kb * G1) + (kp * cP - kq * cQ)

    return Ib


def _g1_error(geo, r0_um, numerics):
    """max|i − i_ref|/max|i_ref| over t ≥ 10 ms, sampled currents (the reference is)."""
    el = _electrode(geo, r0_um)
    w = Waveform("CA", E_start=E1, E_step=E2, duration_s=TEND)
    t = np.linspace(0.01, TEND, 200)
    r = mixed.simulate(_g1_model(), el, w, t_eval=t, numerics=numerics)
    Ib = _current_bar(geo, r0_um * 1e-6)
    ref = np.array([F * engine.electrode_area_m2(el) * talbot(Ib, tt) for tt in r.time])
    k = r.time >= 0.01
    return _rel(r.current[k], ref[k]), r, ref


@pytest.mark.parametrize("geo, r0", GEOMETRIES)
def test_g1_coupled_ca_matches_the_laplace_reference(geo, r0):
    """G1 at Normal: the layer–release–oxidation chain on each geometry."""
    err, _, _ = _g1_error(geo, r0, Numerics())
    assert err < G1_NORMAL


@pytest.mark.slow
@pytest.mark.parametrize("geo, r0", GEOMETRIES)
def test_g1_coupled_ca_matches_the_laplace_reference_strict(geo, r0):
    """G1 at the strict preset."""
    err, _, _ = _g1_error(geo, r0, STRICT)
    assert err < G1_STRICT


def test_g1_reference_is_geometry_sensitive():
    """The radial reference differs from the planar one by order 1 (sphere 1 µm / planar
    per area: 0.61 at 50 ms, 0.12 at 2 s), so G1 tests the radial coupling, not only the
    layer; and r₀ → ∞ tends to the planar kernel."""
    plan, sph, big = (
        _current_bar("planar", 0),
        _current_bar("sphere", 1e-6),
        _current_bar("sphere", 1e3),
    )
    for t, lo, hi in ((0.05, 0.55, 0.67), (2.0, 0.10, 0.14)):
        assert lo < talbot(sph, t) / talbot(plan, t) < hi
    assert talbot(big, 0.5) == pytest.approx(talbot(plan, 0.5), rel=1e-5)
    cyl_big = _current_bar("cylinder", 1e3)
    assert talbot(cyl_big, 0.5) == pytest.approx(talbot(plan, 0.5), rel=1e-5)


# ------------------------------------------------- G2: hemisphere = half a sphere


def test_g2_hemisphere_is_half_the_sphere():
    """G2: same flux density, half the area: the current ratio is 0.5 to round-off."""
    m = _g1_model()
    w = Waveform("CA", E_start=E1, E_step=E2, duration_s=TEND)
    t = np.linspace(0.01, TEND, 50)
    s = mixed.simulate(m, _electrode("sphere", 10.0), w, t_eval=t)
    h = mixed.simulate(m, _electrode("hemisphere", 10.0), w, t_eval=t)
    assert np.max(np.abs(h.current / s.current - 0.5)) < 1e-12
    assert np.max(np.abs(h.current_surface / s.current_surface - 0.5)) < 1e-12
    np.testing.assert_allclose(h.gamma, s.gamma, rtol=1e-12, atol=0)


# ------------------------------------------------- G3, G4, G6: the two limits


def _sol(c=0.2, E0=0.0, k0=1.0):
    """Ox/Red at 0.2 mM Red, k0 in cm s⁻¹ (None: reversible)."""
    return MechanismSpec(
        "E",
        (SpeciesSpec("Ox", 1e-5, 0.0), SpeciesSpec("Red", 1e-5, c)),
        (ElectronTransfer("Ox", "Red", E0, 1, k0),),
    )


def _lay(gamma=3e-10, ks=50.0, E0=0.05, Ru=0.0):
    """A one-couple Langmuir layer."""
    return SurfaceModel(
        couples=(SurfaceCouple(E0=E0, ks_s=ks, alpha=0.5),), Gamma_mol_cm2=gamma, Ru_ohm=Ru
    )


G3_TOL = 1e-6  # of max|i|: Γ → 1e-16 vs the solution alone (measured ≤ 2.5e-7)
G4_TOL = 1e-5  # of max|i|: separate runs, own steps (measured ≤ 3.0e-6)
RU_CASES = [("sphere", 10.0), ("cylinder", 10.0)]


@pytest.mark.parametrize("geo, r0", RADIAL)
def test_g3_vanishing_layer_is_the_solution_alone(geo, r0):
    """G3: Γ = 1e-16 mol cm⁻² on each geometry is the solution model alone."""
    el = _electrode(geo, r0)
    m = MixedModel(_sol(k0=1e-2), _lay(1e-16))
    a = mixed.simulate(m, el, CV, average=False)
    ref = solution.simulate(_sol(k0=1e-2), el, CV, t_eval=a.time).current
    assert _rel(a.current, ref) < G3_TOL


@pytest.mark.parametrize("geo, r0", RADIAL)
def test_g4_parallel_channels_are_the_layer_and_the_solution_alone(geo, r0):
    """G4: no exchange, R_u 0: the layer's current is the layer alone on A₀ (the planar
    area_mm2 field would be 5.6e3× too large on a 10 µm sphere), and the rest is the
    solution alone (parallel channels add without R_u). The solution reference is pinned to
    MassMatrixRadau, where G4_TOL was set: on BDF its sweep legs
    restart every JAC_PIECE_V, and a restart moves an averaged sample by ~1e-5 of i_p."""
    el = _electrode(geo, r0)
    a0 = engine.electrode_area_m2(el)
    r = mixed.simulate(MixedModel(_sol(k0=1e-2), _lay()), el, CV)
    lay = surface.simulate(_lay(), a0, CV, t_eval=r.time).current
    sol = solution.simulate(_sol(k0=1e-2), el, CV, t_eval=r.time, charge=True,
                            _integrator="MassMatrixRadau")  # fmt: skip
    sol_avg = mixed._averaged(sol, CV)[0]  # the same interval averages mixed reports
    assert _rel(r.current_surface, lay) < G4_TOL
    assert _rel(r.current_solution, sol_avg) < G4_TOL
    # Γ is per unit A₀: the states hold Γ_T whatever the geometry
    np.testing.assert_allclose(r.gamma.sum(axis=1), 3e-6, rtol=1e-9)


def _ru(el, gamma=3e-10):
    """R_u (Ω) for a 10 mV ohmic drop at the layer's reversible peak n²F²vΓA₀/4RT."""
    i_p = F * NF / 4 * CV.scan_rate_V_s * gamma * 1e4 * engine.electrode_area_m2(el)
    return 0.01 / i_p


@pytest.mark.parametrize("geo, r0", RU_CASES)
def test_g6_behind_ru_vanishing_layer_is_the_solution_alone(geo, r0):
    """G6 (Γ → 0): behind R_u on a radial electrode, the solution alone behind R_u
    (the radial R_u path); the drop is ~70 mV at the solution's current."""
    el = _electrode(geo, r0)
    ru = _ru(el)
    m = MixedModel(_sol(k0=1e-2), _lay(1e-16), Ru_ohm=ru)
    a = mixed.simulate(m, el, CV, average=False)
    ref = solution.simulate(replace(_sol(k0=1e-2), Ru_ohm=ru), el, CV, t_eval=a.time).current
    assert _rel(a.current, ref) < G3_TOL


@pytest.mark.slow  # ≥ 5 s
@pytest.mark.parametrize("geo, r0", RU_CASES)
def test_g6_behind_ru_spectator_solution_leaves_the_layer_alone(geo, r0):
    """G6 (no solution current): a spectator solution behind R_u leaves the layer alone
    behind the same R_u on A₀ (10 mV drop at its peak)."""
    el = _electrode(geo, r0)
    ru = _ru(el)
    r = mixed.simulate(MixedModel(_sol(E0=FAR), _lay(), Ru_ohm=ru), el, CV)
    lay = surface.simulate(_lay(Ru=ru), engine.electrode_area_m2(el), CV, t_eval=r.time)
    assert _rel(r.current, lay.current) < G4_TOL
    assert np.max(np.abs(r.potential - r.potential_eff)) > 5e-3  # the drop is there


# ------------------------------------------------- G5, G8: r₀ → ∞ is planar per area

R_BIG_UM = 1e8  # 100 m: the curvature term √(Dt)/r₀ ≲ 1e-6 over the runs below
G5_TOL = 1e-5  # per-area current, of its max (CA measured 1.3e-6, a floor of separate runs)


def _per_area_gap(model, wave, numerics=Numerics()):
    """max|i/A₀ (sphere 100 m) − i/A (plane)| / max|i/A (plane)|."""
    plane = Electrode(area_mm2=1.0)
    big = _electrode("sphere", R_BIG_UM)
    p = mixed.simulate(model, plane, wave, numerics=numerics)
    s = mixed.simulate(model, big, wave, t_eval=p.time, numerics=numerics)
    return _rel(s.current / engine.electrode_area_m2(big), p.current / 1e-6)


def test_g5_large_sphere_is_planar_per_area_ca():
    """G5 on the G1 chain (CA)."""
    w = Waveform("CA", E_start=E1, E_step=E2, duration_s=TEND)
    assert _per_area_gap(_g1_model(), w) < G5_TOL


@pytest.mark.slow  # ≥ 5 s (strict CVs)
def test_g5_large_sphere_is_planar_per_area_cv_with_release():
    """G5 on a CV with release into the solution's oxidised species, at strict: at
    Normal two separate CV runs differ by 1.06e-5 of i per area whatever r₀ (100 m and
    10 km alike: the solver's floor, not curvature); at strict 7.4e-7 (1 m: 2.5e-5, the
    physical √(Dt)/r₀ term)."""
    m = MixedModel(_sol(k0=1e-2), _lay(), (Exchange(1, "Ox", 0.0, 0.5),))
    assert _per_area_gap(m, CV, STRICT) < G5_TOL


def _film(gamma=3e-10, w=1.0):
    """A one-couple Nernstian film, τ for w = f v τ at 0.1 V/s."""
    tau = w / (NF * 0.1)
    return SurfaceModel(
        couples=(SurfaceCouple(E0=0.05, ks_s=math.inf),), Gamma_mol_cm2=gamma, tau_film_s=tau
    )


@pytest.mark.slow  # ≥ 5 s (strict CVs)
def test_g8_film_large_sphere_is_planar_per_area():
    """G8 (r₀ → ∞): a film releasing its oxidised state into Ox, on a 100 m sphere,
    is the planar film per unit area."""
    m = MixedModel(_sol(k0=1e-2), _film(), (Exchange(1, "Ox", 0.0, 0.5),))
    assert _per_area_gap(m, CV, STRICT) < G5_TOL  # strict: the Normal floor as G5's CV


@pytest.mark.parametrize("geo, r0", [("sphere", 10.0), ("cylinder", 10.0)])
def test_g8_film_vanishing_is_the_solution_alone(geo, r0):
    """G8 (Γ → 0): a film of 1e-16 mol cm⁻² on a radial electrode is the solution
    model alone."""
    el = _electrode(geo, r0)
    m = MixedModel(_sol(k0=1e-2), _film(1e-16), (Exchange(1, "Ox", 0.0, 0.5),))
    a = mixed.simulate(m, el, CV, average=False)
    ref = solution.simulate(_sol(k0=1e-2), el, CV, t_eval=a.time).current
    assert _rel(a.current, ref) < G3_TOL


@pytest.mark.parametrize("geo, r0", [("sphere", 10.0), ("cylinder", 10.0)])
def test_g8_film_with_spectator_solution_is_the_film_alone_at_a0(geo, r0):
    """G8: no exchange and a spectator solution: the film alone on A₀."""
    el = _electrode(geo, r0)
    a0 = engine.electrode_area_m2(el)
    r = mixed.simulate(MixedModel(_sol(E0=FAR), _film()), el, CV)
    ref = surface.simulate(_film(), a0, CV, t_eval=r.time).current
    assert _rel(r.current_surface, ref) < G4_TOL
    assert r.gamma[0].sum() == pytest.approx(3e-6, rel=1e-9)


# ------------------------------------------------- G9: the programme refusal judges A₀


def _stiff_ru_model():
    """A fast layer behind a large R_u at C_dl 0: the feedback K = R_u·k_s·C_ads is
    6.6e4 on the planar default area 7.07 mm² (refused, > 1e4) and 12 on a 10 µm sphere."""
    return MixedModel(_sol(E0=FAR), _lay(gamma=1e-10, ks=1e4), Ru_ohm=1e6)


def test_g9_programme_refusal_is_judged_at_a0():
    """G9: the K of a 10 µm sphere is A₀/A_planar = 1.8e-4 of the planar one."""
    m = _stiff_ru_model()
    sph = _electrode("sphere", 10.0)
    assert mixed.programme_refusal(m, sph.area_mm2 * 1e-6, 0.0) is not None
    assert mixed.programme_refusal(m, engine.electrode_area_m2(sph), 0.0) is None


def test_g9_simulate_passes_a0_to_the_refusal_and_the_block(monkeypatch):
    """G9 (regression for the area bug): `_simulate_programme` judges and builds with
    A₀, not the planar `area_mm2` field a radial Electrode still carries."""
    seen = {}

    def refusal(model, area_m2=None, Cdl_F=None):
        seen["refusal"] = area_m2
        return None

    class Stop(Exception):
        pass

    def block(model, area_m2, wave):
        seen["block"] = area_m2
        raise Stop

    monkeypatch.setattr(mixed, "programme_refusal", refusal)
    monkeypatch.setattr(mixed, "LawLayerBlock", block)
    sph = _electrode("sphere", 10.0)
    w = Waveform("CA", E_start=E1, E_step=E2, duration_s=TEND)
    with pytest.raises(Stop):
        mixed.simulate(_g1_model(), sph, w, t_eval=np.linspace(0.01, TEND, 5))
    a0 = 4 * math.pi * (10e-6) ** 2
    assert seen == {"refusal": pytest.approx(a0, rel=1e-15), "block": pytest.approx(a0, rel=1e-15)}
    with pytest.raises(Stop):  # and the ramp path's block
        mixed.simulate(_g1_model(), sph, CV)
    assert seen["block"] == pytest.approx(a0, rel=1e-15)

    def film_block(model, area_m2, wave, Cdl_F=0.0):
        seen["film"] = area_m2
        raise Stop

    monkeypatch.setattr(mixed, "make_film_block", film_block)
    with pytest.raises(Stop):  # and a film's
        mixed.simulate(MixedModel(_sol(), _film()), sph, CV)
    assert seen["film"] == pytest.approx(a0, rel=1e-15)


def test_no_planar_area_field_is_read_in_mixed():
    """G9: no `area_mm2` is left in mixed.py (Γ is per unit A₀ everywhere)."""
    src = Path(mixed.__file__).read_text(encoding="utf-8")
    assert "area_mm2" not in src


def test_mixed_assumptions_name_the_geometry():
    """The model card no longer says planar diffusion for a layer or a film."""
    for card in (mixed.describe(MixedModel(_sol(), _lay())),
                 mixed.describe(MixedModel(_sol(), _film()))):  # fmt: skip
        first = card["assumptions"][0]
        assert "electrode's geometry" in first and "A₀" in first
        assert "planar semi-infinite" not in " ".join(card["assumptions"])


def test_app_takes_a_non_planar_mixed_fit_yaml():
    """A sphere fit.yaml was once refused in the app (its mixed form was planar); the mixed
    sidebar now has every geometry, so both uploaders take its electrode: the session's
    into the m_ fields, the form's through upload_electrode."""
    from app_parts.mixed_form import upload_electrode
    from app_parts.sidebar import electrode_widgets
    from echemlab.config import FitConfig, ReadSpec, read_session, to_yaml

    cfg = FitConfig(MixedModel(_sol(), _lay()), fit=["ads.S.Gamma"],
                    electrode=_electrode("sphere", 10.0), waveform=CV, read=ReadSpec())  # fmt: skip
    assert read_session(to_yaml(cfg)).model.electrode == cfg.electrode
    assert upload_electrode(to_yaml(cfg)) == cfg.electrode
    widgets = electrode_widgets(cfg.electrode, "m_", "m_")
    assert widgets["m_geometry"] == "sphere" and widgets["m_radius_um"] == 10.0
    assert upload_electrode(mixed.__name__) is None  # not a mapping: its own error
