"""echem-lab 2.0: sphere, hemisphere and cylinder on the native core.

Validation logic. solution._metric weights the box1Y boxes of the planar core by the radial
metric (1 + x/r₀)^P (P = 2 sphere and hemisphere, 1 cylinder; Rudolph 2004 eq. 16 and
eqs. 45–46, Compton 2014 eq. 4.62, all read on the rendered PDF), the core multiplies the
per-area fluxes by A₀ = Electrode.area_m2, and a "reversible" couple runs at
k₀ = max(1 m/s, 1e5·D_max/L_min) (solution.reversible_k0). Here:

- Cottrell at a sphere (Compton 2014 eq. 4.71, checked on p. 94 of the render);
- hemisphere = sphere flux density on half the area (identity);
- Cottrell at a cylinder: Carslaw–Jaeger f(θ) (Klymenko 2012 eq. 7), evaluated here to
  ~1e-12, checked against its short-time series;
- slow LSV at a sphere against the Duhamel form, and the normalised steady-state wave of
  eq. 4.73 (p. 95) within the transient factor r₀/√(πDt);
- reversible LSV at a sphere against the exact Duhamel form (on the node-0 Nernst row; the
  earlier k₀ stand-in met it too);
- EC′ at a sphere (Danckwerts transform of eq. 4.71, equal D as it assumes);
- unequal D at a hemisphere: reversible vs Butler–Volmer at 10³ cm/s;
- first step and domain at r₀ 0.1–1 µm, from the first output time;
- a block is geometry-blind: layer + spectator solution at r₀ = 1 m equals planar;
- a refinement check (absolute bound vs a refined reference; ratio only above 1e-5; |Δ|/3
  and Richardson recorded beside the true error).

Measured values (Normal preset, mesh_refine 1) are in each docstring.
The sphere integral-equation oracle is a separate test module.
"""

import math

import numpy as np
import pytest
from scipy import integrate, special

from echemlab import engine, lumping, solution
from echemlab.mechanism import ChemicalStep, MechanismSpec, SpeciesSpec
from echemlab.mixed import LawLayerBlock, MixedModel
from echemlab.params import Chemistry, Electrode, Numerics, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

F = solution.FARADAY
D = 1e-9  # m²/s, every species (equal D: the closed forms below assume it)
C_BULK = 1.0  # mol/m³
DEFAULT_TOL = 5e-5  # the core's default accuracy on closed forms
STEP = Waveform("CA", E_step=-0.5, duration_s=1.0)
EQUAL = Chemistry(D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5)
EULER = 0.5772156649015329


def _spec(chem: Chemistry) -> MechanismSpec:
    """The resolved, lumped MechanismSpec engine.run gives the native core."""
    return lumping.reduce(engine.resolve(chem, None)).spec


def _run(chem, electrode, wave, refine=1.0, t=None, charge=False):
    """One native run at the Normal preset (rtol 1e-8)."""
    num = Numerics(engine="native", mesh_refine=refine)
    return solution.simulate(_spec(chem), electrode, wave, t, numerics=num, charge=charge)


def _sphere(r_um, geometry="sphere"):
    """A sphere (or hemisphere, cylinder) of radius r_um µm."""
    return Electrode(geometry=geometry, radius_um=r_um)


def cylinder_f(theta: float) -> float:
    """Carslaw–Jaeger f(θ) = (4/π²)∫₀^∞ e^{−θu²} du / (u[J₀(u)² + Y₀(u)²]), θ = Dt/r₀².

    Cottrell flux at a cylinder is (D c*/r₀)·f(θ) (Klymenko 2012 eq. 7). Near u = 0 the
    integrand decays only as 1/(u ln²u): on (0, 1) u = e^{−s}, and past s = 40 (u < 4e-18,
    J₀ = 1, Y₀ = (2/π)(ln(u/2) + γ) to double precision) its tail is integrated in closed
    form, (π/2)[π/2 − atan((2/π)(s₀ + ln 2 − γ))]. A plain quadrature underflows e^{−s} near
    s = 745 and loses that tail: 1.3e-3 absolute, 1.4e-3 of f at θ = 1.
    """

    def low(s):
        u = math.exp(-s)
        return math.exp(-theta * u * u) / (special.j0(u) ** 2 + special.y0(u) ** 2)

    def high(u):
        return math.exp(-theta * u * u) / (u * (special.j0(u) ** 2 + special.y0(u) ** 2))

    s0 = 40.0
    total = integrate.quad(low, 0.0, s0, limit=1000, epsabs=0.0, epsrel=1e-13)[0]
    k = 2.0 / math.pi
    total += (math.pi / 2 - math.atan(k * (s0 + math.log(2.0) - EULER))) / k
    for a, b in ((1.0, 3.0), (3.0, 10.0), (10.0, 30.0), (30.0, math.inf)):
        total += integrate.quad(high, a, b, limit=1000, epsabs=0.0, epsrel=1e-13)[0]
    return 4.0 / math.pi**2 * total


def _cottrell(geometry, r0, t, k=0.0):
    """Exact diffusion-limited current magnitude (A) of a step at t (s); EC′ rate k (s⁻¹).

    Sphere and hemisphere: Compton 2014 eq. 4.71, I = FAD c*/r₀ (1 + r₀/√(πDt)); with EC′
    (equal D), Danckwerts' transform gives J = Dc*[1/r₀ + √(k/D) erf√(kt) + e^{−kt}/√(πDt)]
    (planar limit Delahay–Stiehl). Cylinder: cylinder_f.
    """
    area = Electrode(geometry=geometry, radius_um=r0 * 1e6).area_m2
    t = np.asarray(t, float)
    if geometry == "cylinder":
        return np.array([F * area * D * C_BULK / r0 * cylinder_f(D * tt / r0**2) for tt in t])
    if k:
        j = (
            D
            * C_BULK
            * (
                1 / r0
                + math.sqrt(k / D) * special.erf(np.sqrt(k * t))
                + np.exp(-k * t) / np.sqrt(math.pi * D * t)
            )
        )
        return F * area * j
    return F * area * D * C_BULK * (1 / r0 + 1 / np.sqrt(math.pi * D * t))


def _duhamel_lsv(wave, r0, t, E0=0.0):
    """Reversible LSV current per area over F (mol m⁻² s⁻¹) at a sphere, equal D (exact).

    The surface depletion is h = 1/(1 + e^{f(E − E⁰)}); a step to depletion gives
    J = Dc*(1/r₀ + 1/√(πDt)), so by Duhamel J/c* = D h(t)/r₀ + √(D/π)[h(0)/√t +
    ∫₀ᵗ h'(u)/√(t − u) du] (as the Soft Potato test of test_engine.py; u = t − z²).
    """
    f = solution.F_RT
    sgn = -1.0 if wave.E_vertex < wave.E_start else 1.0
    v = wave.scan_rate_V_s

    def h(u):
        return 1.0 / (1.0 + math.exp(f * (wave.E_start + sgn * v * u - E0)))

    def dh(u):
        hu = h(u)
        return -sgn * hu * (1 - hu) * f * v

    conv = integrate.quad(lambda z: 2 * dh(t - z * z), 0, math.sqrt(t), limit=500,
                          epsabs=0.0, epsrel=1e-11)[0]  # fmt: skip
    return C_BULK * (D * h(t) / r0 + math.sqrt(D / math.pi) * (h(0) / math.sqrt(t) + conv))


# ---------------------------------------------------------------------- the metric itself
def test_area_by_geometry_matches_soft_potato():
    """Electrode.area_m2: 4πr₀², 2πr₀², 2πr₀L, planar as given; equal to Soft Potato's own
    geometry objects (since retired), so engine.electrode_area_m2 no longer needs them."""
    r0 = 7e-6
    cases = {
        "planar": Electrode(area_mm2=3.0),
        "sphere": _sphere(7.0),
        "hemisphere": _sphere(7.0, "hemisphere"),
        "cylinder": Electrode(geometry="cylinder", radius_um=7.0, length_mm=2.0),
    }
    exact = {"planar": 3e-6, "sphere": 4 * math.pi * r0**2, "hemisphere": 2 * math.pi * r0**2,
             "cylinder": 2 * math.pi * r0 * 2e-3}  # fmt: skip
    for name, el in cases.items():
        assert el.area_m2 == pytest.approx(exact[name], rel=1e-14)
        assert engine.electrode_area_m2(el) == el.area_m2


@pytest.mark.parametrize("scheme", solution.METRICS)
def test_radial_metric_reduces_to_planar_and_integrates_the_shell(scheme):
    """Planar arrays are the planar core's, bit for bit; r₀ → ∞ tends to planar; the volumes
    integrate the shell ∫(1 + x/r₀)^P dx (box1: exactly; box1Y: as its midpoint sum,
    O(ΔY²))."""
    x = 1e-8 * (1.05 ** np.arange(120) - 1) / 0.05
    planar = solution._metric(x, scheme)
    for geometry in ("planar",):
        got = solution._metric(x, scheme, geometry, None)
        assert all(np.array_equal(a, b) for a, b in zip(planar, got))
    for geometry, p in (("sphere", 2), ("hemisphere", 2), ("cylinder", 1)):
        # atol=0: the first volumes (~1e-9 m) sit below allclose's default atol (box1's shell
        # difference cancelled to 2.45 % at r₀ = 1e6 m, and to zero volumes, a division by
        # zero in the operator, at larger r₀)
        for big_r0 in (1e6, 1e12, 1e20):
            far = solution._metric(x, scheme, geometry, big_r0)
            assert np.all(far[0] > 0)
            assert np.allclose(far[0], planar[0], rtol=1e-9, atol=0) and np.allclose(
                far[1], planar[1], rtol=1e-9, atol=0
            )
        r0 = 1e-6
        vol, gf = solution._metric(x, scheme, geometry, r0)
        if scheme == "box1Y":
            assert vol[0] == planar[0][0]  # node 0: half box, weight 1 at r₀
        shell = r0 / (p + 1) * ((1 + x[-1] / r0) ** (p + 1) - 1)  # ∫₀^{x_N} w dx
        tol = 1e-12 if scheme == "box1" else 3e-3
        assert vol.sum() == pytest.approx(shell, rel=tol)
        assert np.array_equal(solution.node_volumes(x, scheme, geometry, r0), vol)
    with pytest.raises(ValueError, match="radius"):
        solution._metric(x, scheme, "sphere", None)


@pytest.mark.parametrize("geometry", ["sphere", "hemisphere", "cylinder"])
def test_box1y_uniform_grid_limit_keeps_the_radial_weights(geometry):
    """A uniform radial mesh is box1Y's γ → 1 limit with the radial weights, not the planar
    arrays (which an earlier merge of the γ = 1 limit returned whatever the geometry); a γ
    within 1e-7 of 1 lands next to it."""
    r0 = 1e-6
    x = np.linspace(0.0, 4e-6, 5)
    vol, gf = solution._metric(x, "box1Y", geometry, r0)
    p = solution.RADIAL_EXPONENT[geometry]
    w = (1 + x / r0) ** p
    h = 1e-6
    assert np.allclose(gf, (1 + (x[:-1] + h / 2) / r0) ** p / h, rtol=1e-12, atol=0)
    assert np.allclose(vol, [h / 2, *(w[1:-1] * h), w[-1] * h / 2], rtol=1e-12, atol=0)
    g = 1 + 1e-7
    xg = h * (g ** np.arange(5) - 1) / (g - 1)
    vg, gg = solution._metric(xg, "box1Y", geometry, r0)
    assert np.allclose(vg, vol, rtol=1e-6, atol=0) and np.allclose(gg, gf, rtol=1e-6, atol=0)


def test_reversible_k0_scales_with_the_mass_transfer_coefficient():
    """k₀,rev = max(1 m/s, 1e5·D_max/L_min): planar with no physical length keeps 1 m/s
    (planar results do not move); a 1 µm sphere gets 100 m/s, a 0.1 µm one 1000 m/s."""
    spec = _spec(EQUAL)
    assert solution.reversible_k0(spec, Electrode()) == solution.REVERSIBLE_K0_M_S
    assert solution.reversible_k0(spec, _sphere(10.0)) == pytest.approx(10.0)
    assert solution.reversible_k0(spec, _sphere(1.0)) == pytest.approx(100.0)
    assert solution.reversible_k0(spec, _sphere(0.1)) == pytest.approx(1000.0)
    res = _run(EQUAL, _sphere(1.0), STEP)
    assert res.metadata["reversible_k0_m_s"] == pytest.approx(100.0)
    assert res.metadata["geometry"] == "sphere"


def test_cylinder_f_meets_its_short_time_series():
    """cylinder_f against f ≈ (πθ)^{−1/2} + 1/2 − (1/4)√(θ/π) + θ/8 at small θ (the
    series, Carslaw & Jaeger): 2.6e-13 at θ = 1e-6, 2.5e-9 at 1e-4."""
    for theta, tol in ((1e-6, 1e-11), (1e-4, 1e-8)):
        series = (1 / math.sqrt(math.pi * theta) + 0.5 - 0.25 * math.sqrt(theta / math.pi)
                  + theta / 8)  # fmt: skip
        assert cylinder_f(theta) == pytest.approx(series, rel=tol)


# ---------------------------------------------------------------------- B rows
def _ca_error(geometry, r_um, t_min=0.01, k=0.0, chem=EQUAL, refine=1.0):
    """Max relative error of the native CA current against the closed form, t ≥ t_min."""
    res = _run(chem, _sphere(r_um, geometry), STEP, refine)
    keep = res.time >= t_min - 1e-12
    exact = _cottrell(geometry, r_um * 1e-6, res.time[keep], k)
    return float(np.max(np.abs(-res.current[keep] - exact) / exact)), res


@pytest.mark.parametrize("r_um", [10.0, 5.0, 1.0])
def test_b1_cottrell_at_a_sphere(r_um):
    """Sphere Cottrell (5 µm is the slow-LSV check's sphere), eq. 4.71, t ∈ [0.01, 1] s,
    ≤ 5e-5 (the slow-LSV check below is held to 2e-4).

    Measured 7.7e-6 (10 µm), 9.4e-6 (5 µm), 1.6e-5 (1 µm); an earlier patched core 3.3e-5 /
    1.6e-5.
    """
    err, _ = _ca_error("sphere", r_um)
    assert err <= DEFAULT_TOL


def test_b2_hemisphere_is_the_sphere_on_half_the_area():
    """Hemisphere current = ½ sphere current to 1e-12, and ≤ 5e-5 of eq. 4.71 / 2."""
    err, hemi = _ca_error("hemisphere", 10.0)
    sphere = _run(EQUAL, _sphere(10.0), STEP)
    ratio = hemi.current[1:] / sphere.current[1:]
    assert np.max(np.abs(ratio - 0.5)) <= 1e-12
    assert err <= DEFAULT_TOL


@pytest.mark.parametrize("r_um", [10.0, 1.0])
def test_b3_cottrell_at_a_cylinder(r_um):
    """Cylinder Cottrell against Carslaw–Jaeger, t ∈ [0.01, 1] s, ≤ 5e-5.

    Measured 5.3e-6 (10 µm), 6.0e-6 (1 µm); an earlier patched core 3.6e-5 / 6.0e-6.
    """
    err, _ = _ca_error("cylinder", r_um)
    assert err <= DEFAULT_TOL


def test_b4_slow_lsv_at_a_sphere_and_its_steady_state_wave():
    """A 5 µm sphere at 1 mV/s (test_engine's Soft Potato case, on the core).

    Against the Duhamel form over the whole sweep, ≤ 2e-4 of i_max (1.6e-5); the normalised wave
    i/i_end against eq. 4.73's 1/(1 + e^θ) (Nernstian, K_red → ∞) only to the transient
    factor eq. 4.73 neglects. On a sweep that factor is r₀/√(πDτ), τ = RT/(F|v|) the time
    the wave takes (1.8e-2 here), not r₀/√(πDt_end) (2.8e-3, which the measured 1.12e-2
    exceeds): the Duhamel memory term is h'·r₀√(τ/(πD)) while the wave rises. The tolerance
    must be at least r₀/√(πDt_end); this one is. Tightens Soft Potato's 2 %.
    """
    wave = Waveform("LSV", E_start=0.4, E_vertex=-0.6, scan_rate_V_s=0.001)
    el, r0 = _sphere(5.0), 5e-6
    res = _run(EQUAL, el, wave)
    i = -res.current
    idx = np.arange(1, len(res.time), 9)
    exact = np.array([F * el.area_m2 * _duhamel_lsv(wave, r0, res.time[k]) for k in idx])
    assert np.max(np.abs(i[idx] - exact)) / np.max(exact) <= 2e-4
    theta = solution.F_RT * res.potential
    shape = 1.0 / (1.0 + np.exp(theta))
    transient = r0 / math.sqrt(math.pi * D / (solution.F_RT * wave.scan_rate_V_s))
    assert np.max(np.abs(i / i[-1] - shape)) <= transient


@pytest.mark.parametrize("r_um, v", [(10.0, 0.1), (10.0, 1.0), (1.0, 0.1), (1.0, 1.0)])
def test_b5_reversible_lsv_at_a_sphere(r_um, v):
    """Reversible LSV against the exact Duhamel form, ≤ 5e-5 of i_max, on the node-0 Nernst
    row: no k₀ scaling is needed. Measured on the row: 3.6e-6, 1.3e-5 (10 µm at 0.1, 1 V/s),
    1.6e-5, 1.6e-5 (1 µm, mesh-limited).

    The earlier k₀ stand-in, measured with the factor 1e5: 8.7e-6, 2.1e-5 (10 µm at 0.1, 1 V/s),
    1.6e-5, 1.6e-5 (1 µm). With 1e4: 5.4e-5, 1.0e-4 at 10 µm (k₀ stays at the 1 m/s
    floor), as expected; 1 m/s alone gave 3.3e-4 at 1 µm.
    """
    wave = Waveform("LSV", E_start=0.3, E_vertex=-0.3, scan_rate_V_s=v)
    el = _sphere(r_um)
    res = _run(EQUAL, el, wave)
    assert res.metadata["nernst_rows"]
    idx = np.arange(1, len(res.time), 7)
    exact = np.array([F * el.area_m2 * _duhamel_lsv(wave, r_um * 1e-6, res.time[k])
                      for k in idx])  # fmt: skip
    assert np.max(np.abs(-res.current[idx] - exact)) / np.max(exact) <= DEFAULT_TOL


@pytest.mark.parametrize("r_um", [10.0, 1.0])
def test_b6_ec_prime_at_a_sphere(r_um):
    """EC′ (k = 1e4 s⁻¹) step at a sphere vs the Danckwerts transform of eq. 4.71,
    t ∈ [0.01, 1] s, ≤ 5e-5. The transform assumes D_Ox = D_Red: equal D here.

    Measured 1.7e-6 (10 µm), 1.0e-5 (1 µm); earlier 1.9e-6 / 1.1e-5.
    """
    chem = Chemistry(mechanism="EC'", k_chem_s=1e4, D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5)
    err, _ = _ca_error("sphere", r_um, k=1e4, chem=chem)
    assert err <= DEFAULT_TOL


def test_b7_unequal_d_reversible_vs_fast_bv_at_a_hemisphere():
    """Hemisphere 5 µm, D_Red = D_Ox/5: the reversible couple, the exact node-0 Nernst row
    (earlier BV at k₀,rev = 20 m/s), and BV at 10³ cm/s give the same peaks to 5e-5
    (measured 8.8e-7 cathodic, 3.4e-6 anodic; BV at 100 cm/s is 3.5e-5 anodic, a 1.4×
    margin, hence 10³)."""
    el = _sphere(5.0, "hemisphere")
    base = dict(D_ox_cm2_s=1e-5, D_red_cm2_s=2e-6)
    wave = Waveform()
    rev = _run(Chemistry(**base), el, wave)
    bv = _run(Chemistry(kinetics="butler_volmer", k0_cm_s=1e3, **base), el, wave)
    assert rev.metadata["nernst_rows"] and "nernst_rows" not in bv.metadata
    assert rev.current.max() == pytest.approx(bv.current.max(), rel=DEFAULT_TOL, abs=0)
    assert rev.current.min() == pytest.approx(bv.current.min(), rel=DEFAULT_TOL, abs=0)


@pytest.mark.parametrize("r_um", [1.0, 0.3, 0.1])
def test_b8_small_spheres_from_the_first_output(r_um):
    """r₀ 0.1–1 µm, eq. 4.71 from the first output (1 ms), ≤ 5e-5: the first step
    resolves min(r₀, √(Dt₁))/50 and the domain reaches r₀ + 6√(Dt). Measured 1.60e-5,
    1.62e-5, 1.63e-5 (267, 327, 383 nodes)."""
    err, res = _ca_error("sphere", r_um, t_min=1e-3)
    assert err <= DEFAULT_TOL
    assert res.x[-1] >= 6 * math.sqrt(D * 1.0)


def test_b10_blocks_are_geometry_blind():
    """A layer (two-couple chain) over a spectator solution at r₀ = 1 m equals the
    planar run per unit area to 1e-10: blocks see fluxes per unit electrode area at x = 0
    and the core multiplies by A₀. The spectator X ⇌ Y sits at equilibrium (net rate 0,
    uniform), so the metric never enters; its slow step (√(D/k) = 0.1 m) gives the planar
    run a physical length too, so both meshes are the same (r₀/50 alone would change γ
    and the node count, and Radau's RMS error norm with it: 3.5e-6 apart). Measured 3e-16."""
    sol = MechanismSpec(
        "spectator",
        (SpeciesSpec("X", 1e-5, 1.0), SpeciesSpec("Y", 1e-5, 1.0)),
        (),
        (ChemicalStep("reversible", ("X",), ("Y",), 1e-7, 1e-7),),
    )
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=20.0),
                                SurfaceCouple(E0=0.35, ks_s=20.0, n=2)),
                       Gamma_mol_cm2=1e-10)  # fmt: skip
    model = MixedModel(sol, lay)
    wave = Waveform("CV", 0.7, -0.3, 0.1)
    out = {}
    for name, el in (("planar", Electrode(area_mm2=1.0)), ("sphere", _sphere(1e6))):
        res = solution.simulate(sol, el, wave, boundary=LawLayerBlock(model, el.area_m2, wave))
        out[name] = res.current / el.area_m2
        assert len(res.x) == len(out.setdefault("x", res.x))
    scale = np.max(np.abs(out["planar"]))
    print(f"B10: {np.max(np.abs(out['sphere'] - out['planar'])) / scale:.2e}")
    assert np.max(np.abs(out["sphere"] - out["planar"])) <= 1e-10 * scale


@pytest.mark.parametrize("geometry", ["sphere", "cylinder"])
def test_radial_charge_balance(geometry):
    """Charge passed Q/F (q_F) = A₀·Σ vol·(c* − c_Ox) over the mesh with the radial
    node_volumes, plus what entered through the held far node (A₀·∫D·gf_last·Δc dt):
    the radial volumes are the scheme's conserved measure. ≤ 1e-6 relative, measured
    2.2e-9 (sphere), 2.8e-10 (cylinder); without the far-node term the balance is off by
    6.0e-5 / 2.2e-5 (the domain r₀ + 6√(Dt) truncates a radial profile ∝ r₀/r)."""
    el = _sphere(1.0, geometry)
    res = _run(EQUAL, el, STEP, charge=True)
    vol, gf = solution._metric(res.x, "box1Y", geometry, 1e-6)
    ox = res.profiles["Ox"]
    lost = el.area_m2 * (C_BULK - ox[:, :-1]) @ vol[:-1]
    far = D * gf[-1] * (ox[:, -1] - ox[:, -2])
    gained = el.area_m2 * np.concatenate(
        [[0.0], np.cumsum(np.diff(res.time) * (far[1:] + far[:-1]) / 2)]
    )
    q = -res.charge_at(res.time)[0] / F  # cathodic charge, mol e⁻ = mol Ox reduced
    err = np.abs(q[1:] - (lost[1:] + gained[1:])) / q[-1]
    print(f"{geometry}: charge balance {err.max():.2e}")
    assert err.max() <= 1e-6


@pytest.mark.parametrize("geometry, r_um", [("sphere", 1.0), ("cylinder", 10.0)])
def test_radial_refinement_against_a_refined_reference(geometry, r_um):
    """The refinement check: refine-1 error against refine 4, inside the closed-form checks'
    5e-5; the ratio (refine 1 vs refine 2 errors) ≥ 3.5 only where the refine-1
    error exceeds 1e-5, else recorded; |Δ|/3 and the Richardson |Δ|·r/(r − 1) printed
    beside the true error, not asserted. Measured: sphere 1 µm 1.5e-5, ratio 4.95 (|Δ|/3
    4.0e-6, Richardson 1.5e-5); cylinder 10 µm 5.0e-6, ratio 4.97 recorded."""
    runs = {k: _run(EQUAL, _sphere(r_um, geometry), STEP, k) for k in (1.0, 2.0, 4.0)}
    keep = runs[1.0].time >= 0.01 - 1e-12
    i = {k: -r.current[keep] for k, r in runs.items()}
    ref = i[4.0]
    e1 = float(np.max(np.abs(i[1.0] - ref) / ref))
    e2 = float(np.max(np.abs(i[2.0] - ref) / ref))
    delta = float(np.max(np.abs(i[1.0] - i[2.0]) / ref))
    ratio = e1 / e2 if e2 > 0 else math.inf
    print(f"{geometry} {r_um} µm: refine-1 {e1:.2e}, refine-2 {e2:.2e}, ratio {ratio:.2f}, "
          f"|Δ|/3 {delta / 3:.2e}, Richardson {delta * ratio / (ratio - 1):.2e}")  # fmt: skip
    assert e1 <= DEFAULT_TOL
    if e1 > 1e-5:
        assert ratio >= 3.5
