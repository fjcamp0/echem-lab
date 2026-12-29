"""echem-lab 2.0: box1Y weights and the first-step rule of the native core.

Validation logic. solution._metric replaces the box weights of 1.x ("box1": arithmetic
faces, exact volumes) with Rudolph's box1Y (faces and volumes on the equally spaced grid
the geometric mesh is the image of: Rudolph 2004 eq. 22, eqs. 45–46 with P = 0, read on the
rendered PDF), and after a potential step the first mesh step also resolves √(D·t₁) of the
first output time. Here, against closed forms and the scheme's own refinement:

a. the metric itself: box1 is 1.x's arrays, box1Y tends to box1 as γ → 1, the volumes
   integrate Φ' exactly enough, the first-step rule fires on steps only;
b. closed forms: Cottrell and its concentration profile; the reversible CV (ψ_p, ΔE_p and
   E_mid with unequal D, each against the exact value at the run's own E_λ from the
   semi-integration helper `_reversible_cv`); the oxidative-start mirror; the irreversible
   LSV; the quasi-reversible CA; the EC′ step (A1…A7 and C4 in the test names);
c. convergence: refine-1 error against a refined reference, the refinement ratio only above
   a 1e-5 floor, the a-posteriori estimates recorded beside the true error, not asserted.

Tolerances are relative to i_p unless stated. Measured values (Normal preset = rtol 1e-8,
mesh_refine 1) are in each docstring.
"""

import math

import numpy as np
import pytest
from _reversible_cv import F_RT, reversible_cv
from scipy.special import erf, erfcx

from echemlab import engine, lumping, solution
from echemlab.params import Chemistry, Electrode, Numerics, Waveform

EL = Electrode(area_mm2=1.0)
AREA = 1e-6  # m²
F = solution.FARADAY
NORMAL = Numerics(engine="native")
STEP = Waveform("CA", E_step=-0.5, duration_s=1.0)
T_STEP = np.linspace(0.0, 1.0, 1001)  # first output after the step at 1 ms
CV = Waveform("CV", 0.5, -0.6, 0.1)  # E_1/2 − E_λ = 600 mV for E⁰ = 0, equal D
DEFAULT_TOL = 5e-5  # default accuracy of the core on closed forms, after weights


def _spec(chem: Chemistry):
    """The resolved, lumped MechanismSpec engine.run would give the native core."""
    return lumping.reduce(engine.resolve(chem, None)).spec


def _run(chem, wave, refine=1.0, rtol=1e-8, t=None, scheme="box1Y"):
    """One native run, sampled current (closed forms are sampled)."""
    num = Numerics(engine="native", mesh_refine=refine, rtol=rtol)
    return solution.simulate(_spec(chem), EL, wave, t, numerics=num, _metric_scheme=scheme)


def _peak(E, i, sign):
    """(E_p, i_p) of the extremum of sign·i, by a parabola through the top three points."""
    k = int(np.argmax(sign * i))
    a, b, c = sign * i[k - 1 : k + 2]
    d = 0.5 * (a - c) / (a - 2 * b + c)
    return E[k] + d * (E[k + 1] - E[k - 1]) / 2, sign * (b - 0.25 * (a - c) * d)


def _cv_peaks(res, t_vertex):
    """Cathodic and anodic (E_p, i_p) of a one-cycle CV run."""
    fwd = res.time <= t_vertex
    return _peak(res.potential[fwd], res.current[fwd], -1), _peak(
        res.potential[~fwd], res.current[~fwd], +1
    )


def _chi(chem, i_p, v=0.1):
    """Dimensionless peak current i_p / (nFAc*√(D_O·Fv/RT))."""
    D = chem.D_ox_cm2_s * 1e-4
    return abs(i_p) / (F * AREA * chem.c_ox_mM * math.sqrt(D * F_RT * v))


def _cottrell(chem, t):
    """|i| (A) of Cottrell, nFAc√(D/(πt)) (Compton 2014 eq. 4.12)."""
    D = chem.D_ox_cm2_s * 1e-4
    return F * AREA * chem.c_ox_mM * np.sqrt(D / (np.pi * t))


def _catalytic(chem, k, t):
    """|i| (A) of the EC′ step, nFAc√(Dk)[erf√(kt) + e^(−kt)/√(πkt)] (Delahay–Stiehl;
    Bieniasz 2000 Table 1 example 2, read on the rendered PDF)."""
    D = chem.D_ox_cm2_s * 1e-4
    kt = k * t
    return (
        F
        * AREA
        * chem.c_ox_mM
        * math.sqrt(D * k)
        * (erf(np.sqrt(kt)) + np.exp(-kt) / np.sqrt(np.pi * kt))
    )


# ------------------------------------------------------------- the reference helper
# Nicholson & Shain 1964 Table II (p. 710, read on the rendered PDF): (E_1/2 − E_λ)n, mV
# → (E_pa − E_1/2)n, mV.
NS_TABLE_II = {65: 34.4, 70: 33.7, 75: 33.3, 80: 32.9, 100: 32.0, 150: 30.7, 200: 29.8, 300: 29.3}


def test_reversible_helper_against_nicholson_shain():
    """The semi-integration helper: χ_p = 0.4463 and E_pc − E_1/2 = −28.5 mV (N–S Table I,
    Randles–Ševčík), independent of E_λ; the anodic peak of Table II within 0.45 mV,
    always below it (measured −0.06 to −0.41 mV, largest at 100–150 mV: the table's
    baseline convention for the anodic peak), so the table checks the helper, and the
    helper, not the table, is the reference of the ΔE_p and E_mid checks."""
    for lam, epa in NS_TABLE_II.items():
        r = reversible_cv(lam)
        assert r["chi_c"] == pytest.approx(0.4463, abs=5e-5)
        assert r["Epc_mV"] == pytest.approx(-28.5, abs=0.05)
        assert -0.45 <= r["Epa_mV"] - epa <= 0.0
    # ΔE_p falls toward 2.218 RT/F = 57.0 mV algebraically, not exponentially
    far = [reversible_cv(lam)["dEp_mV"] for lam in (600.0, 1000.0)]
    assert 57.0 < far[1] < far[0] < 57.3


# ------------------------------------------------------------------ a. the metric itself
def test_box1_switch_is_the_1x_discretisation():
    """box1: volumes h₀/2, (h_{j-1} + h_j)/2, h_N/2 and face factors 1/h, as 1.x."""
    x = solution._mesh(_spec(Chemistry()), EL, 1.0, NORMAL)
    h = np.diff(x)
    vol, gf = solution._metric(x, "box1")
    assert np.array_equal(vol, np.concatenate([[h[0] / 2], (h[:-1] + h[1:]) / 2, [h[-1] / 2]]))
    assert np.array_equal(gf, 1 / h)
    with pytest.raises(ValueError, match="metric"):
        solution._metric(x, "box2")
    # box1Y refuses a mesh that is not geometric with γ > 1 (it would mis-weight it)
    # (a uniform grid is the γ = 1 limit and is accepted: test_box1y_uniform_grid_limit)
    for bad in (x[::-1].max() - x[::-1], np.concatenate([x[:10], x[10:] * 1.01])):
        with pytest.raises(ValueError, match="geometric"):
            solution._metric(bad, "box1Y")


def test_box1y_uniform_grid_limit():
    """γ = 1 is box1Y's limit, gf = 1/h, interior volumes h, end volumes h/2 (box1's
    arrays), not a refusal; a γ within 1e-7 of 1 lands next to it."""
    x = np.linspace(0.0, 1.0, 5)
    vol, gf = solution._metric(x, "box1Y")
    assert np.allclose(gf, 4.0, rtol=1e-12) and np.allclose(vol, [0.125, 0.25, 0.25, 0.25, 0.125])
    g = 1 + 1e-7
    xg = 0.25 * (g ** np.arange(5) - 1) / (g - 1)
    vg, gg = solution._metric(xg, "box1Y")
    assert np.allclose(vg, vol, rtol=1e-6) and np.allclose(gg, gf, rtol=1e-6)


def test_box1y_boundary_flux_of_a_linear_profile():
    """Manufactured: on c = x (unit gradient) box1Y reads the boundary
    flux D·gf₀·(c₁ − c₀) as (γ − 1)/(√γ·ln γ) = sinh(ΔY/2)/(ΔY/2), whatever h₀: an
    O((ln γ)²/24) term the first step does not control (9.9e-5 at γ = 1.05, 1.7e-5 at the
    Normal 1.02, 1e-6 at 1.005; box1 reads it exactly). Accuracy needs ln γ small too,
    which mesh_refine gives (γ = 1 + (γ₀ − 1)/refine)."""
    for gamma in (1.05, 1.02, 1.005):
        dy = math.log(gamma)
        exact = (gamma - 1) / (math.sqrt(gamma) * dy)
        for h0 in (1e-9, 1e-7):
            x = h0 * (gamma ** np.arange(60) - 1) / (gamma - 1)
            _, gf = solution._metric(x, "box1Y")
            read = gf[0] * (x[1] - x[0])
            assert read == pytest.approx(exact, rel=1e-10)
            assert read - 1 == pytest.approx(dy**2 / 24, rel=0.01)
        assert solution._metric(x, "box1")[1][0] * (x[1] - x[0]) == pytest.approx(1.0)


def test_box1y_tends_to_box1_and_integrates_its_metric():
    """box1Y's arrays differ from box1's by O(ΔY²) (both are consistent box schemes on
    the same nodes; ΔY = ln γ), and its volumes sum to the trapezoid of Φ' over Y, which
    is x_N to O(ΔY²)."""
    for gamma in (1.05, 1.01, 1.002):
        h0 = 1e-8
        x = h0 * (gamma ** np.arange(400) - 1) / (gamma - 1)
        v1, g1 = solution._metric(x, "box1")
        vy, gy = solution._metric(x, "box1Y")
        dy2 = math.log(gamma) ** 2
        assert np.max(np.abs(vy[1:-1] / v1[1:-1] - 1)) <= dy2
        assert np.max(np.abs(gy / g1 - 1)) <= dy2
        assert abs(vy.sum() / x[-1] - 1) <= dy2
        assert np.array_equal(solution.node_volumes(x), vy)


def test_first_step_rule_after_steps_and_on_sweeps():
    """√(D t₁) caps the first step after CA's step (t₁ the first output time); on a sweep
    t₁ = τ/2.3², τ = RT/(nF|v|); with the cap the mesh's first step is
    √(D_min t₁)/(50·refine)."""
    segs = solution._programme(STEP)
    assert solution.step_first_time(STEP, segs, T_STEP) == pytest.approx(1e-3)
    tau = 1 / (solution.F_RT * 0.1)
    cv_segs = solution._programme(CV)
    t_out = np.linspace(0, 11, 50)
    assert solution.step_first_time(CV, cv_segs, t_out) == pytest.approx(tau / 2.3**2)
    assert solution.step_first_time(CV, cv_segs, t_out, n_max=2) == pytest.approx(tau / 2 / 2.3**2)
    # a jump between legs counts (checked here on raw legs), and the shorter of the two
    # times wins
    legs = [(0.0, 1.0, 0.5, -1e-3), (1.0, 2.0, 0.0, 0.0)]
    assert solution.step_first_time(CV, legs, np.array([0.0, 0.5, 1.25, 2.0])) == 0.25
    # an output a few ulps past the jump is the jump itself (as the current's `hair` rule
    # reads it), not a 2e-16 s interval to resolve
    legs0 = [(0.0, 1.0, 0.5, 0.0), (1.0, 2.0, 0.0, 0.0)]
    hair = np.array([0.0, 0.5, 1.0 + np.spacing(1.0), 1.0 + 8 * np.spacing(1.0), 1.25, 2.0])
    assert solution.step_first_time(CV, legs0, hair) == pytest.approx(0.25)
    legs = [(0.0, 1.0, 0.5, -0.1), (1.0, 2.0, 0.0, 0.0)]
    t1 = solution.step_first_time(CV, legs, np.array([0.0, 0.5, 1.25, 2.0]))
    assert t1 == pytest.approx(tau / 2.3**2)
    spec = _spec(Chemistry())
    for refine in (1.0, 2.0):
        x = solution._mesh(spec, EL, 1.0, Numerics(mesh_refine=refine), 1e-3)
        D = 7e-10
        assert x[1] == pytest.approx(math.sqrt(D * 1e-3) / (50 * refine), rel=1e-12)


# ---------------------------------------------------------------- b. closed forms
def test_a1_cottrell_at_the_default():
    """Cottrell: i against −Cottrell (a reduction, anodic positive) at every output after the
    step, ≤ 5e-5 (measured 2.4e-5 at 1 ms, 2.4e-6 on [0.01, 1] s; 1.x's box1 1.5e-4, which
    the switch still gives). Signed."""
    chem = Chemistry()
    ref = -_cottrell(chem, T_STEP[1:])
    new = _run(chem, STEP, t=T_STEP)
    assert np.max(np.abs(new.current[1:] - ref) / np.abs(ref)) <= DEFAULT_TOL
    old = _run(chem, STEP, t=T_STEP, scheme="box1")
    assert np.max(np.abs(old.current[1:] - ref) / np.abs(ref)) > 1e-4  # the weights matter


def test_a1_oxidative_cottrell_step_is_positive():
    """The oxidative mirror of the Cottrell check: Red only in the bulk, step to +0.5 V:
    i = +nFAc√(D_R/(πt)) (anodic positive), ≤ 5e-5, signed."""
    chem = Chemistry(c_ox_mM=0.0, c_red_mM=1.0, D_red_cm2_s=5e-6)
    D = chem.D_red_cm2_s * 1e-4
    ref = F * AREA * chem.c_red_mM * np.sqrt(D / (np.pi * T_STEP[1:]))
    res = _run(chem, Waveform("CA", E_step=0.5, duration_s=1.0), t=T_STEP)
    assert np.max(np.abs(res.current[1:] - ref) / ref) <= DEFAULT_TOL


def test_a2_cottrell_profile():
    """The Cottrell profile: c_O(x, t) = c*·erf(x/2√(Dt)) at t = 0.1 and 1 s, ≤ 1e-3 of c* (measured
    5.9e-5)."""
    chem = Chemistry()
    res = _run(chem, STEP, t=T_STEP)
    D = chem.D_ox_cm2_s * 1e-4
    for tq in (0.1, 1.0):
        k = int(np.argmin(np.abs(T_STEP - tq)))
        exact = chem.c_ox_mM * erf(res.x / (2 * math.sqrt(D * T_STEP[k])))
        assert np.max(np.abs(res.profiles["Ox"][k] - exact)) <= 1e-3 * chem.c_ox_mM


def test_a3_a4_reversible_cv_against_the_exact_curve():
    """The reversible-CV peak: χ_p against the semi-integration value at this E_λ (0.446295;
    Randles–Ševčík 0.4463), ≤ DEFAULT_TOL (measured 2.8e-5 with the sweep's first-step cap,
    6.2e-5 without; box1 2.0e-4). ΔE_p against the exact ΔE_p(E_λ = E_1/2 − 600 mV) =
    57.219 mV, not the large-E_λ 57.0, ≤ 0.3 mV (measured +0.009 mV)."""
    chem = Chemistry()
    ref = reversible_cv(600.0)
    (epc, ipc), (epa, _) = _cv_peaks(_run(chem, CV), 11.0)
    assert abs(_chi(chem, ipc) / ref["chi_c"] - 1) <= DEFAULT_TOL
    assert abs(1e3 * (epa - epc) - ref["dEp_mV"]) <= 0.3


def test_a3_at_strict_meets_the_default_target():
    """The reversible-CV peak at the strict preset (rtol 1e-10, mesh_refine 4): ≤ 5e-5
    (measured 1.1e-5)."""
    chem = Chemistry()
    (_, ipc), _ = _cv_peaks(_run(chem, CV, refine=4.0, rtol=1e-10), 11.0)
    assert abs(_chi(chem, ipc) / reversible_cv(600.0)["chi_c"] - 1) <= DEFAULT_TOL


def test_a5_unequal_d_midpoint_against_the_exact_curve():
    """E_mid at unequal D: D_R/D_O = 0.5376 (Kätelhön Fig. 1): E_1/2 − E⁰ =
    (RT/2F)·ln(D_R/D_O) = −7.97 mV; E_mid and ΔE_p against the helper at the run's E_λ
    (E_1/2 − 592.03 mV), ≤ 0.2 and 0.3 mV (E_mid − E_1/2 = +0.12 mV there, so the large-E_λ
    E_1/2 would leave 0.08 mV). The paper's eq. 11 (p. 2595) prints the opposite sign; its
    Fig. 1 draws the line at −8 mV, as here (Kätelhön and Compton, Analyst 2015)."""
    chem = Chemistry(D_red_cm2_s=0.5376 * 7e-6)
    half = 1e3 * math.log(0.5376) / (2 * F_RT)
    ref = reversible_cv(600.0 + half, 0.5376)
    assert ref["Ehalf_mV"] == pytest.approx(-7.97, abs=0.01)
    (epc, _), (epa, _) = _cv_peaks(_run(chem, CV), 11.0)
    assert abs(1e3 * (epa + epc) / 2 - ref["Emid_mV"]) <= 0.2
    assert abs(1e3 * (epa - epc) - ref["dEp_mV"]) <= 0.3


def test_oxidative_start_mirrors_the_reductive_run():
    """The reversible CV started with Red in the bulk and scanned positive mirrors the
    reductive run: |i_p| equal and E_p mirrored about E_1/2 = E⁰, to the reversible-CV
    tolerances (5e-5 of i_p, 0.3 mV; measured exact to round-off: 1e-14, 1e-10 mV)."""
    red = _run(Chemistry(), CV)
    ox = _run(Chemistry(c_ox_mM=0.0, c_red_mM=1.0), Waveform("CV", -0.5, 0.6, 0.1))
    (epc, ipc), (epa, ipa) = _cv_peaks(red, 11.0)
    fwd = ox.time <= 11.0  # its forward peak is anodic, the return one cathodic
    epo, ipo = _peak(ox.potential[fwd], ox.current[fwd], +1)
    epo_r, ipo_r = _peak(ox.potential[~fwd], ox.current[~fwd], -1)
    assert abs(abs(ipo) / abs(ipc) - 1) <= DEFAULT_TOL
    assert abs(abs(ipo_r) / abs(ipa) - 1) <= DEFAULT_TOL
    assert abs(1e3 * (epo + epc)) <= 0.3 and abs(1e3 * (epo_r + epa)) <= 0.3


def test_a6_irreversible_lsv_peak():
    """The irreversible LSV: α = 0.5, k⁰ = 1e-5 cm/s: i_p/(nFAc√(αD·Fv/RT)) = 0.4958 (N–S
    Table III, read on the rendered PDF) to 0.5 % (measured −9.5e-5) and E_p − E_p/2 =
    −1.857 RT/(αF) to 0.5 mV (measured +0.013 mV)."""
    chem = Chemistry(kinetics="butler_volmer", k0_cm_s=1e-5, alpha=0.5)
    res = _run(chem, Waveform("LSV", 0.3, -0.9, 0.1))
    ep, ip = _peak(res.potential, res.current, -1)
    assert abs(_chi(chem, ip) / math.sqrt(0.5) / 0.4958 - 1) <= 5e-3
    i = -res.current
    j = np.flatnonzero(i[: int(np.argmax(i))] < -ip / 2)[-1]
    e_half = res.potential[j] + (-ip / 2 - i[j]) * (res.potential[j + 1] - res.potential[j]) / (
        i[j + 1] - i[j]
    )
    assert abs(1e3 * (ep - e_half) + 1e3 * 1.857 / (0.5 * F_RT)) <= 0.5


@pytest.mark.parametrize("k0", [1e-3, 1e-2])
def test_a7_quasi_reversible_step(k0):
    """The quasi-reversible step: CA to E⁰ − 50 mV, equal D: |i| =
    nFA·k_f·c*·exp(H²t)·erfc(H√t), H = (k_f + k_b)/√D (Compton 2014 eqs. 4.36–4.37 on the
    rendered PDF, exp(χ/2)² read as exp(χ²/4)), ≤ 2e-4 (measured 3.6e-6, 2.5e-5)."""
    chem = Chemistry(kinetics="butler_volmer", k0_cm_s=k0, alpha=0.5)
    e_step = -0.05
    D, k = chem.D_ox_cm2_s * 1e-4, k0 * 1e-2
    kf, kb = k * math.exp(-0.5 * F_RT * e_step), k * math.exp(0.5 * F_RT * e_step)
    ref = F * AREA * kf * chem.c_ox_mM * erfcx((kf + kb) / math.sqrt(D) * np.sqrt(T_STEP[1:]))
    res = _run(chem, Waveform("CA", E_step=e_step, duration_s=1.0), t=T_STEP)
    assert np.max(np.abs(res.current[1:] + ref) / ref) <= 2e-4  # reduction: i = −ref


@pytest.mark.parametrize("k", [1e2, 1e4, 1e6])
def test_c4_catalytic_step(k):
    """The EC′ step against Delahay–Stiehl at every output after the step, ≤ 5e-5
    (measured 2.3e-5, 1.6e-7, 1.6e-6: the last is the 'reversible' k⁰ = 1 m/s floor,
    √(Dk)/k_f; box1 1.2e-4 at every k)."""
    chem = Chemistry(mechanism="EC'", k_chem_s=k)
    res = _run(chem, STEP, t=T_STEP)
    ref = _catalytic(chem, k, T_STEP[1:])
    assert np.max(np.abs(res.current[1:] + ref) / ref) <= DEFAULT_TOL  # reduction: i = −ref


# -------------------------------------------------------------- c. convergence
def _i1_case(name):
    """(refine → quantity array) runner and the scale of the error for a convergence case."""
    chem = Chemistry()
    if name == "A1":
        return (lambda r: np.abs(_run(chem, STEP, refine=r, t=T_STEP).current[1:])), (
            lambda q: np.abs(q)
        )
    if name == "C4":
        c4 = Chemistry(mechanism="EC'", k_chem_s=1e2)
        return (lambda r: np.abs(_run(c4, STEP, refine=r, t=T_STEP).current[1:])), (
            lambda q: np.abs(q)
        )
    return (lambda r: np.array([_cv_peaks(_run(chem, CV, refine=r), 11.0)[0][1]])), (
        lambda q: np.abs(q)
    )


@pytest.mark.slow
@pytest.mark.parametrize(
    "name, tol, measured",
    [("A1", DEFAULT_TOL, (2.4e-5, 3.9)), ("C4", DEFAULT_TOL, (2.3e-5, 3.9)),
     ("A3", DEFAULT_TOL, (2.2e-5, 3.85))],
)  # fmt: skip
def test_i1_refine_one_error_against_a_richardson_reference(name, tol, measured):
    """Refine-1 convergence (Cottrell, the EC′ step, the reversible-CV peak): refine-1
    error against Richardson from refine 4 and 8, within each case's own tolerance; ratio
    err(1)/err(2) ≥ 3.5 only where err(1) > 1e-5 of the scale (every case here, `measured`
    = (err(1), ratio)). |Δ|/3 and |Δ|·r/(r − 1) (r the observed ratio) are recorded beside
    the true error, not asserted (|Δ|/3 is the refine-2 run's error, ~4× below refine 1's:
    Cottrell 5.9e-6 vs 2.4e-5; |Δ| itself 1.3× below; the Richardson form matches it to 2
    digits)."""
    run, scale = _i1_case(name)
    q = {r: run(r) for r in (1.0, 2.0, 4.0, 8.0)}
    ref = (4 * q[8.0] - q[4.0]) / 3
    s = scale(ref)
    err = {r: float(np.max(np.abs(q[r] - ref) / s)) for r in (1.0, 2.0)}
    assert err[1.0] <= tol
    ratio = err[1.0] / err[2.0]
    if err[1.0] > 1e-5:
        assert ratio >= 3.5
    delta = float(np.max(np.abs(q[1.0] - q[2.0]) / s))
    print(f"I1 {name}: err1 {err[1.0]:.3g}, ratio {ratio:.3g}, |Δ|/3 {delta / 3:.3g}, "
          f"Richardson |Δ|r/(r−1) {delta * ratio / (ratio - 1):.3g}")  # fmt: skip


@pytest.mark.slow
def test_c10_thin_reaction_layer_absolute_bound():
    """The thin reaction layer, EC CV at k = 1e6 s⁻¹ (layer 32 nm): refine-1 error against
    refine 8, ≤ 5e-6 of i_p (an absolute bound, no ratio gate, since the errors sit at the
    rtol floor; measured 1.1e-6, refine 2 2.6e-6, refine 4 1.3e-7: not monotone). ~20 s."""
    chem = Chemistry(mechanism="EC", k_chem_s=1e6)
    wave = Waveform("CV", 0.5, -0.5, 0.1)
    t = solution._output_times(wave, solution._programme(wave), None)
    coarse = _run(chem, wave, t=t).current
    fine = _run(chem, wave, refine=8.0, t=t).current
    assert np.max(np.abs(coarse - fine)) <= 5e-6 * np.max(np.abs(fine))


@pytest.mark.slow
def test_i6_rtol_sweep_on_a3_is_recorded():
    """rtol sweep on the reversible-CV peak: χ_p error at rtol 1e-6…1e-10, a recorded table,
    not a monotonicity assert (step control does not promise it). Asserted: every rtol ≤
    1e-8 within the peak's default bound (measured 2.8e-5 at each with the sweep cap, 6.2e-5
    before it: the mesh floor), 1e-6 within 1e-3."""
    chem = Chemistry()
    ref = reversible_cv(600.0)["chi_c"]
    table = {}
    for rtol in (1e-6, 1e-7, 1e-8, 1e-9, 1e-10):
        (_, ipc), _ = _cv_peaks(_run(chem, CV, rtol=rtol), 11.0)
        table[rtol] = abs(_chi(chem, ipc) / ref - 1)
    print("I6 A3:", {f"{k:g}": f"{v:.3g}" for k, v in table.items()})
    assert all(v <= DEFAULT_TOL for k, v in table.items() if k <= 1e-8)
    assert table[1e-6] <= 1e-3


# --- resolution at the default ----------------------------------------------------------


@pytest.mark.slow
def test_strongly_unequal_d_cv_is_resolved_at_the_default():
    """Nernstian CV ±0.3 V at 0.1 V/s, D_R/D_O = 1e-3 (D_R = 1e-8 cm²/s): the default
    (box1Y, Normal) within 5e-5 of i_p of a refine-4, rtol-1e-9 run (measured 1.8e-5,
    184 nodes; refine 4 is 9.6e-7 from refine 8). The sweep first-step cap on D_min does
    this: before it the default was 6.8e-3 from even its own refine 8 (100 nodes),
    and 1.x's box1 8.9e-3 from the converged reference (1.9 at D_R = 1e-11). ~8 s."""
    chem = Chemistry(D_ox_cm2_s=1e-5, D_red_cm2_s=1e-8, kinetics="nernst")
    wave = Waveform("CV", 0.3, -0.3, 0.1)
    fine = _run(chem, wave, refine=4.0, rtol=1e-9).current
    default = solution.simulate(_spec(chem), EL, wave, None, numerics=NORMAL).current
    assert np.max(np.abs(default - fine)) <= DEFAULT_TOL * np.max(np.abs(fine))


@pytest.mark.slow
def test_default_weights_behind_ru_with_cdl_self_converge():
    """The default metric behind R_u with C_dl > 0 (engine path, BV, k⁰ = 0.01 cm/s,
    D = 1e-5 cm²/s, R_u = 2000 Ω, C_dl = 1 µF, 7.07 mm², ±0.4 V at 1 V/s): Strict (rtol
    1e-10, refine 2) within 2e-5 of i_p of refine 8 (measured 3.9e-6; an earlier
    probe 3.9e-6 against a native reference; on box1, 1.x's weights, 4.9e-5, so it fails there).
    The slow MOL ohmic test runs on box1; this is the box1Y check. ~15 s."""
    chem = Chemistry(kinetics="butler_volmer", k0_cm_s=0.01, Ru_ohm=2000.0,
                     D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5)  # fmt: skip
    wave = Waveform("CV", 0.4, -0.4, 1.0)
    times = np.linspace(0.0, 1.6, 801)
    el = Electrode(area_mm2=7.07)

    def run(refine):
        num = Numerics(engine="native", rtol=1e-10, mesh_refine=refine)
        return engine.run(chem, el, wave, t_eval=times, Cdl_F=1e-6, average=False,
                          numerics=num).current  # fmt: skip

    fine = run(8.0)
    assert np.max(np.abs(run(2.0) - fine)) <= 2e-5 * np.max(np.abs(fine))
