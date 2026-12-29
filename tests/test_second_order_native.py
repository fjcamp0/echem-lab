"""
test_second_order_native.py — second-order homogeneous chemistry on the native core.

The cases below (the test names carry the labels d1–d6, d10–d12, j6 and i2) cover the
closed forms listed next, the k convention (j6), the analytic Jacobian of the second-order
entries (i2), both integrators, and the second-order equilibria held as algebraic rows.
Fronts (d7–d9) are in test_second_order_fronts.py.

k convention: IUPAC rate of reaction, v = k·Π c^ν (so 2 B → B₂ gives d[B]/dt = −2k[B]²).
The papers below define a dimerisation k by the loss of the radical: k_loss = 2k.

Closed forms (read on the page renders):
- D1, D2: Andrieux, Nadjo & Savéant, J. Electroanal. Chem. 26 (1970) 147–186, pp. 160–161
  (misprint corrected), quoted by Bieniasz 1994 eqs. 69–70: pure-kinetic DIM 1,
  E_p − E⁰ = (RT/F)[⅓ ln(2λ/3) − 0.902], ψ_p = 0.527, λ = (RT/F)k_loss c⁰/v; slopes
  +19.7 mV per decade of c⁰, −19.7 per decade of v.
- D3: Olmstead, Hamilton & Nicholson, Anal. Chem. 41 (1969) 260–267, Table II (√πχ_p vs
  ψ = k₂C*/a, plane column) and Table III (i_a/i_c vs ω at aτ = 4); k₂ = k_loss.
- D4: DISP1 against ECE, a derived limit:
  E_p(DISP1) − E_p(ECE) = −(RT/2F) ln 2 = −8.90 mV for a reduction, ψ_p → 0.992; ECE's own
  limit E_p − E⁰ = (RT/F)[−0.780 + ½ ln(k₁RT/Fv)] (Nicholson–Shain EC pure kinetic with two
  electrons). Nadjo & Savéant, J. Electroanal. Chem. 48 (1973) 113–145, p. 135 print the DISP1
  limit, ξ_p → 0.783 − ½ ln(λ/2) and 0.992: the same shift, 0.003 RT/F from −0.780.
- D6: Compton 2014 eq. 5.36 (p. 111) at r_e → ∞ (planar), θ → −∞, k′₋₁ = 0 and
  k′₁ = k₁c*_Y (p. 107): catalytic plateau F A c_A √(D k c_Y) in large excess of Y.
- D10: Savéant & Su, J. Electroanal. Chem. 171 (1984) 341–349, Table 1, KT zone: Ψ_p = 0.609γ,
  ξ_p = 0.409 − ½ ln(λ₁/γ), ξ_p − ξ_p/2 = 1.41.
- D12: Soft Potato 3.4.2 live (planar, 1e-4 of i_p, skipped without it) and the frozen
  radial curves (3e-4 of i_p plus their own stored error, printed).
"""

from __future__ import annotations

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from echemlab import engine, model_file, network, solution
from echemlab.mechanism import ChemicalStep, ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import Chemistry, Electrode, Numerics, Waveform
from echemlab.programme import staircase

sys.path.insert(0, str(Path(__file__).parent))
import test_softpotato_fixtures as fixtures  # noqa: E402

F = 96485.33212
F_RT = solution.F_RT  # 1/V at 298.15 K
RT_F = 1.0 / F_RT
D_CM2_S = 1e-5
ELECTRODE = Electrode()
V = 0.1  # V/s
DE = 5e-4  # V between output points (E_p from a parabola at 0.5 mV spacing)
NATIVE = Numerics(engine="native")


def _psi(i, v: float = V, c_mM: float = 1.0, n: int = 1) -> float:
    """|i|/(n F A c √(D n F v/RT)), the dimensionless peak current function."""
    area = ELECTRODE.area_mm2 * 1e-6
    return float(np.abs(i) / (n * F * area * c_mM * math.sqrt(D_CM2_S * 1e-4 * n * F_RT * v)))


def _peak(E: np.ndarray, i: np.ndarray) -> tuple[float, float, int]:
    """(E_p, i_p, index) from a parabola through the three samples around the maximum."""
    j = int(np.argmax(i[1:-1])) + 1
    y0, y1, y2 = i[j - 1], i[j], i[j + 1]
    d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return E[j] + d * (E[j + 1] - E[j]), y1 - 0.25 * (y0 - y2) * d, j


def _half(E: np.ndarray, i: np.ndarray, i_ref: float, j: int) -> float:
    """Potential before index j where the rising current crosses i_ref/2 (linear)."""
    k = np.nonzero(i[: j + 1] < i_ref / 2)[0][-1]
    return E[k] + (i_ref / 2 - i[k]) * (E[k + 1] - E[k]) / (i[k + 1] - i[k])


def _species(*bulk: tuple[str, float], d: float = D_CM2_S) -> tuple[SpeciesSpec, ...]:
    """Species with one D and the given bulk concentrations (mM)."""
    return tuple(SpeciesSpec(name, d, c) for name, c in bulk)


def _lsv(spec, e_start, e_end, v=V, integrator=None, numerics=NATIVE):
    """(E, cathodic current as positive, result) of one reduction scan, a point every DE;
    `integrator` None: the session's default (the conftest --integrator option)."""
    n = round(abs(e_start - e_end) / DE) + 1
    t = np.linspace(0.0, abs(e_start - e_end) / v, n)
    kw = {} if integrator is None else {"_integrator": integrator}
    sim = solution.simulate(spec, ELECTRODE, Waveform("LSV", e_start, e_end, v), t_eval=t,
                            numerics=numerics, **kw)  # fmt: skip
    return sim.potential, -sim.current, sim


def ec2(lam: float, c_mM: float = 1.0, v: float = V) -> MechanismSpec:
    """Ox + e ⇌ Red (Nernst), 2 Red → P at k = k_loss/2, λ = (RT/F)k_loss c⁰/v."""
    k_loss = lam * F_RT * v / (c_mM * 1e-3)  # M⁻¹ s⁻¹
    return MechanismSpec(
        "EC2", _species(("Ox", c_mM), ("Red", 0.0), ("P", 0.0)),
        (ElectronTransfer("Ox", "Red", 0.0),),
        (ChemicalStep("dimerization", ("Red",), ("P",), k_loss / 2),),
    )  # fmt: skip


def ec2_ep(lam: float) -> float:
    """Andrieux 1970 pp. 160–161 (misprint corrected): pure-kinetic E_p − E⁰, V."""
    return RT_F * (math.log(2 * lam / 3) / 3 - 0.902)


# ---------------------------------------------------------------- D1, D2, D11
@pytest.mark.parametrize("lam", [1e4, 1e6, 1e8])
def test_d1_ec2_pure_kinetic_peak_and_d11_no_negative_concentration(lam):
    """D1: E_p within 0.1 mV of Andrieux's closed form and ψ_p within 1e-3 of 0.527.
    D11: no concentration below −1e-8 mol m⁻³ (atol) at any output time."""
    E, i, sim = _lsv(ec2(lam), 0.5, -0.2)
    e_p, i_p, _ = _peak(E, i)
    c_min = min(float(np.min(p)) for p in sim.profiles.values())
    print(f"D1 λ {lam:.0e}: ΔE_p {1e3 * (e_p - ec2_ep(lam)):+.3f} mV, ψ_p {_psi(i_p):.5f}, "
          f"min c {c_min:.2e} mM, nodes {len(sim.x)}")  # fmt: skip
    assert e_p == pytest.approx(ec2_ep(lam), abs=1e-4)
    assert _psi(i_p) == pytest.approx(0.527, abs=1e-3)
    assert c_min >= -1e-8


def test_d2_ec2_slopes_in_scan_rate_and_concentration():
    """D2: dE_p/dlog v = −19.7 mV and dE_p/dlog c⁰ = +19.7 mV per decade, ±0.5 mV
    (Andrieux 1970 p. 161; (RT/3F) ln 10 = 19.72 mV), λ from 10⁴ to 10⁵."""
    k = ec2(1e4).chemistry[0].k  # one k, so λ moves with v and c⁰ only
    base = ec2(1e4)
    e_base = _peak(*_lsv(base, 0.5, -0.2)[:2])[0]
    slow = _peak(*_lsv(base, 0.5, -0.2, v=V / 10)[:2])[0]
    conc = replace(base, species=_species(("Ox", 10.0), ("Red", 0.0), ("P", 0.0)))
    assert conc.chemistry[0].k == k
    e_conc = _peak(*_lsv(conc, 0.5, -0.2)[:2])[0]
    slope = RT_F * math.log(10) / 3
    print(f"D2: per decade of v {1e3 * (e_base - slow):+.3f} mV, of c⁰ "
          f"{1e3 * (e_conc - e_base):+.3f} mV (closed form ∓{1e3 * slope:.3f})")  # fmt: skip
    assert e_base - slow == pytest.approx(-slope, abs=5e-4)
    assert e_conc - e_base == pytest.approx(slope, abs=5e-4)


# ---------------------------------------------------------------- D3, Olmstead 1969
# Table II (p. 263), plane column: ψ = k₂C*/a → √πχ_p (and (E⁰ − E_p)n in mV where printed)
OLMSTEAD_II = [(0.005, 0.447, 28.5), (0.100, 0.450, None), (1.000, 0.470, 23.4),
               (6.000, 0.499, 11.6), (24.00, 0.514, None)]  # fmt: skip
# Table III (p. 264), plane column, aτ = 4: ω = k₂C*τ → i_a/i_c
OLMSTEAD_III = [(0.10, 0.950), (0.40, 0.838), (1.30, 0.670), (6.00, 0.469)]


@pytest.mark.parametrize("psi, chi, e_mv", OLMSTEAD_II)
def test_d3_olmstead_table_ii_peak_current_function(psi, chi, e_mv):
    """D3: √πχ_p within 0.5 % of Table II (printed to 3 digits) and, where printed, the
    peak potential within 1 mV."""
    E, i, _ = _lsv(ec2(psi), 0.4, -0.3)  # ψ = k₂C*/a is λ with k₂ = k_loss
    e_p, i_p, _ = _peak(E, i)
    print(f"D3 ψ {psi}: √πχ_p {_psi(i_p):.4f} (table {chi}), E⁰ − E_p {-1e3 * e_p:.2f} mV "
          f"(table {e_mv})")  # fmt: skip
    assert _psi(i_p) == pytest.approx(chi, rel=5e-3)
    if e_mv is not None:
        assert -1e3 * e_p == pytest.approx(e_mv, abs=1.0)


@pytest.mark.parametrize("omega, ratio", OLMSTEAD_III)
def test_d3_olmstead_table_iii_reverse_peak_ratio(omega, ratio):
    """D3: i_a/i_c within 0.02 of Table III at aτ = 4 (E_λ = E⁰ − 4RT/F, τ the time from E⁰
    to E_λ), i_a measured from the extended cathodic wave as the paper does (p. 263)."""
    e_lambda = -4 * RT_F
    tau = -e_lambda / V
    k_loss = omega / (1e-3 * tau)  # ω = k₂C*τ, C* = 1 mM
    spec = replace(
        ec2(1.0), chemistry=(ChemicalStep("dimerization", ("Red",), ("P",), k_loss / 2),)
    )
    e_start = 0.3
    half = (e_start - e_lambda) / V
    t = np.linspace(0.0, 2 * half, 4001)
    cv = solution.simulate(spec, ELECTRODE, Waveform("CV", e_start, e_lambda, V), t_eval=t,
                           numerics=NATIVE)  # fmt: skip
    ext = solution.simulate(spec, ELECTRODE, Waveform("LSV", e_start, 2 * e_lambda - e_start, V),
                            t_eval=t, numerics=NATIVE)  # fmt: skip
    h = 2000  # t[h] is the switch
    _, i_c, _ = _peak(cv.potential[:h], -cv.current[:h])
    _, i_a, _ = _peak(cv.potential[h:], cv.current[h:] - ext.current[h:])
    print(f"D3 ω {omega}: i_a/i_c {i_a / i_c:.4f} (table {ratio})")
    assert i_a / i_c == pytest.approx(ratio, abs=0.02)


# ---------------------------------------------------------------- D4, D5: DISP1 and ECE
LAM1 = 1e4  # λ₁ = k₁RT/(Fv)
K1 = LAM1 * F_RT * V  # s⁻¹
KD = 1e7 / 1e-3  # M⁻¹ s⁻¹: k_d c⁰ = 10⁷ s⁻¹ at 1 mM


def disp1(tracked: bool = False) -> MechanismSpec:
    """A + e ⇌ B; B → C (k₁); B + C → A (+ D when `tracked`) in solution (v = k_d[B][C])."""
    names = [("A", 1.0), ("B", 0.0), ("C", 0.0)] + ([("D", 0.0)] if tracked else [])
    return MechanismSpec(
        "DISP1", _species(*names), (ElectronTransfer("A", "B", 0.0),),
        (ChemicalStep("first_order", ("B",), ("C",), K1),
         ChemicalStep("second_order", ("B", "C"), ("A", "D") if tracked else ("A",), KD)),
    )  # fmt: skip


def ece() -> MechanismSpec:
    """A + e ⇌ B; B → C (k₁); C + e ⇌ D at the electrode (E⁰_C = +0.4 V)."""
    return MechanismSpec(
        "ECE", _species(("A", 1.0), ("B", 0.0), ("C", 0.0), ("D", 0.0)),
        (ElectronTransfer("A", "B", 0.0), ElectronTransfer("C", "D", 0.4)),
        (ChemicalStep("first_order", ("B",), ("C",), K1),),
    )  # fmt: skip


def ece_ep() -> float:
    """ECE pure-kinetic E_p − E⁰ (EC wave with two electrons; Nicholson–Shain), V."""
    return RT_F * (-0.780 + 0.5 * math.log(LAM1))


@pytest.mark.parametrize("integrator", ["auto", "BDF", "MassMatrixRadau"])
def test_d4_disp1_against_ece_and_i4(integrator):
    """D4: E_p(DISP1) − E_p(ECE) = −(RT/2F) ln 2 = −8.90 mV within 0.2 mV; DISP1 E_p within
    0.2 mV of its limit and ψ_p within 1 % of 0.992 (measured −8.84 mV, −0.07 mV, 0.986).
    The same with BDF and with the mass-matrix Radau."""
    E, i, _ = _lsv(disp1(), 0.4, -0.3, integrator=integrator)
    e_d, i_d, _ = _peak(E, i)
    E, i, _ = _lsv(ece(), 0.4, -0.3, integrator=integrator)
    e_e, _, _ = _peak(E, i)
    shift = -RT_F * math.log(2) / 2
    print(f"D4 ({integrator}): DISP1 − ECE {1e3 * (e_d - e_e):+.3f} mV (limit "
          f"{1e3 * shift:+.3f}), DISP1 vs limit {1e3 * (e_d - ece_ep() - shift):+.3f} mV, ECE vs "
          f"limit {1e3 * (e_e - ece_ep()):+.3f} mV, ψ_p {_psi(i_d):.4f}")  # fmt: skip
    assert e_d - e_e == pytest.approx(shift, abs=2e-4)
    assert e_d == pytest.approx(ece_ep() + shift, abs=2e-4)
    assert _psi(i_d) == pytest.approx(0.992, rel=0.01)


def test_d5_disp_with_d_tracked_is_the_same_curve():
    """D5: B + C → A + D against B + C → A (D inactive): i(t) within 1e-6 of i_p (measured:
    identical). Soft Potato cannot hold the two-product step (auto runs it natively)."""
    _, i_plain, _ = _lsv(disp1(), 0.4, -0.3)
    _, i_d, sim = _lsv(disp1(tracked=True), 0.4, -0.3)
    dev = float(np.max(np.abs(i_d - i_plain)) / np.max(np.abs(i_plain)))
    print(f"D5: max |Δi|/i_p {dev:.2e}; D at the end {np.max(sim.profiles['D'][-1]):.3g} mM")
    assert dev <= 1e-6
    assert np.max(sim.profiles["D"][-1]) > 0.0  # D is made
    assert engine.resolve_engine(disp1(tracked=True), Numerics()) == "native"


# ---------------------------------------------------------------- D6: catalysis plateau
@pytest.mark.parametrize("excess, kc", [(1e5, 1e3), (1e6, 1e5)])
def test_d6_second_order_catalysis_plateau(excess, kc):
    """D6: B + Y → A + Z with Y in large excess: the plateau is F A c_A √(D k c_Y) within
    5e-4 (measured 0.99977; the residual is Y's depletion √(k c_Y t)/excess)."""
    c_y = excess * 1.0  # mM, c_A = 1 mM
    k = kc / (c_y * 1e-3)  # M⁻¹ s⁻¹
    spec = MechanismSpec(
        "EC'2", _species(("A", 1.0), ("B", 0.0), ("Y", c_y), ("Z", 0.0)),
        (ElectronTransfer("A", "B", 0.0),),
        (ChemicalStep("second_order", ("B", "Y"), ("A",), k),),
    )  # fmt: skip
    E, i, _ = _lsv(spec, 0.3, -0.4)
    area = ELECTRODE.area_mm2 * 1e-6
    plateau = F * area * 1.0 * math.sqrt(D_CM2_S * 1e-4 * kc)
    print(f"D6 excess {excess:.0e}, k c_Y {kc:.0e}: plateau ratio {i[-1] / plateau:.6f}")
    assert i[-1] / plateau == pytest.approx(1.0, abs=5e-4)


# ---------------------------------------------------------------- D10: Savéant–Su KT
def test_d10_saveant_su_kt_zone():
    """D10: KT1 point (log γ, log λ₁) = (1.8, 4.1) (inside the zone): Ψ_p/γ = 0.609
    within 3 %, ξ_p = 0.409 − ½ ln(λ₁/γ) and ξ_p − ξ_p/2 = 1.41 within 5 mV."""
    gamma, lam1 = 10.0**1.8, 10.0**4.1
    k1 = lam1 * F_RT * V / 1e-3  # λ₁ = (RT/F)k₁c_P°/v, c_P° = 1 mM; M⁻¹ s⁻¹
    spec = MechanismSpec(
        "EC'2", _species(("P", 1.0), ("Q", 0.0), ("A", gamma)),
        (ElectronTransfer("P", "Q", 0.0),),
        (ChemicalStep("second_order", ("Q", "A"), ("P",), k1),),
    )  # fmt: skip
    E, i, _ = _lsv(spec, 0.5, -0.3)
    e_p, i_p, j = _peak(E, i)
    e_half = _half(E, i, i_p, j)
    xi_p = 0.409 - 0.5 * math.log(lam1 / gamma)
    print(f"D10: Ψ_p/γ {_psi(i_p) / gamma:.4f} (0.609), E_p {1e3 * e_p:.2f} mV (table "
          f"{-1e3 * RT_F * xi_p:.2f}), E_p/2 − E_p {1e3 * (e_half - e_p):.2f} mV (table "
          f"{1e3 * 1.41 * RT_F:.2f})")  # fmt: skip
    assert _psi(i_p) / gamma == pytest.approx(0.609, rel=0.03)
    assert e_p == pytest.approx(-RT_F * xi_p, abs=5e-3)
    assert e_half - e_p == pytest.approx(1.41 * RT_F, abs=5e-3)


# ---------------------------------------------------------------- D12: Soft Potato
D12_CASES = ["radial_second_order_dimerization", "radial_second_order_catalysis",
             "radial_second_order_disproportionation"]  # fmt: skip
GOLDEN_TOL = 3e-4  # of i_p, radial rows
SP_TOL = 1e-4  # of i_p, planar rows run live


@pytest.mark.parametrize("name", D12_CASES)
def test_d12_radial_against_the_frozen_soft_potato_curves(name):
    """D12 radial: the core at the fixture's
    preset (strict) against the frozen Soft Potato 3.4.2 curve, within 3e-4 of i_p
    plus the fixture's own stored error (no closed form covers radial + second
    order), both printed."""
    case = fixtures.cap.CASES[name]
    t = fixtures.cap.output_times(case)
    header, frozen = fixtures.read_fixture(name)
    own = float(header["own_error_max_rel_ip"])
    out = engine.run(case.model, case.electrode, case.wave, t_eval=t, Cdl_F=case.Cdl_F,
                     numerics=replace(case.numerics, engine="native"), average=False)  # fmt: skip
    fx = frozen["current_A"].to_numpy()
    dev = float(np.max(np.abs(out.current - fx)) / np.max(np.abs(fx)))
    print(f"D12 {name}: core vs fixture {dev:.2e} <= {GOLDEN_TOL:g} + own_error_max_rel_ip "
          f"{own:.2e}")  # fmt: skip
    assert out.metadata["engine_choice"]["ran"] == "native"
    assert dev <= GOLDEN_TOL + own


@pytest.mark.parametrize("name", D12_CASES)
def test_d12_planar_against_soft_potato_live(name, softpotato_live):
    """D12 planar: the same three models on a planar electrode at the default preset, the
    core against the installed Soft Potato 3.4.2 within 1e-4 of i_p (measured 1.6–7.3e-5);
    skipped without the `crosscheck` extra. Not the only check: D1–D6 and D10
    (closed forms) and the radial D12 rows on frozen fixtures run without it."""
    case = fixtures.cap.CASES[name]
    t = fixtures.cap.output_times(case)
    nat = engine.run(case.model, Electrode(), case.wave, t_eval=t, average=False).current
    ref = softpotato_live.run(case.model, Electrode(), case.wave, t_eval=t,
                              average=False).current  # fmt: skip
    dev = float(np.max(np.abs(nat - ref)) / np.max(np.abs(ref)))
    print(f"D12 planar {name}: core vs Soft Potato {dev:.2e} <= {SP_TOL:g}")
    assert dev <= SP_TOL


# ---------------------------------------------------------------- J6: k convention
def test_j6_literature_k_loss_through_a_loss_file_simulates_the_iupac_curve(monkeypatch):
    """J6: an EC₂ network file in the `loss` convention carrying the literature
    k_loss (Andrieux's) reads back as k = k_loss/2 and the core runs the same curve, bit for
    bit, as the IUPAC model with k_loss/2; the D1 closed form holds on it."""
    lam = 1e4
    spec = ec2(lam)
    k_loss = 2 * spec.chemistry[0].k
    nf = model_file.translate(spec)
    nf.values["C1.k"] = k_loss
    text = model_file.network_to_yaml(nf).replace("rate_convention: IUPAC", "rate_convention: loss")
    read = model_file.network_from_yaml(text)
    assert read.values["C1.k"] == spec.chemistry[0].k
    E, i, _ = _lsv(spec, 0.5, -0.2)
    monkeypatch.setattr(solution, "from_mechanism", lambda s: (read.network, dict(read.values)))
    E2, i2, _ = _lsv(spec, 0.5, -0.2)
    assert np.array_equal(i, i2)
    assert _peak(E2, i2)[0] == pytest.approx(ec2_ep(lam), abs=1e-4)


# ---------------------------------------------------------------- I2: Jacobian entries
SECOND_ORDER_STEPS = {
    "dimerization": ChemicalStep("dimerization", ("B",), ("P",), 3e5),
    "disproportionation": ChemicalStep("disproportionation", ("B",), ("A", "C"), 2e4),
    "A + B -> C": ChemicalStep("second_order", ("B", "C"), ("A",), 7e3),
    "A + B -> C + D": ChemicalStep("second_order", ("B", "C"), ("A", "P"), 7e3),
    "A + C = 2 B": ChemicalStep("second_order", ("A", "C"), ("B", "B"), 5e4, kb=2e3),
    "2 B = P": ChemicalStep("dimerization", ("B",), ("P",), 3e5, kb=40.0),
    "2 B = A + C": ChemicalStep("disproportionation", ("B",), ("A", "C"), 2e4, kb=9e3),
}


def _network_of(step: ChemicalStep):
    """A compiled network: A + e ⇌ B and the one chemical step (plus a first-order one)."""
    spec = MechanismSpec(
        "I2", _species(("A", 1.0), ("B", 0.3), ("C", 0.5), ("P", 0.2)),
        (ElectronTransfer("A", "B", 0.0),),
        (step, ChemicalStep("first_order", ("C",), ("P",), 4.0)),
    )  # fmt: skip
    return network.compile_network(*network.from_mechanism(spec), check_cycles=False)


@pytest.mark.parametrize("name", list(SECOND_ORDER_STEPS))
def test_i2_volume_jacobian_values_equal_finite_differences(name):
    """I2: the compiled volume Jacobian values on their pattern against central
    differences of volume_source, at random positive states, every second-order form (the
    dense FD Jacobian vanishes off the pattern)."""
    comp = _network_of(SECOND_ORDER_STEPS[name])
    assert comp.K_lin is None
    rng = np.random.default_rng(1)
    c = rng.uniform(0.05, 2.0, (5, len(comp.names)))
    vals = comp.volume_jac_values(c)
    for node in range(c.shape[0]):
        dense = np.zeros((len(comp.names),) * 2)
        np.add.at(dense, (comp.jac_rows, comp.jac_cols), vals[node])
        fd = np.zeros_like(dense)
        for s in range(len(comp.names)):
            h = 1e-6 * c[node, s]
            up, dn = c[node].copy(), c[node].copy()
            up[s] += h
            dn[s] -= h
            fd[:, s] = (comp.volume_source(up) - comp.volume_source(dn)) / (2 * h)
        assert np.allclose(dense, fd, rtol=1e-7, atol=1e-9 * np.max(np.abs(fd)))


@pytest.mark.parametrize("name", ["A + C = 2 B", "2 B = P", "2 B = A + C"])
def test_i2_second_order_equilibrium_row_jacobian(name):
    """I2: ∂g/∂c of a second-order equilibrium row (closed form, on jac_pattern) against
    central differences of the residual; g = 0 exactly where Π c^ν_rhs = K Π c^ν_lhs."""
    comp = _network_of(replace(SECOND_ORDER_STEPS[name], fast=True))
    eq = network.equilibrium_rows(comp, ["C1"], c_ref=1.0)
    assert not eq.linear
    rng = np.random.default_rng(2)
    c = rng.uniform(0.05, 2.0, (4, len(comp.names)))
    k_idx, s_idx = eq.jac_pattern
    vals = eq.jac_values(c)
    for node in range(c.shape[0]):
        for p, (k, s) in enumerate(zip(k_idx, s_idx)):
            h = 1e-6 * c[node, s]
            up, dn = c[node].copy(), c[node].copy()
            up[s] += h
            dn[s] -= h
            fd = (eq.residual(up)[k] - eq.residual(dn)[k]) / (2 * h)
            assert vals[node, p] == pytest.approx(fd, rel=1e-7, abs=1e-12)
    # at equilibrium the residual vanishes (A + C = 2 B: c_B² = K c_A c_C)
    lhs, rhs = eq.lhs[0], eq.rhs[0]
    x = np.full(len(comp.names), 0.7)
    prod = lambda side: math.prod(x[s] ** nu for s, nu in side)  # noqa: E731
    scale = math.exp(eq.lnK[0]) * prod(lhs) / prod(rhs)  # move one rhs species onto K
    s0, nu0 = rhs[0]
    x[s0] *= scale ** (1 / nu0)
    assert abs(eq.residual(x)[0]) <= 1e-12


# ---------------------------------------------------------------- equilibria as rows
def _rev_dimer(k: float, kb: float, fast: bool) -> MechanismSpec:
    """Ox + e ⇌ Red (k⁰ 1 cm/s), 2 Red ⇌ P at (k, k_b)."""
    return MechanismSpec(
        "EC2 rev", _species(("Ox", 1.0), ("Red", 0.0), ("P", 0.0)),
        (ElectronTransfer("Ox", "Red", 0.0, 1, 1.0),),
        (ChemicalStep("dimerization", ("Red",), ("P",), k, kb=kb, fast=fast),),
    )  # fmt: skip


def test_second_order_equilibrium_rows_agree_with_fast_kinetics():
    """2 Red ⇌ P marked fast and held as an algebraic row (a singular mass matrix)
    against the same step on rates at K = 10³ M⁻¹ with k_f 10⁸, 10¹⁰, 10¹²: the kinetic
    curves close in on the rows' (the error falls with k_f) and at 10¹² agree within 1e-4 of
    i_p (measured 2.5e-5)."""
    K = 1e3
    wave = Waveform("CV", 0.4, -0.4, V)
    t = np.linspace(0.0, 16.0, 801)
    # the rows need the mass-matrix Radau (singular M) under any session integrator
    rows = solution.simulate(_rev_dimer(1e10, 1e10 / K, True), ELECTRODE, wave, t_eval=t,
                             equilibrium="algebraic", _integrator="MassMatrixRadau")  # fmt: skip
    ip = float(np.max(np.abs(rows.current)))
    errs = []
    for kf in (1e8, 1e10, 1e12):
        kin = solution.simulate(_rev_dimer(kf, kf / K, False), ELECTRODE, wave, t_eval=t)
        errs.append(float(np.max(np.abs(kin.current - rows.current)) / ip))
    print(f"rows vs kinetics k_f 1e8/1e10/1e12: {', '.join(f'{e:.2e}' for e in errs)}")
    assert errs[0] > errs[1] > errs[2]
    assert errs[2] <= 1e-4


def test_a_fast_second_order_step_needs_the_algebraic_rows():
    """Lumping cannot reduce a second-order equilibrium: the lumped path names the rows'
    option; a fast second-order step with no k_b is refused; the rows path accepts it."""
    fast = _rev_dimer(1e10, 1e7, True)
    lumped = fast.problems()
    assert any("does not lump" in p and "algebraic" in p for p in lumped)
    assert not fast.problems(equilibrium="algebraic")
    no_kb = replace(fast, chemistry=(replace(fast.chemistry[0], kb=None),))
    assert any("needs a k_b" in p for p in no_kb.problems(equilibrium="algebraic"))


# ---------------------------------------------------------------- engine, mesh, spec
def test_auto_runs_every_second_order_model_natively():
    """The "auto" setting runs second-order models on the native core, Soft Potato's three
    irreversible kinds too; there is no Soft Potato engine to force (a forced one is
    refused as retired)."""
    for model in (ec2(1e4), disp1(), Chemistry(mechanism="EC")):
        assert engine.resolve_engine(model, Numerics()) == "native"
    assert engine.native_refusal(ec2(1e4), ELECTRODE, Waveform()) is None
    rev = _rev_dimer(1e8, 1e5, False)
    assert engine.resolve_engine(rev, Numerics()) == "native"
    with pytest.raises(ValueError, match="retired"):
        engine.run(rev, ELECTRODE, Waveform(), numerics=Numerics(engine="softpotato"))


def test_mesh_rule_uses_each_directions_total_order():
    """L = √(D_min/(k·c_max^(n−1))) per direction: the forward rate of a
    second-order step as 1.x, and the reverse rate of 2 B ⇌ A + C (order 2) scaled by c_max
    too; first-order steps unchanged."""
    c_max, d = 2.0, D_CM2_S * 1e-4
    spec = MechanismSpec(
        "m", _species(("A", c_max), ("B", 0.0), ("C", 0.0)), (ElectronTransfer("A", "B", 0.0),),
        (ChemicalStep("disproportionation", ("B",), ("A", "C"), 1e3, kb=1e9),),
    )  # fmt: skip
    (length,) = solution.mesh_lengths(spec, ELECTRODE)
    k_b = 1e9 / 1e3 * c_max  # M⁻¹ s⁻¹ → m³ mol⁻¹ s⁻¹, times c_max
    assert length == pytest.approx(math.sqrt(d / k_b), rel=1e-14)
    first = replace(spec, chemistry=(ChemicalStep("reversible", ("B",), ("C",), 3.0, kb=7.0),))
    assert solution.mesh_lengths(first, ELECTRODE) == [math.sqrt(d / 7.0)]


def test_a_staircase_with_second_order_chemistry_runs_without_exact_holds():
    """A staircase on second-order chemistry: no structural refusal, and the holds run on
    the integrator (exact propagation needs an affine model: not eligible, so no record),
    while the same staircase on first-order chemistry is propagated exactly."""
    wave = staircase(Waveform("CV", 0.3, -0.3, V), 0.02)
    out = solution.simulate(ec2(1e3), ELECTRODE, wave)
    assert "exact_holds" not in out.metadata
    assert np.all(np.isfinite(out.current))
    first = replace(ec2(1e3), chemistry=(ChemicalStep("first_order", ("Red",), ("P",), 10.0),))
    assert solution.simulate(first, ELECTRODE, wave).metadata["exact_holds"]["legs"] > 0


# ---------------------------------------------------------------- Regressions
def test_a_degenerate_second_order_equilibrium_row_is_refused_by_name():
    """Fast 2 Red ⇌ P + Q from an empty bulk has ∂g/∂c = 0 at t = 0 (both sides
    quadratic), a singular index-2 system: refused by name, not 'Factor is exactly
    singular'; 2 Red ⇌ P from the same bulk runs (∂g/∂c_P ≠ 0)."""
    spec = MechanismSpec(
        "deg", _species(("Ox", 1.0), ("Red", 0.0), ("P", 0.0), ("Q", 0.0)),
        (ElectronTransfer("Ox", "Red", 0.0, 1, 1.0),),
        (ChemicalStep("disproportionation", ("Red",), ("P", "Q"), 1e10, kb=1e7, fast=True),),
    )  # fmt: skip
    with pytest.raises(ValueError, match="degenerate in the bulk"):
        solution.simulate(spec, ELECTRODE, Waveform(), equilibrium="algebraic",
                          _integrator="MassMatrixRadau")  # fmt: skip


def test_a_reverse_rate_without_products_is_refused():
    """2 A ⇌ ∅ would need k_b of order 0 (M s⁻¹), which the unit conversion
    does not cover: refused in problems(), and from_mechanism adds no k_b."""
    step = ChemicalStep("dimerization", ("Red",), (), 1e3, kb=1.0)
    spec = replace(ec2(1e4), chemistry=(step,))
    assert any("k_b needs products" in p for p in spec.problems())
    net, _ = network.from_mechanism(spec)
    assert "kb" not in net.reactions[-1].keys


def test_equilibrium_row_jacobian_keeps_a_catalyst():
    """Fast A + B ⇌ A + C (A on both sides, net stoichiometry 0) still has
    ∂g/∂c_A ≠ 0; the pattern and values include it and agree with differences."""
    spec = MechanismSpec(
        "cat", _species(("A", 2.0), ("B", 3.0), ("C", 5.0), ("O", 1.0)),
        (ElectronTransfer("O", "A", 0.0),),
        (ChemicalStep("second_order", ("A", "B"), ("A", "C"), 1e3, kb=1e3, fast=True),),
    )  # fmt: skip
    comp = network.compile_network(*network.from_mechanism(spec), check_cycles=False)
    eq = network.equilibrium_rows(comp, ["C1"], c_ref=1.0)
    k_idx, s_idx = eq.jac_pattern
    a = comp.names.index("A")
    assert a in s_idx
    c = np.array([[2.0, 3.0, 5.0, 1.0]])
    vals = eq.jac_values(c)[0]
    for p, s in enumerate(s_idx):
        up, dn = c[0].copy(), c[0].copy()
        up[s] += 1e-6
        dn[s] -= 1e-6
        fd = (eq.residual(up)[0] - eq.residual(dn)[0]) / 2e-6
        assert vals[p] == pytest.approx(fd, rel=1e-6, abs=1e-12)


def test_degeneracy_is_judged_row_by_row():
    """A well-posed row with tiny weights (2 Red ⇌ P at K = 10¹⁶ M⁻¹ from an
    empty bulk: ∂g/∂c_P ~ 1e-13) beside an ordinary first-order one is not degenerate."""
    spec = MechanismSpec(
        "scales", _species(("Ox", 1.0), ("Red", 0.0), ("P", 0.0), ("B", 0.5), ("C", 0.5)),
        (ElectronTransfer("Ox", "Red", 0.0, 1, 1.0),),
        (ChemicalStep("dimerization", ("Red",), ("P",), 1e10, kb=1e-6, fast=True),
         ChemicalStep("reversible", ("B",), ("C",), 1e3, kb=1e3, fast=True)),
    )  # fmt: skip
    comp = network.compile_network(*network.from_mechanism(spec), check_cycles=False)
    eq = network.equilibrium_rows(comp, ["C1", "C2"], c_ref=1.0)
    assert eq.degenerate(np.array([1.0, 0.0, 0.0, 0.5, 0.5])) == []
