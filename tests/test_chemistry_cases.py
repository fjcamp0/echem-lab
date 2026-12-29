"""
test_chemistry_cases.py — the EC, ECE and inverted-EE cases (C1, C8, C9 in the test names)
on the native core with the compiled network (echem-lab 2.0). The EE and square schemes are
checked by test_mechanism's existing tests.

References (planar CV, D = 1e-5 cm²/s for every species, 1 mM, ψ = |i|/(FAc√(DFv/RT))):
- C1, EC pure kinetic: Nicholson & Shain 1964 eq. 83 (p. 718), E_p − E⁰ =
  (RT/F)[−0.780 + ½ ln(kRT/Fv)], ψ_p 0.4958; tolerances 0.1 mV and 1e-3 at λ = 1e2, 1e4.
- C8, ECE pure kinetic: an EC wave with two electrons, same E_p, ψ_p → 0.992;
  tolerances 0.3 mV and 1 % at λ₁ = 1e4.
- C9, inverted EE with two BV transfers (Hessin et al. 2023, eqs. 8–12, checked on the
  paper's PDF): irreversible cathodic peak eq. 8 and anodic peak eq. 9,
  slopes ±2.3RT/(2αF) per decade (eqs. 10–11), and the reversible limit, one 2e⁻ wave at
  E⁰_m = (E⁰₁ + E⁰₂)/2 with ΔE_p = 2.218RT/2F. The 2 mV tolerance on positions was "to be
  confirmed on first run"; first run (Normal preset):
  eq. 8 −0.01/−0.02/−0.02 mV at v = 0.1, 1, 10 V/s (v/v_split 1.6e6–1.6e8); eq. 9 on an
  anodic sweep from R in the bulk +0.010/+0.018/+0.019 mV; slopes 59.2 mV/decade both;
  reversible limit 28.54 mV (28.49 + the finite-E_λ term), E_mid +0.02 mV. The anodic
  return peak of the cyclic scan sits 6.0 mV (vertex −0.6 V) and 4.7 mV (−0.9 V) below
  eq. 9: eq. 9 is Nicholson–Shain's irreversible peak for R uniform in the bulk, while on
  the return scan R is the product layer of the forward wave, so this offset is the
  closed form's assumption, not the simulation (the sweep from bulk R agrees to 0.02 mV).
  The reversible limit needs k⁰ = 1e4 cm/s: at the core's "reversible" 1 m/s the 2e⁻
  wave's composite rate k⁰·exp(−αF(E⁰_m − E⁰₁)/RT) is ~0.8 cm/s and ΔE_p reads 29.03 mV.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from echemlab import solution
from echemlab.mechanism import ChemicalStep, ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import Electrode, Waveform

F = 96485.33212
F_RT = solution.F_RT
D_CM2_S = 1e-5
D_M2_S = D_CM2_S * 1e-4
ELECTRODE = Electrode()


def _psi(i_peak: float, v: float) -> float:
    """Dimensionless current |i|/(F A c √(D F v/RT)) for 1 mM."""
    area = ELECTRODE.area_mm2 * 1e-6
    return i_peak / (F * area * 1.0 * math.sqrt(D_M2_S * F_RT * v))


def _peak(sim, sign: int, part: slice = slice(None)) -> tuple[float, float]:
    """(E_p, |i_p|) from a parabola through the three samples around the extremum."""
    i = sign * sim.current[part]
    E = sim.potential[part]
    j = int(np.argmax(i[1:-1])) + 1
    y0, y1, y2 = i[j - 1], i[j], i[j + 1]
    d = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return E[j] + d * (E[j + 1] - E[j]), y1 - 0.25 * (y0 - y2) * d


def _ns_limit(lam: float) -> float:
    """Nicholson–Shain eq. 83: E_p − E⁰ (V) of the pure-kinetic EC wave."""
    return (-0.780 + 0.5 * math.log(lam)) / F_RT


@pytest.mark.parametrize("lam", [1e2, 1e4])
def test_c1_ec_pure_kinetic_peak(lam):
    """EC pure kinetic: E_p within 0.1 mV of N–S eq. 83, ψ_p within 1e-3 of 0.4958."""
    v = 0.1
    spec = MechanismSpec(
        "EC", tuple(SpeciesSpec(n, D_CM2_S, 1.0 if n == "A" else 0.0) for n in "ABC"),
        (ElectronTransfer("A", "B", 0.0),),
        (ChemicalStep("first_order", ("B",), ("C",), lam * F_RT * v),),
    )  # fmt: skip
    sim = solution.simulate(spec, ELECTRODE, Waveform("LSV", 0.4, -0.4, v))
    e_p, i_p = _peak(sim, -1)
    assert e_p - _ns_limit(lam) == pytest.approx(0.0, abs=1e-4)
    assert _psi(i_p, v) == pytest.approx(0.4958, abs=1e-3)


def test_c8_ece_pure_kinetic_peak():
    """ECE at λ₁ = 1e4 (E⁰_C 0.4 V above E⁰_A): E_p within 0.3 mV of the EC limit,
    ψ_p within 1 % of 0.992 (measured −0.13 mV, 0.9891)."""
    v = 0.1
    spec = MechanismSpec(
        "ECE", tuple(SpeciesSpec(n, D_CM2_S, 1.0 if n == "A" else 0.0) for n in "ABCD"),
        (ElectronTransfer("A", "B", 0.0), ElectronTransfer("C", "D", 0.4)),
        (ChemicalStep("first_order", ("B",), ("C",), 1e4 * F_RT * v),),
    )  # fmt: skip
    sim = solution.simulate(spec, ELECTRODE, Waveform("LSV", 0.4, -0.4, v))
    e_p, i_p = _peak(sim, -1)
    assert e_p - _ns_limit(1e4) == pytest.approx(0.0, abs=3e-4)
    assert _psi(i_p, v) == pytest.approx(0.992, rel=0.01)


E1, E2, ALPHA, K0_CM_S = -0.25, 0.25, 0.5, 1e-3  # Hessin Fig. 2: E⁰₁ − E⁰₂ = −0.5 V


def _ee(bulk: str, k0: float | None = K0_CM_S) -> MechanismSpec:
    """O + e ⇌ I (E⁰₁), I + e ⇌ R (E⁰₂), equal k⁰ and α."""
    return MechanismSpec(
        "inverted EE", tuple(SpeciesSpec(n, D_CM2_S, 1.0 if n == bulk else 0.0) for n in "OIR"),
        (ElectronTransfer("O", "I", E1, k0_cm_s=k0, alpha=ALPHA),
         ElectronTransfer("I", "R", E2, k0_cm_s=k0, alpha=ALPHA)),
    )  # fmt: skip


def _eq8(v: float) -> float:
    """Hessin 2023 eq. 8, the irreversible cathodic peak (V)."""
    k0 = K0_CM_S * 1e-2
    arg = math.sqrt(D_M2_S * ALPHA * F_RT * v / k0**2)
    return E1 - (0.780 + math.log(arg)) / (ALPHA * F_RT)


def _eq9(v: float) -> float:
    """Hessin 2023 eq. 9 (D of R, equal D here), the irreversible anodic peak (V)."""
    k0 = K0_CM_S * 1e-2
    arg = math.sqrt(D_M2_S * (1 - ALPHA) * F_RT * v / k0**2)
    return E2 + (0.780 + math.log(arg)) / ((1 - ALPHA) * F_RT)


SCAN_RATES = (0.1, 1.0, 10.0)


def test_c9_inverted_ee_irreversible_peaks_and_slopes():
    """Inverted EE: eq. 8 (cathodic, cyclic scan from O) and eq. 9 (anodic sweep from R in the
    bulk) within 2 mV for v ≥ 100 v_split (eq. 12), slopes 59 ± 2 mV/decade; the cyclic
    scan's return peak is recorded against eq. 9 (module docstring)."""
    k0 = K0_CM_S * 1e-2
    v_split = k0**2 / (D_M2_S * ALPHA * F_RT) * math.exp(ALPHA * F_RT * (E1 - E2) - 2 * 0.78)
    assert min(SCAN_RATES) >= 100 * v_split
    cathodic, anodic = [], []
    for v in SCAN_RATES:
        sim = solution.simulate(_ee("O"), ELECTRODE, Waveform("CV", 0.6, -0.6, v))
        half = len(sim.current) // 2
        e_pc, _ = _peak(sim, -1, slice(0, half))
        e_ret, _ = _peak(sim, +1, slice(half, None))
        assert e_pc == pytest.approx(_eq8(v), abs=2e-3)
        # return peak of the cyclic scan: 5.4–6.0 mV below eq. 9 on the first run
        assert -8e-3 < e_ret - _eq9(v) < -4e-3
        sim = solution.simulate(_ee("R"), ELECTRODE, Waveform("LSV", -0.6, 0.8, v))
        e_pa, _ = _peak(sim, +1)
        assert e_pa == pytest.approx(_eq9(v), abs=2e-3)
        cathodic.append(e_pc)
        anodic.append(e_pa)
    decades = np.log10(SCAN_RATES)
    slope_c = np.polyfit(decades, cathodic, 1)[0]
    slope_a = np.polyfit(decades, anodic, 1)[0]
    assert slope_c == pytest.approx(-math.log(10) / (2 * ALPHA * F_RT), abs=2e-3)
    assert slope_a == pytest.approx(math.log(10) / (2 * (1 - ALPHA) * F_RT), abs=2e-3)
    assert abs(slope_c) == pytest.approx(0.059, abs=2e-3)


def test_c9_inverted_ee_reversible_limit():
    """Inverted EE: fast transfers merge into one 2e⁻ wave at E⁰_m with ΔE_p = 2.218RT/2F
    (0.3 mV)."""
    sim = solution.simulate(_ee("O", k0=1e4), ELECTRODE, Waveform("CV", 0.6, -0.6, 0.1))
    half = len(sim.current) // 2
    e_pc, _ = _peak(sim, -1, slice(0, half))
    e_pa, _ = _peak(sim, +1, slice(half, None))
    assert e_pa - e_pc == pytest.approx(2.218 / (2 * F_RT), abs=3e-4)
    assert (e_pa + e_pc) / 2 == pytest.approx((E1 + E2) / 2, abs=3e-4)
