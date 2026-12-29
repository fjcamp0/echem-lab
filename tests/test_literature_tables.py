"""
test_literature_tables.py — published tables on the native core.

Every case runs `solution.simulate` on a compiled MechanismSpec (planar, semi-infinite,
D_O = D_R, 25 °C as the tables), Normal preset. Printed values below were read on the page
renders of the PDFs (200–250 dpi). The test ids label the four sources a10, c2, c3, c5.

- a10, Nicholson 1965 Table II (p. 1354; Anal. Chem. 37 (1965) 1351–1355): Cd²⁺ at
  Hg, n = 2, four scan rates, n·ΔE_p 94/98/108/115 mV, ψ 0.70/0.61/0.48/0.41 "determined
  from Figure 3" (the α = 0.5 working curve), k_s 0.25/0.25/0.24/0.23 cm/s. Target: 3 mV. The
  page says α = 0.25 was used only "in converting ψ to k_s" (γ^α of eq. 17, with Okinaka's
  unequal D_O, D_R, not printed), so the paper's own ΔE_p ↔ ψ link is the α = 0.5 curve at
  the printed ψ: run that way the four rows sit −1.5, −1.1, −2.1, −2.2 mV off. The
  literal parameters (one k_s 0.24, α 0.25 in the kinetics, D 1.1e-5 inferred) give −1.9,
  −2.1, −4.0, −4.2 mV (strict preset, same to 0.02 mV): the last two fail 3 mV and are
  xfail(strict) pending a decision on the row. Note for that decision: the paper's
  ±2 mV reading of ΔE_p is ±4 mV in n·ΔE_p at n = 2.
- c2, Nicholson–Shain 1964 (Anal. Chem. 36 (1964) 706–723; correction 1212), single scan:
  CE Table VII (E_p/2 row, axis (E − E₁/₂)n − (RT/F)ln[K/(1+K)], p. 714), EC reversible
  Table IX (E_p row, axis shifted by −(RT/F)ln(1+K), p. 718), EC irreversible Table X (E_p
  row, p. 719), EC′ Table XII (E_p/2 row, p. 720). Targets: 1 mV on potentials, current
  functions 0.5 % (one cell per column, compared at the printed potential: the peak cell
  in IX and X, the −40 mV row in VII, the −140 mV row in XII). CE and EC reversible
  tables assume l/a large (p. 714, p. 717): run at l/a = 10³ (l/a = 10⁴ moves nothing by
  more than 0.01 mV). EC′'s E_p/2 uses the largest current of the printed range (to
  −140 mV) as i_p. Worst measured: 0.58 mV (Table IX, K√(a/l) = 10).
- c3, N–S Table XI (p. 719, 13 pairs) and Nicholson 1966 eq. 1 (p. 1406,
  Anal. Chem. 38 (1966) 1406): i_a/i_c of EC irreversible against k_fτ, τ the time from
  E₁/₂ to the switch. Target: 0.02 over k_fτ 0.05–1.25 (the nine printed pairs in it). Table
  XI's anodic current is measured from the extension of the cathodic curve: here the same
  scan run on without reversal. Eq. 1 maps the zero-axis currents onto that ratio. The
  switch is placed 100, 150, 200 mV past E₁/₂ (Nicholson 1966: more cathodic than −60/n mV
  of the cathodic peak). Worst measured: −0.016 (200 mV, k_fτ 1.168). Recorded, not
  asserted: at 300 mV past E₁/₂ the extended-baseline ratio reads −0.019/−0.023 at k_fτ
  1.05/1.168, i.e. Table XI's independence of the switch holds to ~0.02, not exactly
  (an independent convolution solution gives 0.4687 at 100 mV and 0.4429
  at 300 mV for k_fτ = 1.168, the core's 0.4687 and 0.4429; k_f/a and aτ both enter, so a
  fixed product is not an exact similarity).
- c5, Savéant–Su 1984 Table 1 (p. 344, J. Electroanal. Chem. 171 (1984) 341–349), KS
  zone at (log γ, log λ₁) = (3, −1): S-shaped wave, plateau Ψ = (λ₁γ)^½, half-wave at E⁰.
  The catalytic step is taken pseudo-first order, k = k₁c_A° = λ₁γ·Fv/RT, which is the KS
  condition (c_A at bulk). Targets: 2 % on the plateau and 2 mV on E₁/₂. Measured: −8.5e-6
  relative, 0.13 mV. k = 389 s⁻¹ at R_u = 0 is far below the fast-k EC′ regime (k ≥ 1e5).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from echemlab import solution
from echemlab.mechanism import ChemicalStep, ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import Electrode, Waveform

F = 96485.33212
F_RT = solution.F_RT  # 1/V at 298.15 K, the tables' 25 °C
D_CM2_S = 1e-5
ELECTRODE = Electrode()
V = 0.1  # V/s; every C-row parameter is dimensionless, so v only sets the time scale
A_S = F_RT * V  # Nicholson–Shain's a = nFv/RT (n = 1), s⁻¹
L_OVER_A = 1e3  # CE, EC reversible: the tables' "l/a large"


def _psi(i: np.ndarray | float, v: float, n: int = 1, d_cm2_s: float = D_CM2_S):
    """√π·χ: |i|/(nFAc√(D·nFv/RT)) for 1 mM."""
    area = ELECTRODE.area_mm2 * 1e-6
    return i / (n * F * area * math.sqrt(d_cm2_s * 1e-4 * n * F_RT * v))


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


def _species(*bulk: tuple[str, float]) -> tuple[SpeciesSpec, ...]:
    """Species with D_CM2_S and the given bulk concentrations (mM)."""
    return tuple(SpeciesSpec(name, D_CM2_S, c) for name, c in bulk)


def _cathodic_lsv(spec: MechanismSpec, e_start: float, e_end: float):
    """(E, cathodic current as positive) of a single reduction scan."""
    sim = solution.simulate(spec, ELECTRODE, Waveform("LSV", e_start, e_end, V))
    return sim.potential, -sim.current


def _cell(E: np.ndarray, i: np.ndarray, e_table: float) -> float:
    """√π·χ at a printed potential (the scan runs negative, so E is reversed for interp)."""
    return float(_psi(np.interp(e_table, E[::-1], i[::-1]), V))


# ---------------------------------------------------------------- a10, Nicholson 1965
# Table II (p. 1354): v (V/s), n·ΔE_p (mV), ψ, k_s (cm/s)
NICHOLSON_TABLE_II = [(48.0, 94, 0.70, 0.25), (60.0, 98, 0.61, 0.25),
                      (90.0, 108, 0.48, 0.24), (120.0, 115, 0.41, 0.23)]  # fmt: skip
N_CD = 2
D_CD = 1.1e-5  # cm²/s, inferred from k_s/(ψ√v), not printed


def _n_delta_ep(k0: float, alpha: float, v: float) -> float:
    """n·ΔE_p (mV) of a BV couple in Nicholson's working-curve conditions: start 6.5RT/nF
    positive of E⁰, switch 141/n mV past it (p. 1353), D_O = D_R."""
    spec = MechanismSpec(
        "E", (SpeciesSpec("O", D_CD, 1.0), SpeciesSpec("R", D_CD, 0.0)),
        (ElectronTransfer("O", "R", 0.0, n=N_CD, k0_cm_s=k0, alpha=alpha),),
    )  # fmt: skip
    wave = Waveform("CV", 6.5 / (N_CD * F_RT), -0.141 / N_CD, v)
    sim = solution.simulate(spec, ELECTRODE, wave)
    h = int(np.argmin(sim.potential))
    e_pc, _, _ = _peak(sim.potential[:h], -sim.current[:h])
    e_pa, _, _ = _peak(sim.potential[h:], sim.current[h:])
    return N_CD * (e_pa - e_pc) * 1e3


@pytest.mark.parametrize("v, n_dep, psi, k_s", NICHOLSON_TABLE_II)
def test_a10_table_ii_at_the_printed_psi(v, n_dep, psi, k_s):
    """a10, the paper's own link: ψ read off Fig. 3 (α = 0.5), k⁰ = ψ√(πD·nFv/RT) (eq. 17,
    γ^α = 1): n·ΔE_p within 3 mV of the printed value (measured −1.1 to −2.2 mV)."""
    k0 = psi * math.sqrt(math.pi * D_CD * N_CD * F_RT * v)
    assert _n_delta_ep(k0, 0.5, v) == pytest.approx(n_dep, abs=3.0)


@pytest.mark.parametrize(
    "v, n_dep, psi, k_s",
    [pytest.param(*row, marks=pytest.mark.xfail(
        strict=True, reason="P9 A10 parameters (k_s 0.24, α 0.25, D 1.1e-5): measured "
        "n·ΔE_p 103.97 / 110.83 mV against 108 / 115 (−4.0 / −4.2 mV > 3 mV); see the "
        "module docstring and the M1c question to Javier"))
     if row[0] >= 90 else row for row in NICHOLSON_TABLE_II],
)  # fmt: skip
def test_a10_table_ii_p9_parameters(v, n_dep, psi, k_s):
    """a10 with one k_s 0.24, α 0.25, n 2, D 1.1e-5 at every scan rate, 3 mV
    (measured −1.9, −2.1, −4.0, −4.2 mV; the two fast rows are xfail)."""
    assert _n_delta_ep(0.24, 0.25, v) == pytest.approx(n_dep, abs=3.0)


# Measured with those parameters (Normal preset; strict within 0.02 mV): pinned so that
# the xfail above cannot hide a further drift or an exception.
A10_P9_MEASURED = {48.0: 92.10, 60.0: 95.89, 90.0: 103.98, 120.0: 110.84}


@pytest.mark.parametrize("v", sorted(A10_P9_MEASURED))
def test_a10_p9_parameters_regression(v):
    """a10 with those parameters stays at its measured n·ΔE_p (0.3 mV) until the row is
    decided: a regression guard, not a literature check."""
    assert _n_delta_ep(0.24, 0.25, v) == pytest.approx(A10_P9_MEASURED[v], abs=0.3)


# ---------------------------------------------------------------- c2, Nicholson–Shain 1964
# Each row: parameter, printed potential (mV), (row potential mV, printed √π·χ) of one
# cell (p. 714, 718, 719 as read on the page): the column's peak cell in Tables IX and X;
# the −40 mV row in Table VII (the peak cell for 1.0–10.0; 0.004 and 0.001 below the
# maxima at −30/−35 mV for 0.2 and 0.5).
TABLE_VII_CE = [(0.2, 29.3, (-40, 0.402)), (0.5, 31.3, (-40, 0.357)),
                (1.0, 34.4, (-40, 0.300)), (1.5, 37.5, (-40, 0.258)),
                (3.0, 44.2, (-40, 0.183)), (6.0, 53.4, (-40, 0.117)),
                (10.0, 62.2, (-40, 0.079))]  # fmt: skip
TABLE_IX_EC_REV = [(0.1, -30.3, (-30, 0.449)), (0.25, -32.4, (-35, 0.452)),
                   (0.55, -36.5, (-35, 0.459)), (1.0, -41.6, (-40, 0.465)),
                   (2.0, -50.9, (-50, 0.474)), (3.25, -59.1, (-60, 0.479)),
                   (5.0, -67.3, (-70, 0.483)), (10.0, -82.7, (-80, 0.487))]  # fmt: skip
TABLE_X_EC_IRR = [(0.05, -27.7, (-25, 0.448)), (0.2, -25.2, (-25, 0.454)),
                  (0.5, -21.1, (-20, 0.462)), (1.0, -16.4, (-15, 0.471)),
                  (1.6, -11.8, (-10, 0.476)), (4.0, -1.5, (0, 0.486)),
                  (10.0, 9.8, (10, 0.491))]  # fmt: skip
# Table XII (p. 720): k_f/a, E_p/2 (mV), √π·χ at −140 mV
TABLE_XII_ECP = [(0.04, 27.3, 0.305), (0.1, 25.7, 0.374), (0.2, 23.5, 0.474),
                 (0.4, 19.6, 0.641), (0.6, 16.3, 0.777), (1.0, 11.2, 0.999),
                 (1.78, 6.7, 1.330), (3.16, 3.8, 1.772), (10.0, 1.0, 3.149)]  # fmt: skip
E_TOL = 1e-3  # V: 1 mV
CHI_REL = 0.005  # current functions 0.5 %


@pytest.mark.parametrize("p, e_half_mv, cell", TABLE_VII_CE)
def test_c2_ce_table_vii(p, e_half_mv, cell):
    """c2, CE (Z ⇌ O, K = c_O/c_Z, l = k_f + k_b, p = √a/(K√l)): E_p/2 and the −40 mV cell."""
    l_s = L_OVER_A * A_S
    K = math.sqrt(A_S / l_s) / p
    spec = MechanismSpec(
        "CE", _species(("Z", 1.0), ("O", 0.0), ("R", 0.0)), (ElectronTransfer("O", "R", 0.0),),
        (ChemicalStep("reversible", ("Z",), ("O",), l_s * K / (1 + K), kb=l_s / (1 + K)),),
    )  # fmt: skip
    shift = math.log(K / (1 + K)) / F_RT  # the table's axis offset (footnote a)
    E, i = _cathodic_lsv(spec, 0.3 + shift, -0.25 + shift)
    _, i_p, j = _peak(E, i)
    assert _half(E, i, i_p, j) - shift == pytest.approx(e_half_mv * 1e-3, abs=E_TOL)
    row_mv, chi = cell
    assert _cell(E, i, row_mv * 1e-3 + shift) == pytest.approx(chi, rel=CHI_REL)


@pytest.mark.parametrize("p, e_p_mv, cell", TABLE_IX_EC_REV)
def test_c2_ec_reversible_table_ix(p, e_p_mv, cell):
    """c2, EC with reversible follow-up (R ⇌ Z, K = c_Z/c_R, p = K√(a/l)): E_p and the
    peak cell."""
    l_s = L_OVER_A * A_S
    K = p * math.sqrt(l_s / A_S)
    spec = MechanismSpec(
        "EC", _species(("O", 1.0), ("R", 0.0), ("Z", 0.0)), (ElectronTransfer("O", "R", 0.0),),
        (ChemicalStep("reversible", ("R",), ("Z",), l_s * K / (1 + K), kb=l_s / (1 + K)),),
    )  # fmt: skip
    shift = math.log(1 + K) / F_RT
    E, i = _cathodic_lsv(spec, 0.3 + shift, -0.25 + shift)
    e_p, _, _ = _peak(E, i)
    assert e_p - shift == pytest.approx(e_p_mv * 1e-3, abs=E_TOL)
    row_mv, chi = cell
    assert _cell(E, i, row_mv * 1e-3 + shift) == pytest.approx(chi, rel=CHI_REL)


@pytest.mark.parametrize("p, e_p_mv, cell", TABLE_X_EC_IRR)
def test_c2_ec_irreversible_table_x(p, e_p_mv, cell):
    """c2, EC with irreversible follow-up (R → Z, p = k_f/a): E_p and the peak cell."""
    spec = MechanismSpec(
        "EC", _species(("O", 1.0), ("R", 0.0), ("Z", 0.0)), (ElectronTransfer("O", "R", 0.0),),
        (ChemicalStep("first_order", ("R",), ("Z",), p * A_S),),
    )  # fmt: skip
    E, i = _cathodic_lsv(spec, 0.3, -0.2)
    e_p, _, _ = _peak(E, i)
    assert e_p == pytest.approx(e_p_mv * 1e-3, abs=E_TOL)
    row_mv, chi = cell
    assert _cell(E, i, row_mv * 1e-3) == pytest.approx(chi, rel=CHI_REL)


@pytest.mark.parametrize("p, e_half_mv, chi_140", TABLE_XII_ECP)
def test_c2_ec_prime_table_xii(p, e_half_mv, chi_140):
    """c2, EC′ (R → O pseudo-first order, p = k_f/a), scan to −140 mV as the table: E_p/2
    against the largest current of the range, and √π·χ at −140 mV."""
    spec = MechanismSpec(
        "EC'", _species(("O", 1.0), ("R", 0.0)), (ElectronTransfer("O", "R", 0.0),),
        (ChemicalStep("first_order", ("R",), ("O",), p * A_S),),
    )  # fmt: skip
    E, i = _cathodic_lsv(spec, 0.3, -0.140)
    j = int(np.argmax(i))
    i_max = _peak(E, i)[1] if j < len(i) - 1 else i[j]
    assert _half(E, i, i_max, j) == pytest.approx(e_half_mv * 1e-3, abs=E_TOL)
    assert float(_psi(i[-1], V)) == pytest.approx(chi_140, rel=CHI_REL)


# ---------------------------------------------------------------- c3, EC reverse peak ratio
# N–S Table XI (p. 719): k_fτ → i_a/i_c, the nine printed pairs in k_fτ 0.05–1.25.
TABLE_XI = [(0.066, 0.937), (0.105, 0.900), (0.195, 0.828), (0.350, 0.727), (0.525, 0.641),
            (0.550, 0.628), (0.778, 0.551), (1.050, 0.486), (1.168, 0.466)]  # fmt: skip
RATIO_TOL = 0.02  # Nicholson 1966's own 1–2 %
E_START = 0.3


@pytest.mark.parametrize("switch_mv", [100, 150, 200])
@pytest.mark.parametrize("k_tau, ratio", TABLE_XI)
def test_c3_ec_reverse_peak_ratio(k_tau, ratio, switch_mv):
    """c3: i_a/i_c from the extended cathodic baseline (Table XI) and from the zero-axis
    currents through Nicholson 1966 eq. 1, both within 0.02 of the printed ratio."""
    e_lambda = -switch_mv * 1e-3  # E₁/₂ = E⁰ = 0 with D_O = D_R
    tau = -e_lambda / V
    spec = MechanismSpec(
        "EC", _species(("O", 1.0), ("R", 0.0), ("Z", 0.0)), (ElectronTransfer("O", "R", 0.0),),
        (ChemicalStep("first_order", ("R",), ("Z",), k_tau / tau),),
    )  # fmt: skip
    half = (E_START - e_lambda) / V
    t = np.linspace(0.0, 2 * half, 4001)
    cv = solution.simulate(spec, ELECTRODE, Waveform("CV", E_START, e_lambda, V), t_eval=t)
    # the cathodic curve extended: the same scan carried on past E_λ for the return time
    ext = solution.simulate(
        spec, ELECTRODE, Waveform("LSV", E_START, 2 * e_lambda - E_START, V), t_eval=t
    )
    h = 2000  # t[h] is the switch
    assert t[h] == pytest.approx(half)
    _, i_c, _ = _peak(cv.potential[:h], -cv.current[:h])
    _, i_a, _ = _peak(cv.potential[h:], cv.current[h:] - ext.current[h:])
    assert i_a / i_c == pytest.approx(ratio, abs=RATIO_TOL)
    _, i_a0, _ = _peak(cv.potential[h:], cv.current[h:])
    i_sp0 = abs(cv.current[h])
    eq1 = i_a0 / i_c + 0.485 * i_sp0 / i_c + 0.086  # Nicholson 1966 eq. 1, |currents|
    assert eq1 == pytest.approx(ratio, abs=RATIO_TOL)


# ---------------------------------------------------------------- c5, Savéant–Su KS zone
def test_c5_ec_prime_ks_plateau_and_half_wave():
    """c5: KS point (log γ, log λ₁) = (3, −1): no peak, plateau Ψ = (λ₁γ)^½ within 2 %,
    E₁/₂ = E⁰ within 2 mV on both sweeps (the S-shaped wave has no hysteresis)."""
    lam_gamma = 10.0 ** (3 - 1)
    spec = MechanismSpec(
        "EC'", _species(("P", 1.0), ("Q", 0.0)), (ElectronTransfer("P", "Q", 0.0),),
        (ChemicalStep("first_order", ("Q",), ("P",), lam_gamma * A_S),),
    )  # fmt: skip
    sim = solution.simulate(spec, ELECTRODE, Waveform("CV", 0.3, -0.3, V))
    h = int(np.argmin(sim.potential))
    i = -sim.current
    fwd, rev = i[: h + 1], i[h:][::-1]
    assert int(np.argmax(fwd)) == h  # S-shaped: the forward current rises to the vertex
    assert float(_psi(i[h], V)) == pytest.approx(math.sqrt(lam_gamma), rel=0.02)
    assert _half(sim.potential[: h + 1], fwd, i[h], h) == pytest.approx(0.0, abs=2e-3)
    assert _half(sim.potential[h:][::-1], rev, i[h], len(rev) - 1) == pytest.approx(0.0, abs=2e-3)
