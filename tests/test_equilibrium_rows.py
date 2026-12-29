"""Fast first-order equilibria as algebraic rows.

solution.simulate(..., equilibrium="algebraic") holds each step marked fast, a ⇌ b, at
equilibrium with a multiplier ρ per node (DAE index 2, network.EquilibriumRows). Lumping
(lumping.py) stays the default; the rows run what it refuses. Checked here:
a. the CE case both ways: the rows against lumping's reduction on the same core (CE CV and CA, a
   square scheme), ≤ 1e-6 of i_p where both run on one mesh; with unequal D the meshes
   differ (lumping's species has D_eff) and the difference falls with the mesh;
b. what lumping refuses (Marcus on a lumped form, parallel transfers with unequal α, a slow
   step inside a group) against the kinetic model with the step at finite k: within 1e-3
   of i_p at Λ ≈ 1600, and the gap falls as 1/Λ (Nicholson–Shain CE, ≈ 0.47/Λ);
c. the unmarked step unchanged (Rudolph 1991 Table 2): a step not marked fast stays
   kinetic under equilibrium="algebraic";
d. the start (the bulk equilibrated), the profiles (c_b = K·c_a), refusals and metadata.
"""

import math

import numpy as np
import pytest

from echemlab import lumping, network, solution
from echemlab.mechanism import ChemicalStep, ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import Electrode, Numerics, Waveform

F_RT = solution.F_RT
PLANAR = Electrode(area_mm2=7.07)


def _ce(K, k_sum, fast=True, D=(1e-5, 1e-5, 1e-5), transfers=None, extra=(), bulk=None):
    """CE: A ⇌ B (K = k_f/k_b = [B]/[A], k_f + k_b = k_sum), B + e⁻ ⇌ R at E0 = 0
    (Nernst unless `transfers`), c_T = 1 mM at equilibrium unless `bulk` (c_A, c_B)."""
    kb = k_sum / (1 + K)
    c_a, c_b = bulk if bulk is not None else (1 / (1 + K), K / (1 + K))
    species = (SpeciesSpec("A", D[0], c_a), SpeciesSpec("B", D[1], c_b),
               SpeciesSpec("R", D[2], 0.0))  # fmt: skip
    step = ChemicalStep("reversible", ("A",), ("B",), K * kb, kb=kb, fast=fast)
    transfers = transfers if transfers is not None else (ElectronTransfer("B", "R", 0.0),)
    return MechanismSpec("CE", species, transfers, (step, *extra))


def _square(k_sum, fast=True, alpha2=0.5, k0=None):
    """Square scheme: O ⇌ HO (K_O = 0.5), R ⇌ HR (K_R = 20), O/R at E1 = 0 and HO/HR at
    E2 = E1 + (RT/F)·ln(K_R/K_O), the E0 that closes the cycle."""
    KO, KR = 0.5, 20.0
    e2 = (math.log(KR) - math.log(KO)) / F_RT
    bulk = (("O", 1 / (1 + KO)), ("HO", KO / (1 + KO)), ("R", 0.0), ("HR", 0.0))
    species = tuple(SpeciesSpec(n, 1e-5, c) for n, c in bulk)
    a2 = {} if k0 is None else {"k0_cm_s": k0, "alpha": alpha2}
    a1 = {} if k0 is None else {"k0_cm_s": k0, "alpha": 0.5}
    transfers = (ElectronTransfer("O", "R", 0.0, **a1), ElectronTransfer("HO", "HR", e2, **a2))
    steps = (
        ChemicalStep("reversible", ("O",), ("HO",), KO * k_sum / (1 + KO), kb=k_sum / (1 + KO),
                     fast=fast),
        ChemicalStep("reversible", ("R",), ("HR",), KR * k_sum / (1 + KR), kb=k_sum / (1 + KR),
                     fast=fast),
    )  # fmt: skip
    return MechanismSpec("square", species, transfers, steps)


def _both(spec, wave, t, **kw):
    """(lumped run, rows run) on the native core, same output times."""
    lumped = solution.simulate(lumping.reduce(spec).spec, PLANAR, wave, t_eval=t, **kw)
    rows = solution.simulate(spec, PLANAR, wave, t_eval=t, equilibrium="algebraic", **kw)
    return lumped, rows


def _gap(a, b):
    """max |i_a − i_b| over the run, as a fraction of |i_p| of b."""
    return float(np.max(np.abs(a.current - b.current)) / np.max(np.abs(b.current)))


def _cv(K):
    """CV from E0' + 0.2 V, 0.5 V down and back at 0.1 V/s (E0' the apparent E0)."""
    e0 = math.log(K / (1 + K)) / F_RT
    return Waveform("CV", e0 + 0.2, e0 - 0.3, 0.1), np.linspace(0, 10.0, 2001)


# ---------------------------------------------------------- a. the CE case both ways
@pytest.mark.parametrize("K", [1.0, 0.1])
@pytest.mark.parametrize("cell", [{}, {"Ru": 100.0}, {"Ru": 100.0, "Cdl_F": 1e-7}],
                         ids=["no Ru", "Ru C=0", "Ru Cdl"])  # fmt: skip
def test_ce_cv_on_rows_is_the_lumped_cv(K, cell):
    """CE CV, equal D, Nernst couple: rows vs lumping ≤ 1e-6 of i_p (6–8e-8 on a prototype
    implementation); behind 100 Ω at C = 0 (the E_eff row) and with C_dl too; Randles–Ševčík
    of c_T."""
    from dataclasses import replace

    spec = replace(_ce(K, 1e9), Ru_ohm=cell.get("Ru", 0.0))
    wave, t = _cv(K)
    lumped, rows = _both(spec, wave, t, Cdl_F=cell.get("Cdl_F", 0.0))
    assert _gap(rows, lumped) <= 1e-6
    assert rows.metadata["equilibrium_rows"]["steps"] == ["C1"]
    assert rows.metadata["equilibrium_rows"]["current"] == "flux"
    assert rows.metadata["nernst_rows"] == [{"ox": "B", "red": "R"}]
    if not cell:
        chi = -rows.current.min() / (96485.33212 * 7.07e-6 * math.sqrt(1e-9 * F_RT * 0.1))
        assert chi == pytest.approx(0.4463, rel=2e-3)  # Randles–Ševčík, n = 1


def test_ce_step_on_rows_is_the_lumped_step_and_cottrell():
    """CA to E0' − 0.4 V: node 0 lands on Nernst and the equilibrium at once (the joint
    projection: without it c_B/c_A left K at node 0); rows vs lumping ≤ 1e-6 of i_p,
    Cottrell of c_T to 5e-3."""
    K = 1.0
    wave = Waveform("CA", E_step=math.log(K / (1 + K)) / F_RT - 0.4, duration_s=2.0)
    t = np.linspace(0.0, 2.0, 11)
    lumped, rows = _both(_ce(K, 1e9), wave, t)
    assert _gap(rows, lumped) <= 1e-6
    # node 0 after the jump (the t = 0 output): Nernst (c_R/c_B = e^{0.4 F/RT}·…) and the
    # equilibrium c_B = K·c_A at once, node 0's total kept (moved along both columns)
    a, b, r = (rows.profiles[n][0, 0] for n in "ABR")
    assert b == pytest.approx(K * a, rel=1e-12)
    assert a + b + r == pytest.approx(1.0, rel=1e-13)
    assert r == pytest.approx(lumped.profiles["R"][0, 0], rel=1e-12)
    cottrell = -96485.33212 * 7.07e-6 * 1.0 * np.sqrt(1e-9 / (math.pi * t[1:]))
    np.testing.assert_allclose(rows.current[1:], cottrell, rtol=5e-3)


def test_unequal_D_rows_and_lumping_meet_as_the_mesh_refines():
    """D_A ≠ D_B: lumping runs D_eff = Σ f_i·D_i on its own mesh; the gap is the meshes'
    and falls at second order (measured 7.2e-6, 2.0e-6, 6.5e-7 at refine 1, 2, 4)."""
    K = 1.0
    wave, t = _cv(K)
    spec = _ce(K, 1e9, D=(2e-5, 5e-6, 1e-5))
    gaps = [_gap(*_both(spec, wave, t, numerics=Numerics(mesh_refine=r))) for r in (1.0, 4.0)]
    assert gaps[1] < gaps[0] / 6  # 4× finer, second order: 16× ideally, 11× measured
    assert gaps[1] < 1e-6


def test_cottrell_with_unequal_D_on_rows():
    """D_A ≠ D_B, K = 1: i = −F A c_T √(D_eff/(πt)), D_eff = (D_A + D_B)/2 (the CE
    case's CA)."""
    D = (1e-5, 4e-6, 1e-5)
    wave = Waveform("CA", E_step=math.log(0.5) / F_RT - 0.4, duration_s=2.0)
    t = np.linspace(0.2, 2.0, 10)
    rows = solution.simulate(_ce(1.0, 1e9, D=D), PLANAR, wave, t_eval=t,
                             equilibrium="algebraic")  # fmt: skip
    d_eff = 0.5 * (D[0] + D[1]) * 1e-4
    cottrell = -96485.33212 * 7.07e-6 * np.sqrt(d_eff / (math.pi * t))
    np.testing.assert_allclose(rows.current, cottrell, rtol=5e-3)


def test_square_at_nernst_on_rows_is_the_lumped_square():
    """Square scheme, both couples Nernst: four ratios, three independent; the second
    couple is implied (left out, its flux carried by the first). Rows vs lumping ≤ 1e-6."""
    wave = Waveform("CV", 0.3, -0.4, 0.1)
    t = np.linspace(0, 14.0, 2801)
    lumped, rows = _both(_square(1e9), wave, t)
    assert _gap(rows, lumped) <= 1e-6
    meta = rows.metadata
    assert meta["nernst_rows"] == [{"ox": "O", "red": "R"}]
    assert meta["equilibrium_rows"]["implied"] == [{"ox": "HO", "red": "HR"}]


def test_a_slow_step_on_a_form_runs_on_its_rate_beside_the_rows():
    """A ⇌ B fast, A → P slow (0.5 s⁻¹): lumping runs it on A's share (k·f_A); the rows
    run it on c_A itself. Same CV to ≤ 1e-6 of i_p, and the slow step does show (the run
    without it differs by > 1e-2): the rows keep the other steps' chemistry."""
    from dataclasses import replace

    base = _ce(1.0, 1e9, extra=(ChemicalStep("first_order", ("A",), ("P",), 0.5),))
    spec = replace(base, species=(*base.species, SpeciesSpec("P", 1e-5, 0.0)))
    wave, t = _cv(1.0)
    lumped, rows = _both(spec, wave, t)
    assert _gap(rows, lumped) <= 1e-6
    bare = solution.simulate(_ce(1.0, 1e9), PLANAR, wave, t_eval=t, equilibrium="algebraic")
    assert _gap(bare, rows) > 1e-2


# --------------------------------------------------- b. what lumping refuses, on rows
def _refused(name, k_sum, fast):
    """The three cases lumping refuses (test_lumping's test_what_cannot_be_lumped)."""
    if name == "Marcus on a lumped form":
        marcus = (ElectronTransfer("B", "R", 0.0, k0_cm_s=1e-2, lambda_eV=0.8),)
        return _ce(1.0, k_sum, fast, transfers=marcus)
    if name == "parallel transfers, unequal alpha":
        return _square(k_sum, fast, alpha2=0.3, k0=1e-2)
    slow = (ChemicalStep("first_order", ("A",), ("B",), 1.0),)  # A → B inside the group
    return _ce(1.0, k_sum, fast, extra=slow)


@pytest.mark.parametrize("name", ["Marcus on a lumped form", "parallel transfers, unequal alpha",
                                  "slow step inside a group"])  # fmt: skip
def test_what_lumping_refuses_runs_on_rows_and_is_the_fast_kinetic_limit(name):
    """Λ = √((k_f + k_b)/a) ≈ 1600 (k_f + k_b = 1e7 s⁻¹, 0.1 V/s): the kinetic run within
    1e-3 of i_p of the rows (measured 2.1–3.1e-4), and 10× in k brings it ~√10 closer
    (the 1/Λ approach; 8.8e-4 → 2.7e-4 measured for Marcus)."""
    with pytest.raises(ValueError):
        lumping.reduce(_refused(name, 1e7, True))
    wave = Waveform("CV", 0.25, -0.45, 0.1)
    t = np.linspace(0, 14.0, 2801)
    rows = solution.simulate(_refused(name, 1e7, True), PLANAR, wave, t_eval=t,
                             equilibrium="algebraic")  # fmt: skip
    gaps = []
    for k_sum in (1e6, 1e7):
        kin = solution.simulate(_refused(name, k_sum, False), PLANAR, wave, t_eval=t)
        gaps.append(_gap(kin, rows))
    assert gaps[1] <= 1e-3
    assert 2.0 < gaps[0] / gaps[1] < 5.0  # √10 = 3.16


# ------------------------------------------------------ c. the unmarked step unchanged
def test_a_step_not_marked_fast_stays_kinetic_on_the_algebraic_path():
    """Rudolph 1991 Table 2 (K·√((k_f + k_b)/a) = 0.1, unmarked): equilibrium="algebraic"
    is the kinetic run to the bit, I_p = 0.0788."""
    K, v = 0.02, 1.0
    spec = _ce(K, 25.0 * F_RT * v, fast=False)
    e0 = math.log(K / (1 + K)) / F_RT
    wave = Waveform("CV", e0 + 0.2, e0 - 0.3, v)
    t = np.linspace(0, 1.0, 2001)
    a = solution.simulate(spec, PLANAR, wave, t_eval=t)
    b = solution.simulate(spec, PLANAR, wave, t_eval=t, equilibrium="algebraic")
    np.testing.assert_array_equal(a.current, b.current)
    assert "equilibrium_rows" not in b.metadata
    chi = -b.current.min() / (96485.33212 * 7.07e-6 * math.sqrt(1e-9 * F_RT * v))
    assert chi == pytest.approx(0.0788, abs=5e-4)


# --------------------------------------------- d. start, profiles, refusals, plumbing
def test_the_rows_start_from_the_equilibrated_bulk():
    """A bulk typed off equilibrium (all A) starts equilibrated, totals kept: the same run
    as the bulk typed at equilibrium (network.equilibrium_bulk, every reversible step)."""
    wave, t = _cv(1.0)
    off = solution.simulate(_ce(1.0, 1e9, bulk=(1.0, 0.0)), PLANAR, wave, t_eval=t,
                            equilibrium="algebraic")  # fmt: skip
    on = solution.simulate(_ce(1.0, 1e9), PLANAR, wave, t_eval=t, equilibrium="algebraic")
    assert _gap(off, on) <= 1e-12


def test_the_profiles_keep_the_forms_at_equilibrium_at_every_node():
    """c_B = K·c_A at every node and output (the rows' constraint, to the solver's
    tolerance on the concentrations), each form its own state."""
    K = 4.0
    wave, t = _cv(K)
    rows = solution.simulate(_ce(K, 1e9, D=(2e-5, 5e-6, 1e-5)), PLANAR, wave, t_eval=t,
                             equilibrium="algebraic")  # fmt: skip
    a, b = rows.profiles["A"], rows.profiles["B"]
    assert np.max(np.abs(b - K * a)) <= 1e-7  # mM; c_T = 1 mM
    assert np.min(a[:, 0]) < 0.5 / (1 + K)  # node 0 depleted (rows, times × nodes)


def test_equilibrium_rows_algebra():
    """Weights K/(1 + K) and 1/(1 + K) in logs (no overflow), g = 0 at c_b = K·c_a."""
    from dataclasses import replace

    net, values = network.from_mechanism(_ce(1e300, 1e9))
    rows = network.equilibrium_rows(network.compile_network(net, values), ["C1"])
    assert rows.w_a[0] == 1.0 and 0 < rows.w_b[0] < 1e-299
    with np.errstate(over="raise"):  # K → 0 past exp's range: no overflow either
        rows = replace(rows, lnK=np.array([-1e4]))
        assert rows.w_a[0] == 0.0 and rows.w_b[0] == 1.0
    net, values = network.from_mechanism(_ce(3.0, 1e9))
    rows = network.equilibrium_rows(network.compile_network(net, values), ["C1"])
    assert rows.w_a[0] == pytest.approx(0.75, rel=1e-15) and rows.w_a + rows.w_b == 1.0
    assert rows.residual(np.array([0.25, 0.75, 0.0]))[0] == pytest.approx(0.0, abs=1e-15)
    np.testing.assert_array_equal(rows.N[:, 0], [-1.0, 1.0, 0.0])


def test_what_the_rows_refuse_is_named():
    """A loop of fast steps, an irreversible step, a transfer inside a group, and an
    unknown form."""
    wave, t = _cv(1.0)

    def run(spec, **kw):
        """One rows run."""
        kw.setdefault("equilibrium", "algebraic")
        return solution.simulate(spec, PLANAR, wave, t_eval=t, **kw)

    loop = ChemicalStep("reversible", ("B",), ("A",), 1e9, kb=1e9, fast=True)
    with pytest.raises(ValueError, match="closed loop"):
        run(_ce(1.0, 1e9, extra=(loop,)))
    irreversible = ChemicalStep("first_order", ("A",), ("B",), 1e9, fast=True)
    spec = _ce(1.0, 1e9)
    from dataclasses import replace

    with pytest.raises(ValueError, match="k_f > 0 and k_b > 0"):
        run(replace(spec, chemistry=(irreversible,)))
    inside = (ElectronTransfer("B", "R", 0.0), ElectronTransfer("A", "B", 0.1))
    with pytest.raises(ValueError, match="ET2: a transfer between two forms of one fast"):
        run(_ce(1.0, 1e9, transfers=inside))
    with pytest.raises(ValueError, match="equilibrium must be one of"):
        run(spec, equilibrium="lumped")
