"""Fast first-order equilibria lumped as equilibria (lumping.py).

Closed forms and limits, no constant from memory:
a. the algebra of the reduction: shares split by K, D_eff = Σ f_i D_i, c_T = Σ c_i, the
   apparent E0' of a square scheme (Laviron 1980 eq. 30 cycle, the closed form
   test_mechanism.py already uses) and its merged k_s,app (Laviron 1980 eq. 42a, α = ½);
   exact Butler–Volmer rates k_f·f_X and k_b·f_Y at any E;
b. the lumped model on both engines: Randles–Ševčík with c_T at E0' - 28.5 mV, Cottrell
   with c_T and D_eff when D_A ≠ D_B, and E_1/2 of a square following the apparent E0';
c. limits: K → ∞ is the plain E mechanism; K → 0 sends E0' to -∞ and Λ to 0;
d. the kinetic side: Rudolph 1991 Table 2 (CE held at K·√((k_f + k_b)/a) = 0.1 stays at
   I_p = 0.0788 whatever k), the deficit of the kinetic peak ≈ 0.47/Λ at fixed K as k
   grows (Nicholson–Shain CE), and independence of K at fixed Λ;
e. refusals, fit keys, tables, fit.yaml, manifests and profiles.
The equilibrium rows are also checked against this reduction on the same core:
tests/test_equilibrium_rows.py.
"""

import math
from dataclasses import replace
from types import SimpleNamespace

import numpy as np
import pytest
from test_mechanism import SQ_E1, SQ_PKO, SQ_PKR, _apparent_E0, _peak, _square

from echemlab import config, engine, fit, lumping, provenance, series, tables
from echemlab.mechanism import ChemicalStep, ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import Electrode, Numerics, Waveform

F_RT = engine.F_RT_25C  # F/RT at 25 °C, 1/V
FARADAY = 96485.33212
PLANAR = Electrode(area_mm2=7.07)
AREA_M2 = 7.07e-6
RS_CHI = 0.4463  # Randles–Ševčík peak, reversible, n = 1 (as test_mechanism.py)


def _ce(K, l_over_a, fast, v=1.0, D=(1e-5, 1e-5, 1e-5), c_T=1.0):
    """CE: A ⇌ B (K = k_f/k_b = [B]/[A], k_f + k_b = l_over_a·a), B + e⁻ ⇌ R at E0 = 0;
    bulk at equilibrium, a = Fv/RT."""
    a = F_RT * v
    kb = l_over_a * a / (1 + K)
    species = (
        SpeciesSpec("A", D[0], c_T / (1 + K)),
        SpeciesSpec("B", D[1], c_T * K / (1 + K)),
        SpeciesSpec("R", D[2], 0.0),
    )
    step = ChemicalStep("reversible", ("A",), ("B",), K * kb, kb=kb, fast=fast)
    return MechanismSpec("CE", species, (ElectronTransfer("B", "R", 0.0),), (step,))


def _e0_ce(K):
    """Apparent E0' of the CE couple: E0 + (RT/F) ln[K/(1 + K)] (B's share of A + B)."""
    return math.log(K / (1 + K)) / F_RT


def _chi(spec, numerics, K, v=1.0):
    """Rudolph's normalised peak |i_p|/(F A c_T √(D a)) of a CV referred to E0', start
    E0' + 0.2 V, 500 mV down and back (Rudolph 1991, Table 2 settings)."""
    e0 = _e0_ce(K)
    wave = Waveform("CV", e0 + 0.2, e0 - 0.3, v)
    t = np.linspace(0, 1.0 / v, 2001)
    sim = engine.run(spec, PLANAR, wave, t_eval=t, numerics=numerics)
    return -sim.current.min() / (FARADAY * AREA_M2 * 1.0 * math.sqrt(1e-9 * F_RT * v))


def _fast(spec):
    """Every chemical step of spec marked fast."""
    return replace(spec, chemistry=tuple(replace(c, fast=True) for c in spec.chemistry))


# ------------------------------------------------------------------ a. the algebra
def test_shares_follow_K_and_the_lumped_species_carries_the_total_and_mean_D():
    """f_B/f_A = K; c_T = c_A + c_B; D_eff = f_A·D_A + f_B·D_B."""
    spec = _ce(3.0, 1e6, True, D=(1e-5, 5e-6, 1e-5))
    lumped = lumping.reduce(spec)
    (group,) = lumped.groups
    assert group.members == ("A", "B")
    assert group.fractions["B"] / group.fractions["A"] == pytest.approx(3.0, rel=1e-12)
    assert sum(group.fractions.values()) == pytest.approx(1.0, rel=1e-15)
    sp = {s.name: s for s in lumped.spec.species}
    assert set(sp) == {"A|B", "R"}
    assert sp["A|B"].c_mM == pytest.approx(1.0, rel=1e-15)
    assert sp["A|B"].D_cm2_s == pytest.approx(0.25 * 1e-5 + 0.75 * 5e-6, rel=1e-12)
    assert lumped.spec.chemistry == ()
    assert lumped.spec.transfers[0].E0 == pytest.approx(math.log(0.75) / F_RT, abs=1e-15)


@pytest.mark.parametrize("pH", [0.5, 3.5, 5.0, 6.5, 8.0, 9.5, 12.5])
def test_square_lumps_to_one_couple_at_the_apparent_e0(pH):
    """Both couples of the square give the closed-form E0' (Laviron 1980 eq. 30 cycle) and
    merge into one reversible couple."""
    lumped = lumping.reduce(_fast(_square(pH)).at_pH())
    (t,) = lumped.spec.transfers
    assert t.k0_cm_s is None
    assert t.E0 == pytest.approx(_apparent_E0(pH), abs=1e-9)


@pytest.mark.parametrize("pH", [2.0, 6.5, 11.0])
def test_merged_rate_constant_is_laviron_1980_eq_42a(pH):
    """α = ½: k0' = [k0_2 + k0_1·√(K1K2)]/√((1 + K1)(1 + K2)), K1 = [HOx]/[Ox] =
    10^(pKa_ox - pH), K2 = [HRed]/[Red] = 10^(pKa_red - pH) (eq. 42a, couple 1 the
    protonated one, couple 2 the unprotonated one)."""
    k_un, k_pr = 2e-3, 5e-2  # cm/s: Ox/Red and HOx/HRed
    spec = _fast(_square(pH)).with_value("ET1.k0", k_un).with_value("ET2.k0", k_pr)
    (t,) = lumping.reduce(spec.at_pH()).spec.transfers
    K1, K2 = 10 ** (SQ_PKO - pH), 10 ** (SQ_PKR - pH)
    expected = (k_un + k_pr * math.sqrt(K1 * K2)) / math.sqrt((1 + K1) * (1 + K2))
    assert t.k0_cm_s == pytest.approx(expected, rel=1e-12)
    assert t.E0 == pytest.approx(_apparent_E0(pH), abs=1e-9)


def test_lumped_butler_volmer_rates_are_the_forms_rates_times_their_shares():
    """k_f'(E) = k_f(E)·f_X and k_b'(E) = k_b(E)·f_Y exactly, at any E and α."""
    spec = _ce(0.25, 1e6, True)
    spec = replace(spec, transfers=(ElectronTransfer("B", "R", 0.1, k0_cm_s=1e-2, alpha=0.3),))
    t = lumping.reduce(spec).spec.transfers[0]
    f_b = 0.25 / 1.25

    def rates(tr, E):
        eta = F_RT * (E - tr.E0)
        return tr.k0_cm_s * math.exp(-tr.alpha * eta), tr.k0_cm_s * math.exp((1 - tr.alpha) * eta)

    for E in (-0.4, 0.0, 0.1, 0.3):
        kf, kb = rates(spec.transfers[0], E)
        kf2, kb2 = rates(t, E)
        assert kf2 == pytest.approx(kf * f_b, rel=1e-12)
        assert kb2 == pytest.approx(kb, rel=1e-12)  # R is not lumped: share 1


def test_slow_steps_on_lumped_forms_run_on_their_share():
    """A slow B → P runs at k·f_B on the lumped species; a slow A + Z → P at k·f_A."""
    spec = _ce(4.0, 1e6, True)
    spec = replace(
        spec,
        species=(*spec.species, SpeciesSpec("P", 1e-5), SpeciesSpec("Z", 1e-5, 1.0)),
        chemistry=(
            *spec.chemistry,
            ChemicalStep("first_order", ("B",), ("P",), 10.0),
            ChemicalStep("second_order", ("A", "Z"), ("P",), 1e3),
        ),
    )
    out = lumping.reduce(spec).spec.chemistry
    assert out[0].reactants == ("A|B",) and out[0].k == pytest.approx(10.0 * 0.8, rel=1e-12)
    assert out[1].reactants == ("A|B", "Z") and out[1].k == pytest.approx(1e3 * 0.2, rel=1e-12)


# ------------------------------------------------------------------ b. lumped runs
def test_lumped_ce_is_randles_sevcik_for_the_total_at_the_apparent_e0(numerics):
    """Reversible wave of c_T: χ_p = 0.4463, E_p = E0' - 28.5 mV (equal D)."""
    K = 0.25
    e0 = _e0_ce(K)
    wave = Waveform("LSV", e0 + 0.2, e0 - 0.3, 0.1)
    t = np.linspace(0, 5.0, 5001)
    sim = engine.run(_ce(K, 1e9, True, v=0.1), PLANAR, wave, t_eval=t, numerics=numerics)
    chi = -sim.current.min() / (FARADAY * AREA_M2 * math.sqrt(1e-9 * F_RT * 0.1))
    assert chi == pytest.approx(RS_CHI, rel=2e-3)
    assert _peak(sim.potential, -sim.current) == pytest.approx(e0 - 0.0285, abs=5e-4)


def test_lumped_cottrell_uses_the_total_and_the_mean_diffusion_coefficient(numerics):
    """D_A ≠ D_B: i = -F A c_T √(D_eff/(π t)), D_eff = f_A·D_A + f_B·D_B."""
    D = (1e-5, 4e-6, 1e-5)
    spec = _ce(1.0, 1e9, True, D=D)
    wave = Waveform("CA", E_step=_e0_ce(1.0) - 0.4, duration_s=2.0)
    t = np.linspace(0.2, 2.0, 10)
    sim = engine.run(spec, PLANAR, wave, t_eval=t, numerics=numerics)
    d_eff = 0.5 * (D[0] + D[1]) * 1e-4  # m²/s
    cottrell = -FARADAY * AREA_M2 * 1.0 * np.sqrt(d_eff / (math.pi * t))
    np.testing.assert_allclose(sim.current, cottrell, rtol=5e-3)


@pytest.mark.parametrize("pH", [0.5, 5.0, 6.5, 9.5])
def test_lumped_square_wave_sits_at_the_apparent_e0(pH, numerics):
    """(E_pa + E_pc)/2 of the lumped square = closed-form E0' (equal D)."""
    wave = Waveform("CV", 0.5, -0.75, 0.1)
    t = np.linspace(0, 25.0, 5001)
    sim = engine.run(_fast(_square(pH)), PLANAR, wave, t_eval=t, numerics=numerics)
    n = len(t) // 2
    E, i = sim.potential, sim.current
    mid = 0.5 * (_peak(E[:n], -i[:n]) + _peak(E[n:], i[n:]))
    assert mid == pytest.approx(_apparent_E0(pH), abs=5e-4)


def test_profiles_come_back_as_the_forms_split_by_K():
    """The run reports A and B (c_B/c_A = K), not the lumped species, and its screen."""
    K = 2.0
    e0 = _e0_ce(K)
    sim = engine.run(_ce(K, 1e9, True), PLANAR, Waveform("LSV", e0 + 0.2, e0 - 0.3, 1.0))
    assert set(sim.profiles) == {"A", "B", "R"}
    np.testing.assert_allclose(sim.profiles["B"], K * sim.profiles["A"], rtol=1e-12)
    assert sim.metadata["lumping_screen"]["screened"] is True
    assert sim.metadata["lumped"][0].startswith("A|B")


# ------------------------------------------------------------------ c. limits
def test_K_to_infinity_is_the_plain_e_mechanism(numerics):
    """K = 1e9: the lumped CE is B + e⁻ ⇌ R with c_B = c_T (E0' shift 26 nV)."""
    plain = MechanismSpec(
        "E",
        (SpeciesSpec("B", 1e-5, 1.0), SpeciesSpec("R", 1e-5)),
        (ElectronTransfer("B", "R", 0.0),),
    )
    wave = Waveform("CV", 0.2, -0.3, 1.0)
    t = np.linspace(0, 1.0, 1001)
    a = engine.run(_ce(1e9, 1e6, True), PLANAR, wave, t_eval=t, numerics=numerics)
    b = engine.run(plain, PLANAR, wave, t_eval=t, numerics=numerics)
    ip = np.max(np.abs(b.current))
    assert np.max(np.abs(a.current - b.current)) < 1e-4 * ip


def test_K_to_zero_sends_e0_down_and_the_screen_down_with_it():
    """E0' = (RT/F) ln[K/(1 + K)] → -∞ and Λ = K·√(l/a) → 0 as K → 0 at fixed l."""
    wave = Waveform("CV", 0.2, -0.3, 1.0)
    for K in (1e-2, 1e-4, 1e-6):
        spec = _ce(K, 1e6, True)
        assert lumping.reduce(spec).spec.transfers[0].E0 == pytest.approx(_e0_ce(K), abs=1e-12)
        (lam, step) = lumping.lumping_numbers(spec, wave)["ET1"]
        assert lam == pytest.approx(K * 1e3, rel=1e-9) and step == 1


# ------------------------------------------------------------------ d. the kinetic side
def test_lambda_is_rudolphs_group_and_the_time_scale_follows_the_technique():
    """Λ = K·√((k_f + k_b)/a) for a pair (Rudolph 1991 Table 2: 0.1); CA uses its duration."""
    spec = _ce(0.02, 25.0, True)
    (lam, _) = lumping.lumping_numbers(spec, Waveform("CV", 0.2, -0.3, 1.0))["ET1"]
    assert lam == pytest.approx(0.1, rel=1e-12)
    ca = Waveform("CA", E_step=-0.5, duration_s=2.0)
    assert lumping.time_scale_s(spec, ca) == 2.0
    found = lumping.screen(spec, Waveform("CV", 0.2, -0.3, 1.0))
    assert found["screened"] is False and "Rudolph" in found["warning"]
    with pytest.raises(lumping.LumpingError, match="C1"):
        lumping.check(spec, Waveform("CV", 0.2, -0.3, 1.0))
    lumping.check(_ce(0.02, 25.0 * 1e8, True), Waveform("CV", 0.2, -0.3, 1.0))  # Λ = 1000


@pytest.mark.parametrize("K, l_over_a", [(0.02, 25.0), (0.002, 2.5e3)])
def test_rudolph_1991_table_2_stays_kinetic_however_fast(K, l_over_a, numerics):
    """K·√((k_f + k_b)/a) = 0.1: I_p = 0.0788 (paper 0.07882, 0.07880), ~18 % of the
    reversible 0.4463 the lumped model would give; potential referred to E0'."""
    assert _chi(_ce(K, l_over_a, False), numerics, K) == pytest.approx(0.0788, abs=5e-4)


def test_kinetic_peak_converges_to_the_lumped_one_as_k_grows_at_fixed_K(numerics):
    """K = 0.1: the deficit falls as 1/Λ, ≈ 0.47/Λ (Nicholson–Shain CE), below 1 % at
    Λ = 100; the lumped peak is Randles–Ševčík."""
    K = 0.1
    lumped = _chi(_ce(K, 1e6, True), numerics, K)
    assert lumped == pytest.approx(RS_CHI, rel=2e-3)
    deficits = []
    for l_over_a in (1e2, 1e4, 1e6):  # Λ = 1, 10, 100
        deficits.append(1 - _chi(_ce(K, l_over_a, False), numerics, K) / lumped)
    assert deficits[0] > deficits[1] > deficits[2] > 0
    assert deficits[2] < 0.01
    # 0.47/Λ is Nicholson–Shain's working-curve slope; each engine's discretisation
    # moves the small deficit at Λ = 100 by ~0.05 % of i_p (0.53 measured on Soft Potato)
    assert deficits[1] * 10 == pytest.approx(0.47, rel=0.1)
    assert deficits[2] * 100 == pytest.approx(0.47, rel=0.2)


def test_at_fixed_lambda_the_kinetic_peak_does_not_depend_on_K(numerics):
    """Λ = 10 reached with K = 1 or K = 0.1 gives the same kinetic peak."""
    a = _chi(_ce(1.0, 1e2, False), numerics, 1.0)
    b = _chi(_ce(0.1, 1e4, False), numerics, 0.1)
    assert a == pytest.approx(b, rel=2e-3)


def test_kinetic_cottrell_with_unequal_D_converges_to_the_lumped_one():
    """D_A ≠ D_B, K = 1 fixed, k_f + k_b = 1e7 s⁻¹: the kinetic CA is the lumped D_eff
    Cottrell to within ~1/Λ(t) (native engine; Λ(0.2 s) ≈ 1.4e3)."""
    D = (1e-5, 4e-6, 1e-5)
    wave = Waveform("CA", E_step=_e0_ce(1.0) - 0.4, duration_s=2.0)
    t = np.linspace(0.2, 2.0, 10)
    num = Numerics(engine="native")
    l_over_a = 1e7 / F_RT  # v = 1 V/s in _ce: k_f + k_b = 1e7 s⁻¹
    kin = engine.run(_ce(1.0, l_over_a, False, D=D), PLANAR, wave, t_eval=t, numerics=num)
    lum = engine.run(_ce(1.0, l_over_a, True, D=D), PLANAR, wave, t_eval=t, numerics=num)
    np.testing.assert_allclose(kin.current, lum.current, rtol=2e-3)


def test_kinetic_square_agrees_with_the_lumped_one_where_screened():
    """Square at pH 5, protonation 1e7 s⁻¹ in its fast direction: Λ = 51.5 ≥ 50; the
    kinetic peak is within 1 % of the lumped one and E_1/2 within 0.3 mV (native)."""
    wave = Waveform("CV", 0.5, -0.75, 0.1)
    t = np.linspace(0, 25.0, 5001)
    num = Numerics(engine="native")
    kinetic = _square(5.0, rate=1e7)
    assert lumping.screen(_fast(kinetic).at_pH(), wave)["screened"]
    kin = engine.run(kinetic, PLANAR, wave, t_eval=t, numerics=num)
    lum = engine.run(_fast(kinetic), PLANAR, wave, t_eval=t, numerics=num)
    n = len(t) // 2
    assert kin.current[:n].min() / lum.current[:n].min() == pytest.approx(1.0, abs=0.01)

    def mid(sim):
        E, i = sim.potential, sim.current
        return 0.5 * (_peak(E[:n], -i[:n]) + _peak(E[n:], i[n:]))

    assert mid(kin) == pytest.approx(mid(lum), abs=3e-4)


# ------------------------------------------------------------------ e. refusals, plumbing
def _with(spec, **kw):
    """Copy of a spec, validated."""
    out = replace(spec, **kw)
    out.validate()
    return out


def test_what_cannot_be_lumped_is_refused_by_name():
    """Wrong kind, loop, transfer inside a group, Marcus, slow step inside a group,
    K = 0, an open cycle, unequal α."""
    ce = _ce(1.0, 1e6, True)
    with pytest.raises(ValueError, match="only reversible and protonation"):
        _with(ce, chemistry=(ChemicalStep("first_order", ("A",), ("B",), 1e6, fast=True),))
    loop = (*ce.chemistry, ChemicalStep("reversible", ("B",), ("A",), 1e6, kb=1e6, fast=True))
    with pytest.raises(ValueError, match="closed loop"):
        _with(ce, chemistry=loop)
    with pytest.raises(ValueError, match="forms of one fast equilibrium"):
        _with(ce, transfers=(*ce.transfers, ElectronTransfer("A", "B", 0.1)))
    marcus = ElectronTransfer("B", "R", 0.0, k0_cm_s=1e-2, lambda_eV=0.8)
    with pytest.raises(ValueError, match="Marcus"):
        _with(ce, transfers=(marcus,))
    with pytest.raises(ValueError, match="cannot be lumped"):
        _with(ce, chemistry=(*ce.chemistry, ChemicalStep("first_order", ("A",), ("B",), 1.0)))
    with pytest.raises(ValueError, match="k_f > 0 and k_b > 0"):
        _with(ce, chemistry=(replace(ce.chemistry[0], kb=0.0),))
    # A square of 'reversible' fast steps with K1 = K2 = 1 closes only if E0_2 = E0_1.
    sq = MechanismSpec(
        "sq",
        tuple(SpeciesSpec(n, 1e-5, 1.0 if n == "O" else 0.0) for n in ("O", "R", "HO", "HR")),
        (ElectronTransfer("O", "R", 0.0), ElectronTransfer("HO", "HR", 0.0)),
        (
            ChemicalStep("reversible", ("O",), ("HO",), 1e9, kb=1e9, fast=True),
            ChemicalStep("reversible", ("R",), ("HR",), 1e9, kb=1e9, fast=True),
        ),
    )
    sq.validate()
    with pytest.raises(ValueError, match="does not close"):
        _with(sq, transfers=(sq.transfers[0], replace(sq.transfers[1], E0=0.1)))
    bv = tuple(replace(t, k0_cm_s=1e-2) for t in sq.transfers)
    _with(sq, transfers=bv)
    with pytest.raises(ValueError, match="same α"):
        _with(sq, transfers=(bv[0], replace(bv[1], alpha=0.3)))


def test_a_lumped_step_keeps_only_its_pKa_fittable():
    """C.k and C.kb of a fast step are not fit keys; a protonation's pKa still is."""
    ce = _ce(1.0, 1e6, True)
    assert not {"C1.k", "C1.kb"} & set(ce.param_keys())
    assert {"C1.k", "C1.kb"} <= set(_ce(1.0, 1e6, False).param_keys())
    sq = _fast(_square(7.0))
    assert "C1.pKa" in sq.param_keys() and "C1.k" not in sq.param_keys()
    assert sq.at_pH().chemistry[0].fast  # the protonation becomes a fast reversible step
    assert "C1.k" not in fit.fit_keys(ce)


def test_fit_reports_lumping_outside_the_screened_regime():
    """The fit's warnings name each sweep whose fitted model fails the screen."""
    sweep = SimpleNamespace(name="s1", pH=None, wave=Waveform("CV", 0.2, -0.3, 1.0))
    assert fit._lumping_warnings(_ce(0.02, 25.0, True), [sweep])[0].startswith("s1: ")
    assert fit._lumping_warnings(_ce(0.02, 25.0, False), [sweep]) == []
    assert fit._lumping_warnings(_ce(1.0, 1e6, True), [sweep]) == []


def test_fast_flag_survives_tables_yaml_and_reaches_the_manifest():
    """Table checkbox, fit.yaml (`fast: true` only when set) and the manifest's record."""
    spec = _fast(_square(7.0))
    back, problems = tables.tables_to_spec(spec.name, *tables.spec_to_tables(spec), pH=7.0)
    assert not problems and [c.fast for c in back.chemistry] == [True, True]
    assert any("lumped as an equilibrium" in line for line in tables.describe(spec))
    text = config.mechanism_to_yaml(spec)
    assert text.count("fast: true") == 2
    assert config.mechanism_from_yaml(text) == spec
    assert "fast:" not in config.mechanism_to_yaml(_square(7.0))  # old files read as before
    man = provenance.manifest(spec, PLANAR, Waveform(), kind="simulation", numerics=Numerics())
    assert man["fast_equilibria"] == lumping.ASSUMPTIONS
    # the record must not claim a refusal the run does not make
    assert "not refused" in man["fast_equilibria"][1]
    assert [c["fast"] for c in man["parameters"]["mechanismspec"]["chemistry"]] == [True, True]


# ------------------------------------------------------------------ the slowest-mode screen
def test_a_chain_through_a_scarce_intermediate_is_screened_by_its_slowest_mode():
    """A ⇌ B (1, 1e8 s⁻¹) and B ⇌ C (1e8, 1 s⁻¹), C/R: each step's k_f + k_b is 1e8, but
    B's share is 1e-8 and A reaches C at ~1 s⁻¹; the screen uses that rate, not 1e8."""
    spec = MechanismSpec(
        "chain",
        (SpeciesSpec("A", 1e-5, 0.5), SpeciesSpec("B", 1e-5, 0.0), SpeciesSpec("C", 1e-5, 0.5),
         SpeciesSpec("R", 1e-5)),
        (ElectronTransfer("C", "R", 0.0),),
        (ChemicalStep("reversible", ("A",), ("B",), 1.0, kb=1e8, fast=True),
         ChemicalStep("reversible", ("B",), ("C",), 1e8, kb=1.0, fast=True)),
    )  # fmt: skip
    (g,) = lumping.groups(spec)
    steps = [(i + 1, c) for i, c in enumerate(spec.chemistry)]
    assert lumping._slowest_relaxation(steps, g) == pytest.approx(1.0, rel=1e-3)
    found = lumping.screen(spec, Waveform("CV", 0.2, -0.3, 1.0))
    assert found["screened"] is False
    # a pair is untouched: its only mode is k_f + k_b
    (g2,) = lumping.groups(_ce(0.5, 1e3, True))
    ce = _ce(0.5, 1e3, True)
    rate = ce.chemistry[0].k + ce.chemistry[0].kb
    assert lumping._slowest_relaxation([(1, ce.chemistry[0])], g2) == pytest.approx(rate, rel=1e-9)


def test_merged_transfers_lock_the_keys_that_would_open_their_cycle():
    """Fast 'reversible' square: moving ET1.E0 or one α alone breaks the merge, so those
    keys are not offered; a protonation square with a derived pKa keeps its E0 keys."""
    sq = MechanismSpec(
        "sq",
        tuple(SpeciesSpec(n, 1e-5, 1.0 if n == "O" else 0.0) for n in ("O", "R", "HO", "HR")),
        (ElectronTransfer("O", "R", 0.0, k0_cm_s=1e-2),
         ElectronTransfer("HO", "HR", 0.0, k0_cm_s=1e-2)),
        (ChemicalStep("reversible", ("O",), ("HO",), 1e9, kb=1e9, fast=True),
         ChemicalStep("reversible", ("R",), ("HR",), 1e9, kb=1e9, fast=True)),
    )  # fmt: skip
    keys = set(sq.param_keys())
    assert not {"ET1.E0", "ET2.E0", "ET1.alpha", "ET2.alpha"} & keys
    assert {"ET1.k0", "ET2.k0"} <= keys
    for key in keys - {"D.all"}:  # every offered key can move alone
        if key.startswith(("ET", "C")):
            sq.with_value(key, sq.get(key) * 1.01).validate()
    proto = _fast(_square(7.0))
    assert {"ET1.E0", "ET2.E0"} <= set(proto.param_keys())
    proto.with_value("ET1.E0", SQ_E1 + 0.01).validate()


def test_a_series_point_outside_the_screen_says_so():
    """Series keep the screen: a CE point at Λ = 0.1 carries the note in its status."""
    res = series.run(_ce(0.02, 25.0, True), PLANAR, Waveform("CV", 0.2, -0.4, 1.0), "D.all",
                     [1e-5], engine.run)  # fmt: skip
    assert res.table["status"].iloc[0].endswith(series.LUMPING_NOTE)
    ok = series.run(_ce(0.5, 1e9, True), PLANAR, Waveform("CV", 0.2, -0.4, 1.0), "D.all",
                    [1e-5], engine.run)  # fmt: skip
    assert series.LUMPING_NOTE not in ok.table["status"].iloc[0]


# ------------------------------------------------------------------ chains, any species order
def _chain4(rates, order=("B", "D", "A", "C")):
    """A ⇌ B ⇌ C ⇌ D, k_f = k_b = rates[i], all fast; D + e⁻ ⇌ R; species in `order`."""
    names = ("A", "B", "C", "D")
    species = tuple(SpeciesSpec(n, 1e-5, 1.0 if n == "A" else 0.0) for n in order)
    steps = tuple(
        ChemicalStep("reversible", (names[i],), (names[i + 1],), r, kb=r, fast=True)
        for i, r in enumerate(rates)
    )
    return MechanismSpec(
        "chain4", (*species, SpeciesSpec("R", 1e-5)), (ElectronTransfer("D", "R", 0.0),), steps
    )


@pytest.mark.parametrize("outer", [5e15, 1e16])
def test_slowest_mode_survives_rates_spanning_sixteen_decades(outer):
    """Outer steps at 1e16 s⁻¹, middle at 1: two halves of share ½ exchange J = ¼ s⁻¹,
    λ = J·(1/½ + 1/½) = 1 s⁻¹ (a dense eigensolve gave 2.2 or 0); the screen at a
    16 000 s step is then √(16000)/3 = 42 < 50, not screened."""
    spec = _chain4((outer, 1.0, outer))
    (g,) = lumping.groups(spec)
    steps = list(enumerate(spec.chemistry, 1))
    assert lumping._slowest_relaxation(steps, g) == pytest.approx(1.0, rel=1e-9)
    found = lumping.screen(spec, Waveform("CA", E_step=-0.5, duration_s=16000.0))
    assert found["screened"] is False
    lam = found["Lambda"]["ET1"]
    assert lam == pytest.approx(math.sqrt(16000.0) / 3, rel=1e-6)  # D's side ¼ over ¾


def test_slowest_mode_of_a_uniform_chain_is_the_path_laplacian_closed_form():
    """Four forms, unit rates: λ = 2 - 2cos(π/4) = 2 - √2."""
    spec = _chain4((1.0, 1.0, 1.0), order=("A", "B", "C", "D"))
    (g,) = lumping.groups(spec)
    lam = lumping._slowest_relaxation(list(enumerate(spec.chemistry, 1)), g)
    assert lam == pytest.approx(2 - math.sqrt(2), rel=1e-12)


def _locks_hold(spec):
    """Every offered E0, α and pKa key moves alone without breaking validation."""
    for key in spec.param_keys():
        attr = key.partition(".")[2]
        if attr in ("E0", "alpha", "pKa"):
            spec.with_value(key, spec.get(key) + (0.01 if attr != "E0" else 1e-3)).validate()


def test_a_derived_pka_frees_only_the_e0_keys_it_compensates():
    """A protonation square (pKa derived) extended by fast O ⇌ Q and R ⇌ S and a third
    couple Q/S: no offered key opens a cycle when moved alone."""
    sq = _fast(_square(7.0))
    e1 = sq.get("ET1.E0")
    spec = replace(
        sq,
        species=(*sq.species, SpeciesSpec("Q", 1e-5), SpeciesSpec("S", 1e-5)),
        transfers=(*sq.transfers, ElectronTransfer("Q", "S", e1)),
        chemistry=(
            *sq.chemistry,
            ChemicalStep("reversible", ("Ox",), ("Q",), 1e9, kb=1e9, fast=True),
            ChemicalStep("reversible", ("Red",), ("S",), 1e9, kb=1e9, fast=True),
        ),
    )
    spec.validate()
    _locks_hold(spec)
    assert "ET3.E0" not in spec.param_keys()


def test_untouched_duplicate_transfers_keep_their_keys():
    """Two O/R couples and an unrelated fast A ⇌ B: O/R is not merged, keys stay.

    Two couples between the same species close a thermodynamic cycle, so their E⁰ must
    agree (Wegscheider; echem-lab 1.x took 0 and 0.05 V) and neither E⁰ moves alone; the
    α keys stay."""
    spec = MechanismSpec(
        "dup",
        (SpeciesSpec("O", 1e-5, 1.0), SpeciesSpec("R", 1e-5), SpeciesSpec("A", 1e-5, 1.0),
         SpeciesSpec("B", 1e-5)),
        (ElectronTransfer("O", "R", 0.0, k0_cm_s=1e-2),
         ElectronTransfer("O", "R", 0.0, k0_cm_s=1e-3)),
        (ChemicalStep("reversible", ("A",), ("B",), 1e9, kb=1e9, fast=True),),
    )  # fmt: skip
    spec.validate()
    keys = set(spec.param_keys())
    assert {"ET1.alpha", "ET2.alpha"} <= keys
    assert not {"ET1.E0", "ET2.E0"} & keys
    with pytest.raises(ValueError, match="does not close"):
        replace(spec, transfers=(spec.transfers[0], replace(spec.transfers[1], E0=0.05))).validate()


def test_a_pka_that_sets_a_merged_share_is_locked():
    """O ⇌ HO fast protonation (pKa 7 given) and R ⇌ HR fast reversible (K = 1), both
    couples at E0 = 0, pH 7: moving that pKa alone opens the merge, so it is not offered."""
    spec = MechanismSpec(
        "mixed",
        tuple(SpeciesSpec(n, 1e-5, 1.0 if n == "O" else 0.0) for n in ("O", "R", "HO", "HR")),
        (ElectronTransfer("O", "R", 0.0), ElectronTransfer("HO", "HR", 0.0)),
        (ChemicalStep("protonation", ("O",), ("HO",), 1e10, pKa=7.0, fast=True),
         ChemicalStep("reversible", ("R",), ("HR",), 1e9, kb=1e9, fast=True)),
        pH=7.0,
    )  # fmt: skip
    spec.validate()
    assert "C1.pKa" not in spec.param_keys()
    _locks_hold(spec)


# ------------------------------------------------------------------ a derived pKa moved by E0
def test_an_e0_outside_the_merge_that_moves_a_derived_pka_is_locked():
    """O/R, HO/HR, O/Q, HO/Q all reversible at E0 = 0; fast O ⇌ HO (pKa derived), slow
    R ⇌ HR (pKa 7), pH 7: ET1.E0 moves the derived pKa, which sets the shares of the
    merged ET3/ET4; every offered key must still move alone."""
    spec = MechanismSpec(
        "indirect",
        tuple(SpeciesSpec(n, 1e-5, 1.0 if n == "O" else 0.0) for n in ("O", "HO", "R", "HR", "Q")),
        (ElectronTransfer("O", "R", 0.0), ElectronTransfer("HO", "HR", 0.0),
         ElectronTransfer("O", "Q", 0.0), ElectronTransfer("HO", "Q", 0.0)),
        (ChemicalStep("protonation", ("O",), ("HO",), 1e10, fast=True),
         ChemicalStep("protonation", ("R",), ("HR",), 1e10, pKa=7.0)),
        pH=7.0,
    )  # fmt: skip
    spec.validate()
    keys = set(spec.param_keys())
    assert not {"ET1.E0", "ET2.E0"} & keys
    _locks_hold(spec)


def _slow_exact(edges, n):
    """Slowest nonzero relaxation rate of a linear network, in 60-digit decimals: the
    smallest root of det(λI + A)/λ by Newton from λ = 0 (all roots real and positive)."""
    from decimal import Decimal, localcontext

    with localcontext() as ctx:  # 60 digits here only, not for later tests
        ctx.prec = 60
        return _slow_exact_60(edges, n, Decimal)


def _slow_exact_60(edges, n, Decimal):
    """Body of _slow_exact, run inside its 60-digit context."""
    A = [[Decimal(0)] * n for _ in range(n)]
    for a, b, kf, kb in edges:
        kf, kb = Decimal(kf), Decimal(kb)
        A[a][a] -= kf
        A[b][a] += kf
        A[b][b] -= kb
        A[a][b] += kb

    def mul(X, Y):
        return [[sum(X[i][m] * Y[m][j] for m in range(n)) for j in range(n)] for i in range(n)]

    c, M = [Decimal(1)], [[Decimal(0)] * n for _ in range(n)]
    for k in range(1, n + 1):  # Faddeev–LeVerrier: det(μI - A) = Σ c_k μ^(n-k)
        M = [[v + (c[-1] if i == j else 0) for j, v in enumerate(row)]
             for i, row in enumerate(mul(A, M))]  # fmt: skip
        c.append(-sum(mul(A, M)[i][i] for i in range(n)) / k)
    coef = [c[k] * (-1) ** (n - 1 - k) for k in range(n)]  # q(λ), c_n = 0 removed
    dcoef = [coef[k] * (n - 1 - k) for k in range(n - 1)]

    def horner(cs, x):
        out = Decimal(0)
        for ck in cs:
            out = out * x + ck
        return out

    lam = Decimal(0)
    for _ in range(300):
        lam -= horner(coef, lam) / horner(dcoef, lam)
    return float(lam)


@pytest.mark.parametrize("order", [("A", "B", "C", "D"), ("D", "C", "B", "A")])
def test_slow_mode_is_exact_and_independent_of_species_order(order):
    """A ⇌ B (1e10, 1e-6), B ⇌ C and C ⇌ D (1e10, 1e10): λ = 9.99999993e9 s⁻¹ in either
    species order (a rooted inverse gave 6.96e9 in one of them), so a 1.1 µs step is
    screened (Λ = 52.4), not warned (43.7)."""
    species = tuple(SpeciesSpec(n, 1e-5, 1.0 if n == "A" else 0.0) for n in order)
    spec = MechanismSpec(
        "chain",
        (*species, SpeciesSpec("R", 1e-5)),
        (ElectronTransfer("D", "R", 0.0),),
        (ChemicalStep("reversible", ("A",), ("B",), 1e10, kb=1e-6, fast=True),
         ChemicalStep("reversible", ("B",), ("C",), 1e10, kb=1e10, fast=True),
         ChemicalStep("reversible", ("C",), ("D",), 1e10, kb=1e10, fast=True)),
    )  # fmt: skip
    import decimal

    prec = decimal.getcontext().prec
    exact = _slow_exact([(0, 1, 1e10, 1e-6), (1, 2, 1e10, 1e10), (2, 3, 1e10, 1e10)], 4)
    assert decimal.getcontext().prec == prec  # the reference leaves the context alone
    assert exact == pytest.approx(9.99999993e9, rel=1e-9)
    (g,) = lumping.groups(spec)
    lam = lumping._slowest_relaxation(list(enumerate(spec.chemistry, 1)), g)
    assert lam == pytest.approx(exact, rel=1e-12)
    found = lumping.screen(spec, Waveform("CA", E_step=-0.5, duration_s=1.1e-6))
    assert found["screened"] is True
    assert found["Lambda"]["ET1"] == pytest.approx(52.44, abs=0.01)
