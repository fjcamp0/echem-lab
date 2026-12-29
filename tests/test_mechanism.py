"""General mechanisms against results known in closed form, and the pH layer."""

import math
from dataclasses import replace

import numpy as np
import pytest
from _drafts import blank

from echemlab import engine, fit
from echemlab.mechanism import (
    TEMPLATES,
    ChemicalStep,
    ElectronTransfer,
    MechanismSpec,
    SpeciesSpec,
)
from echemlab.params import Electrode, Numerics, Waveform

PLANAR = Electrode(geometry="planar", area_mm2=7.07)
SLOPE = math.log(10) * 8.314462618 * 298.15 / 96485.33212  # 59.16 mV per pH


def ee(e1=0.34, e2=0.71):
    """EE template with illustrative constants filled in (test values, not literature)."""
    spec = blank(TEMPLATES["EE"]())
    for k, v in {"D.all": 1e-5, "ET1.E0": e1, "ET2.E0": e2}.items():
        spec = spec.with_value(k, v)
    return spec


def ece(k):
    """Reduction ECE: A + e ⇌ B (−0.2 V), B → C (k), C + e ⇌ D (+0.2 V)."""
    spec = blank(TEMPLATES["ECE"]())
    for key, v in {"D.all": 1e-5, "ET1.E0": -0.2, "ET2.E0": 0.2, "C1.k": k}.items():
        spec = spec.with_value(key, v)
    return spec


def test_templates_list_what_is_missing():
    """An empty draft of each template: validate names every constant to fill in."""
    for name, make in TEMPLATES.items():
        spec = blank(make())
        assert spec.missing(), name
        with pytest.raises(ValueError, match="fill in"):
            spec.validate()


def test_templates_as_shipped_are_complete():
    """Every template carries its values: nothing to fill in, and it validates."""
    for name, make in TEMPLATES.items():
        spec = make()
        assert spec.missing() == [], name
        spec.validate()


@pytest.mark.parametrize("name", list(TEMPLATES))
def test_templates_as_shipped_run(name):
    """Every template as shipped simulates on the default electrode and waveform: finite,
    non-zero current."""
    r = engine.run(TEMPLATES[name](), Electrode(), Waveform())
    assert np.isfinite(r.current).all()
    assert np.abs(r.current).max() > 0


def test_structural_errors_are_named():
    """Unknown species and wrong arity are reported with the step they belong to."""
    spec = MechanismSpec(
        "bad",
        (SpeciesSpec("A", 1e-5, 1.0), SpeciesSpec("B", 1e-5)),
        (ElectronTransfer("A", "X", 0.0),),
        (ChemicalStep("second_order", ("A",), ("B",), 1.0),),
    )
    with pytest.raises(ValueError) as exc:
        spec.validate()
    assert "ET1: unknown species 'X'" in str(exc.value)
    assert "C1 (second_order): needs 2 reactant(s)" in str(exc.value)


def test_ee_two_reversible_waves_at_e0_plus_28mV(numerics):
    """EE with well-separated E0: each anodic peak at E0 + 28.5 mV (reversible, n = 1)."""
    wave = Waveform(technique="LSV", E_start=0.0, E_vertex=1.0, scan_rate_V_s=0.1)
    sim = engine.run(ee(), PLANAR, wave, numerics=numerics)
    from scipy.signal import find_peaks

    peaks, _ = find_peaks(sim.current, prominence=1e-7)
    assert sim.potential[peaks] == pytest.approx([0.3685, 0.7385], abs=0.003)


def test_ece_fast_chemistry_doubles_steady_state_current():
    """5 µm sphere, slow LSV: plateau goes from n = 1 (k = 0) to n = 2 (fast C step)."""
    sphere = Electrode(geometry="sphere", radius_um=5.0)
    wave = Waveform(technique="LSV", E_start=0.4, E_vertex=-0.6, scan_rate_V_s=0.005)
    slow = abs(engine.run(ece(0.0), sphere, wave).current[-1])
    fast = abs(engine.run(ece(1e4), sphere, wave).current[-1])
    i_lim = 4 * math.pi * 96485.33212 * 1e-9 * 1.0 * 5e-6  # 4πnFDc·r, n = 1
    assert slow == pytest.approx(i_lim, rel=0.03)
    assert fast == pytest.approx(2 * i_lim, rel=0.03)


def test_ece_conserves_mass(numerics):
    """Total A + B + C + D never exceeds the bulk value (no Nernstian-BC leak)."""
    wave = Waveform(E_start=0.4, E_vertex=-0.6)
    sim = engine.run(ece(10.0), PLANAR, wave, numerics=numerics)
    total = sum(sim.profiles[s] for s in "ABCD")
    assert total.max() <= 1.0 + 1e-6


def _proton_coupled(pH, k=0.0, pKa=None):
    """2e⁻/2H⁺ oxidation R -> O, optional base-gated decay of O; illustrative values."""
    return MechanismSpec(
        "2e2H",
        (SpeciesSpec("R", 6e-6, 1.0), SpeciesSpec("O", 6e-6), SpeciesSpec("P", 6e-6)),
        (ElectronTransfer("O", "R", 0.75, n=2, protons=2),),
        (ChemicalStep("first_order", ("O",), ("P",), k, pKa=pKa),),
        pH=pH,
    )


def test_two_proton_two_electron_shifts_59mV_per_pH(numerics):
    """m/n = 1: the oxidation peak moves −2 × 59.16 mV from pH 5 to pH 7."""
    wave = Waveform(technique="LSV", E_start=-0.2, E_vertex=0.8, scan_rate_V_s=0.1)
    runs = [engine.run(_proton_coupled(pH), PLANAR, wave, numerics=numerics) for pH in (5.0, 7.0)]
    ep = [r.potential[np.argmax(r.current)] for r in runs]
    assert ep[1] - ep[0] == pytest.approx(-2 * SLOPE, abs=0.004)


def test_base_gated_rate_is_half_at_pKa():
    """f_base = 1/2 at pH = pKa, ~1 two units above, ~0.01 two units below."""
    for pH, f in ((9.0, 0.5), (11.0, 1 / 1.01), (7.0, 1 / 101)):
        resolved = _proton_coupled(pH, k=100.0, pKa=9.0).at_pH()
        assert resolved.chemistry[0].k == pytest.approx(100.0 * f, rel=1e-9)
    assert _proton_coupled(9.0).at_pH().transfers[0].E0 == pytest.approx(0.75 - 9 * SLOPE)


@pytest.mark.slow
def test_ph_series_fit_recovers_e0_and_pka():
    """Global fit over pH 6, 7.5, 9: E0 (at pH 0) and the gating pKa come back."""
    truth = _proton_coupled(None, k=50.0, pKa=8.0)
    wave = Waveform(technique="CV", E_start=-0.3, E_vertex=0.6, scan_rate_V_s=0.1)
    sweeps = []
    for pH in (6.0, 7.5, 9.0):
        sim = engine.run(truth, PLANAR, wave, pH=pH)
        sweeps.append(fit.Sweep(f"pH {pH}", sim.potential, sim.current, wave, pH=pH))
    guess = truth.with_value("ET1.E0", 0.70).with_value("C1.pKa", 7.0)
    out = fit.fit_sweeps(sweeps, guess, PLANAR, ["ET1.E0", "C1.pKa"])
    assert out.values["ET1.E0"] == pytest.approx(0.75, abs=0.002)
    assert out.values["C1.pKa"] == pytest.approx(8.0, abs=0.05)


def test_simple_mode_is_a_mechanism_spec():
    """E/EC/EC' through from_chemistry give the same current as before the builder."""
    from echemlab.mechanism import from_chemistry
    from echemlab.params import Chemistry

    chem = Chemistry(mechanism="EC", k_chem_s=5.0)
    a = engine.run(chem, PLANAR, Waveform())
    b = engine.run(from_chemistry(chem), PLANAR, Waveform())
    assert np.allclose(a.current, b.current)
    assert replace(chem) == chem


# ======================================== square scheme in solution (1e⁻/1H⁺)
# Illustrative constants, not literature: pKa 3.5 (HOx) and 9.5 (HRed) leave a -59 mV/pH
# region; E0' of HOx/HRed follows from the cycle (Laviron 1980 eq. 30).
SQ_E1, SQ_PKO, SQ_PKR = -0.3, 3.5, 9.5
SQ_E2 = SQ_E1 + SLOPE * (SQ_PKR - SQ_PKO)
SQUARE = "Square scheme (1e⁻/1H⁺)"


def _square(pH, rate=1e9):
    """Template filled with test values; the faster direction of each protonation runs
    at `rate` (s⁻¹): k = rate·10^min(pKa, pH), so k_f or k_b equals rate.

    "Fast equilibria" is relative: mid-way between the pKa the minority direction of a
    pair is 10^(ΔpKa/2) slower, so with one k for every pH (1e13 M⁻¹ s⁻¹ tried) the CV
    at pH 6-7 was 110-130 mV wide. Soft Potato 3.4.2 also stops converging above ~1e11
    s⁻¹ ("required step size is less than spacing between numbers"), hence ≤ 1e9.
    """
    spec = blank(TEMPLATES[SQUARE]())
    values = {"D.all": 1e-5, "ET1.E0": SQ_E1, "ET2.E0": SQ_E2,
              "C1.k": rate * 10 ** min(SQ_PKO, pH), "C2.k": rate * 10 ** min(SQ_PKR, pH),
              "C1.pKa": SQ_PKO}  # fmt: skip
    for key, v in values.items():
        spec = spec.with_value(key, v)
    return replace(spec, pH=pH)


def _apparent_E0(pH):
    """E0'(Ox/Red) + (RT/F) ln[(1 + K_HRed)/(1 + K_HOx)], K = 10^(pKa - pH)."""
    return SQ_E1 + SLOPE * math.log10((1 + 10 ** (SQ_PKR - pH)) / (1 + 10 ** (SQ_PKO - pH)))


def _peak(E, i):
    """Vertex of the parabola through the extreme sample and its neighbours."""
    k = int(np.argmax(i))
    y0, y1, y2 = i[k - 1], i[k], i[k + 1]
    shift = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return E[k] + shift * (E[k + 1] - E[k - 1]) / 2


def _midpoint(pH, numerics=Numerics()):
    """(E_pa + E_pc)/2 of a 0.1 V/s CV, sampled every 0.5 mV."""
    wave = Waveform(technique="CV", E_start=0.5, E_vertex=-0.75, scan_rate_V_s=0.1)
    t = np.linspace(0, 2 * 1.25 / 0.1, 5001)
    sim = engine.run(_square(pH), PLANAR, wave, t_eval=t, numerics=numerics)
    n = len(t) // 2
    E, i = sim.potential, sim.current
    return 0.5 * (_peak(E[:n], -i[:n]) + _peak(E[n:], i[n:]))


@pytest.mark.parametrize("pH", [0.5, 3.5, 5.0, 6.5, 8.0, 9.5, 12.5])
@pytest.mark.slow
def test_square_fast_equilibria_follow_the_apparent_e0(pH, numerics):
    """Fast protonations: E_1/2 = E0' + (RT/F) ln[(1 + K_red)/(1 + K_ox)] at any pH."""
    assert _midpoint(pH, numerics) == pytest.approx(_apparent_E0(pH), abs=0.001)


@pytest.mark.slow
def test_square_slope_is_59mV_per_pH_between_the_pKa_and_flat_outside(numerics):
    """-RT ln10/F per pH between the pKa (-59.16 mV at 25 °C, 1e⁻/1H⁺); flat outside."""
    # between pKa 3.5 and 9.5 the closed form is within 0.2 mV/pH of -59.16 mV/pH
    assert _apparent_E0(7.0) - _apparent_E0(6.0) == pytest.approx(-SLOPE, abs=2e-4)
    assert _midpoint(7.0, numerics) - _midpoint(6.0, numerics) == pytest.approx(-SLOPE, abs=0.001)
    for lo, hi in ((0.0, 1.0), (12.0, 13.0)):  # closed form: ≤ 0.2 mV/pH out there
        assert abs(_midpoint(hi, numerics) - _midpoint(lo, numerics)) < 0.001


def test_square_frozen_equilibria_give_two_independent_waves(numerics):
    """k = 0: HOx and Ox (split 1:1 at pH = pKa_ox) reduce in two reversible waves at
    E0' - 28.5 mV, the first one Randles–Ševčík for 0.5 mM; nothing at the apparent E0'."""
    from scipy.signal import find_peaks

    wave = Waveform(technique="LSV", E_start=0.5, E_vertex=-0.75, scan_rate_V_s=0.1)
    t = np.linspace(0, 1.25 / 0.1, 2501)
    sim = engine.run(_square(SQ_PKO, rate=0.0), PLANAR, wave, t_eval=t, numerics=numerics)
    peaks, _ = find_peaks(-sim.current, prominence=1e-7)
    assert sim.potential[peaks] == pytest.approx([SQ_E2 - 0.0285, SQ_E1 - 0.0285], abs=0.003)
    F, R, T, D = 96485.33212, 8.314462618, 298.15, 1e-9  # D in m²/s
    ip = 0.4463 * F * PLANAR.area_mm2 * 1e-6 * 0.5 * math.sqrt(F * 0.1 * D / (R * T))
    assert -sim.current[peaks[0]] == pytest.approx(ip, rel=0.02)


def test_square_cycle_derives_one_pka_and_refuses_an_open_one():
    """One empty pKa follows from the cycle; four given values must close it."""
    spec = _square(7.0)
    assert spec.cycle_pKa(1) == pytest.approx(SQ_PKR, abs=1e-12)
    assert "C2.pKa" not in spec.param_keys() and "C1.pKa" in spec.param_keys()
    spec.validate()
    closed = replace(spec, chemistry=(spec.chemistry[0], replace(spec.chemistry[1], pKa=SQ_PKR)))
    closed.validate()
    open_ = replace(closed, chemistry=(closed.chemistry[0], replace(closed.chemistry[1], pKa=9.0)))
    with pytest.raises(ValueError, match="does not close"):
        open_.validate()
    both = replace(spec, chemistry=(replace(spec.chemistry[0], pKa=None), spec.chemistry[1]))
    assert {"C1.pKa", "C2.pKa"} <= set(both.missing())
    # A couple that also carries the H⁺ breaks the H⁺ count of the loop: it is no
    # thermodynamic cycle (e⁻ and H⁺ counted, network.wegscheider), so nothing derives
    # the empty pKa (echem-lab 1.x refused this square by name).
    protons = replace(spec, transfers=(replace(spec.transfers[0], protons=1), spec.transfers[1]))
    with pytest.raises(ValueError, match="fill in: C2.pKa"):
        protons.validate()


def test_square_resolves_rates_and_bulk_at_the_ph():
    """k_f = k·10^-pH, k_b = k·10^-pKa; Ox + HOx total split by Henderson–Hasselbalch."""
    spec = _square(4.0).with_value("C1.k", 1e9).with_value("C2.k", 1e9)
    res = spec.at_pH()
    c1, c2 = res.chemistry
    assert c1.kind == c2.kind == "reversible"
    assert (c1.k, c1.kb) == pytest.approx((1e9 * 1e-4, 1e9 * 10**-SQ_PKO), rel=1e-12)
    assert (c2.k, c2.kb) == pytest.approx((1e9 * 1e-4, 1e9 * 10**-SQ_PKR), rel=1e-12)
    conc = {s.name: s.c_mM for s in res.species}
    assert conc["Ox"] == pytest.approx(1 / (1 + 10 ** (SQ_PKO - 4.0)), rel=1e-12)
    assert conc["Ox"] + conc["HOx"] == pytest.approx(1.0, rel=1e-12)
    assert conc["Red"] == conc["HRed"] == 0.0


def test_protonation_without_a_square_needs_its_pka():
    """An empty pKa is derived only from a square; elsewhere it is still to fill in."""
    spec = MechanismSpec(
        "acid-base",
        (SpeciesSpec("A", 1e-5, 1.0), SpeciesSpec("B", 1e-5), SpeciesSpec("HB", 1e-5)),
        (ElectronTransfer("A", "B", 0.0),),
        (ChemicalStep("protonation", ("B",), ("HB",), 1e9),),
        pH=7.0,
    )
    assert spec.missing() == ["C1.pKa"]
    replace(spec, chemistry=(replace(spec.chemistry[0], pKa=8.0),)).validate()


def test_square_survives_the_builder_tables_and_yaml():
    """Tables and YAML keep a given pKa, an empty (derived) one, and the kind."""
    from echemlab.config import mechanism_from_yaml, mechanism_to_yaml
    from echemlab.tables import describe, spec_to_tables, tables_to_spec

    spec = _square(7.0)
    back, problems = tables_to_spec(spec.name, *spec_to_tables(spec), spec.pH, spec.pH_ref)
    assert not problems
    assert back.chemistry == spec.chemistry
    assert mechanism_from_yaml(mechanism_to_yaml(spec)) == spec
    assert "(from the square)" in describe(spec)[-1]


# ------------------------------------------- the square scheme: regressions
def test_fully_given_square_does_not_offer_cycle_keys_to_the_fit():
    """Four given constants: moving one opens the cycle, so none is a fit key. With one
    pKa derived, E0 of either couple moves freely and the cycle stays closed."""
    derived = _square(7.0)
    full = replace(
        derived, chemistry=(derived.chemistry[0], replace(derived.chemistry[1], pKa=SQ_PKR))
    )
    assert not {"ET1.E0", "ET2.E0", "C1.pKa", "C2.pKa"} & set(full.param_keys())
    assert {"ET1.E0", "ET2.E0", "C1.pKa"} <= set(derived.param_keys())
    moved = derived.with_value("ET2.E0", SQ_E2 + 0.01)
    moved.validate()
    assert moved.cycle_pKa(1) == pytest.approx(SQ_PKR + 0.01 / SLOPE, abs=1e-12)


def test_extreme_ph_or_pka_is_refused_not_overflowed():
    """pH = -400 used to pass validate and overflow 10**400 in at_pH."""
    with pytest.raises(ValueError, match="pH must lie"):
        _square(-400.0).validate()
    with pytest.raises(ValueError, match="pKa must lie"):
        _square(7.0).with_value("C1.pKa", -400.0).validate()


def test_cycle_form_is_for_protonation_only():
    """'cycle' marks a derived pKa; on another kind it is reported, not applied."""
    from echemlab.tables import spec_to_tables, tables_to_spec

    sp, et, ch = spec_to_tables(TEMPLATES["Dopamine (2e⁻/2H⁺, cyclization)"]())
    ch.loc[0, "reacting form"] = "cycle"
    _, problems = tables_to_spec("x", sp, et, ch, pH=7.0)
    assert problems == ["C1: reacting form 'cycle' applies to protonation steps only"]


@pytest.mark.parametrize(
    "step",
    [
        ChemicalStep("first_order", ("O",), ("P",), -1.0),
        ChemicalStep("first_order", ("O",), ("P",), math.inf),
        ChemicalStep("reversible", ("O",), ("P",), 1.0, kb=-2.0),
    ],
    ids=["negative-k", "infinite-k", "negative-kb"],
)
def test_validate_refuses_chemical_rates_that_are_not_rates(step):
    """A first_order step with k = -1 once reached Soft Potato unchecked."""
    spec = replace(_proton_coupled(7.0), chemistry=(step,))
    with pytest.raises(ValueError, match="must be finite and ≥ 0"):
        spec.validate()


def test_validate_accepts_zero_and_unfilled_chemical_rates():
    """k = 0 (step switched off) is valid; NaN is reported as missing, not as invalid."""
    _proton_coupled(7.0).validate()  # k = 0
    nan_step = replace(
        _proton_coupled(7.0), chemistry=(ChemicalStep("first_order", ("O",), ("P",)),)
    )
    with pytest.raises(ValueError) as err:
        nan_step.validate()
    assert "C1.k" in str(err.value) and "must be finite" not in str(err.value)


# ------------------------------------------------------------------ pKa validity range
def _bounded(pKa_ox=None, pKa_red=None, pH=7.0):
    """The 2e⁻/2H⁺ couple with an optional pKa range on its transfer (test values)."""
    spec = _proton_coupled(pH)
    et = replace(spec.transfers[0], pKa_ox=pKa_ox, pKa_red=pKa_red)
    return replace(spec, transfers=(et,))


def test_pka_bounds_left_empty_change_nothing():
    """Both pKa empty: today's behaviour, no warning at any pH, and the spec is today's."""
    for pH in (-1.0, 7.0, 15.0):
        assert _bounded(pH=pH).pH_range_warnings() == []
    assert _bounded() == _proton_coupled(7.0)


def test_pka_bounds_are_never_used_in_the_calculation():
    """The range is a warning only: the resolved E⁰′ (and so the run) is the same with it."""
    for pH in (2.0, 7.0, 12.0):
        free, bounded = _bounded(pH=pH).at_pH(), _bounded(4.0, 9.0, pH).at_pH()
        assert bounded.transfers[0].E0 == free.transfers[0].E0
        bounded.validate()  # outside the range still runs: never blocks


@pytest.mark.parametrize(
    "pKa_ox, pKa_red, pH, side",
    [
        (4.0, None, 3.0, "below pKa Ox"),
        (4.0, None, 12.0, None),  # one-sided: no upper bound
        (None, 9.0, 10.0, "above pKa Red"),
        (None, 9.0, 1.0, None),  # one-sided: no lower bound
        (4.0, 9.0, 6.5, None),
        (4.0, 9.0, 3.0, "below pKa Ox"),
        (4.0, 9.0, 10.0, "above pKa Red"),
        (4.0, 9.0, 4.0, None),  # a bound itself is inside
    ],
)
def test_each_pka_bound_warns_on_its_own_side_only(pKa_ox, pKa_red, pH, side):
    """pKa Ox is a lower bound, pKa Red an upper one; the message names the range."""
    got = _bounded(pKa_ox, pKa_red, pH).pH_range_warnings()
    if side is None:
        assert got == []
    else:
        assert len(got) == 1 and got[0].startswith("ET1: linear pH dependence assumed outside")
        assert got[0].endswith(f"pH {pH:g} is {side}")


def test_an_inverted_pka_range_is_named_and_a_missing_ph_checks_nothing_else():
    """pKa Ox ≥ pKa Red: named whatever the pH; without a pH no side can be checked."""
    inverted = _bounded(9.0, 4.0, None)
    assert inverted.pH_range_warnings() == [
        "ET1: pKa Ox 9 ≥ pKa Red 4: no pH lies inside this range; check the two values"
    ]
    assert _bounded(4.0, 9.0, None).pH_range_warnings() == []
    assert len(_bounded(9.0, 4.0, 6.0).pH_range_warnings()) == 3  # inverted + both sides
    assert _bounded(4.0, 9.0, 7.0).pH_range_warnings(pH=10.0)[0].endswith("above pKa Red")


def test_a_pka_bound_that_is_not_a_number_is_a_problem():
    """A file's text or out-of-range pKa is named like any other bad value; NaN is empty."""
    assert "ET1: pKa Ox must be a number or empty, not 'x'" in _bounded("x").problems()
    assert "ET1: pKa Red must lie in [-20, 40]" in _bounded(None, 99.0).problems()
    assert not [p for p in _bounded(math.nan, math.nan).problems() if "pKa" in p]


def test_fit_warns_per_file_whose_ph_crosses_a_bound():
    """A multi-pH fit: one line per warning, naming only the files outside the range; a
    file without its own pH is checked at the mechanism's pH; a quick-form model has none."""
    from types import SimpleNamespace as Sw

    from echemlab.params import Chemistry

    sweeps = [Sw(name="a.csv", pH=3.0), Sw(name="b.csv", pH=6.0), Sw(name="c.csv", pH=None),
              Sw(name="d.csv", pH=3.0)]  # fmt: skip
    got = fit.ph_range_warnings(_bounded(4.0, 9.0, pH=10.0), sweeps)
    assert got == [
        "ET1: linear pH dependence assumed outside pKa (pKa Ox 4 – pKa Red 9): pH 3 is below "
        "pKa Ox (a.csv, d.csv)",
        "ET1: linear pH dependence assumed outside pKa (pKa Ox 4 – pKa Red 9): pH 10 is above "
        "pKa Red (c.csv)",
    ]
    assert fit.ph_range_warnings(_bounded(pH=10.0), sweeps) == []
    assert fit.ph_range_warnings(Chemistry(), sweeps) == []
