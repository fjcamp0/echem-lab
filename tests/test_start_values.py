"""Suggested fit start values from the peak diagnostics: each mapping against its
closed form (E₁/₂ = E⁰′ for equal D, Randles–Ševčík, Q = nFAΓ, Nicholson's ψ), the pH
reference, flagged rows suggesting nothing, and the models that are not mapped."""

import math
from dataclasses import replace
from pathlib import Path

import pytest

from echemlab import fit, io, peaks
from echemlab import start_values as sv
from echemlab.mechanism import TEMPLATES, ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.mixed import MixedModel
from echemlab.params import Chemistry, Electrode, Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel, SurfaceSquare

PLANAR = Electrode(geometry="planar", area_mm2=7.07)
A_CM2 = 0.0707
T = 298.15
F_RT = FARADAY / (GAS_CONSTANT * T)


def rs_ip(v, D=6.5e-6, n=1, c_mM=1.0, sign=-1.0):
    """Randles–Ševčík reversible peak current (A), Bard et al., 2022, eq. 7.2.20, p. 316."""
    return sign * 0.4463 * n * FARADAY * A_CM2 * c_mM * 1e-6 * math.sqrt(n * F_RT * v * D)


def row(v=0.1, e_half=0.22, dEp=0.058, ip=None, **extra):
    """A clean first-cycle, wave-1 peak row as peaks.measure_waves gives it."""
    out = {"source": "data", "file": f"f_{v:g}.txt", "v_Vs": v, "wave": 1, "status": "ok",
           "f_status": "ok", "r_status": "ok", "pairing": "paired", "E_half_V": e_half,
           "dEp_V": dEp, "f_Ip_A": rs_ip(v) if ip is None else ip}  # fmt: skip
    out.update(extra)
    return out


def chem(**kw):
    """A simple E couple, reduction first."""
    base = dict(E0=0.0, D_ox_cm2_s=7e-6, D_red_cm2_s=7e-6, c_ox_mM=1.0, c_red_mM=0.0,
                kinetics="butler_volmer", k0_cm_s=1e-2)  # fmt: skip
    return Chemistry(**{**base, **kw})


def by_key(rows):
    """Suggestions by fit key."""
    return {s.key: s for s in rows}


def test_e0_is_the_median_e_half_for_equal_d():
    """E₁/₂ = E⁰′ for a reversible E with equal D: the median of the files."""
    rows = [row(0.05, 0.219), row(0.1, 0.221), row(0.2, 0.220)]
    s = by_key(sv.suggest(chem(), PLANAR, rows))
    assert s["E0"].value == pytest.approx(0.220, abs=1e-12)
    assert "median E₁/₂ of 3 files" in s["E0"].source


def test_e0_takes_the_diffusion_correction_with_the_d_that_will_apply():
    """E₁/₂ = E⁰′ + (RT/2nF)·ln(D_R/D_O): with D_R = 4·D_O, E⁰′ = E₁/₂ - (RT/F)·ln 2.
    If the D row is applied too (D_O = D_R), the correction vanishes."""
    m = chem(D_ox_cm2_s=2e-6, D_red_cm2_s=8e-6)
    rows = [row(0.2, 0.2, ip=0.0)]  # no I_p: no D row
    s = by_key(sv.suggest(m, PLANAR, rows))
    assert s["E0"].value == pytest.approx(0.2 - math.log(2) / F_RT, abs=1e-12)
    rows = [row(v, 0.2) for v in (0.05, 0.1, 0.2)]
    with_d = by_key(sv.suggest(m, PLANAR, rows, d_applied=True))
    without = by_key(sv.suggest(m, PLANAR, rows, d_applied=False))
    assert with_d["E0"].value == pytest.approx(0.2, abs=1e-12)
    assert without["E0"].value == pytest.approx(0.2 - math.log(2) / F_RT, abs=1e-12)
    applied = sv.resolve(m, PLANAR, rows, None, {"E0"})  # D left unticked
    assert [x.key for x in applied] == ["E0"]
    assert applied[0].value == pytest.approx(without["E0"].value)


def test_d_by_randles_sevcik_recovers_the_closed_form_value():
    """I_p = 0.4463·nFAC·(nFvD/RT)^½ over five rates gives D back."""
    rows = [row(v) for v in (0.02, 0.05, 0.1, 0.2, 0.5)]
    s = by_key(sv.suggest(chem(), PLANAR, rows))
    assert s["D_cm2_s"].value == pytest.approx(6.5e-6, rel=1e-3)  # 0.4463 rounds the constant
    assert "c_Ox = 1 mM" in s["D_cm2_s"].source and len(s["D_cm2_s"].files) == 5


def test_d_from_an_oxidation_uses_c_red_and_n():
    """An anodic forward peak consumes Red: c_Red and n = 2 enter the inversion."""
    m = chem(c_ox_mM=0.0, c_red_mM=2.0, n=2)
    rows = [row(v, dEp=0.029, ip=rs_ip(v, D=3e-6, n=2, c_mM=2.0, sign=1.0)) for v in (0.1, 0.4)]
    s = by_key(sv.suggest(m, PLANAR, rows))
    assert s["D_cm2_s"].value == pytest.approx(3e-6, rel=1e-3)
    assert "c_Red" in s["D_cm2_s"].source


def test_d_needs_near_reversible_rows_at_two_rates_and_a_bulk_species():
    """No D from slow kinetics, one rate, no bulk reactant, a sphere or an EC."""
    slow = [row(v, dEp=0.12) for v in (0.1, 0.2)]
    assert by_key(sv.suggest(chem(), PLANAR, slow))["D_cm2_s"].value is None
    one = [row(0.1), row(0.5, dEp=0.15)]
    s = by_key(sv.suggest(chem(), PLANAR, one))["D_cm2_s"]
    assert s.value is None and "only one scan rate" in s.source
    s = by_key(sv.suggest(chem(c_ox_mM=0.0, c_red_mM=1.0), PLANAR,
                          [row(0.1), row(0.2)]))["D_cm2_s"]  # fmt: skip
    assert s.value is None and "c_Ox = 0" in s.source
    # never on a non-planar electrode, never for EC
    disc = Electrode(geometry="sphere", radius_um=5.0)
    assert by_key(sv.suggest(chem(), disc, [row(0.1), row(0.2)]))["D_cm2_s"].value is None
    assert "D_cm2_s" not in by_key(sv.suggest(chem(mechanism="EC"), PLANAR, [row(0.1)]))


def test_flagged_rows_suggest_nothing_and_say_why():
    """A warned baseline, an ambiguous pair or a missing peak suggest nothing."""
    flagged = [
        row(0.1, f_warning="peak next to a window"),
        row(0.2, pairing="ambiguous: another peak in the forward sweep's range"),
        row(0.5, status="no peak"),
    ]
    s = sv.suggest(chem(), PLANAR, flagged)
    assert len(s) == 1 and s[0].value is None
    assert "suspect forward baseline" in s[0].source and "ambiguous" in s[0].source
    assert "no peak" in s[0].source
    # fitted curves, later cycles and other waves are not read, and not reported either
    other = [row(0.1, source="fit"), row(0.2, cycle=2), row(0.5, wave=2)]
    assert sv.split_rows(other) == ([], [])


def test_pH_dependent_single_transfer_refers_e0_to_pH_ref():
    """E⁰′(pH) = E⁰ - 59.16 mV·(m/n)·(pH - pH_ref) (MechanismSpec.at_pH), inverted per file."""
    spec = MechanismSpec(
        name="2e2H", species=(SpeciesSpec("O", 7e-6, 1.0), SpeciesSpec("R", 7e-6)),
        transfers=(ElectronTransfer("O", "R", 0.5, n=2, protons=2),), pH=7.0, pH_ref=0.0,
    )  # fmt: skip
    rows = []
    for pH in (5.0, 7.0, 9.0):
        e_app = spec.at_pH(pH).transfers[0].E0
        rows.append(row(0.1, e_app, pH=pH, file=f"pH{pH}.txt"))
    s = by_key(sv.suggest(spec, PLANAR, rows))
    assert s["ET1.E0"].value == pytest.approx(0.5, abs=1e-12)
    assert "pH_ref = 0" in s["ET1.E0"].source


def test_models_with_several_transfers_or_squares_are_not_mapped():
    """ECE, squares, surface chains and mixed models: no E⁰, and why."""
    for spec in (TEMPLATES["ECE"](), TEMPLATES["Square scheme (1e⁻/1H⁺)"]()):
        s = sv.suggest(spec, PLANAR, [row()])
        assert len(s) == 1 and s[0].value is None and "not mapped" in s[0].source
    chain = SurfaceModel(couples=(SurfaceCouple(E0=0.1), SurfaceCouple(E0=0.4)))
    assert sv.suggest(chain, PLANAR, [row()])[0].value is None
    square = SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=10.0),),
                          square=SurfaceSquare(ks_s=10.0, kH_ox=1e10, kH_red=1e10))  # fmt: skip
    assert "square" in sv.suggest(square, PLANAR, [row()])[0].source
    mixed = MixedModel.__new__(MixedModel)  # the kind alone decides
    assert "mixed" in sv.suggest(mixed, PLANAR, [row()])[0].source


def test_gamma_is_q_over_nfa_when_the_charges_balance():
    """Q = nFAΓ on a layer whose charges balance; not on a finite film."""
    layer = SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=10.0, n=1),))
    gamma = 2e-10
    q = FARADAY * A_CM2 * gamma
    rows = [row(v, 0.1, 0.01, ip=1e-6, f_Q_C=q, r_Q_C=-q * 0.97) for v in (0.1, 1.0)]
    s = by_key(sv.suggest(layer, PLANAR, rows))
    assert s["S.Gamma"].value == pytest.approx(gamma, rel=1e-12)
    assert s["ET1.E0"].value == pytest.approx(0.1)
    assert "D_cm2_s" not in s and "k0_cm_s" not in s
    unbalanced = [row(0.1, 0.1, 0.01, f_Q_C=q, r_Q_C=-0.5 * q)]
    assert by_key(sv.suggest(layer, PLANAR, unbalanced))["S.Gamma"].value is None
    film = SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=10.0),), tau_film_s=1.0)
    assert by_key(sv.suggest(film, PLANAR, rows))["S.Gamma"].value is None


def test_k0_from_psi_is_nicholsons_definition_and_bounds_suggest_nothing():
    """ψ = γ^α·k⁰/(πD_O·nFv/RT)^½ inverted; a bound alone, or a mean below a bound, gives none."""
    psi, v = 0.5, 0.1
    k0 = sv.k0_from_psi(psi, v, 1, 0.5, 6.5e-6, 6.5e-6)
    assert k0 == pytest.approx(psi * math.sqrt(math.pi * 6.5e-6 * F_RT * v))
    m = chem(D_ox_cm2_s=6.5e-6, D_red_cm2_s=6.5e-6)
    rows = [row(0.1, ip=0.0)]  # no D row: the sidebar D applies
    est = [{"file": "f_0.1.txt", "v": v, "status": "ok", "psi": psi}]
    assert by_key(sv.suggest(m, PLANAR, rows, est))["k0_cm_s"].value == pytest.approx(k0)
    bound = [{"file": "f_0.1.txt", "v": v, "status": "lower bound", "psi": 20.0}]
    s = by_key(sv.suggest(m, PLANAR, rows, bound))["k0_cm_s"]
    assert s.value is None and "lower bound" in s.source
    clash = est + [{"file": "g.txt", "v": v, "status": "lower bound", "psi": 5.0}]
    s = by_key(sv.suggest(m, PLANAR, rows, clash))["k0_cm_s"]
    assert s.value is None and "conflict" in s.source
    s = by_key(sv.suggest(m, PLANAR, rows, None))["k0_cm_s"]
    assert s.value is None and "Read k⁰" in s.source
    # Nernstian and Marcus kinetics: no k⁰ row
    assert "k0_cm_s" not in by_key(sv.suggest(chem(kinetics="nernst"), PLANAR, rows, est))


def test_k0_uses_the_suggested_d_when_it_is_applied():
    """k⁰ ∝ D_O^½ at fixed ψ: the applied D changes it by that ratio."""
    m = chem(D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5)
    rows = [row(v) for v in (0.05, 0.1, 0.2)]  # D row = 6.5e-6
    est = [{"file": r["file"], "v": r["v_Vs"], "status": "ok", "psi": 0.5} for r in rows]
    with_d = by_key(sv.suggest(m, PLANAR, rows, est, d_applied=True))
    without = by_key(sv.suggest(m, PLANAR, rows, est, d_applied=False))
    ratio = with_d["k0_cm_s"].value / without["k0_cm_s"].value
    assert ratio == pytest.approx(math.sqrt(with_d["D_cm2_s"].value / 1e-5), rel=1e-9)


def test_current_value_and_record():
    """The current start of a key, and the record an applied row leaves."""
    m = chem(E0=0.1, k0_cm_s=2e-3)
    assert sv.current_value(m, "E0") == 0.1 and sv.current_value(m, "k0_cm_s") == 2e-3
    layer = SurfaceModel(couples=(SurfaceCouple(E0=0.3, ks_s=10.0),))
    assert sv.current_value(layer, "ET1.E0") == pytest.approx(0.3)
    s = sv.Suggestion("E⁰ (V)", "E0", 0.2, "median", files=["a"])
    assert s.record() == {"parameter": "E⁰ (V)", "key": "E0", "value": 0.2,
                          "source": "median", "files": ["a"]}  # fmt: skip


def test_builder_single_transfer_takes_its_species_d_correction():
    """A builder couple with D_R = 4·D_O gets the same E⁰ as the simple one."""
    spec = MechanismSpec(
        name="E", species=(SpeciesSpec("O", 2e-6, 1.0), SpeciesSpec("R", 8e-6)),
        transfers=(ElectronTransfer("O", "R", 0.0),),
    )  # fmt: skip
    s = by_key(sv.suggest(spec, PLANAR, [row(0.1, 0.2)]))
    assert s["ET1.E0"].value == pytest.approx(0.2 - math.log(2) / F_RT, abs=1e-12)
    assert sv.current_value(chem(), "ET1.E0") is None  # another kind's key: no KeyError


SERIES = Path(__file__).resolve().parents[1] / "examples" / "synthetic_scan_rate_series"
TRUTH = {"E0": 0.22, "k0_cm_s": 3.0e-3, "D_cm2_s": 6.5e-6}  # examples/.../README.md


@pytest.mark.slow
def test_suggested_start_fits_the_example_in_fewer_rounds_than_a_bad_start():
    """Task validation: E⁰ off by 200 mV and k⁰ two decades off; the suggested start (E⁰ from
    E₁/₂, k⁰ from ΔE_p on the working curve) reaches the README's values in fewer simulation
    rounds than the bad start."""
    sweeps, rows, wins = [], [], {}
    for name in ("ferro_50mVs.txt", "ferro_500mVs.txt"):
        raw = (SERIES / name).read_bytes()
        df = io.read_numeric_table(raw)
        E, i = df.iloc[:, 0].to_numpy(float), df.iloc[:, 1].to_numpy(float) * 1e-6
        rate, _ = io.detect_scan_rate(raw, name, None, E)
        wave = Waveform(technique="CV", E_start=0.6, E_vertex=-0.2, scan_rate_V_s=rate)
        sweeps.append(fit.Sweep(name, E, i, wave))
        r = peaks.measure_waves(E, i, rate, [peaks.BaselineSpec()])[0]
        rows.append({**r, "source": "data", "file": name})
        wins[name] = (0.6, -0.2, None)
    bad = chem(E0=0.02, k0_cm_s=3e-5, D_ox_cm2_s=6.5e-6, D_red_cm2_s=6.5e-6)
    est = sv.rate_estimates(bad, sv.split_rows(rows)[0], wins)
    picked = sv.resolve(bad, PLANAR, rows, est, {"E0", "k0_cm_s"})
    s = {x.key: x.value for x in picked}
    assert s["E0"] == pytest.approx(0.22, abs=0.01)
    assert s["k0_cm_s"] == pytest.approx(3e-3, rel=0.3)
    good = replace(bad, E0=s["E0"], k0_cm_s=s["k0_cm_s"])
    names = ["E0", "k0_cm_s", "D_cm2_s", "Cdl_uF"]
    out_good = fit.fit_sweeps(sweeps, good, PLANAR, names, max_evaluations=80, workers=1)
    out_bad = fit.fit_sweeps(sweeps, bad, PLANAR, names, max_evaluations=80, workers=1)
    assert out_good.values["E0"] == pytest.approx(TRUTH["E0"], abs=2e-3)
    for key in ("k0_cm_s", "D_cm2_s"):
        assert out_good.values[key] == pytest.approx(TRUTH[key], rel=0.05), key
    assert out_good.n_evaluations < out_bad.n_evaluations


def test_pH_dependent_transfer_against_rhe_does_not_count_the_frame_twice():
    """Integration: vs RHE the per-file slope is 59.16 mV·(m/n - 1), not m/n."""
    for n, m in ((1, 1), (2, 1), (1, 0)):  # (1, 0): no pH dependence, a fixed RHE frame
        spec = MechanismSpec(
            name="rhe", species=(SpeciesSpec("O", 7e-6, 1.0), SpeciesSpec("R", 7e-6)),
            transfers=(ElectronTransfer("O", "R", 0.5, n=n, protons=m),), pH=7.0,
            pH_ref=2.0, reference="RHE",
        )  # fmt: skip
        rows = []
        for pH in (3.0, 7.0, 11.0):
            e_app = spec.at_pH(pH).transfers[0].E0
            if (n, m) == (1, 1):
                assert e_app == pytest.approx(0.5, abs=1e-12)  # 1H⁺/1e⁻ stays put vs RHE
            rows.append(row(0.1, e_app, pH=pH, file=f"pH{pH}.txt"))
        s = by_key(sv.suggest(spec, PLANAR, rows))
        assert s["ET1.E0"].value == pytest.approx(0.5, abs=1e-12), (n, m)
        if (n, m) == (2, 1):
            assert "against RHE" in s["ET1.E0"].source


@pytest.mark.parametrize(
    "w, m_or_lam",
    [(0.1, 0.5), pytest.param(20.0, 1.0, marks=pytest.mark.slow), (1.0, 1.0)],
    ids=["thin", "thick", "crossover"],
)
def test_film_ks_comes_from_one_limiting_working_curve_or_nothing(w, m_or_lam):
    """A kinetic film's k_s from ΔE_p only where one working curve holds at the start
    τ: Laviron at w ≤ 0.3 (m = k_s/nfv), Nicholson at w ≥ 7.8 (k_s = ψ√π·√(nfv/τ)); in the
    crossover nothing. The simulated film's own k_s comes back within 10 %."""
    from echemlab import surface

    v = 0.1
    nfv = F_RT * v
    tau = w / nfv
    ks = m_or_lam * nfv if w < 1 else m_or_lam * math.sqrt(w) / tau
    film = SurfaceModel(couples=(SurfaceCouple(E0=0.2, ks_s=ks),), Gamma_mol_cm2=1e-9,
                        tau_film_s=tau)  # fmt: skip
    wave = Waveform("CV", -0.3, 0.7, v)
    res = surface.simulate(film, 1e-6, wave, points_per_volt=4000)
    half = len(res.time) // 2
    ea = res.potential[int(res.current[:half].argmax())]
    ec = res.potential[half + int(res.current[half:].argmin())]
    r = row(v, 0.5 * (ea + ec), ea - ec, file="film.txt")
    est = sv.rate_estimates(film, [r], {"film.txt": (-0.3, 0.7, None)})
    s = by_key(sv.suggest(film, PLANAR, [r], est))
    if w == 1.0:
        assert s["ET1.ks"].value is None and "crossover" in s["ET1.ks"].source
    else:
        assert s["ET1.ks"].value == pytest.approx(ks, rel=0.1)
        assert "film: Laviron" in s["ET1.ks"].source
    assert s["S.Gamma"].value is None  # a film's charge is not Γ


# Aoki et al.'s w ≤ 0.3 / w ≥ 7.8 limits are for a REVERSIBLE film's forward
# peak. With Butler–Volmer kinetics the wave is wider and lasts longer, and ΔE_p also needs
# the reverse peak, read after the switch has drained part of the film.
FILM_WAVE = Waveform("CV", -0.3, 0.7, 0.1)


def _film_dep(w: float | None, ks: float) -> float:
    """ΔE_p (V) of one BV couple in a film at w = nfvτ (None: a diffusionless layer)."""
    from echemlab import surface

    tau = None if w is None else w / (F_RT * FILM_WAVE.scan_rate_V_s)
    film = SurfaceModel(couples=(SurfaceCouple(E0=0.2, ks_s=ks),), Gamma_mol_cm2=1e-9,
                        tau_film_s=tau)  # fmt: skip
    res = surface.simulate(film, 1e-6, FILM_WAVE, points_per_volt=4000)
    half = len(res.time) // 2
    return float(res.potential[int(res.current[:half].argmax())]
                 - res.potential[half + int(res.current[half:].argmin())])  # fmt: skip


def test_thin_film_limit_holds_for_slow_kinetics_only():
    """Thin side: at w = 0.3 the film's ΔE_p equals the diffusionless layer's (same k_s)
    within 1 mV for m = k_s/nfv = 0.1, but transport adds 3-5 mV once m ≥ 1, where
    Laviron's working curve then underestimates k_s (10 % at m = 1, 27 % at m = 3,
    58 % at m = 10: observed; manual ch. 11 §11.6)."""
    nfv = F_RT * FILM_WAVE.scan_rate_V_s
    gap = {m: _film_dep(0.3, m * nfv) - _film_dep(None, m * nfv) for m in (0.1, 1.0)}
    assert abs(gap[0.1]) <= 1e-3
    assert 3e-3 <= gap[1.0] <= 6e-3


def test_thick_film_limit_needs_a_thicker_film_with_kinetics():
    """Thick side: at ψ = 1 a film at w = 7.8 gives a ΔE_p 6.5 mV BELOW the
    semi-infinite one (the reverse sweep finds the film drained), while at w = 20 it is
    within 2 mV. Same switch (0.5 V past E⁰′), same ψ = k_s/√(π·nfv/τ)."""
    from echemlab import engine

    nfv, D = F_RT * FILM_WAVE.scan_rate_V_s, 1e-5
    c = Chemistry(
        E0=0.2,
        D_ox_cm2_s=D,
        D_red_cm2_s=D,
        c_ox_mM=0.0,
        c_red_mM=1.0,
        kinetics="butler_volmer",
        k0_cm_s=math.sqrt(math.pi * D * nfv),
        alpha=0.5,
    )
    r = engine.run(c, Electrode(), FILM_WAVE)
    half = len(r.time) // 2
    semi = float(r.potential[int(r.current[:half].argmax())]
                 - r.potential[half + int(r.current[half:].argmin())])  # fmt: skip
    ks = {w: math.sqrt(math.pi * nfv / (w / nfv)) for w in (7.8, 20.0)}  # ψ = 1
    assert _film_dep(7.8, ks[7.8]) < semi - 5e-3
    assert _film_dep(20.0, ks[20.0]) == pytest.approx(semi, abs=2e-3)


@pytest.mark.slow
@pytest.mark.parametrize(
    "w, param, lo, hi",
    [(0.3, 0.1, 0.98, 1.02), (0.3, 1.0, 0.85, 0.95), (7.8, 0.3, 1.10, 1.20),
     (7.8, 1.0, 1.30, 1.50), (20.0, 1.0, 0.90, 1.00)],
    ids=["thin-m0.1", "thin-m1", "thick7.8-psi0.3", "thick7.8-psi1", "thick20-psi1"],
)  # fmt: skip
def test_film_ks_error_at_the_aoki_limits_with_finite_kinetics(w, param, lo, hi, monkeypatch):
    """The k_s the start values read from a kinetic film at the limits, over the true
    one (param = m at w = 0.3, ψ above). These ranges are what ch. 11 reports. At w = 7.8 the
    reading is taken with Aoki's threshold put back: a kinetic film there now reads
    nothing (see the next test); these numbers are why."""
    from echemlab import surface

    monkeypatch.setattr(sv, "FILM_THICK_W", sv.FILM_THICK_W_FAST)

    nfv = F_RT * FILM_WAVE.scan_rate_V_s
    tau = w / nfv
    ks = param * nfv if w < 1 else param * math.sqrt(math.pi * nfv / tau)
    film = SurfaceModel(couples=(SurfaceCouple(E0=0.2, ks_s=ks),), Gamma_mol_cm2=1e-9,
                        tau_film_s=tau)  # fmt: skip
    res = surface.simulate(film, 1e-6, FILM_WAVE, points_per_volt=4000)
    half = len(res.time) // 2
    ea = res.potential[int(res.current[:half].argmax())]
    ec = res.potential[half + int(res.current[half:].argmin())]
    r = row(0.1, 0.5 * (ea + ec), ea - ec, file="film.txt")
    est = sv.rate_estimates(film, [r], {"film.txt": (-0.3, 0.7, None)})
    s = by_key(sv.suggest(film, PLANAR, [r], est))
    assert lo <= s["ET1.ks"].value / ks <= hi


@pytest.mark.parametrize("dep_mV, kept", [(57.8, True), (90.0, False)], ids=["fast", "kinetic"])
def test_thick_film_threshold_is_20_for_kinetic_films_and_7_8_for_fast_ones(dep_mV, kept):
    """Between Aoki's w = 7.8 and 20 a film whose
    ΔE_p is near reversible (fast kinetics, where Aoki's limit holds) keeps its Nicholson
    reading, a lower bound; a kinetic ΔE_p (k_s 13-41 % high there) gives nothing and says
    why. From w = 20 the kinetic ΔE_p is read; below 7.8 neither is."""
    assert (sv.FILM_THICK_W_FAST, sv.FILM_THICK_W) == (7.8, 20.0)
    v = 0.1
    nfv = F_RT * v

    def reading(w):
        film = SurfaceModel(couples=(SurfaceCouple(E0=0.2, ks_s=1.0),), Gamma_mol_cm2=1e-9,
                            tau_film_s=w / nfv)  # fmt: skip
        return sv._film_rate_estimate(film, "f.txt", v, dep_mV * 1e-3, -0.3, 0.7, None, 0.2)

    mid, thick, below = reading(10.0), reading(20.0), reading(5.0)
    assert "crossover" in below["status"] and math.isnan(below["k_s"])
    assert thick["film"].endswith("Nicholson")
    if kept:
        assert mid["status"] == "lower bound" and mid["film"].endswith("Nicholson")
    else:
        assert thick["status"] == "ok" and math.isfinite(thick["k_s"])
        assert math.isnan(mid["k_s"]) and "kinetic film needs w ≥ 20" in mid["status"]


def test_cached_rate_readings_follow_the_film_tau():
    """A film's reading depends on τ (which working curve, and k_s ∝
    τ^-½ in the thick limit), so the app's cache signature changes with τ."""
    from app_parts.start_panel import _signature

    film = SurfaceModel(couples=(SurfaceCouple(ks_s=1.0),), tau_film_s=0.1)
    rows, wins = [row(0.1, 0.2, 0.08)], {"f_0.1.txt": (-0.3, 0.7, None)}
    assert _signature(film, rows, wins) != _signature(replace(film, tau_film_s=1.0), rows, wins)
