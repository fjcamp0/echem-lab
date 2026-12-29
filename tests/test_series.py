"""Parameter series: peaks against closed forms (Randles–Ševčík, Laviron), the log-log
slope that tells diffusion from a layer, the CA series against Cottrell and Shoup & Szabo,
and the refusals."""

import math
from dataclasses import replace

import numpy as np
import pytest

from echemlab import edge, engine, series, surface
from echemlab.mechanism import TEMPLATES
from echemlab.params import Chemistry, Electrode, Numerics, Waveform
from echemlab.surface import SurfaceModel, SurfaceSquare

RS = "Randles–Ševčík |ip| (reversible), A"


def surface_sim(model, electrode, wave):
    """surface.simulate with the app's signature."""
    return surface.simulate(model, engine.electrode_area_m2(electrode), wave)


def test_scan_rate_series_follows_randles_sevcik():
    """Reversible E, planar: |i_p| within 0.1 % of Randles–Ševčík, log-log slope 0.5,
    E_p,f = E⁰ - 28.5 mV, ΔE_p ≈ 57-58 mV, Nicholson ratio ≈ 1 for every scan rate."""
    chem, el, wave = Chemistry(), Electrode(), Waveform()
    res = series.run(chem, el, wave, series.SCAN_RATE, series.values(0.01, 1, 4, True),
                     engine.run)  # fmt: skip
    t = res.table
    assert (t["status"] == "ok").all()
    for v, ip in zip(t["value"], t["ip_f_A"]):
        ref = engine.reference_values(chem, el, Waveform(scan_rate_V_s=v))[RS]
        assert abs(ip) == pytest.approx(ref, rel=1e-3)
    assert (t["ip_f_A"] < 0).all() and (t["ip_r_A"] > 0).all()  # reduction first, IUPAC
    fit = series.loglog_slope(t["value"], t["ip_f_A"])
    assert fit.slope == pytest.approx(0.5, abs=2e-3) and fit.r2 > 0.99999
    assert np.allclose(t["Ep_f_V"], -0.0285, atol=1e-3)  # 1.109 RT/F below E⁰
    assert np.allclose(t["dEp_V"], 0.0575, atol=1.5e-3)
    assert np.allclose(t["ratio"], 1.0, atol=0.04)
    line = series.line_fit(np.sqrt(t["value"]), t["ip_f_A"].abs())
    assert line.r2 > 0.99999 and abs(line.intercept) < 1e-3 * t["ip_f_A"].abs().max()


def test_concentration_series_is_linear_through_zero():
    """|i_p| ∝ c: doubling the concentration doubles the peak."""
    res = series.run(Chemistry(), Electrode(), Waveform(), "P.c_ox_mM", [0.5, 1.0, 2.0],
                     engine.run)  # fmt: skip
    ip = res.table["ip_f_A"].abs().to_numpy()
    assert ip[1] / ip[0] == pytest.approx(2, rel=1e-4)  # solver rtol 1e-6
    assert ip[2] / ip[1] == pytest.approx(2, rel=1e-4)  # solver rtol 1e-6
    fit = series.line_fit(res.table["value"], ip)
    assert abs(fit.intercept) < 1e-4 * ip.max()


def test_surface_layer_peak_is_linear_in_scan_rate():
    """Reversible Langmuir layer: |i_p| = n²F²vAΓ/4RT, slope 1, ΔE_p = 0, ratio 1."""
    model, el = SurfaceModel(), Electrode()
    wave = Waveform(E_start=-0.3, E_vertex=0.3)
    res = series.run(model, el, wave, series.SCAN_RATE, [0.01, 0.1, 1.0], surface_sim)
    t = res.table
    f = surface.FARADAY / (surface.GAS_CONSTANT * model.T_K)
    area = engine.electrode_area_m2(el)
    gamma = model.Gamma_mol_cm2 * surface.MOL_CM2_TO_MOL_M2
    for v, ip in zip(t["value"], t["ip_f_A"]):
        assert ip == pytest.approx(surface.FARADAY * f * v * area * gamma / 4, rel=1e-3)
    assert series.loglog_slope(t["value"], t["ip_f_A"]).slope == pytest.approx(1, abs=1e-6)
    assert np.allclose(t["dEp_V"], 0, atol=1e-4)
    assert np.allclose(t["ratio"], 1, atol=1e-4)
    assert res.baseline == "zero"


def test_surface_references_gives_the_reversible_layer_peak_only_where_it_applies():
    """simulate_tab.surface_references itself. i_p = n²F²vAΓ/4RT (Laviron 1974, eqs. 13
    and 15 at G = 0; Brown and Anson 1977, eq. 3), by hand and against the simulated peak;
    with n = 2 it scales as n²; behind R_u or on a finite film the peak check is withheld,
    and the complete-conversion charge ΣnFAΓ is always given."""
    from app_parts.simulate_tab import surface_references

    peak, charge = "Peak current, n²F²vAΓ/4RT (A)", "Complete conversion, ΣnFAΓ (C)"
    model, el, wave = SurfaceModel(), Electrode(), Waveform(E_start=-0.3, E_vertex=0.3)
    area = engine.electrode_area_m2(el)
    gamma = model.Gamma_mol_cm2 * surface.MOL_CM2_TO_MOL_M2
    F, RT = surface.FARADAY, surface.GAS_CONSTANT * model.T_K
    refs = surface_references(model, el, wave)
    assert refs[peak] == pytest.approx(F**2 * wave.scan_rate_V_s * area * gamma / (4 * RT))
    assert refs[charge] == pytest.approx(F * area * gamma)
    ip = series.run(model, el, wave, series.SCAN_RATE, [wave.scan_rate_V_s], surface_sim)
    assert ip.table["ip_f_A"].iloc[0] == pytest.approx(refs[peak], rel=1e-3)
    two = replace(model, couples=(replace(model.couples[0], n=2),))
    assert surface_references(two, el, wave)[peak] == pytest.approx(4 * refs[peak])
    for other in (replace(model, Ru_ohm=100.0), replace(model, tau_film_s=1e-3)):
        got = surface_references(other, el, wave)
        assert peak not in got and got[charge] == pytest.approx(refs[charge])


def test_steady_state_has_no_peak_and_reports_the_plateau():
    """A 1 µm sphere at 10 mV/s is at steady state: no peak claimed, i_switch = I_lim."""
    chem, el, wave = Chemistry(), Electrode(geometry="sphere", radius_um=1.0), Waveform()
    res = series.run(chem, el, wave, series.SCAN_RATE, [0.01, 0.02], engine.run)
    t = res.table
    assert t["ip_f_A"].isna().all()
    assert t["status"].str.startswith("no forward peak").all()
    lim = engine.reference_values(chem, el, wave)["Steady-state |I_lim|, A"]
    assert abs(t["i_switch_A"].iloc[0]) == pytest.approx(lim, rel=0.02)


def test_lsv_has_no_reverse_peak_columns():
    """LSV: forward peak only, reverse columns NaN, status ok."""
    wave = Waveform(technique="LSV")
    res = series.run(Chemistry(), Electrode(), wave, series.SCAN_RATE, [0.1, 1.0], engine.run)
    t = res.table
    assert (t["status"] == "ok").all() and t["ip_f_A"].notna().all()
    assert t[["ip_r_A", "Ep_r_V", "dEp_V", "ratio"]].isna().all().all()


def test_refused_value_is_reported_and_the_series_goes_on():
    """c_Ox = 0 with c_Red = 0 is refused by validate: that row says why, others run."""
    res = series.run(Chemistry(), Electrode(), Waveform(), "P.c_ox_mM", [0.0, 1.0], engine.run)
    t = res.table
    assert t["status"].iloc[0].startswith("error: at least one of Ox or Red")
    assert t["status"].iloc[1] == "ok"
    assert set(res.curves) == {1.0}


def test_peak_reader_refuses_plateaus_and_reads_between_grid_points():
    """Monotone curve: no peak. Sampled parabola: vertex recovered off the grid."""
    E = np.linspace(0, 1, 101)
    t = E / 0.1
    wave = Waveform(technique="LSV", E_start=0, E_vertex=1, scan_rate_V_s=0.1)
    out = series.peaks(t, E, np.tanh(5 * E), wave, "zero")
    assert math.isnan(out["ip_f_A"]) and out["status"].startswith("no forward peak")
    out = series.peaks(t, E, 1 - (E - 0.4237) ** 2, wave, "zero")
    assert out["Ep_f_V"] == pytest.approx(0.4237, abs=1e-9)
    assert out["ip_f_A"] == pytest.approx(1.0, abs=1e-12)


def test_variable_keys_per_model():
    """Scan rate always; model fields by kind; E⁰ never; pH only where it acts."""
    keys = series.variable_keys(Chemistry())
    assert keys[0] == series.SCAN_RATE and "P.c_ox_mM" in keys and "P.Ru_ohm" in keys
    assert "P.k0_cm_s" not in keys  # Nernstian: no k0 to vary
    assert "P.k0_cm_s" in series.variable_keys(Chemistry(kinetics="butler_volmer"))
    skeys = series.variable_keys(SurfaceModel())
    assert "S.Gamma" in skeys and "S.Ru_ohm" in skeys and "pH" not in skeys
    assert not any(k.endswith(".E0") for k in skeys)
    spec = TEMPLATES["ECE"]()
    mkeys = series.variable_keys(spec)
    assert all(f"c.{s.name}" in mkeys for s in spec.species)


def test_apply_sets_each_kind_of_key():
    """apply changes exactly the named input and get reads it back."""
    chem, wave = Chemistry(), Waveform()
    m, w = series.apply(chem, wave, series.SCAN_RATE, 0.5)
    assert w.scan_rate_V_s == 0.5 and m == chem
    m, _ = series.apply(chem, wave, "P.c_ox_mM", 3.0)
    assert m.c_ox_mM == 3.0 and series.get(m, wave, "P.c_ox_mM") == 3.0
    sm, _ = series.apply(SurfaceModel(), wave, "S.Gamma", 2e-10)
    assert sm.Gamma_mol_cm2 == 2e-10
    spec = TEMPLATES["ECE"]()
    name = spec.species[0].name
    ms, _ = series.apply(spec, wave, f"c.{name}", 4.0)
    assert series.get(ms, wave, f"c.{name}") == 4.0


def test_value_ranges_and_lists_are_checked():
    """Log ranges need positive ends; lists parse, refuse repeats, junk and too many."""
    assert series.values(0.01, 1, 3, True) == pytest.approx([0.01, 0.1, 1])
    with pytest.raises(ValueError, match="positive"):
        series.values(0, 1, 3, True)
    with pytest.raises(ValueError, match="positive"):
        series.values(-1, 1, 3, False, series.SCAN_RATE)
    assert series.values(4, 10, 4, False, series.PH) == pytest.approx([4, 6, 8, 10])
    with pytest.raises(ValueError, match="2 to"):
        series.values(0.1, 1, series.MAX_POINTS + 1, True)
    assert series.parse_values("0.01, 0.1; 1") == pytest.approx([0.01, 0.1, 1])
    for bad in ("0.1, 0.1", "0.1, x", "0.1", "0.1, nan"):
        with pytest.raises(ValueError):
            series.parse_values(bad)


def test_sweep_keys_on_a_step_and_unknown_keys_are_refused():
    """CA has no scan rate, E_λ or R_u to sweep (and CV no E_step); a key the model does
    not have is refused."""
    ca = Waveform(technique="CA")
    for key in (series.SCAN_RATE, series.SWITCH, "P.Ru_ohm"):
        with pytest.raises(ValueError, match="cannot be varied|CV parameter"):
            series.run(Chemistry(), Electrode(), ca, key, [0.1, 1], engine.run)
    with pytest.raises(ValueError, match="cannot be varied"):
        series.run(Chemistry(), Electrode(), Waveform(), series.STEP, [-0.1, -0.2], engine.run)
    assert series.variable_keys(Chemistry(), "CA")[0] == series.STEP
    with pytest.raises(ValueError, match="cannot be varied"):
        series.run(Chemistry(), Electrode(), Waveform(), "S.Gamma", [1, 2], engine.run)


# ------------------------------------------------------------ Regressions
def test_positive_keys_are_matched_by_name_not_substring():
    """A species named 'D.foo' is a concentration (may be 0), not a diffusion coefficient."""
    assert not series.must_be_positive("c.D.foo")
    assert not series.must_be_positive("P.c_ox_mM") and not series.must_be_positive("pH")
    for key in ("W.scan_rate", "D.all", "D.Ox", "ET1.k0", "ET2.ks", "SQ.ks", "S.Gamma"):
        assert series.must_be_positive(key), key
    assert series.values(0, 1, 3, False, "c.D.foo") == pytest.approx([0, 0.5, 1])


def cv_programme(n_cycles: int, n: int = 201):
    """Time and potential of a 0 → 1 V CV at 1 V/s, n points per sweep."""
    wave = Waveform(E_start=0, E_vertex=1, scan_rate_V_s=1, n_cycles=n_cycles)
    t = np.linspace(0, 2 * n_cycles, 2 * n_cycles * (n - 1) + 1)
    E = surface.potential_at(wave, t)
    return wave, t, E


def test_later_cycles_do_not_change_first_cycle_peaks():
    """Scaling only the second cycle up 100× leaves the first-cycle peaks as they were;
    a reverse peak 100× smaller than the forward one is still found."""
    wave, t, E = cv_programme(2)
    bump = np.exp(-(((E - 0.5) / 0.05) ** 2))
    i = np.where(t <= 1, bump, -0.01 * bump)  # forward 1, reverse 0.01
    i2 = np.where(t > 2, 100 * i, i)
    a = series.peaks(t, E, i, wave, "zero")
    b = series.peaks(t, E, i2, wave, "zero")
    assert a["status"] == b["status"] == "ok"
    assert a["ratio"] == pytest.approx(0.01, rel=1e-3)
    for k in ("ip_f_A", "Ep_f_V", "ip_r_A", "Ep_r_V", "ratio"):
        assert a[k] == pytest.approx(b[k], rel=1e-12), k


def test_peak_against_the_sweep_direction_is_refused():
    """Anodic LSV whose only maximum is of cathodic current: no forward peak, no ratio."""
    wave, t, E = cv_programme(1)
    wave = replace(wave, technique="LSV")
    first = t <= 1
    i = -1 + 0.5 * np.exp(-(((E[first] - 0.5) / 0.05) ** 2))  # local max, still < 0
    out = series.peaks(t[first], E[first], i, wave, "zero")
    assert math.isnan(out["ip_f_A"]) and "sweep direction" in out["status"]


@pytest.mark.parametrize(
    "time, current",
    [([], []), ([0.0, 1.0, 2.0], [np.nan] * 3), ([0.0, 0.0, 1.0], [0.0, 1.0, 0.0])],
)
def test_malformed_run_output_is_an_error_row(time, current):
    """Empty, non-finite or non-increasing output: an error row, no curve, no crash."""

    class Bad:
        def __init__(self):
            self.time = np.asarray(time, float)
            self.potential = np.zeros(len(time))
            self.current = np.asarray(current, float)

    res = series.run(Chemistry(), Electrode(), Waveform(), series.SCAN_RATE, [0.1],
                     lambda *_: Bad())  # fmt: skip
    assert res.table["status"].iloc[0].startswith("error: run returned")
    assert res.curves == {}


@pytest.mark.parametrize("vals", [[0.1, 0.1], [0.1, np.inf], [[0.1, 1.0]]])
def test_run_refuses_repeated_nonfinite_or_nested_values(vals):
    """run checks its values itself, not only through parse_values."""
    with pytest.raises(ValueError):
        series.run(Chemistry(), Electrode(), Waveform(), series.SCAN_RATE, vals, engine.run)


def test_ph_key_round_trips_on_mechanism_and_surface_square():
    """pH: a mechanism without one gets it set; a surface square moves its own pH."""
    spec = TEMPLATES["Dopamine (2e⁻/2H⁺, cyclization)"]()
    assert series.PH in series.variable_keys(spec)
    m, _ = series.apply(spec, Waveform(), series.PH, 5.5)
    assert series.get(m, Waveform(), series.PH) == 5.5
    sq = SurfaceModel(square=SurfaceSquare())
    assert series.PH in series.variable_keys(sq)
    m, _ = series.apply(sq, Waveform(), series.PH, 4.0)
    assert m.square.pH == 4.0 and series.get(m, Waveform(), series.PH) == 4.0


def test_anodic_first_cv_mirrors_the_cathodic_one():
    """Red in bulk, sweep up: E_p,f = E⁰ + 28.5 mV, i_p > 0, reverse < 0, same ratio."""
    chem = Chemistry(c_ox_mM=0.0, c_red_mM=1.0)
    up = Waveform(E_start=-0.5, E_vertex=0.5)
    a = series.run(chem, Electrode(), up, series.SCAN_RATE, [0.1], engine.run).table.iloc[0]
    b = series.run(Chemistry(), Electrode(), Waveform(), series.SCAN_RATE, [0.1],
                   engine.run).table.iloc[0]  # fmt: skip
    assert a["ip_f_A"] > 0 and a["ip_r_A"] < 0
    assert a["Ep_f_V"] == pytest.approx(-b["Ep_f_V"], abs=1e-4)
    assert a["ip_f_A"] == pytest.approx(-b["ip_f_A"], rel=1e-4)
    assert a["ratio"] == pytest.approx(b["ratio"], abs=1e-3)


@pytest.mark.slow
def test_second_cycle_and_ohmic_drop_keep_first_cycle_split():
    """Behind R_u, a two-cycle CV reads the same first-cycle peaks as a one-cycle CV."""
    chem = replace(Chemistry(), Ru_ohm=200.0)
    one = series.run(chem, Electrode(), Waveform(), series.SCAN_RATE, [0.1], engine.run)
    two = series.run(chem, Electrode(), Waveform(n_cycles=2), series.SCAN_RATE, [0.1],
                     engine.run)  # fmt: skip
    a, b = one.table.iloc[0], two.table.iloc[0]
    assert a["status"] == b["status"] == "ok"
    for k in ("ip_f_A", "Ep_f_V", "ip_r_A", "Ep_r_V"):
        assert b[k] == pytest.approx(a[k], rel=2e-3, abs=2e-4), k


def test_switching_potential_series_moves_the_reverse_wave_only():
    """Reversible E: as E_λ moves from 0.1 to 0.5 V past E⁰′, ΔE_p falls monotonically
    towards ~57 mV and the forward peak does not move; past Nicholson's 90 mV the effect is
    slight (< 2 mV from 141 mV to 500 mV past). LSV refuses the key."""
    res = series.run(Chemistry(), Electrode(), Waveform(), series.SWITCH,
                     [-0.1, -0.141, -0.2, -0.3, -0.5], engine.run)  # fmt: skip
    t = res.table
    assert (t["status"] == "ok").all()
    assert np.all(np.diff(t["dEp_V"]) < 0)
    assert 0.057 < t["dEp_V"].min() and t["dEp_V"].max() < 0.061
    assert t["dEp_V"].iloc[1] - t["dEp_V"].iloc[-1] < 0.002
    assert np.ptp(t["Ep_f_V"]) < 2e-4 and np.ptp(t["ip_f_A"]) < 1e-3 * abs(t["ip_f_A"].iloc[0])
    assert np.allclose(t["ratio"], 1.0, atol=0.03)
    with pytest.raises(ValueError, match="CV parameter"):
        series.run(Chemistry(), Electrode(), Waveform(technique="LSV"), series.SWITCH,
                   [-0.2, -0.3], engine.run)  # fmt: skip
    m, w = series.apply(Chemistry(), Waveform(), series.SWITCH, -0.3)
    assert w.E_vertex == -0.3 and series.get(m, w, series.SWITCH) == -0.3


# ------------------------------------------------------------ CA series
CA = Waveform(technique="CA", E_step=-0.5, duration_s=2.0)
STRICT_NATIVE = Numerics(rtol=1e-10, mesh_refine=2.0, engine="native")


def cottrell(n, area_m2, c_mM, D_cm2_s):
    """nFAc√(D/π) in A·s½, written out here rather than taken from series."""
    return n * 96485.33212 * area_m2 * c_mM * math.sqrt(D_cm2_s * 1e-4 / math.pi)


def test_ca_slope_is_cottrell_on_both_engines(numerics):
    """Planar Nernstian step: I against t^-½ is a line through zero with slope -nFAc√(D/π)
    (measured 6.0e-4 on Soft Potato and 8e-6 native at Normal; every point after t = 0)."""
    chem = Chemistry()
    res = series.run(chem, Electrode(), CA, "P.c_ox_mM", [1.0],
                     lambda m, e, w: engine.run(m, e, w, numerics=numerics))  # fmt: skip
    row = res.table.iloc[0]
    ref = -cottrell(1, 7.07e-6, 1.0, chem.D_ox_cm2_s)
    assert row["status"] == "ok" and res.technique == "CA" and res.baseline == ""
    assert row["cottrell_slope_A_s05"] == pytest.approx(ref, rel=1e-12)
    assert row["slope_A_s05"] == pytest.approx(ref, rel=1e-3)
    assert abs(row["deviation"]) < 1e-3 and row["r2"] > 0.99999
    assert abs(row["intercept_A"]) < 1e-3 * abs(row["i_end_A"])
    assert np.isnan(row["disc_slope_A_s05"])  # an area, not a disc radius: no rim


def test_ca_slope_meets_the_native_cottrell_tolerance():
    """Native solver at Strict: slope within the 3.8e-5 the CA transient already meets
    point by point (test_native_ca_matches_cottrell); measured 7.7e-6."""
    res = series.run(Chemistry(), Electrode(), CA, "P.c_ox_mM", [1.0],
                     lambda m, e, w: engine.run(m, e, w, numerics=STRICT_NATIVE))  # fmt: skip
    assert abs(res.table["deviation"].iloc[0]) <= 3.8e-5


def test_ca_series_slopes_scale_as_sqrt_d_and_as_c():
    """Across a series the slope goes as √D (log-log slope 0.5) and as c (slope 1, ratio
    exactly 2 per doubling), each within 0.2 % of its own Cottrell value."""
    d = series.run(Chemistry(), Electrode(), CA, "P.D_ox_cm2_s", [2e-6, 5e-6, 1e-5, 2e-5],
                   engine.run).table  # fmt: skip
    c = series.run(Chemistry(), Electrode(), CA, "P.c_ox_mM", [0.5, 1.0, 2.0], engine.run).table
    for t in (d, c):
        assert (t["status"] == "ok").all()
        assert np.all(np.abs(t["deviation"]) < 2e-3)
    assert series.loglog_slope(d["value"], d["slope_A_s05"]).slope == pytest.approx(0.5, abs=1e-3)
    assert series.loglog_slope(c["value"], c["slope_A_s05"]).slope == pytest.approx(1, abs=1e-6)
    s = c["slope_A_s05"].to_numpy()
    assert s[1] / s[0] == pytest.approx(2, rel=1e-6) and s[2] / s[1] == pytest.approx(2, rel=1e-6)
    for v, slope in zip(d["value"], d["slope_A_s05"]):
        assert slope == pytest.approx(-cottrell(1, 7.07e-6, 1.0, v), rel=2e-3)


def test_ca_step_potential_series_follows_the_nernstian_step():
    """Short of the plateau a Nernstian step gives slope ∝ (C_O* - θC_R*)/(1 + ξθ); with
    both forms in the bulk and unequal D the simulated slopes follow it, change sign at the
    rest potential, and reach Cottrell past E⁰′."""
    chem = Chemistry(c_red_mM=0.5, D_red_cm2_s=3e-6)
    steps = [0.1, 0.0, -0.05, -0.3]
    t = series.run(chem, Electrode(), CA, series.STEP, steps, engine.run).table
    assert (t["status"] == "ok").all()
    f = edge.F_RT_25C
    xi = math.sqrt(chem.D_ox_cm2_s / chem.D_red_cm2_s)
    for e, slope in zip(steps, t["slope_A_s05"]):
        theta = math.exp(f * e)
        ref = -cottrell(1, 7.07e-6, 1.0, chem.D_ox_cm2_s) * (1 - theta * 0.5) / (1 + xi * theta)
        assert slope == pytest.approx(ref, rel=2e-3), e
    assert t["slope_A_s05"].iloc[0] > 0 > t["slope_A_s05"].iloc[1]  # E_eq = (RT/F)ln 2
    m, w = series.apply(chem, CA, series.STEP, -0.2)
    assert w.E_step == -0.2 and series.get(m, w, series.STEP) == -0.2


def shoup_szabo_current(t, D_cm2_s, c_mM, a_m):
    """Disc current 4nFDca·f(τ), Shoup & Szabo 1982 eq. (8), written out here (n = 1)."""
    d = D_cm2_s * 1e-4
    s = (4 * d * np.asarray(t) / a_m**2) ** -0.5
    f = 0.7854 + 0.8862 * s + 0.2146 * np.exp(-0.7823 * s)
    return 4 * 96485.33212 * d * c_mM * a_m * f


def test_ca_disc_line_is_shoup_and_szabo():
    """On a disc of known radius the row carries the line of eq. (8) over the run's times:
    at a 3 mm disc (τ ≤ 6e-4) the Cottrell slope plus an intercept πnFDca; at 10 µm the rim
    dominates and the slope departs by ~9 %. The simulated (1D) line keeps no intercept."""
    chem = Chemistry()
    big = series.run(chem, Electrode.disc(3.0), CA, "P.c_ox_mM", [1.0], engine.run)
    row = big.table.iloc[0]
    d = chem.D_ox_cm2_s * 1e-4
    assert row["disc_slope_A_s05"] == pytest.approx(row["cottrell_slope_A_s05"], rel=1e-4)
    assert row["disc_intercept_A"] == pytest.approx(-math.pi * 96485.33212 * d * 3e-3, rel=1e-3)
    assert abs(row["intercept_A"]) < 0.05 * abs(row["disc_intercept_A"])
    small = series.run(chem, Electrode.disc(0.01), CA, "P.c_ox_mM", [1.0], engine.run)
    row = small.table.iloc[0]
    t = small.curves[1.0]["time_s"].to_numpy()
    t = t[t > 0]
    line = series.line_fit(t**-0.5, -shoup_szabo_current(t, chem.D_ox_cm2_s, 1.0, 1e-5))
    assert row["disc_slope_A_s05"] == pytest.approx(line.slope, rel=1e-3)
    assert row["disc_intercept_A"] == pytest.approx(line.intercept, rel=1e-3)
    assert row["disc_slope_A_s05"] / row["cottrell_slope_A_s05"] - 1 < -0.05


def test_ca_without_a_closed_form_still_reads_the_line():
    """Butler–Volmer: the line is read, no Cottrell slope or deviation is claimed."""
    chem = Chemistry(kinetics="butler_volmer", k0_cm_s=1e-3)
    row = series.run(chem, Electrode(), CA, "P.k0_cm_s", [1e-3], engine.run).table.iloc[0]
    assert row["status"] == "ok" and row["slope_A_s05"] < 0
    assert np.isnan(row["cottrell_slope_A_s05"]) and np.isnan(row["deviation"])
    assert series.cottrell_slope(chem, Electrode(), CA) is None


# ------------------------------------------------------------ Regressions, CA series
def test_disc_rim_diffuses_the_form_consumed_in_a_mixed_bulk():
    """Both forms in the bulk, unequal D, an oxidation plateau: the rim is R's, so the disc
    line is eq. (8) with D_R (D_O gave 39 % of the current at 1 s before the fix)."""
    chem = Chemistry(c_ox_mM=1.0, c_red_mM=1.0, D_ox_cm2_s=1e-6, D_red_cm2_s=1e-5)
    el, wave = Electrode.disc(0.01), Waveform(technique="CA", E_step=1.0, duration_s=1.0)
    t = np.linspace(0.01, 1.0, 50)
    disc = series.disc_current(chem, el, wave, t)
    assert disc == pytest.approx(shoup_szabo_current(t, 1e-5, 1.0, 1e-5), rel=1e-9)
    assert series.disc_exact(chem, wave)  # on its plateau
    assert not series.disc_exact(chem, replace(wave, E_step=0.05))  # unequal D, partial
    assert series.disc_exact(Chemistry(), replace(wave, E_step=0.0))  # equal D


# ------------------------------------------------------------ Regressions, disc plateau
def test_disc_plateau_weighs_the_d_ratio_and_the_bulk_composition():
    """θ ≈ 9e-4 looks like a plateau, but with D_O/D_R = 1e4 the disc's back term
    (D_O/D_R)θ ≈ 9: a partial step, so the disc line is a scale (it was flagged exact and
    read 9x the Nernstian steady disc limit at 1000 s). Further out it is exact; a bulk
    rich in R keeps a reduction partial longer."""
    chem = Chemistry(D_ox_cm2_s=1e-4, D_red_cm2_s=1e-8)
    wave = Waveform(technique="CA", E_step=-0.18, duration_s=1000.0)
    assert not series.disc_exact(chem, wave)
    assert series.disc_exact(chem, replace(wave, E_step=-0.6))  # (D_O/D_R)θ ≈ 7e-7
    rich = Chemistry(D_ox_cm2_s=1e-5, D_red_cm2_s=9e-6, c_ox_mM=1e-3, c_red_mM=1e3)
    lean = replace(rich, c_red_mM=0.0)
    step = replace(wave, E_step=-0.414)  # θ ≈ 1e-7, θ·C_R*/C_O* ≈ 0.1
    assert not series.disc_exact(rich, step) and series.disc_exact(lean, step)
    assert series.disc_exact(Chemistry(c_red_mM=1.0, D_red_cm2_s=3e-6), replace(wave, E_step=40))


def test_disc_plateau_survives_extreme_ratios_and_picks_the_direction_in_logs():
    """D_O/D_R = 1e-400 underflowed to 0 before the log
    (ValueError); a trace of R (1e-310 mM) with a +40 V step capped exp() and was read as
    a reduction. Both are now decided in logs: an oxidation far on its plateau, exact."""
    wave = Waveform(technique="CA", E_step=40.0)
    far = Chemistry(D_ox_cm2_s=1e-200, D_red_cm2_s=1e200, c_ox_mM=0.0, c_red_mM=1.0)
    assert series.disc_exact(far, wave)
    trace = Chemistry(D_red_cm2_s=3e-6, c_ox_mM=1.0, c_red_mM=1e-310)
    assert series.disc_exact(trace, wave)
    assert not series.disc_exact(replace(trace, c_red_mM=0.0), wave)  # nothing to oxidise


def test_a_ph_series_crossing_a_pka_bound_warns_for_those_values():
    """A pH series of a mechanism with a pKa range names each pH outside it, once;
    another key, or a range never crossed, warns about nothing."""
    from dataclasses import replace

    from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec

    spec = MechanismSpec(
        "2e2H", (SpeciesSpec("R", 6e-6, 1.0), SpeciesSpec("O", 6e-6)),
        (ElectronTransfer("O", "R", 0.75, n=2, protons=2, pKa_red=9.0),), pH=7.0,
    )  # fmt: skip
    got = series.ph_range_warnings(spec, series.PH, [6.0, 8.0, 10.0, 11.0])
    assert [w.rsplit(": ", 1)[1] for w in got] == ["pH 10 is above pKa Red",
                                                   "pH 11 is above pKa Red"]  # fmt: skip
    assert series.ph_range_warnings(spec, series.PH, [6.0, 8.0]) == []
    assert series.ph_range_warnings(replace(spec, pH=12.0), series.SCAN_RATE, [0.1]) == []
