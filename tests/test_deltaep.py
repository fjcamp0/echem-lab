"""ΔE_p → k⁰ (solution) and k_s (surface): the simulated working curves against the printed
tables, recovery of a known rate constant, bounds near reversibility, measured curves."""

import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from echemlab import deltaep, engine, io, series, surface
from echemlab.params import Chemistry, Electrode, Numerics, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

EXAMPLES = Path(__file__).resolve().parents[1] / "examples" / "synthetic_scan_rate_series"

# Nicholson 1965, Table I (Anal. Chem. 37 (1965) 1351–1355): ψ → n·ΔE_p (mV), α = 0.5, switching
# at E_λ - E_1/2 = 141/n mV, start at γ·C_O*/C_R* = e^6.5.
NICHOLSON_TABLE_I = {20: 61, 7: 63, 6: 64, 5: 65, 4: 66, 3: 68, 2: 72, 1: 84, 0.75: 92,
                     0.5: 105, 0.35: 121, 0.25: 141, 0.1: 212}  # fmt: skip
# Laviron 1979, Table 1 (J. Electroanal. Chem. 101 (1979) 19–28): n·ΔE_p (mV) against 1/m, α = 0.5.
LAVIRON_TABLE_1 = {0.5: 18.8, 1: 34.8, 2: 61.2, 3: 82.4, 5: 116.2, 7: 142.4, 10: 173.4, 14: 204.6}


def surface_sim(model, electrode, wave):
    """surface.simulate with the app's signature."""
    return surface.simulate(model, engine.electrode_area_m2(electrode), wave)


@pytest.mark.slow
def test_surface_curve_reproduces_laviron_table_1():
    """Simulated n·ΔE_p(1/m) within 0.5 mV of Laviron's Table 1 (an independent check found the
    same 0.3 mV offset)."""
    curve = deltaep.surface_curve(0.5, -0.4, 0.4)
    for inv_m, mv in LAVIRON_TABLE_1.items():
        sim = np.interp(math.log10(inv_m), curve["log10_param"], curve["n_dEp_V"])
        assert sim * 1e3 == pytest.approx(mv, abs=0.5), inv_m


@pytest.mark.slow
def test_solution_curve_reproduces_nicholson_table_i():
    """Simulated n·ΔE_p(ψ) in Nicholson's conditions: every pair within 1.6 mV (read off
    the log ψ grid the simulation sits 0-1.4 mV below the print, as the two solvers of the
    reading did; at the printed ψ = 0.75 itself it is 1.55, see the native test below)."""
    curve = deltaep.solution_curve(0.5, 6.5 / deltaep.f_over(), -0.141)
    for psi, mv in NICHOLSON_TABLE_I.items():
        sim = np.interp(math.log10(psi), curve["log10_param"], curve["n_dEp_V"])
        assert sim * 1e3 == pytest.approx(mv, abs=1.6), psi


@pytest.mark.slow
def test_native_engine_reproduces_nicholson_table_i():
    """The same conditions as deltaep.solution_curve, run on the native engine at each
    printed ψ (deltaep's curve comes from the integral equation, so the core is
    run here directly): every pair within 1.6 mV. Not 1.5: at ψ = 0.75
    the converged answer is 90.44 mV on both engines and 90.47 mV in an independent
    discretisation, 1.53-1.56 below the printed 92 (Nicholson 1965, Table I); the
    test above sees only 1.4 because it interpolates a log ψ grid."""
    f = deltaep.f_over()
    D, v = 1e-5, 1.0
    wave = Waveform(E_start=6.5 / f, E_vertex=-0.141, scan_rate_V_s=v)
    scale = math.sqrt(math.pi * D * f * v)  # k⁰ (cm/s) per unit ψ, as solution_curve
    for psi, mv in NICHOLSON_TABLE_I.items():
        chem = Chemistry(D_ox_cm2_s=D, D_red_cm2_s=D, kinetics="butler_volmer",
                         k0_cm_s=psi * scale)  # fmt: skip
        sim = engine.run(chem, Electrode(area_mm2=1.0), wave, numerics=Numerics(engine="native"))
        p = series.peaks(sim.time, sim.potential, sim.current, wave, "nicholson")
        assert p["dEp_V"] * 1e3 == pytest.approx(mv, abs=1.6), psi


def scan_rate_series(chem, rates, electrode=None, wave=None):
    """ΔE_p of a simulated scan-rate series."""
    res = series.run(chem, electrode or Electrode(), wave or Waveform(), series.SCAN_RATE,
                     rates, engine.run)  # fmt: skip
    return res.table


@pytest.mark.parametrize(
    "k0, alpha, D_ox, D_red",
    [(5e-3, 0.5, 7e-6, 7e-6), (2e-3, 0.3, 7e-6, 7e-6), (5e-3, 0.5, 1e-5, 4e-6)],
)
@pytest.mark.slow
def test_solution_k0_recovered_from_delta_ep(k0, alpha, D_ox, D_red):
    """Quasi-reversible series 0.01-10 V/s: every scan rate gives k⁰ within 3 %, also for
    α ≠ 0.5 and unequal D (the γ^α of ψ)."""
    chem = Chemistry(kinetics="butler_volmer", k0_cm_s=k0, alpha=alpha,
                     D_ox_cm2_s=D_ox, D_red_cm2_s=D_red)  # fmt: skip
    t = scan_rate_series(chem, series.values(0.01, 10, 5, True))
    est = deltaep.estimate_solution(t["value"], t["dEp_V"], n=1, alpha=alpha, D_ox_cm2_s=D_ox,
                                    D_red_cm2_s=D_red, n_start=0.5, n_vertex=-0.5)  # fmt: skip
    ok = est[est["status"] == "ok"]
    assert len(ok) >= 4
    assert np.allclose(ok["k⁰ (cm/s)"], k0, rtol=0.03)
    mean, spread, n = deltaep.summary(est, "k⁰ (cm/s)")
    assert mean == pytest.approx(k0, rel=0.02) and n == len(ok)


@pytest.mark.slow
def test_two_electron_couple_uses_n_delta_ep():
    """n = 2: the curve is read with n·ΔE_p and a = nFv/RT, and k⁰ comes back."""
    chem = Chemistry(n=2, kinetics="butler_volmer", k0_cm_s=2e-3)
    # default ±0.5 V, n·E = ±1 V: at Soft Potato's own rtol = 1e-6 ΔE_p at 0.05 V/s was
    # 3 mV off; engine.SOLVER_RTOL = 1e-8 fixed it
    t = scan_rate_series(chem, [0.05, 0.5, 5.0])
    est = deltaep.estimate_solution(t["value"], t["dEp_V"], n=2, alpha=0.5, D_ox_cm2_s=7e-6,
                                    D_red_cm2_s=7e-6, n_start=1.0, n_vertex=-1.0)  # fmt: skip
    ok = est[est["status"] == "ok"]
    assert len(ok) == 3  # np.allclose of an empty column would pass
    assert np.allclose(ok["k⁰ (cm/s)"], 2e-3, rtol=0.03)


@pytest.mark.slow
def test_surface_ks_recovered_from_delta_ep():
    """Butler–Volmer layer, k_s = 20 s⁻¹, 0.1-100 V/s: k_s within 2 % at every rate."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=20.0),))
    wave = Waveform(E_start=-0.4, E_vertex=0.4)
    res = series.run(model, Electrode(), wave, series.SCAN_RATE,
                     series.values(0.1, 100, 4, True), surface_sim)  # fmt: skip
    est = deltaep.estimate_surface(res.table["value"], res.table["dEp_V"], n=1, alpha=0.5,
                                   n_start=-0.4, n_vertex=0.4)  # fmt: skip
    assert (est["status"] == "ok").all()
    assert np.allclose(est["k_s (s⁻¹)"], 20.0, rtol=0.02)


@pytest.mark.slow
def test_reversible_data_give_only_a_lower_bound():
    """A Nernstian couple: ΔE_p ≈ 58 mV is not informative; status 'lower bound', no mean."""
    t = scan_rate_series(Chemistry(), [0.1, 1.0])
    est = deltaep.estimate_solution(t["value"], t["dEp_V"], n=1, alpha=0.5, D_ox_cm2_s=7e-6,
                                    D_red_cm2_s=7e-6, n_start=0.5, n_vertex=-0.5)  # fmt: skip
    assert (est["status"] == "lower bound").all()
    assert est["regime (Matsuda–Ayabe)"].eq("").all()
    assert deltaep.summary(est, "k⁰ (cm/s)")[2] == 0


@pytest.mark.slow
def test_invert_handles_missing_and_out_of_range():
    """NaN ΔE_p, a ΔE_p beyond the curve, and a curve with too few points."""
    curve = deltaep.solution_curve(0.5, 0.5, -0.5)
    assert deltaep.invert(curve, math.nan, False).status == "no ΔE_p"
    assert deltaep.invert(curve, 5.0, False).status == "beyond curve"
    assert deltaep.invert(curve.head(2), 0.1, False).status == "beyond curve"


def test_matsuda_ayabe_regimes():
    """Λ ≥ 15 reversible; Λ ≤ 10^(-2(1+α)) totally irreversible; quasi-reversible between."""
    assert deltaep.regime(20, 0.5) == "reversible"
    assert deltaep.regime(1, 0.5) == "quasi-reversible"
    assert deltaep.regime(10 ** (-2 * 1.5) * 0.9, 0.5) == "totally irreversible"
    assert deltaep.regime(math.nan, 0.5) == ""


@pytest.mark.slow
def test_measured_peaks_with_noise_capacitance_and_ohmic_correction():
    """Peak potentials read on the potential axis survive 0.2 % noise and C_dl; with R_u,
    E - i·R_u removes most of the widening."""
    chem = Chemistry(kinetics="butler_volmer", k0_cm_s=5e-3)
    wave = Waveform(scan_rate_V_s=1.0)
    # 1001 output times, 2 mV apart, as the noise figures were set (the native default
    # is 0.5 mV apart: four times the noisy points per peak)
    t = np.linspace(0.0, 2.0, 1001)
    clean = engine.run(chem, Electrode(), wave, t_eval=t)
    ref = series.peaks(clean.time, clean.potential, clean.current, wave, "nicholson")["dEp_V"]
    sim = engine.run(chem, Electrode(), wave, Cdl_F=2e-6, t_eval=t)
    rng = np.random.default_rng(0)
    noisy = sim.current + rng.normal(0, 2e-3 * np.abs(sim.current).max(), sim.current.size)
    got = deltaep.measured_peaks(sim.potential, noisy)
    assert got["status"] == "ok" and got["dEp_V"] == pytest.approx(ref, abs=1.5e-3)
    ohmic = engine.run(Chemistry(kinetics="butler_volmer", k0_cm_s=5e-3, Ru_ohm=300.0),
                       Electrode(), wave, t_eval=t)  # fmt: skip
    raw = deltaep.measured_peaks(ohmic.potential, ohmic.current)["dEp_V"]
    fixed = deltaep.measured_peaks(ohmic.potential, ohmic.current, Ru_ohm=300.0)["dEp_V"]
    assert raw > ref + 5e-3  # the drop widens ΔE_p
    # Post-hoc E - i·R_u removes most of it, not all: the drop also bends the effective
    # sweep rate (measured: 25.8 mV → 4.5 mV at 300 Ω).
    assert abs(fixed - ref) < 0.25 * (raw - ref)


def test_measured_peaks_refuses_what_is_not_a_cv():
    """A monotone sweep (LSV) has no switching point; too few points are refused."""
    E = np.linspace(0.5, -0.5, 500)
    assert deltaep.measured_peaks(E, np.tanh(E))["status"].startswith("not a CV")
    assert deltaep.measured_peaks(E[:5], E[:5])["status"] == "too few points"


@pytest.mark.slow
def test_example_series_files_give_their_k0():
    """The shipped synthetic series (k⁰ = 3e-3 cm/s, C_dl, 1 % noise, potentials rounded
    to 1 mV): k⁰ from ΔE_p within 15 % of the truth."""
    rates, dEp, starts, verts, halves = [], [], [], [], []
    for f in sorted(EXAMPLES.glob("ferro_*mVs.txt")):
        df = io.read_numeric_table(f.read_bytes())
        p = deltaep.measured_peaks(df.iloc[:, 0], df.iloc[:, 1] * 1e-6)
        assert p["status"] == "ok", f.name
        rates.append(int(f.stem.split("_")[1][:-3]) / 1000)
        dEp.append(p["dEp_V"])
        halves.append((p["Ep_f_V"] + p["Ep_r_V"]) / 2)
        starts.append(p["E_start_V"])
        verts.append(p["E_vertex_V"])
    e_half = float(np.median(halves))
    assert e_half == pytest.approx(0.22, abs=5e-3)  # the files' E⁰′
    est = deltaep.estimate_solution(rates, dEp, n=1, alpha=0.5, D_ox_cm2_s=6.5e-6,
                                    D_red_cm2_s=6.5e-6, n_start=np.median(starts) - e_half,
                                    n_vertex=np.median(verts) - e_half)  # fmt: skip
    mean, _, n = deltaep.summary(est, "k⁰ (cm/s)")
    assert n >= 3 and mean == pytest.approx(3e-3, rel=0.15)


# ------------------------------------------------------------ segments and edge cases
@pytest.mark.slow
def test_temperature_scales_the_curve_not_only_the_rate():
    """A layer at 350 K: k_s = 20 s⁻¹ comes back (it read 13.6 with the 298 K curve as is)."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=20.0),), T_K=350.0)
    wave = Waveform(E_start=-0.4, E_vertex=0.4)
    res = series.run(model, Electrode(), wave, series.SCAN_RATE, [1.0, 10.0], surface_sim)
    est = deltaep.estimate_surface(res.table["value"], res.table["dEp_V"], n=1, alpha=0.5,
                                   n_start=-0.4, n_vertex=0.4, T_K=350.0)  # fmt: skip
    assert (est["status"] == "ok").all()
    assert np.allclose(est["k_s (s⁻¹)"], 20.0, rtol=0.03)


@pytest.mark.slow
def test_unequal_D_window_is_taken_around_E_half():
    """D_O/D_R = 100, window +0.15/−0.12 V around E⁰′: k⁰ = 3e-3 within 3 % (2.68e-3 when
    the window was taken around E⁰′ instead of E_1/2)."""
    chem = Chemistry(kinetics="butler_volmer", k0_cm_s=3e-3, D_ox_cm2_s=1e-5,
                     D_red_cm2_s=1e-7)  # fmt: skip
    wave = Waveform(E_start=0.15, E_vertex=-0.12, scan_rate_V_s=0.1)
    t = scan_rate_series(chem, [0.1], wave=wave)
    window = deltaep.window_from_E0(0.15, -0.12, 0.0, 1, 1e-5, 1e-7)
    est = deltaep.estimate_solution(t["value"], t["dEp_V"], n=1, alpha=0.5, D_ox_cm2_s=1e-5,
                                    D_red_cm2_s=1e-7, n_start=window[0],
                                    n_vertex=window[1])  # fmt: skip
    assert est["status"].iloc[0] == "ok"
    assert est["k⁰ (cm/s)"].iloc[0] == pytest.approx(3e-3, rel=0.03)


def test_narrow_surface_window_is_not_rounded_away():
    """±24 mV around E⁰′, k_s = 100 s⁻¹ at 1 V/s: within 2 % (108 with 10 mV rounding)."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=100.0),))
    wave = Waveform(E_start=-0.024, E_vertex=0.024, scan_rate_V_s=1.0)
    res = series.run(model, Electrode(), wave, series.SCAN_RATE, [1.0], surface_sim)
    est = deltaep.estimate_surface(res.table["value"], res.table["dEp_V"], n=1, alpha=0.5,
                                   n_start=-0.024, n_vertex=0.024)  # fmt: skip
    assert est["k_s (s⁻¹)"].iloc[0] == pytest.approx(100.0, rel=0.02)
    with pytest.raises(ValueError, match="empty"):
        deltaep.estimate_surface([1.0], [0.01], n=1, alpha=0.5, n_start=0.0001, n_vertex=0.0)


def test_invert_never_bridges_a_gap_or_a_flat_interval():
    """A NaN point or a flat interval splits the curve; only the longest informative run is
    read, and a ΔE_p that falls in the flat part is not 'ok'."""
    x = np.linspace(0, 1, 11)
    y = 0.3 - 0.1 * x  # falls 100 mV per decade: informative
    y[5:] -= 0.0  # keep
    y[6] = y[5] - 1e-5  # flat interval 5-6 (0.1 mV/decade)
    y[6:] = y[6] - 0.1 * (x[6:] - x[6])
    curve = pd.DataFrame({"log10_param": x, "n_dEp_V": y})
    inside_flat = (y[5] + y[6]) / 2
    assert deltaep.invert(curve, inside_flat, False).status != "ok"
    gap = curve.copy()
    gap.loc[3, "n_dEp_V"] = np.nan
    mid = (y[2] + y[4]) / 2  # would be bridged across the missing point
    assert deltaep.invert(gap, mid, False).status != "ok"


def staircase(E, step):
    """Potentials rounded to a staircase of `step` volts, as some potentiostats record."""
    return np.round(np.asarray(E) / step) * step


def test_staircase_potentials_do_not_crash_and_keep_delta_ep():
    """Potentials rounded to 10 mV (three equal neighbours): no LinAlgError, ΔE_p within the
    step."""
    chem = Chemistry(kinetics="butler_volmer", k0_cm_s=5e-3)
    wave = Waveform(scan_rate_V_s=1.0)
    sim = engine.run(chem, Electrode(), wave)
    ref = deltaep.measured_peaks(sim.potential, sim.current)["dEp_V"]
    got = deltaep.measured_peaks(staircase(sim.potential, 0.010), sim.current)
    assert got["status"] == "ok" and got["dEp_V"] == pytest.approx(ref, abs=0.010)


def test_switch_is_the_first_sustained_turn_not_the_farthest_point():
    """A second cycle reaching 10 µV farther must not be taken as the first switch; a 2 mV
    backward blip right after switching does not end the reverse sweep."""
    wave = Waveform(scan_rate_V_s=1.0)
    fast = engine.run(Chemistry(kinetics="butler_volmer", k0_cm_s=5e-3), Electrode(), wave)
    ref = deltaep.measured_peaks(fast.potential, fast.current)["dEp_V"]
    slow = engine.run(Chemistry(kinetics="butler_volmer", k0_cm_s=1e-4), Electrode(),
                      Waveform(scan_rate_V_s=1.0, E_vertex=-0.50001))  # fmt: skip
    E = np.r_[fast.potential, slow.potential[1:]]
    i = np.r_[fast.current, slow.current[1:]]
    got = deltaep.measured_peaks(E, i)
    assert got["status"] == "ok" and got["dEp_V"] == pytest.approx(ref, abs=1e-3)
    k = int(np.argmin(fast.potential)) + 3
    blip = fast.potential.copy()
    blip[k] -= 0.002  # wrong-direction step after the switch
    got = deltaep.measured_peaks(blip, fast.current)
    assert got["status"] == "ok" and got["dEp_V"] == pytest.approx(ref, abs=1e-3)


def _legs(*vertices, step=0.005):
    """Recorded potential through the given vertices at a fixed step (V)."""
    parts = [np.array([vertices[0]], float)]
    for a, b in zip(vertices, vertices[1:]):
        parts.append(np.linspace(a, b, int(round(abs(b - a) / step)) + 1)[1:])
    return np.concatenate(parts)


def test_sweep_pair_chooses_the_legs_that_share_the_longer_stretch():
    """First cycle E_start → V1 → V2 (→ E_start): legs 2-3 only for a three-segment cycle
    whose return to E_start is longer than its leading leg; ties and every two-segment or
    from-a-vertex scan keep legs 1-2 (the numbers before the fix)."""

    def pair(*vertices):
        E = _legs(*vertices)
        got = deltaep.sweep_pair(E)
        return tuple(round(float(E[k]), 6) for k in got[:3]) + (got[3],)

    assert pair(0, -0.3, 0.8, 0) == (-0.3, 0.8, 0.0, 1.0)
    assert pair(0, 0.8, -0.3, 0) == (0.0, 0.8, -0.3, 1.0)
    assert pair(-0.3, 0.8, -0.3) == (-0.3, 0.8, -0.3, 1.0)
    assert pair(0.8, -0.3, 0.8, -0.3, 0.8) == (0.8, -0.3, 0.8, -1.0)  # from a vertex
    assert pair(0, -0.5, 0.5, 0) == (0.0, -0.5, 0.5, -1.0)  # tie: the earliest pair
    assert pair(0, 0.3, -0.8, 0) == (0.3, -0.8, 0.0, -1.0)  # mirror of the first case
    # Multi-cycle files read the same legs as their first cycle alone; the second sweep
    # runs to its own next turn. (Ranking every consecutive pair by its shorter leg would
    # move the second case to the reduction-first legs 2-3, which no longer start from
    # the uniform state the forward diagnostics assume.)
    assert pair(0, -0.3, 0.8, -0.3, 0.8, 0) == (-0.3, 0.8, -0.3, 1.0)
    assert pair(0, 0.8, -0.3, 0.8, -0.3, 0) == (0.0, 0.8, -0.3, 1.0)
    # A file that ends before the return leg gets past the leading leg's length: legs 1-2.
    assert pair(0, -0.3, 0.8, 0.6) == (0.0, -0.3, 0.8, -1.0)
    # The margin: a return exactly TURN_TOL_V longer keeps legs 1-2 despite round-off
    # (0.8 - 0.495 = 0.30500000000000005); 1 mV beyond it reads legs 2-3.
    assert pair(0, -0.3, 0.8, 0.495)[3] == -1.0
    assert pair(1, 0.7, 1.8, 1.495)[3] == -1.0
    assert pair(0, -0.3, 0.8, 0.494)[3] == 1.0
    assert deltaep.sweep_pair(np.zeros(30)) == "not a CV"
    assert deltaep.sweep_pair(np.linspace(0, 1, 30)) == "not a CV (no switching point)"


def test_measured_peaks_read_the_oxidation_of_a_three_segment_scan():
    """0 → -0.3 → 0.8 → 0 V, reversible couple at 0.4 V: the quick estimate reads legs 2-3
    and reports their own window (an earlier version read 0 → -0.3 V as the forward sweep)."""
    wave = Waveform(E_start=0.0, E_vertex=-0.3, E_vertex2=0.8, scan_rate_V_s=0.1)
    sim = engine.run(Chemistry(E0=0.4, c_ox_mM=0.0, c_red_mM=1.0), Electrode(), wave)
    p = deltaep.measured_peaks(sim.potential, sim.current)
    assert p["status"] == "ok" and p["sweeps"] == "2-3"
    assert p["Ep_f_V"] > p["Ep_r_V"]  # oxidation peak first, anodic of the reduction
    assert p["dEp_V"] == pytest.approx(0.058, abs=2e-3)
    assert (p["Ep_f_V"] + p["Ep_r_V"]) / 2 == pytest.approx(0.4, abs=2e-3)
    assert (p["E_start_V"], p["E_vertex_V"]) == pytest.approx((-0.3, 0.8), abs=2e-3)
    assert math.isnan(p["E_vertex2_V"])


@pytest.mark.slow
def test_three_segment_scan_gives_its_k0_from_the_chosen_window():
    """Quasi-reversible couple on 0 → -0.3 → 0.8 → 0 V: ΔE_p and the window of legs 2-3
    give k⁰ back through the working curve, as for a two-segment scan."""
    k0, E0 = 5e-3, 0.4
    chem = Chemistry(E0=E0, c_ox_mM=0.0, c_red_mM=1.0, kinetics="butler_volmer", k0_cm_s=k0)
    wave = Waveform(E_start=0.0, E_vertex=-0.3, E_vertex2=0.8, scan_rate_V_s=1.0)
    sim = engine.run(chem, Electrode(), wave)
    p = deltaep.measured_peaks(sim.potential, sim.current)
    assert p["status"] == "ok" and p["sweeps"] == "2-3"
    v2 = p["E_vertex2_V"]
    est = deltaep.estimate_solution(
        [1.0], [p["dEp_V"]], n=1, alpha=0.5, D_ox_cm2_s=chem.D_ox_cm2_s,
        D_red_cm2_s=chem.D_red_cm2_s, n_start=p["E_start_V"] - E0,
        n_vertex=p["E_vertex_V"] - E0, n_vertex2=None if math.isnan(v2) else v2 - E0,
    )  # fmt: skip
    assert est["status"].iloc[0] == "ok"
    assert est["k⁰ (cm/s)"].iloc[0] == pytest.approx(k0, rel=0.05)
