"""Engine against closed-form electrochemistry: the simulation must reproduce known limits."""

import numpy as np
import pytest
from scipy.integrate import quad

from echemlab import engine
from echemlab.params import Chemistry, Electrode, Waveform

PLANAR = Electrode(geometry="planar", area_mm2=7.07)


def test_reversible_cv_matches_randles_sevcik(numerics):
    """Nernstian E on a planar electrode: |ip| within 1 % of Randles–Ševčík."""
    chem, wave = Chemistry(), Waveform(technique="CV", scan_rate_V_s=0.1)
    sim = engine.run(chem, PLANAR, wave, numerics=numerics)
    (ref,) = engine.reference_values(chem, PLANAR, wave).values()
    assert np.max(np.abs(sim.current[sim.current < 0])) == pytest.approx(ref, rel=0.01)


def test_ca_matches_cottrell(numerics):
    """Diffusion-limited step: current at t/2 within 1 % of Cottrell."""
    chem = Chemistry()
    wave = Waveform(technique="CA", E_step=-0.5, duration_s=2.0)
    sim = engine.run(chem, PLANAR, wave, numerics=numerics)
    (ref,) = engine.reference_values(chem, PLANAR, wave).values()
    assert abs(np.interp(1.0, sim.time, sim.current)) == pytest.approx(ref, rel=0.01)


def test_slow_sweep_on_hemisphere_reaches_steady_state():
    """5 µm hemisphere at 5 mV/s: plateau just above 2πnFDcr (radial transient), within 2 %."""
    chem = Chemistry()
    elec = Electrode(geometry="hemisphere", radius_um=5.0)
    wave = Waveform(technique="LSV", E_start=0.3, E_vertex=-0.3, scan_rate_V_s=0.005)
    sim = engine.run(chem, elec, wave)
    (ref,) = engine.reference_values(chem, elec, wave).values()
    assert ref <= abs(sim.current[-1]) <= 1.02 * ref


def _sphere_lsv_duhamel(chem, r0_m, wave, t):
    """Reversible LSV at a sphere, equal D: superposition of potential-step responses.

    A step to a fully depleting surface gives i/i_ss = 1 + r0/√(πDt). With the surface
    depletion fraction h(t) = 1/(1 + exp(nF(E(t) - E0)/RT)), Duhamel's theorem gives
    i/i_ss = h(t) + r0/√(πD) · [h(0)/√t + ∫₀ᵗ h'(u)/√(t-u) du]; returned as i/i_ss.
    """
    f = chem.n * 96485.33212 / (8.314462618 * 298.15)  # nF/RT, Soft Potato's 298.15 K
    d = chem.D_ox_cm2_s * 1e-4

    def h(u):
        return 1.0 / (1.0 + np.exp(f * (wave.E_start - wave.scan_rate_V_s * u - chem.E0)))

    def dh(u):  # dE/dt = -v, so dh/dt = h(1-h)·f·v
        return h(u) * (1 - h(u)) * f * wave.scan_rate_V_s

    # u = t - z² removes the 1/√(t-u) singularity.
    conv, _ = quad(lambda z: 2 * dh(t - z * z), 0, np.sqrt(t), limit=500)
    return h(t) + r0_m / np.sqrt(np.pi * d) * (h(0) / np.sqrt(t) + conv)


def test_slow_lsv_on_sphere_matches_duhamel_solution():
    """5 µm sphere at 1 mV/s: end-of-sweep current within 0.2 % of the analytical one."""
    chem = Chemistry()
    elec = Electrode(geometry="sphere", radius_um=5.0)
    wave = Waveform(technique="LSV", E_start=0.4, E_vertex=-0.6, scan_rate_V_s=0.001)
    sim = engine.run(chem, elec, wave)
    i_ss = 4 * np.pi * 96485.33212 * chem.D_ox_cm2_s * 1e-4 * chem.c_ox_mM * 5e-6
    ratio = _sphere_lsv_duhamel(chem, 5e-6, wave, sim.time[-1])
    assert abs(sim.current[-1]) == pytest.approx(ratio * i_ss, rel=0.002)


def test_ec_suppresses_reverse_peak(numerics):
    """A fast follow-up reaction removes Red, so the anodic return peak shrinks."""
    wave = Waveform(technique="CV", scan_rate_V_s=0.1)
    e = engine.run(Chemistry(mechanism="E"), PLANAR, wave, numerics=numerics)
    ec = engine.run(Chemistry(mechanism="EC", k_chem_s=10.0), PLANAR, wave, numerics=numerics)
    assert ec.current.max() < 0.5 * e.current.max()
    assert "P" in ec.profiles


def test_nernst_ec_conserves_mass(numerics):
    """Guard for the upstream Nernstian-EC bug: product P never exceeds the bulk Ox."""
    sim = engine.run(
        Chemistry(mechanism="EC", k_chem_s=10.0), PLANAR, Waveform(), numerics=numerics
    )
    assert sim.profiles["P"].max() <= 1.0 + 1e-6


def test_fast_butler_volmer_equals_nernst(numerics):
    """The workaround k0 is reversible: E mechanism peaks agree with Nernst within 0.5 %.
    The fast-BV-against-Nernst identity on the native engine: "Nernst" is the exact node-0
    Nernst row, no longer BV at the stand-in k₀ (an identity with BV at 100 cm/s), and BV at
    100 cm/s meets it within 5e-5 of both peaks (measured 6.1e-6 / 7.5e-6)."""
    wave = Waveform()
    nernst = engine.run(Chemistry(), PLANAR, wave, numerics=numerics)
    fast = Chemistry(kinetics="butler_volmer", k0_cm_s=engine.REVERSIBLE_K0_M_S * 100)
    bv = engine.run(fast, PLANAR, wave, numerics=numerics)
    rel = 5e-5 if numerics.engine == "native" else 0.005
    if numerics.engine == "native":
        assert nernst.metadata["nernst_rows"] and "nernst_rows" not in bv.metadata
    assert bv.current.min() == pytest.approx(nernst.current.min(), rel=rel)
    assert bv.current.max() == pytest.approx(nernst.current.max(), rel=rel)


def test_nernst_radial_unequal_d_matches_fast_butler_volmer():
    """Guard for the upstream radial bug: hemisphere, D_Red = D_Ox/5, return peak correct."""
    elec = Electrode(geometry="hemisphere", radius_um=5.0)
    wave = Waveform()
    base = dict(D_ox_cm2_s=1e-5, D_red_cm2_s=2e-6)
    nernst = engine.run(Chemistry(**base), elec, wave)
    bv = engine.run(Chemistry(kinetics="butler_volmer", k0_cm_s=100.0, **base), elec, wave)
    assert nernst.current.max() == pytest.approx(bv.current.max(), rel=0.005)


def test_ec_prime_raises_forward_current(numerics):
    """Catalytic regeneration of Ox increases the cathodic current."""
    wave = Waveform(technique="CV", scan_rate_V_s=0.1)
    e = engine.run(Chemistry(mechanism="E"), PLANAR, wave, numerics=numerics)
    ecp = engine.run(Chemistry(mechanism="EC'", k_chem_s=10.0), PLANAR, wave, numerics=numerics)
    assert ecp.current.min() < 1.2 * e.current.min()  # both negative


def test_reduced_bulk_gives_anodic_current(numerics):
    """Red in the bulk, sweep positive: IUPAC anodic current is positive."""
    chem = Chemistry(c_ox_mM=0.0, c_red_mM=1.0)
    wave = Waveform(technique="LSV", E_start=-0.5, E_vertex=0.5)
    sim = engine.run(chem, PLANAR, wave, numerics=numerics)
    assert sim.current.max() > 0 and sim.current.max() > 10 * abs(sim.current.min())


def test_slow_kinetics_widen_peak_separation(numerics):
    """Butler–Volmer with small k0 separates the peaks beyond the Nernstian ~59 mV."""
    wave = Waveform(technique="CV", scan_rate_V_s=0.1)

    def delta_ep(chem):
        sim = engine.run(chem, PLANAR, wave, numerics=numerics)
        return sim.potential[np.argmax(sim.current)] - sim.potential[np.argmin(sim.current)]

    assert delta_ep(Chemistry()) == pytest.approx(0.0585, abs=0.006)
    assert delta_ep(Chemistry(kinetics="butler_volmer", k0_cm_s=1e-4)) > 0.15


@pytest.mark.parametrize(
    "obj",
    [
        Chemistry(c_ox_mM=0.0, c_red_mM=0.0),
        Chemistry(alpha=1.0),
        Electrode(geometry="planar", area_mm2=0.0),
        Waveform(technique="CV", E_start=0.1, E_vertex=0.1),
    ],
)
def test_invalid_inputs_raise(obj):
    """Non-physical inputs are rejected before Soft Potato sees them."""
    with pytest.raises(ValueError):
        obj.validate()


@pytest.mark.parametrize("c_mM", [1.0, 1e-2, 1e-3, 1e-4])
def test_wide_window_reverse_wave_is_converged(c_mM, numerics):
    """n·E = ±1 V, ψ = 10 (near reversible): ΔE_p ≈ 59.85 mV at any bulk concentration.
    At Soft Potato's default rtol = 1e-6 it read 1.0 mV (a broken reverse wave);
    engine.SOLVER_RTOL = 1e-8 fixes it. With its fixed atol = 1e-8 mol/m³ it read 258.7 mV
    at 1 µM and 87.0 mV at 0.1 µM; solution.solver_atol scales it with the bulk."""
    import math

    from echemlab import series

    f = 96485.33212 / (8.314462618 * 298.15)
    k0 = 10 * math.sqrt(math.pi * 1e-5 * f * 1.0)  # ψ = 10 at 1 V/s, D = 1e-5 cm²/s
    chem = Chemistry(D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5, kinetics="butler_volmer", k0_cm_s=k0,
                     c_ox_mM=c_mM)  # fmt: skip
    wave = Waveform(E_start=1.0, E_vertex=-1.0, scan_rate_V_s=1.0)
    sim = engine.run(chem, Electrode(area_mm2=1.0), wave, numerics=numerics)
    p = series.peaks(sim.time, sim.potential, sim.current, wave, "nicholson")
    assert p["dEp_V"] == pytest.approx(0.05985, abs=2e-4)
