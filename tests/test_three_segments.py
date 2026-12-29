"""Three-segment CVs (E_start between the vertices): Waveform.E_vertex2 everywhere."""

import numpy as np
import pytest

from echemlab import engine, io, series, surface
from echemlab.config import FitConfig, ReadSpec, from_yaml, to_yaml
from echemlab.params import Chemistry, Electrode, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

TWO = Waveform(E_start=0.0, E_vertex=0.4, scan_rate_V_s=0.1)
THREE = Waveform(E_start=0.0, E_vertex=0.4, E_vertex2=-0.3, scan_rate_V_s=0.1)


def test_path_and_validation():
    """The path, its length, and the cases refused."""
    assert TWO.cycle_path() == (0.0, 0.4, 0.0) and not TWO.three_segment
    assert THREE.cycle_path() == (0.0, 0.4, -0.3, 0.0) and THREE.three_segment
    assert THREE.travel_V == pytest.approx(1.4)
    assert Waveform(E_start=0.0, E_vertex=0.4, E_vertex2=0.0).cycle_path() == (0.0, 0.4, 0.0)
    assert Waveform(technique="LSV", E_start=0, E_vertex=0.4).cycle_path() == (0, 0.4)
    nan = float("nan")
    for bad in (Waveform(E_vertex2=-0.5), Waveform(technique="LSV", E_vertex2=0.1),
                Waveform(E_vertex2=nan), Waveform(scan_rate_V_s=nan)):  # fmt: skip
        with pytest.raises(ValueError):
            bad.validate()


# Shared output times up to the return to E_start (0 → 0.4 → 0 V takes 8 s at 0.1 V/s).
T_COMMON = np.linspace(0.0, 8.0, 801)
# Compared from 0.1 s on: at t = 0 the step from bulk to the Nernst ratio at E_start gives
# a singular current whose first value depends on the mesh, which depends on the run's
# duration (Soft Potato sizes it from 6√(D·t_max)), so a longer programme reads it apart.
LATER = T_COMMON > 0.1


def test_solution_three_segments_extend_two():
    """Soft Potato: up to the return to E_start the two programmes are the same CV, so the
    currents agree; the three-segment run then goes on to E_vertex2 and back."""
    chem = Chemistry(E0=0.2, c_ox_mM=0.0, c_red_mM=1.0)  # Red in bulk: oxidised going up
    el = Electrode()
    a = engine.run(chem, el, TWO, t_eval=T_COMMON).current[LATER]
    b = engine.run(chem, el, THREE, t_eval=T_COMMON).current[LATER]
    assert np.max(np.abs(a - b)) < 1e-4 * np.max(np.abs(a))
    three = engine.run(chem, el, THREE)
    assert three.time[-1] == pytest.approx(THREE.travel_V / 0.1)
    assert three.potential.min() == pytest.approx(-0.3, abs=2e-3)
    # The reverse peak is read on the 0.4 → -0.3 leg: a reversible ΔE_p of ~59 mV.
    p = series.peaks(three.time, three.potential, three.current, THREE, "nicholson")
    assert p["status"] == "ok" and p["dEp_V"] == pytest.approx(0.0595, abs=2e-3)


def test_surface_three_segments_extend_two():
    """Surface layer: same programme logic in surface.py's own waveform."""
    model = SurfaceModel(couples=(SurfaceCouple(E0=0.2),))
    a = surface.simulate(model, 7e-6, TWO, t_eval=T_COMMON).current[LATER]
    b = surface.simulate(model, 7e-6, THREE, t_eval=T_COMMON).current[LATER]
    assert np.max(np.abs(a - b)) < 1e-4 * np.max(np.abs(a))
    three = surface.simulate(model, 7e-6, THREE)
    assert surface.duration(THREE) == pytest.approx(14.0)
    p = series.peaks(three.time, three.potential, three.current, THREE, "zero")
    assert p["status"] == "ok" and p["dEp_V"] == pytest.approx(0.0, abs=2e-3)  # reversible


def test_sweep_vertices_from_recorded_potentials():
    """Second vertex found only when the scan goes past E_start by more than the
    tolerance; a scan that starts at a vertex is two-segment."""
    up = np.linspace(0.0, 0.4, 81)
    three = np.concatenate([up, np.linspace(0.4, -0.2, 121)[1:], np.linspace(-0.2, 0, 41)[1:]])
    rng = np.random.default_rng(0)
    assert io.sweep_vertices(three + rng.normal(0, 3e-4, three.size))[2] == pytest.approx(
        -0.2, abs=2e-3
    )
    two = np.concatenate([up, up[-2::-1]])
    assert io.sweep_vertices(two)[2] is None
    from_vertex = np.concatenate([np.linspace(-0.2, 0.8, 201), np.linspace(0.8, -0.2, 201)[1:]])
    e0, v1, v2 = io.sweep_vertices(from_vertex)
    assert (e0, v1, v2) == (-0.2, 0.8, None)
    neg = io.sweep_vertices(-three)
    assert neg[1] == pytest.approx(-0.4) and neg[2] == pytest.approx(0.2)


def test_fit_yaml_keeps_the_second_vertex_only_when_there_is_one():
    """Old fit.yaml files (no key) read as two-segment; a three-segment one round-trips."""
    cfg = FitConfig(chemistry=Chemistry(kinetics="butler_volmer"), electrode=Electrode(),
                    waveform=THREE, fit=["k0_cm_s"], read=ReadSpec())  # fmt: skip
    assert "E_vertex2: -0.3" in to_yaml(cfg) and from_yaml(to_yaml(cfg)).waveform == THREE
    two = FitConfig(**{**cfg.__dict__, "waveform": TWO})
    assert "E_vertex2" not in to_yaml(two) and from_yaml(to_yaml(two)).waveform == TWO


@pytest.mark.slow
def test_three_segment_duration_vertices_cycles_and_dep_calibration():
    """Regressions: duration rounding, same-side vertices, later cycles, ΔE_p calibration."""
    from echemlab import deltaep

    # 1. duration() and _segments() agree to the bit: no NaN at the last point.
    w = Waveform(E_start=0.0, E_vertex=0.1, E_vertex2=-0.2, scan_rate_V_s=0.1)
    assert surface.duration(w) == surface._segments(w)[-1][1]
    sim = surface.simulate(SurfaceModel(couples=(SurfaceCouple(E0=0.0),)), 7e-6, w)
    assert np.all(np.isfinite(sim.potential)) and np.all(np.isfinite(sim.current))
    # 2. A second vertex on E_vertex's side is refused, not mis-read.
    with pytest.raises(ValueError, match="other side"):
        Waveform(E_start=0.0, E_vertex=0.4, E_vertex2=0.7).validate()
    # 3. The first cycle's vertices, even when a later cycle goes wider.
    legs = [(0, 0.4), (0.4, -0.3), (-0.3, 0), (0, 0.6), (0.6, -0.3), (-0.3, 0)]
    E = np.concatenate([np.linspace(a, b, int(abs(b - a) / 0.005) + 1)[1:] for a, b in legs])
    E = np.r_[0.0, E]
    assert io.sweep_vertices(E)[1:] == pytest.approx((0.4, -0.3), abs=1e-9)
    # 4. ΔE_p calibration follows a three-segment path: a quasi-reversible layer whose
    #    reverse peak lies beyond E_start is found, and k_s comes back.
    model = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=1.0),))
    sim = surface.simulate(model, 7e-6, THREE)
    dep = series.peaks(sim.time, sim.potential, sim.current, THREE, "zero")["dEp_V"]
    est = deltaep.estimate_surface([0.1], [dep], n=1, alpha=0.5, n_start=0.0, n_vertex=0.4,
                                   n_vertex2=-0.3)  # fmt: skip
    assert est["status"].iloc[0] == "ok"
    assert est["k_s (s⁻¹)"].iloc[0] == pytest.approx(1.0, rel=0.05)
    # The measured-curve reader reports the second vertex it ended the reverse sweep at.
    p = deltaep.measured_peaks(sim.potential, sim.current)
    assert p["E_vertex2_V"] == pytest.approx(-0.3, abs=2e-3)
