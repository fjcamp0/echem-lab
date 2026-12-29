"""
test_second_order_fronts.py — reaction fronts of second-order chemistry on the fixed grid.

Three cases (the test names carry the labels d7, d8, d9), with no negative concentrations
checked on the first and the third. They pass on the fixed expanding grid, whose first step
resolves the step's reaction length √(D_min/(k·c_max^(n−1))) (solution.mesh_lengths). No
grid is tuned for them.

- D7, substrate-depletion front: B + Y → A, Y at excess 1 (Chen 2020's "titration"
  pre-peak), k c_Y 10³ and 10⁶ s⁻¹. No closed form: grid refinement (Richardson estimate of
  the refine-1 error ≤ 5e-5 of i_p; the refinement ratio, ≥ 3.5 above a 1e-5 floor) and
  Soft Potato 3.4.2 live within 1e-4 of i_p (measured 7.0–7.3e-5; skipped without it).
- D8, EE with comproportionation A + C ⇌ 2B at equal D (Amatore 2010): with equal D the
  sums 2c_A + c_B and c_A − c_C obey pure diffusion in the discrete scheme too, so the CV
  does not depend on k_f; max |i(k_f) − i(0)| ≤ 2e-5 of i_p on the same mesh, k_f 10³ to
  5·10¹⁰ M⁻¹ s⁻¹. A conservation check: it does not test front resolution.
- D9, the same with D_B = 4D, a real front (the CV moves by 28 % at k_f ≥ 10⁶): against a
  refine-8 Richardson reference, ≤ 5e-5 of i_p at the default grid for k_f 10⁹ and
  5·10¹⁰. The bare diffusion mesh (no reaction length) misses it, as it should.

EE of Amatore 2010, set up as follows: A₀ 1 mM, D 10⁻⁵ cm² s⁻¹, E₁⁰ 0.2 V, E₂⁰ −0.2 V,
k⁰ 100 cm s⁻¹, 1 V s⁻¹ from 0.5 to −0.5 V and back; k_b = k_f/K with K = exp(F·0.4/RT),
the comproportionation constant the two E⁰ fix (Wegscheider).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from echemlab import engine, solution
from echemlab.mechanism import ChemicalStep, ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import Electrode, Numerics, Waveform

ELECTRODE = Electrode()
D_CM2_S = 1e-5
EE_WAVE = Waveform("CV", 0.5, -0.5, 1.0)
CAT_WAVE = Waveform("CV", 0.4, -0.4, 0.1)
ATOL_FLOOR = -1e-8  # no negative concentrations: mol m⁻³ (= mM), the core's atol
REFINE_FLOOR = 1e-5  # below it a refinement ratio is noise


def _times(wave: Waveform, n: int = 2001) -> np.ndarray:
    """Output times of a CV: n points over both legs (the vertex is point n // 2)."""
    return np.linspace(0.0, 2 * abs(wave.E_start - wave.E_vertex) / wave.scan_rate_V_s, n)


def _run(spec: MechanismSpec, wave: Waveform, refine: float = 1.0):
    """The core at the default preset (mesh_refine as given), sampled current."""
    numerics = Numerics(engine="native", mesh_refine=refine)
    return solution.simulate(spec, ELECTRODE, wave, t_eval=_times(wave), numerics=numerics)


def _c_min(sim) -> float:
    """Lowest concentration (mM = mol m⁻³) anywhere at any output time."""
    return min(float(np.min(p)) for p in sim.profiles.values())


def ee(k_f: float, d_b: float = D_CM2_S) -> MechanismSpec:
    """A + e ⇌ B (0.2 V), B + e ⇌ C (−0.2 V), A + C ⇌ 2B at k_f, k_b = k_f/K (none at 0)."""
    big_k = math.exp(solution.F_RT * 0.4)  # Wegscheider: K = exp(F(E₁⁰ − E₂⁰)/RT)
    species = (SpeciesSpec("A", D_CM2_S, 1.0), SpeciesSpec("B", d_b), SpeciesSpec("C", D_CM2_S))
    transfers = (ElectronTransfer("A", "B", 0.2, k0_cm_s=100.0, alpha=0.5),
                 ElectronTransfer("B", "C", -0.2, k0_cm_s=100.0, alpha=0.5))  # fmt: skip
    step = ChemicalStep("second_order", ("A", "C"), ("B", "B"), k_f, kb=k_f / big_k)
    return MechanismSpec("EE", species, transfers, (step,) if k_f else ())


def catalysis(k_cy: float, excess: float = 1.0) -> MechanismSpec:
    """A + e ⇌ B, B + Y → A with c_Y = excess · c_A (k = k c_Y / c_Y in M⁻¹ s⁻¹)."""
    k = k_cy / (excess * 1e-3)
    species = (SpeciesSpec("A", D_CM2_S, 1.0), SpeciesSpec("B", D_CM2_S),
               SpeciesSpec("Y", D_CM2_S, excess), SpeciesSpec("Z", D_CM2_S))  # fmt: skip
    return MechanismSpec(
        "catalysis", species, (ElectronTransfer("A", "B", 0.0, k0_cm_s=100.0, alpha=0.5),),
        (ChemicalStep("second_order", ("B", "Y"), ("A",), k),),
    )  # fmt: skip


# ---------------------------------------------------------------- D7
@pytest.mark.parametrize("k_cy", [1e3, pytest.param(1e6, marks=pytest.mark.slow)])
def test_d7_substrate_depletion_front_converges_on_the_fixed_grid(k_cy):
    """D7: refine 1, 2, 4; the refine-1 error by Richardson (r4 + (r4 − r2)/3) ≤ 5e-5 of
    i_p, the ratio |r2 − r1|/|r4 − r2| ≥ 3.5 where |r2 − r1| is above the 1e-5 floor; no
    negative concentrations."""
    runs = {r: _run(catalysis(k_cy), CAT_WAVE, r) for r in (1, 2, 4)}
    cur = {r: s.current for r, s in runs.items()}
    i_p = float(np.max(np.abs(cur[4])))
    best = cur[4] + (cur[4] - cur[2]) / 3  # second order in space: error ÷ 4 per refinement
    err = float(np.max(np.abs(cur[1] - best))) / i_p
    d21 = float(np.max(np.abs(cur[2] - cur[1]))) / i_p
    d42 = float(np.max(np.abs(cur[4] - cur[2]))) / i_p
    c_min = min(_c_min(s) for s in runs.values())
    print(f"D7 k c_Y {k_cy:.0e}: refine-1 error {err:.2e}, |r2-r1| {d21:.2e}, "
          f"|r4-r2| {d42:.2e}, ratio {d21 / d42:.2f}, nodes {len(runs[1].x)}, "
          f"min c {c_min:.1e}")  # fmt: skip
    assert err <= 5e-5
    if d21 > REFINE_FLOOR:
        assert d21 / d42 >= 3.5
    assert c_min >= ATOL_FLOOR


@pytest.mark.parametrize("k_cy", [1e3, pytest.param(1e6, marks=pytest.mark.slow)])
def test_d7_substrate_depletion_front_against_soft_potato_live(k_cy, softpotato_live):
    """D7 golden: the core against the installed Soft Potato 3.4.2 within 1e-4 of i_p, both
    sampled at the same times (measured 7.0–7.3e-5); skipped without the `crosscheck`
    extra. Not the only check of the front: D7's refinement test above runs without it."""
    t = _times(CAT_WAVE)
    nat = engine.run(catalysis(k_cy), ELECTRODE, CAT_WAVE, t_eval=t, average=False).current
    ref = softpotato_live.run(catalysis(k_cy), ELECTRODE, CAT_WAVE, t_eval=t,
                              average=False).current  # fmt: skip
    dev = float(np.max(np.abs(nat - ref)) / np.max(np.abs(ref)))
    print(f"D7 k c_Y {k_cy:.0e}: core vs Soft Potato {dev:.2e} <= 1e-4")
    assert dev <= 1e-4


# ---------------------------------------------------------------- D8
@pytest.mark.parametrize("k_f", [1e3, 1e6, 1e9, pytest.param(5e10, marks=pytest.mark.slow)])
def test_d8_ee_comproportionation_at_equal_d_leaves_the_cv_unchanged(k_f, monkeypatch):
    """D8: max |i(k_f) − i(0)| ≤ 2e-5 of i_p, the k_f = 0 run on the k_f run's own mesh
    (mesh_lengths pinned to the step's lengths, so both runs share the grid)."""
    sim = _run(ee(k_f), EE_WAVE)
    lengths = solution.mesh_lengths(ee(k_f), ELECTRODE)
    monkeypatch.setattr(solution, "mesh_lengths", lambda spec, electrode: list(lengths))
    ref = _run(ee(0.0), EE_WAVE)
    assert np.array_equal(sim.x, ref.x)
    dev = float(np.max(np.abs(sim.current - ref.current)) / np.max(np.abs(ref.current)))
    print(f"D8 k_f {k_f:.0e}: max|i(k_f) - i(0)| {dev:.2e} of i_p, nodes {len(sim.x)}")
    assert dev <= 2e-5


# ---------------------------------------------------------------- D9
@pytest.mark.slow
@pytest.mark.parametrize("k_f", [1e9, 5e10])
def test_d9_ee_front_with_unequal_d_against_a_refined_reference(k_f, monkeypatch):
    """D9: the default grid within 5e-5 of i_p of the refine-8 Richardson reference
    (r8 + (r8 − r4)/3; measured 2.2–2.4e-5); no negative concentrations. The bare
    diffusion mesh (the step's reaction length left out of mesh_lengths) is worse than the
    bound, so the bound tests the mesh rule (2.4–6.3e-4 there)."""
    spec = ee(k_f, 4 * D_CM2_S)
    runs = {r: _run(spec, EE_WAVE, r) for r in (1, 4, 8)}
    best = runs[8].current + (runs[8].current - runs[4].current) / 3
    i_p = float(np.max(np.abs(best)))
    err = float(np.max(np.abs(runs[1].current - best))) / i_p
    c_min = min(_c_min(s) for s in runs.values())
    monkeypatch.setattr(solution, "mesh_lengths", lambda spec, electrode: [])
    bare = float(np.max(np.abs(_run(spec, EE_WAVE).current - best))) / i_p
    print(f"D9 k_f {k_f:.0e}: default grid {err:.2e} ({len(runs[1].x)} nodes), |r8-r4| "
          f"{float(np.max(np.abs(runs[8].current - runs[4].current))) / i_p:.2e}, bare "
          f"diffusion mesh {bare:.2e}, min c {c_min:.1e}")  # fmt: skip
    assert err <= 5e-5
    assert bare > 5e-5
    assert c_min >= ATOL_FLOOR
