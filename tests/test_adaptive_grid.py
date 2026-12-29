"""test_adaptive_grid.py — the opt-in adaptive grid (echem-lab 2.0).

Validation logic. `Numerics(grid="adaptive")` runs a coarse first run, plans a static patch
from it (echemlab.grid: Compton 2014 eq. 4.8's dense patch from the electrode to X_s, X_s
from the curvature indicator and Amatore 2010's eq. 9 on the reaction rates) and runs again
on the patched grid. Here:

a. the map: an empty patch is the geometric mesh and its box1Y weights to round-off; the
   option is validated, recorded only when on, and kept by refined();
b. closed forms on the adaptive grid (an adaptive grid must not lose accuracy where no
   front exists): Cottrell and the EC′ step to its plateau, within the fixed grid's
   DEFAULT_TOL;
c. the accuracy gate with the policy on (with it off, the same cases run unchanged in
   test_second_order_fronts.py and test_core_weights.py): the thin reaction layer, the
   substrate-depletion front, and the EE front at equal and unequal D;
d. the refine-1 convergence check on the adaptive grid: absolute bound and ratio above the
   1e-5 floor; |Δ|/3 and |Δ|·r/(r − 1) printed beside the true error, not asserted;
e. fits: the grid is frozen per Jacobian (every perturbed run on its base point's plan).

Measured values (Normal preset, refine 1) in each docstring; the node count and wall time
against the fixed grid are not asserted.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
import test_core_weights as cw
import test_second_order_fronts as fr

from echemlab import config, fit, grid, solution
from echemlab.params import Chemistry, Numerics, Waveform, numerics_record

ADAPTIVE = Numerics(engine="native", grid="adaptive")


def _ee_run(spec, wave, refine=1.0, policy="adaptive", plan=None):
    """The core on the EE/catalysis electrode, sampled current, given grid policy."""
    num = Numerics(engine="native", mesh_refine=refine, grid=policy, grid_plan=plan)
    return solution.simulate(spec, fr.ELECTRODE, wave, t_eval=fr._times(wave), numerics=num)


def _cw_run(chem, wave, refine=1.0, t=None):
    """test_core_weights' native run on the adaptive grid."""
    num = Numerics(engine="native", mesh_refine=refine, grid="adaptive")
    return solution.simulate(cw._spec(chem), cw.EL, wave, t, numerics=num)


# ------------------------------------------------------------------ a. the map itself
def test_an_empty_patch_is_the_geometric_mesh_and_its_weights():
    """No node asks for a patch: the plan is the first run's mesh, x and box1Y's (vol, gf)
    to 1e-11 relative, planar and spherical (the map's Φ' is (x + 1/a)·ln γ exactly)."""
    x = solution._mesh(fr.ee(0.0), fr.ELECTRODE, 2.0, Numerics(), 1e-3)
    first = type("First", (), {"x": x, "time": np.zeros(1),
                               "profiles": {"A": np.ones((1, x.size))}})()  # fmt: skip
    p = grid.plan(first, Numerics())
    assert p.patched == 0 and p.x.size == x.size
    assert np.allclose(p.x, x, rtol=1e-11, atol=0.0)
    for geometry, r0 in (("planar", None), ("sphere", 1e-5)):
        vol, gf = solution._metric(x, "box1Y", geometry, r0)
        v2, g2 = grid.plan_weights(p, geometry, r0)
        assert np.allclose(v2[:-1], vol[:-1], rtol=1e-11, atol=0.0)
        assert np.allclose(g2, gf, rtol=1e-11, atol=0.0)


def test_a_patch_compresses_the_map_up_to_its_edge_and_conserves_the_domain():
    """A curvature spike at one node: spacing ÷ m from the electrode to one interval past
    it (eq. 4.8 with X_s from the first run), smooth growth after, same domain end."""
    x = solution._mesh(fr.ee(0.0), fr.ELECTRODE, 2.0, Numerics(), 1e-3)
    prof = np.zeros((2, x.size))
    j = 40
    prof[1, j] = 1.0  # second differences 1, 2, 1 at nodes j − 1, j, j + 1
    first = type("First", (), {"x": x, "time": np.array([0.0, 1.0]),
                               "profiles": {"A": prof}})()  # fmt: skip
    p = grid.plan(first, Numerics())
    assert p.divide == pytest.approx(math.sqrt(2.0 / grid.PATCH_TARGET))  # d2 = 2 at node j
    assert p.x_s == pytest.approx(x[j + 2])
    h_new, h_old = np.diff(p.x), np.diff(x)
    assert p.dphi[0] == pytest.approx(grid._fixed_spacing(x)[0] / p.divide, rel=1e-9)
    assert h_new[0] < h_old[0] / (0.9 * p.divide)
    assert p.x[-1] >= x[-1] * (1 - 1e-12) and p.x[-2] < x[-1]
    ratios = h_new[1:] / h_new[:-1]
    assert ratios.max() < 1.06 and ratios.min() > 0.99  # graded: no spacing jump


def test_the_option_is_validated_recorded_when_on_and_refined_with_its_policy():
    """grid ∈ GRID_POLICIES; numerics_record and fit.yaml omit `fixed` and the plan;
    refined() keeps the policy and drops a frozen plan."""
    with pytest.raises(ValueError, match="grid must be one of"):
        Numerics(grid="moving").validate()
    with pytest.raises(ValueError, match="grid_plan"):
        Numerics(grid_plan={"x": [0.0]}).validate()
    assert "grid" not in numerics_record(Numerics())
    rec = numerics_record(ADAPTIVE)
    assert rec["grid"] == "adaptive" and "grid_plan" not in rec
    frozen = replace(ADAPTIVE, grid_plan=object())
    assert frozen == ADAPTIVE and hash(frozen) == hash(ADAPTIVE)  # the plan is not compared
    assert "grid_plan" not in numerics_record(frozen)
    assert ADAPTIVE.refined().grid == "adaptive" and frozen.refined().grid_plan is None
    cfg = config.FitConfig(Chemistry(), cw.EL, Waveform("CV"), fit=["E0_V"], numerics=ADAPTIVE)
    text = config.to_yaml(cfg)
    assert "grid: adaptive" in text and "grid_plan" not in text
    assert config.from_yaml(text).numerics.grid == "adaptive"
    assert "grid:" not in config.to_yaml(replace(cfg, numerics=Numerics()))


def test_an_adaptive_run_records_its_plan_and_a_frozen_plan_reproduces_it():
    """metadata["grid"] and SimResult.grid_plan; the same plan handed back gives the
    same nodes and the same current (the fit's frozen Jacobian columns rely on it)."""
    spec = fr.catalysis(1e3)
    sim = _ee_run(spec, fr.CAT_WAVE)
    rec = sim.metadata["grid"]
    assert rec["policy"] == "adaptive" and rec["nodes"] == sim.x.size
    again = _ee_run(spec, fr.CAT_WAVE, plan=sim.grid_plan)
    assert np.array_equal(again.x, sim.x)
    assert np.array_equal(again.current, sim.current)
    assert again.metadata["grid"]["plan"] == "given"
    assert "grid" not in _ee_run(spec, fr.CAT_WAVE, policy="fixed").metadata


# --------------------------------------------- b. closed forms where no front exists
def test_cottrell_a1_on_the_adaptive_grid():
    """The Cottrell step on the adaptive grid within DEFAULT_TOL of Cottrell (fixed grid
    2.4e-5; adaptive: no patch, the same grid, the same 2.4e-5)."""
    chem = Chemistry()
    res = _cw_run(chem, cw.STEP, t=cw.T_STEP)
    ref = cw._cottrell(chem, cw.T_STEP[1:])
    err = float(np.max(np.abs(np.abs(res.current[1:]) - ref) / ref))
    print(f"A1 adaptive: {err:.2e}, nodes {res.x.size}, {res.metadata['grid']}")
    assert err <= cw.DEFAULT_TOL


def test_ec_prime_plateau_c4_on_the_adaptive_grid():
    """The EC′ step (k = 1e2 s⁻¹, Delahay–Stiehl to its plateau √(Dk)) on the adaptive
    grid within DEFAULT_TOL (fixed 2.3e-5)."""
    k = 1e2
    chem = Chemistry(mechanism="EC'", k_chem_s=k)
    res = _cw_run(chem, cw.STEP, t=cw.T_STEP)
    ref = cw._catalytic(chem, k, cw.T_STEP[1:])
    err = float(np.max(np.abs(res.current[1:] + ref) / ref))
    print(f"C4 adaptive: {err:.2e}, nodes {res.x.size}, {res.metadata['grid']}")
    assert err <= cw.DEFAULT_TOL


# ---------------------------------------------------------- c. the accuracy gate, on
@pytest.mark.slow
def test_c10_thin_reaction_layer_on_the_adaptive_grid():
    """The thin reaction layer (EC, k = 1e6 s⁻¹) with the policy on: refine-1 against
    refine 8 (both adaptive) ≤ 5e-6 of i_p. No ratio test (its bound is below the 1e-5
    floor). ~25 s."""
    chem = Chemistry(mechanism="EC", k_chem_s=1e6)
    wave = Waveform("CV", 0.5, -0.5, 0.1)
    t = solution._output_times(wave, solution._programme(wave), None)
    coarse = _cw_run(chem, wave, t=t)
    fine = _cw_run(chem, wave, refine=8.0, t=t).current
    err = float(np.max(np.abs(coarse.current - fine)) / np.max(np.abs(fine)))
    print(f"C10 adaptive: {err:.2e}, nodes {coarse.x.size}, {coarse.metadata['grid']}")
    assert err <= 5e-6


@pytest.mark.slow
@pytest.mark.parametrize("k_cy", [1e3, 1e6])
def test_d7_substrate_depletion_front_on_the_adaptive_grid(k_cy):
    """The substrate-depletion front with the policy on: refine 1, 2, 4 (each adaptive);
    Richardson refine-1 error ≤ 5e-5 of i_p, the ratio ≥ 3.5 where |r2 − r1| > 1e-5."""
    runs = {r: _ee_run(fr.catalysis(k_cy), fr.CAT_WAVE, r) for r in (1, 2, 4)}
    cur = {r: s.current for r, s in runs.items()}
    i_p = float(np.max(np.abs(cur[4])))
    best = cur[4] + (cur[4] - cur[2]) / 3
    err = float(np.max(np.abs(cur[1] - best))) / i_p
    d21 = float(np.max(np.abs(cur[2] - cur[1]))) / i_p
    d42 = float(np.max(np.abs(cur[4] - cur[2]))) / i_p
    c_min = min(fr._c_min(s) for s in runs.values())
    nodes = [s.x.size for s in runs.values()]
    print(f"D7 adaptive k c_Y {k_cy:.0e}: error {err:.2e}, |r2-r1| {d21:.2e}, ratio "
          f"{d21 / d42:.2f}, nodes {nodes}, min c {c_min:.1e}")  # fmt: skip
    assert err <= 5e-5
    if d21 > fr.REFINE_FLOOR:
        assert d21 / d42 >= 3.5
    assert c_min >= fr.ATOL_FLOOR


@pytest.mark.slow
@pytest.mark.parametrize("k_f", [1e3, 1e6, 1e9, 5e10])
def test_d8_ee_at_equal_d_on_the_adaptive_grid(k_f):
    """EE at equal D with the policy on: the k_f run on its own adaptive grid, the k_f = 0
    run on that frozen plan (same nodes); max |i(k_f) − i(0)| ≤ 2e-5 of i_p."""
    sim = _ee_run(fr.ee(k_f), fr.EE_WAVE)
    ref = _ee_run(fr.ee(0.0), fr.EE_WAVE, plan=sim.grid_plan)
    assert np.array_equal(sim.x, ref.x)
    dev = float(np.max(np.abs(sim.current - ref.current)) / np.max(np.abs(ref.current)))
    print(f"D8 adaptive k_f {k_f:.0e}: {dev:.2e}, nodes {sim.x.size}")
    assert dev <= 2e-5


@pytest.mark.slow
@pytest.mark.parametrize("k_f", [1e9, 5e10])
def test_d9_ee_front_with_unequal_d_on_the_adaptive_grid(k_f):
    """The EE front at unequal D with the policy on: within 5e-5 of i_p of the fixed grid's
    refine-8 Richardson reference (r8 + (r8 − r4)/3). Fixed grid 2.7e-6 / 8.6e-6 (493 / 592
    nodes)."""
    spec = fr.ee(k_f, 4 * fr.D_CM2_S)
    r4, r8 = (_ee_run(spec, fr.EE_WAVE, r, "fixed").current for r in (4, 8))
    best = r8 + (r8 - r4) / 3
    sim = _ee_run(spec, fr.EE_WAVE)
    err = float(np.max(np.abs(sim.current - best)) / np.max(np.abs(best)))
    print(f"D9 adaptive k_f {k_f:.0e}: {err:.2e}, {sim.metadata['grid']}")
    assert err <= 5e-5
    assert fr._c_min(sim) >= fr.ATOL_FLOOR


# ------------------------------- d. the refine-1 convergence check on the adaptive grid
@pytest.mark.slow
@pytest.mark.parametrize("name", ["A1", "C4", "A3"])
def test_i1_on_the_adaptive_grid(name):
    """The refine-1 convergence check with the policy on (A1 Cottrell, C4 EC′ step, A3
    reversible-CV peak): refine-1 error against Richardson from refine 4 and 8 ≤
    5e-5 (each case's own tolerance); ratio ≥ 3.5 where err(1) > 1e-5; |Δ|/3 and the
    Richardson |Δ|·r/(r − 1) recorded beside the true error, not asserted."""
    chem = Chemistry(mechanism="EC'", k_chem_s=1e2) if name == "C4" else Chemistry()
    if name == "A3":

        def run(r):
            """The reversible-CV case's quantity: the cathodic peak current."""
            return np.array([cw._cv_peaks(_cw_run(chem, cw.CV, refine=r), 11.0)[0][1]])
    else:

        def run(r):
            """The two step cases' quantity: |i(t)| after the step."""
            return np.abs(_cw_run(chem, cw.STEP, refine=r, t=cw.T_STEP).current[1:])

    q = {r: run(r) for r in (1.0, 2.0, 4.0, 8.0)}
    ref = (4 * q[8.0] - q[4.0]) / 3
    s = np.abs(ref)
    err = {r: float(np.max(np.abs(q[r] - ref) / s)) for r in (1.0, 2.0)}
    ratio = err[1.0] / err[2.0]
    delta = float(np.max(np.abs(q[1.0] - q[2.0]) / s))
    rich = delta * ratio / (ratio - 1) if ratio > 1 else math.nan
    print(f"I1 adaptive {name}: err1 {err[1.0]:.3g}, ratio {ratio:.3g}, |Δ|/3 "
          f"{delta / 3:.3g}, Richardson |Δ|r/(r−1) {rich:.3g}")  # fmt: skip
    assert err[1.0] <= cw.DEFAULT_TOL
    if err[1.0] > 1e-5:
        assert ratio >= 3.5


# ----------------------------------------------------------------------------- e. fits
@pytest.mark.slow
@pytest.mark.parametrize("sens", ["auto", "off"])
def test_a_fit_freezes_the_grid_per_jacobian(monkeypatch, sens):
    """Every run of a fit with the adaptive grid is either a first run (one per base
    point and sweep) or a run on a frozen plan; the perturbed runs of a Jacobian reuse
    their base point's plan, so there are fewer plans than runs; the fit recovers k.
    "off": scipy's finite differences alone, the path that replanned every column on
    SciPy < 1.16 before fit's frozen_jacobian."""
    monkeypatch.setattr(fit, "FIT_SENSITIVITIES", sens)
    truth = Chemistry(mechanism="EC'", k_chem_s=30.0)
    wave = Waveform("CV", 0.4, -0.4, 0.1)
    sim = solution.simulate(cw._spec(truth), cw.EL, wave, None, numerics=ADAPTIVE)
    seen: list = []
    real = solution.simulate

    def spy(*args, **kw):
        """Record the grid plan each run was handed."""
        num = kw.get("numerics", args[5] if len(args) > 5 else None)
        seen.append(getattr(num, "grid_plan", None))
        return real(*args, **kw)

    monkeypatch.setattr(solution, "simulate", spy)
    sweep = fit.Sweep("cv", sim.potential, sim.current, wave, time_s=sim.time)
    guess = replace(truth, k_chem_s=10.0)
    out = fit.fit_sweeps([sweep], guess, cw.EL, ["k_chem_s"], workers=1,
                         numerics=ADAPTIVE, max_evaluations=12,
                         resolution_check=False)  # fmt: skip
    firsts = [p for p in seen if isinstance(p, str)]
    planned = [p for p in seen if isinstance(p, grid.GridPlan)]
    assert len(firsts) + len(planned) == len(seen)  # no run planned its own grid
    assert 0 < len({id(p) for p in planned}) <= len(firsts) < len(planned)
    assert out.values["k_chem_s"] == pytest.approx(30.0, rel=0.02)


# ------------------------------------- regressions
def _profiles_run(x, time, **profiles):
    """A stand-in first run: nodes, times and profiles (mM)."""
    return type("First", (), {"x": np.asarray(x, float), "time": np.asarray(time, float),
                              "profiles": profiles})()  # fmt: skip


def test_reaction_extent_squares_a_shorthand_second_order_step():
    """2 B ⇌ P at equilibrium (k c_B² = k_b c_P) has no net rate: eq. 9 finds no front.
    Read as first order in B (k·c_B), it reported the whole domain."""
    from echemlab.mechanism import ChemicalStep, MechanismSpec, SpeciesSpec

    k, kb, c_b = 1e3, 1e3, 1.0  # M⁻¹ s⁻¹, s⁻¹, mM: k/1000·c_B² = 1e-3 = kb·c_P
    spec = MechanismSpec(
        "dim", (SpeciesSpec("B", 1e-5, c_b), SpeciesSpec("P", 1e-5, 1e-3)), (),
        (ChemicalStep("dimerization", ("B",), ("P",), k, kb=kb),),
    )  # fmt: skip
    x = np.linspace(0.0, 1e-4, 50)
    first = _profiles_run(x, [0.0, 1.0], B=np.full((2, 50), c_b), P=np.full((2, 50), 1e-3))
    assert grid.reaction_extent(spec, first) == 0.0
    off = _profiles_run(x, [0.0, 1.0], B=np.full((2, 50), c_b), P=np.zeros((2, 50)))
    assert grid.reaction_extent(spec, off) == pytest.approx(x[-1])


def test_jump_mask_is_local_to_each_sample():
    """A jump at t = 0 masks only the t = 0 sample, even with a long final hold: the
    1e-4 s sample's curvature still counts (the tolerance was the last time's)."""
    x = np.linspace(0.0, 1.0, 5)
    prof = np.zeros((3, 5))
    prof[1, 2] = 1.0  # curvature at t = 1e-4 s only
    ind = grid.indicator(x, {"A": prof}, np.array([0.0, 1e-4, 1e6]), [0.0])
    assert ind.max() == pytest.approx(2.0)
    at_jump = grid.indicator(x, {"A": prof[[1, 0, 0]]}, np.array([0.0, 1e-4, 1e6]), [0.0])
    assert at_jump.max() == 0.0


def test_a_plan_handed_to_the_box1_switch_is_not_reported():
    """_metric_scheme "box1" (tests only) runs the fixed grid whatever plan it is handed;
    the result neither carries nor records that plan."""
    spec = fr.catalysis(1e3)
    plan = _ee_run(spec, fr.CAT_WAVE).grid_plan
    num = Numerics(engine="native", grid="adaptive", grid_plan=plan)
    sim = solution.simulate(spec, fr.ELECTRODE, fr.CAT_WAVE, t_eval=fr._times(fr.CAT_WAVE),
                            numerics=num, _metric_scheme="box1")  # fmt: skip
    assert sim.grid_plan is None and "grid" not in sim.metadata
    assert sim.x.size != plan.x.size


def test_a_file_cannot_set_the_internal_grid_plan():
    """numerics.grid_plan (a fit's frozen grid, the first-run marker) is refused in a
    fit.yaml: `grid_plan: first run` loaded and silently ran the coarse mesh."""
    cfg = config.FitConfig(Chemistry(), cw.EL, Waveform("CV"), fit=["E0_V"], numerics=ADAPTIVE)
    text = config.to_yaml(cfg).replace("grid: adaptive", "grid: adaptive\n  grid_plan: first run")
    with pytest.raises(ValueError, match="grid_plan is internal"):
        config.from_yaml(text)
