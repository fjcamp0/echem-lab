"""EC′ behind R_u at C_dl = 0: the root path's step cap, gated.

Found while testing integrators: EC′ (k 1e4 s⁻¹) behind R_u 1 kΩ at C_dl = 0 read 3.2e-3 of
i_p on the default preset (Radau, rtol 1e-8). The reference is BDF at rtol 1e-10, refine 4:
it converges ~10× per decade of rtol, is mesh-independent to 1e-9 and its flux-form current
agrees with the drop (E - E_eff)/R_u to 1.5e-8 of i_p. The error was Radau's step control
(the current reads node 0's dc/dt from dense output no error estimate controls), not the
mesh. Fixed by capping a sweep leg's step on the root path at solution.ROOT_MAX_STEP_RT_F =
0.2 RT/F of sweep, on by default. The gate: every case of the grid (R_u 10 Ω–10 kΩ × k
1e2–1e6) at the default preset reads ≤ 1e-5 of i_p (measured ≤ 9.1e-8). BDF on the root path
was the other fix considered. The cap applies on any integrator; the tests here pin Radau,
where the error appeared (under "auto" a class (c) root-path run takes BDF:
test_e14_failure_modes.py).

The default C = 0 path is the algebraic E_eff row (solution.KIRCHHOFF_ROW), which takes the
same sweep cap (E_eff in its error norm does not control node 0's dc/dt: uncapped it read up
to 4.7e-5 of i_p on this grid): the gates run on the default (the row), and the cap's tests
take the root path explicitly (`root_path` fixture).
"""

from __future__ import annotations

import math

import numpy as np
import pytest

from echemlab import engine, solution
from echemlab.params import NUMERICS_PRESETS, Chemistry, Electrode, Numerics, Waveform

PLANAR = Electrode(area_mm2=7.07)
WAVE = Waveform("CV", 0.4, -0.8, 0.1)
TIMES = np.linspace(0, 24, 481)
RU_OHM = 1000.0
K_CHEM_S = 1e4  # reaction layer √(D/k) = 0.3 µm
GATE = 1e-5  # of i_p at the default preset (measured ≤ 9.1e-8 over the grid at 0.2 RT/F)


def _spec(ru_ohm: float = RU_OHM, k_chem_s: float = K_CHEM_S):
    """1 mM Ox + e ⇌ Red (BV, k0 0.01 cm/s, D 1e-5 cm²/s), EC′ k s⁻¹, behind R_u."""
    chem = Chemistry(kinetics="butler_volmer", k0_cm_s=0.01, D_ox_cm2_s=1e-5,
                     D_red_cm2_s=1e-5, Ru_ohm=ru_ohm, mechanism="EC'",
                     k_chem_s=k_chem_s)  # fmt: skip
    return engine.as_spec(chem)


def _current(numerics: Numerics, cdl_f: float = 0.0, integrator: str = "Radau",
             ru_ohm: float = RU_OHM, k_chem_s: float = K_CHEM_S):  # fmt: skip
    """The native run's current and, for the reference, its E and E_eff."""
    return solution.simulate(_spec(ru_ohm, k_chem_s), PLANAR, WAVE, TIMES, cdl_f, numerics,
                             _integrator=integrator)  # fmt: skip


def _reference(ru_ohm: float = RU_OHM, k_chem_s: float = K_CHEM_S):
    """BDF, rtol 1e-10 (the floor), refine 4, checked against its own drop and a coarser run."""
    ref = _current(Numerics(engine="native", rtol=1e-10, mesh_refine=4.0), integrator="BDF",
                   ru_ohm=ru_ohm, k_chem_s=k_chem_s)  # fmt: skip
    ip = np.abs(ref.current).max()
    # Kirchhoff's residual in volts: as a current, (E - E_eff)/R_u magnifies it at low R_u
    # (1e-5 of i_p at 10 Ω for ~1e-7 V; 1.5e-8 of i_p at 1 kΩ)
    residual_v = ru_ohm * np.abs(ref.current - (ref.potential - ref.potential_eff) / ru_ohm)
    assert residual_v[1:].max() < 1e-6
    # and converged: a decade looser and half the mesh agree to GATE/10, so the reference
    # resolves the gate (measured ≤ 2.0e-7 over the grid)
    coarse = _current(Numerics(engine="native", rtol=1e-9, mesh_refine=2.0), integrator="BDF",
                      ru_ohm=ru_ohm, k_chem_s=k_chem_s)  # fmt: skip
    assert np.abs(coarse.current - ref.current)[1:].max() < GATE / 10 * ip
    return ref.current, ip


@pytest.fixture(scope="module")
def reference():
    """The 1 kΩ, k 1e4 case's reference."""
    return _reference()


@pytest.fixture
def root_path(monkeypatch):
    """The state-space root as the C = 0 default (the algebraic row is the default now):
    the cap is the root path's."""
    monkeypatch.setattr(solution, "KIRCHHOFF_ROW", "root")


def _err(current, reference) -> float:
    """Largest |i - i_ref| after t = 0, relative to i_p."""
    ref, ip = reference
    return float(np.abs(current - ref)[1:].max() / ip)


def test_ecprime_cdl0_default_preset(reference):
    """The case as the app runs it: Normal preset, native engine, no C_dl, on
    the algebraic E_eff row under the root's sweep cap (uncapped the row read 6.2e-6 of
    i_p here and 4.7e-5 at 10 Ω, k 1e5: node 0's dc/dt is no better controlled there)."""
    sim = _current(Numerics(engine="native"))
    assert _err(sim.current, reference) < GATE
    assert sim.metadata["kirchhoff"] == "algebraic" and "root_path" not in sim.metadata
    assert sim.metadata["row_path"] == {"max_step_RT_F": solution.ROOT_MAX_STEP_RT_F}


def test_ecprime_cdl0_default_preset_root(reference, root_path):
    """The same case on the root path: 3.2e-3 of i_p before the cap; 1.5e-9 with it. The
    cap binds: 24 s of sweep at 0.1 V/s in steps of at most 0.2·25.7 mV, and the run
    records it."""
    sim = _current(Numerics(engine="native"))
    assert _err(sim.current, reference) < GATE
    cap = solution.ROOT_MAX_STEP_RT_F
    assert cap == 0.2 and sim.metadata["root_path"] == {"max_step_RT_F": cap}
    assert sim.metadata["integrator"]["method"] == "Radau"
    assert sim.metadata["integrator"]["steps"] >= 24.0 / (cap / (solution.F_RT * 0.1))


@pytest.mark.slow
@pytest.mark.parametrize("k_chem_s", [1e2, 1e3, 1e4, 1e5, 1e6])
@pytest.mark.parametrize("ru_ohm", [10.0, 100.0, 1e3, 1e4])
@pytest.mark.parametrize("path", ["algebraic", "root"])
def test_ecprime_cdl0_scope_grid_gate(monkeypatch, path, ru_ohm, k_chem_s):
    """The gate over the grid: every case ≤ 1e-5 of i_p at the default preset, on the
    default row (≤ 5.7e-9 capped; 4.7e-5 worst uncapped) and on the root (9.0e-3
    worst and 13/20 over 1e-5 before the cap; ≤ 9.1e-8 with it)."""
    monkeypatch.setattr(solution, "KIRCHHOFF_ROW", path)
    sim = _current(Numerics(engine="native"), ru_ohm=ru_ohm, k_chem_s=k_chem_s)
    assert sim.metadata["kirchhoff"] == path
    assert _err(sim.current, _reference(ru_ohm, k_chem_s)) < GATE


def test_ecprime_cdl0_strict_preset_is_accurate(reference):
    """Strict (rtol 1e-10, refine 2) reads the same case to 2e-6 of i_p; at k ≥ 1e5 it
    does not (1.4e-4, 8.8e-4: recorded, not tested)."""
    strict = NUMERICS_PRESETS["Strict"]
    sim = _current(Numerics(engine="native", rtol=strict.rtol, mesh_refine=strict.mesh_refine))
    assert _err(sim.current, reference) < GATE


def test_ecprime_small_cdl_default_preset_is_accurate():
    """C_dl 1 nF (R_u·C 1 µs) at the default preset reads to 1.5e-6 of i_p: the 3.2e-3 is
    the C = 0 root path's (without R_u Radau reads 1.6e-5: EC′'s own, smaller part).
    Its own BDF reference: C_dl changes the current."""
    cdl = 1e-9
    ref = _current(Numerics(engine="native", rtol=1e-10, mesh_refine=4.0), cdl, "BDF")
    sim = _current(Numerics(engine="native"), cdl)
    assert _err(sim.current, (ref.current, np.abs(ref.current).max())) < 1e-5


# ------------------------------------------------------------------ the cap's switch
def test_cap_off_reproduces_the_recorded_failure(monkeypatch, reference, root_path):
    """With the cap switched off (None) the case is the recorded 3.2e-3 again: the cap,
    not something else, is the fix; and nothing is recorded as a cap. The Jacobian
    age cap, which applies once the step cap is off, is switched off too: its pieces alone
    (scipy's Radau here) bring the case to 1.5e-5 of i_p, a stale Jacobian being part of
    what the long steps missed."""
    monkeypatch.setattr(solution, "ROOT_MAX_STEP_RT_F", None)
    monkeypatch.setattr(solution, "JAC_MAX_AGE_V", None)
    sim = _current(Numerics(engine="native"))
    assert _err(sim.current, reference) > 1e-4
    assert sim.metadata["root_path"] == {"max_step_RT_F": None}


def test_bad_cap_values_are_refused(monkeypatch, root_path):
    """A cap ≤ 0 or non-finite is a ValueError on the root path."""
    for value in (0.0, -1.0, math.nan, math.inf):
        with monkeypatch.context() as mp:
            mp.setattr(solution, "ROOT_MAX_STEP_RT_F", value)
            with pytest.raises(ValueError, match="ROOT_MAX_STEP_RT_F"):
                _current(Numerics(engine="native"))


def test_cap_leaves_other_paths_alone():
    """C_dl > 0 (the E_eff row) and R_u = 0 do not take the root path: no cap record."""
    for cdl, ru in ((1e-9, RU_OHM), (0.0, 0.0)):
        sim = _current(Numerics(engine="native"), cdl, ru_ohm=ru)
        assert "root_path" not in sim.metadata and "row_path" not in sim.metadata


def _spy_solve_ivp(monkeypatch, fail_at: float | None = None):
    """Record each solve_ivp call's span, max_step and accepted step widths; optionally
    report the first call starting at t = `fail_at` (a leg's start after t = 0) as failed,
    to force the retry (at a leg's start: a sweep leg off the C = 0 cap is several calls on
    scipy's integrators)."""
    real = solution.solve_ivp
    calls = []

    def spy(fun, t_span, y0, **kw):
        sol = real(fun, t_span, y0, **kw)
        widths = np.diff(sol.sol.ts) if sol.sol is not None else np.array([])
        calls.append({"span": tuple(t_span), "max_step": kw.get("max_step"), "widths": widths})
        hit = fail_at is not None and abs(t_span[0] - fail_at) < 1e-9
        if hit and not any(c.get("failed") for c in calls):
            calls[-1]["failed"] = True
            sol.success, sol.message = False, "injected failure"
        return sol

    monkeypatch.setattr(solution, "solve_ivp", spy)
    return calls


@pytest.mark.parametrize(
    ("wave", "times"),
    [
        (WAVE, TIMES),
        (Waveform("CV", 0.0, -0.003, 0.1), np.linspace(0, 0.06, 13)),
        (Waveform("CV", 0.4, -0.8, 1.0), np.linspace(0, 2.4, 241)),
    ],  # fmt: skip
    ids=["0.1 V/s", "legs shorter than the cap", "1 V/s"],
)
def test_cap_per_sweep_leg(monkeypatch, wave, times, root_path):
    """Every sweep leg, either direction, is called with max_step = 0.2·(RT/F)/|v| and no
    accepted step is wider (the total step count alone does not
    show it); legs shorter than the cap end at their bound. One call per leg: a capped leg
    takes no Jacobian-age pieces (solution.py, root_capped)."""
    calls = _spy_solve_ivp(monkeypatch)
    solution.simulate(_spec(), PLANAR, wave, times, 0.0, Numerics(engine="native"))
    cap = 0.2 / (solution.F_RT * wave.scan_rate_V_s)
    assert len(calls) == 2  # down and back
    for c in calls:
        assert c["max_step"] == pytest.approx(cap, rel=1e-12)
        assert c["widths"].max() <= cap * (1 + 1e-9)
        assert c["span"][1] == pytest.approx(times[-1] if c is calls[-1] else times[-1] / 2)


def test_hold_is_not_capped(monkeypatch, root_path):
    """A CA step is a hold (v = 0): no max_step, whatever the root path."""
    calls = _spy_solve_ivp(monkeypatch)
    wave = Waveform("CA", E_start=0.4, E_step=-0.8, duration_s=1.0)
    sim = solution.simulate(_spec(), PLANAR, wave, np.linspace(0, 1, 101), 0.0,
                            Numerics(engine="native"))  # fmt: skip
    assert calls and all(c["max_step"] is None for c in calls)
    assert sim.metadata["root_path"] == {"max_step_RT_F": 0.2}


@pytest.mark.parametrize("path", ["root", "algebraic"])
def test_retry_in_local_time_keeps_the_cap(monkeypatch, path):
    """When a leg starting after t = 0 fails, _solve_local's retry runs with the same cap,
    on the root and on the default row."""
    monkeypatch.setattr(solution, "KIRCHHOFF_ROW", path)
    calls = _spy_solve_ivp(monkeypatch, fail_at=TIMES[-1] / 2)  # the return leg
    sim = solution.simulate(
        _spec(), PLANAR, WAVE, TIMES, 0.0, Numerics(engine="native"), _integrator="Radau"
    )  # fmt: skip (BDF would keep the root)
    assert sim.metadata["kirchhoff"] == path
    assert sim.metadata.get("legs_retried") == 1
    cap = 0.2 / (solution.F_RT * 0.1)
    failed = next(i for i, c in enumerate(calls) if c.get("failed"))
    retry = calls[failed + 1]
    assert retry["span"][0] == 0.0  # local time τ = t - t0
    assert retry["max_step"] == pytest.approx(cap, rel=1e-12)
    assert retry["widths"].max() <= cap * (1 + 1e-9)


def test_the_algebraic_row_takes_the_cap(monkeypatch):
    """The default C = 0 path (the algebraic row of a current function) takes the
    same sweep-leg cap on every sweep leg (its retry: test_retry_in_local_time_keeps_the_cap)."""
    calls = _spy_solve_ivp(monkeypatch)
    sim = solution.simulate(_spec(), PLANAR, WAVE, TIMES, 0.0, Numerics(engine="native"))
    assert sim.metadata["kirchhoff"] == "algebraic"
    cap = 0.2 / (solution.F_RT * 0.1)
    assert len(calls) == 2
    for c in calls:
        assert c["max_step"] == pytest.approx(cap, rel=1e-12)
        assert c["widths"].max() <= cap * (1 + 1e-9)


@pytest.mark.slow
def test_the_uncapped_row_misses_the_gate(monkeypatch):
    """Why the row takes the cap: without it the grid case 10 Ω, k 1e5 errs above the gate
    (measured 4.7e-5 of i_p; 1.8e-9 capped)."""
    ref = _reference(10.0, 1e5)
    monkeypatch.setattr(solution, "ROOT_MAX_STEP_RT_F", None)
    sim = _current(Numerics(engine="native"), ru_ohm=10.0, k_chem_s=1e5)
    assert sim.metadata["kirchhoff"] == "algebraic"
    assert _err(sim.current, ref) > GATE
