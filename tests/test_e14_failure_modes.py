"""Failure modes behind R_u at C = 0, run or refused by name.

Failure modes of the algebraic E_eff row: the three separate checks on
g_z = −1/R_u − ∂i_F/∂E_eff, (a) index 1 (lost only where g_z = 0), (b) uniqueness of
the root (NDR steeper than −1/R_u can give several), (c) stability of the fast mode at
small C > 0 (needs g_z < 0), each with a law that has an NDR region.

Cases (pass = runs and meets its reference; refuse = raises naming the class, never hangs):

- the extreme case (R_u 1e4 Ω, k_s 1e6 s⁻¹, CV to 3 V at 1 V/s, C_dl = 0): a single
  layer couple, a chain and a square run (charge F·A·Γ per electron, finite current); a mixed
  model and a solution couple refuse with the class (solution.ROOT_FAILURE_HINT); each under
  a wall cap (`_capped`). Its finite current is the check that the root gives no NaN far
  past the wave.
- the 1.0 example `mixed_model.yaml` (tests/fixtures/v1_0) at R_u 1 kΩ (a step-size failure
  at t = 9.6 s): refused with the class; the remedy the message names (C_dl > 0) runs; the
  algebraic E_eff row (now the default) runs it at rtol 1e-8 and 1e-10 (the vertex's index-1
  Newton once looped on round-off there) and agrees with its rtol-1e-9 run.
- (a), (b), (c) with a test-only cubic law i_F = A·j₀(u³ − 3u), u = E_eff/w: check_block
  flags its negative ∂i_F/∂E_eff (a block's contract is ∂i_F/∂E_eff ≥ 0); mild NDR
  (steepness s = R_u·max(−∂i_F/∂E_eff) = 0.5, one root, g_z < 0 throughout) runs on the
  root, the algebraic row and at small C against brentq; steep NDR (s = 3, three roots
  for |E| < E_fold) is refused at C = 0 on the root (KirchhoffSlopeError) and on the
  algebraic row, and at C = 1 nF follows the stable branches (g_z < 0) with jumps at the
  folds (g_z = 0).
- zero current and E_eff = E_start at an equilibrium start, E_eff continuous across the
  vertex, for a chain, a square and a mixed model behind R_u at C = 0 (the single couple and
  the Nernst row: test_kirchhoff_row.py, test_algebraic_rows.py).
- R_u(θ) at C = 0 on the algebraic row against a hand integration (the mixing law reads
  θ, not E_eff; an E_eff law is refused there: test_algebraic_rows.py).

References: brentq on the Kirchhoff residual and a branch-tracking root of the cubic (exact
for a current that depends on E_eff alone), F·A·Γ, hand integration
(test_ru_law_core._hand).
"""

from __future__ import annotations

import contextlib
import math
import signal
import sys
import threading
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.optimize import brentq
from test_ru_law_core import EL as LAW_EL
from test_ru_law_core import LAW_CV, LAYER_SPEC, _hand, _mixing_block

from echemlab import config, engine, layers, mixed, solution, surface
from echemlab.elements import CellResistance, MixingResistance
from echemlab.mechanism import MechanismSpec
from echemlab.params import Chemistry, Electrode, Numerics, Pulse, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel, SurfaceSquare

F = solution.FARADAY
AREA_MM2 = 7.07
AREA = AREA_MM2 * 1e-6  # m²
EL = Electrode(area_mm2=AREA_MM2)
NATIVE = Numerics(engine="native")
GAMMA = 1e-6  # mol m⁻² (1e-10 mol cm⁻², SurfaceModel's default)
FIXTURE = Path(__file__).parent / "fixtures" / "v1_0" / "mixed_model.yaml"
CAP_S = 120.0  # wall cap of a run that could hang (no pytest-timeout in the lock file)


@contextlib.contextmanager
def _capped(seconds: float = CAP_S):
    """Raise TimeoutError if the block runs longer than `seconds` (SIGALRM; main thread)."""
    if threading.current_thread() is not threading.main_thread() or not hasattr(
        signal, "setitimer"
    ):
        yield
        return

    def fire(signum, frame):
        raise TimeoutError(f"no answer within {seconds:g} s: a hang, not a refusal")

    old = signal.signal(signal.SIGALRM, fire)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old)


def _mixed_model(ru: float):
    """The 1.0 example mixed_model.yaml as the app loads it (a mixed CV), with R_u imposed."""
    sf = config.read_session(FIXTURE.read_text(encoding="utf-8"))
    return replace(sf.model, Ru_ohm=ru)


@contextlib.contextmanager
def _kirchhoff(monkeypatch, mode: str):
    """mixed.simulate with the core's test-only `_kirchhoff` switch."""
    run = solution.simulate

    def patched(*args, **kw):
        kw["_kirchhoff"] = mode
        return run(*args, **kw)

    monkeypatch.setattr(mixed.solution, "simulate", patched)
    try:
        yield
    finally:
        monkeypatch.setattr(mixed.solution, "simulate", run)


# ---- the extreme case ----------------------------------------------------------------------

EXTREME = Waveform("CV", -0.5, 3.0, 1.0)  # 3.5 s out, 3.5 s back
KS = 1e6  # s⁻¹
RU_X = 1e4  # Ω


def _extreme(name: str):
    """(run, electrons per site) of an extreme case; run() returns (time, current)."""
    if name in ("single", "chain", "square"):
        couples = (SurfaceCouple(ks_s=KS),)
        square = None
        if name == "chain":
            couples += (SurfaceCouple(E0=0.25, ks_s=KS),)
        if name == "square":
            square = SurfaceSquare(ks_s=KS, kH_ox=1e13, kH_red=1e13)
        model = SurfaceModel(couples=couples, square=square, Ru_ohm=RU_X)
        model = model.at_pH(7.0) if square is not None else model

        def run():
            res = surface.simulate(model, AREA, EXTREME)
            return res.time, res.current

        return run, len(couples)
    if name == "mixed":
        mm = _mixed_model(RU_X)
        mm = replace(mm, surface=replace(mm.surface, couples=(SurfaceCouple(E0=0.35, ks_s=KS),)))
        return (lambda: mixed.simulate(mm, EL, EXTREME, numerics=NATIVE)), None
    # a solution couple: k0 1e3 cm/s is k_s·(D/k_s)^½-scale 1e6 s⁻¹ for D 1e-5 cm²/s
    chem = Chemistry(kinetics="butler_volmer", k0_cm_s=1e3, Ru_ohm=RU_X)
    return (lambda: engine.run(chem, EL, EXTREME, numerics=NATIVE)), None


@pytest.mark.slow
@pytest.mark.parametrize("name", ["single", "chain", "square"])
def test_fm3_extreme_case_runs_on_a_layer(name):
    """The extreme case on a layer: runs (measured 1.3, 2.9, 2.4 s), the current finite
    (no NaN from the root's exponentials) and the out-sweep's charge F·A·Γ per
    electron of the site (to 1e-3: all oxidised by 3 V)."""
    run, electrons = _extreme(name)
    with _capped():
        t, i = run()
    assert np.all(np.isfinite(i))
    out = t <= 3.5
    q = np.trapezoid(i[out], t[out])
    assert q == pytest.approx(electrons * F * AREA * GAMMA, rel=1e-3)


@pytest.mark.slow
@pytest.mark.parametrize(
    "name, pin, error",
    [
        ("mixed", None, RuntimeError),
        ("solution", "MassMatrixRadau", solution.KirchhoffRootError),
        ("solution", None, RuntimeError),
    ],
)
def test_fm3_extreme_case_is_refused_by_name_on_the_root(monkeypatch, name, pin, error):
    """On the root path, a mixed model (step size, ~12 s) and a solution couple are refused
    with the class and its remedy, not hung. The couple on MassMatrixRadau, where this was
    set: the root on an accepted state far past the wave (~11 s). On "auto" (BDF, class
    (c)): BDF's predictors there have no root, and each halves the step (it once raised from
    the predictor, in 0.1 s), so the refusal is the step size (< 1 s)."""
    monkeypatch.setattr(solution, "KIRCHHOFF_ROW", "root")
    run, _ = _extreme(name)
    with _capped(), solution.auto_pinned(pin), pytest.raises(error) as err:
        run()
    assert "refused class: C_dl = 0 behind R_u, E_eff from the Kirchhoff root" in str(err.value)
    assert "enter a C_dl > 0" in str(err.value)


@pytest.mark.slow
def test_fm3_extreme_case_on_the_default_row(monkeypatch):
    """The default algebraic row: the solution couple is refused naming a C = 0
    class (the row's: step size, < 1 s; or, from the row's root seed at the vertex, the
    root's: c_Red(0) a round-off below 0 at 3 V leaves no root), or, where the platform's
    round-off lets the row through, runs near the C → 0⁺ limit (the outcome differs by OS; on
    x86 the ξ row ran, 1.35e-5 of i_max from C_dl 0.1 nF, and the drop row refuses at the
    vertex's seed);
    the mixed model runs (1.6 s), converged (rtol 1e-8 against 1e-10: measured 8.0e-7 of
    i_max, bound 1e-5) and near the C → 0⁺ limit (C_dl 0.1 nF, R_u·C = 1 µs: 8.3e-5, bound
    1e-3)."""
    monkeypatch.setitem(solution.simulate.__kwdefaults__, "_integrator", "Radau")
    run, _ = _extreme("solution")
    try:
        with _capped():
            got = run()
    except (RuntimeError, ArithmeticError) as err:  # a KirchhoffRootError is arithmetic
        hints = (solution.ALG_ROW_FAILURE_HINT, solution.ROOT_FAILURE_HINT)
        assert any(h in str(err) for h in hints)
    else:  # agreement with the independent path, the C → 0⁺ limit (bound as the mixed one's)
        chem = Chemistry(kinetics="butler_volmer", k0_cm_s=1e3, Ru_ohm=RU_X)
        with _capped():
            small_c = engine.run(chem, EL, EXTREME, numerics=NATIVE, Cdl_F=1e-10)
        assert got.metadata["kirchhoff"] == "algebraic"
        scale = np.abs(small_c.current).max()
        assert np.max(np.abs(got.current - small_c.current)) <= 1e-3 * scale
    mm = _mixed_model(RU_X)
    mm = replace(mm, surface=replace(mm.surface, couples=(SurfaceCouple(E0=0.35, ks_s=KS),)))
    with _capped():
        runs = {rtol: mixed.simulate(mm, EL, EXTREME, numerics=replace(NATIVE, rtol=rtol))
                for rtol in (1e-8, 1e-10)}  # fmt: skip
        small_c = mixed.simulate(mm, EL, EXTREME, Cdl_F=1e-10, numerics=NATIVE)
    i8, i10 = runs[1e-8].current, runs[1e-10].current
    assert runs[1e-8].metadata["kirchhoff"] == "algebraic"
    scale = np.abs(i10).max()
    assert np.max(np.abs(i8 - i10)) <= 1e-5 * scale
    assert np.max(np.abs(i8 - small_c.current)) <= 1e-3 * scale


# ---- the 1.0 example mixed_model.yaml at R_u 1 kΩ -------------------------------------------


def test_mixed_model_at_1_kohm_is_refused_by_name(monkeypatch):
    """mixed_model.yaml's step-size failure on the root path (the last of the run's five
    pieces, from t = 9.62 s, the layer's reversible couple 0.81 V past its E0 at C_dl = 0):
    the message names the class and the remedy (it ran 300 Ω, 3 kΩ and 10 kΩ alike; 500 Ω
    ran, in 26 s). The default, the algebraic row, runs it (test below)."""
    monkeypatch.setattr(solution, "KIRCHHOFF_ROW", "root")
    with _capped(), pytest.raises(RuntimeError, match="step size") as err:
        mixed.simulate(_mixed_model(1000.0), EL, Waveform(), numerics=NATIVE)
    assert solution.ROOT_FAILURE_HINT in str(err.value)


def test_mixed_model_at_1_kohm_runs_by_default(monkeypatch):
    """As the app loads it, mixed_model.yaml at 1 kΩ runs on the default C = 0 path
    (the algebraic E_eff row; measured 1.4 s) with a finite current; the root refuses it
    (test above), and the row's accuracy is checked in the remedies test below. Radau
    pinned: under the session's --integrator BDF the default keeps the root."""
    monkeypatch.setitem(solution.simulate.__kwdefaults__, "_integrator", "Radau")
    with _capped():
        res = mixed.simulate(_mixed_model(1000.0), EL, Waveform(), numerics=NATIVE)
    assert res.metadata["kirchhoff"] == "algebraic"
    assert np.all(np.isfinite(res.current))


@pytest.mark.slow
def test_mixed_model_remedies_run(monkeypatch):
    """The remedy the message names (C_dl 1 nF) runs; so does the algebraic E_eff row: at rtol 1e-8
    it is 2.6e-9 of i_max from its rtol-1e-9 run
    (bound 1e-7), and at rtol 1e-10 it runs (the index-1 Newton at the vertex iterated on
    ±3e-17 V of round-off around ξ = 1.2e-6 V: its ulp floor now counts E_eff, not ξ)."""
    mm = _mixed_model(1000.0)
    with _capped():
        assert np.all(np.isfinite(mixed.simulate(mm, EL, Waveform(), Cdl_F=1e-9,
                                                 numerics=NATIVE).current))  # fmt: skip
    with _kirchhoff(monkeypatch, "algebraic"), _capped():
        runs = {rtol: mixed.simulate(mm, EL, Waveform(), numerics=replace(NATIVE, rtol=rtol))
                for rtol in (1e-8, 1e-9, 1e-10)}  # fmt: skip
    ref = runs[1e-9].current
    scale = np.abs(ref).max()
    assert np.max(np.abs(runs[1e-8].current - ref)) <= 1e-7 * scale
    assert np.max(np.abs(runs[1e-10].current - ref)) <= 1e-7 * scale


def test_index1_newton_floor_counts_the_offset_of_the_row():
    """The ulp floor of _newton_index1 is taken on the represented value: a row holding ξ
    = 1.2e-6 V against E0 = −0.5 V whose residual carries ±ulp(E)/R_u of round-off stops,
    where the floor on |ξ| alone iterated to INDEX1_MAX_ITER (mixed_model, rtol 1e-10)."""
    noise = iter(np.tile([-2.04e-20, -2.04e-20, 3.51e-20], 20))

    def rhs(t, y, *args):
        return np.array([next(noise)])

    def jac(t, y, *args):
        return np.array([[-1.00002e-3]])

    y0, atol = np.array([1.23178e-6]), np.array([2.57e-12])
    with pytest.raises(RuntimeError, match="did not converge"):
        solution._newton_index1(rhs, jac, y0, (-0.5, 10.0, 0.0), np.array([0]), atol, 1e-10)
    y = solution._newton_index1(rhs, jac, y0, (-0.5, 10.0, 0.0), np.array([0]), atol, 1e-10,
                                np.array([0.5]))  # fmt: skip
    assert abs(y[0] - y0[0]) < 1e-16


# ---- (a), (b), (c): a law with an NDR region -----------------------------------------------

RU = 1000.0  # Ω
W = 0.1  # V
NDR_WAVE = Waveform("CV", -0.25, 0.25, 0.1)
NDR_T = np.linspace(0.0, 10.0, 501)


class CubicLaw(solution.BlockBase):
    """Test-only: current density j₀(u³ − 3u), u = (E_eff − E_c)/w, A m⁻², on no state of
    its own but the charge it passed (mol e⁻ m⁻²). ∂j/∂E = j₀(3u² − 3)/w is negative for
    |u| < 1 (NDR), its steepest −3j₀/w at u = 0."""

    size, names = 1, ("q",)

    def __init__(self, steepness: float, w: float = W, e_c: float = 0.0):
        """`steepness` s = R_u·A·3j₀/w: the steepest NDR over −1/R_u (s > 1: several roots)."""
        self.s, self.w, self.e_c = steepness, w, e_c
        self.j0 = steepness * w / (3 * AREA * RU)
        self.pattern = solution.BlockPattern.build()

    def j(self, E):
        """(j, ∂j/∂E_eff)."""
        u = (E - self.e_c) / self.w
        return self.j0 * (u**3 - 3 * u), self.j0 * (3 * u * u - 3) / self.w

    def initial(self, E_start, c_bulk):
        """Nothing passed yet."""
        return np.array([0.0])

    def atol(self):
        """The charge counter, absolute."""
        return np.array([1e-12])

    def scales(self, area_m2, t_scale, D_min):
        """j₀·A is the current scale."""
        return 0.0, self.j0 * area_m2

    def evaluate(self, t, E, c0, z, out, jac):
        """dq/dt = j/F; i = j."""
        j, dj = self.j(E)
        out.dz[0] = j / F
        out.current = j
        if jac:
            out.dz_dE[0] = dj / F
            out.dcur_dE = dj

    def current(self, t, E, c0, z):
        """(i, ∂i/∂E_eff) per m²."""
        return self.j(E)

    def electrons(self, z):
        """Every mol passed is a mol of electrons."""
        return np.asarray(z)[0]


def _applied(t):
    """E(t) of NDR_WAVE."""
    return np.where(t <= 5.0, -0.25 + 0.1 * t, 0.25 - 0.1 * (t - 5.0))


def _run_ndr(law: CubicLaw, cdl=0.0, **kw):
    """The law alone (n_s = 0) behind R_u, the core's sampled current."""
    spec = MechanismSpec("NDR law", (), (), Ru_ohm=RU)
    return solution.simulate(spec, EL, NDR_WAVE, NDR_T, cdl, NATIVE, law, **kw)


def _g_z(law: CubicLaw, x: float) -> float:
    """g_z = −1/R_u − ∂i_F/∂E_eff at E_eff = x (A/V)."""
    return -1.0 / RU - AREA * law.j(x)[1]


def _folds(law: CubicLaw) -> np.ndarray:
    """Applied E where an outer branch ends (g_z = 0): u_f = ±(1 − 1/s)^½, E = x + R_u·i(x)."""
    u = math.sqrt(1.0 - 1.0 / law.s)
    x = law.w * np.array([u, -u])
    return x + RU * AREA * np.array([law.j(v)[0] for v in x])


def _stable_branch_current(law: CubicLaw, t: np.ndarray) -> np.ndarray:
    """C → 0⁺ reference: E_eff on the stable root (g_z < 0) nearest the previous one, so
    the branch is kept until it ends at a fold and then left (hysteresis)."""
    k = law.s / 3.0  # R_u·A·j₀/w
    u_prev, out = None, np.empty(t.size)
    for n, e in enumerate(_applied(t)):
        # E = w·u + R_u·A·j₀(u³ − 3u)  ⇔  k u³ + (1 − 3k) u − E/w = 0
        r = np.roots([k, 0.0, 1.0 - 3.0 * k, -e / law.w])
        r = r[np.abs(r.imag) < 1e-9].real
        r = r[3 * r * r - 3 > -3 / law.s] if r.size > 1 else r  # g_z < 0
        u = r[np.argmin(np.abs(r - u_prev))] if u_prev is not None else r[np.argmin(r)]
        u_prev = u
        out[n] = AREA * law.j(law.w * u)[0]
    return out


@pytest.mark.parametrize("s", [0.5, 3.0])
def test_check_block_flags_the_ndr_law(s):
    """The block contract ∂i_F/∂E_eff ≥ 0 as check_block asserts it: violated at
    u = 0 (NDR) whatever the steepness, satisfied at u = 2."""
    law = CubicLaw(s)
    assert solution.check_block(law, 0.0, 0.0, [], [0.0])["dcur_dE"] > 0.1
    assert solution.check_block(law, 0.0, 2 * W, [], [0.0])["dcur_dE"] == 0.0


@pytest.mark.parametrize(
    "mode, cdl, tol",
    [("root", 0.0, 2e-5), ("algebraic", 0.0, 2e-5), ("ode", 1e-9, 5e-5)],
)
def test_a_mild_ndr_keeps_index_1_and_one_root(mode, cdl, tol):
    """s = 0.5: NDR present but g_z ≤ −(1 − s)/R_u < 0 everywhere (index 1 and a unique
    root, (a) and (b); a stable fast mode, (c)). The root, the algebraic row and C = 1 nF
    (R_u·C = 1 µs) equal brentq on the residual (measured 2.6e-6, 1.8e-6, 1.1e-5 of i_max)."""
    law = CubicLaw(0.5)
    xs = np.linspace(-0.6, 0.6, 2001)
    assert max(_g_z(law, x) for x in xs) <= -(1 - law.s) / RU * (1 - 1e-12)
    kw = {"_kirchhoff": "algebraic"} if mode == "algebraic" else {}
    res = _run_ndr(law, cdl, **kw)
    ref = []
    for e in _applied(NDR_T):
        x = brentq(lambda v: (e - v) / RU - AREA * law.j(v)[0], e - 1, e + 1, xtol=1e-15)
        ref.append(AREA * law.j(x)[0])
    ref = np.array(ref)
    assert np.max(np.abs(res.current - ref)[1:]) <= tol * np.abs(ref).max()


def test_b_steep_ndr_is_refused_at_cdl_zero():
    """s = 3: three roots for |E| below the fold potential. The root path picked one
    silently (i_max 1.40e-4 A against the stable branches' 2.00e-4 A); it is
    now refused on the first accepted state whose solve met ∂i_F/∂E_eff ≤ −1/R_u
    (KirchhoffSlopeError, its time set), and the algebraic row's failure names its class."""
    law = CubicLaw(3.0)
    with _capped(), pytest.raises(solution.KirchhoffSlopeError, match="refused at C_dl = 0") as e:
        _run_ndr(law, _kirchhoff="root")
    assert e.value.t is not None and "give C_dl > 0" in str(e.value)
    for kw in ({"_kirchhoff": "algebraic"}, {}):  # the row on request and by default
        with _capped(), pytest.raises(RuntimeError) as e:
            _run_ndr(law, **kw)
    msg = str(e.value)
    assert solution.ALG_ROW_FAILURE_HINT in msg
    for part in ("algebraic E_eff row", "fold", "possible loss of index 1", "enter a C_dl > 0"):
        assert part in msg


def _falling_in_jacobian(monkeypatch):
    """Every root solve called from the core's Jacobian reports a falling slope (as on a BDF
    predictor that left the physical states); the rhs's and the outputs' do not."""
    root = solution.kirchhoff_root

    def flagged(*args, stats=None, **kw):
        out = root(*args, stats=stats, **kw)
        frame, in_jac = sys._getframe(1), False
        while frame is not None:
            if frame.f_code.co_name == "jac" and frame.f_code.co_filename == solution.__file__:
                in_jac = True
                break
            frame = frame.f_back
        if in_jac and stats is not None:
            stats["falling"] = stats.get("falling", 0) + 1
        return out

    monkeypatch.setattr(solution, "kirchhoff_root", flagged)


def test_bdf_judges_the_slope_on_outputs_not_on_its_predictor(monkeypatch):
    """SciPy's BDF refreshes its Jacobian at a predictor state after
    a failed Newton, so under BDF the Jacobian's E_eff read is not strict, while Radau's is
    (it refreshes at accepted states only). With every Jacobian root solve reporting a
    falling slope on the mild law, the BDF run goes through (and meets brentq to 1e-4,
    BDF's order) and the Radau run is refused; the steep law is still refused on BDF, from
    its outputs."""
    mild = CubicLaw(0.5)
    _falling_in_jacobian(monkeypatch)
    res = _run_ndr(mild, _integrator="BDF")
    ref = []
    for e in _applied(NDR_T):
        x = brentq(lambda v: (e - v) / RU - AREA * mild.j(v)[0], e - 1, e + 1, xtol=1e-15)
        ref.append(AREA * mild.j(x)[0])
    ref = np.array(ref)
    assert np.max(np.abs(res.current - ref)[1:]) <= 1e-4 * np.abs(ref).max()
    with pytest.raises(solution.KirchhoffSlopeError):
        _run_ndr(mild, _integrator="Radau", _kirchhoff="root")  # whatever --integrator
    monkeypatch.undo()
    with _capped(), pytest.raises(solution.KirchhoffSlopeError, match="refused at C_dl = 0"):
        _run_ndr(CubicLaw(3.0), _integrator="BDF")


# ---- a BDF predictor with no Kirchhoff root -----------------------------------------

# The app's solution DPV behind its sigmoid R_u law at C_dl = 0 (test_pulse_cell_app, panel
# defaults, 50 mV steps): on BDF ("auto" for class (c)) a predictor at t = 11.5 s
# had no root within 10 V and the run once failed; MassMatrixRadau never reads J off an
# accepted state
DPV_SIGMOID = Waveform(
    "DPV", 0.5, -0.5, 0.1,
    pulse=Pulse(E_end=-0.5, step_V=0.05, t_pulse_s=0.05, t_base_s=0.5, pulse_V=-0.05),
)  # fmt: skip
SIGMOID = CellResistance("sigmoid", 100.0, 1000.0, E_s_V=0.0, w_V=0.05)
DPV_NUM = Numerics(rtol=1e-8, engine="native")


def _dpv_sigmoid(pin: str | None = None):
    """The DPV behind the sigmoid law at C_dl = 0 on "auto", pinned to `pin` (None: table)."""
    with solution.auto_pinned(pin):
        return engine.run(Chemistry(), Electrode(), DPV_SIGMOID, numerics=DPV_NUM,
                          **SIGMOID.kwargs())  # fmt: skip


def _jac_roots_fail(monkeypatch, which) -> dict:
    """Make the core's root solves called from its Jacobian fail as a numerical failure
    (_c0_own) on the calls `which(k, t)` selects (k counts those calls from 1, t their
    time), or count the real ones that fail (which None); the counts are returned, filled
    as the run goes."""
    root = solution.kirchhoff_root
    seen = {"calls": 0, "failed": 0}

    def wrapped(*args, **kw):
        frame, in_jac = sys._getframe(1), False
        while frame is not None:
            if frame.f_code.co_name == "jac" and frame.f_code.co_filename == solution.__file__:
                in_jac = True
                break
            frame = frame.f_back
        if not in_jac:
            return root(*args, **kw)
        seen["calls"] += 1
        if which is not None and which(seen["calls"], frame.f_locals["t"]):
            seen["failed"] += 1
            raise solution._c0_own(solution.KirchhoffRootError("injected: no root"))
        try:
            return root(*args, **kw)
        except solution.KirchhoffRootError:
            seen["failed"] += 1
            raise

    monkeypatch.setattr(solution, "kirchhoff_root", wrapped)
    return seen


def test_a_bdf_predictor_without_a_root_halves_the_step_not_the_run(monkeypatch):
    """SciPy's BDF refreshes J at (t_new, y_predict) after a failed Newton, a trial
    state; where that state has no Kirchhoff root the core returns its last J (the Newton then
    meets rhs's rejection and BDF halves the step), not the run's failure. The DPV behind the
    sigmoid law runs on BDF through such predictors and meets its MassMatrixRadau run to
    1e-5 of the largest current (2.6e-7 measured at rtol 1e-8)."""
    seen = _jac_roots_fail(monkeypatch, None)
    bdf = _dpv_sigmoid()
    assert bdf.metadata["integrator"]["method"] == "BDF"
    assert seen["failed"] >= 1  # the path ran: a predictor with no root
    ref = _dpv_sigmoid("MassMatrixRadau")
    i, i_ref = np.asarray(bdf.current, float), np.asarray(ref.current, float)
    assert np.max(np.abs(i - i_ref)) <= 1e-5 * np.max(np.abs(i_ref))


def test_a_failed_root_at_a_solves_first_jacobian_still_raises(monkeypatch):
    """The last J stands in for a root failure only at a BDF predictor; a solve's
    first J is at its accepted start (BDF's init: the run's start, a leg's or a piece's) and
    still raises, as every Radau J does (accepted states only). Mild NDR law, CV in two legs:
    BDF refreshes J only at its solves' starts here (t = 0, the vertex t = 5 s; legs under
    the C = 0 step cap take neither the integrator's step pieces nor the Jacobian age cap),
    so an injected failure at the run's start or the vertex raises on BDF, never the
    previous leg's J returned; the second J stops Radau too. The stand-in itself: the DPV
    test above."""
    mild = CubicLaw(0.5)
    for t_fail in (0.0, 5.0):
        seen = _jac_roots_fail(monkeypatch, lambda k, t, t_fail=t_fail: abs(t - t_fail) < 1e-9)
        with pytest.raises(solution.KirchhoffRootError, match="injected") as err:
            _run_ndr(mild, _integrator="BDF")
        assert seen["failed"] == 1 and f"at t = {t_fail:g} s" in str(err.value)
        monkeypatch.undo()
    _jac_roots_fail(monkeypatch, lambda k, t: k == 2)
    with pytest.raises(solution.KirchhoffRootError, match="injected"):
        _run_ndr(mild, _integrator="MassMatrixRadau", _kirchhoff="root")


def test_a_failed_root_at_the_bdf_age_cap_refresh_still_raises(monkeypatch):
    """The vendored BDF's age-cap refresh (change 2 of bdf.py's list) evaluates J at an
    accepted state, where a root failure must raise, not get the predictor's stand-in (the
    last J, meant for a predictor). The cap reaches a C = 0 leg only with the root step cap
    off; there eight injected failures were once swallowed and the run returned."""
    from echemlab import bdf

    monkeypatch.setattr(solution, "ROOT_MAX_STEP_RT_F", None)
    seen = _jac_roots_fail(monkeypatch, lambda k, t: bdf.at_accepted_state())
    with pytest.raises(solution.KirchhoffRootError, match="injected"):
        _run_ndr(CubicLaw(0.5), _integrator="BDF")
    assert seen["failed"] == 1


def test_c_steep_ndr_at_small_cdl_follows_the_stable_branches():
    """s = 3 at C = 1 nF: the fast mode's rate g_z/C is < 0 on the outer roots and > 0 on
    the middle one (closed form at E = 0), so the run follows the stable branches and jumps
    where one ends, at the folds (g_z = 0, (a)): the current equals the branch-tracking
    reference away from the two jumps (5e-5 of i_max) and both jump at the folds' times."""
    law = CubicLaw(3.0)
    roots = np.sort(np.roots([1.0, 0.0, 1.0 - 3.0, 0.0]).real) * law.w  # E = 0
    gz = [_g_z(law, x) for x in roots]
    assert gz[0] < 0 and gz[1] > 0 and gz[2] < 0
    e_upper_end, e_lower_end = _folds(law)  # −0.109 V, +0.109 V
    assert _g_z(law, law.w * math.sqrt(1 - 1 / law.s)) == pytest.approx(0.0, abs=1e-15)
    res = _run_ndr(law, 1e-9)
    ref = _stable_branch_current(law, NDR_T)
    # going up the lower branch ends at e_lower_end, coming back the upper at e_upper_end
    t_folds = np.array([(e_lower_end + 0.25) / 0.1, 5.0 + (0.25 - e_upper_end) / 0.1])
    scale = np.abs(ref).max()
    for i in (ref, res.current):
        k = 1 + np.flatnonzero(np.abs(np.diff(i[1:])) > 0.3 * scale)  # past t = 0's 0
        assert k.size == 2
        assert np.all(np.abs(0.5 * (NDR_T[k] + NDR_T[k + 1]) - t_folds) <= NDR_T[1])
    jump = np.zeros(NDR_T.size, bool)
    for t_fold in t_folds:
        jump |= np.abs(NDR_T - t_fold) <= 1.5 * NDR_T[1]
    assert np.max(np.abs(res.current - ref)[1:][~jump[1:]]) <= 5e-5 * scale  # measured 5.7e-6


# ---- equilibrium start and vertices --------------------------------------------------------

FM5_WAVE = Waveform("CV", -0.3, 0.3, 0.1)
FM5_T = np.linspace(0.0, 12.0, 601)


def _layer_run(model: SurfaceModel):
    """A layer on the core behind R_u at C = 0, the block layers.simulate builds."""
    spec = MechanismSpec("surface layer", (), (), Ru_ohm=model.Ru_ohm)
    block = layers.make_block(model, AREA, FM5_WAVE, 0.0)
    return solution.simulate(spec, EL, FM5_WAVE, FM5_T, 0.0, NATIVE, block), block


@pytest.mark.parametrize("name", ["chain", "square", "mixed"])
def test_fm5_rest_start_and_continuous_vertex(name):
    """At rest at E_start behind 1 kΩ (mixed: 100 Ω, its layer stepped at 1 kΩ, above):
    t = 0 carries no current and E_eff(0) = E_start; across the vertex E_eff moves as the
    sweep does (within 1.5·v·Δt per output: no restart transient)."""
    if name == "mixed":
        mm = _mixed_model(100.0)
        sol = mm.solution
        species = (replace(sol.species[0], c_mM=0.1),) + tuple(sol.species[1:])
        mm = replace(mm, solution=replace(sol, species=species))  # nothing to empty: at rest
        res = mixed.simulate(mm, EL, Waveform(), numerics=NATIVE, average=False)
        t, i, e_eff, e_start, t_v = res.time, res.current, res.potential_eff, 0.5, 10.0
    else:
        couples = (SurfaceCouple(ks_s=1e3),)
        square = SurfaceSquare(ks_s=1e3, kH_ox=1e10, kH_red=1e10) if name == "square" else None
        if name == "chain":
            couples += (SurfaceCouple(E0=0.15, ks_s=1e3),)
        model = SurfaceModel(couples=couples, square=square, Ru_ohm=1e3)
        res, block = _layer_run(model.at_pH(5.0) if square is not None else model)
        t, i, e_eff, e_start, t_v = FM5_T, res.current, res.potential_eff, -0.3, 6.0
        # at rest physically, not by the t = 0 reporting convention: the block's own rate
        # current at its start state and E_start is ~0 against the run's peak
        tm = solution.dense_terms(block, 0.0, e_start, np.zeros(0), res.boundary_states[0])
        assert abs(AREA * tm.current) <= 1e-9 * np.abs(i).max()
    assert i[0] == 0.0
    assert e_eff[0] == pytest.approx(e_start, abs=1e-12)
    assert np.all(np.isfinite(i))
    # far from every E0 at the vertex the drop hardly changes: E_eff moves as E does
    k = int(np.argmin(np.abs(t - t_v)))
    dt = t[1] - t[0]
    assert np.all(np.abs(np.diff(e_eff))[k - 2 : k + 2] <= 1.5 * 0.1 * dt)


@pytest.mark.parametrize("mode", ["algebraic", "root"])
def test_t0_of_a_start_not_at_rest_reads_the_drop(monkeypatch, mode):
    """mixed_model.yaml is not a rest start (its Tp-exchanging state is emptied,
    `_emptied_start`); behind 100 Ω at C = 0, E_eff(0) is the consistent root (0.0875 V)
    and t = 0 reports the model's own current there, i(0) = (E_start − E_eff(0))/R_u
    (it read 0), to round-off on the algebraic row and on the root; the layer's share is
    its rate current at that start, the whole of it (the solution is empty). Without R_u
    t = 0 still reads 0; rest starts: test_fm5_rest_start_and_continuous_vertex."""
    with _kirchhoff(monkeypatch, mode):
        res = mixed.simulate(_mixed_model(100.0), EL, Waveform(), numerics=NATIVE,
                             average=False)  # fmt: skip
    assert res.metadata["kirchhoff"] == mode
    drop = 0.5 - res.potential_eff[0]
    assert drop == pytest.approx(0.4125, abs=1e-3)
    assert res.current[0] * 100.0 == pytest.approx(drop, rel=1e-12)
    assert res.current_surface[0] == pytest.approx(res.current[0], rel=1e-9)
    bare = mixed.simulate(_mixed_model(0.0), EL, Waveform(), numerics=NATIVE, average=False)
    assert bare.current[0] == 0.0


# ---- R_u(θ) at C = 0 on the algebraic row ---------------------------------------------


@pytest.mark.slow
def test_mixing_law_on_the_algebraic_row():
    """The mixing law 300 → 150 Ω at C = 0 on the algebraic E_eff row equals the hand
    integration to 1e-5 of i_p (measured 2.7e-7, as on the root: 2.7e-7)."""
    t = np.linspace(0.0, surface.duration(LAW_CV), 1601)[1:]
    ref = _hand(300.0, 150.0, 0.0, t)
    with _capped():
        got = solution.simulate(LAYER_SPEC, LAW_EL, LAW_CV, t_eval=t, Cdl_F=0.0,
                                numerics=Numerics(rtol=1e-10), boundary=_mixing_block(0.0),
                                resistance=MixingResistance(300.0, 150.0, "S1"),
                                _kirchhoff="algebraic")  # fmt: skip
    assert got.metadata["kirchhoff"] == "algebraic"
    assert np.max(np.abs(got.current - ref)) <= 1e-5 * np.abs(ref).max()
