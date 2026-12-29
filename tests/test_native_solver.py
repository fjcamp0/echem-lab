"""echem-lab's own solver for species in solution (solution.py, Numerics(engine="native")).

Validation logic. The native engine shares no code with Soft Potato, so agreement between
the two at their tightest settings measures discretisation and nothing else; the
closed-form tests (Randles–Ševčík, Cottrell, Nicholson...) run on both engines through
the `numerics` fixture of conftest.py. Here:

a. cross-engine agreement at Strict over a matrix of cases (kinetics, chemistry,
   programmes), and each native case converged at Normal by convergence.check;
b. the analytic sparse Jacobian equals a central finite-difference one, captured by
   wrapping solution.solve_ivp (the closures stay inside solution.simulate);
c. conservation laws the finite-volume scheme must keep: total moles, and charge against
   moles of product;
d. R_u against the independent method of lines of test_ohmic_solution.py;
e. the BoundaryBlock hook, with test-only blocks (a size-0 block, Butler–Volmer re-built
   as a block, a sink, an exchange block with current);
f. plumbing: Numerics.engine validation, records, fit.yaml, refusals, a fit.

No equation or constant here comes from memory: closed forms are those the other tests
already use; the rest are conservation statements of the discrete scheme itself.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
import pytest
import test_softpotato_fixtures as fixtures
from _dense_block import DenseBlock
from _drafts import blank
from test_ohmic_solution import _chem as _ohmic_chem
from test_ohmic_solution import _reference as _ohmic_reference

from echemlab import config, convergence, engine, fit, provenance, solution
from echemlab.mechanism import (
    TEMPLATES,
    ChemicalStep,
    ElectronTransfer,
    MechanismSpec,
    SpeciesSpec,
)
from echemlab.params import Chemistry, Electrode, Numerics, Waveform, numerics_record

PLANAR = Electrode(area_mm2=7.07)
AREA_M2 = 7.07e-6
NORMAL = Numerics(engine="native")
# Strict, the parity tests' preset (the Soft Potato side is the frozen fixtures of
# test_softpotato_fixtures.py, captured at strict, refine 4)
STRICT = Numerics(rtol=1e-10, mesh_refine=2.0, engine="native")
STRICT_NATIVE = STRICT


def _parity_fixture(
    name: str, keep=slice(None), scale=None
) -> tuple[np.ndarray, np.ndarray, float]:
    """(time, current, own error / i_p) of the frozen Soft Potato 3.4.2 curve for a
    parity case (`name` as test_softpotato_fixtures' CASES; sampled, strict). The own
    error is read per point over `keep` (the points compared), relative to the i_p over
    `scale` (default `keep`; the test's own normalisation): the header's max includes every
    point, a CA's t = 0 spike too."""
    _, frozen = fixtures.read_fixture(name)
    t, i = frozen["time_s"].to_numpy(), frozen["current_A"].to_numpy()
    err = frozen["own_error_A"].to_numpy()
    scale = keep if scale is None else scale
    return t, i, float(np.max(np.abs(err[keep])) / np.max(np.abs(i[scale])))


CV = Waveform("CV", 0.5, -0.5, 0.1)
BV = dict(kinetics="butler_volmer")


def _duration(wave: Waveform) -> float:
    """Length (s) of a programme."""
    if wave.technique == "CA":
        return wave.duration_s
    return solution._programme(wave)[-1][1]  # every leg, three-segment CVs included


def _volumes(x: np.ndarray) -> np.ndarray:
    """Finite-volume weights of the nodes (m): the scheme's own (box1Y)."""
    return solution.node_volumes(x)


def _moles(res, names) -> np.ndarray:
    """Σ vol·c over the given species at every output time (mol m⁻², c in mol/m³)."""
    vol = _volumes(res.x)
    return sum(res.profiles[n] @ vol for n in names)


# ------------------------------------------------- a. agreement with Soft Potato's curves
CASES = {
    "E-reversible": (Chemistry(), CV),
    **{f"BV-k0={k:g}": (Chemistry(**BV, k0_cm_s=k), CV) for k in (1e-4, 1e-3, 1e-2, 1e-1)},
    "BV-alpha=0.3": (Chemistry(**BV, k0_cm_s=1e-3, alpha=0.3), CV),
    "BV-unequal-D": (Chemistry(**BV, k0_cm_s=1e-3, D_ox_cm2_s=1e-5, D_red_cm2_s=4e-6), CV),
    "anodic-reduced-bulk": (Chemistry(c_ox_mM=0.0, c_red_mM=1.0), Waveform("CV", -0.5, 0.5)),
    **{f"EC-k={k:g}": (Chemistry(mechanism="EC", k_chem_s=k), CV) for k in (0.1, 1, 10)},
    **{f"EC'-k={k:g}": (Chemistry(mechanism="EC'", k_chem_s=k), CV) for k in (0.1, 1, 10)},
    "Marcus-0.5eV": (Chemistry(kinetics="marcus", k0_cm_s=1e-3, lambda_eV=0.5), CV),
    "two-cycles": (Chemistry(**BV, k0_cm_s=1e-3), replace(CV, n_cycles=2)),
    "LSV": (Chemistry(**BV, k0_cm_s=1e-3), Waveform("LSV", 0.5, -0.5, 0.1)),
    "CA": (Chemistry(), Waveform("CA", E_step=-0.5, duration_s=2.0)),
}
# Max |Δi|/i_p, native Strict vs Soft Potato Strict, 801 points, measured live
# (the test now reads the frozen curve at strict, refine 4).
# k = 1000 s⁻¹ agreed too (5.7e-7 EC, 5.0e-5 EC') but took ~110-160 s per native Strict run
# on a loaded machine, so the matrix stops at 10. The slow-chemistry cases were 6.4e-4 /
# 6.7e-4 (k = 0.1) and 9.2e-5 (EC' k = 1) until the mesh's first step was capped by the
# diffusion mesh's (solution.capped_first_step): √(D/k)/50 alone
# was coarser than plain diffusion gets, in both engines.
MEASURED_CROSS = {
    "E-reversible": 8.8e-6, "BV-k0=0.0001": 9.1e-6, "BV-k0=0.001": 1.0e-5,
    "BV-k0=0.01": 1.5e-5, "BV-k0=0.1": 1.6e-5, "BV-alpha=0.3": 1.5e-5,
    "BV-unequal-D": 1.0e-5, "anodic-reduced-bulk": 8.8e-6, "EC-k=0.1": 1.6e-5,
    "EC-k=1": 1.7e-5, "EC-k=10": 7.1e-6, "EC'-k=0.1": 1.7e-5, "EC'-k=1": 2.3e-5,
    "EC'-k=10": 4.9e-5, "Marcus-0.5eV": 1.0e-5, "two-cycles": 2.0e-5, "LSV": 5.0e-6,
    "CA": 1.2e-5,
}  # fmt: skip
# CA: from t ≥ 0.05 s. Closer to the step the two differ by up to 2.5e-4 of the current
# there, and it is Soft Potato that departs from Cottrell (test_native_ca_matches_cottrell).
CA_FROM_S = 0.05


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.slow
def test_native_matches_soft_potato_at_strict(name):
    """Native at Strict on 801 output times against the frozen Soft Potato 3.4.2 curve
    (sampled, as captured): max |Δi| ≤ 1e-4 of i_p plus the fixture's own error (CA
    from CA_FROM_S: t = 0, Cottrell's singular sample, is out of i_p and of the comparison).
    Measured live against Soft Potato: MEASURED_CROSS (5e-6 to 5e-5). A cross-check:
    the primary checks are the closed forms and the IE oracle (test_oracle_ie.py)."""
    chem, wave = CASES[name]
    t = np.linspace(0.0, _duration(wave), 801)
    keep = t >= CA_FROM_S if wave.technique == "CA" else slice(None)
    t_fx, sp_, own = _parity_fixture(f"parity_{fixtures.cap._slug(name)}", keep)
    assert np.array_equal(t, t_fx)
    assert own <= 1e-3  # the CA's header value, 0.52, is its excluded t = 0 spike
    nat = engine.run(chem, PLANAR, wave, t_eval=t, average=False, numerics=STRICT).current
    ip = np.max(np.abs(sp_[keep]))
    dev = np.max(np.abs(nat[keep] - sp_[keep])) / ip
    print(f"{name}: native vs fixture {dev:.2e} <= 1e-4 + own {own:.2e}")
    assert dev <= 1e-4 + own


@pytest.mark.parametrize("kinetics", ["butler_volmer", "marcus"])
@pytest.mark.slow
def test_three_segment_cv_matches_soft_potato(kinetics):
    """A three-segment CV (E_start between its vertices) on both engines at Strict:
    ≤ 1e-4 of i_p. Marcus checks that the rate table covers the second vertex. Sampled
    currents: the averaged first bin, which holds the start-up transient of a sweep
    starting at E0′, carries Soft Potato's start-up lag (1.2e-4 of i_p); that case is
    pinned in test_solution_average.py. The Soft Potato side is the frozen
    curve (strict): ≤ 1e-4 of i_p plus its own error."""
    chem = Chemistry(kinetics=kinetics, k0_cm_s=1e-3, lambda_eV=0.5)
    wave = Waveform("CV", 0.0, -0.5, 0.1, E_vertex2=0.5)
    t_fx, sp_, own = _parity_fixture(f"parity_three_segment_{kinetics}")
    t = np.linspace(0.0, _duration(wave), 801)
    assert np.array_equal(t, t_fx)
    nat = engine.run(chem, PLANAR, wave, t_eval=t, average=False, numerics=STRICT).current
    assert np.max(np.abs(nat - sp_)) <= (1e-4 + own) * np.max(np.abs(sp_))


def test_native_ca_matches_cottrell():
    """Native CA at Strict against Cottrell (engine.reference_values at duration 2t gives
    it at any t) from the first point after the step: ≤ 1e-4 relative at every point
    (measured 3.8e-5; Soft Potato 2.2e-4 at the first point, 2.5 ms)."""
    chem = Chemistry()
    t = np.linspace(0.0, 2.0, 801)[1:]
    cottrell = np.array([
        next(iter(engine.reference_values(chem, PLANAR, Waveform("CA", E_step=-0.5,
                                                                 duration_s=2 * x)).values()))
        for x in t
    ])  # fmt: skip
    wave = Waveform("CA", E_step=-0.5, duration_s=2.0)
    nat = engine.run(chem, PLANAR, wave, t_eval=t, numerics=STRICT_NATIVE).current
    assert np.max(np.abs(np.abs(nat) - cottrell) / cottrell) <= 1e-4


@pytest.mark.parametrize("name", list(CASES))
@pytest.mark.slow
def test_native_case_is_converged_at_normal(name):
    """convergence.check from Normal (against rtol ÷ 100, mesh × 2) passes for every case;
    largest whole-curve change measured 0.085 % (EC/EC' k = 0.1, under the 0.1 % limit,
    then 8e-4 from the mesh-converged curve: the coarse slow-chemistry mesh, since fixed). CA is
    checked from its first point after t = 0: the step's t = 0 current is singular and
    reads anything (-0.15 A at Normal, -0.07 A at Strict)."""
    chem, wave = CASES[name]
    baseline = "zero" if wave.technique == "CA" else "nicholson"
    t = np.linspace(0.0, 2.0, 801)[1:] if wave.technique == "CA" else None
    table = convergence.check(
        lambda n: engine.run(chem, PLANAR, wave, t_eval=t, numerics=n), NORMAL, wave, baseline
    )
    assert convergence.converged(table), table.to_string()


# --------------------------------------------------------------------- b. Jacobian
def _fd_jacobian(fun, t, y, args, scale):
    """Central differences, step 1e-7 of each state's scale."""
    cols = []
    for j in range(len(y)):
        h = 1e-7 * scale[j]
        yp, ym = y.copy(), y.copy()
        yp[j] += h
        ym[j] -= h
        cols.append((fun(t, yp, *args) - fun(t, ym, *args)) / (2 * h))
    return np.array(cols).T


def _jacobian_errors(monkeypatch, run, extra, legs=1):
    """Run `run()` with solve_ivp wrapped; return the worst Jacobian error per leg checked.

    `extra` is the number of states after the concentrations (E_eff, block states). The
    error is taken on the Jacobian in scaled variables (∂f_i/∂y_j × scale_j), so units do not
    matter, entry by entry relative to |J_ij| + 1e-4 of the row's largest entry: a 1 %
    error in any entry above that floor reads ~1e-2, a missing coupling above 1e-8 of the
    row reads ≥ 1e-4, round-off reads ≤ ~1e-5. States: the leg's start, middle and end,
    each perturbed by ±5 %.
    """
    real = solution.solve_ivp
    errors = []
    rng = np.random.default_rng(0)

    def wrapper(fun, t_span, y0, **kw):
        sol = real(fun, t_span, y0, **kw)
        if len(errors) < legs:
            jac, args = kw["jac"], kw["args"]
            n = len(y0)
            # concentrations scale with the largest one; extra states (E_eff, z) with their
            # own largest value over the leg
            scale = np.full(n, max(float(np.max(np.abs(sol.y[:n]))), 1e-30))
            peak = np.max(np.abs(sol.y), axis=1)  # not `extra`: that is the border count
            scale = np.where(np.arange(n) >= n - extra, np.maximum(peak, 1e-12), scale)
            worst = 0.0
            for k in (0, sol.y.shape[1] // 2, -1):
                y = sol.y[:, k] * (1 + 0.05 * rng.uniform(-1, 1, n))
                t = sol.t[k]
                a = jac(t, y, *args).toarray() * scale
                f = _fd_jacobian(fun, t, y, args, scale) * scale
                row = np.max(np.abs(a), axis=1, keepdims=True) + 1e-300
                worst = max(worst, float(np.max(np.abs(f - a) / (np.abs(a) + 1e-4 * row))))
            errors.append(worst)
        return sol

    monkeypatch.setattr(solution, "solve_ivp", wrapper)
    run()
    return errors


@dataclass
class ExchangeBlock(DenseBlock):
    """Test block, one state z (mol m⁻²): Ox adsorbs (ka·c_Ox(0)), desorbs (kd·z·e^{βΔE})
    and z is reduced to Red in solution (kc·z·e^{-aΔE}) with current -F·kc·z·e^{-aΔE}.

    Every coupling of BoundaryTerms is non-zero, and Ox + Red + z is conserved.
    """

    ns: int
    o: int = 0
    r: int = 1
    ka: float = 1e-5  # m/s
    kd: float = 2.0  # s⁻¹
    kc: float = 1.0  # s⁻¹
    beta: float = 5.0  # V⁻¹
    a: float = 8.0  # V⁻¹
    E1: float = 0.0
    E2: float = -0.1
    size: int = 1
    names: tuple = ("z",)

    def initial(self, E_start, c_bulk):
        """Empty surface."""
        return np.zeros(1)

    @property
    def e_weights(self):
        """z is adsorbed Ox: one electron removed against Red."""
        return np.ones(1)

    @property
    def w(self):
        """Ox sent into the solution carries one electron removed, Red none."""
        w = np.zeros(self.ns)
        w[self.o] = 1.0
        return w

    def atol(self):
        """z is ~1e-6 mol m⁻² here."""
        return np.array([1e-14])

    def dense(self, t, E, c0, z):
        """Derivatives, fluxes, current and their exact partials."""
        ns, o, r = self.ns, self.o, self.r
        e1, e2 = math.exp(self.beta * (E - self.E1)), math.exp(-self.a * (E - self.E2))
        ads, des, red = self.ka * c0[o], self.kd * z[0] * e1, self.kc * z[0] * e2
        F = solution.FARADAY
        flux = np.zeros(ns)
        flux[o], flux[r] = -ads + des, red
        dflux_dz = np.zeros((ns, 1))
        dflux_dz[o, 0], dflux_dz[r, 0] = self.kd * e1, self.kc * e2
        dflux_dc = np.zeros((ns, ns))
        dflux_dc[o, o] = -self.ka
        dflux_dE = np.zeros(ns)
        dflux_dE[o], dflux_dE[r] = self.beta * des, -self.a * red
        dz_dc = np.zeros((1, ns))
        dz_dc[0, o] = self.ka
        return solution.DenseTerms(
            dz=np.array([ads - des - red]),
            flux=flux,
            current=-F * red,
            dz_dz=np.array([[-self.kd * e1 - self.kc * e2]]),
            dz_dc=dz_dc,
            dz_dE=np.array([-self.beta * des + self.a * red]),
            dflux_dz=dflux_dz,
            dflux_dc=dflux_dc,
            dflux_dE=dflux_dE,
            dcur_dz=np.array([-F * self.kc * e2]),
            dcur_dc=np.zeros(ns),
            dcur_dE=F * self.a * red,
        )


def _spec(chem: Chemistry, **kw) -> MechanismSpec:
    """Validated, pH-resolved spec of a simple chemistry, with fields replaced."""
    return replace(engine.as_spec(chem), **kw)


def _second_order(step: ChemicalStep, c_p: float = 0.0) -> MechanismSpec:
    """Ox + e ⇌ Red (BV) and one second-order step among Ox, Red and P (P's bulk c_p)."""
    return MechanismSpec(
        "2nd order",
        (SpeciesSpec("Ox", 1e-5, 1.0), SpeciesSpec("Red", 1e-5), SpeciesSpec("P", 1e-5, c_p)),
        (ElectronTransfer("Ox", "Red", 0.0, 1, 1e-3),),
        (step,),
    )


REVERSIBLE_CHEM = MechanismSpec(
    "E + reversible C",
    (SpeciesSpec("Ox", 1e-5, 1.0), SpeciesSpec("Red", 1e-5), SpeciesSpec("P", 5e-6)),
    (ElectronTransfer("Ox", "Red", 0.0, 1, 1e-3),),
    (ChemicalStep("reversible", ("Red",), ("P",), 5.0, kb=2.0),),
)
JAC_CASES = {
    "BV": (_spec(Chemistry(**BV, k0_cm_s=1e-3, alpha=0.4)), 0.0, None),
    "reversible": (_spec(Chemistry()), 0.0, None),
    "Marcus": (_spec(Chemistry(kinetics="marcus", k0_cm_s=1e-3, lambda_eV=0.5)), 0.0, None),
    "EC": (_spec(Chemistry(**BV, k0_cm_s=1e-3, mechanism="EC", k_chem_s=10.0)), 0.0, None),
    "reversible-chemistry": (REVERSIBLE_CHEM, 0.0, None),
    "Ru-Cdl": (_spec(Chemistry(**BV, k0_cm_s=1e-3, Ru_ohm=2000.0)), 1e-5, None),
    "Ru-Cdl=0": (_spec(Chemistry(**BV, k0_cm_s=1e-3, Ru_ohm=2000.0)), 0.0, None),
    "block": (_spec(Chemistry(**BV, k0_cm_s=1e-3)), 0.0, ExchangeBlock(ns=2)),
    "block-Ru": (_spec(Chemistry(**BV, k0_cm_s=1e-3, Ru_ohm=2000.0)), 1e-5, ExchangeBlock(ns=2)),
    # C_dl = 0: state-space form, the rank-one term through the root on c(0) and z
    "block-Ru-Cdl=0": (
        _spec(Chemistry(**BV, k0_cm_s=1e-3, Ru_ohm=2000.0)),
        0.0,
        ExchangeBlock(ns=2),
    ),  # fmt: skip
    # second-order volume steps, their entries filled per call
    "EC2": (_second_order(ChemicalStep("dimerization", ("Red",), ("P",), 1e7)), 0.0, None),
    "DISP": (
        _second_order(ChemicalStep("disproportionation", ("Red",), ("Ox", "P"), 1e7)),
        0.0,
        None,
    ),  # fmt: skip
    "EC'2": (
        _second_order(ChemicalStep("second_order", ("Red", "P"), ("Ox",), 1e6), 5.0),
        0.0,
        None,
    ),  # fmt: skip
    "comproportionation": (
        _second_order(ChemicalStep("second_order", ("Ox", "P"), ("Red", "Red"), 1e6, kb=1e5)),
        0.0,
        None,
    ),  # fmt: skip
}


@pytest.mark.parametrize("name", list(JAC_CASES))
def test_analytic_jacobian_equals_finite_differences(name, monkeypatch):
    """∂f/∂y of solution.simulate's jac against central differences on both legs of a CV,
    at three perturbed states each: worst error ≤ 1e-5 (measured 1.4-1.9e-9; 1e-6 with
    chemistry). The check is sensitive: a 1 % error put into one BoundaryTerms field of
    ExchangeBlock behind R_u read 1e-4 (dcur_dE, a small part of its entry) to 1e-2."""
    spec, cdl, block = JAC_CASES[name]
    # E_eff is a state only with C_dl > 0; at C_dl = 0 it is the Kirchhoff root
    extra = (1 if spec.Ru_ohm > 0 and cdl > 0 else 0) + (block.size if block else 0)
    t = np.linspace(0, 10.0, 101)

    def run():
        """One CV through the wrapped integrator."""
        solution.simulate(spec, PLANAR, CV, t, cdl, NORMAL, block)

    errors = _jacobian_errors(monkeypatch, run, extra, legs=2)
    assert len(errors) == 2
    assert max(errors) <= 1e-5, errors


# ------------------------------------------------------------------ c. conservation
def test_total_moles_are_conserved_without_chemistry():
    """E mechanism, unequal D (so c_O + c_R is not uniform): Σ vol·(c_O + c_R) moves only
    by what crosses into the held far node, integrated from the profiles; measured
    balance error / moles electrolysed: measured 9.4e-13 (the far node's gain itself is
    6.6e-7 of it, so the bound below sees it)."""
    chem = Chemistry(**BV, k0_cm_s=1e-3, D_ox_cm2_s=1e-5, D_red_cm2_s=3e-6)
    res = engine.run(chem, PLANAR, CV, numerics=NORMAL)
    total = _moles(res, ("Ox", "Red"))
    gained = _far_gain(res, {"Ox": 1e-9, "Red": 3e-10})
    electrolysed = np.max(np.abs(_moles(res, ("Red",)) - _moles(res, ("Red",))[0]))
    err = np.max(np.abs(total - total[0] - gained)) / electrolysed
    assert err <= 1e-9


def test_charge_equals_moles_of_product():
    """Reduction of Ox, CV: ∫i dt = -nFA·Δ(Σ vol·c_Red) at every output time (Red has no
    bulk, so nothing crosses the far node): ≤ 1e-5 of the largest charge, measured 1.0e-6
    (the trapezoid rule on 4001 output times)."""
    chem = Chemistry(**BV, k0_cm_s=1e-2)
    res = engine.run(chem, PLANAR, CV, numerics=NORMAL)
    q = np.concatenate(
        [[0.0], np.cumsum(np.diff(res.time) * (res.current[1:] + res.current[:-1]) / 2)]
    )
    made = _moles(res, ("Red",)) - _moles(res, ("Red",))[0]
    expect = -solution.FARADAY * AREA_M2 * made
    q_max = np.max(np.abs(q))
    assert np.max(np.abs(q - expect)) <= 1e-5 * q_max


# --------------------------------------------------------------------------- d. R_u
@pytest.mark.parametrize(
    "ru, cdl, rate, kinetics",
    [
        (2000.0, 1e-5, 0.1, "butler_volmer"),
        (20000.0, 1e-5, 0.1, "butler_volmer"),
        (2000.0, 1e-6, 1.0, "butler_volmer"),
        (5000.0, 1e-9, 0.1, "butler_volmer"),
        (2000.0, 1e-5, 0.1, "nernst"),
    ],
)
@pytest.mark.slow
def test_ohmic_native_matches_the_independent_method_of_lines(ru, cdl, rate, kinetics, box1_native):
    """Native at Strict behind R_u against test_ohmic_solution._reference (its own grid,
    Radau at rtol 1e-9): ≤ 1e-4 of i_p. Native on box1 (`box1_native`): the reference is a
    box1 scheme at γ = 1.04, whose own mesh error (~1e-4) is what this test would read
    against box1Y (several cases fail by that margin); the test checks the R_u boundary.
    The reference takes ~7.5 min per case (Radau with a finite-difference
    Jacobian), so the full suite runs them, where _reference's cache shares
    each solution with test_ohmic_solution.py (this file runs first)."""
    wave = Waveform("CV", 0.4, -0.4, rate)
    times = np.linspace(0, 1.6 / rate, 801)
    k0 = 0.01 if kinetics == "butler_volmer" else engine.REVERSIBLE_K0_M_S * 100
    ref = _ohmic_reference(wave, ru, cdl, times, k0_cm_s=k0)
    sim = engine.run(_ohmic_chem(ru, kinetics=kinetics), PLANAR, wave, t_eval=times, Cdl_F=cdl,
                     average=False, numerics=STRICT_NATIVE)  # fmt: skip
    assert np.max(np.abs(sim.current - ref)) <= 1e-4 * np.max(np.abs(ref))


@pytest.mark.slow
def test_ohmic_default_weights_against_refined_soft_potato(softpotato_live):
    """The R_u + C_dl boundary on the default box1Y weights against an independent refined
    reference (the MOL comparison above runs on box1):
    BV k⁰ 0.01 cm/s, R_u 2000 Ω, C_dl 1 µF, ±0.4 V at 1 V/s, Soft Potato at mesh_refine 4
    (rtol 1e-9; 1.1e-5 of i_p from its refine 8). Native at the default ≤ 5e-5 of i_p
    (measured 2.6e-5; box1 2.0e-4). ~100 s, all in the reference. Runs Soft Potato live:
    skips without the extra (the independent method of lines above and the R_u fixtures
    radial_ru / parity_ru_start keep R_u + C_dl checked without it)."""
    wave = Waveform("CV", 0.4, -0.4, 1.0)
    times = np.linspace(0, 1.6, 201)
    chem = _ohmic_chem(2000.0)
    ref_num = Numerics(mesh_refine=4.0, rtol=1e-9)  # independent: Soft Potato's R_u loop
    ref = softpotato_live.run(chem, PLANAR, wave, t_eval=times, Cdl_F=1e-6, average=False,
                              numerics=ref_num).current  # fmt: skip
    sim = engine.run(chem, PLANAR, wave, t_eval=times, Cdl_F=1e-6, average=False,
                     numerics=NORMAL)  # fmt: skip
    assert sim.metadata["metric"] == "box1Y"
    assert sim.metadata["engine_choice"]["ran"] == "native"
    assert np.max(np.abs(sim.current - ref)) <= 5e-5 * np.max(np.abs(ref))


@pytest.mark.parametrize("path", ["algebraic", "root"])
@pytest.mark.parametrize("cdl", [1e-10, 1e-12])
def test_cdl_zero_root_is_the_limit_of_a_small_cdl(monkeypatch, cdl, path):
    """C_dl = 0 runs with E_eff on the algebraic row (the default) or as the
    Kirchhoff root (state-space form, metadata "root"), a
    small C_dl as a true ODE with no floor (the floor of echem-lab 1.x is gone). The
    two agree to C_dl·v plus 1e-6 of i_p at every output time, t = 0 included (both 0
    there: at rest, and the solution side's t = 0 convention). It replaces the floor
    test (C_dl below the floor used to run at the floor)."""
    wave = Waveform("CV", 0.4, -0.4, 0.1)
    times = np.linspace(0, 16, 401)
    chem = _ohmic_chem(2000.0)
    monkeypatch.setattr(solution, "KIRCHHOFF_ROW", path)
    monkeypatch.setitem(solution.simulate.__kwdefaults__, "_integrator", "Radau")
    zero = engine.run(chem, PLANAR, wave, t_eval=times, average=False, numerics=NORMAL)
    small = engine.run(chem, PLANAR, wave, t_eval=times, Cdl_F=cdl, average=False,
                       numerics=NORMAL)  # fmt: skip
    assert zero.metadata["kirchhoff"] == path and small.metadata["kirchhoff"] == "ode"
    if path == "root":
        assert zero.metadata["kirchhoff_root"]["evaluations"] > 0
    ip = np.max(np.abs(zero.current))
    assert np.max(np.abs(small.current - zero.current)) <= cdl * 0.1 + 1e-6 * ip
    assert small.current[0] == zero.current[0] == 0.0


@pytest.mark.parametrize("ru", [1e-3, 1e-6, 1e-9])
def test_vanishing_ru_tends_to_the_native_plain_curve(ru):
    """R_u → 0 with C_dl = 0 gives the R_u = 0 native curve, t = 0 included, to the
    integrator's accuracy: ≤ 1e-6 of i_p (measured ≤ 4.8e-7, at the vertex; median 1e-8).
    At t = 0 both read exactly 0: the faradaic part follows the solution side's t = 0
    convention (the flux of the uniform initial profile) behind R_u too. With C_dl > 0 the
    limit fails at t = 0 and at an exactly sampled vertex: next test but one.

    Regression (fixed): the τ floor C ≥ OHMIC_TAU_MIN/(n f v)/R_u grows as
    1/R_u, and the current u/R_u carried its charging current: 4.5e-5 of i_p at 1e-3 Ω,
    1.44 (144 %) at 1e-9 Ω. The floor's share of Kirchhoff, (C - C_dl)·dE_eff/dt, is now
    taken out: with C_dl = 0 the reported current is i_F at E_eff (flux form). There is no
    floor now: C_dl = 0 is the state-space form (E_eff the Kirchhoff root)."""
    wave = Waveform("CV", 0.4, -0.4, 0.1)
    times = np.linspace(0, 16, 401)
    plain = engine.run(
        _ohmic_chem(0.0), PLANAR, wave, t_eval=times, average=False, numerics=NORMAL
    ).current
    tiny = engine.run(
        _ohmic_chem(ru), PLANAR, wave, t_eval=times, average=False, numerics=NORMAL
    ).current
    assert np.max(np.abs(tiny - plain)) <= 1e-6 * np.max(np.abs(plain))
    assert tiny[0] == plain[0] == 0.0


# The R_u start convention at t = 0. Behind R_u the cell starts at rest at E_start:
# u(0) = 0, so E_eff(0) = E_start and no charging current flows at t = 0 (the faradaic
# part is the solution side's t = 0 reporting convention); C_dl then charges through R_u,
# τ = R_u·C_dl (no floor), and the current is continuous at the vertices. Without R_u the
# charging current is C_dl·dE/dt, right-continuous, so t = 0 reads C_dl times the first
# leg's signed slope
# (-C_dl·v on RC_WAVE). For the charging current both are the t → 0⁺ limits of their own
# circuits (a capacitor's voltage cannot jump behind a resistor; with R_u = 0 the source
# imposes the ramp at once), so R_u → 0 converges everywhere but at t = 0 and at a vertex
# sampled exactly, where the RC layer shrinks onto the sample. These are conventions of the
# current at an instant, so the tests below ask for the sampled current (average=False);
# the R_u tests above compare with a sampled reference and do the same.
RC_WAVE = Waveform("CV", 0.4, -0.4, 0.1)


def test_ru_start_is_at_rest_and_charges_as_an_rc_circuit():
    """R_u = 2000 Ω, C_dl = 10 µF (τ = 20 ms), sweep from 0.4 V where Ox's reduction is
    still negligible: over the first 0.2 s the current is the closed-form RC start-up
    -C·v·(1 - e^(-t/τ)) to 1e-4 of C·v (measured 1.7e-5, the faradaic current there),
    and exactly 0 at t = 0. The independent method of lines (test above) pins the same
    start for finite R_u at Strict, t = 0 included."""
    ru, cdl, v = 2000.0, 1e-5, RC_WAVE.scan_rate_V_s
    t = np.concatenate([[0.0, 1e-6, 1e-4, 1e-3], np.linspace(0.002, 0.2, 100), [8.0, 16.0]])
    res = engine.run(
        _ohmic_chem(ru), PLANAR, RC_WAVE, t_eval=t, Cdl_F=cdl, average=False, numerics=NORMAL
    )
    early = t <= 0.2
    rc = -cdl * v * (1.0 - np.exp(-t[early] / (ru * cdl)))  # cathodic sweep: dE/dt = -v
    err = np.abs(res.current[early] - rc)
    assert res.current[0] == 0.0
    # the current is i_F (flux form) + C_dl·dE_eff/dt from the dense output, never
    # the drop (E - E_eff)/R_u. Over the first Radau steps that difference carries E_eff's
    # tolerance over a µs: 5.8e-4 of C·v at 1 µs, 1.3e-4 at 0.1 ms (u/R_u reads 1.7e-5),
    # i.e. ≤ 3.3e-5 of i_p; from 1 ms on ≤ 3e-5 of C·v.
    assert np.max(err[1:3]) <= 1e-3 * cdl * v
    assert np.max(err[3:]) <= 1e-4 * cdl * v


def test_vanishing_ru_with_cdl_departs_from_the_plain_curve_only_at_the_kinks():
    """R_u = 1e-6 Ω, C_dl = 10 µF: the R_u = 0 curve (plus C_dl·dE/dt) to 1e-6 of i_p at
    every output but t = 0 and the vertex (measured 9e-8). There the two are the limits
    of different circuits: behind R_u the current is continuous, so t = 0 reads 0 and the
    vertex's charging contribution is the one just before it (-C_dl·v on this cathodic
    first leg); without R_u, C_dl·dE/dt is right-continuous, so t = 0 reads -C_dl·v and
    the vertex's charging contribution is +C_dl·v. Hence 5 % of i_p at t = 0 and a
    difference of 2·C_dl·v at the vertex (measured 1.000008 × 2·C_dl·v): the documented
    non-uniform limit, not a defect."""
    cdl, v = 1e-5, RC_WAVE.scan_rate_V_s
    times = np.linspace(0, 16, 401)
    vertex = int(np.flatnonzero(times == 8.0)[0])
    plain = engine.run(_ohmic_chem(0.0), PLANAR, RC_WAVE, t_eval=times, Cdl_F=cdl,
                       average=False, numerics=NORMAL).current  # fmt: skip
    tiny = engine.run(_ohmic_chem(1e-6), PLANAR, RC_WAVE, t_eval=times, Cdl_F=cdl,
                      average=False, numerics=NORMAL).current  # fmt: skip
    ip = np.max(np.abs(plain))
    smooth = np.ones(len(times), bool)
    smooth[[0, vertex]] = False
    assert np.max(np.abs(tiny[smooth] - plain[smooth])) <= 1e-6 * ip
    assert tiny[0] == 0.0
    assert plain[0] == pytest.approx(-cdl * v, rel=1e-9)
    assert tiny[vertex] - plain[vertex] == pytest.approx(-2 * cdl * v, rel=1e-4)


def test_ru_start_agrees_with_soft_potato_at_t0():
    """Soft Potato took R_u = 1e-3 Ω as negligible (R_u = 0 run plus the exact R_u·C_dl
    circuit, starting from rest): its frozen curve (strict) and the native
    run at Normal both read 0 at t = 0 and agree to 1e-5 of i_p plus the fixture's own
    error over the first ten points (live, Normal against Normal: 2.2e-9). A
    finite R_u is pinned through the independent method of lines."""
    chem, cdl = _ohmic_chem(1e-3), 1e-5
    times = np.linspace(0, 16, 401)
    t_fx, sp_, own = _parity_fixture("parity_ru_start", slice(0, 10), slice(None))
    assert np.array_equal(times, t_fx)
    nat = engine.run(chem, PLANAR, RC_WAVE, t_eval=times, Cdl_F=cdl, average=False, numerics=NORMAL)
    ip = np.max(np.abs(sp_))
    assert abs(sp_[0]) <= 1e-12 * ip and nat.current[0] == 0.0
    dev = np.max(np.abs(nat.current[:10] - sp_[:10])) / ip
    print(f"R_u start: native vs fixture {dev:.2e} <= 1e-5 + own {own:.2e}")
    assert dev <= 1e-5 + own


@pytest.mark.parametrize("ru", [0.0, 2000.0])
def test_t0_current_is_zero_with_a_block_that_carries_no_current(ru):
    """The t = 0 convention zeroes the half cell's storage and chemistry, so the block's
    flux must also stay out of the balance from which the transfers' rates are read at
    t = 0. A sink block (no current of its own; Ox taken up at k·c_Ox(0)) would read
    +3.4 µA at t = 0 from a uniform bulk, with or without R_u, where the convention
    gives 0."""
    spec = _spec(Chemistry(**BV, k0_cm_s=1e-3, D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5, Ru_ohm=ru))
    t = np.linspace(0, 16, 81)
    res = solution.simulate(spec, PLANAR, RC_WAVE, t, 0.0, NORMAL, SinkBlock(ns=2))
    assert res.current[0] == 0.0


def test_ohmic_native_is_one_run():
    """Behind R_u the native engine solves the drop with the species, no iteration.

    Timing, 0.1 V/s ±0.4 V, R_u = 2000 Ω, C_dl = 10 µF, Normal, default output times,
    on a loaded machine: native 0.4 s, engine.run on Soft Potato (fixed-point
    iteration over runs) 13.2 s (recorded, not asserted). Also: E_eff and its nodes are
    returned, so a fit can reuse them, and the potential is the applied one."""
    wave = Waveform("CV", 0.4, -0.4, 0.1)
    sim = engine.run(_ohmic_chem(2000.0), PLANAR, wave, Cdl_F=1e-5, numerics=NORMAL)
    assert sim.potential_eff is not None and np.array_equal(sim.nodes, sim.time)
    assert np.max(np.abs(sim.potential_eff - sim.potential)) > 1e-3  # the drop is there
    assert sim.metadata["engine"] == "native" and sim.metadata["Ru_ohm"] == 2000.0


# -------------------------------------------------------------- e. BoundaryBlock hook
@dataclass
class NullBlock(DenseBlock):
    """No states, no flux, no current: must leave the run untouched."""

    ns: int
    size: int = 0
    names: tuple = ()

    def initial(self, E_start, c_bulk):
        """No states."""
        return np.zeros(0)

    @property
    def e_weights(self):
        """No states."""
        return np.zeros(0)

    @property
    def w(self):
        """No current."""
        return np.zeros(self.ns)

    def atol(self):
        """No states."""
        return np.zeros(0)

    def dense(self, t, E, c0, z):
        """All zero, with the right shapes."""
        ns = self.ns
        return solution.DenseTerms(
            dz=np.zeros(0), flux=np.zeros(ns), current=0.0, dz_dz=np.zeros((0, 0)),
            dz_dc=np.zeros((0, ns)), dz_dE=np.zeros(0), dflux_dz=np.zeros((ns, 0)),
            dflux_dc=np.zeros((ns, ns)), dflux_dE=np.zeros(ns), dcur_dz=np.zeros(0),
            dcur_dc=np.zeros(ns), dcur_dE=0.0,
        )  # fmt: skip


@dataclass
class ButlerVolmerBlock(DenseBlock):
    """The core's Butler–Volmer transfer Ox + e ⇌ Red re-built as a block: reduction rate
    k0[e^{-αnfη} c_O - e^{(1-α)nfη} c_R], flux -rate into Ox and +rate into Red, current
    -nF·rate per m², with its exact partials; `size` dummy states with dz = 0."""

    ns: int
    k0: float  # m/s
    E0: float = 0.0
    alpha: float = 0.5
    n: int = 1
    size: int = 1
    o: int = 0
    r: int = 1

    @property
    def names(self):
        """One name per dummy state."""
        return tuple(f"dummy{j}" for j in range(self.size))

    def initial(self, E_start, c_bulk):
        """Dummy states start (and stay) at 1."""
        return np.ones(self.size)

    @property
    def e_weights(self):
        """Dummy states hold no charge."""
        return np.zeros(self.size)

    @property
    def w(self):
        """Ox sent into the solution has n electrons removed against Red."""
        w = np.zeros(self.ns)
        w[self.o] = self.n
        return w

    def atol(self):
        """Dummy states are O(1)."""
        return np.full(self.size, 1e-8)

    def dense(self, t, E, c0, z):
        """Rate, fluxes, current and partials, as solution._Transfer and boundary_terms."""
        ns, m, o, r = self.ns, self.size, self.o, self.r
        nf = self.n * solution.F_RT
        kf = self.k0 * math.exp(-self.alpha * nf * (E - self.E0))
        kb = self.k0 * math.exp((1 - self.alpha) * nf * (E - self.E0))
        rate = kf * c0[o] - kb * c0[r]
        drate = -self.alpha * nf * kf * c0[o] - (1 - self.alpha) * nf * kb * c0[r]
        q = -self.n * solution.FARADAY
        flux, dflux_dc, dflux_dE = np.zeros(ns), np.zeros((ns, ns)), np.zeros(ns)
        for s, sign in ((o, -1.0), (r, 1.0)):
            flux[s] = sign * rate
            dflux_dc[s, o], dflux_dc[s, r] = sign * kf, -sign * kb
            dflux_dE[s] = sign * drate
        dcur_dc = np.zeros(ns)
        dcur_dc[o], dcur_dc[r] = q * kf, -q * kb
        return solution.DenseTerms(
            dz=np.zeros(m), flux=flux, current=q * rate, dz_dz=np.zeros((m, m)),
            dz_dc=np.zeros((m, ns)), dz_dE=np.zeros(m), dflux_dz=np.zeros((ns, m)),
            dflux_dc=dflux_dc, dflux_dE=dflux_dE, dcur_dz=np.zeros(m), dcur_dc=dcur_dc,
            dcur_dE=q * drate,
        )  # fmt: skip


@dataclass
class SinkBlock(DenseBlock):
    """One state z (mol m⁻²): Ox at x = 0 is taken up at k·c_Ox(0) into z; no current."""

    ns: int
    k: float = 1e-5  # m/s
    o: int = 0
    size: int = 1
    names: tuple = ("z",)

    def initial(self, E_start, c_bulk):
        """Nothing taken up at t = 0."""
        return np.zeros(1)

    @property
    def e_weights(self):
        """No current: the uptake moves no charge."""
        return np.zeros(1)

    @property
    def w(self):
        """No current."""
        return np.zeros(self.ns)

    def atol(self):
        """z reaches ~1e-5 mol m⁻² here."""
        return np.array([1e-14])

    def dense(self, t, E, c0, z):
        """dz = k·c_Ox(0) = -flux into Ox; constant partials."""
        ns, o = self.ns, self.o
        flux, dflux_dc, dz_dc = np.zeros(ns), np.zeros((ns, ns)), np.zeros((1, ns))
        flux[o], dflux_dc[o, o], dz_dc[0, o] = -self.k * c0[o], -self.k, self.k
        return solution.DenseTerms(
            dz=np.array([self.k * c0[o]]), flux=flux, current=0.0, dz_dz=np.zeros((1, 1)),
            dz_dc=dz_dc, dz_dE=np.zeros(1), dflux_dz=np.zeros((ns, 1)), dflux_dc=dflux_dc,
            dflux_dE=np.zeros(ns), dcur_dz=np.zeros(1), dcur_dc=np.zeros(ns), dcur_dE=0.0,
        )  # fmt: skip


def test_empty_block_changes_nothing():
    """A size-0 block with zero terms gives a result identical (array_equal) to no block;
    its fields are there, empty (no states, zero current)."""
    spec = _spec(Chemistry(**BV, k0_cm_s=1e-3))
    t = np.linspace(0, 10, 201)
    a = solution.simulate(spec, PLANAR, CV, t, numerics=NORMAL)
    b = solution.simulate(spec, PLANAR, CV, t, numerics=NORMAL, boundary=NullBlock(ns=2))
    assert np.array_equal(a.current, b.current)
    for name in a.profiles:
        assert np.array_equal(a.profiles[name], b.profiles[name])
    assert a.boundary_states is None and a.current_boundary is None
    assert b.boundary_states.shape == (len(t), 0) and not np.any(b.current_boundary)


def _bv_through_a_block(size: int, ru: float = 0.0, cdl: float = 0.0):
    """(ordinary run, block run) at Strict for Butler–Volmer k0 = 1e-3 cm/s.

    MechanismSpec.validate needs a transfer and simulate needs one for n_max, so the block
    run keeps a spec transfer between two spectators S1/S2 with no bulk: their rate, flux
    and current are exactly zero for the whole run, and Ox/Red exchange only through the
    block.
    """
    base = _spec(Chemistry(**BV, k0_cm_s=1e-3, Ru_ohm=ru))
    tr = base.transfers[0]
    spectators = (SpeciesSpec("S1", 7e-6, 0.0), SpeciesSpec("S2", 7e-6, 0.0))
    blocked = replace(base, species=base.species + spectators,
                      transfers=(replace(tr, ox="S1", red="S2"),))  # fmt: skip
    t = np.linspace(0, 10, 801)
    ordinary = solution.simulate(base, PLANAR, CV, t, cdl, STRICT_NATIVE)
    block = ButlerVolmerBlock(ns=4, k0=1e-5, E0=tr.E0, alpha=tr.alpha, size=size)
    return ordinary, solution.simulate(blocked, PLANAR, CV, t, cdl, STRICT_NATIVE, block)


def test_butler_volmer_as_a_block_reproduces_the_ordinary_run():
    """With one dummy state, the block run equals the ordinary one to 1e-6 of i_p (Strict)
    (measured max 1e-9, median 4e-10); the block's own current is then the whole current.
    t = 0 included, where both read exactly 0: one t = 0 convention for blocks and
    transfers (the block's rate form would read 3e-5 of i_p there)."""
    ordinary, blocked = _bv_through_a_block(size=1)
    ip = np.max(np.abs(ordinary.current))
    assert blocked.current[0] == ordinary.current[0] == 0.0
    assert np.max(np.abs(blocked.current - ordinary.current)) <= 1e-6 * ip
    assert np.array_equal(blocked.current_boundary, blocked.current)
    assert np.all(blocked.boundary_states == 1.0)
    assert np.max(np.abs(blocked.profiles["S1"])) == 0.0


def test_t0_current_follows_soft_potato_convention():
    """At t = 0 the current is the flux-form value, as Soft Potato's gradient gives: within
    1e-4 of i_p (plus the fixture's own error) of its frozen curve at
    Strict, for a reversible couple whose rate form there is the model's start-up spike (the
    bulk is not at equilibrium with E_start: 2.5 i_p, gone in ~1e-11 s). Reporting
    the rate form at t = 0 breaks this agreement."""
    chem, wave = CASES["E-reversible"]
    t_fx, sp_, own = _parity_fixture("parity_E-reversible", slice(0, 1), slice(None))
    nat = engine.run(chem, PLANAR, wave, t_eval=t_fx, average=False, numerics=STRICT).current
    assert abs(nat[0] - sp_[0]) <= (1e-4 + own) * np.max(np.abs(sp_))


def test_early_current_after_a_step_is_resolved():
    """The time difference for dc(0)/dt must not have a fixed half-width (1e-7 of the
    leg): a CA output at 1e-12 s would average across the start-up transient and read
    84 % low. The half-width is ≤ half the time since the leg began. Check:
    Butler–Volmer (k0 = 0.01 cm/s, well conditioned near the bulk) at 1e-12 and 1e-9 s
    against the rate law on the returned concentrations, ≤ 1e-3 relative."""
    chem = Chemistry(**BV, k0_cm_s=0.01)
    wave = Waveform("CA", E_step=0.0, duration_s=1.0)
    t = np.array([0.0, 1e-12, 1e-9, 1e-6, 0.5, 1.0])
    res = engine.run(chem, Electrode(area_mm2=1.0), wave, t_eval=t, numerics=NORMAL)
    k0 = 0.01 * 1e-2  # m/s; at E = E0 both rate constants are k0
    rate = k0 * (res.profiles["Ox"][:, 0] - res.profiles["Red"][:, 0])
    law = -solution.FARADAY * 1e-6 * rate
    assert np.allclose(res.current[1:3], law[1:3], rtol=1e-3)


def test_capped_rate_derivatives_are_those_of_the_capped_rates():
    """Past surface.EXP_CAP the larger factor is frozen, so the Jacobian must not take the
    uncapped slope (4.4e25 where the rate is flat). n = 2, α = ½,
    k0 = 1 cm/s at E - E0 = ±2 V: derivatives match central differences (rel 1e-6)."""
    spec = engine.as_spec(Chemistry(**BV, k0_cm_s=1.0, n=2))
    index = {s.name: i for i, s in enumerate(spec.species)}
    tr = solution.TransferBlock(spec.transfers, index, eta_max=100.0)

    def rates(E):
        """(k_f, k_b, dk_f/dE, dk_b/dE) of the one transfer (rates.butler_volmer)."""
        return next(tr._rates(E))[3:]

    for E in (2.0, -2.0, 0.1):
        kf, kb, dkf, dkb = rates(E)
        h = 1e-7
        p, m = rates(E + h), rates(E - h)
        for d, k_p, k_m in ((dkf, p[0], m[0]), (dkb, p[1], m[1])):
            fd = (k_p - k_m) / (2 * h)
            assert abs(d - fd) <= 1e-6 * max(abs(fd), abs(d), 1e-300) + 1e-12 * max(kf, kb)


def test_t_eval_repeating_the_end_after_rounding_is_refused():
    """[0, 1, 1 + 5e-10] must not pass validation to be clipped to [0, 1, 1] and fail later
    on a shape mismatch: it is a ValueError."""
    with pytest.raises(ValueError, match="strictly increasing"):
        engine.run(Chemistry(), PLANAR, Waveform("CA", E_step=-0.5, duration_s=1.0),
                   t_eval=np.array([0.0, 1.0, 1.0 + 5e-10]), numerics=NORMAL)  # fmt: skip


def test_slow_chemistry_never_coarsens_the_mesh():
    """The first step must not be √(D/k)/50 whatever k (EC at k = 1e-12 s⁻¹ would leave
    3 nodes across the domain): it is capped by the diffusion
    mesh's first step: k = 1e-12 gives the k = 0 curve to Normal's
    discretisation (≤ 5e-4 of i_p; measured 1.6e-4: the two meshes grow at 1.02 and 1.05)."""
    t = np.linspace(0.0, 20.0, 401)
    slow = engine.run(Chemistry(mechanism="EC", k_chem_s=1e-12), PLANAR, CV, t_eval=t,
                      numerics=NORMAL)  # fmt: skip
    none = engine.run(Chemistry(mechanism="EC", k_chem_s=0.0), PLANAR, CV, t_eval=t,
                      numerics=NORMAL)  # fmt: skip
    assert slow.metadata["mesh_points"] > 50
    assert np.max(np.abs(slow.current - none.current)) <= 5e-4 * np.max(np.abs(none.current))


def test_uniform_bulk_at_equilibrium_has_no_transport(monkeypatch):
    """A right-hand side linear @ y sums terms of order D/h² ≈ 2.5e12 s⁻¹ (mesh resolving a
    1e9 s⁻¹ reaction layer) that cancel; on a uniform bulk at chemical equilibrium it
    would read 2.4e-4 mol m⁻³ s⁻¹ instead of 0, and the square scheme at pH = pKa would
    run for hours. In flux form every interior node gives 0."""
    spec = MechanismSpec(
        "E + fast reversible C",
        (SpeciesSpec("Ox", 1e-5, 0.5), SpeciesSpec("Red", 1e-5), SpeciesSpec("HOx", 1e-5, 0.5)),
        (ElectronTransfer("Ox", "Red", -0.3, 1, 1e-3),),
        (ChemicalStep("reversible", ("Ox",), ("HOx",), 1e9, kb=1e9),),
    )
    got = {}

    class Grabbed(Exception):
        """Raised by the stand-in for solve_ivp once it has the right-hand side."""

    def grab(fun, span, y0, **kw):
        got.update(f=fun(span[0], y0, *kw["args"]), n=len(y0))
        raise Grabbed

    monkeypatch.setattr(solution, "solve_ivp", grab)
    with pytest.raises(Grabbed):
        solution.simulate(spec, PLANAR, CV)
    ns = len(spec.species)
    assert np.all(got["f"][ns:] == 0.0)  # node 0 carries the electrode flux


def test_t0_current_is_zero_from_a_bulk_not_at_chemical_equilibrium():
    """The t = 0 convention (flux of the initial profile, as Soft Potato's gradient) drops
    the half cell's storage and its chemistry: Ox = Red = 0.5 mM at E = E0 with
    Ox → P at 1e3 s⁻¹ must not report 65 nA at t = 0 instead of 0."""
    spec = MechanismSpec(
        "E + C on Ox",
        (SpeciesSpec("Ox", 1e-5, 0.5), SpeciesSpec("Red", 1e-5, 0.5), SpeciesSpec("P", 1e-5)),
        (ElectronTransfer("Ox", "Red", 0.0, 1, 1e-3),),
        (ChemicalStep("first_order", ("Ox",), ("P",), 1e3),),
    )
    res = solution.simulate(spec, PLANAR, Waveform("CV", 0.0, -0.3, 0.1))
    assert res.current[0] == 0.0
    assert np.max(np.abs(res.current)) > 1e-7  # the run itself is not empty


def test_native_manifest_names_the_native_solver():
    """A native run's manifest names echemlab.solution and the R_u treatment (not
    "softpotato scipy_ivp" or, behind R_u, "iterated over Soft Potato runs"); it cites
    echem-lab, not Soft Potato."""
    man = provenance.manifest(_ohmic_chem(2000.0), PLANAR, CV, kind="simulation",
                              numerics=NORMAL)  # fmt: skip
    assert man["solver"].startswith("echemlab.solution") and "iterated" not in man["solver"]
    assert "boundary condition" in man["model"]["regime"]
    assert man["numerics"]["engine"] == "native" and list(man["cite"]) == ["echem-lab"]


def test_size_zero_block_with_a_current_keeps_it():
    """The same block with no states gives the same current (≤ 1e-6 of i_p), t = 0
    included: both 0 there (the block's rate form and
    the core's flux form would differ by 3e-5 of i_p at t = 0).

    Regression (fixed): simulate added the block's current and removed its
    flux from the flux-form balance only `if m:`; with size 0 the current was ≡ 0."""
    ordinary, blocked = _bv_through_a_block(size=0)
    ip = np.max(np.abs(ordinary.current))
    assert blocked.current[0] == ordinary.current[0] == 0.0
    assert np.max(np.abs(blocked.current - ordinary.current)) <= 1e-6 * ip


def test_butler_volmer_block_behind_ru():
    """The same comparison behind R_u = 2000 Ω, C_dl = 10 µF: the block's current flows
    through R_u like the core's (≤ 1e-6 of i_p; measured 3e-8), t = 0 included: behind
    R_u both read 0 there (at rest; the one t = 0 convention: the
    block's rate form would read 3e-5 of i_p there)."""
    ordinary, blocked = _bv_through_a_block(size=1, ru=2000.0, cdl=1e-5)
    ip = np.max(np.abs(ordinary.current))
    assert blocked.current[0] == ordinary.current[0] == 0.0
    assert np.max(np.abs(blocked.current - ordinary.current)) <= 1e-6 * ip


def _far_gain(res, D: dict) -> np.ndarray:
    """Moles (mol m⁻²) that entered from the held far node up to each output time:
    Σ D·gf_last·(c_last - c_before_last), integrated by trapezoids."""
    g = solution._metric(res.x)[1][-1]  # the last face's conductance factor (1/m)
    far = sum(d * g * (res.profiles[n][:, -1] - res.profiles[n][:, -2]) for n, d in D.items())
    return np.concatenate([[0.0], np.cumsum(np.diff(res.time) * (far[1:] + far[:-1]) / 2)])


def test_sink_block_conserves_ox_red_and_z():
    """Σ vol·(c_Ox + c_Red) + z stays at its start, less the far node's gain (no current,
    the transfer conserves Ox + Red, the sink moves Ox into z); z grows and is returned
    with its current (zero). ≤ 1e-9 of the final z, measured 5.6e-12."""
    spec = _spec(Chemistry(**BV, k0_cm_s=1e-3, D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5))
    res = solution.simulate(spec, PLANAR, CV, None, 0.0, NORMAL, SinkBlock(ns=2))
    z = res.boundary_states[:, 0]
    assert res.boundary_states.shape == (len(res.time), 1)
    assert np.array_equal(res.current_boundary, np.zeros(len(res.time)))
    total = _moles(res, ("Ox", "Red")) + z
    gained = _far_gain(res, {"Ox": 1e-9, "Red": 1e-9})
    assert z[-1] > 0
    assert np.max(np.abs(total - total[0] - gained)) <= 1e-9 * z[-1]


def test_exchange_block_runs_behind_ru_and_conserves():
    """ExchangeBlock (every coupling, a current) behind R_u = 2000 Ω, C_dl = 10 µF: the run
    succeeds, the block carries current, and Σ vol·c + z is conserved (far node's gain
    subtracted) to 1e-9 of the moles moved (measured 4.8e-13; the block carries 9 % of the
    peak current)."""
    spec = _spec(Chemistry(**BV, k0_cm_s=1e-3, D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5, Ru_ohm=2000.0))
    res = solution.simulate(spec, PLANAR, CV, None, 1e-5, NORMAL, ExchangeBlock(ns=2))
    z = res.boundary_states[:, 0]
    assert np.max(np.abs(res.current_boundary)) > 0 and np.max(z) > 0
    assert res.potential_eff is not None
    total = _moles(res, ("Ox", "Red")) + z
    gained = _far_gain(res, {"Ox": 1e-9, "Red": 1e-9})
    moved = np.max(np.abs(_moles(res, ("Red",)))) + np.max(z)
    assert np.max(np.abs(total - total[0] - gained)) <= 1e-9 * moved


# --------------------------------------------------------------------------- f. plumbing
def test_engine_name_is_validated_and_travels():
    """An unknown engine is refused; refined() keeps the engine; manifests name the preset
    from rtol and mesh and record the engine beside it."""
    with pytest.raises(ValueError, match="engine"):
        Numerics(engine="bogus").validate()
    assert NORMAL.refined().engine == "native"
    assert STRICT_NATIVE.refined().engine == "native"
    rec = numerics_record(NORMAL)
    assert rec["preset"] == "Normal" and rec["engine"] == "native"
    assert numerics_record(STRICT_NATIVE)["preset"] == "Strict"
    with pytest.raises(ValueError, match="retired"):  # the Soft Potato engine
        Numerics(engine="softpotato").validate()
    assert numerics_record(Numerics())["engine"] == "auto"  # the default, unresolved


SECOND_ORDER = MechanismSpec(
    "2nd order",
    (SpeciesSpec("Ox", 1e-5, 1.0), SpeciesSpec("Red", 1e-5), SpeciesSpec("P", 1e-5)),
    (ElectronTransfer("Ox", "Red", 0.0),),
    (ChemicalStep("second_order", ("Red", "Red"), ("P",), 1e3),),
)


def test_native_runs_second_order_and_refuses_only_unresolved_kinds():
    """Second-order chemistry runs on the native core; what
    validate_native still refuses is a kind no pH-resolved spec carries (protonation)."""
    res = engine.run(SECOND_ORDER, PLANAR, CV, numerics=NORMAL)
    assert res.metadata["engine_choice"]["ran"] == "native"
    assert np.all(np.isfinite(res.current))
    proton = replace(SECOND_ORDER, pH=7.0, chemistry=(
        ChemicalStep("protonation", ("Red",), ("P",), 1e8, pKa=5.0),))  # fmt: skip
    with pytest.raises(ValueError, match="does not take 'protonation'"):
        solution.validate_native(proton, PLANAR, CV)


def test_native_engine_travels_in_fit_yaml():
    """fit.yaml writes engine: native and reads it back; a file without it is "auto";
    a manifest records the engine beside the preset."""
    cfg = config.FitConfig(chemistry=Chemistry(**BV), electrode=PLANAR, waveform=CV,
                           fit=["k0_cm_s"], read=config.ReadSpec(),
                           numerics=STRICT_NATIVE)  # fmt: skip
    text = config.to_yaml(cfg)
    assert "engine: native" in text
    assert config.from_yaml(text).numerics == STRICT_NATIVE
    old = "\n".join(line for line in text.splitlines() if "engine:" not in line)
    assert config.from_yaml(old).numerics == replace(STRICT, engine="auto")
    with pytest.raises(ValueError, match="engine"):
        config.from_yaml(text.replace("engine: native", "engine: bogus"))
    man = provenance.manifest(Chemistry(), PLANAR, CV, kind="simulation", numerics=NORMAL)
    assert man["numerics"]["engine"] == "native" and man["numerics"]["preset"] == "Normal"


def test_native_engine_runs_a_sphere():
    """engine.run on the native core accepts a sphere (validate_native does not refuse
    radial) and records its geometry and area. engine.native_refusal (app
    selector, fit.yaml at load) does not refuse it either."""
    sphere = Electrode(geometry="sphere", radius_um=5.0)
    res = engine.run(Chemistry(), sphere, CV, numerics=NORMAL)
    assert res.metadata["geometry"] == "sphere"
    assert res.metadata["area_m2"] == pytest.approx(4 * np.pi * 25e-12)
    assert engine.native_refusal(Chemistry(), sphere, CV) is None


@pytest.mark.parametrize("electrode", [PLANAR, Electrode(geometry="cylinder", radius_um=5.0)],
                         ids=["planar", "cylinder"])  # fmt: skip
def test_native_refusal_no_longer_names_second_order(electrode):
    """engine.native_refusal (the app's selector, fit.yaml at load) finds nothing to refuse
    in a second-order model, on any geometry."""
    assert engine.native_refusal(SECOND_ORDER, electrode, CV) is None


@pytest.mark.parametrize("draft", [False, True], ids=["shipped", "draft"])
@pytest.mark.parametrize("name", list(TEMPLATES))
def test_native_refusal_accepts_what_the_engine_runs(name, draft):
    """Templates (protonation, square scheme, EE, ECE) and simple E/EC/EC' are in scope:
    nothing refused, and validate_native agrees on every one that resolves. A draft's
    values are NaN (to fill in), so it is judged on structure alone."""
    spec = TEMPLATES[name]()
    assert engine.native_refusal(blank(spec) if draft else spec, PLANAR, CV) is None
    for mech in ("E", "EC", "EC'"):
        chem = Chemistry(mechanism=mech, Ru_ohm=50.0)
        assert engine.native_refusal(chem, PLANAR, CV) is None
        solution.validate_native(engine.as_spec(chem), PLANAR, CV)
    # CA behind R_u runs on the Kirchhoff row; Soft Potato's path still refuses it
    step = Waveform("CA", E_step=-0.5)
    assert engine.native_refusal(Chemistry(Ru_ohm=100.0), PLANAR, step) is None


def test_native_fit_yaml_loads_second_order_and_a_sphere():
    """A native fit.yaml with a second-order step loads (the core runs it), as does a
    sphere. Its header says the native
    solver ran it and keeps the Soft Potato citation request."""
    cfg = config.FitConfig(chemistry=Chemistry(**BV), electrode=PLANAR, waveform=CV,
                           fit=["k0_cm_s"], read=config.ReadSpec(),
                           numerics=NORMAL)  # fmt: skip
    text = config.to_yaml(cfg)
    assert "native solver" in text and "CITATION.md" in text
    sphere = replace(cfg, electrode=Electrode(geometry="sphere", radius_um=5.0))
    assert config.from_yaml(config.to_yaml(sphere)).electrode.geometry == "sphere"
    # a 2.0-dev file that names the retired Soft Potato engine loads, as "auto"
    soft = config.to_yaml(sphere).replace("engine: native", "engine: softpotato")
    assert "engine: softpotato" in soft
    assert config.from_yaml(soft).numerics.engine == "auto"
    second = replace(cfg, chemistry=SECOND_ORDER, fit=["ET1.E0"])
    assert config.from_yaml(config.to_yaml(second)).chemistry == SECOND_ORDER


def test_fit_model_card_names_the_native_solver():
    """A fit records echemlab.solution as its model card, behind R_u too (Soft Potato's
    card, E_eff iterated over its runs, retired)."""
    plain = fit._card(Chemistry(), NORMAL)
    assert "native engine" in plain["regime"]
    assert "native engine" in fit._card(Chemistry(), Numerics())["regime"]  # "auto"
    ohmic = fit._ohmic_card(_ohmic_chem(2000.0), [], NORMAL)
    assert "boundary condition" in ohmic["regime"] and "Soft Potato" not in ohmic["regime"]


@pytest.mark.slow
def test_fit_on_the_native_engine_recovers_k0():
    """Two scan rates simulated and fitted with the native engine: k0 within 3 % from a
    start a decade off (measured: 2.000e-3, noise-free data on the same engine)."""
    truth = Chemistry(**BV, k0_cm_s=2e-3)
    sweeps = []
    for v in (0.1, 1.0):
        wave = Waveform("CV", 0.5, -0.5, v)
        t = np.linspace(0, 2 / v, 401)
        sim = engine.run(truth, PLANAR, wave, t_eval=t, numerics=NORMAL)
        sweeps.append(fit.Sweep(f"{v} V/s", sim.potential, sim.current, wave, time_s=t))
    out = fit.fit_sweeps(sweeps, replace(truth, k0_cm_s=2e-2), PLANAR, ["k0_cm_s"],
                         workers=1, numerics=NORMAL)  # fmt: skip
    assert out.success
    assert out.values["k0_cm_s"] == pytest.approx(2e-3, rel=0.03)


def test_native_model_card_renders_without_references():
    """Regression: the app's model_card read card["references"], which the native card has
    not, so a native fit's results panel raised KeyError after the fit."""
    from app_parts.simulate_tab import model_card

    model_card(fit._card(Chemistry(), NORMAL))  # bare mode: no Streamlit runtime needed
