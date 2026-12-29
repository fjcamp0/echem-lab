"""
softpotato_live.py — Soft Potato 3.4.2 run live, for the cross-check tests only.

echem-lab 2.0 retired Soft Potato from its runtime: `echemlab` imports it nowhere,
and the engine selector has no Soft Potato engine. This module keeps, for tests, the adapter
`echemlab/engine.py` used to run it (1.x to 2.0-dev: mechanism, geometry, waveform and mesh
shims, Marcus–Hush–Chidsey kinetics, interval-averaged current by Gauss–Legendre quadrature,
and the R_u fixed point over Soft Potato runs), moved here unchanged apart from the entry
point `run`. It imports softpotato at module level: reach it through the `softpotato_live`
fixture (tests/conftest.py), which skips when the `crosscheck` extra is not installed.

Every test that uses it is a cross-check that is skipped when the extra is not installed;
none is the only check of a capability.

Inputs:  a solution model (Chemistry or MechanismSpec), Electrode, a CV/LSV/CA Waveform,
         optional output times, C_dl (F) and Numerics (rtol, mesh_refine; engine ignored).
Outputs: echemlab.solution.SimResult, as engine.run returned for numerics.engine
         "softpotato" while Soft Potato was an engine.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np
import softpotato as sp
from softpotato.reactions import ElectrochemicalStep, Mechanism
from softpotato.techniques import CallableSegment, CustomWaveform

from echemlab import SOFTPOTATO_CITATION, lumping
from echemlab.engine import CURRENT_AVERAGED, CURRENT_SAMPLED, Model, _steps, as_spec, resolve
from echemlab.mechanism import (
    F_RT_25C,
    M_TO_MOL_M3,
    SECOND_ORDER_KINDS,
    ChemicalStep,
    ElectronTransfer,
    MechanismSpec,
)
from echemlab.params import (
    CM2_S_TO_M2_S,
    CM_S_TO_M_S,
    MM2_TO_M2,
    UM_TO_M,
    Electrode,
    Numerics,
    Waveform,
)
from echemlab.solution import (
    MESH_GAMMA,
    MESH_RESOLUTION,
    REVERSIBLE_K0_M_S,
    SP_MESH_GAMMA,
    SP_MESH_POINTS,
    SimResult,
    capped_first_step,
    mesh_lengths,
    solver_atol,
)
from echemlab.surface import (
    FARADAY,
    GAS_CONSTANT,
    MARCUS_ETA_MARGIN,
    MARCUS_ETA_ROUND,
    SINGLE_TIME_NOTE,
    _interval_average,
    _marcus_spline,
)

SOFTPOTATO_VERSION = sp.__version__


def run(
    model: Model,
    electrode: Electrode,
    wave: Waveform,
    t_eval: np.ndarray | None = None,
    pH: float | None = None,
    Cdl_F: float = 0.0,
    guess: np.ndarray | None = None,
    numerics: Numerics = Numerics(),
    average: bool = True,
) -> SimResult:
    """One Soft Potato run of a solution model, as engine.run(numerics.engine="softpotato")
    ran it while Soft Potato was an engine: a ramp (CV, LSV) or a CA, behind model.Ru_ohm by
    the E_eff fixed point (_run_ohmic), fast steps lumped; no CPE, R_u law or R_p (those ran
    natively)."""
    if not wave.is_ramp:
        raise ValueError("Soft Potato runs CV, LSV and CA only")
    # engine.run's checks, as they were before the adapter moved here; the engine field is
    # ignored here (a capture preset may carry "softpotato" as a label)
    if not (np.isfinite(Cdl_F) and Cdl_F >= 0):
        raise ValueError("C_dl must be finite and ≥ 0")
    replace(numerics, engine="auto").validate()
    wave.validate(float(getattr(model, "Ru_ohm", 0.0) or 0.0))
    resolved = resolve(model, pH, numerics.equilibrium)
    lumped = lumping.reduce(resolved)
    averaged = average and wave.technique != "CA"  # a step is sampled
    out = _run(lumped.spec, electrode, wave, t_eval, Cdl_F, guess, numerics, averaged)
    out.metadata.setdefault("solution_current", CURRENT_AVERAGED if averaged else CURRENT_SAMPLED)
    if lumped.groups:
        out.profiles = lumped.expand(out.profiles)
    out.metadata["engine_choice"] = {"requested": "softpotato", "ran": "softpotato"}
    return out


def softpotato_chemistry_refusal(model: Model | None) -> str | None:
    """Why Soft Potato cannot run this model's chemistry, None if it can: second-order
    steps it cannot hold: a reverse rate k_b, a second_order step with two products,
    a second-order step marked fast. Soft Potato's three kinds are irreversible with at most
    one product (dimerisation, A + B → C) or two (disproportionation)."""
    bad = []
    for i, c in enumerate(_steps(model), 1):
        if c.kind not in SECOND_ORDER_KINDS:
            continue
        if c.kb is not None or c.fast:
            bad.append(f"C{i} ({c.kind}, reversible)")
        elif c.kind == "second_order" and len(c.products) > 1:
            bad.append(f"C{i} ({c.kind}, two products)")
    if not bad:
        return None
    return ("Soft Potato takes only irreversible second-order steps A + B → C, 2 A → A2 and "
            "2 B → A + C, not "
            + ", ".join(bad) + "; run it on the native engine")  # fmt: skip


# The native engine's interim accuracy warning (engine.FAST_STEP_WARN_K_S), narrowed to
# what the C_dl = 0 root-path step cap (solution.ROOT_MAX_STEP_RT_F) does not cover. On
# the native engine at the Normal preset a fast first-order step can err by more than 1e-4
# of i_p with no error raised: the current's node-0 dc/dt comes from the dense output,
# which no error estimate controls. Behind R_u at C_dl = 0 the cap fixes it (≤ 3e-7 of i_p
# from 1 Ω to 1 MΩ, k up to 1e6), and with C_dl from 1 pF to 100 nF it reads ≤ 8e-6; what
# is left is R_u = 0, which engine.py warns from k = 1e5 at Normal.


def uses_exact_nernst(spec: MechanismSpec, planar: bool) -> bool:
    """True when Soft Potato's NernstianEquilibrium is trustworthy for this case."""
    return (
        planar
        and len(spec.transfers) == 1
        and not spec.chemistry
        and spec.transfers[0].k0_cm_s is None
    )


@dataclass(frozen=True)
class MarcusHushChidsey(sp.HeterogeneousKinetics):
    """Marcus–Hush–Chidsey rate constants for a diffusing couple (n = 1), k0 in m/s.

    Soft Potato 3.4.2 has no Marcus kinetics, but its solver reads any
    HeterogeneousKinetics through rate_constants(E). The rate is the one surface.py uses
    for a layer (Weber & Creager 1994, eqs. 1A-1B, normalised so k_f = k_b = k0 at E0'):
    k_f = k0·exp L(η), k_b = k0·exp(L(η) + η), η = f(E - E0'), L = ln(k_red/k0) from
    surface.marcus_log_kred. The Nernst ratio k_b/k_f = exp η is exact whatever the spline
    error in L. L is read from surface's cached cubic spline; a potential beyond the
    table rebuilds it wider (R_u can move E_eff past the applied window).
    """

    k0: float
    lambda_eV: float
    E0: float = 0.0
    n: int = 1
    T: float = 298.15
    R: float = GAS_CONSTANT
    F: float = FARADAY

    def _log_kred(self, eta: np.ndarray) -> np.ndarray:
        """L(η) = ln(k_red/k0), η in kT units, from the spline (widened when needed)."""
        lam = self.lambda_eV * self.F / (self.R * self.T)  # λ/kT: eV over kT in eV
        reach = float(np.max(np.abs(eta))) + MARCUS_ETA_MARGIN
        eta_max = MARCUS_ETA_ROUND * max(1, math.ceil(reach / MARCUS_ETA_ROUND))
        return _marcus_spline(lam, float(eta_max))(eta)

    def rate_constants(self, E):
        """(k_f, k_b) in m/s: reduction and oxidation, as Soft Potato's ButlerVolmer."""
        scalar = np.isscalar(E)
        eta = self.n * self.F / (self.R * self.T) * (np.asarray(E, dtype=float) - self.E0)
        log_kf = self._log_kred(np.atleast_1d(eta))
        kf = self.k0 * np.exp(log_kf)
        kb = self.k0 * np.exp(log_kf + np.atleast_1d(eta))
        if scalar:
            return float(kf[0]), float(kb[0])
        return kf.reshape(np.shape(eta)), kb.reshape(np.shape(eta))


def _kinetics(t: ElectronTransfer, exact_nernst: bool):
    """Nernstian, fast Butler–Volmer (reversible), Butler–Volmer or Marcus; k0 in m/s."""
    if t.marcus:
        return MarcusHushChidsey(k0=t.k0_cm_s * CM_S_TO_M_S, lambda_eV=t.lambda_eV, E0=t.E0)
    if t.k0_cm_s is None and exact_nernst:
        return sp.NernstianEquilibrium(E0=t.E0, n=t.n)
    if t.k0_cm_s is None:
        return sp.ButlerVolmer(k0=REVERSIBLE_K0_M_S, alpha=0.5, E0=t.E0, n=t.n)
    return sp.ButlerVolmer(k0=t.k0_cm_s * CM_S_TO_M_S, alpha=t.alpha, E0=t.E0, n=t.n)


def _reaction(c: ChemicalStep):
    """Soft Potato homogeneous reaction; second-order k from M⁻¹s⁻¹ to m³ mol⁻¹ s⁻¹."""
    k = c.k / M_TO_MOL_M3 if c.kind in SECOND_ORDER_KINDS else c.k
    prod = c.products[0] if c.products else None
    if c.kind == "first_order":
        return sp.FirstOrderReaction(c.reactants[0], prod, k=k)
    if c.kind == "reversible":
        return sp.ReversibleReaction(c.reactants[0], c.products[0], k_f=k, k_b=c.kb)
    if c.kind == "second_order":
        return sp.SecondOrderReaction(c.reactants[0], c.reactants[1], prod, k=k)
    if c.kind == "dimerization":
        return sp.DimerizationReaction(c.reactants[0], prod, k=k)
    return sp.DisproportionationReaction(c.reactants[0], c.products[0], c.products[1], k=k)


def build_mechanism(model: Model, planar: bool = True, pH: float | None = None) -> Mechanism:
    """Assemble the Soft Potato Mechanism for any MechanismSpec (or simple Chemistry)."""
    refusal = softpotato_chemistry_refusal(model)
    if refusal:
        raise ValueError(refusal)
    spec = as_spec(model, pH)
    species = [sp.Species(s.name, s.D_cm2_s * CM2_S_TO_M2_S, s.c_mM) for s in spec.species]
    exact = uses_exact_nernst(spec, planar)
    steps = [ElectrochemicalStep(t.ox, t.red, _kinetics(t, exact)) for t in spec.transfers]
    reactions = [_reaction(c) for c in spec.chemistry]
    return Mechanism(
        species,
        reactions=reactions or None,
        electrochemical_steps=steps,
        name=spec.name,
    )


# Soft Potato 3.4.2 sizes its default mesh from the diffusion layer 6·√(D·t_max) only
# (100 points, expansion 1.05), so its first step can be 1-2 µm: fine for a mm
# electrode, but it does not resolve a 5 µm sphere (at 1 mV/s the plateau comes out 14 %
# below the analytical current) nor a thin reaction layer √(D/k) behind a fast chemical
# step. The first step is therefore capped at a fiftieth of the smallest such length,
# and the expansion lowered to 1.02: capping the first step alone still left the
# microsphere current 0.25 % high, with 1.02 it is within 0.05 % (≈2× the points).
# Guarded by test_slow_lsv_on_sphere_matches_duhamel_solution,
# test_ece_fast_chemistry_doubles_steady_state_current and
# test_slow_sweep_on_hemisphere_reaches_steady_state.
# MESH_RESOLUTION, MESH_GAMMA, SP_MESH_* and the lengths: solution.py (one policy).


def _mesh_kwargs(
    spec: MechanismSpec,
    electrode: Electrode,
    numerics: Numerics = Numerics(),
    t_max: float | None = None,
) -> dict | None:
    """dx_min small enough for the electrode radius and the fastest chemical step.

    numerics.mesh_refine divides the first step and the step growth (γ - 1); on Soft
    Potato's default mesh it multiplies the point count instead, which does the same.
    With t_max (the programme's duration) the first step is never coarser than that
    default mesh's (solution.capped_first_step); without it, the physical length alone.
    """
    refine = numerics.mesh_refine
    lengths = mesh_lengths(spec, electrode)
    if not lengths:
        if refine == 1:
            return None
        return {"n_points": round(SP_MESH_POINTS * refine),
                "gamma": 1 + (SP_MESH_GAMMA - 1) / refine}  # fmt: skip
    dx_min = min(lengths) / (MESH_RESOLUTION * refine)
    if t_max is not None:
        dx_min = capped_first_step(spec, electrode, t_max, refine)
    return {"dx_min": dx_min, "gamma": 1 + (MESH_GAMMA - 1) / refine}


def build_geometry(electrode: Electrode):
    """Soft Potato geometry in SI units."""
    electrode.validate()
    r0 = electrode.radius_um * UM_TO_M
    if electrode.geometry == "planar":
        return sp.PlanarGeometry(area=electrode.area_mm2 * MM2_TO_M2)
    if electrode.geometry == "sphere":
        return sp.SphericalGeometry(r0=r0, hemisphere=False)
    if electrode.geometry == "hemisphere":
        return sp.SphericalGeometry(r0=r0, hemisphere=True)
    return sp.CylindricalGeometry(r0=r0, length=electrode.length_mm * 1e-3)


def build_technique(wave: Waveform):
    """Soft Potato waveform object for CV, LSV or CA."""
    wave.validate()
    if wave.technique == "CV":
        return sp.CyclicVoltammetry(
            E_start=wave.E_start,
            E_vertex1=wave.E_vertex,
            # Soft Potato's own three-segment cycle: start → vertex1 → vertex2 → start.
            E_vertex2=wave.E_vertex2 if wave.three_segment else wave.E_start,
            scan_rate=wave.scan_rate_V_s,
            n_cycles=wave.n_cycles,
        )
    if wave.technique == "LSV":
        return sp.LinearSweepVoltammetry(
            E_start=wave.E_start, E_end=wave.E_vertex, scan_rate=wave.scan_rate_V_s
        )
    return sp.Chronoamperometry(E_step=wave.E_step, duration=wave.duration_s)


def electrode_area_m2(electrode: Electrode) -> float:
    """Active area in m², whatever the geometry (Electrode.area_m2; no Soft Potato object)."""
    electrode.validate()
    return float(electrode.area_m2)


def _solve(
    spec: MechanismSpec,
    electrode: Electrode,
    technique,
    t_eval,
    exact_nernst=True,
    numerics: Numerics = Numerics(),
):
    """One Soft Potato run of a technique (built-in or CustomWaveform); checked result.

    exact_nernst=False replaces NernstianEquilibrium by the fast Butler–Volmer of
    REVERSIBLE_K0_M_S even where the former would be exact (runs behind R_u).
    """
    planar = electrode.geometry == "planar" and exact_nernst
    res = sp.simulate(
        technique,
        build_mechanism(spec, planar=planar),
        geometry=build_geometry(electrode),
        t_eval=t_eval,
        solver_kwargs={"rtol": numerics.rtol, "atol": solver_atol(spec, numerics.rtol)},
        mesh_kwargs=_mesh_kwargs(spec, electrode, numerics, technique.duration),
    )
    if not res.solver_result.success:
        raise RuntimeError(f"Soft Potato solver failed: {res.solver_result.message}")
    return res


def _result(res, **extra) -> SimResult:
    """SimResult from a Soft Potato result (current replaced by extra['current'] if given)."""
    solver = res.solver_result
    out = dict(
        time=np.asarray(res.time),
        potential=np.asarray(res.potential),
        current=np.asarray(res.current),
        x=np.asarray(solver.x),
        profiles={k: np.asarray(v) for k, v in solver.concentrations.items()},
        metadata={**res.metadata, "softpotato": SOFTPOTATO_VERSION},
    )
    out.update(extra)
    return SimResult(**out)


def _run(spec, electrode, wave, t_eval, Cdl_F, guess, numerics, average=False) -> SimResult:
    """One run of a resolved (and lumped) spec on the engine numerics names; `average`
    (a sweep, from run) returns the interval-averaged faradaic current."""
    technique = build_technique(wave)
    if spec.Ru_ohm > 0:
        return _run_ohmic(spec, electrode, wave, technique, t_eval, Cdl_F, guess, numerics,
                          average)  # fmt: skip
    quad = None
    if average:
        t_out = _checked_t_eval(t_eval, technique) if t_eval is not None else None
        t_out = technique.time_grid() if t_out is None else t_out
        quad = _Quadrature.of(t_out, wave, technique.event_times)
    if quad is None:  # sampled (CA, average=False, or one output time)
        res = _solve(spec, electrode, technique, t_eval, numerics=numerics)
        current = np.asarray(res.current)
        if Cdl_F > 0 and wave.technique != "CA":  # a step's charging spike is not modelled
            current = current + Cdl_F * _sweep_rate(technique, res.time)
        out = _result(res, current=current)
        if average:  # one output time: nothing to average over
            out.metadata["solution_current"] = SINGLE_TIME_NOTE
        return out
    res = _solve(spec, electrode, technique, quad.ask, numerics=numerics)
    current = np.asarray(res.current, float)
    current = quad.average(current) + Cdl_F * _sweep_rate(technique, t_out)
    return _result(res, current=current, **quad.rows(res))


# ------------------------------------------------------------- interval-averaged current
# Gauss–Legendre points per quadrature interval. The interval ends are the output
# bins' edges and the programme's vertices, so the integrand is smooth inside each: three
# points are exact to degree 5, and what is left is the dense output's own interpolation
# error (measured against a 4001-point trapezoid of the same run: 1.9e-5 of i_p in the
# vertex bin, where the current starts as √(t − t_v), far less elsewhere).
QUAD_POINTS = 3
_GAUSS_X, _GAUSS_W = np.polynomial.legendre.leggauss(QUAD_POINTS)


def _bin_edges(t: np.ndarray, wave: Waveform) -> np.ndarray | None:
    """The edges (lo, hi concatenated) of surface._interval_average's bins for these output
    times; None for one distinct time. Read from the function itself, so the bins of every
    engine are the same by construction."""
    seen: list[np.ndarray] = []

    def record(tq: np.ndarray) -> np.ndarray:
        """Keep the times asked for; their values do not matter here."""
        seen.append(np.asarray(tq, float))
        return np.zeros(np.shape(tq))

    if _interval_average(np.asarray(t, float), record, wave) is None:
        return None
    return seen[0]


@dataclass(frozen=True)
class _Quadrature:
    """Interval averages of a sampled current: Gauss–Legendre points between knots (bin
    edges and vertices), the charge at each knot as their cumulative sum, and
    surface._interval_average's Δq/Δt over the bins.

    No grading towards t = 0 or a vertex, where the current is not smooth (a t^-1/2 or
    kinetic start-up transient when E_start is near E0′; √(t − t_v) after a vertex): tried,
    it was worse. Soft Potato's current is the gradient of its profile, which lags the
    true flux for the first ~1e-3 of a 2.5 mV bin after t = 0 and after each segment restart;
    graded points sampled that lag (first bin 4.6e-4 of i_p from the native charge instead
    of 1.2e-4, vertex bin 3.6e-5 instead of 1.4e-5). Plain Gauss points stay clear of it.
    """

    t_out: np.ndarray  # output times
    wave: Waveform
    knots: np.ndarray  # sorted, distinct
    points: np.ndarray  # (n_knots - 1, QUAD_POINTS): Gauss points of each knot interval
    weights: np.ndarray  # (n_knots - 1, QUAD_POINTS): their weights (s)
    ask: np.ndarray  # output times and points, sorted, distinct: the evaluation times

    @classmethod
    def of(cls, t_out: np.ndarray, wave: Waveform, events) -> _Quadrature | None:
        """The plan for these output times, or None for one distinct time."""
        edges = _bin_edges(t_out, wave)
        if edges is None:
            return None
        lo, hi = float(edges.min()), float(edges.max())
        inner = [float(e) for e in events if lo < e < hi]  # a kink in i(t): a knot
        knots = np.unique(np.concatenate([edges, inner]))
        mid, half = 0.5 * (knots[1:] + knots[:-1]), 0.5 * np.diff(knots)
        points = mid[:, None] + half[:, None] * _GAUSS_X[None, :]
        weights = half[:, None] * _GAUSS_W[None, :]
        t_out = np.asarray(t_out, float)
        ask = np.union1d(t_out, points.ravel())
        return cls(t_out, wave, knots, points, weights, ask)

    def index(self, times: np.ndarray) -> np.ndarray:
        """Rows of `ask` that hold these times (each is in it exactly)."""
        return np.searchsorted(self.ask, times)

    def average(self, current: np.ndarray) -> np.ndarray:
        """Interval-averaged current at the output times from the current on `ask`."""
        at = np.asarray(current, float)[self.index(self.points.ravel())]
        pieces = np.sum(at.reshape(self.points.shape) * self.weights, axis=1)
        q = np.concatenate([[0.0], np.cumsum(pieces)])  # charge at the knots
        return _interval_average(self.t_out, lambda tq: np.interp(tq, self.knots, q), self.wave)

    def rows(self, res) -> dict:
        """time, potential and profiles of a Soft Potato result on `ask`, at the outputs."""
        keep = self.index(self.t_out)
        solver = res.solver_result
        return {
            "time": self.t_out,
            "potential": np.asarray(res.potential)[keep],
            "profiles": {k: np.asarray(v)[keep] for k, v in solver.concentrations.items()},
        }


def _checked_t_eval(t_eval, technique) -> np.ndarray:
    """Output times checked as Soft Potato would (strictly increasing, finite, in the
    programme), a rounding past the end set to the end: the merging done here (R_u nodes,
    quadrature points) would otherwise hide a bad time instead of refusing it."""
    # [-1, 0, 1] merged with the nodes returned the initial state twice.
    t_eval = np.asarray(t_eval, float)
    end = technique.duration
    if (t_eval.ndim != 1 or t_eval.size == 0 or not np.all(np.isfinite(t_eval))
            or np.any(np.diff(t_eval) <= 0) or t_eval[0] < 0
            or t_eval[-1] > end * (1 + 1e-9)):  # fmt: skip
        raise ValueError(f"t_eval must be strictly increasing finite times in [0, {end:g}] s")
    t_eval = np.minimum(t_eval, end)  # a rounding past the end is the end
    if np.any(np.diff(t_eval) <= 0):  # [.., end, end + 1e-10] would repeat the end
        raise ValueError(f"t_eval must be strictly increasing finite times in [0, {end:g}] s")
    return t_eval


# ------------------------------------------------------------------ uncompensated resistance
# Time nodes per volt of programme travel (0.5 mV apart), as surface.simulate's default.
# E_eff is interpolated linearly between nodes and i_F taken as linear between them; the
# discretisation error is O(h²) (tested by halving).
OHMIC_POINTS_PER_V = 2000
# Fixed point reached when max |Φ(E_eff) - E_eff| ≤ max(OHMIC_TOL_ABS_V, OHMIC_TOL_REL ×
# the largest ohmic drop). Soft Potato's current, and the drop computed from it, carry the
# integrator's relative noise: at its default rtol = 1e-6 iterations stalled at 0.5-2e-6 of
# the drop, so 1e-5 sat above that floor; at SOLVER_RTOL = 1e-8 the floor is lower still and
# 1e-5 is kept. The 1e-7 V floor is ~1e-3 of the 0.1 mV a fit moves E0 by.
OHMIC_TOL_ABS_V = 1e-7
OHMIC_TOL_REL = 1e-5
OHMIC_MAX_RUNS = 80  # a 300 mV drop (R_u·i_p ≈ 12 RT/F) converged in 24 runs
OHMIC_ANDERSON_DEPTH = 5
OHMIC_MIXING = 0.5  # damping of the plain step; Picard alone diverges once R_u·di/dE > 1
# Negligible R_u, as on the surface: when the drop of the R_u = 0 run (R_u·(max|i_F| +
# C·v), on the run's own nodes, so not tied to the output times) and τ·v are both ≤ this ×
# RT/(n_max F), the run is the R_u = 0 one plus the exact R_u·C_dl charging current, and
# the result says so (metadata["ohmic_drop"]).
OHMIC_NEGLIGIBLE = 1e-6
OHMIC_NEGLIGIBLE_NOTE = (
    "negligible: species simulated at E_eff = E (drop ≤ 1e-6 RT/nF), double layer as an "
    "R_u·C_dl circuit"
)


# What a run behind R_u takes for granted, for the model card of fits and manifests.
OHMIC_ASSUMPTIONS = [
    "uncompensated resistance R_u in series with the faradaic process and the double "
    "layer: both are driven by E_eff = E - i·R_u (Kirchhoff, C_dl·dE_eff/dt = "
    "(E - E_eff)/R_u - i_F); R_u and a slow k0 shape a wave similarly, so fit them "
    "together only with care",
    "potential-independent C_dl, one per sweep, charged through R_u; the current starts "
    "at zero at E_start (no charging current before the sweep)",
    "E_eff found by fixed-point iteration over Soft Potato runs (Anderson mixing), to "
    "max(1e-7 V, 1e-5 of the largest drop); CV and LSV only",
]


def describe_ohmic(model: Model) -> dict:
    """Regime, assumptions and references of a solution model behind R_u (model card)."""
    return {
        "model": "solution",
        "regime": f"species in solution (Soft Potato), R_u = {model.Ru_ohm:.4g} Ω, "
        "E_eff iterated by echem-lab",
        "assumptions": list(OHMIC_ASSUMPTIONS),
        "cite": ["softpotato"],
        "references": {"softpotato": SOFTPOTATO_CITATION},
    }


def _sweep_rate(technique, t: np.ndarray) -> np.ndarray:
    """dE/dt of a CV/LSV programme at each time, right-continuous at the vertices.

    A forward difference inside each linear leg (exact; 1e-9 of the duration ahead),
    backward only at the programme's end.
    """
    t = np.asarray(t, float)
    dt = 1e-9 * technique.duration
    a = np.where(t + dt <= technique.duration, t, t - dt)
    return (np.asarray(technique.potential(a + dt)) - np.asarray(technique.potential(a))) / dt


def _ohmic_nodes(wave: Waveform, technique, t_eval: np.ndarray | None) -> np.ndarray:
    """Uniform nodes, the programme's vertices and the output times, merged."""
    duration = technique.duration
    n = max(int(OHMIC_POINTS_PER_V * wave.travel_V), 50) + 1
    parts = [np.linspace(0.0, duration, n), np.asarray(technique.event_times, float)]
    if t_eval is not None:
        parts.append(np.asarray(t_eval, float))
    nodes = np.unique(np.concatenate(parts))
    return nodes[(nodes >= 0) & (nodes <= duration)]


def _kirchhoff(nodes: np.ndarray, E: np.ndarray, i_f: np.ndarray, r: float, c: float):
    """E_eff solving C·dE_eff/dt = (E - E_eff)/R - i_F exactly, E and i_F linear between nodes.

    With g = E - R·i_F (linear on each interval, slope s) and τ = R·C, the solution over
    an interval h is E_eff(h) = g(h) - τs + (E_eff(0) - g(0) + τs)·e^(-h/τ). Start: E_eff = E
    (no current before the programme). C = 0: E_eff = g.
    """
    g = E - r * i_f
    if c == 0:
        return g
    tau = r * c
    h = np.diff(nodes)
    a = np.exp(-h / tau)
    ts = tau * np.diff(g) / h
    y = np.empty_like(g)
    y[0] = E[0]
    for k in range(len(h)):  # a recurrence: ~1 ms per thousand nodes
        y[k + 1] = g[k + 1] - ts[k] + (y[k] - g[k] + ts[k]) * a[k]
    return y


def _anderson(xs: list, fs: list, x: np.ndarray, f: np.ndarray) -> np.ndarray:
    """Next iterate by Anderson mixing (type II) over the stored iterates and residuals."""
    if len(fs) < 2:
        return x + OHMIC_MIXING * f
    dF = np.array([fs[k + 1] - fs[k] for k in range(len(fs) - 1)]).T
    dX = np.array([xs[k + 1] - xs[k] for k in range(len(xs) - 1)]).T
    gamma = np.linalg.lstsq(dF, f, rcond=None)[0]
    return x + OHMIC_MIXING * f - (dX + OHMIC_MIXING * dF) @ gamma


def _run_ohmic(
    spec,
    electrode,
    wave,
    technique,
    t_eval,
    Cdl_F,
    guess,
    numerics: Numerics = Numerics(),
    average: bool = False,
) -> SimResult:
    """Soft Potato behind R_u: fixed point of E_eff over Soft Potato runs (see module doc).

    With `average`, every run also evaluates i_F at the quadrature points of the output
    bins (the steps do not change); the reported current is the sampled total less the
    sampled i_F plus its interval average: the faradaic part averaged at E_eff, the
    charging part sampled (as on the surface).
    """
    if wave.technique == "CA":
        # A potential step has an unbounded current at t = 0 without R_u; not built.
        raise ValueError("uncompensated resistance is built for CV and LSV, not CA")
    r = float(spec.Ru_ohm)
    if t_eval is not None:
        # The nodes are merged and filtered, so a time Soft Potato would refuse (negative,
        # past the end, unsorted, repeated) must be refused here, not dropped silently.
        t_eval = _checked_t_eval(t_eval, technique)
    nodes = _ohmic_nodes(wave, technique, t_eval)
    E = np.asarray(technique.potential(nodes), float)
    events = [t for t in technique.event_times if 0 < t < technique.duration]
    t_out = nodes if t_eval is None else t_eval
    quad = _Quadrature.of(t_out, wave, events) if average else None
    ask = nodes if quad is None else np.union1d(nodes, quad.ask)
    at_nodes = np.searchsorted(ask, nodes)

    def faradaic(e_eff: np.ndarray, exact: bool = False):
        seg = CallableSegment(lambda tau: np.interp(tau, nodes, e_eff), technique.duration,
                              event_times=events)  # fmt: skip
        # Iterates use the fast Butler–Volmer, not NernstianEquilibrium: with the exact
        # Nernst (Dirichlet) condition the default reversible couple behind 500 Ω (8 mV
        # drop) left a run-to-run noise of ~3e-6 V in Φ, and the iteration stalled 30×
        # above its tolerance; with the fast BV the same case converges to 9e-8 V in 7
        # runs. The first run at E_eff = E is the ordinary R_u = 0 run (exact=True), so
        # the negligible-drop shortcut returns exactly what R_u = 0 gives.
        # The quadrature points ride along: solve_ivp's steps do not depend on t_eval.
        res = _solve(spec, electrode, CustomWaveform([seg]), ask, exact_nernst=exact,
                     numerics=numerics)  # fmt: skip
        return res, np.asarray(res.current, float)[at_nodes]

    def output(res, e_eff, current, i_f, **meta):
        keep = np.searchsorted(nodes, t_out)
        total = current[keep]
        if quad is not None:  # i_F averaged, the rest of the total sampled
            i_all = np.asarray(res.current, float)
            total = total - i_f[keep] + quad.average(i_all[np.searchsorted(ask, quad.ask)])
        out = _result(res, current=total, potential=E[keep], time=t_out,
                      potential_eff=e_eff, nodes=nodes)  # fmt: skip
        rows = np.searchsorted(ask, t_out)
        out.profiles = {k: v[rows] for k, v in out.profiles.items()}
        out.metadata.update(Ru_ohm=r, **meta)
        if average and quad is None:  # one output time: nothing to average over
            out.metadata["solution_current"] = SINGLE_TIME_NOTE
        return out

    n_max = max(t.n for t in spec.transfers)
    width = 1.0 / (n_max * F_RT_25C)  # RT/nF, V, at Soft Potato's 298.15 K
    v = wave.scan_rate_V_s
    if guess is None or np.shape(guess) != nodes.shape:
        res, i_f = faradaic(E, exact=True)
        drop = r * (float(np.max(np.abs(i_f))) + Cdl_F * v)
        if drop <= OHMIC_NEGLIGIBLE * width and r * Cdl_F * v <= OHMIC_NEGLIGIBLE * width:
            e_rc = _kirchhoff(nodes, E, np.zeros_like(E), r, Cdl_F)  # the RC circuit alone
            return output(res, E, i_f + (E - e_rc) / r, i_f, ohmic_drop=OHMIC_NEGLIGIBLE_NOTE,
                          ohmic_runs=1)  # fmt: skip
        x = _kirchhoff(nodes, E, i_f, r, Cdl_F)
        runs = 1
    else:
        x, runs = np.asarray(guess, float), 0
    xs, fs = [], []
    best = (math.inf, x)
    while True:
        res, i_f = faradaic(x)
        runs += 1
        f = _kirchhoff(nodes, E, i_f, r, Cdl_F) - x
        err = float(np.max(np.abs(f)))
        tol = max(OHMIC_TOL_ABS_V, OHMIC_TOL_REL * float(np.max(np.abs(E - x))))
        if err <= tol:
            x = x + f  # the last Kirchhoff solve: consistent with this run's i_F
            return output(res, x, (E - x) / r, i_f, ohmic_runs=runs, ohmic_residual_V=err)
        if runs >= OHMIC_MAX_RUNS:
            raise RuntimeError(
                f"ohmic-drop iteration did not converge: residual {err:.2g} V after {runs} "
                f"Soft Potato runs (tolerance {tol:.2g} V); R_u = {r:g} Ω may be beyond what "
                "this method handles for this system"
            )
        if err > 10 * best[0]:  # Anderson went astray: restart from the best iterate
            xs, fs, x = [], [], best[1]
            continue
        if err < best[0]:
            best = (err, x)
        xs, fs = (xs + [x])[-OHMIC_ANDERSON_DEPTH - 1 :], (fs + [f])[-OHMIC_ANDERSON_DEPTH - 1 :]
        x = _anderson(xs, fs, x, f)
