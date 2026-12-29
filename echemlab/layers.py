"""
layers.py — finite-rate surface layers as boundary blocks of the native core (echem-lab
2.0).

`SurfaceLayerBlock` wraps the rate law `surface._LayerLaw` (absolute fractions, exact
Jacobian; Langmuir or Frumkin couple with g ≤ 2, chains, E⁰′ dispersion as weighted site
copies, Butler–Volmer or Marcus–Hush–Chidsey, the 4-state surface square scheme) in the
frozen `solution.BoundaryBlock` interface, so `solution.simulate(..., boundary=block)` runs
every such layer with or without R_u and C_dl, on any programme (CV, staircase, CA).

What the wrapper adds to the law:
- the Jacobian is filled per transition on a fixed sparse pattern, O(transitions) entries
  instead of a dense O(sites²) adapter: for transition t, src → dst
  with rate R = k_ox·x_src − k_red·x_dst, ∂dz/∂z has the four entries (src|dst, src|dst),
  plus the Frumkin x-gradients of transition 0 and the square's constant protonation
  matrix;
- the state-rate partials (dz/dz, dz/dE_eff) and the current partials (di/dz, di/dE_eff)
  are written separately, so the core's reduced Jacobian at C_dl = 0, f_y + f_E·G_y with
  G_y = −(∂i_F/∂y)/(1/R_u + ∂i_F/∂E_eff), is exact;
- units: states are fractions (each site sums to 1), current A m⁻² = F·Γ·(law's current
  per FΓ), electrons(z) = Γ·Σ_sites w·Σ_j N_j·x_j (mol e⁻ m⁻² removed from the fully
  reduced site; anodic = +F·d/dt); no flux channel;
- `scales` reads the programme's t_scale (never a scan rate), the Marcus table reads the
  programme's potential range (every leg end and E_start) and clamps outside it (edge
  rates, zero slope, as rates.MarcusTable), so a Kirchhoff
  bracket that probes far potentials never raises;
- `breakpoints` returns `surface._step_pieces`' grading (STEPS_PER_WIDTH steps per
  peak_scale_V, graded near an attractive Frumkin centre), on the applied ramp;
- `rtol()` is OHMIC_LAYER_RTOL (1e-9) behind R_u (the block's own rtol on the core's vector
  rtol, the E_eff row keeping the core's).

For wide windows the block adds a rate cap (RATE_CAP_T, law.cap) and stiffness cuts in
`breakpoints` (JAC_REFRESH_LOG); and `DeviationLayerBlock` integrates the deviation from a
Boltzmann x_eq(e_r) without R_u (`make_block` picks it; `simulate` then averages from the
states).

The deviation block runs behind R_u as well (its reference following E_eff,
DEVIATION_TAU_RU) and a Frumkin layer's rows run at FRUMKIN_LAYER_RTOL.

surface.simulate routes layers here (surface.ROUTE_LAYERS_TO_CORE, on), with and without
R_u; held back on their old paths unless surface.ROUTE_HELD_LAYERS_TO_CORE
(surface._held_back): a repulsive Frumkin layer, a reversible couple behind R_u (BV at
REVERSIBLE_KS_S misses the 1e-5 of i_p accuracy gate behind R_u at 10 V/s, until the
reversible couple is an algebraic law), a layer behind R_u whose fastest k_s·t_scale is
below DEVIATION_MIN_KT (Frumkin included), and a layer behind R_u at C_dl = 0 with
feedback_K above DEVIATION_MAX_K_CDL0. The old integrators stay until the ones no longer
reached are deleted.

A reversible couple (ks = inf) is Butler–Volmer at mixed.REVERSIBLE_KS_S here, as in mixed
models, until it becomes an algebraic law; the closed-form reversible path of
surface.simulate stays the R_u = 0 reference. Refused here: finite films. A kinetic
one-couple Frumkin layer past g = 2 runs as the phase law (`SurfaceLayerBlock.phase`).

Inputs:  SurfaceModel (its Ru_ohm says whether the block runs behind R_u), electrode area
         (m², for the scales), the Waveform or Programme the block will run on.
Outputs: a solution.BoundaryBlock (SurfaceLayerBlock or DeviationLayerBlock), and
         `simulate`'s surface.SurfaceResult.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np

from . import solution, surface
from .elements import SeriesElement, SeriesResistance
from .mechanism import MechanismSpec
from .params import Electrode, Numerics, Waveform
from .programme import Programme, as_programme
from .surface import EXP_CAP, FARADAY, MOL_CM2_TO_MOL_M2, SurfaceModel

# A "reversible" surface couple is Butler–Volmer at this ks (mixed.REVERSIBLE_KS_S: the
# upper end of surface.SURFACE_BOUNDS, reversible at any usual scan rate).
REVERSIBLE_KS_S = 1e6
SQUARE_NAMES = ("Red", "Ox", "HRed", "HOx")
# Up to this many Butler–Volmer transitions the RHS and the Kirchhoff root's current run in
# plain floats (a chain or the square); a dispersion's site copies stay vectorised.
SMALL_TRANSITIONS = 8
# Jacobian refresh on a sweep: `breakpoints` also cuts a leg wherever a stiff
# transition's rate k_ox + k_red can have fallen by e^JAC_REFRESH_LOG since the last cut,
# so each piece's solve_ivp starts from a fresh Jacobian. Radau keeps its Jacobian while
# Newton converges in ≤ 2 iterations; a Jacobian from where the layer was 10¹² times
# stiffer shrinks every Newton increment below the rounding of the fraction near 1, the
# rate test reads that rounding and passes, and the error estimate, divided by the same
# matrix, passes too: k_s 1e-3 s⁻¹ swept from -2 V at 1 mV/s kept x_O at 1e-14 where it is
# 2.5e-4 (3.5e-3 of i_p). With the fall bounded by e³ ≈ 20 a stale Jacobian
# slows Newton (rate ≥ 0.95) until it fails and is refreshed.
JAC_REFRESH_LOG = 3.0
# Rate cap of the core's layer blocks: the common Butler–Volmer prefactor
# never exceeds RATE_CAP_T / t_scale (t_scale: RT/(F|v|max), or the shortest leg on holds),
# below surface.EXP_CAP's ks·e^60; the ratio k_ox/k_red stays exact, so the equilibrium
# does not move. Far past a fast couple's E⁰ the minor fraction lies far below its atol
# and Radau leaves it there at random, ~atol; the rate k times that, against the major
# fraction near 1, is rounded in the Newton solve to ~eps·k·atol·h, which must stay below
# the tolerance. At ks·e^60 (1e32 s⁻¹ at k_s 1e6) Newton never converged on a ±2 V CV
# (α 0.1) in deviation form. At 1e10/t_scale the kinetic lag the cap adds is ~1e-10 of
# the wave, and eps·k·h ≤ 1e-4 for a step up to 100 t_scale.
RATE_CAP_T = 1e10
# The rtol of a Frumkin layer's rows, on the core's vector rtol, with or without R_u.
# Frumkin's equilibrium is not of Boltzmann form, so it runs as the absolute block, whose
# error rtol·x weighs ~k_s·t_scale·rtol in the current: at the core's 1e-8 a layer at
# k_s 1e4–1e6 s⁻¹ and 10 mV/s was 1.3–2.1e-5 of i_p off (the accuracy gate at R_u 0 is
# 3e-6 of i_p); at the core's floor solution.RTOL_FLOOR (1e-10), 3.4e-8.
FRUMKIN_LAYER_RTOL = 1e-10


class _Range:
    """The potentials a run reaches, in the shape surface._marcus_eta_max reads."""

    def __init__(self, ends):
        self.ends = tuple(float(e) for e in ends)

    def cycle_path(self):
        """Every potential a leg starts or ends at, and the rest potential."""
        return self.ends


def _first_move_anodic(prog: Programme) -> bool:
    """True when the programme's first move away from E_start is anodic: the first leg
    with a slope, or the first potential jump, whichever comes first; True for a
    programme that never moves (the phase law then needs E_start outside the window
    or on the reduced side of its centre)."""
    e = prog.E_start
    for leg in prog.legs:
        if leg.E0 != e:
            return leg.E0 > e
        if leg.slope != 0:
            return leg.slope > 0
    return True


def _clamped(exps, eta_max: float):
    """Marcus exponents on |arg| ≤ eta_max, held at the edge beyond (zero slope)."""

    def clamped(arg):
        """(ln k_ox/k_s, ln k_red/k_s, slopes) with arg clipped to the table."""
        inside = np.abs(arg) <= eta_max
        a_ox, a_red, s_ox, s_red = exps(np.clip(arg, -eta_max, eta_max))
        return a_ox, a_red, np.where(inside, s_ox, 0.0), np.where(inside, s_red, 0.0)

    return clamped


class SurfaceLayerBlock(solution.BlockBase):
    """solution.BoundaryBlock of a finite-rate surface layer on surface._LayerLaw (module
    docstring); states are absolute fractions, site by site."""

    # the start's fractions at E_start, when not the law's equilibrium: LayerRebuild's
    # Frumkin equilibrium for a Frumkin key moved from 0; None: law.initial
    _start = None

    def __init__(self, model: SurfaceModel, area_m2: float, wave: Waveform | Programme):
        model.validate()
        if model.tau_film_s is not None:
            raise ValueError("a finite film is not a layer block")
        self._source = (model, area_m2, wave)  # as given, for `rebuild`
        # a one-couple Frumkin layer past surface.G_LIMIT is the phase law: the same rate
        # law (Laviron–Roullier eq. 3), started on the branch the first move of the
        # programme leaves from (`initial`), graded by the spinodal pieces of
        # surface._phase_step_pieces (`breakpoints`)
        self.phase = surface._on_phase_path(model)
        self.ohmic = model.Ru_ohm > 0
        if model.square is not None and model.reversible:
            # every equilibrium fast: one couple at E_r (Laviron 1980 eqs. 43-47), as
            # surface.simulate and _ohmic_layer do; infinite kH would put inf in K0
            apparent = replace(model.couples[0], E0=surface.square_apparent_E0(model))
            model = replace(model, couples=(apparent,), square=None)
        # reversible couples at REVERSIBLE_KS_S (a kinetic square has finite ks and kH)
        couples = tuple(replace(c, ks_s=REVERSIBLE_KS_S) if c.reversible else c
                        for c in model.couples)  # fmt: skip
        sq = model.square
        self.model = model = replace(model, couples=couples, square=sq)
        prog = as_programme(wave)
        self._anodic = _first_move_anodic(prog)
        span = _Range(prog.ends() + (prog.E_start,))
        law = surface._LayerLaw(model, span)
        self.eta_max = None  # Marcus table half-range (kT), clamped beyond
        if sq is None and any(c.marcus for c in couples):
            shifts, _ = surface._dispersion_nodes(model)
            eta = surface._marcus_eta_max(model, span, shifts) + surface.MARCUS_ETA_ROUND
            self.eta_max = eta
            for j, c in enumerate(couples):
                if c.marcus:
                    sl, exps = law.groups[j]
                    law.groups[j] = (sl, _clamped(exps, eta))
        legs = np.array(prog.legs, float)
        slopes = np.abs(legs[:, 3])
        f = FARADAY / (surface.GAS_CONSTANT * model.T_K)
        t_scale = (1.0 / (f * float(slopes.max())) if np.any(slopes > 0)
                   else float(np.min(legs[:, 1] - legs[:, 0])))  # fmt: skip
        self.t_scale = t_scale
        # the rate cap (RATE_CAP_T): never below ks itself, never above EXP_CAP; not on a
        # programme with a potential jump, whose transient decays at the full rate (a
        # step to +0.8 V at k_s 1e6 relaxes in 1e-12 s, at the cap in 1e-10 s)
        # per transition: the cap follows ks (strictly inside its clip), so above it the
        # rate does not (dparams)
        self._cap_moves = np.zeros(law.ks.size, bool)
        if not prog.jumps():
            raw = np.log(RATE_CAP_T / (t_scale * law.ks))
            law.cap = np.clip(raw, 0.0, EXP_CAP)
            self._cap_moves = (raw > 0.0) & (raw < EXP_CAP)
        self.law = law
        self.gamma = model.Gamma_mol_cm2 * MOL_CM2_TO_MOL_M2
        self.fg = FARADAY * self.gamma  # A m⁻² per unit fraction rate
        self.area = area_m2
        self.size = m = law.size
        if sq is not None:
            self.names = SQUARE_NAMES
        elif law.n_sites == 1:
            self.names = tuple(f"S{j}" for j in range(law.n_states))
        else:
            self.names = tuple(f"S{j}@{s}" for s in range(law.n_sites)
                               for j in range(law.n_states))  # fmt: skip
        self.e_w = self.gamma * np.kron(law.weights, law.N)  # electrons per unit fraction
        self.n_max = max(c.n for c in couples)
        src, dst = law.src, law.dst
        rows = [np.stack([src, src, dst, dst], 1).ravel()]
        cols = [np.stack([src, dst, src, dst], 1).ravel()]
        if law.inter is not None:  # Frumkin: transition 0's rate reads x_R, x_O (0, 1)
            rows.append(np.array([src[0], src[0], dst[0], dst[0]]))
            cols.append(np.array([0, 1, 0, 1]))
        self.k0_pos = None
        if law.K0 is not None:
            self.k0_pos = np.nonzero(law.K0)
            rows.append(self.k0_pos[0])
            cols.append(self.k0_pos[1])
        self.pattern = solution.BlockPattern.build(zz=(np.concatenate(rows),
                                                       np.concatenate(cols)))  # fmt: skip
        # the law's own ∂dz/∂z entries: _fill writes them first, so a subclass appends its
        # own (mixed.LawLayerBlock's exchanges) after them on the same zz
        self._n_zz = int(self.pattern.zz[0].size)
        self._m = m
        # per transition: the largest |d ln k/d(nf·E)| (BV: max(α, 1 - α); Marcus: ≤ 1), for
        # the stiffness cuts of `breakpoints` (JAC_REFRESH_LOG)
        if sq is not None:
            a_hi = [max(a, 1 - a) for a in (couples[0].alpha, sq.alpha)]
        else:
            a_hi = [1.0 if c.marcus else max(c.alpha, 1 - c.alpha)
                    for c in couples for _ in range(law.n_sites)]  # fmt: skip
        self._a_hi = np.array(a_hi, float)
        # a few Butler–Volmer transitions: rates in plain floats (_small_rates)
        self._small = None
        if law.src.size <= SMALL_TRANSITIONS and not any(c.marcus for c in couples):
            if sq is not None:
                alphas = [couples[0].alpha, sq.alpha]
            else:  # transitions grouped by couple, then site (_LayerLaw)
                alphas = [c.alpha for c in couples for _ in range(law.n_sites)]
            self._small = [(float(law.ks[k]), float(law.nf[k]), float(law.e0[k]), alphas[k],
                            float(law.cw[k]), int(law.src[k]), int(law.dst[k]),
                            float(law.cap[k])) for k in range(law.src.size)]  # fmt: skip

    # ------------------------------------------------------------- frozen interface
    def initial(self, E_start: float, c_bulk: np.ndarray) -> np.ndarray:
        """Equilibrium fractions at E_start (Nernst, Frumkin or the square's); the phase
        law's start (surface._phase_start: the reactant-rich branch of the programme's first
        move; ValueError on the product side inside the window). LayerRebuild swaps in a
        Frumkin equilibrium (`_start`)."""
        if self.phase:
            chi = surface._phase_start(self.model, float(E_start), self._anodic)
            return np.array([chi, 1.0 - chi])
        return (self._start or self.law.initial)(E_start)

    def atol(self) -> np.ndarray:
        """KINETIC_ATOL on every fraction; surface.PHASE_ATOL for the phase law."""
        if self.phase:
            return np.full(self.size, surface.PHASE_ATOL)
        return self.law.atol()

    def rtol(self) -> float | None:
        """surface.PHASE_RTOL for the phase law, FRUMKIN_LAYER_RTOL for a Frumkin layer,
        else OHMIC_LAYER_RTOL behind R_u, else the core's."""
        if self.phase:  # the phase law's tolerance on χ (the 1e-5 of i_p gate is measured at it)
            return surface.PHASE_RTOL
        if self.model.has_interactions:
            return FRUMKIN_LAYER_RTOL
        return surface.OHMIC_LAYER_RTOL if self.ohmic else None

    def scales(self, area_m2: float, t_scale: float, D_min: float | None) -> tuple[float, float]:
        """No dissolved scale; the layer's peak per electron, n_max·F·A·Γ·n_max/t_scale
        (≥ the reversible n²F²AvΓ/4RT on a sweep, t_scale = RT/(F|v|))."""
        rate = self.n_max / t_scale
        return 0.0, self.n_max * FARADAY * area_m2 * self.gamma * rate

    def electrons(self, z: np.ndarray):
        """Γ·Σ w·N_j·x_j (mol e⁻ m⁻²) for z (m,) or (m, n)."""
        return self.e_w @ np.asarray(z)

    def breakpoints(self, t0, t1, E0, slope) -> tuple[np.ndarray, np.ndarray]:
        """surface._step_pieces on the applied leg, plus the stiffness cuts
        (_stiffness_cuts, JAC_REFRESH_LOG): interior times and one max_step per piece; a
        hold is not split and has no step limit."""
        if slope == 0 or not t1 > t0:
            return np.zeros(0), np.array([np.inf])
        if self.phase:  # the spinodal grading (or the cusp's, near g = 2)
            pieces = surface._phase_step_pieces(self.model, t0, t1, E0, slope)
        else:
            pieces = surface._step_pieces(self.model, t0, t1, E0, slope)
        cuts = np.array([p[0] for p in pieces[1:]])
        steps = np.array([p[2] for p in pieces])
        extra = self._stiffness_cuts(t0, t1, E0, slope, cuts, steps)
        if extra.size == 0:
            return cuts, steps
        edges = np.concatenate([[t0], cuts, [t1]])
        merged = np.union1d(cuts, extra)
        # each merged piece keeps the step limit of the base piece holding its midpoint
        mids = 0.5 * (np.concatenate([[t0], merged]) + np.concatenate([merged, [t1]]))
        return merged, steps[np.searchsorted(edges, mids, side="right") - 1]

    def _stiffness_cuts(self, t0, t1, E0, slope, cuts, steps) -> np.ndarray:
        """Times inside the leg, on a grid of the applied E spaced JAC_REFRESH_LOG over the
        steepest |d ln k/dE| (across one spacing no rate changes by more than
        e^JAC_REFRESH_LOG), where some transition is stiff (rate × the piece's step limit >
        1) and its rate k_ox + k_red falls along the sweep on either side of the point.
        The rates are the law's own (law._factors: BV or Marcus, the cap; Frumkin's at
        x = ½), not a bound."""
        law = self.law
        e1 = E0 + slope * (t1 - t0)
        lo, hi = min(E0, e1), max(E0, e1)
        dE = JAC_REFRESH_LOG / float(np.max(self._a_hi * law.nf))
        grid = np.arange(math.floor(lo / dE) + 1, math.ceil(hi / dE)) * dE
        grid = grid[(grid > lo) & (grid < hi)]
        if grid.size == 0:
            return grid
        t_g = t0 + (grid - E0) / slope
        edges = np.concatenate([[t0], cuts, [t1]])
        h = steps[np.clip(np.searchsorted(edges, t_g, side="right") - 1, 0, steps.size - 1)]
        h = np.where(np.isfinite(h), h, t1 - t0)
        step = math.copysign(dE, slope)  # one grid spacing along the sweep
        pts = np.concatenate([grid - step, grid, grid + step])
        ox, red = law._factors(pts, np.full((law.size, pts.size), 0.5))[:2]
        rate = (ox + red).reshape(-1, 3, grid.size)  # (transitions, before/at/after, grid)
        before, at, after = rate[:, 0], rate[:, 1], rate[:, 2]
        falling = (before > at * (1 + 1e-12)) | (after < at * (1 - 1e-12))
        stiff = at * h[None, :] > 1.0
        keep = np.any(falling & stiff, axis=0)
        out = t_g[keep]
        # never a sliver: a cut within 1e-6 of the leg from its ends or a base cut is dropped
        gap = 1e-6 * (t1 - t0)
        near = np.concatenate([[t0], cuts, [t1]])
        far = np.min(np.abs(out[:, None] - near[None, :]), axis=1) > gap
        return out[far]

    def content(self, z: np.ndarray) -> dict:
        """Each fraction by name, and Γ·x summed over sites per state ("Gamma.S<j>")."""
        z = np.asarray(z)
        out = {name: z[j] for j, name in enumerate(self.names[: self.law.size])}
        law = self.law
        x = z.reshape((law.n_sites, law.n_states) + z.shape[1:])
        w = law.weights.reshape((-1,) + (1,) * (x.ndim - 1))
        tot = self.gamma * (w * x).sum(axis=0)
        for j in range(law.n_states):
            label = self.names[j] if law.n_sites == 1 else f"S{j}"
            out[f"Gamma.{label}"] = tot[j]
        return out

    def _small_rates(self, E: float, z: np.ndarray):
        """Per transition (src, dst, n·w, R, dR/dE) of a small Butler–Volmer law in floats,
        as _LayerLaw._factors (capped prefactor, Frumkin exponents on x_R, x_O): NumPy's
        per-call overhead on 2-8 entries dominated the Kirchhoff root (3× slower than the old
        behind-R_u integrator on the square fixture behind 50 Ω, C_dl 0)."""
        out = []
        inter = self.law.inter
        for k, (ks, nf, e0, a, cw, i, j, cap) in enumerate(self._small):
            arg = nf * (E - e0)
            a_ox, a_red = (1 - a) * arg, -a * arg
            if inter is not None:  # one couple, one site (validate)
                a_ox += inter[0][0] * z[0] + inter[0][1] * z[1]
                a_red += inter[1][0] * z[0] + inter[1][1] * z[1]
            top = max(a_ox, a_red)
            pref = ks * math.exp(min(top, cap))
            ox, red = pref * math.exp(a_ox - top), pref * math.exp(a_red - top)
            # above the cap the common prefactor stops following the larger exponent
            s_top = ((1 - a) if a_ox >= a_red else -a) if top > cap else 0.0
            d_ox, d_red = ox * nf * (1 - a - s_top), red * nf * (-a - s_top)
            out.append((i, j, cw, ox * z[i] - red * z[j], d_ox * z[i] - d_red * z[j]))
        return out

    def current(self, t, E, c0, z) -> tuple[float, float]:
        """(i A m⁻², ∂i/∂E_eff), no state derivatives: the Kirchhoff root's call."""
        law = self.law
        if self._small is not None:
            cur = dcur = 0.0
            for _, _, cw, R, dR in self._small_rates(float(E), z):
                cur += cw * R
                dcur += cw * dR
            return self.fg * cur, self.fg * dcur
        ox, red, d_ox, d_red, _, _ = law._factors(E, z.reshape(self._m, 1))
        xs, xd = z[law.src], z[law.dst]
        R = ox[:, 0] * xs - red[:, 0] * xd
        dR = d_ox[:, 0] * xs - d_red[:, 0] * xd
        return self.fg * float(law.cw @ R), self.fg * float(law.cw @ dR)

    def evaluate(self, t, E, c0, z, out, jac: bool) -> None:
        """Rates (fractions s⁻¹), current (A m⁻²) and with jac the per-transition fill of
        ∂dz/∂z and the separate partials dz_dE, dcur_dz, dcur_dE (module docstring)."""
        self._fill(E, z, out, jac)

    def _fill(self, E, z, out, jac: bool) -> None:
        """The law's part of `evaluate`: out.dz and out.current, and with jac
        out.zz[:_n_zz] (the law's entries, first in the pattern), out.dz_dE, out.dcur_dz
        and out.dcur_dE. Nothing else of `out` is touched, so a subclass adds its own rows
        and channels after this call (mixed.LawLayerBlock)."""
        law, m, fg = self.law, self._m, self.fg
        if not jac:
            if self._small is None:
                dz, cur = law.rates(E, z)
            else:
                dz = law.K0 @ z if law.K0 is not None else np.zeros(m)
                cur = 0.0
                for i, j, cw, R, _ in self._small_rates(float(E), z):
                    dz[i] -= R
                    dz[j] += R
                    cur += cw * R
            out.dz[:] = dz
            out.current = fg * cur
            return
        src, dst = law.src, law.dst
        ox, red, d_ox, d_red, g_ox, g_red = law._factors(E, z.reshape(m, 1))
        ox, red, d_ox, d_red = ox[:, 0], red[:, 0], d_ox[:, 0], d_red[:, 0]
        xs, xd = z[src], z[dst]
        R = ox * xs - red * xd
        dR_dE = d_ox * xs - d_red * xd
        dz = np.bincount(dst, R, m) - np.bincount(src, R, m)
        dz_dE = np.bincount(dst, dR_dE, m) - np.bincount(src, dR_dE, m)
        cw = law.cw
        dcur_dz = np.bincount(src, cw * ox, m) - np.bincount(dst, cw * red, m)
        # (src, src) (src, dst) (dst, src) (dst, dst): R leaves src and enters dst
        vals = [np.stack([-ox, red, ox, -red], 1).ravel()]
        if g_ox is not None:  # ∂R_0/∂(x_R, x_O) through the interaction exponents
            g = ox[0] * xs[0] * g_ox[:, 0] - red[0] * xd[0] * g_red[:, 0]
            vals.append(np.concatenate([-g, g]))
            dcur_dz[:2] += cw[0] * g
        if law.K0 is not None:
            dz = dz + law.K0 @ z
            vals.append(law.K0[self.k0_pos])
        out.dz[:] = dz
        out.current = fg * float(cw @ R)
        out.zz[: self._n_zz] = np.concatenate(vals)
        out.dz_dE[:] = dz_dE
        out.dcur_dz[:] = fg * dcur_dz
        out.dcur_dE = fg * float(cw @ dR_dE)

    # ------------------------------------------------------------------- sensitivities
    def dparams(self, t, E, c0, z, out) -> bool:
        """∂dz/∂p and ∂i/∂p for the layer's fit keys (surface.SurfaceModel.param_keys,
        found by name): `ET<j>.E0` (V; every site copy of couple j: ∂/∂E⁰ = −∂/∂E on its
        transitions, the cap and the Marcus clamp included), `ET<j>.ks` (s⁻¹; 0 above a
        rate cap that follows ks), `ET<j>.alpha` (Butler–Volmer: −arg on both exponents,
        0 above the cap), `S.Gamma` (mol cm⁻²: the current is F·Γ per unit fraction rate)
        and Frumkin's `S.beta`, `S.gamma`, `S.lambda`, `S.mu` (their −2·x terms in the
        exponents of transition 0). The square, a dispersion's σ, Marcus λ and the
        subclasses (the deviation form, mixed models' laws: other states or other keys)
        own none: False there, the core then differences those keys.
        DeviationLayerBlock answers the same keys through `_law_dparams`."""
        if type(self) is not SurfaceLayerBlock or self.law.K0 is not None:
            return False
        return bool(self._law_dparams(E, z, out))

    def _law_dparams(self, E, z, out) -> list:
        """`dparams` of the rate law at the absolute fractions z (m,): writes out.dz[q]
        (m,) and out.current[q] of every key it owns and returns their rows q (empty: none).
        No class check: the deviation form calls it at x = u + x_eq(e_r)."""
        if self.law.K0 is not None:
            return []
        law = self.law
        model = self._source[0]
        where = {key: q for q, key in enumerate(out.keys)}
        want = {}
        for j, c in enumerate(model.couples, 1):
            sl = law.groups[j - 1][0]
            for attr in ("E0", "ks", "alpha"):
                q = where.get(f"ET{j}.{attr}")
                if q is None or (attr != "E0" and c.reversible):
                    continue  # a reversible couple runs at REVERSIBLE_KS_S: no ks, no α
                if attr == "alpha" and c.marcus:
                    continue
                want[q] = (attr, sl)
        if (q := where.get("S.Gamma")) is not None:
            want[q] = ("Gamma", None)
        # Frumkin's coefficients act on one Butler–Volmer couple on one site, also from 0
        # (no interaction yet: law.inter is None, the exponents' x-terms then start at 0)
        frumkin = law.inter is not None or (
            len(model.couples) == 1 and law.n_sites == 1 and not model.couples[0].marcus
            and not model.couples[0].reversible)  # fmt: skip
        if frumkin:
            for attr in ("beta", "gamma", "lambda", "mu"):
                if (q := where.get(f"S.{attr}")) is not None:
                    want[q] = (attr, None)
        if not want:
            return []
        m = self._m
        z = np.asarray(z, float)
        ox, red, d_ox, d_red, xs, xd, R, arg, over, pick_ox = self._rate_terms(E, z)
        n_t = R.size
        for q, (attr, sl) in want.items():
            dR = np.zeros(n_t)
            if attr == "E0":
                dR[sl] = -(d_ox[sl] * xs[sl] - d_red[sl] * xd[sl])
            elif attr == "ks":
                held = over[sl] & self._cap_moves[sl]
                dR[sl] = np.where(held, 0.0, R[sl] / law.ks[sl])
            elif attr == "alpha":  # both exponents move by −arg: their ratio stays
                dR[sl] = np.where(over[sl], 0.0, -arg[sl] * R[sl])
            elif attr == "Gamma":  # fractions do not move; only the current scales
                out.dz[q] = 0.0
                out.current[q] = self.fg * float(law.cw @ R) / model.Gamma_mol_cm2
                continue
            else:  # Frumkin: ∂a_ox/∂(λ, μ) = −2(x_R, x_O), ∂a_red/∂(γ, β) likewise
                k = ("lambda", "mu", "gamma", "beta").index(attr)
                g_ox = -2.0 * z[k] if k < 2 else 0.0
                g_red = -2.0 * z[k - 2] if k >= 2 else 0.0
                top = g_ox if pick_ox[0] else g_red
                held = over[0]
                dR[0] = (ox[0] * xs[0] * (g_ox - held * top)
                         - red[0] * xd[0] * (g_red - held * top))  # fmt: skip
            out.dz[q] = np.bincount(law.dst, dR, m) - np.bincount(law.src, dR, m)
            out.current[q] = self.fg * float(law.cw @ dR)
        return list(want)

    def _rate_terms(self, E, z: np.ndarray):
        """Per transition at (E, z): (k_ox, k_red, their E-derivatives, x_src, x_dst, the net
        rate R, arg = n·f·(E − E⁰), over: the common prefactor held at the cap, pick_ox:
        the oxidation exponent the larger), as _law_dparams and mixed.LawLayerBlock's
        dparams read them."""
        law = self.law
        ox, red, d_ox, d_red, _, _ = law._factors(E, z.reshape(self._m, 1))
        ox, red, d_ox, d_red = ox[:, 0], red[:, 0], d_ox[:, 0], d_red[:, 0]
        xs, xd = z[law.src], z[law.dst]
        R = ox * xs - red * xd
        arg = law.nf * (E - law.e0)
        a_ox, a_red = np.empty_like(arg), np.empty_like(arg)
        for sl, exps in law.groups:
            a_ox[sl], a_red[sl] = exps(arg[sl])[:2]
        if law.inter is not None:
            a_ox = a_ox + law.inter[0] @ z[:2]
            a_red = a_red + law.inter[1] @ z[:2]
        over = np.maximum(a_ox, a_red) > law.cap  # the common prefactor held at the cap
        return ox, red, d_ox, d_red, xs, xd, R, arg, over, a_ox >= a_red

    def rebuild(self) -> LayerRebuild:
        """solution.simulate's `sens_block` for this block: the same class from the
        model with one key moved, for ∂z₀/∂p and the electrons' own dependence on p; a
        Frumkin key moved from 0 keeps the pattern (LayerRebuild)."""
        return LayerRebuild(type(self), *self._source)


class BlockRebuild:
    """A layer block rebuilt with one fit key moved: solution.simulate's `sens_block`.
    `value(key)` reads the key from the model; calling it with (key, value)
    builds the block class on the model with that value."""

    def __init__(self, cls, model: SurfaceModel, area_m2: float, wave: Waveform | Programme):
        self.cls, self.model, self.area_m2, self.wave = cls, model, area_m2, wave

    def value(self, key: str) -> float:
        """The key's value in the model (lab units)."""
        return float(self.model.get(key))

    def __call__(self, key: str, value: float):
        """The block on the model with `key` at `value`."""
        return self.cls(self.model.with_value(key, value), self.area_m2, self.wave)


class LayerRebuild(BlockRebuild):
    """BlockRebuild of a surface layer, also of the deviation form. A Frumkin
    coefficient moved from 0 on a Langmuir layer would give a block with the interaction's
    Jacobian entries (another pattern: the core drops such a key), so the block is rebuilt
    on the Langmuir model (the same pattern and rate law; dparams carries the key's
    explicit terms) and starts from the Frumkin equilibrium at the moved value (the
    interacting block's law.initial): ∂z₀/∂p is then the true start's, and electrons(z),
    which no Frumkin coefficient enters, does not move with the key. A layer that already
    interacts keeps its pattern when a key moves: rebuilt as BlockRebuild."""

    def __call__(self, key: str, value: float):
        """The block on the model with `key` at `value` (class docstring)."""
        moved = self.model.with_value(key, value)
        if self.model.has_interactions or not moved.has_interactions:
            return self.cls(moved, self.area_m2, self.wave)
        plain = replace(moved, beta=0.0, gamma=0.0, lam=0.0, mu=0.0)
        block = self.cls(plain, self.area_m2, self.wave)
        block._start = SurfaceLayerBlock(moved, self.area_m2, self.wave).law.initial
        return block


# Without R_u a layer whose equilibrium is of Boltzmann form runs in deviation form
# (DeviationLayerBlock); False keeps the absolute block everywhere.
DEVIATION_AT_RU0 = True
# ... and behind R_u too, its reference potential following E_eff; where it is
# not taken behind R_u (DEVIATION_MAX_K_CDL0) the absolute block runs; False keeps the
# absolute block behind R_u everywhere.
DEVIATION_BEHIND_RU = True
# Behind R_u the deviation form runs at any ohmic feedback when C_dl > 0, and at C_dl = 0
# only while K = Λ·k_s,max·t_scale ≤ this (feedback_K). Λ = f·R_u·i_rev
# (ohmic_feedback) is the reversible peak's ohmic drop over RT/F; K = R_u·k_s·C_ads
# (C_ads = F²AΓ/4RT) is the kinetic rate times the ohmic time. A map (Langmuir,
# Γ 1e-9 mol cm⁻², A 1e-6 m², CV −0.3…0.4 V, 561 points, vs the old path at rtol 1e-10):
# with C_dl > 0 (1e-15 to 1e-9 F) the deviation form is within 6e-8 of i_p and takes
# 2–5.3 k RHS calls at every Λ (1e-4–0.1) and K (to 2.6e5) measured, while the absolute
# block misses the 1e-5 of i_p accuracy gate at Λ ≤ 1e-4 (up to 1.7e-5): no switch-over
# exists. With C_dl = 0, E_eff is eliminated through Kirchhoff and the evaluation noise
# of the u rows is amplified ~(1+K) into a Newton-increment floor: the deviation form
# stays accurate (≤ 3.5e-8) but takes ≤ 18 k RHS calls up to K ≈ 300, 46 k at K 514, and
# blows up from K ≈ 770 (69 % of the collocation solves fail, the step collapses); the
# absolute block blows up too, later (179 k at K 5.1e3, unbounded at K 2.6e4). So at
# C_dl = 0 above this K the layer is held on its old path (surface._held_back), whose
# run takes ~1.3 s there; the absolute block is reached above it only when that hold is
# forced off (surface.ROUTE_HELD_LAYERS_TO_CORE).
DEVIATION_MAX_K_CDL0 = 300.0
# ... when its fastest transition has ks·t_scale ≥ this. Below, the lag u is as large as x
# and the deviation form gains nothing: for a Marcus layer at ks 10 s⁻¹ and 10 V/s
# (ks·t_scale 0.026) its sampled current was 1.2e-6 of i_p off where the absolute block's
# was 2.9e-7.
# Behind R_u a layer below this is held on its old path (surface._held_back): the
# absolute block there ran the coupled surface fit from defaults (a kinetic layer behind
# 400 Ω) ~13 % slower than _ohmic_layer at the same accuracy.
DEVIATION_MIN_KT = 1.0


def make_block(model: SurfaceModel, area_m2: float, wave: Waveform | Programme, Cdl_F: float,
               constraints: bool = True):  # fmt: skip
    """The block layers.simulate runs: ReversibleLayerBlock for a layer whose every step
    is reversible (REVERSIBLE_AS_CONSTRAINTS); DeviationLayerBlock where it
    applies (without R_u DEVIATION_AT_RU0; behind R_u DEVIATION_BEHIND_RU as well, at any
    feedback when Cdl_F > 0 and where feedback_K ≤ DEVIATION_MAX_K_CDL0 when Cdl_F = 0;
    DEVIATION_MIN_KT; Frumkin and a non-Boltzmann equilibrium keep the absolute form),
    else SurfaceLayerBlock. `constraints` False: never ReversibleLayerBlock
    (constraints_apply: an E_eff-reading law at C = 0).

    The deviation form is chosen only where the programme sweeps: on a programme of holds
    (a staircase, a CA, chronocoulometry or a pulse technique: no leg with dE/dt ≠ 0) the
    absolute block runs, as surface.simulate builds it there; a programme with any
    sweeping leg keeps the rule above. A reversible layer keeps ReversibleLayerBlock."""
    if constraints and REVERSIBLE_AS_CONSTRAINTS and model.reversible and model.tau_film_s is None:
        return ReversibleLayerBlock(model, area_m2, wave)  # Nernst constraints
    block = SurfaceLayerBlock(model, area_m2, wave)
    if _all_holds(wave):
        # on holds the absolute block is affine and runs on exact holds; the deviation block
        # (e_r relaxing after every jump) never does and took 3.6-54x longer for no accuracy
        # gained (measured: 7.16 s vs 0.53 s at k_s 5 s⁻¹ on a 5 mV staircase, the two currents
        # within 7e-12 of the peak)
        return block
    fast = float(block.law.ks.max()) * block.t_scale >= DEVIATION_MIN_KT
    on = DEVIATION_AT_RU0 and (
        model.Ru_ohm == 0
        or (DEVIATION_BEHIND_RU and (Cdl_F > 0 or feedback_K(block) <= DEVIATION_MAX_K_CDL0))
    )
    if on and fast and DeviationLayerBlock.eligible(model):
        try:
            return DeviationLayerBlock(model, area_m2, wave)
        except ValueError:
            pass  # not of Boltzmann form: the absolute block
    return block


def _all_holds(wave: Waveform | Programme) -> bool:
    """True when every leg of `wave`'s programme is a hold (dE/dt = 0): a step or pulse
    programme, where make_block takes the absolute block; a ramp has no hold."""
    return all(leg.slope == 0.0 for leg in as_programme(wave).legs)


def ohmic_feedback(block: SurfaceLayerBlock) -> float:
    """Λ = f·R_u·i_rev of a block: the reversible peak's ohmic drop over RT/F,
    i_rev = scales()'s current / 4 = n_max²·F·A·Γ/(4·t_scale) (Γ in mol m⁻²; on a sweep
    t_scale = RT/(F|v|), so i_rev = n²F²AΓ|v|/4RT)."""
    f = FARADAY / (surface.GAS_CONSTANT * block.model.T_K)
    i_rev = block.scales(block.area, block.t_scale, None)[1] / 4.0
    return f * block.model.Ru_ohm * i_rev


def feedback_K(block: SurfaceLayerBlock) -> float:
    """K = Λ·k_s,max·t_scale (DEVIATION_MAX_K_CDL0): the fastest rate times the ohmic time
    R_u·C_ads; a reversible couple counts at REVERSIBLE_KS_S."""
    return ohmic_feedback(block) * float(block.law.ks.max()) * block.t_scale


def simulate(
    model: SurfaceModel,
    area_m2: float,
    wave: Waveform,
    t_eval: np.ndarray | None = None,
    Cdl_F: float = 0.0,
    numerics: Numerics | None = None,
    average: bool = True,
    series: SeriesElement | None = None,
    *,
    resistance: SeriesResistance | None = None,
    R_p_ohm: float = math.inf,
) -> surface.SurfaceResult:
    """One CV/LSV of a finite-rate layer through the core (n_s = 0, R_u = model.Ru_ohm), in
    surface.simulate's convention: the faradaic current averaged over each output
    interval (Δq_F/Δt on surface._interval_average's bins, mixed._averaged), the charging
    part sampled (C_dl·dE/dt, or C_dl·dE_eff/dt behind R_u). `average=False`: sampled.

    surface.simulate's dispatch for the routed layers (surface._on_core).
    The block is `make_block`'s: in deviation form for a fast Boltzmann layer
    (its average then from the states, _averaged_from_states). The layer's rows run at
    the block's own rtol (OHMIC_LAYER_RTOL behind R_u) and the E_eff row at the core's, on
    the vendored Radau's vector rtol; the step limits of `breakpoints` hold on
    every sweep leg.

    `series` (elements.SeriesElement: a CPE's ladder in absolute units, A/V and F)
    sits on the Kirchhoff row behind R_u in C_dl's place (then Cdl_F must be 0); its
    capacitance (a CPE's C_∞) chooses the block's form as C_dl does. Its current is
    sampled, like C_dl·dE_eff/dt.

    `resistance` and `R_p_ohm`: solution.simulate's, an R_u law in place of
    model.Ru_ohm and a parallel resistance (its current sampled). With a law, model.Ru_ohm
    is its bound R_max (surface.simulate sets it): the block's form and rtol are those
    behind R_u, and the core reads the law, not model.Ru_ohm.
    """
    return _simulate_parts(model, area_m2, wave, t_eval, Cdl_F, numerics, average, series,
                           resistance=resistance, R_p_ohm=R_p_ohm)[0]  # fmt: skip


def _simulate_parts(
    model: SurfaceModel,
    area_m2: float,
    wave: Waveform,
    t_eval: np.ndarray | None = None,
    Cdl_F: float = 0.0,
    numerics: Numerics | None = None,
    average: bool = True,
    series: SeriesElement | None = None,
    *,
    resistance: SeriesResistance | None = None,
    R_p_ohm: float = math.inf,
    sens_keys: tuple[str, ...] | None = None,
) -> tuple[surface.SurfaceResult, np.ndarray]:
    """(simulate's result, its faradaic part alone, A): the layer's current without the
    charging C_dl·dE_eff/dt behind R_u, averaged as the result's (sampled with
    `average=False`). surface._phase_spike_note judges the faradaic part (a large
    charging background hid a narrow spike). `series`, `resistance` and
    `R_p_ohm` as `simulate`'s: the faradaic part excludes their currents.

    `sens_keys`: the result's `sens` is ∂(its current)/∂key (sens_kwargs: the
    block's rebuild as sens_block), averaged as the current is (_averaged_sens, or from
    the states' sensitivities in deviation form)."""
    # the row's capacitance picks the form: C_dl, or a series element's (a CPE's C_∞)
    c_row = Cdl_F if series is None else series.capacitance()
    # a law reading E_eff at C = 0 keeps a reversible layer on Butler–Volmer
    # (constraints_apply; surface._cell_route; R_p does not)
    block = make_block(model, area_m2, wave, c_row,
                       constraints=constraints_apply(R_p_ohm, resistance, c_row))  # fmt: skip
    if numerics is None:
        numerics = Numerics()
    # an R_u law replaces the spec's R_u (model.Ru_ohm is then its bound, for the block)
    ru = 0.0 if resistance is not None else float(model.Ru_ohm)
    spec = MechanismSpec("surface layer", (), (), Ru_ohm=ru, T_K=float(model.T_K))
    el = Electrode(area_mm2=area_m2 * 1e6)
    cell = {"resistance": resistance, "R_p_ohm": R_p_ohm, **sens_kwargs(block, sens_keys)}
    deviation = isinstance(block, DeviationLayerBlock)
    if average and deviation:
        return _averaged_from_states(block, spec, el, wave, t_eval, Cdl_F, numerics, model,
                                     series, cell)  # fmt: skip
    sim = solution.simulate(spec, el, wave, t_eval=t_eval, Cdl_F=Cdl_F, numerics=numerics,
                            boundary=block, charge=average, series=series, **cell)  # fmt: skip
    current, faradaic = sim.current, sim.current_boundary
    sens = None
    if sim.sens is not None:
        d = _averaged_sens(sim, wave) if average else sim.sens.current
        sens = sim.sens.routed(d, sim.metadata.get("integrator"))
    meta = {**sim.metadata, **surface.cell_describe(model, resistance, R_p_ohm),
            "path": "core (layer block)"}  # fmt: skip
    if deviation:
        meta["layer_form"] = DEVIATION_NOTE
    elif isinstance(block, ReversibleLayerBlock):
        meta["layer_form"] = REVERSIBLE_NOTE
    if average:
        from . import mixed  # lazily: mixed.LawLayerBlock subclasses SurfaceLayerBlock

        current, faradaic, note = mixed._averaged(sim, wave)
        if note:
            meta["surface_current"] = note
    res = surface.SurfaceResult(time=sim.time, potential=sim.potential, current=current,
                                metadata=meta, sens=sens)  # fmt: skip
    return res, faradaic


def sens_kwargs(block, sens_keys) -> dict:
    """solution.simulate's sensitivity keywords for a run of `block`: the keys,
    and the block's rebuild (its sens_block) where its dparams can own one (the absolute
    and deviation layer blocks themselves, the film blocks of films and transport_films,
    and a mixed model's LawLayerBlock, FilmBlock and DevFilmBlock; their subclasses and
    other blocks own none)."""
    from . import films  # lazily: films imports this module

    keys = block_sens_keys(sens_keys)
    if not keys:
        return {}
    kw = {"sens_keys": keys}
    from . import mixed  # lazily: mixed imports this module

    owns = (type(block) in (SurfaceLayerBlock, DeviationLayerBlock, mixed.LawLayerBlock,
                            mixed.FilmBlock, mixed.DevFilmBlock)
            or films._owns_keys(block))  # fmt: skip
    if owns:
        kw["sens_block"] = block.rebuild()
    return kw


def block_sens_keys(sens_keys) -> tuple[str, ...]:
    """The keys a run of a caller's block is asked for: all but the electrode's
    area, which the block also holds (its scales, forms and an average from its states
    scale with it) while the core's own derivative sees only its electrode (the
    deviation layer's and film's area column read 0)."""
    return tuple(k for k in (sens_keys or ()) if k != "E.area_mm2")


def _averaged_sens(sim, wave) -> np.ndarray:
    """∂(mixed._averaged's total)/∂key (n_t, p): the sampled part's columns less the
    faradaic ones, plus Δ(∂q_F)/Δt over the same bins (one output time: sampled)."""
    sens = sim.sens
    if not sens.keys or sens.charge_at is None:
        return sens.current
    edges = surface._interval_edges(sim.time, wave)
    if edges is None:
        return sens.current
    _, back, lo, hi = edges
    # the first bin from q(0⁻), as mixed._averaged's own (ChargeReader.__call__)
    q = sens.charge_at.charges(np.concatenate([lo, hi]), start=True)[0]
    dq = (q[lo.size :] - q[: lo.size]) / (hi - lo)[:, None]
    return sens.current - sens.faradaic + dq[back.ravel()]


DEVIATION_NOTE = "deviation from x_eq(E_ref) (DeviationLayerBlock)"


def _averaged_from_states(block, spec, el, wave, t_eval, Cdl_F, numerics, model, series=None,
                          cell=None):  # fmt: skip
    """layers._simulate_parts for a DeviationLayerBlock with `average`: the faradaic current is
    Δz/Δt over surface._interval_average's bins with z from the states at the bin edges
    (the core is asked for those times too), as surface._kinetic_layer did, not Δq_B/Δt
    from the core's charge rows: q_B integrates the rate law, whose stage values carry
    k·(Newton residual on u), 1e-4 of i_p at k_s 1e4–1e6 s⁻¹ where the states are within
    1e-9. The charging part stays sampled (C_dl·dE/dt, and a `series` element's current;
    R_p's). `cell`: solution.simulate's `resistance` and `R_p_ohm`."""
    prog = as_programme(wave)
    segs = [tuple(leg) for leg in prog.legs]
    t = solution._output_times(prog, segs, t_eval)
    edges = surface._interval_edges(t, wave)
    t_all = t if edges is None else np.unique(np.concatenate([t, edges[2], edges[3]]))
    sim = solution.simulate(spec, el, wave, t_eval=t_all, Cdl_F=Cdl_F, numerics=numerics,
                            boundary=block, series=series, **(cell or {}))  # fmt: skip
    pick = np.searchsorted(t_all, t)
    cell = cell or {}
    meta = {**sim.metadata, **surface.cell_describe(model, cell.get("resistance"),
                                                    cell.get("R_p_ohm", math.inf)),
            "path": "core (layer block)", "layer_form": DEVIATION_NOTE}  # fmt: skip
    current, faradaic = sim.current[pick], sim.current_boundary[pick]
    sens = sim.sens
    d = None if sens is None else sens.current[pick]
    if edges is None:
        meta["surface_current"] = surface.SINGLE_TIME_NOTE
    else:
        law, states = block.law, sim.boundary_states  # (n_all, m + 1)
        x = states[:, :-1].T + block._x_eq(states[:, -1])[0]  # (m, n_all)

        def z_at(tq):
            """The law's charge forms (per FΓ) at the bin edges, from the states."""
            k = np.searchsorted(t_all, tq)
            return law.charge(x[:, k])

        i_f = block.fg * block.area * surface._interval_average(t, z_at, wave)
        current, faradaic = current - faradaic + i_f, i_f
        if sens is not None and sens.keys:
            d = d - sens.boundary[pick] + _deviation_average_sens(block, sim, t, t_all, wave,
                                                                  i_f)  # fmt: skip
    if sens is not None:
        sens = sens.routed(d, sim.metadata.get("integrator"))
    res = surface.SurfaceResult(time=t, potential=sim.potential[pick], current=current,
                                metadata=meta, sens=sens)  # fmt: skip
    return res, faradaic


def _deviation_average_sens(block, sim, t, t_all, wave, i_f) -> np.ndarray:
    """∂i_f/∂key (n_t, p) of _averaged_from_states' Δz/Δt average: z = charge(x)
    is linear in x = u + x_eq(e_r; E⁰), so ∂z = charge(∂x) with ∂x = s_u + x_eq'·s_e + ξ,
    ξ = ∂x_eq/∂E⁰_j for a couple's E⁰ (_x_eq_dE0; no other key moves the Boltzmann
    offsets); every form of z has the same derivative (Σ_j ∂x_j = 0 per site). S.Gamma
    also scales the current itself: fg ∝ Γ adds i_f/Γ."""
    sens, law = sim.sens, block.law
    states, s_states = sim.boundary_states, sens.boundary_states  # (n, m+1), (n, m+1, p)
    keys = sens.keys

    def dz_at(tq):
        """∂(z, form 0)/∂key at the times tq, (p, n)."""
        k = np.searchsorted(t_all, tq)
        e = states[k, -1]
        xp = block._x_eq(e)[1]  # (m, n)
        out = np.empty((len(keys), k.size))
        for q, key in enumerate(keys):
            dx = s_states[k, :-1, q].T + xp * s_states[k, -1, q][None, :]
            j = block._e0_couple(key)
            if j is not None:
                dx = dx + np.stack([block._x_eq_dE0(float(v), j)[0] for v in e], axis=1)
            out[q] = law.charge(dx)[0]
        return out

    _, back, lo, hi = surface._interval_edges(t, wave)  # _interval_average's bins
    z = dz_at(np.concatenate([lo, hi]))
    avg = ((z[:, lo.size :] - z[:, : lo.size]) / (hi - lo)).T[back.ravel()]
    d = block.fg * block.area * avg
    if "S.Gamma" in keys:
        d[:, keys.index("S.Gamma")] += i_f / block.model.Gamma_mol_cm2
    return d


# Deviation form. The tolerance on the reference potential's row (V):
# that row is exact on a sweep (its solution is linear in t), so this only bounds its
# relaxation after a jump of the applied E.
DEVIATION_ATOL_V = 1e-12
# Relaxation time of the reference potential towards E, in units of the block's t_scale
# (RT/(F·|v|max), or the shortest leg on a programme of holds): it acts only where the
# programme's slope is not the reference's (a jump, a vertex read from the wrong side).
DEVIATION_TAU = 1e-3
# ... behind R_u, where the reference follows E_eff, whose slope is not the
# programme's near a peak: e_r then lags E_eff by τ·(dE_eff/dt − σ), and u carries
# x_eq'·that on top of the kinetic lag, an error ~rtol·k·τ in the current (take the largest
# τ that passes). Measured where the absolute block missed the 1e-5 of i_p gate behind R_u
# (R_u 1–30 Ω, k_s 1e5–1e6 s⁻¹, weak feedback):
# 1e-3, 1e-4 and 1e-6 all within 1e-8 of i_p at the same cost; at strong feedback a small τ
# multiplies the steps (e_r tracks every fast swing of E_eff: 25× the RHS calls at 1e-6).
DEVIATION_TAU_RU = 1e-3
# Largest mismatch (fraction) allowed between law.initial and the Boltzmann form the block
# writes x_eq(E) in; above it (Frumkin, an inconsistent square) the absolute block runs.
BOLTZMANN_CHECK = 1e-12


class DeviationLayerBlock(SurfaceLayerBlock):
    """A surface layer without R_u in deviation form.

    States z = (u, e_r): u = x − x_eq(e_r), the deviation of the absolute fractions from
    the equilibrium at a reference potential e_r, which is a state of its own following
    the applied potential, de_r/dt = σ(t) + (E − e_r)/τ (σ the programme's slope; on a
    sweep e_r = E exactly). The rate law runs on x = u + x_eq(e_r), so
        du/dt = f(x, E) − x_eq'(e_r)·de_r/dt,
    an exact change of variables for any e_r(t). Integrating u, whose size is the kinetic
    lag x_eq'·v/k rather than 1, puts the solver's rtol on the lag: the absolute block's
    error rtol·x became ~k_s·rtol in the current (1e-4 of i_p at k_s 1e4–1e6 s⁻¹),
    which surface._kinetic_layer (deviation d from x_eq(E(t))) never had.

    Within the frozen interface: electrons(z) = Γ·Σ w·N·(u + x_eq(e_r)) is a function of
    z alone, and F·∂electrons/∂z·dz = F·Γ·Σ w·N·f(x, E) = current, so `check_block`'s
    identity holds. x_eq is Boltzmann per site, x_j ∝ exp(N_j·F·e/RT − c_j), with c_j read
    from law.initial at one potential and checked at others (BOLTZMANN_CHECK): Langmuir,
    chains, dispersions, Marcus (detailed balance) and the square.

    Behind R_u, E is the core's E_eff, so e_r relaxes towards E_eff with the
    programme's slope σ fed forward (the block never sees dE_eff/dt; the frozen interface
    is unchanged): de_r/dt = σ + (E_eff − e_r)/τ, τ = DEVIATION_TAU_RU·t_scale. The change
    of variables stays exact for any e_r(t); only the size of u (hence the weight of the
    rtol) depends on how closely e_r follows E_eff. The core's Kirchhoff root at C_dl = 0
    differentiates the whole RHS through dz_dE and dcur_dz (∂i/∂e_r = ∂i/∂x·x_eq'), so the
    reduced Jacobian stays exact. The layer rows keep OHMIC_LAYER_RTOL behind R_u.
    """

    def __init__(self, model: SurfaceModel, area_m2: float, wave: Waveform | Programme):
        super().__init__(model, area_m2, wave)
        m = self._m
        self.f = FARADAY / (surface.GAS_CONSTANT * self.model.T_K)
        self.c = self._boltzmann_offsets()
        self.legs = np.array(as_programme(wave).legs, float)
        self.tau = (DEVIATION_TAU_RU if self.ohmic else DEVIATION_TAU) * self.t_scale
        self._leg = None  # (t0, t1, slope) of the leg `breakpoints` was last asked for
        self.size = m + 1
        self.names = self.names + ("E_ref",)
        self.e_w_x = self.e_w
        base = self.pattern
        rows, cols = base.zz
        col = np.arange(m + 1)
        self._base_pattern = base
        self._n_base = rows.size
        self._rows, self._cols = rows, cols
        self.pattern = solution.BlockPattern.build(
            zz=(np.concatenate([rows, col]), np.concatenate([cols, np.full(m + 1, m)]))
        )
        self._base_terms = solution.BoundaryTerms(base, m)
        # the start's absolute fractions: the law's equilibrium; DeviationRebuild swaps in a
        # Frumkin equilibrium for a Frumkin key moved from 0
        self._start = self.law.initial

    @staticmethod
    def eligible(model: SurfaceModel) -> bool:
        """True when the deviation form applies: no Frumkin interaction, with or without
        R_u (the Boltzmann form is checked again at construction)."""
        return not model.has_interactions

    # ----------------------------------------------------------------- equilibrium
    def _boltzmann_offsets(self) -> np.ndarray:
        """c (n_sites, n_states) of x_j ∝ exp(N_j·f·e − c_j), from law.initial at each
        site's mean E⁰; refused (ValueError) unless law.initial agrees elsewhere."""
        law = self.law
        ns, nk = law.n_sites, law.n_states
        e0 = law.e0.reshape(-1, ns) if self.model.square is None else law.e0[None, :1]
        refs = e0.mean(axis=0) if self.model.square is None else np.array([e0[0, 0]])
        c = np.empty((ns, nk))
        for s in range(ns):
            x = law.initial(float(refs[s])).reshape(ns, nk)[s]
            if not np.all(x > 1e-300):
                raise ValueError("x_eq underflows at the reference potential")
            c[s] = law.N * self.f * refs[s] - np.log(x)
        lo, hi = float(law.e0.min()), float(law.e0.max())
        for e in (lo - 0.3, lo - 0.05, 0.5 * (lo + hi), hi + 0.05, hi + 0.3):
            want = law.initial(e)
            got = self._x_eq(np.array([e]), c)[0][:, 0]
            if not np.max(np.abs(got - want)) <= BOLTZMANN_CHECK:
                raise ValueError("this layer's equilibrium is not of Boltzmann form")
        return c

    def _x_eq(self, e: np.ndarray, c: np.ndarray | None = None):
        """x_eq, dx_eq/de, d²x_eq/de² (m, n) at the potentials e (n,)."""
        law = self.law
        c = self.c if c is None else c
        N = law.N[None, :, None]
        L = N * self.f * e[None, None, :] - c[:, :, None]  # (sites, states, n)
        L = L - L.max(axis=1, keepdims=True)
        x = np.exp(L)
        x /= x.sum(axis=1, keepdims=True)
        # N_j − N̄ as Σ_k x_k (N_j − N_k): no cancellation when one state holds the site
        # (N̄ → N_j rounds, and Σ_j x_j' = 0 then failed by the minor state's whole x')
        dN = law.N[:, None] - law.N[None, :]  # (states j, states k)
        dev = np.einsum("jk,skn->sjn", dN, x)
        xp = self.f * x * dev
        var = (x * dev**2).sum(axis=1, keepdims=True)
        xpp = self.f * (xp * dev - x * self.f * var)
        m = self._m
        return x.reshape(m, -1), xp.reshape(m, -1), xpp.reshape(m, -1)

    def _absolute(self, z: np.ndarray):
        """(x (m,), x_eq', x_eq'') at the state z = (u, e_r)."""
        x, xp, xpp = self._x_eq(np.array([float(z[-1])]))
        return z[:-1] + x[:, 0], xp[:, 0], xpp[:, 0]

    def _slope(self, t: float) -> float:
        """The programme's slope at t: the leg `breakpoints` last named when t is inside
        it (its end included), else the leg that starts at or before t."""
        if self._leg is not None and self._leg[0] <= t <= self._leg[1]:
            return self._leg[2]
        k = int(np.clip(np.searchsorted(self.legs[:, 0], t, side="right") - 1, 0,
                        len(self.legs) - 1))  # fmt: skip
        return float(self.legs[k, 3])

    # ------------------------------------------------------------- frozen interface
    def initial(self, E_start: float, c_bulk: np.ndarray) -> np.ndarray:
        """u = law.initial(E_start) − x_eq(E_start) (round-off) and e_r = E_start."""
        x = self._start(E_start)
        return np.concatenate([x - self._x_eq(np.array([float(E_start)]))[0][:, 0],
                               [float(E_start)]])  # fmt: skip

    def atol(self) -> np.ndarray:
        """KINETIC_ATOL on u (as the absolute block, and surface._kinetic_layer's d);
        DEVIATION_ATOL_V on e_r."""
        return np.concatenate([self.law.atol(), [DEVIATION_ATOL_V]])

    def rtol(self) -> float | None:
        """OHMIC_LAYER_RTOL behind R_u, as the absolute block; else the core's."""
        return surface.OHMIC_LAYER_RTOL if self.ohmic else None

    def electrons(self, z: np.ndarray):
        """Γ·Σ w·N_j·(u_j + x_eq,j(e_r)) for z (m+1,) or (m+1, n)."""
        z = np.asarray(z, float)
        if z.ndim == 1:
            x, _, _ = self._absolute(z)
            return self.e_w_x @ x
        x, _, _ = self._x_eq(z[-1])
        return self.e_w_x @ (z[:-1] + x)

    def breakpoints(self, t0, t1, E0, slope) -> tuple[np.ndarray, np.ndarray]:
        """The absolute block's; the leg is remembered for _slope (the core asks for a
        leg's breakpoints just before it integrates it)."""
        self._leg = (float(t0), float(t1), float(slope))
        return super().breakpoints(t0, t1, E0, slope)

    def content(self, z: np.ndarray) -> dict:
        """The absolute block's content of x = u + x_eq(e_r), and E_ref."""
        z = np.asarray(z, float)
        if z.ndim == 1:
            x = self._absolute(z)[0]
        else:
            x = z[:-1] + self._x_eq(z[-1])[0]
        out = super().content(x)  # reads the first law.size names, the fractions'
        out["E_ref"] = z[-1]
        return out

    def current(self, t, E, c0, z) -> tuple[float, float]:
        """The absolute block's current at x = u + x_eq(e_r)."""
        return super().current(t, E, c0, self._absolute(np.asarray(z, float))[0])

    def evaluate(self, t, E, c0, z, out, jac: bool) -> None:
        """du/dt = f(x, E) − x_eq'·ė, ė = σ(t) + (E − e_r)/τ; the current of x; with jac
        the chain rule through x = u + x_eq(e_r) (class docstring)."""
        m, tau = self._m, self.tau
        x, xp, xpp = self._absolute(np.asarray(z, float))
        rate = self._slope(float(t)) + (float(E) - float(z[-1])) / tau
        b = self._base_terms
        super().evaluate(t, E, c0, x, b, jac)
        out.dz[:m] = b.dz - xp * rate
        out.dz[m] = rate
        out.current = b.current
        if not jac:
            return
        jx_xp = np.bincount(self._rows, b.zz * xp[self._cols], m)  # J_x·x_eq'
        out.zz[: self._n_base] = b.zz
        col = np.empty(m + 1)
        col[:m] = jx_xp - xpp * rate + xp / tau
        col[m] = -1.0 / tau
        out.zz[self._n_base :] = col
        out.dz_dE[:m] = b.dz_dE - xp / tau
        out.dz_dE[m] = 1.0 / tau
        out.dcur_dz[:m] = b.dcur_dz
        out.dcur_dz[m] = float(b.dcur_dz @ xp)
        out.dcur_dE = b.dcur_dE

    # ------------------------------------------------------------- sensitivities
    def dparams(self, t, E, c0, z, out) -> bool:
        """The absolute block's keys (SurfaceLayerBlock.dparams: E⁰, k_s, α, Γ, Frumkin's
        coefficients from 0) in deviation form. At fixed (u, e_r) the fractions
        x = u + x_eq(e_r; p) move with p through the Boltzmann offsets c, which only the
        couples' E⁰ set (c_k − c_(k−1) = n_k·f·E⁰_k along a chain; k_s, α, Γ and the
        Frumkin coefficients leave c alone, so DeviationRebuild keeps it): with
        ξ = ∂x_eq/∂p and ξ' = ∂x_eq'/∂p,
            ∂(du/dt)/∂p = f_p(x) + J_x·ξ − ξ'·ė,  ∂(de_r/dt)/∂p = 0,  ∂i/∂p = i_p(x) + i_x·ξ.
        The square (and a subclass) own none: False."""
        if type(self) is not DeviationLayerBlock:
            return False
        m = self._m
        z = np.asarray(z, float)
        x = self._absolute(z)[0]
        pt = solution.ParamTerms(out.keys, m, 0)
        owned = self._law_dparams(E, x, pt)
        if not owned:
            return False
        moves = {q: j for q in owned if (j := self._e0_couple(out.keys[q])) is not None}
        if moves:
            b = solution.BoundaryTerms(self._base_pattern, m)
            SurfaceLayerBlock.evaluate(self, t, E, c0, x, b, True)
            rate = self._slope(float(t)) + (float(E) - float(z[-1])) / self.tau
        for q in owned:
            dz, cur = pt.dz[q], float(pt.current[q])
            if q in moves:
                xi, xi_p = self._x_eq_dE0(float(z[-1]), moves[q])
                dz = dz + np.bincount(self._rows, b.zz * xi[self._cols], m) - xi_p * rate
                cur += float(b.dcur_dz @ xi)
            out.dz[q, :m] = dz
            out.dz[q, m] = 0.0
            out.current[q] = cur
        return True

    def _e0_couple(self, key: str) -> int | None:
        """j for `ET<j>.E0` of one of the layer's couples, else None."""
        head, _, attr = key.partition(".")
        if attr != "E0" or not head.startswith("ET") or not head[2:].isdigit():
            return None
        j = int(head[2:])
        return j if 1 <= j <= len(self.model.couples) else None

    def _x_eq_dE0(self, e: float, j: int):
        """(ξ, ξ') = ∂(x_eq, x_eq')/∂E⁰_j (m,) at e_r = e: E⁰_j raises the offsets of the
        states past couple j by n_j·f on every site (the chain's c_k − c_(k−1) = n_k·f·E⁰_k,
        a dispersion's shifts riding along), so ∂L_k/∂E⁰_j = g_k = −n_j·f·[k ≥ j] in the
        softmax x = softmax(N·f·e − c): ξ = x·(g − Σx·g), and x_eq' = f·x·dev
        (dev_k = Σ_l x_l (N_k − N_l), _x_eq) gives ξ' = f·(ξ·dev + x·Σ_l ξ_l (N_k − N_l))."""
        law = self.law
        ns, nk = law.n_sites, law.n_states
        x = self._x_eq(np.array([e]))[0][:, 0].reshape(ns, nk)
        g = np.where(np.arange(nk) >= j, -(law.N[j] - law.N[j - 1]) * self.f, 0.0)
        # ξ_k = x_k·Σ_l x_l (g_k − g_l): no cancellation when one state holds the site
        # (g_k − Σx·g rounds to 0 for the dominant state)
        xi = x * (x @ (g[None, :] - g[:, None]))
        dN = law.N[:, None] - law.N[None, :]
        dev = x @ dN.T  # (sites, states): Σ_l x_l (N_k − N_l)
        xi_p = self.f * (xi * dev + x * (xi @ dN.T))
        return xi.ravel(), xi_p.ravel()

    def rebuild(self) -> DeviationRebuild:
        """solution.simulate's `sens_block` for this block: DeviationRebuild."""
        return DeviationRebuild(type(self), *self._source)


class DeviationRebuild(LayerRebuild):
    """LayerRebuild of a deviation-form layer: a Frumkin coefficient moved from 0
    leaves the layer outside the deviation form (its equilibrium is not of Boltzmann form),
    so the block is rebuilt on the Langmuir model (the same offsets c, the same pattern:
    DeviationLayerBlock.dparams holds c fixed for those keys) and starts from the Frumkin
    equilibrium at the moved value (LayerRebuild; DeviationLayerBlock.initial reads
    `_start`)."""


# --------------------------------------------- reversible layers as constraints
# Rate-factor floor of ReversibleLayerBlock: below this
# fraction a state's ln-content moves as if its content were LAYER_CONTENT_FLOOR. Behind
# R_u at C_dl = 0 the exact spent layer relaxes its minority at 1/(n·f·R_u·FAΓ·x_min) with
# x_min down to e⁻⁴⁵ and below (i_p·R_u·F/RT ≳ 45), under the double spacing of t; with
# the floor the fastest rate is that at x = ε. A-priori bounds:
# the content booked differently is ≤ ε per unit of ln-content travelled below ln ε, per
# state (fractions of Γ); where a content sits below ε the layer keeps a differential
# capacitance floor of 4ε·C_φ,peak, so its settled current there is ≤ 4ε × the R_u = 0
# Langmuir peak n²F²AΓ|v|/4RT. ε 1e-12 failed (Newton conditioning), 1e-9 runs every case
# measured. Manual §12, row "Reversible layer: content floor".
LAYER_CONTENT_FLOOR = 1e-9
# atol of the ln-content states (relative content) and of the multipliers, relative to
# the layer's rate scale (fractions s⁻¹, ReversibleLayerBlock._rate_scale)
LOG_CONTENT_ATOL = 1e-9
MULTIPLIER_ATOL_REL = 1e-9
# Behind R_u, surface.simulate sends a fully reversible layer to ReversibleLayerBlock;
# False keeps the Butler–Volmer block at REVERSIBLE_KS_S (and _held_back's hold).
REVERSIBLE_AS_CONSTRAINTS = True
# ReversibleLayerBlock's step limit on a sweep: this many steps per un-narrowed peak width
# (`breakpoints`; ~2.45 e-folds of the current per step at most). One, not
# surface.STEPS_PER_WIDTH's 8: at 8 (and with _step_pieces' Frumkin shells) a reversible
# g = 1.8 layer behind 0.05 Ω stopped ("step size"; it runs at 2, 1 and 0.5 and without a
# limit); the square's average reads 6.0e-7 at 1, 1.3e-6 at 8
REVERSIBLE_STEPS_PER_WIDTH = 1.0
REVERSIBLE_NOTE = "reversible couples as Nernst constraints (ReversibleLayerBlock)"


# R_p with a reversible layer on ReversibleLayerBlock: the block stopped behind
# 1e-2–3e-2 Ω with R_p 1e3–1e5 Ω because the core projected it at E_start, off the rest
# point E_start/(1 + R_u/R_p) (solution._rest_projection). False keeps a layer with
# R_p off the block (on the Butler–Volmer stand-in) for comparisons.
REVERSIBLE_WITH_RP = True


def constraints_apply(R_p_ohm, resistance, c_row: float) -> bool:
    """True where a reversible layer may run on ReversibleLayerBlock: no R_u law
    that reads E_eff at a zero row capacitance (the core refuses such a law beside
    algebraic block rows at C = 0; a SigmoidResistance law stays on the BV block). R_p runs
    on the block (REVERSIBLE_WITH_RP)."""
    if not REVERSIBLE_WITH_RP and not math.isinf(float(R_p_ohm)):
        return False
    reads = resistance is not None and getattr(resistance, "reads_e_eff", False)
    return not (reads and c_row == 0)


class ReversibleLayerBlock(solution.BlockBase):
    """A layer whose every couple is Nernstian, as coupled constraints in ln-content states.

    States: λ_i = ln x_i for every fraction of every site (as SurfaceLayerBlock's x, site
    by site), then the multipliers. With r_k the oxidation rate of transition k (src → dst,
    fractions of its site s⁻¹), the rows are
        dλ_i/dt = (Σ_{k→i} r_k − Σ_{k←i} r_k)·e^{−max(λ_i, ln ε)}       (ε: the floor)
        g_k = λ_dst − λ_src − n_k·f·(E_eff − E⁰_k) [− c_R·x_R − c_O·x_O] (Nernst, Frumkin)
    current F·Γ·u, u = Σ_k w_k·n_k·r_k, electrons Γ·Σ w·N_j·e^{λ_j} (as the law's).

    One E_eff can make only one constraint index 1 behind R_u at C_dl = 0 (the r-Jacobian
    of g(λ, E − R_u·i(r)) is the rank-1 n·f ⊗ w·n), so the
    multipliers and rows are taken in the basis that separates it: the pivot p (the
    transition of largest w·n) carries u in place of r_p (r_p = (u − Σ_{k≠p} w_k n_k r_k) /
    (w_p n_p)) with the row g_p, and every other r_k the row g_k − (n_k/n_p)·g_p, free of
    E_eff. All are declared index 2; the core's per-row rule (a declared index-2 row that
    reads E_eff is demoted to 1) demotes u alone to 1 where
    E_eff is on its algebraic row (∂g_p/∂E_eff = −n_p·f, constant: the (u, E_eff)
    Jacobian is nonsingular in every state). A constant invertible change of rows and
    variables: with E_eff prescribed (R_u = 0) or a state (C_dl > 0) it is the plain
    system. No frozen-interface change.

    The floor (LAYER_CONTENT_FLOOR, its bounds there) makes the layer conserve
    H_ε(λ) = Σ max-content instead of Σx where a content is below ε. Frumkin (one couple,
    g ≤ 2; the interaction terms of _LayerLaw's Laviron–Roullier exponents: c = ∂ln k_ox −
    ∂ln k_red over (x_R, x_O)) keeps ∂g/∂E_eff = −n·f. A reversible square is its apparent
    couple (Laviron 1980 eqs. 43-47, as SurfaceLayerBlock): its content has two states.
    E⁰′ dispersion: one constraint per site copy. A Marcus couple at k_s = ∞ is Nernstian
    (detailed balance). Refused: a finite film, a layer with any finite rate
    (SurfaceLayerBlock; the phase law is kinetic only).
    """

    def __init__(self, model: SurfaceModel, area_m2: float, wave: Waveform | Programme,
                 floor: float | None = None):  # fmt: skip
        """`floor`: the rate-factor floor ε (None: LAYER_CONTENT_FLOOR, read at the call)."""
        model.validate()
        if model.tau_film_s is not None:
            raise ValueError("a finite film is not a layer block")
        if not model.reversible:
            raise ValueError("ReversibleLayerBlock takes a layer whose every step is "
                             "reversible (finite rates: SurfaceLayerBlock)")  # fmt: skip
        if model.square is not None:
            apparent = replace(model.couples[0], E0=surface.square_apparent_E0(model))
            model = replace(model, couples=(apparent,), square=None)
        self.model = model
        # the law's structure (sites, transitions, E⁰ per copy, weights, Frumkin terms) at
        # finite ks: only its topology and equilibrium are used
        # (a Marcus couple's λ is dropped: at equilibrium it is Nernst, detailed balance)
        finite = replace(model, couples=tuple(replace(c, ks_s=REVERSIBLE_KS_S, lambda_eV=None)
                                              for c in model.couples))  # fmt: skip
        prog = as_programme(wave)
        law = surface._LayerLaw(finite, _Range(prog.ends() + (prog.E_start,)))
        self.law = law
        self.ohmic = model.Ru_ohm > 0
        self.floor = float(LAYER_CONTENT_FLOOR if floor is None else floor)
        if not 0 < self.floor < 1:
            raise ValueError(f"the content floor is a fraction in (0, 1), got {floor}")
        self.lam_floor = math.log(self.floor)
        legs = np.array(prog.legs, float)
        slopes = np.abs(legs[:, 3])
        f = FARADAY / (surface.GAS_CONSTANT * model.T_K)
        self.f = f
        self.t_scale = (1.0 / (f * float(slopes.max())) if np.any(slopes > 0)
                        else float(np.min(legs[:, 1] - legs[:, 0])))  # fmt: skip
        self.gamma = model.Gamma_mol_cm2 * MOL_CM2_TO_MOL_M2
        self.fg = FARADAY * self.gamma
        self.area = area_m2
        self.n_max = max(c.n for c in model.couples)
        self._m = m = law.size
        self._T = T = law.src.size
        self.size = m + T
        if law.n_sites == 1:
            states = tuple(f"S{j}" for j in range(law.n_states))
        else:
            states = tuple(f"S{j}@{s}" for s in range(law.n_sites) for j in range(law.n_states))
        self.state_names = states
        self.e_w = self.gamma * np.kron(law.weights, law.N)
        self.src, self.dst = law.src, law.dst
        self.nf, self.e0, self.cw = law.nf, law.e0, law.cw
        self.c_inter = None
        if law.inter is not None:  # one couple, one site: transition 0 is S0 → S1
            self.c_inter = law.inter[0] - law.inter[1]
        p = self.pivot = int(np.argmax(self.cw))
        self.names = (tuple(f"ln {s}" for s in states)
                      + tuple("u" if k == p else f"r{k}" for k in range(T)))  # fmt: skip
        # r = R @ z_mult (u in slot p), g' = L @ g (rows k ≠ p lose g_p's E_eff term)
        R = np.eye(T)
        R[p, :] = -self.cw / self.cw[p]
        R[p, p] = 1.0 / self.cw[p]
        L = np.eye(T)
        L[:, p] -= self.nf / self.nf[p]
        L[p, p] = 1.0
        self._R, self._L = R, L
        self._ratio = L[:, p] - np.eye(T)[:, p]  # −n_k/n_p off the pivot, 0 at it
        B = np.zeros((m, T))  # incidence: r_k leaves src, enters dst
        B[self.src, np.arange(T)] -= 1.0
        B[self.dst, np.arange(T)] += 1.0
        self._BR = B @ R
        Gl = np.zeros((T, m))  # ∂g/∂λ without Frumkin's terms
        Gl[np.arange(T), self.src] -= 1.0
        Gl[np.arange(T), self.dst] += 1.0
        self._Gl = Gl
        lm_r, lm_c = np.nonzero(np.abs(B) @ np.abs(R) > 0)  # ∂dλ/∂z_mult (structural)
        Glf = Gl.copy()
        if self.c_inter is not None:
            Glf[0, :2] = 1.0  # Frumkin reads x_R, x_O: already S0, S1 of transition 0
        ml_r, ml_c = np.nonzero(np.abs(L) @ np.abs(Glf) > 0)  # ∂g'/∂λ (structural)
        self._lm = (lm_r, lm_c)
        self._ml = (ml_r, ml_c)
        rows = np.concatenate([np.arange(m), lm_r, m + ml_r])
        cols = np.concatenate([np.arange(m), m + lm_c, ml_c])
        self.pattern = solution.BlockPattern.build(zz=(rows, cols))
        # the multipliers' scale (fractions s⁻¹): the R_u = 0 Langmuir peak rate n·f|v|/4,
        # or behind R_u Feldberg's asymptote √(2|v|/(n·F·Γ·A·R_u)) when smaller
        rate = self.n_max / (4.0 * self.t_scale)
        if self.ohmic:
            v = 1.0 / (f * self.t_scale)
            q = self.n_max * self.fg * area_m2
            rate = min(rate, math.sqrt(2.0 * v / (q * model.Ru_ohm)) * self.n_max)
        self._rate_scale = rate

    # ------------------------------------------------------------- frozen interface
    @property
    def algebraic(self) -> np.ndarray:
        """λ differential, u and every r a multiplier (index 2 with E_eff prescribed)."""
        return np.concatenate([np.zeros(self._m, np.int8), np.full(self._T, 2, np.int8)])

    def initial(self, E_start: float, c_bulk: np.ndarray) -> np.ndarray:
        """ln of the equilibrium fractions at E_start (in log space: no underflow at far
        potentials), r = 0 (the core makes the multipliers consistent)."""
        E = float(E_start)
        law, m = self.law, self._m
        if self.c_inter is None:  # Nernst along each site's chain, normalised per site
            lam = np.zeros(m)
            for k in range(self._T):
                lam[self.dst[k]] = lam[self.src[k]] + self.nf[k] * (E - self.e0[k])
            lam = lam.reshape(law.n_sites, law.n_states)
            lam = (lam - np.logaddexp.reduce(lam, axis=1, keepdims=True)).ravel()
        else:  # Frumkin: the law's isotherm; a fraction rounded to 0 from the constraint
            x = law.initial(E)
            with np.errstate(divide="ignore"):
                lam = np.log(x)
            th = self.nf[0] * (E - self.e0[0]) + float(self.c_inter @ x)
            if not np.isfinite(lam[0]):
                lam[0] = lam[1] - th
            if not np.isfinite(lam[1]):
                lam[1] = lam[0] + th
        return np.concatenate([lam, np.zeros(self._T)])

    def atol(self) -> np.ndarray:
        """LOG_CONTENT_ATOL on λ (relative content), MULTIPLIER_ATOL_REL of the rate scale
        on each r and of n_max × it on u."""
        a = np.full(self._T, MULTIPLIER_ATOL_REL * self._rate_scale)
        a[self.pivot] *= self.n_max
        return np.concatenate([np.full(self._m, LOG_CONTENT_ATOL), a])

    def scales(self, area_m2: float, t_scale: float, D_min: float | None) -> tuple[float, float]:
        """No dissolved scale; the current scale F·Γ·A·n_max·(the multipliers' rate scale):
        the Langmuir peak, or Feldberg's asymptote behind a large R_u."""
        return 0.0, self.n_max * self.fg * area_m2 * self._rate_scale

    def electrons(self, z: np.ndarray):
        """Γ·Σ w·N_j·e^{λ_j} (mol e⁻ m⁻²) for z (size,) or (size, n)."""
        z = np.asarray(z)
        return self.e_w @ np.exp(z[: self._m])

    def content(self, z: np.ndarray) -> dict:
        """Each fraction by name (S<j>, or S<j>@<site>), and Γ·x summed over sites per state
        ("Gamma.S<j>"), as SurfaceLayerBlock's."""
        z = np.asarray(z)
        law = self.law
        x = np.exp(z[: self._m])
        out = {name: x[j] for j, name in enumerate(self.state_names)}
        xs = x.reshape((law.n_sites, law.n_states) + x.shape[1:])
        w = law.weights.reshape((-1,) + (1,) * (xs.ndim - 1))
        tot = self.gamma * (w * xs).sum(axis=0)
        for j in range(law.n_states):
            label = self.state_names[j] if law.n_sites == 1 else f"S{j}"
            out[f"Gamma.{label}"] = tot[j]
        return out

    def breakpoints(self, t0, t1, E0, slope) -> tuple[np.ndarray, np.ndarray]:
        """One step limit on a sweep leg: REVERSIBLE_STEPS_PER_WIDTH steps per un-narrowed
        peak width (surface.peak_scale_V(narrowed=False)); a hold is not split and has no
        limit.
        Without a limit a start at rest (u = 0, λ linear in t far from E⁰) let
        Radau's first step span 8 e-folds of the current (0.021 s at 10 V/s, a square
        behind 500 Ω with R_p): the states were right, but q_F, which rides along
        un-error-controlled, was interpolated across it and the averaged current missed by
        2.2e-5 of i_p. Not surface._step_pieces' grading (REVERSIBLE_STEPS_PER_WIDTH)."""
        if slope == 0 or not t1 > t0:
            return np.zeros(0), np.array([np.inf])
        base_V = surface.peak_scale_V(self.model, narrowed=False) / REVERSIBLE_STEPS_PER_WIDTH
        return np.zeros(0), np.array([base_V / abs(slope)])

    def current(self, t, E, c0, z) -> tuple[float, float]:
        """(F·Γ·u, 0): no current function of E_eff (why E_eff goes on a row)."""
        return self.fg * float(np.asarray(z)[self._m + self.pivot]), 0.0

    def evaluate(self, t, E, c0, z, out, jac: bool) -> None:
        """The ln-content rates, the constraint rows g' = L·g, the current and (jac) the
        partials (class docstring)."""
        m, src, dst, p = self._m, self.src, self.dst, self.pivot
        lam, zm = z[:m], z[m:]
        w = np.exp(-np.maximum(lam, self.lam_floor))  # the floored rate factor
        net = self._BR @ zm
        out.dz[:m] = net * w
        g = lam[dst] - lam[src] - self.nf * (E - self.e0)
        if self.c_inter is not None:
            x01 = np.exp(lam[:2])
            g[0] -= float(self.c_inter @ x01)
        gp = g[p]
        g = g + self._ratio * gp  # rows k ≠ p: g_k − (n_k/n_p)·g_p
        out.dz[m:] = g
        out.current = self.fg * float(zm[p])
        if not jac:
            return
        diag = -net * w * (lam > self.lam_floor)  # the floored factor has no slope below ε
        lm = (w[:, None] * self._BR)[self._lm]
        Gl = self._Gl
        if self.c_inter is not None:
            Gl = Gl.copy()
            Gl[0, :2] -= self.c_inter * x01
        ml = (self._L @ Gl)[self._ml]
        out.zz[:] = np.concatenate([diag, lm, ml])
        out.dz_dE[:] = 0.0
        out.dz_dE[m + p] = -self.nf[p]  # the others are exactly free of E_eff
        out.dcur_dz[:] = 0.0
        out.dcur_dz[m + p] = self.fg
        out.dcur_dE = 0.0
