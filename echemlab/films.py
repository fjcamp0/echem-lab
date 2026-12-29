"""
films.py — finite films as boundary blocks of the native core.

A finite film (Aoki 1983; with interfacial kinetics, Andrieux & Savéant 1980) with
one charge-transport coefficient (tau_ratio = 1) and no outer exchange, as a frozen
`solution.BoundaryBlock`, so `solution.simulate(..., boundary=block)` runs it with or
without R_u and C_dl, on a sweep or on a programme of holds:

- `film_grid`: the one film grid: h0 = FILM_H0·δ, growth
  FILM_GROWTH, h ≤ FILM_HMAX·max(δ, ξ) on [0, ½], mirrored about ξ = ½, δ = min(1, w^-½);
  the half is scaled to end at ½ exactly, so every neighbour ratio stays ≤ FILM_GROWTH
  (a non-monotone closing cell cost ×15 in the error). Refine-1 error ≤ 6.8e-6 of i_p
  measured (w 0.01…100). No Rudolph weights (≤ 3 %: the error is not at the face).
- `FilmLawBlock`: absolute fractions per cell and state, field-major. Electrode face:
  the exact Nernst face by local elimination, g0·(p·1ᵀ − I), or the series
  conductance G_eff (`surface._KineticFilm.coupling`, Butler–Volmer or Marcus), with the
  rate cap RATE_CAP_T on the couples' prefactor (never on a programme with a jump).
- `DeviationFilmBlock`: z = (u, e_r), x_ij = u_ij + p_j(e_r), one reference potential for
  every cell (the film's equilibrium is uniform and the no-flux operator has A·1 = 0, so
  the change of variables is exact), de_r/dt = σ + (E − e_r)/τ_r as
  layers.DeviationLayerBlock.
- Geometry as construction data (`FilmGeometry`): planar, or a film on a sphere or a
  cylinder of radius r0 with thickness d (cell volumes and face areas of the radial
  metric r^P; the inventory per electrode area is Γ·ΣV, Γ = c·d).
- `KFilmLawBlock`, `KDeviationFilmBlock`: the same two
  forms with one field per couple (k fields for k + 1 states, chains included), state 0
  eliminated by the exact normalisation; make_film_block runs these (K_FIELD_FILMS). The
  two-field classes stay for tests and measurements.
- `make_film_block` picks the form by the class table, C_dl-aware (`form`:
  a Nernst face behind R_u in deviation form at C_dl > 0). Every class runs here, also a Nernst face
  behind R_u, thin or at C_dl = 0 with K_film > 300. `simulate` runs one film and averages the
  faradaic current from the states.

surface.simulate runs every one-coefficient film here on
ramps. Programmes (staircase, CA,
chronocoulometry) run here with surface.FILM_PROGRAMMES_ON_CORE (on) on
`programme_grid`'s grid (a bounded exception to the one grid,
programmes only): a step sizes δ from its first output time, a staircase takes the one grid
refined ×PROGRAMME_STAIRCASE_REFINE. A film with D(θ) (tau_ratio ≠ 1)
is transport_films' block: make_film_block and `simulate` dispatch there.
A film with loss to solution (mixed.FilmBlock) takes `film_grid` but stays
in mixed.py. A CPE behind R_u runs here: its ladder (elements.CPELadderElement)
is `simulate`'s `series`, on the core's Kirchhoff row.

Inputs:  SurfaceModel with tau_film_s (its Ru_ohm says whether the block runs behind R_u),
         electrode area (m²), the Waveform or Programme, optionally a FilmGeometry.
Outputs: a solution.BoundaryBlock, and `simulate`'s surface.SurfaceResult.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass

import numpy as np
from scipy import sparse

from . import layers, solution, surface
from .elements import SeriesElement, SeriesResistance
from .mechanism import MechanismSpec
from .params import Electrode, Numerics, Waveform
from .programme import Programme, as_programme
from .surface import EXP_CAP, FARADAY, GAS_CONSTANT, MOL_CM2_TO_MOL_M2, SurfaceModel

# The one film grid: first cell FILM_H0·δ, growth
# FILM_GROWTH, cap FILM_HMAX·max(δ, ξ), δ = min(1, w^-½) the diffusion length over d.
FILM_H0 = 0.004
FILM_GROWTH = 1.03
FILM_HMAX = 0.01
# mixed.GAMMA_ATOL: absolute tolerance on a cell fraction
FILM_ATOL = 1e-11
# rate cap (layers.RATE_CAP_T): the couples' prefactor ≤ RATE_CAP_T/t_scale
RATE_CAP_T = layers.RATE_CAP_T
# Deviation form: e_r's relaxation time over t_scale and its atol (layers' values)
DEVIATION_TAU = layers.DEVIATION_TAU
DEVIATION_ATOL_V = layers.DEVIATION_ATOL_V
# A kinetic face slower than this (k_s,max·t_scale) runs in absolute form, with or without
# R_u (layers.DEVIATION_MIN_KT's value): at a slow interface the film does not follow E, u
# is O(1) and cancels p(e_r) in the charge, so the deviation form's averaged current
# carried its state error: a slow-face case (κ 1e-4, w 25, k_s 1.6e-5 s⁻¹, 0.25 mV bins) measured
# bin
# roughness 2.3e-3 of i_p in deviation form, 1.4e-5 absolute (gate 5e-5).
DEVIATION_MIN_KT = layers.DEVIATION_MIN_KT
# Programmes: a staircase runs the one film grid refined
# by this factor (refine 2: sampled staircases 1.2e-5 → 3.0e-6 of i_p at w 1, γ 1; 1.8e-5 →
# 4.7e-6 at γ 0.25); a step sizes δ from its first output time (programme_grid).
PROGRAMME_STAIRCASE_REFINE = 2.0
# make_film_block runs the k-field blocks (one field per
# couple, chains included) and `form` reads C_dl; False restores the two-field blocks and
# the two-field form rule (tests pin the two-field paths with it).
K_FIELD_FILMS = True
# Radial metric exponents (solution._metric's P): r^P
RADIAL_P = {"planar": 0, "cylinder": 1, "sphere": 2}


def film_grid(w_max: float, refine: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """Cell widths and centres on ξ = x/d ∈ [0, 1] of the one film grid (module docstring);
    `refine` r divides h0 and the cap by r and takes the growth to the power 1/r (the
    refinement family of the Richardson reference)."""
    d = min(1.0, 1.0 / math.sqrt(max(float(w_max), 1e-12)))
    g = FILM_GROWTH ** (1.0 / refine) if (math.isfinite(refine) and refine > 0) else 1.0
    h0 = FILM_H0 * d / refine if g > 1.0 else 0.0
    # a zero h0 or a growth of 1 never reaches ½
    if not (h0 > 0 and g > 1.0):
        raise ValueError(f"no film grid for w = {w_max!r}, refine = {refine!r}")
    widths, pos, h = [], 0.0, h0
    while pos < 0.5 * (1 - 1e-12):
        widths.append(h)
        pos += h
        h = min(h * g, FILM_HMAX * max(d, pos) / refine)
    half = np.array(widths) * (0.5 / pos)  # scaled to end at ½: ratios unchanged
    h = np.concatenate([half, half[::-1]])
    return h, np.cumsum(h) - h / 2


@dataclass(frozen=True)
class FilmGeometry:
    """A film on a planar electrode, or on a sphere or cylinder of radius r0 with thickness
    d (`d_over_r0` = d/r0 > 0): the radial metric r^P, P = RADIAL_P[kind]."""

    kind: str = "planar"
    d_over_r0: float = 0.0

    def weights(self, h: np.ndarray, xc: np.ndarray):
        """(cell volumes V (cells,), inner-face areas a (cells − 1,)) per electrode area, in
        units of d: V_i = ∫ (1 + ε·ξ)^P dξ over cell i, a = (1 + ε·ξ_face)^P, ε = d/r0."""
        P = RADIAL_P.get(self.kind)
        if P is None:
            raise ValueError(f"film geometry must be one of {', '.join(RADIAL_P)}")
        faces = np.concatenate([[0.0], np.cumsum(h)])
        if P == 0:
            return h.copy(), np.ones(h.size - 1)
        eps = float(self.d_over_r0)
        if not (math.isfinite(eps) and eps > 0):
            raise ValueError("a radial film needs d/r0 > 0")
        a, b = faces[:-1], faces[1:]
        # ∫_a^b (1 + ε·ξ)^P dξ expanded per cell: differencing the primitive (~1/ε) lost
        # every digit at small d/r0 (zero volumes at ε 1e-14)
        if P == 1:
            vol = h * (1 + eps * (a + b) / 2)
        else:
            vol = h * (1 + eps * (a + b) + eps**2 * (a * a + a * b + b * b) / 3)
        return vol, (1 + eps * faces[1:-1]) ** P


class _Span:
    """What surface._KineticFilm reads of a wave: a scan rate (for its w only; the block
    passes its own grid) and the potentials a run reaches (Marcus table range)."""

    def __init__(self, scan_rate: float, ends):
        self.scan_rate_V_s = scan_rate
        self.ends = tuple(float(e) for e in ends)

    def cycle_path(self):
        """Every potential a leg starts or ends at, and the rest potential."""
        return self.ends


def _clamp_marcus(kin, eta_max: float) -> None:
    """Marcus exponents of kin held at ±eta_max beyond the table (zero slope), so a
    Kirchhoff bracket that probes far potentials never raises (layers._clamped)."""
    for j in range(kin.k):
        ex, sl = kin.exps[j], kin.exp_slopes[j]

        def ex_c(arg, ex=ex):
            """Clipped exponents."""
            return ex(np.clip(arg, -eta_max, eta_max))

        def sl_c(arg, sl=sl):
            """Slopes inside the table, 0 beyond."""
            arg = np.asarray(arg, float)
            inside = np.abs(arg) <= eta_max
            s_ox, s_red = sl(np.clip(arg, -eta_max, eta_max))
            return np.where(inside, s_ox, 0.0), np.where(inside, s_red, 0.0)

        kin.exps[j], kin.exp_slopes[j] = ex_c, sl_c


class FilmLawBlock(solution.BlockBase):
    """solution.BoundaryBlock of a finite film without outer exchange (module docstring);
    states are absolute fractions x_ij, field-major (all cells of state 0, then 1, ...)."""

    _grid = None  # (h, xc) given by FilmRebuild in place of film_grid's
    _arg_clip = None  # the Marcus clamp's half-range on every couple's argument, if any

    def __init__(self, model: SurfaceModel, area_m2: float, wave: Waveform | Programme,
                 geometry: FilmGeometry | None = None, refine: float = 1.0,
                 t_grid: float | None = None):  # fmt: skip
        model.validate()
        if model.tau_film_s is None:
            raise ValueError("a film block needs a finite film (tau_film_s)")
        if model.tau_ratio != 1:
            raise ValueError(
                "a film with D(θ) (tau_ratio ≠ 1) is transport_films' block, not FilmLawBlock"
            )
        self.model = model
        self.ohmic = model.Ru_ohm > 0
        self.f = f = FARADAY / (GAS_CONSTANT * model.T_K)
        couples = model.couples
        self.k = len(couples)
        self.n_st = self.k + 1
        self.tau = tau = float(model.tau_film_s)
        prog = as_programme(wave)
        self.legs = np.array(prog.legs, float)
        slopes = np.abs(self.legs[:, 3])
        self.sweep = bool(np.all(slopes > 0)) and not prog.jumps()
        self.t_scale = (1.0 / (f * float(slopes.max())) if np.any(slopes > 0)
                        else float(np.min(self.legs[:, 1] - self.legs[:, 0])))  # fmt: skip
        self.n_max = max(c.n for c in couples)
        self.w_max = self.n_max * tau / self.t_scale  # n·f·|v|max·τ on a sweep
        # the grid's δ: from t_scale, or from a shorter t_grid (a CA's first output time,
        # programme_grid). w_max stays t_scale's.
        t_g = self.t_scale if t_grid is None else min(self.t_scale, float(t_grid))
        # NaN: min() would return t_scale and hide it
        if not (math.isfinite(t_g) and t_g > 0) or (t_grid is not None and math.isnan(t_grid)):
            raise ValueError("the film grid's time scale must be finite and > 0 s")
        self.w_grid = self.n_max * tau / t_g
        if not math.isfinite(self.w_grid):  # τ/1e-310 overflowed
            raise ValueError(f"the film grid's time scale {t_g:g} s is too short for τ = {tau:g} s")
        self.refine = float(refine)
        # FilmRebuild freezes the grid (`_grid`): a moved τ would move it
        h, xc = film_grid(self.w_grid, refine) if self._grid is None else self._grid
        self._source = (wave, t_grid)  # as given: `rebuild`
        self.geometry = geometry or FilmGeometry()
        self.h, self.xc, self.cells = h, xc, len(h)
        self.vol, a_in = self.geometry.weights(h, xc)
        self.g0 = 1.0 / xc[0]  # electrode face (area 1) → first centre, 1/ξ
        self.levels = surface._cumulative_n(model)
        self.nf = np.array([c.n for c in couples], float) * f
        self.e0s = np.array([c.E0 for c in couples])
        self.gamma = model.Gamma_mol_cm2 * MOL_CM2_TO_MOL_M2
        self.fg = FARADAY * self.gamma  # A m⁻² per unit fraction rate
        self.area = area_m2
        self.nernst = model.reversible
        self.kin = None
        self._arg_clip = None  # set below with a Marcus couple (a re-init must clear it)
        # per couple: the rate cap follows ks (strictly inside its clip), so above it the
        # rate does not (dparams, as layers.SurfaceLayerBlock._cap_moves)
        self._cap_moves = np.zeros(self.k, bool)
        if not self.nernst:
            span = _Span(1.0 / (f * self.t_scale), prog.ends() + (prog.E_start,))
            kin = surface._KineticFilm(model, span, fields=self.n_st, grid=(h, xc),
                                       eta_margin=surface.MARCUS_ETA_ROUND)  # fmt: skip
            if any(c.marcus for c in couples):
                eta = surface._marcus_eta_max(model, span, np.zeros(1))
                _clamp_marcus(kin, eta + surface.MARCUS_ETA_ROUND)
                # every couple's exponents are clamped there, a Butler–Volmer one's too:
                # α's derivative reads the clamped argument
                self._arg_clip = eta + surface.MARCUS_ETA_ROUND
            if not prog.jumps():  # the rate cap (layers.SurfaceLayerBlock)
                ks = np.array([c.ks_s for c in couples])
                raw = np.log(RATE_CAP_T / (self.t_scale * ks))
                kin.cap = np.clip(raw, 0.0, EXP_CAP)
                self._cap_moves = (raw > 0.0) & (raw < EXP_CAP)
            self.kin = kin
        # no-flux operator in the metric: dx_i/dt = Σ a·g·(x_j − x_i)/(τ·V_i)
        g_in = a_in / np.diff(xc)
        main = np.zeros(self.cells)
        main[:-1] -= g_in
        main[1:] -= g_in
        A = sparse.diags([main, g_in, g_in], [0, 1, -1], format="csr") / tau
        A = (sparse.diags(1.0 / self.vol) @ A).tocsr()
        self.A_all = sparse.block_diag([A] * self.n_st, format="csr")
        self.rows0 = np.arange(self.n_st) * self.cells
        self.n_film = self.n_st * self.cells
        self.size = self.n_film
        self.names = tuple(f"S{j}[{c}]" for j in range(self.n_st) for c in range(self.cells))
        self.state_names = self.names  # one per x_of row (content); k-field rows differ
        self.fld = np.repeat(np.arange(self.n_st), self.cells)  # state of each row
        self.inject = 1.0 / (tau * self.vol[0])  # face flux (per Γ/τ·τ) → d(cell 0)/dt
        coo = self.A_all.tocoo()
        self._a_vals = coo.data
        rr, cc = np.meshgrid(self.rows0, self.rows0, indexing="ij")
        self._zz = (np.concatenate([coo.row, rr.ravel()]),
                    np.concatenate([coo.col, cc.ravel()]))  # fmt: skip
        self.pattern = solution.BlockPattern.build(zz=self._zz)
        self._leg = None  # (t0, t1, slope) of the leg `breakpoints` was last asked for

    # ------------------------------------------------------------------ the law
    def p(self, E: float):
        """Nernst populations p, p', p'' (k+1,) at E (no cancellation in the tails)."""
        logs = np.concatenate([[0.0], np.cumsum(self.nf * (E - self.e0s))])
        p = np.exp(logs - logs.max())
        p /= p.sum()
        L = self.levels
        dev = p @ (L[None, :] - L[:, None])  # L_j − <L> without cancellation
        dp = self.f * p * dev
        ddp = self.f * (dp * dev - p * self.f * float(p @ dev**2))
        return p, dp, ddp

    def _p_cols(self, e: np.ndarray) -> np.ndarray:
        """p (k+1, n) at each potential of e (n,): `p`'s operations column-wise, so each
        column equals p(e_i)[0] bit for bit (cumsum, max and the sum of k+1 < 8 terms run
        in the same order; longer chains take the scalar calls); the batches of x_of took
        one p call per column, the most of a film's sensitivity run."""
        e = np.asarray(e, float)
        if self.n_st >= 8:  # NumPy's pairwise sum of ≥ 8 terms has another order than
            # the column sum: the scalar calls keep the bits
            return np.stack([self.p(float(x))[0] for x in e], 1).reshape(self.n_st, e.size)
        logs = np.cumsum(self.nf[:, None] * (e[None, :] - self.e0s[:, None]), axis=0)
        logs = np.concatenate([np.zeros((1, e.size)), logs])
        P = np.exp(logs - logs.max(axis=0))
        P /= P.sum(axis=0)
        return P

    def coupling(self, E: float):
        """(G, dG/dE) (k+1, k+1) of the electrode face: flux into the film G·x_0/τ."""
        if self.kin is not None:
            G, dG = self.kin.coupling(E, derivative=True)
            return G[0], dG[0]
        p, dp, _ = self.p(E)
        one = np.ones(self.n_st)
        return self.g0 * (np.outer(p, one) - np.eye(self.n_st)), self.g0 * np.outer(dp, one)

    def x_of(self, z: np.ndarray) -> np.ndarray:
        """Absolute fractions (n_film,) or (n_film, n) of the states."""
        return np.asarray(z, float)

    def charge_forms(self, z: np.ndarray) -> np.ndarray:
        """The film's charge per FΓ, Σ_j (L_j − L_m)·Σ_i V_i·x_ij, in the k+1 forms of
        surface._z_forms (n_st, n), for states z (size, n)."""
        X = self.x_of(z).reshape(self.n_st, self.cells, -1)
        amt = np.einsum("jcn,c->jn", X, self.vol)
        L = self.levels
        return np.stack([(L - L[m]) @ amt for m in range(self.n_st)])

    # ------------------------------------------------------------- frozen interface
    def initial(self, E_start: float, c_bulk: np.ndarray) -> np.ndarray:
        """A uniform film at Nernst(E_start)."""
        return np.repeat(self.p(float(E_start))[0], self.cells)

    def atol(self) -> np.ndarray:
        """FILM_ATOL on every fraction."""
        return np.full(self.size, FILM_ATOL)

    def rtol(self) -> float | None:
        """None: the core's rtol, behind R_u too. The
        layer blocks' OHMIC_LAYER_RTOL (1e-9) cost a thin Nernst film 10-100 times the
        wall and bought no accuracy the 1e-5-of-i_p target behind R_u needs: at 1e-8 the 54
        cases behind R_u stay within 1.5e-6 of i_p and test_film_wide passes."""
        return None

    def scales(self, area_m2: float, t_scale: float, D_min: float | None) -> tuple[float, float]:
        """No dissolved scale; the thin film's peak per electron, n_max·F·A·Γ·n_max/t_scale."""
        return 0.0, self.n_max * FARADAY * area_m2 * self.gamma * self.n_max / t_scale

    def electrons(self, z):
        """Γ·Σ_j L_j·Σ_i V_i·x_ij (mol e⁻ m⁻², anodic = +F·d/dt) for z (size,) or (size, n)."""
        z = np.asarray(z, float)
        X = self.x_of(z).reshape((self.n_st, self.cells) + z.shape[1:])
        amt = np.tensordot(self.vol, X, axes=([0], [1]))
        return self.gamma * np.tensordot(self.levels, amt, axes=1)

    def breakpoints(self, t0, t1, E0, slope) -> tuple[np.ndarray, np.ndarray]:
        """surface._step_pieces on a sweep leg (the film's step limit); a hold is
        not split and has no step limit. The leg is remembered (deviation form's σ)."""
        self._leg = (float(t0), float(t1), float(slope))
        if slope == 0 or not t1 > t0:
            return np.zeros(0), np.array([np.inf])
        pieces = surface._step_pieces(self.model, t0, t1, E0, slope)
        return np.array([q[0] for q in pieces[1:]]), np.array([q[2] for q in pieces])

    def content(self, z: np.ndarray) -> dict:
        """Each fraction by name, and the film's mean fraction ΣV·x/ΣV per state."""
        z = np.asarray(z, float)
        x = self.x_of(z)
        out = {name: x[j] for j, name in enumerate(self.state_names)}
        X = x.reshape((self.n_st, self.cells) + x.shape[1:])
        mean = np.tensordot(self.vol, X, axes=([0], [1])) / self.vol.sum()
        for j in range(self.n_st):
            out[f"mean.S{j}"] = mean[j]
        return out

    def current(self, t, E, c0, z) -> tuple[float, float]:
        """(i A m⁻², ∂i/∂E_eff): the electrode-side flux, the Kirchhoff root's call."""
        G, dG = self.coupling(float(E))
        x0 = self.x_of(np.asarray(z, float))[self.rows0]
        L = self.levels
        return (self.fg * float(L @ (G @ x0)) / self.tau,
                self.fg * float(L @ (dG @ x0)) / self.tau)  # fmt: skip

    def evaluate(self, t, E, c0, z, out, jac: bool) -> None:
        """Diffusion, the face injection into cell 0 of each state, the current; with jac
        the exact partials (linear in x at fixed E)."""
        G, dG = self.coupling(float(E))
        x0 = z[self.rows0]
        into = G @ x0 / self.tau  # per unit fraction, s⁻¹ (per electrode area)
        dz = self.A_all @ z
        dz[self.rows0] += into / self.vol[0]
        out.dz[:] = dz
        L = self.levels
        out.current = self.fg * float(L @ into)
        if not jac:
            return
        dinto = dG @ x0 / self.tau
        out.dz_dE[:] = 0.0
        out.dz_dE[self.rows0] = dinto / self.vol[0]
        out.dcur_dz[:] = 0.0
        out.dcur_dz[self.rows0] = self.fg * (L @ G) / self.tau
        out.dcur_dE = self.fg * float(L @ dinto)
        out.zz[:] = np.concatenate([self._a_vals, (G * self.inject).ravel()])

    # ------------------------------------------------------------- sensitivities
    def _sens_want(self, keys) -> dict:
        """q → (attr, j) of the fit keys this block owns (surface.SurfaceModel.param_keys,
        found by name; j the couple, 1-based, or 0): `ET<j>.E0`, `ET<j>.ks` and
        `ET<j>.alpha` (kinetic face, Butler–Volmer for α), `S.Gamma`, `S.tau_film`."""
        want = {}
        for q, key in enumerate(keys):
            if key == "S.Gamma":
                want[q] = ("Gamma", 0)
            elif key == "S.tau_film":
                want[q] = ("tau", 0)
            head, _, attr = key.partition(".")
            if not re.fullmatch(r"ET[1-9][0-9]{0,8}", head):
                continue
            j = int(head[2:])
            if j > self.k:
                continue
            c = self.model.couples[j - 1]
            kinetic = self.kin is not None and not c.reversible
            if attr == "E0" or (attr == "ks" and kinetic):
                want[q] = (attr, j)
            elif attr == "alpha" and kinetic and not c.marcus:
                want[q] = (attr, j)
        return want

    def _p_dE0(self, E: float, j: int) -> tuple[np.ndarray, np.ndarray]:
        """(ξ, ξ') = ∂(p, p')/∂E⁰_j (k+1,) at E: E⁰_j enters the log-populations of the
        states past couple j as g_i = −n_j·f·[i ≥ j], so ξ = p·Σ_l p_l (g_i − g_l) (no
        cancellation, layers.DeviationLayerBlock._x_eq_dE0) and, p' = f·p·(L − ⟨L⟩),
        ξ' = f·(ξ·(L − ⟨L⟩) + p·Σ_l ξ_l (L_i − L_l))."""
        p = self.p(float(E))[0]
        n = self.n_st
        g = np.where(np.arange(n) >= j, -self.nf[j - 1], 0.0)
        xi = p * (p @ (g[None, :] - g[:, None]))
        L = self.levels
        dN = L[:, None] - L[None, :]
        xi_p = self.f * (xi * (p @ dN.T) + p * (xi @ dN.T))
        return xi, xi_p

    def _coupling_dparam(self, E: float, attr: str, j: int, fac=None) -> np.ndarray | None:
        """∂G/∂key (k+1, k+1) of the electrode face at E, None where G does not move. The
        Nernst face g0·(p·1ᵀ − I) moves with E⁰ only. The kinetic face G_eff is a function
        of the couples' factors κ·k_ox/k_s, κ·k_red/k_s (κ = k_s·τ): its derivative along
        their derivative in the key is the forward mode surface._KineticFilm already
        carries for E (_kinetic_direction). Per key: E⁰_j −∂/∂E of couple j's factors
        (cap and Marcus clamp included); k_s,j the factors over k_s,j, 0 above a cap that
        follows k_s; α_j −arg times them, 0 above the cap (both exponents and the top move
        by −arg); τ every factor over τ (the cap does not read τ). `fac`: kin.factors(E),
        if already taken."""
        if self.kin is None:
            if attr != "E0":
                return None
            return self.g0 * np.outer(self._p_dE0(E, j)[0], np.ones(self.n_st))
        if attr == "Gamma":
            return None
        kin = self.kin
        ox, red, dox, dred = kin.factors(E) if fac is None else fac
        sox, sred = np.zeros_like(ox), np.zeros_like(red)
        if attr == "tau":
            sox, sred = ox / self.tau, red / self.tau
        else:
            i = j - 1
            if attr == "E0":
                sox[i], sred[i] = -dox[i], -dred[i]
            else:
                arg = kin.nf[i] * (np.atleast_1d(float(E)) - kin.e0s[i])
                if self._arg_clip is not None:
                    arg = np.clip(arg, -self._arg_clip, self._arg_clip)
                a_ox, a_red = kin.exps[i](arg)
                over = bool(np.max(np.maximum(a_ox, a_red)) > kin.cap[i])
                if attr == "ks" and not (over and self._cap_moves[i]):
                    ks = self.model.couples[i].ks_s
                    sox[i], sred[i] = ox[i] / ks, red[i] / ks
                elif attr == "alpha" and not over:
                    sox[i], sred[i] = -arg * ox[i], -arg * red[i]
        return _kinetic_direction(kin, ox, red, sox, sred)

    def dparams(self, t, E, c0, z, out) -> bool:
        """∂dz/∂p and ∂i/∂p for the film's fit keys (_sens_want), in every form of this
        module (the subclasses here; another subclass owns none: False). The face's flux
        into the film per state, into = G·x_0/τ (x_0 all k + 1 fractions of cell 0, x_of),
        feeds the carried states' cell 0 and the current F·Γ·L·into:
            ∂into/∂p = (∂G/∂p·x_0 + G·∂x_0/∂p)/τ  (− into/τ for τ),
        ∂x_0/∂E⁰ = ξ(e_r) in deviation form (x = u + p(e_r)), else 0; the deviation form's
        −p'(e_r)·ė adds −ξ'(e_r)·ė; τ also scales the diffusion, −A·u/τ; Γ only the
        current (i/Γ). ∂y₀/∂p and the electrons' own dependence come from `rebuild`."""
        if type(self) not in _FILM_SENS:
            return False
        want = self._sens_want(out.keys)
        if not want:
            return False
        E = float(E)
        z = np.asarray(z, float)
        n_st, tau, v0 = self.n_st, self.tau, self.vol[0]
        x0 = self.x_of(z)[np.arange(n_st) * self.cells]
        G = self.coupling(E)[0]
        into = G @ x0 / tau
        L = self.levels
        dev = isinstance(self, DeviationFilmBlock)
        if dev:
            e = float(z[-1])
            rate = self._slope(float(t)) + (E - e) / self.tau_r
        carried = self.fld[self.rows0]
        fac = None if self.kin is None else self.kin.factors(E)
        for q, (attr, j) in want.items():
            dz = np.zeros(self.size)
            if attr == "Gamma":  # fractions do not move; only the current scales
                out.dz[q] = dz
                out.current[q] = self.fg * float(L @ into) / self.model.Gamma_mol_cm2
                continue
            d_into = np.zeros(n_st)
            if attr == "tau":
                dz[: self.n_film] = -(self.A_all @ z[: self.n_film]) / tau
                d_into = -into / tau
            if attr == "E0" and dev:
                xi, xi_p = self._p_dE0(e, j)
                d_into = d_into + G @ xi / tau
                dz[: self.n_film] -= xi_p[self.fld] * rate
            dG = self._coupling_dparam(E, attr, j, fac)
            if dG is not None:
                d_into = d_into + dG @ x0 / tau
            dz[self.rows0] += d_into[carried] / v0
            out.dz[q] = dz
            out.current[q] = self.fg * float(L @ d_into)
        return True

    def charge_dparam(self, z: np.ndarray, key: str) -> np.ndarray | None:
        """∂charge_forms(z)[0]/∂key at fixed states z (size, n), per FΓ (films.simulate's
        average), None where it is 0: only E⁰ in deviation form moves x = u + p(e_r)
        at fixed z, by ξ(e_r) in every cell: ΣV·L·ξ."""
        if type(self) not in (DeviationFilmBlock, KDeviationFilmBlock):
            return None
        want = self._sens_want((key,))
        if want.get(0, ("", 0))[0] != "E0":
            return None
        j = want[0][1]
        vs = float(self.vol.sum())
        e_r = np.atleast_1d(np.asarray(z, float)[-1])
        return np.array([vs * float(self.levels @ self._p_dE0(e, j)[0]) for e in e_r])

    def rebuild(self) -> FilmRebuild:
        """solution.simulate's `sens_block` for this block: FilmRebuild."""
        return FilmRebuild(self)


class DeviationFilmBlock(FilmLawBlock):
    """A film in deviation form (module docstring): z = (u, e_r), x_ij = u_ij + p_j(e_r),
        du/dt = A·u + (face injection at x) − p'(e_r)·ė,  ė = σ(t) + (E − e_r)/τ_r,
    τ_r = DEVIATION_TAU·t_scale, σ the slope of the leg `breakpoints` last named (or the
    leg holding t). Exact for any e_r(t): A·1 = 0, so the uniform p(e_r) carries no
    diffusion. Integrating u puts the solver's rtol on the lag (≈ w·p' on a thin film)
    instead of on fractions near 1: the absolute block measured up to 6.2e-5 of i_p
    off for a thin fast film at R_u = 0, this form ≤ 4e-7 (target 3e-6 of i_p at R_u = 0). Behind
    R_u, E is the
    core's E_eff (as layers.DeviationLayerBlock). electrons(z) is a function of z
    alone and its derivative along the RHS is the current (solution.check_block's identity
    check)."""

    def __init__(self, model: SurfaceModel, area_m2: float, wave: Waveform | Programme,
                 geometry: FilmGeometry | None = None, refine: float = 1.0,
                 t_grid: float | None = None):  # fmt: skip
        super().__init__(model, area_m2, wave, geometry, refine, t_grid)
        nf = self.n_film
        self.size = nf + 1
        self.names = self.names + ("E_ref",)
        self.tau_r = DEVIATION_TAU * self.t_scale
        col = np.arange(nf + 1)
        self._nb = self._zz[0].size
        self.pattern = solution.BlockPattern.build(
            zz=(
                np.concatenate([self._zz[0], col]),
                np.concatenate([self._zz[1], np.full(nf + 1, nf)]),
            )  # fmt: skip
        )

    def _slope(self, t: float) -> float:
        """The programme's slope at t (layers.DeviationLayerBlock._slope)."""
        if self._leg is not None and self._leg[0] <= t <= self._leg[1]:
            return self._leg[2]
        k = int(np.clip(np.searchsorted(self.legs[:, 0], t, side="right") - 1, 0,
                        len(self.legs) - 1))  # fmt: skip
        return float(self.legs[k, 3])

    def x_of(self, z: np.ndarray) -> np.ndarray:
        """x = u + p(e_r) per row, for z (size,) or (size, n)."""
        z = np.asarray(z, float)
        if z.ndim == 1:
            return z[:-1] + self.p(float(z[-1]))[0][self.fld]
        # p once per distinct e_r (a Jacobian batch shares e_r over most columns)
        e_u, back = np.unique(z[-1], return_inverse=True)
        P = self._p_cols(e_u)[:, back.ravel()]  # (n_st, n)
        return z[:-1] + P[self.fld]

    def initial(self, E_start: float, c_bulk: np.ndarray) -> np.ndarray:
        """u = 0 and e_r = E_start."""
        return np.concatenate([np.zeros(self.n_film), [float(E_start)]])

    def atol(self) -> np.ndarray:
        """FILM_ATOL on u, DEVIATION_ATOL_V on e_r."""
        return np.concatenate([np.full(self.n_film, FILM_ATOL), [DEVIATION_ATOL_V]])

    def content(self, z: np.ndarray) -> dict:
        """The absolute block's content of x, and E_ref."""
        z = np.asarray(z, float)
        out = super().content(z)
        out["E_ref"] = z[-1]
        return out

    def evaluate(self, t, E, c0, z, out, jac: bool) -> None:
        """du/dt and ė (class docstring); with jac the chain rule through x = u + p(e_r)."""
        nf, tau, v0 = self.n_film, self.tau, self.vol[0]
        e = float(z[-1])
        p, dp, ddp = self.p(e)
        u = z[:-1]
        G, dG = self.coupling(float(E))
        x0 = u[self.rows0] + p
        into = G @ x0 / tau
        rate = self._slope(float(t)) + (float(E) - e) / self.tau_r
        dz = self.A_all @ u - dp[self.fld] * rate
        dz[self.rows0] += into / v0
        out.dz[:nf] = dz
        out.dz[nf] = rate
        L = self.levels
        out.current = self.fg * float(L @ into)
        if not jac:
            return
        dinto = dG @ x0 / tau
        out.dz_dE[:nf] = -dp[self.fld] / self.tau_r
        out.dz_dE[self.rows0] += dinto / v0
        out.dz_dE[nf] = 1.0 / self.tau_r
        col = -ddp[self.fld] * rate + dp[self.fld] / self.tau_r
        col[self.rows0] += (G @ dp) / (tau * v0)
        out.zz[: self._nb] = np.concatenate([self._a_vals, (G * self.inject).ravel()])
        out.zz[self._nb :] = np.concatenate([col, [-1.0 / self.tau_r]])
        out.dcur_dz[:nf] = 0.0
        out.dcur_dz[self.rows0] = self.fg * (L @ G) / tau
        out.dcur_dz[nf] = self.fg * float(L @ (G @ dp)) / tau
        out.dcur_dE = self.fg * float(L @ dinto)


# ------------------------------------------------------------- k fields
def _k_relayout(blk: FilmLawBlock) -> None:
    """Rebuild blk's operator, rows and pattern data for k fields (states 1..k): state 0
    (L_0 = 0) is eliminated by the exact normalisation (Σ_j x_ij = 1, Σ_j u_ij = 0)."""
    k, cells = blk.k, blk.cells
    A = blk.A_all[:cells, :cells]
    blk.A_all = sparse.block_diag([A] * k, format="csr")
    blk.rows0 = np.arange(k) * cells
    blk.n_film = k * cells
    blk.names = tuple(f"S{j + 1}[{c}]" for j in range(k) for c in range(cells))
    blk.fld = 1 + np.repeat(np.arange(k), cells)  # full-state index of each row
    coo = blk.A_all.tocoo()
    blk._a_vals = coo.data
    rr, cc = np.meshgrid(blk.rows0, blk.rows0, indexing="ij")
    blk._zz = (np.concatenate([coo.row, rr.ravel()]), np.concatenate([coo.col, cc.ravel()]))
    blk.LS = blk.levels[1:]


def _reduce(G: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """(G[S,0], G[S,S] − G[S,0]·1ᵀ), S = states 1..k: the face flux into S is
    G[S,0] + Gr·y0 at x0 = (1 − Σy0, y0). For the Nernst face Gr·y0 + G[S,0] is exactly
    g0·(p_S − y0), with no implicit sum."""
    g_off = G[1:, 0]
    return g_off, G[1:, 1:] - g_off[:, None]


class KFilmLawBlock(FilmLawBlock):
    """FilmLawBlock with one field per couple: z holds
    the absolute fractions of states 1..k per cell, x_0 = 1 − Σ_j x_j. The face, current,
    and Jacobian are FilmLawBlock's with state 0 eliminated (_reduce); x_of rebuilds all
    k + 1 states, so charge_forms, content and electrons are the parent's. A thin film on a
    fast face misses the accuracy targets (3e-6 of i_p at R_u = 0, 1e-5 behind R_u) in this form
    (eliminating x_0 puts rtol·1 on it):
    films.form sends those rows to KDeviationFilmBlock."""

    def __init__(self, model: SurfaceModel, area_m2: float, wave: Waveform | Programme,
                 geometry: FilmGeometry | None = None, refine: float = 1.0,
                 t_grid: float | None = None):  # fmt: skip
        super().__init__(model, area_m2, wave, geometry, refine, t_grid)
        _k_relayout(self)
        self.size = self.n_film
        self.pattern = solution.BlockPattern.build(zz=self._zz)

    def x_of(self, z: np.ndarray) -> np.ndarray:
        """Absolute fractions of all k + 1 states (n_st·cells,) or (n_st·cells, n)."""
        z = np.asarray(z, float)
        Y = z.reshape((self.k, self.cells) + z.shape[1:])
        x0 = 1.0 - Y.sum(0)
        return np.concatenate([x0[None], Y]).reshape((self.n_st * self.cells,) + z.shape[1:])

    def initial(self, E_start: float, c_bulk: np.ndarray) -> np.ndarray:
        """A uniform film at Nernst(E_start), states 1..k."""
        return np.repeat(self.p(float(E_start))[0][1:], self.cells)

    def current(self, t, E, c0, z) -> tuple[float, float]:
        """(i A m⁻², ∂i/∂E_eff) from the reduced face."""
        G, dG = self.coupling(float(E))
        y0 = np.asarray(z, float)[self.rows0]
        go, Gr = _reduce(G)
        dgo, dGr = _reduce(dG)
        return (self.fg * float(self.LS @ (go + Gr @ y0)) / self.tau,
                self.fg * float(self.LS @ (dgo + dGr @ y0)) / self.tau)  # fmt: skip

    def evaluate(self, t, E, c0, z, out, jac: bool) -> None:
        """FilmLawBlock.evaluate on states 1..k (the face is affine in y0 at fixed E)."""
        G, dG = self.coupling(float(E))
        go, Gr = _reduce(G)
        y0 = z[self.rows0]
        into = (go + Gr @ y0) / self.tau
        dz = self.A_all @ z
        dz[self.rows0] += into / self.vol[0]
        out.dz[:] = dz
        out.current = self.fg * float(self.LS @ into)
        if not jac:
            return
        dgo, dGr = _reduce(dG)
        dinto = (dgo + dGr @ y0) / self.tau
        out.dz_dE[:] = 0.0
        out.dz_dE[self.rows0] = dinto / self.vol[0]
        out.dcur_dz[:] = 0.0
        out.dcur_dz[self.rows0] = self.fg * (self.LS @ Gr) / self.tau
        out.dcur_dE = self.fg * float(self.LS @ dinto)
        out.zz[:] = np.concatenate([self._a_vals, (Gr * self.inject).ravel()])


class KDeviationFilmBlock(DeviationFilmBlock):
    """DeviationFilmBlock with one field per couple: z = (u_1..u_k per
    cell, e_r), x_j = u_j + p_j(e_r) and u_0 = −Σ_j u_j (Σ_j p_j = 1, so Σ_j x_j = 1
    exactly). The face is the reduced one of KFilmLawBlock at x0 = p + u0; the rest is
    DeviationFilmBlock's. Thin fast films meet both targets here (≤ 4.5e-7 of i_p); a Nernst
    face behind R_u at C_dl = 0 costs up to ×12 the absolute form (films.form sends it
    there: 273 k RHS / 191 s at k 3, w 1e-3, a CI hang if forced)."""

    def __init__(self, model: SurfaceModel, area_m2: float, wave: Waveform | Programme,
                 geometry: FilmGeometry | None = None, refine: float = 1.0,
                 t_grid: float | None = None):  # fmt: skip
        super().__init__(model, area_m2, wave, geometry, refine, t_grid)
        _k_relayout(self)
        nf = self.n_film
        self.size = nf + 1
        self.names = self.names + ("E_ref",)
        col = np.arange(nf + 1)
        self._nb = self._zz[0].size
        self.pattern = solution.BlockPattern.build(
            zz=(
                np.concatenate([self._zz[0], col]),
                np.concatenate([self._zz[1], np.full(nf + 1, nf)]),
            )  # fmt: skip
        )

    def x_of(self, z: np.ndarray) -> np.ndarray:
        """x of all k + 1 states, (u_0, u_1..u_k) + p(e_r), for z (size,) or (size, n)."""
        z = np.asarray(z, float)
        U = z[:-1].reshape((self.k, self.cells) + z.shape[1:])
        Uf = np.concatenate([-U.sum(0)[None], U])  # (n_st, cells, ...)
        if z.ndim == 1:
            P = self.p(float(z[-1]))[0][:, None]
        else:
            # p once per distinct e_r: a batch of shifted states (the R_u law's ∂θ/∂z)
            # repeats one e_r in all columns but two
            e_u, back = np.unique(z[-1], return_inverse=True)
            P = self._p_cols(e_u)[:, back][:, None, :]
        return (Uf + P).reshape((self.n_st * self.cells,) + z.shape[1:])

    def current(self, t, E, c0, z) -> tuple[float, float]:
        """(i A m⁻², ∂i/∂E_eff) at x0 = p(e_r) + u0."""
        z = np.asarray(z, float)
        G, dG = self.coupling(float(E))
        p = self.p(float(z[-1]))[0]
        u0 = z[:-1][self.rows0]
        _, Gr = _reduce(G)
        _, dGr = _reduce(dG)
        into = (G @ p)[1:] + Gr @ u0
        dinto = (dG @ p)[1:] + dGr @ u0
        return (self.fg * float(self.LS @ into) / self.tau,
                self.fg * float(self.LS @ dinto) / self.tau)  # fmt: skip

    def evaluate(self, t, E, c0, z, out, jac: bool) -> None:
        """du/dt (states 1..k) and ė; with jac the chain rule through x = u + p(e_r)."""
        nf, tau, v0 = self.n_film, self.tau, self.vol[0]
        e = float(z[-1])
        p, dp, ddp = self.p(e)
        u = z[:-1]
        G, dG = self.coupling(float(E))
        _, Gr = _reduce(G)
        u0 = u[self.rows0]
        # G·x0 = G·p + G·(u0_0, u0) = G·p + Gr·u0 on rows S, since u0_0 = −Σ u0
        into = ((G @ p)[1:] + Gr @ u0) / tau
        rate = self._slope(float(t)) + (float(E) - e) / self.tau_r
        dz = self.A_all @ u - dp[self.fld] * rate
        dz[self.rows0] += into / v0
        out.dz[:nf] = dz
        out.dz[nf] = rate
        out.current = self.fg * float(self.LS @ into)
        if not jac:
            return
        _, dGr = _reduce(dG)
        dinto = ((dG @ p)[1:] + dGr @ u0) / tau
        out.dz_dE[:nf] = -dp[self.fld] / self.tau_r
        out.dz_dE[self.rows0] += dinto / v0
        out.dz_dE[nf] = 1.0 / self.tau_r
        Gdp = (G @ dp)[1:]
        col = -ddp[self.fld] * rate + dp[self.fld] / self.tau_r
        col[self.rows0] += Gdp / (tau * v0)
        out.zz[: self._nb] = np.concatenate([self._a_vals, (Gr * self.inject).ravel()])
        out.zz[self._nb :] = np.concatenate([col, [-1.0 / self.tau_r]])
        out.dcur_dz[:nf] = 0.0
        out.dcur_dz[self.rows0] = self.fg * (self.LS @ Gr) / tau
        out.dcur_dz[nf] = self.fg * float(self.LS @ Gdp) / tau
        out.dcur_dE = self.fg * float(self.LS @ dinto)


# the classes whose dparams answer the film's keys (a subclass elsewhere owns none)
_FILM_SENS = (FilmLawBlock, DeviationFilmBlock, KFilmLawBlock, KDeviationFilmBlock)


def _kinetic_direction(kin, ox, red, sox, sred) -> np.ndarray:
    """∂G_eff (k+1, k+1) of surface._KineticFilm along a direction (sox, sred) (k, 1) of its
    factors at (ox, red) (k, 1): the closed form of one couple, G = s·Q, s = g0/(g0 + B),
    or the forward mode of the chain's recurrences (_coupling_general), both linear in
    the direction."""
    if kin.k == 1:
        g0 = kin.g0
        B, dB = ox[0] + red[0], sox[0] + sred[0]
        s = g0 / (g0 + B)
        ds = -g0 * dB / (g0 + B) ** 2
        return (s[:, None, None] * kin._rate_matrix(sox, sred)
                + ds[:, None, None] * kin._rate_matrix(ox, red))[0]  # fmt: skip
    return kin._coupling_general(ox, red, sox, sred, True)[1][0]


class FilmRebuild(layers.BlockRebuild):
    """A film block rebuilt with one fit key moved (solution.simulate's `sens_block`),
    on the block's own grid: τ (and the ratio) move film_grid's w, so a block
    built afresh at τ ± δ has other cells (or another number of them), and its states
    would mean other things. With the grid frozen only the start and the electrons read
    the key (E⁰: the Nernst start, x = u + p(e_r); Γ: the inventory)."""

    def __init__(self, block):
        wave, t_grid = block._source
        super().__init__(type(block), block.model, block.area, wave)
        self.geometry, self.refine, self.t_grid = block.geometry, block.refine, t_grid
        self.grid = (block.h, block.xc)

    def __call__(self, key: str, value: float):
        """The block on the model with `key` at `value`, on the frozen grid."""
        blk = self.cls.__new__(self.cls)
        blk._grid = self.grid
        blk.__init__(self.model.with_value(key, value), self.area_m2, self.wave,
                     self.geometry, self.refine, self.t_grid)  # fmt: skip
        return blk


# ------------------------------------------------------------------ class table
def ohmic_feedback(block: FilmLawBlock) -> float:
    """Λ = f·R_u·i_rev, i_rev = n_max²·F·A·Γ/(4·t_scale) (layers.ohmic_feedback)."""
    i_rev = block.scales(block.area, block.t_scale, None)[1] / 4.0
    return block.f * block.model.Ru_ohm * i_rev


def feedback_K(block: FilmLawBlock) -> float:
    """K_film = Λ·min(k_s,max·t_scale, g0/w): the face conductance is bounded
    by g0, so a fast face adds no more than the first cell's g0/w; a Nernst face counts
    at g0/w. An order-of-magnitude estimate, a diagnostic."""
    face = block.g0 / max(block.w_max, 1e-300)
    if not block.nernst:
        ks = max(c.ks_s for c in block.model.couples)
        face = min(face, ks * block.t_scale)
    return ohmic_feedback(block) * face


def form(
    model: SurfaceModel,
    wave: Waveform | Programme,
    Cdl_F: float = 0.0,
    k_field: bool | None = None,
) -> str:
    """'dev' or 'abs' by the class table, C_dl-aware with K_FIELD_FILMS: a
    sweep at R_u = 0 (any face) and a kinetic face behind R_u on a sweep in deviation form;
    a programme with holds or jumps and a kinetic face below DEVIATION_MIN_KT in absolute
    form. A Nernst face behind R_u: absolute at Cdl_F = 0 (deviation costs ×2-12 there, a
    timeout at K_film ≥ 292 in the two-field form), deviation at Cdl_F > 0 with k fields
    (the k-field absolute form misses the 1e-5-of-i_p target on a thin film there, 1.2e-5;
    deviation 5e-8);
    absolute at any C_dl with K_FIELD_FILMS off (the two-field rule). `k_field`
    overrides the switch for a caller whose deviation block always has k fields
    (mixed.film_form); None reads K_FIELD_FILMS."""
    if k_field is None:
        k_field = K_FIELD_FILMS
    prog = as_programme(wave)
    sweep = all(leg[3] != 0 for leg in prog.legs) and not prog.jumps()
    if not sweep:
        return "abs"
    if model.Ru_ohm > 0 and model.reversible:
        return "dev" if k_field and Cdl_F > 0 else "abs"
    if not model.reversible:
        t_scale = 1.0 / (
            FARADAY / (GAS_CONSTANT * model.T_K) * max(abs(leg[3]) for leg in prog.legs)
        )
        if max(c.ks_s for c in model.couples) * t_scale < DEVIATION_MIN_KT:
            return "abs"
    return "dev"


def make_film_block(model: SurfaceModel, area_m2: float, wave: Waveform | Programme,
                    Cdl_F: float = 0.0, geometry: FilmGeometry | None = None,
                    refine: float = 1.0, t_grid: float | None = None) -> FilmLawBlock:  # fmt: skip
    """The block `simulate` runs, in the form `form` gives at this Cdl_F: the k-field blocks
    (KFilmLawBlock, KDeviationFilmBlock) with K_FIELD_FILMS on, the two-field ones
    off; this does not refuse. `refine` and `t_grid` as
    programme_grid gives them on a programme (FilmLawBlock). A D(θ) film (tau_ratio ≠ 1)
    gets transport_films.make_transport_film_block's block."""
    if model.tau_ratio != 1:
        from . import transport_films  # lazily: transport_films imports this module

        return transport_films.make_transport_film_block(
            model, area_m2, wave, Cdl_F, geometry, refine, t_grid
        )
    dev = form(model, wave, Cdl_F) == "dev"
    if K_FIELD_FILMS:
        cls = KDeviationFilmBlock if dev else KFilmLawBlock
    else:
        cls = DeviationFilmBlock if dev else FilmLawBlock
    return cls(model, area_m2, wave, geometry, refine, t_grid)


def is_step(prog: Programme) -> bool:
    """True for a step (CA, chronocoulometry): holds only, with at most one potential jump,
    however its legs are split (surface's refusal rule)."""
    return all(leg[3] == 0 for leg in prog.legs) and len(prog.jumps()) <= 1


def programme_grid(
    prog: Programme, t_out: np.ndarray, step: bool | None = None
) -> tuple[float, float | None]:
    """(refine, t_grid) of the film grid on a programme of holds (a bounded exception to the
    one-grid rule, programmes only; ramps keep (1, None)):
    on a step the first cell is sized from the first output time after the step (as
    solution._mesh's ℓ_min from step_first_time), refine 1; on a staircase the grid is
    the one grid refined ×PROGRAMME_STAIRCASE_REFINE, δ from the shortest leg. `step`
    (step_rule: True for a CA Waveform, False for a staircase one) overrides is_step, so a
    one-step staircase is a staircase."""
    if all(leg[3] != 0 for leg in prog.legs) and not prog.jumps():
        return 1.0, None
    if not (is_step(prog) if step is None else step):
        return PROGRAMME_STAIRCASE_REFINE, None
    segs = [tuple(leg) for leg in prog.legs]
    t_first = solution.step_first_time(None, segs, np.asarray(t_out, float))
    return 1.0, t_first


def step_rule(wave: Waveform | Programme) -> bool | None:
    """programme_grid's `step`: a Waveform says (CA or not), a bare Programme does not."""
    return wave.technique == "CA" if isinstance(wave, Waveform) else None


def grid_for(
    wave: Waveform | Programme, t_eval: np.ndarray | None = None
) -> tuple[float, float | None]:
    """programme_grid of a waveform or programme at its output times (solution's default
    when `t_eval` is None); a staircase's are not read (its rule needs none)."""
    prog = as_programme(wave)
    step = step_rule(wave)
    if step is None:
        step = is_step(prog)
    t_out = (solution._output_times(prog, [tuple(leg) for leg in prog.legs], t_eval)
             if step else np.zeros(0))  # fmt: skip
    return programme_grid(prog, t_out, step)


FORM_NOTE = {
    "dev": "deviation from p(E_ref) (DeviationFilmBlock)",
    "abs": "absolute fractions (FilmLawBlock)",
    "kdev": "deviation from p(E_ref), one field per couple (KDeviationFilmBlock)",
    "kabs": "absolute fractions, one field per couple (KFilmLawBlock)",
}
CORE_PATH = "core (film block)"


def form_note(block) -> tuple[str, str]:
    """(film_form, path) of the metadata for a film block: FORM_NOTE (k-field or not) and
    CORE_PATH, or transport_films' for a D(θ) block."""
    if isinstance(block, FilmLawBlock):
        key = "dev" if isinstance(block, DeviationFilmBlock) else "abs"
        k = isinstance(block, (KFilmLawBlock, KDeviationFilmBlock))
        return FORM_NOTE["k" + key if k else key], CORE_PATH
    from . import transport_films

    dev = isinstance(block, transport_films.DeviationTransportFilmBlock)
    return transport_films.FORM_NOTE["dev" if dev else "abs"], transport_films.CORE_PATH


def simulate(
    model: SurfaceModel,
    area_m2: float,
    wave: Waveform | Programme,
    t_eval: np.ndarray | None = None,
    Cdl_F: float = 0.0,
    numerics: Numerics | None = None,
    average: bool = True,
    block: FilmLawBlock | None = None,
    series: SeriesElement | None = None,
    *,
    resistance: SeriesResistance | None = None,
    R_p_ohm: float = math.inf,
    sens_keys: tuple[str, ...] | None = None,
) -> surface.SurfaceResult:
    """One run of a finite film through the core (n_s = 0, R_u = model.Ru_ohm), in
    surface.simulate's convention: on a Waveform with `average` the faradaic current is
    Δz/Δt over surface._interval_average's bins with z from the states at the bin edges
    (charge_forms; both forms, as layers._averaged_from_states: the core's q_B row
    carries k·(Newton residual)), the charging part sampled; on a Programme, or without
    `average`, the sampled current. `block` overrides make_film_block (tests). `series`
    (elements.SeriesElement: a CPE's ladder in absolute units) sits on the Kirchhoff
    row behind R_u in C_dl's place (Cdl_F = 0); its capacitance (C_∞) picks the block's
    form as C_dl does, and its current is sampled like C_dl·dE_eff/dt. `resistance` and
    `R_p_ohm`: solution.simulate's, an R_u law in place of model.Ru_ohm (then its
    bound R_max, which picks the block's form) reading the film's content (e.g. "mean.S1"),
    and a parallel resistance, its current sampled.

    `sens_keys`: the result's `sens` is ∂(its current)/∂key: the core's own keys
    (S.Ru_ohm, Cdl_uF) and the film's (E⁰, k_s, α, Γ, τ: the blocks'
    dparams, their rebuild on the frozen grid); the average from the states is
    differentiated along the states' sensitivities plus a key's own terms
    (_film_average_sens)."""
    if block is None:  # the programme grid on a programme; ramps (1, None)
        refine, t_grid = grid_for(wave, t_eval)
        c_row = Cdl_F if series is None else series.capacitance()
        block = make_film_block(model, area_m2, wave, c_row, refine=refine, t_grid=t_grid)
    if numerics is None:
        # a D(θ) film on a staircase at surface's tight rtol, as surface._simulate_programme
        # runs it (_programme_tight); a sweep or a step at R_u 0 not
        prog0 = as_programme(wave)
        sweep = all(leg[3] != 0 for leg in prog0.legs) and not prog0.jumps()
        tight = model.tau_ratio != 1 and not sweep and surface._programme_tight(model, wave)
        numerics = Numerics(rtol=surface.PROGRAMME_HELD_RTOL) if tight else Numerics()
    # an R_u law replaces the spec's R_u (model.Ru_ohm is then its bound, for the block)
    ru = 0.0 if resistance is not None else float(model.Ru_ohm)
    spec = MechanismSpec("finite film", (), (), Ru_ohm=ru, T_K=float(model.T_K))
    el = Electrode(area_mm2=area_m2 * 1e6)
    prog = as_programme(wave)
    segs = [tuple(leg) for leg in prog.legs]
    t = solution._output_times(prog, segs, t_eval)
    # a CA Waveform is a "ramp" too (is_ramp) but has no sweep bins
    ramp = isinstance(wave, Waveform) and wave.is_ramp and wave.technique in ("CV", "LSV")
    edges = surface._interval_edges(t, wave) if (average and ramp) else None
    t_all = t if edges is None else np.unique(np.concatenate([t, edges[2], edges[3]]))
    sim = solution.simulate(spec, el, wave, t_eval=t_all, Cdl_F=Cdl_F, numerics=numerics,
                            boundary=block, series=series, resistance=resistance,
                            R_p_ohm=R_p_ohm,
                            **_sens_kw(sens_keys, block))  # fmt: skip
    pick = np.searchsorted(t_all, t)
    sens = sim.sens
    d = None if sens is None else sens.current[pick]
    note, path = form_note(block)
    meta = {**sim.metadata, **surface.cell_describe(model, resistance, R_p_ohm),
            "path": path, "film_form": note, "film_cells": block.cells}  # fmt: skip
    current = sim.current[pick]
    if average and ramp:
        if edges is None:
            meta["surface_current"] = surface.SINGLE_TIME_NOTE
        else:
            states = sim.boundary_states  # (n_all, size)

            def z_at(tq):
                """The film's charge forms (per FΓ) at the bin edges, from the states."""
                return block.charge_forms(states[np.searchsorted(t_all, tq)].T)

            i_f = block.fg * area_m2 * surface._interval_average(t, z_at, wave)
            current = current - sim.current_boundary[pick] + i_f
            if sens is not None and sens.keys:
                d = d - sens.boundary[pick] + _film_average_sens(block, sim, t, t_all, wave,
                                                                 area_m2, i_f)  # fmt: skip
    if sens is not None:
        sens = sens.routed(d, sim.metadata.get("integrator"))
    return surface.SurfaceResult(time=t, potential=sim.potential[pick], current=current,
                                 metadata=meta, sens=sens)  # fmt: skip


def _sens_kw(sens_keys, block) -> dict:
    """solution.simulate's sensitivity keywords for a film run (layers.sens_kwargs: the
    area dropped, the block's rebuild where its dparams owns keys)."""
    return layers.sens_kwargs(block, sens_keys)


def _owns_keys(block) -> bool:
    """True for a block whose dparams answers film keys."""
    from . import transport_films  # lazily: transport_films imports this module

    return type(block) in _FILM_SENS + transport_films.TRANSPORT_SENS


# largest move of a state (fraction, or V for a deviation form's e_r) along a sensitivity
# column when _film_average_sens differences the charge forms
FILM_SENS_DIR = 1e-6


def _film_average_sens(block, sim, t, t_all, wave, area_m2, i_f=None) -> np.ndarray:
    """∂(simulate's Δz/Δt average)/∂key (n_t, p), z = charge_forms(states): a
    central difference along each column s of the states' sensitivities, the states moved
    by at most FILM_SENS_DIR (a deviation form's x_eq(e_r) is not affine: its truncation
    ~(f·FILM_SENS_DIR)² ≈ 1e-9, the round-off ~1e-10); every form differs from the others
    by a constant, so form 0 serves. A film key's own terms: E⁰ moves the forms
    of a deviation form at fixed states (block.charge_dparam), Γ scales the average
    (i_f/Γ, `i_f` the average itself)."""
    sens = sim.sens
    states, s_states = sim.boundary_states, sens.boundary_states  # (n, m), (n, m, p)
    _, back, lo, hi = surface._interval_edges(t, wave)
    k = np.searchsorted(t_all, np.concatenate([lo, hi]))
    y = states[k].T  # (m, 2n)
    d = np.zeros((len(t), len(sens.keys)))
    for q in range(len(sens.keys)):
        s = s_states[k, :, q].T
        size = float(np.max(np.abs(s), initial=0.0))
        if not size > 0:
            continue
        h = FILM_SENS_DIR / size
        dz = (block.charge_forms(y + h * s)[0] - block.charge_forms(y - h * s)[0]) / (2 * h)
        d[:, q] = ((dz[lo.size :] - dz[: lo.size]) / (hi - lo))[back.ravel()]
    for q, key in enumerate(sens.keys):
        own = getattr(block, "charge_dparam", None)
        dz = own(y, key) if own is not None and _owns_keys(block) else None
        if dz is not None:
            d[:, q] += ((dz[lo.size :] - dz[: lo.size]) / (hi - lo))[back.ravel()]
    d = block.fg * area_m2 * d
    if i_f is not None and "S.Gamma" in sens.keys and _owns_keys(block):
        d[:, sens.keys.index("S.Gamma")] += i_f / block.model.Gamma_mol_cm2
    return d
