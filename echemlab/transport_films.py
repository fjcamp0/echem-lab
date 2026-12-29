"""
transport_films.py — the D(θ) finite film as a boundary block of the native core.

A one-couple finite film whose charge-transport coefficient depends on its state, D(θ)/D(½)
= r^-(θ − ½) (surface._ExponentialLaw, provisional), r = tau_ratio ≠ 1, as a frozen
`solution.BoundaryBlock`, so `solution.simulate(..., boundary=block)` runs it with or without
R_u and C_dl. One field per cell: θ, the oxidised fraction (the reduced one is 1 − θ; the
redundant second field of the r = 1 blocks is what made them time out behind R_u).

- `ExponentialTransportLaw`: the law with float and per-cell helpers and the kinetic face's
  scalar root `face_root` (bracketed Newton on Python floats from the linearised root,
  stopping at the round-off of its terms; measured: ≤ 12 iterations over 20 000 samples
  with r to 1e±3, ≤ 23 at TRANSPORT_FILM_RATIO_MAX, 1 µs per call, no array allocated).
  A replacement law keeps the same methods.
- `TransportFilmBlock` (absolute): dθ/dt = A·Φ(θ) + e0·F/(τ·V0), Φ the Kirchhoff potential
  (D(½) = 1) taken relative to θ_N(E) (A·1 = 0, so the offset is free and the increments are
  cancellation-free), A the no-flux operator on films.film_grid(w_max·√max(r, 1/r)) (the slowest
  state sets the grid). Face: Nernst F = −g0·ψ(θ_N; θ0 − θ_N), explicit; or
  kinetic (the kinetic film's factors, Butler–Volmer or Marcus) F = −B·a, g0·ψ(θ_N; a) + B·a =
  g0·ψ(θ_N; u0) (monotone, one root), its partials by the implicit-function theorem.
- `DeviationTransportFilmBlock`: z = (u, e_r), θ = u + θ_N(e_r), du/dt = A·ψ(θ_N(e_r); u) +
  inj − θ_N'(e_r)·ė, ė = σ + (E − e_r)/τ_r (films.DeviationFilmBlock's rule). Exact: A·1 = 0
  and the uniform profile is an equilibrium whatever D(θ).
- `form` / `make_transport_film_block`: the route table. A sweep, R_u 0 or behind R_u,
  any face (Nernst included), in deviation form; a kinetic face below
  films.DEVIATION_MIN_KT, or a programme with holds or jumps, in absolute form. No held
  class (measured: every case behind R_u finished, ≤ 36 k RHS).
- `simulate`: films.simulate with one of these blocks (averaged current from the states).

Routed here (surface.ROUTE_TRANSPORT_FILMS_TO_CORE): surface.simulate sends a D(θ)
film with 1e-6 ≤ r ≤ 1e6 here through films.simulate, whose make_film_block dispatches
to make_transport_film_block, on ramps and programmes (on films.programme_grid's grid); a
CPE behind R_u too (its ladder as films.simulate's `series`). The older surface solvers
(surface._transport_film at R_u 0, surface._ohmic_transport_film behind R_u) stay for a
ratio beyond that range (R_u 0) and as references.

Inputs:  SurfaceModel with tau_film_s and tau_ratio ≠ 1 (one couple), electrode area (m²),
         the Waveform or Programme, optionally a films.FilmGeometry.
Outputs: a solution.BoundaryBlock, and `simulate`'s surface.SurfaceResult.
"""

from __future__ import annotations

import math

import numpy as np
from scipy import sparse
from scipy.special import expit

from . import films, solution, surface
from .elements import SeriesElement, SeriesResistance
from .params import Numerics, Waveform
from .programme import Programme, as_programme
from .surface import EXP_CAP, FARADAY, GAS_CONSTANT, MOL_CM2_TO_MOL_M2, SurfaceModel

_EPS = float(np.finfo(float).eps)
# Hard cap on the face root's iterations: never reached (measured: max 12 over 20 000
# samples incl. B past the exponent cap, r to 1e±3; max 23 at r 1e±6); the bracket
# keeps every iterate admissible.
FACE_ROOT_ITER = 80
# The root stops when |residual| ≤ FACE_ROOT_NOISE·eps·(|g0·ψ(a)| + |T| + B·|a|), the
# round-off of its terms, or the bracket is FACE_ROOT_WIDTH ulps wide. The old path's
# step-only test (surface._TransportFilm._root_one) never fires when the residual's noise
# exceeds 4·eps·|a|·h' (slow faces, |ln r| ≥ 4.6): it ran to 80 iterations there.
FACE_ROOT_NOISE = 8.0
FACE_ROOT_WIDTH = 4.0
# Six decades either way of the single-τ film (SurfaceModel validation accepts any r > 0 at
# R_u 0): beyond, 1/r or r^±½ overflow and the face root's expm1(−ln r·a) can overflow
# (r 1e-310 hung films.film_grid). The tests reach 1e3.
TRANSPORT_FILM_RATIO_MAX = 1e6


class ExponentialTransportLaw(surface._ExponentialLaw):
    """surface._ExponentialLaw (D(θ)/D(½) = r^-(θ − ½)) with float and per-cell helpers and
    the kinetic face root, the methods the blocks call (a replacement law provides them)."""

    def __init__(self, r: float):
        super().__init__(r)
        if self.L == 0.0:
            raise ValueError("the D(θ) law needs tau_ratio ≠ 1 (r = 1 is films.FilmLawBlock)")
        if abs(self.L) > math.log(TRANSPORT_FILM_RATIO_MAX) * (1 + 1e-12):
            raise ValueError(
                f"the D(θ) film blocks take {1 / TRANSPORT_FILM_RATIO_MAX:g} ≤ tau_ratio ≤ "
                f"{TRANSPORT_FILM_RATIO_MAX:g} (got {self.r:.4g})"
            )
        self.iterations = 0  # of the last face_root call (tests)

    def d_at(self, theta: float) -> float:
        """D(θ)/D(½) at one θ (float)."""
        return math.exp(-self.L * (theta - 0.5))

    def psi_at(self, d_ref: float, v: float) -> float:
        """Φ(θ + v) − Φ(θ) for D(θ) = d_ref (float), without cancellation at small v."""
        return d_ref * (-math.expm1(-self.L * v)) / self.L

    def cells(self, d_ref: float, v: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(Φ(θ + v) − Φ(θ), D(θ + v)) per cell for D(θ) = d_ref. D by its own exp: 1 + expm1
        loses D where expm1 rounds to −1."""
        x = -self.L * v
        return (-d_ref / self.L) * np.expm1(x), d_ref * np.exp(x)

    def face_root(self, d_n: float, g0: float, u0: float, B: float) -> tuple[float, float]:
        """(a, D(θ_N + a)): a = θ_s − θ_N solving g0·ψ(θ_N; a) + B·a = g0·ψ(θ_N; u0),
        D(θ_N) = d_n (monotone: one root between 0 and u0). Bracketed Newton on
        floats from the linearised root, stopping at the round-off of its terms."""
        L = self.L
        gd = g0 * d_n
        T = gd * (-math.expm1(-L * u0)) / L
        lo, hi = (u0, 0.0) if u0 < 0 else (0.0, u0)
        a = T / (gd + B)
        a = lo if a < lo else (hi if a > hi else a)
        it = 0
        for it in range(1, FACE_ROOT_ITER + 1):
            g = gd * (-math.expm1(-L * a)) / L
            res = g + B * a - T
            if abs(res) <= FACE_ROOT_NOISE * _EPS * (abs(g) + abs(T) + B * abs(a)):
                break
            if res < 0:
                lo = a
            else:
                hi = a
            new = a - res / (gd * math.exp(-L * a) + B)
            if not lo <= new <= hi:
                new = 0.5 * (lo + hi)
            done = abs(new - a) <= FACE_ROOT_WIDTH * _EPS * abs(new) or (
                hi - lo <= FACE_ROOT_WIDTH * _EPS * max(abs(lo), abs(hi))
            )
            a = new
            if done:
                break
        self.iterations = it
        return a, d_n * math.exp(-L * a)


class TransportFilmBlock(solution.BlockBase):
    """solution.BoundaryBlock of a one-couple D(θ) film, absolute θ per cell (module
    docstring)."""

    _grid = None  # (h, xc) given by films.FilmRebuild in place of film_grid's

    def __init__(self, model: SurfaceModel, area_m2: float, wave: Waveform | Programme,
                 geometry: films.FilmGeometry | None = None, refine: float = 1.0,
                 t_grid: float | None = None):  # fmt: skip
        model.validate()
        if model.tau_film_s is None:
            raise ValueError("a D(θ) film block needs a finite film (tau_film_s)")
        if model.tau_ratio == 1 or len(model.couples) != 1:
            raise ValueError("a D(θ) film block takes one couple with tau_ratio ≠ 1")
        c = model.couples[0]
        self.model = model
        self.f = f = FARADAY / (GAS_CONSTANT * model.T_K)
        self.n = c.n
        self.n_max = c.n
        self.nf = c.n * f
        self.E0 = c.E0
        self.r = r = float(model.tau_ratio)
        self.law = ExponentialTransportLaw(r)
        self.tau = tau = float(model.tau_film_s)  # τ(½)
        prog = as_programme(wave)
        self.legs = np.array(prog.legs, float)
        slopes = np.abs(self.legs[:, 3])
        self.t_scale = (1.0 / (f * float(slopes.max())) if np.any(slopes > 0)
                        else float(np.min(self.legs[:, 1] - self.legs[:, 0])))  # fmt: skip
        # the slowest state has the thinnest diffusion layer, the grid follows it
        slow = math.exp(0.5 * abs(self.law.L))
        self.w_max = c.n * tau / self.t_scale * slow
        # the grid's δ: from t_scale, or from a shorter t_grid (a CA's first output time,
        # films.programme_grid, as films.FilmLawBlock). w_max stays t_scale's.
        t_g = self.t_scale if t_grid is None else min(self.t_scale, float(t_grid))
        # NaN: min() would return t_scale and hide it
        if not (math.isfinite(t_g) and t_g > 0) or (t_grid is not None and math.isnan(t_grid)):
            raise ValueError("the film grid's time scale must be finite and > 0 s")
        self.w_grid = c.n * tau / t_g * slow
        if not math.isfinite(self.w_grid):
            raise ValueError(f"the film grid's time scale {t_g:g} s is too short for τ = {tau:g} s")
        self.refine = float(refine)
        # films.FilmRebuild freezes the grid (`_grid`): a moved τ would move it
        h, xc = films.film_grid(self.w_grid, refine) if self._grid is None else self._grid
        self._source = (wave, t_grid)  # as given: `rebuild`
        self.geometry = geometry or films.FilmGeometry()
        self.h, self.xc, self.cells = h, xc, len(h)
        self.vol, a_in = self.geometry.weights(h, xc)
        self.g0 = 1.0 / xc[0]  # electrode face (area 1) → first centre, 1/ξ
        g_in = a_in / np.diff(xc)
        main = np.zeros(self.cells)
        main[:-1] -= g_in
        main[1:] -= g_in
        A = sparse.diags([main, g_in, g_in], [0, 1, -1], format="csr") / tau
        self.A = (sparse.diags(1.0 / self.vol) @ A).tocsr()
        coo = self.A.tocoo()
        self._row, self._col, self._a_vals = coo.row, coo.col, coo.data
        # the (0, 0) entry is not first after the row scaling: found once
        self._i00 = int(np.flatnonzero((coo.row == 0) & (coo.col == 0))[0])
        self.inject = 1.0 / (tau * self.vol[0])  # face flux (per Γ/τ·τ) → d(cell 0)/dt
        self.gamma = model.Gamma_mol_cm2 * MOL_CM2_TO_MOL_M2
        self.fg = FARADAY * self.gamma  # A m⁻² per unit fraction rate
        self.k_i = self.fg * c.n / tau  # current per unit face flux F
        self.area = area_m2
        self.levels = np.array([0.0, float(c.n)])
        self.nernst = c.reversible
        self.kin = None
        self._cap_moves = False  # the rate cap follows ks (dparams, films.FilmLawBlock's)
        if not self.nernst:
            span = films._Span(1.0 / (f * self.t_scale), prog.ends() + (prog.E_start,))
            kin = surface._KineticFilm(model, span, fields=2, grid=(h, xc),
                                       eta_margin=surface.MARCUS_ETA_ROUND)  # fmt: skip
            if c.marcus:
                eta = surface._marcus_eta_max(model, span, np.zeros(1))
                films._clamp_marcus(kin, eta + surface.MARCUS_ETA_ROUND)
            if not prog.jumps():  # the rate cap (films.FilmLawBlock); an array
                cap = np.log(films.RATE_CAP_T / (self.t_scale * c.ks_s))
                kin.cap = np.atleast_1d(np.clip(cap, 0.0, EXP_CAP))
                self._cap_moves = bool(0.0 < cap < EXP_CAP)
            self.kin = kin
        self.size = self.cells
        self.names = tuple(f"theta[{i}]" for i in range(self.cells))
        self.pattern = solution.BlockPattern.build(zz=(self._row, self._col))
        self._leg = None  # (t0, t1, slope) of the leg `breakpoints` was last asked for

    # ------------------------------------------------------------------ the law
    def theta_N(self, E: float) -> tuple[float, float, float]:
        """θ_N, θ_N' and θ_N'' (V⁻¹, V⁻²) of the Nernst fraction at E (floats, no overflow)."""
        x = self.nf * (E - self.E0)
        if x >= 0:
            e = math.exp(-x)
            th, rest = 1.0 / (1.0 + e), e / (1.0 + e)
        else:
            e = math.exp(x)
            th, rest = e / (1.0 + e), 1.0 / (1.0 + e)
        d1 = self.nf * th * rest
        return th, d1, self.nf * d1 * (rest - th)

    def face(self, E: float, u0: float, th: float, d1: float) -> tuple[float, float, float]:
        """(F, ∂F/∂u0, ∂F/∂E at fixed u0): F the oxidised state's flux into the film per Γ/τ
        at the electrode potential E, u0 = θ0 − θ_N(E), th = θ_N(E), d1 = θ_N'(E)."""
        law, g0 = self.law, self.g0
        d_n = law.d_at(th)
        d_u = d_n * math.exp(-law.L * u0)  # D(θ0)
        if self.kin is None:
            # θ_s = θ_N; ∂ψ(θ_N; u0)/∂θ_N = D(θ0) − D(θ_N)
            return -g0 * law.psi_at(d_n, u0), -g0 * d_u, -g0 * (d_u - d_n) * d1
        ox, red, dox, dred = self.kin.factors(E)
        B, dB = float(ox[0, 0] + red[0, 0]), float(dox[0, 0] + dred[0, 0])
        a, d_a = law.face_root(d_n, g0, u0, B)
        den = g0 * d_a + B
        da_du0 = g0 * d_u / den
        da_dE = (g0 * (d_u - d_a) * d1 - a * dB) / den
        return -B * a, -B * da_du0, -dB * a - B * da_dE

    def _u0(self, z: np.ndarray, th: float) -> float:
        """θ0 − θ_N(E) of cell 0, th = θ_N(E)."""
        return float(z[0]) - th

    # --------------------------------------------------------------- the states
    def theta(self, z: np.ndarray) -> np.ndarray:
        """θ per cell, for z (size,) or (size, n)."""
        return np.asarray(z, float)

    def charge_forms(self, z: np.ndarray) -> np.ndarray:
        """The film's charge per FΓ in the two forms of surface._z_forms (2, n): n·ΣV·θ and
        −n·ΣV·(1 − θ), for states z (size, n)."""
        ox = np.tensordot(self.vol, self.theta(z), axes=([0], [0]))
        return np.stack([self.n * ox, -self.n * (self.vol.sum() - ox)])

    # ------------------------------------------------------------- frozen interface
    def initial(self, E_start: float, c_bulk: np.ndarray) -> np.ndarray:
        """A uniform film at θ_N(E_start)."""
        return np.full(self.cells, self.theta_N(float(E_start))[0])

    def atol(self) -> np.ndarray:
        """films.FILM_ATOL on every fraction."""
        return np.full(self.size, films.FILM_ATOL)

    def scales(self, area_m2: float, t_scale: float, D_min: float | None) -> tuple[float, float]:
        """No dissolved scale; the thin film's peak per electron (films.FilmLawBlock's)."""
        return 0.0, self.n_max * FARADAY * area_m2 * self.gamma * self.n_max / t_scale

    def electrons(self, z):
        """Γ·n·ΣV·θ (mol e⁻ m⁻², anodic = +F·d/dt) for z (size,) or (size, n)."""
        return self.gamma * self.n * np.tensordot(self.vol, self.theta(z), axes=([0], [0]))

    def breakpoints(self, t0, t1, E0, slope) -> tuple[np.ndarray, np.ndarray]:
        """surface._step_pieces on a sweep leg (films.FilmLawBlock's rule); a hold is not
        split and has no step limit. The leg is remembered (the deviation form's σ)."""
        self._leg = (float(t0), float(t1), float(slope))
        if slope == 0 or not t1 > t0:
            return np.zeros(0), np.array([np.inf])
        pieces = surface._step_pieces(self.model, t0, t1, E0, slope)
        return np.array([q[0] for q in pieces[1:]]), np.array([q[2] for q in pieces])

    def content(self, z: np.ndarray) -> dict:
        """θ of each cell by name, and the film's mean θ (ΣV·θ/ΣV)."""
        th = self.theta(z)
        out = {name: th[i] for i, name in enumerate(self.names[: self.cells])}
        out["mean.theta"] = np.tensordot(self.vol, th, axes=([0], [0])) / self.vol.sum()
        return out

    def current(self, t, E, c0, z) -> tuple[float, float]:
        """(i A m⁻², ∂i/∂E_eff): the electrode-side flux, the Kirchhoff root's call."""
        E = float(E)
        th, d1, _ = self.theta_N(E)
        F, Fu, FE = self.face(E, self._u0(np.asarray(z, float), th), th, d1)
        return self.k_i * F, self.k_i * (FE - Fu * d1)

    def evaluate(self, t, E, c0, z, out, jac: bool) -> None:
        """dθ/dt = A·ψ(θ_N; θ − θ_N) + inj·F (A·1 = 0), the current k_i·F; with jac the exact
        partials (A·diag(D(θ)) and the face's cell-0 term)."""
        E = float(E)
        th, d1, _ = self.theta_N(E)
        d_n = self.law.d_at(th)
        phi, d_cells = self.law.cells(d_n, z - th)
        F, Fu, FE = self.face(E, float(z[0]) - th, th, d1)
        dz = self.A @ phi
        dz[0] += self.inject * F
        out.dz[:] = dz
        out.current = self.k_i * F
        if not jac:
            return
        np.multiply(self._a_vals, d_cells[self._col], out=out.zz)
        out.zz[self._i00] += self.inject * Fu
        dFdE = FE - Fu * d1  # ∂F/∂E at fixed θ0 (ψ's offset θ_N(E) cancels in A·ψ)
        out.dz_dE[:] = 0.0
        out.dz_dE[0] = self.inject * dFdE
        out.dcur_dz[:] = 0.0
        out.dcur_dz[0] = self.k_i * Fu
        out.dcur_dE = self.k_i * dFdE

    # ------------------------------------------------------------- sensitivities
    def _sens_want(self, keys) -> dict:
        """q → attr of the fit keys this block owns: `ET1.E0`, `ET1.ks` and `ET1.alpha`
        (kinetic face, Butler–Volmer for α), `S.Gamma`, `S.tau_film`. Not `S.tau_ratio`:
        r moves the grid and the law (the fit differences it)."""
        c = self.model.couples[0]
        kinetic = self.kin is not None
        names = {"ET1.E0": "E0", "S.Gamma": "Gamma", "S.tau_film": "tau"}
        if kinetic:
            names["ET1.ks"] = "ks"
            if not c.marcus:
                names["ET1.alpha"] = "alpha"
        return {q: names[key] for q, key in enumerate(keys) if key in names}

    def _parts(self, t, E: float, z: np.ndarray):
        """(A·ψ (cells,), F, ∂F/∂B at fixed u0 or None, B, the factors' exponent args) at
        (E, z): A·ψ of the evaluated form, the face flux F = −B·a; with a kinetic face
        g0·ψ(θ_N; a) + B·a = g0·ψ(θ_N; u0) gives ∂a/∂B = −a/(g0·D(θ_s) + B), so
        ∂F/∂B = −a·g0·D(θ_s)/(g0·D(θ_s) + B)."""
        law, g0 = self.law, self.g0
        th, d1, _ = self.theta_N(E)
        if isinstance(self, DeviationTransportFilmBlock):
            th_r = self.theta_N(float(z[-1]))[0]
            phi = law.cells(law.d_at(th_r), z[:-1])[0]
            u0 = float(z[0]) + th_r - th
        else:
            phi = law.cells(law.d_at(th), z - th)[0]
            u0 = float(z[0]) - th
        F = self.face(E, u0, th, d1)[0]
        if self.kin is None:
            return self.A @ phi, F, None, 0.0
        ox, red, _, _ = self.kin.factors(E)
        B = float(ox[0, 0] + red[0, 0])
        a, d_a = law.face_root(law.d_at(th), g0, u0, B)
        return self.A @ phi, F, -a * g0 * d_a / (g0 * d_a + B), B

    def dparams(self, t, E, c0, z, out) -> bool:
        """∂dz/∂p and ∂i/∂p for the film's fit keys (_sens_want), both forms here (another
        subclass owns none: False). E⁰ enters only through E − E⁰ (θ_N, the factors), and
        in deviation form through e_r − E⁰ beside an ė invariant under a common shift:
        ∂/∂E⁰ = −(∂/∂E + ∂/∂e_r) at fixed z, read off the evaluated Jacobian. k_s, α, τ
        reach the face through B (k_s: B/k_s, 0 above a cap that follows k_s; α: −arg·B,
        0 above the cap; τ: κ = k_s·τ, B/τ); τ also scales A, the injection and the
        current per face flux (1/τ each); Γ only the current (i/Γ)."""
        if type(self) not in TRANSPORT_SENS:
            return False
        want = self._sens_want(out.keys)
        if not want:
            return False
        E = float(E)
        z = np.asarray(z, float)
        m, tau = self.cells, self.tau
        a_phi, F, dF_dB, B = self._parts(t, E, z)
        terms = None
        for q, attr in want.items():
            dz = np.zeros(self.size)
            cur = 0.0
            if attr == "Gamma":
                cur = self.k_i * F / self.model.Gamma_mol_cm2
            elif attr == "E0":
                if terms is None:
                    terms = solution.BoundaryTerms(self.pattern, self.size)
                    self.evaluate(t, E, c0, z, terms, True)
                dz = -terms.dz_dE.copy()
                cur = -terms.dcur_dE
                if isinstance(self, DeviationTransportFilmBlock):  # the e_r column
                    dz -= terms.zz[self._nb : self._nb + m + 1]
                    cur -= terms.dcur_dz[m]
            else:
                dB = 0.0
                if attr == "tau":
                    dz[:m] = -a_phi / tau
                    dz[0] -= self.inject * F / tau
                    cur = -self.k_i * F / tau
                    dB = B / tau
                elif dF_dB is not None:
                    c = self.model.couples[0]
                    arg = self.nf * (E - self.E0)
                    a_ox, a_red = self.kin.exps[0](np.atleast_1d(arg))
                    over = bool(np.max(np.maximum(a_ox, a_red)) > self.kin.cap[0])
                    if attr == "ks" and not (over and self._cap_moves):
                        dB = B / c.ks_s
                    elif attr == "alpha" and not over:
                        dB = -arg * B
                if dF_dB is not None:
                    dz[0] += self.inject * dF_dB * dB
                    cur += self.k_i * dF_dB * dB
            out.dz[q] = dz
            out.current[q] = cur
        return True

    def charge_dparam(self, z: np.ndarray, key: str) -> np.ndarray | None:
        """∂charge_forms(z)[0]/∂key at fixed states (films.FilmLawBlock.charge_dparam): E⁰
        in deviation form only, θ = u + θ_N(e_r): −n·ΣV·θ_N'(e_r)."""
        if type(self) is not DeviationTransportFilmBlock or key != "ET1.E0":
            return None
        vs = float(self.vol.sum())
        e_r = np.atleast_1d(np.asarray(z, float)[-1])
        return np.array([-self.n * vs * self.theta_N(float(e))[1] for e in e_r])

    def rebuild(self) -> films.FilmRebuild:
        """solution.simulate's `sens_block`: films.FilmRebuild, the grid frozen."""
        return films.FilmRebuild(self)


class DeviationTransportFilmBlock(TransportFilmBlock):
    """A D(θ) film in deviation form (module docstring): z = (u, e_r), θ = u + θ_N(e_r),
        du/dt = A·ψ(θ_N(e_r); u) + inj·F − θ_N'(e_r)·ė,  ė = σ(t) + (E − e_r)/τ_r,
    τ_r = films.DEVIATION_TAU·t_scale, σ the slope of the leg `breakpoints` last named (or
    the leg holding t). The solver's rtol falls on the lag u (≈ w·θ_N' on a thin film), not
    on fractions near 1: the absolute block was measured up to 3.1e-5 of i_p off for a
    thin fast film at R_u 0, this form ≤ 9.4e-7 (target 3e-6 of i_p at R_u = 0).
    Behind R_u, E is the core's E_eff."""

    def __init__(self, model: SurfaceModel, area_m2: float, wave: Waveform | Programme,
                 geometry: films.FilmGeometry | None = None, refine: float = 1.0,
                 t_grid: float | None = None):  # fmt: skip
        super().__init__(model, area_m2, wave, geometry, refine, t_grid)
        m = self.cells
        self.size = m + 1
        self.names = self.names + ("E_ref",)
        self.tau_r = films.DEVIATION_TAU * self.t_scale
        col = np.arange(m + 1)
        self._nb = self._row.size
        self.pattern = solution.BlockPattern.build(
            zz=(np.concatenate([self._row, col]), np.concatenate([self._col, np.full(m + 1, m)]))
        )

    def _slope(self, t: float) -> float:
        """The programme's slope at t (films.DeviationFilmBlock._slope)."""
        if self._leg is not None and self._leg[0] <= t <= self._leg[1]:
            return self._leg[2]
        k = int(np.clip(np.searchsorted(self.legs[:, 0], t, side="right") - 1, 0,
                        len(self.legs) - 1))  # fmt: skip
        return float(self.legs[k, 3])

    def _u0(self, z: np.ndarray, th: float) -> float:
        """θ0 − θ_N(E) = u0 + θ_N(e_r) − θ_N(E)."""
        return float(z[0]) + (self.theta_N(float(z[-1]))[0] - th)

    def theta(self, z: np.ndarray) -> np.ndarray:
        """θ = u + θ_N(e_r) per cell, for z (size,) or (size, n)."""
        z = np.asarray(z, float)
        th_r = expit(self.nf * (z[-1] - self.E0))
        return z[:-1] + (th_r if z.ndim == 1 else th_r[None, :])

    def initial(self, E_start: float, c_bulk: np.ndarray) -> np.ndarray:
        """u = 0 and e_r = E_start."""
        return np.concatenate([np.zeros(self.cells), [float(E_start)]])

    def atol(self) -> np.ndarray:
        """films.FILM_ATOL on u, films.DEVIATION_ATOL_V on e_r."""
        return np.concatenate([np.full(self.cells, films.FILM_ATOL), [films.DEVIATION_ATOL_V]])

    def content(self, z: np.ndarray) -> dict:
        """The absolute block's content of θ, and E_ref."""
        out = super().content(z)
        out["E_ref"] = np.asarray(z, float)[-1]
        return out

    def evaluate(self, t, E, c0, z, out, jac: bool) -> None:
        """du/dt and ė (class docstring); with jac the chain rule through θ = u + θ_N(e_r)."""
        m, law = self.cells, self.law
        E = float(E)
        e = float(z[-1])
        th_r, dr1, dr2 = self.theta_N(e)
        u = z[:-1]
        d_r = law.d_at(th_r)
        phi, d_cells = law.cells(d_r, u)  # ψ(θ_r; u), D(θ_r + u)
        th, d1, _ = self.theta_N(E)
        F, Fu, FE = self.face(E, float(u[0]) + (th_r - th), th, d1)
        rate = self._slope(float(t)) + (E - e) / self.tau_r
        dz = self.A @ phi - dr1 * rate
        dz[0] += self.inject * F
        out.dz[:m] = dz
        out.dz[m] = rate
        out.current = self.k_i * F
        if not jac:
            return
        zz = out.zz
        np.multiply(self._a_vals, d_cells[self._col], out=zz[: self._nb])
        zz[self._i00] += self.inject * Fu
        dFdE = FE - Fu * d1
        # e_r column: ∂ψ(θ_r; u_i)/∂e_r = (D(θ_r + u_i) − D(θ_r))·θ_r'; the face's u0 moves
        # with θ_r; −θ_r'·ė differentiates to −θ_r''·ė + θ_r'/τ_r
        col = self.A @ ((d_cells - d_r) * dr1) - dr2 * rate + dr1 / self.tau_r
        col[0] += self.inject * Fu * dr1
        zz[self._nb : self._nb + m] = col
        zz[self._nb + m] = -1.0 / self.tau_r
        out.dz_dE[:m] = -dr1 / self.tau_r
        out.dz_dE[0] += self.inject * dFdE
        out.dz_dE[m] = 1.0 / self.tau_r
        out.dcur_dz[:] = 0.0
        out.dcur_dz[0] = self.k_i * Fu
        out.dcur_dz[m] = self.k_i * Fu * dr1
        out.dcur_dE = self.k_i * dFdE


# the classes whose dparams answer the film's keys (a subclass elsewhere owns none)
TRANSPORT_SENS = (TransportFilmBlock, DeviationTransportFilmBlock)


# ------------------------------------------------------------------ class table
def form(model: SurfaceModel, wave: Waveform | Programme) -> str:
    """'dev' or 'abs' by the route table: a sweep in deviation form, at R_u 0 and behind
    R_u, Nernst face included (unlike the two-field r = 1 blocks, the one-field form is no
    cost trap there); a kinetic face slower than films.DEVIATION_MIN_KT and a programme with
    holds or jumps in absolute form. Not C_dl-aware, unlike films.form (whose k-field
    deviation form costs ×2-12 on a Nernst face behind R_u at C_dl 0, so it goes absolute
    there): this block was measured in deviation form on those rows (≤ 36 k RHS) and is
    left as built."""
    prog = as_programme(wave)
    if not (all(leg[3] != 0 for leg in prog.legs) and not prog.jumps()):
        return "abs"
    if not model.reversible:
        f = FARADAY / (GAS_CONSTANT * model.T_K)
        t_scale = 1.0 / (f * max(abs(leg[3]) for leg in prog.legs))
        if max(c.ks_s for c in model.couples) * t_scale < films.DEVIATION_MIN_KT:
            return "abs"
    return "dev"


def make_transport_film_block(model: SurfaceModel, area_m2: float, wave: Waveform | Programme,
                              Cdl_F: float = 0.0, geometry: films.FilmGeometry | None = None,
                              refine: float = 1.0,
                              t_grid: float | None = None) -> TransportFilmBlock:  # fmt: skip
    """The block in the form `form` gives (Cdl_F is accepted for films.make_film_block's
    signature; no D(θ) class is held). `refine` and `t_grid` as
    films.programme_grid gives them on a programme (films.make_film_block dispatches here
    for tau_ratio ≠ 1)."""
    cls = DeviationTransportFilmBlock if form(model, wave) == "dev" else TransportFilmBlock
    return cls(model, area_m2, wave, geometry, refine, t_grid)


FORM_NOTE = {
    "dev": "deviation from θ_N(E_ref), one field (DeviationTransportFilmBlock)",
    "abs": "absolute θ, one field (TransportFilmBlock)",
}
CORE_PATH = "core (D(θ) film block)"


def simulate(
    model: SurfaceModel,
    area_m2: float,
    wave: Waveform | Programme,
    t_eval: np.ndarray | None = None,
    Cdl_F: float = 0.0,
    numerics: Numerics | None = None,
    average: bool = True,
    block: TransportFilmBlock | None = None,
    series: SeriesElement | None = None,
    *,
    resistance: SeriesResistance | None = None,
    R_p_ohm: float = math.inf,
) -> surface.SurfaceResult:
    """One run of a D(θ) film through the core: films.simulate, which picks the block by
    make_transport_film_block on films.grid_for's grid (or takes `block`) and names its
    form (films.form_note), in surface.simulate's convention (on a sweep with `average` the
    faradaic current is the interval average from the states). `series`, `resistance` and
    `R_p_ohm`: films.simulate's (a CPE's ladder behind R_u; an R_u law reading e.g.
    "mean.theta" and R_p)."""
    if model.tau_ratio == 1:
        raise ValueError("transport_films.simulate takes a D(θ) film (tau_ratio ≠ 1)")
    return films.simulate(model, area_m2, wave, t_eval=t_eval, Cdl_F=Cdl_F, numerics=numerics,
                          average=average, block=block, series=series, resistance=resistance,
                          R_p_ohm=R_p_ohm)  # fmt: skip
