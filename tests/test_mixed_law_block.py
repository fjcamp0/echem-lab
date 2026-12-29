"""mixed.LawLayerBlock, the mixed model's layer on the core's layer block
(layers.SurfaceLayerBlock) with exchanges and dissolutions per site.

Cases, called R1, R2, R4, R9, R11 in the test names and comments:
- R1 (Langmuir): no exchange, a spectator solution: the layer alone (layers.simulate);
- R2: Γ → 1e-16 with exchanges: the solution model alone;
- R4: the earlier block (`_OldLayerBlock`, the former mixed.LayerBlock, kept here only as
  this reference) on the existing mixed cases;
- R9: mass and charge balance with dissolution, from the scheme's own volumes;
- R11: the block's Jacobian against finite differences (solution.check_block), with
  uptake, release and dissolution, on one site and on a dispersion's sites, and on the
  laws the block also serves (Frumkin, square, Marcus).
Plus the pure-refactor guard of SurfaceLayerBlock._fill and the start rule per site.
"""

import math
from dataclasses import replace

import numpy as np
import pytest

from echemlab import layers, mixed, rates, solution, surface
from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.mixed import Dissolution, Exchange, LawLayerBlock, MixedModel
from echemlab.params import Electrode, Numerics, Waveform
from echemlab.programme import Leg, Programme
from echemlab.surface import (
    FARADAY,
    GAS_CONSTANT,
    MOL_CM2_TO_MOL_M2,
    SurfaceCouple,
    SurfaceModel,
    SurfaceSquare,
)

AREA_MM2 = 78.5
AREA = AREA_MM2 * 1e-6
EL = Electrode(area_mm2=AREA_MM2)
FAR = 2.5  # V: a solution couple out of reach
STRICT = Numerics(rtol=1e-10)


def _wave(v=0.1, lo=-0.3, hi=0.3, **kw):
    """CV lo → hi → lo."""
    return Waveform("CV", E_start=lo, E_vertex=hi, scan_rate_V_s=v, **kw)


def _pq(c_P=0.0, c_Q=0.0):
    """P ⇌ Q far out of the window: P only takes or gives what the layer exchanges."""
    return MechanismSpec("P", (SpeciesSpec("P", 1e-5, c_P), SpeciesSpec("Q", 1e-5, c_Q)),
                         (ElectronTransfer("Q", "P", FAR, 1, None),))  # fmt: skip


def _lang(ks=50.0, gamma=1e-10, E0=0.0, **kw):
    """One Butler–Volmer couple."""
    return SurfaceModel(couples=(SurfaceCouple(E0=E0, ks_s=ks),), Gamma_mol_cm2=gamma, **kw)


def _chain(gamma=3e-10):
    """Two kinetic couples, n = 1 and n = 2."""
    return SurfaceModel(couples=(SurfaceCouple(E0=-0.1, ks_s=30.0),
                                 SurfaceCouple(E0=0.12, ks_s=10.0, n=2)),
                        Gamma_mol_cm2=gamma)  # fmt: skip


def _med(**kw):
    """The Med scheme (KISSA): Med⁰(s) ⇌ Med⁺(aq) + e⁻, Med⁺ ⇌ Med²⁺ + e⁻."""
    return mixed.med_model(0.35, 2e-10, 7.5e-10, 100.0, 1.0, 1e7, 6.6e-6, 0.5, 0.44, 5e-3, **kw)


def _med_solid():
    """Med⁰(s) ⇌ Med⁺(ads) + e⁻, Med⁺ released, Med⁰ dissolving at 5 µM (test_mixed)."""
    sol = MechanismSpec(
        "Med(aq)",
        (SpeciesSpec("Med", 6.9e-6, 0.0), SpeciesSpec("Med+", 6.6e-6, 0.0),
         SpeciesSpec("Med2+", 6.6e-6, 0.0)),
        (ElectronTransfer("Med+", "Med", 0.21, 1, 5e-3),
         ElectronTransfer("Med2+", "Med+", 0.415, 1, 5e-3)),
    )  # fmt: skip
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.17, ks_s=5.0),), Gamma_mol_cm2=1e-9)
    xs = (Exchange(1, "Med+", 0.0, 0.05), Dissolution(0, "Med", 1e-2, S0_mM=5e-3))
    return MixedModel(sol, lay, xs)


# ---------------------------------------------------------------- R4's reference
def _unique_pairs(rows, cols):
    """(rows, cols) without repeated positions, sorted, as int arrays."""
    if not len(rows):
        return np.zeros(0, int), np.zeros(0, int)
    pos = np.unique(np.stack([np.asarray(rows, int), np.asarray(cols, int)]), axis=1)
    return pos[0], pos[1]


class _OldLayerBlock(solution.BlockBase):
    """The former mixed.LayerBlock (since deleted), the reference of R4: states Γ_j
    in mol m⁻².

    One flux channel per exchange, then per dissolution, each into its species, weighted by
    L_j (the electrons removed to reach S_j from S0, the block's reference state). The
    Jacobian blocks are computed dense (m ≤ a few states) and gathered onto the pattern.
    """

    def __init__(self, model: mixed.MixedModel, area_m2: float):
        self.m = model
        lay = model.surface
        self.f = FARADAY / (GAS_CONSTANT * lay.T_K)
        self.size = len(lay.couples) + 1
        self.names = tuple(f"S{j}" for j in range(self.size))
        self.species = [s.name for s in model.solution.species]
        self.gamma_T = lay.Gamma_mol_cm2 * MOL_CM2_TO_MOL_M2
        gm = model.Gamma_max_mol_cm2
        self.gmax = None if gm is None else gm * MOL_CM2_TO_MOL_M2
        self.g_ref = self.gmax or self.gamma_T
        self.area = area_m2
        self.cp = [
            (mixed.REVERSIBLE_KS_S if c.reversible else c.ks_s, c.alpha, c.n * self.f, c.E0, c.n)
            for c in lay.couples
        ]
        self.ex = [(x.state, self.species.index(x.species), x.k_ads_M_s * mixed.M_PER_MOL_M3,
                    x.k_des_s) for x in model.exchanges
                   if not isinstance(x, mixed.Dissolution)]  # fmt: skip
        # (state, species index, k_dis m/s, S₀ mol/m³ (= mM), reprecipitate)
        self.dis = [(x.state, self.species.index(x.species), x.k_dis_cm_s * 1e-2,
                     x.saturation_mM(), x.reprecipitate) for x in model.exchanges
                    if isinstance(x, mixed.Dissolution)]  # fmt: skip
        self.g_eps = mixed.DISSOLUTION_GATE * self.g_ref
        self.levels = np.concatenate([[0.0], np.cumsum([c[4] for c in self.cp])])  # L_j
        m = self.size
        zz = [[], []]
        for j in range(len(self.cp)):  # S_j ⇌ S_{j+1}
            for r in (j, j + 1):
                zz[0] += [r, r]
                zz[1] += [j, j + 1]
        states = [s for s, *_ in self.ex] + [d[0] for d in self.dis]
        zc, fz, fc = [[], []], [[], []], [[], []]
        for q, s in enumerate(states):
            cols = list(range(m)) if q < len(self.ex) and self.gmax is not None else [s]
            zz[0] += [s] * len(cols)
            zz[1] += cols
            fz[0] += [q] * len(cols)
            fz[1] += cols
            zc[0].append(s)
            zc[1].append(q)
            fc[0].append(q)
            fc[1].append(q)
        species = [i for _, i, *_ in self.ex] + [d[1] for d in self.dis]
        self.pattern = solution.BlockPattern.build(
            species, self.levels[states], _unique_pairs(*zz), _unique_pairs(*zc),
            _unique_pairs(*fz), _unique_pairs(*fc),
        )  # fmt: skip

    def initial(self, E_start: float, c_bulk: np.ndarray) -> np.ndarray:
        """The layer's Nernst split at E_start (surface._nernst_fractions), except that a
        state exchanging with a species absent from the bulk starts empty (its share goes
        to the others in their Nernst proportions): with k_des ≫ 1 it would be drained in
        ~1/k_des anyway, and KISSA's Med runs start with all Med⁰. With no state left the
        split is kept."""
        p = surface._nernst_fractions(self.m.surface, np.array([E_start]))[0].copy()
        # a dissolving solid is not emptied: it is there to dissolve
        empty = {s for s, i, _, _ in self.ex if c_bulk[i] == 0} - {d[0] for d in self.dis}
        keep = [j for j in range(self.size) if j not in empty]
        if empty and keep and p[keep].sum() > 0:
            p[list(empty)] = 0.0
            p /= p.sum()
        return self.gamma_T * p

    def atol(self) -> np.ndarray:
        """mixed.GAMMA_ATOL of the reference amount for every state."""
        return np.full(self.size, mixed.GAMMA_ATOL * self.g_ref)

    def scales(self, area_m2: float, t_scale: float, D_min: float | None) -> tuple[float, float]:
        """(c, i) scales: the layer dissolved over the diffusion length √(D_min·t/n_max), and
        a reversible layer peak per electron, n_max·F·A·Γ·n_max/t (≥ its n²F²AvΓ/4RT on a
        sweep, t = RT/(F·v)); no c scale without species."""
        n_max = max(c[4] for c in self.cp)
        rate = n_max / t_scale  # s⁻¹: n_max·f·v on a sweep
        c = 0.0 if D_min is None else self.gamma_T / math.sqrt(D_min / rate)
        return c, n_max * FARADAY * area_m2 * self.gamma_T * rate

    def electrons(self, z: np.ndarray):
        """Σ L_j·Γ_j (mol e⁻ m⁻²): electrons removed from S0; z (m,) or (m, n)."""
        return self.levels @ np.asarray(z)

    def _dissolution(self, c0: np.ndarray, z: np.ndarray):
        """(state, r, dr/dΓ_state, dr/dc_i(0)) per dissolution; r leaves the surface."""
        return [(s, *rates.dissolution(k, csat, c0[i], z[s], self.g_eps, rep))
                for s, i, k, csat, rep in self.dis]  # fmt: skip

    def _couple(self, j: int, E: float, z: np.ndarray):
        """(v, ∂v/∂Γ_j, ∂v/∂Γ_{j+1}, ∂v/∂E) of S_j → S_{j+1} + n e⁻, mol m⁻² s⁻¹."""
        ks, a, nf, E0, _ = self.cp[j]
        fo, fr, d_o, d_r = rates.butler_volmer(E, E0, a, nf)
        dv_E = ks * (d_o * z[j] - d_r * z[j + 1])
        return ks * (fo * z[j] - fr * z[j + 1]), ks * fo, -ks * fr, dv_E

    def current(self, t, E, c0, z) -> tuple[float, float]:
        """The couples' current (A m⁻²) and its E_eff-derivative."""
        cur = dcur = 0.0
        for j in range(len(self.cp)):
            v, _, _, dv_E = self._couple(j, E, z)
            q = self.cp[j][4] * FARADAY
            cur += q * v
            dcur += q * dv_E
        return cur, dcur

    def evaluate(self, t, E, c0, z, out, jac: bool) -> None:
        """Rates, fluxes (per channel), current (A m⁻²) and Jacobian at (E_eff, c(0), Γ)."""
        m, k, n_ex = self.size, len(self.pattern.species), len(self.ex)
        dz = np.zeros(m)
        flux = np.zeros(k)
        if jac:
            dz_dz, dz_dc, dz_dE = np.zeros((m, m)), np.zeros((m, k)), np.zeros(m)
            dflux_dz, dflux_dc = np.zeros((k, m)), np.zeros((k, k))
            dcur_dz, dcur_dE = np.zeros(m), 0.0
        cur = 0.0
        for j in range(len(self.cp)):
            v, dv_a, dv_b, dv_E = self._couple(j, E, z)
            dz[j] -= v
            dz[j + 1] += v
            q = self.cp[j][4] * FARADAY
            cur += q * v
            if jac:
                for row, sign in ((j, -1.0), (j + 1, 1.0)):
                    dz_dz[row, j] += sign * dv_a
                    dz_dz[row, j + 1] += sign * dv_b
                    dz_dE[row] += sign * dv_E
                dcur_dz[j] += q * dv_a
                dcur_dz[j + 1] += q * dv_b
                dcur_dE += q * dv_E
        free = 1.0 if self.gmax is None else self.gmax - float(z.sum())
        for q, (s, i, kads, kdes) in enumerate(self.ex):
            up, d_c, d_free, d_g = rates.langmuir_exchange(kads, kdes, c0[i], free, z[s])
            dz[s] += up  # into the surface
            flux[q] -= up
            if jac:
                d_z = np.zeros(m)
                if self.gmax is not None:
                    d_z -= d_free  # free = Γ_max - ΣΓ
                d_z[s] += d_g
                dz_dc[s, q] += d_c
                dz_dz[s] += d_z
                dflux_dc[q, q] -= d_c
                dflux_dz[q] -= d_z
        for d, (s, r, dr_dz, dr_dc) in enumerate(self._dissolution(c0, z)):
            q = n_ex + d
            dz[s] -= r
            flux[q] += r
            if jac:
                dz_dz[s, s] -= dr_dz
                dz_dc[s, q] -= dr_dc
                dflux_dz[q, s] += dr_dz
                dflux_dc[q, q] += dr_dc
        out.dz[:] = dz
        out.flux[:] = flux
        out.current = cur
        if jac:
            p = self.pattern
            out.zz[:] = dz_dz[p.zz]
            out.zc[:] = dz_dc[p.zc]
            out.fz[:] = dflux_dz[p.fz]
            out.fc[:] = dflux_dc[p.fc]
            out.dz_dE[:] = dz_dE
            out.dflux_dE[:] = 0.0
            out.dcur_dz[:] = dcur_dz
            out.dcur_dc[:] = 0.0
            out.dcur_dE = dcur_dE


def _old_run(model: MixedModel, w: Waveform, t: np.ndarray, cdl: float = 0.0):
    """mixed.simulate's ramp path on the old block: (averaged total current, Γ (t, j))."""
    spec = replace(model.solution, Ru_ohm=float(model.Ru_ohm))
    sim = solution.simulate(spec, EL, w, t_eval=t, Cdl_F=cdl,
                            boundary=_OldLayerBlock(model, AREA), charge=True)  # fmt: skip
    return mixed._averaged(sim, w)[0], sim.boundary_states


def _no_solution(*names):
    """Species that only receive what the layer exchanges: no transfers, empty bulk."""
    return MechanismSpec("spectators", tuple(SpeciesSpec(n, 1e-5, 0.0) for n in names), ())


# ---------------------------------------------------------------- R1 (Langmuir)
@pytest.mark.parametrize(
    "lay, R, cdl, num, tol",
    [
        # Normal: the absolute block's error ~ k_s·t_scale·rtol, the layer's rows at
        # MIXED_LAYER_RTOL (measured 5.1e-8 at k_s 50 s⁻¹ against the deviation form of
        # the layer alone; 4.4e-6 at the core's rtol)
        (_lang(), 0.0, 0.0, Numerics(), 1e-6),
        (_lang(), 0.0, 0.0, STRICT, 1e-6),  # measured 5.1e-8
        (_lang(), 200.0, 1e-6, Numerics(), 1e-6),  # 1.6e-7
        pytest.param(_chain(), 0.0, 0.0, STRICT, 1e-6, marks=pytest.mark.slow),
        pytest.param(_chain(), 150.0, 1e-6, Numerics(), 1e-6, marks=pytest.mark.slow),  # 1.2e-7
    ],
)
def test_r1_no_exchange_is_the_layer_alone(lay, R, cdl, num, tol):
    """R1, Langmuir: a spectator solution and no exchange, so the mixed run is the
    layer alone (layers.simulate, same R_u and C_dl), averaged current against averaged
    current, to `tol` of i_p."""
    w = _wave()
    r = mixed.simulate(MixedModel(_pq(), lay, Ru_ohm=R), EL, w, Cdl_F=cdl, numerics=num)
    ref = layers.simulate(replace(lay, Ru_ohm=R), AREA, w, t_eval=r.time, Cdl_F=cdl,
                          numerics=num).current  # fmt: skip
    assert np.max(np.abs(r.current - ref)) <= tol * np.max(np.abs(ref))


@pytest.mark.parametrize("ks, measured", [(50.0, 5.1e-8), (1e3, 1.2e-6)])
def test_j3_on_a_fast_mixed_layer(ks, measured):
    """The mixed layer's rows at MIXED_LAYER_RTOL (1e-10) bring a Langmuir layer at default
    Numerics within 1e-5 of i_p of the layer alone (R1's reference, the deviation form)
    at k_s 50 and 1e3 s⁻¹: 4.4e-6 and 4.6e-5 at the core's rtol, `measured` now.
    k_s ≳ 1e4 s⁻¹ stays out (manual 12.2)."""
    lay, w = _lang(ks=ks), _wave()
    r = mixed.simulate(MixedModel(_pq(), lay), EL, w)
    ref = layers.simulate(lay, AREA, w, t_eval=r.time).current
    assert np.max(np.abs(r.current - ref)) <= 1e-5 * np.max(np.abs(ref))
    assert np.max(np.abs(r.current - ref)) <= 3 * measured * np.max(np.abs(ref))


@pytest.mark.parametrize("R", [0.0, 200.0])
def test_the_layer_rows_take_the_mixed_layer_rtol(R):
    """LawLayerBlock.rtol() is MIXED_LAYER_RTOL with and without R_u, with and without a
    channel (the core's 1e-8 at R_u 0 and OHMIC_LAYER_RTOL 1e-9 behind R_u before)."""
    w = _wave()
    for xs in ((), (Exchange(1, "P", 0.0, 2.0),)):
        blk = LawLayerBlock(MixedModel(_pq(), _lang(), xs, Ru_ohm=R), AREA, w)
        assert blk.rtol() == mixed.MIXED_LAYER_RTOL == 1e-10


# ---------------------------------------------------------------- R2
@pytest.mark.parametrize("R", [0.0, 200.0])
def test_r2_gamma_to_zero_with_exchanges_is_the_solution_model(R):
    """R2: Γ = 1e-16 mol cm⁻² (Γ_max 2e-16) taking up and releasing the solution's
    Red: the native solution model alone, same R_u and C_dl, to 1e-4 of i_p (the
    existing tolerance of test_gamma_to_zero_is_the_solution_model)."""
    sol = MechanismSpec("E", (SpeciesSpec("Ox", 1e-5, 0.0), SpeciesSpec("Red", 1e-5, 0.2)),
                        (ElectronTransfer("Ox", "Red", 0.0, 1, 1e-2),))  # fmt: skip
    xs = (Exchange(0, "Red", 1e4, 1.0), Exchange(1, "Ox", 0.0, 5.0))
    m = MixedModel(sol, _lang(gamma=1e-16), xs, Gamma_max_mol_cm2=2e-16, Ru_ohm=R)
    w = _wave(0.1, -0.4, 0.4)
    r = mixed.simulate(m, EL, w, Cdl_F=2e-6, average=False)
    ref = solution.simulate(replace(sol, Ru_ohm=R), EL, w, t_eval=r.time, Cdl_F=2e-6).current
    assert np.max(np.abs(r.current - ref)) < 1e-4 * np.max(np.abs(ref))


# ---------------------------------------------------------------- R4
_R4_CASES = {
    "kissa-med": (_med(), _wave(0.1, 0.0, 0.8), 0.0),
    "kissa-med-ru": (_med(Ru_ohm=260.0), _wave(0.1, 0.0, 0.8), 1e-6),
    "uptake": (MixedModel(_pq(c_P=0.05), _lang(), (Exchange(0, "P", 1e4, 0.1),),
                          Gamma_max_mol_cm2=2e-10), _wave(), 0.0),  # fmt: skip
    "release": (MixedModel(_pq(), _lang(), (Exchange(1, "P", 0.0, 2.0),)), _wave(), 0.0),
    "dissolution": (MixedModel(_pq(), _lang(ks=20.0, gamma=1e-9),
                               (Dissolution(0, "P", 1e-3, S0_mM=5e-3),)), _wave(), 0.0),
    "reprecipitation": (MixedModel(_pq(), _lang(ks=20.0, gamma=1e-9),
                                   (Dissolution(1, "P", 1e-3, S0_mM=5e-3, reprecipitate=True),
                                    Exchange(0, "Q", 0.0, 0.5))), _wave(), 0.0),
    "chain-release-ru": (MixedModel(_pq(), _chain(1e-10), (Exchange(2, "P", 0.0, 1.0),),
                                    Ru_ohm=100.0), _wave(), 1e-7),
}  # fmt: skip


@pytest.mark.parametrize("name", sorted(_R4_CASES))
def test_r4_the_new_block_is_the_old_one(name):
    """R4: the existing mixed cases (KISSA Med with and without R_u, uptake, release,
    dissolution, reprecipitation, a chain behind R_u) on LawLayerBlock against the
    former LayerBlock, same output times: the total current to 1e-5 of i_p (measured
    ≤ 4e-6, the new block's rate cap, step pieces and rtol behind R_u) and Γ_j to 1e-6 of
    its largest (measured ≤ 2.5e-8)."""
    model, w, cdl = _R4_CASES[name]
    r = mixed.simulate(model, EL, w, Cdl_F=cdl)
    cur, gam = _old_run(model, w, r.time, cdl)
    assert np.max(np.abs(r.current - cur)) <= 1e-5 * np.max(np.abs(cur))
    assert np.max(np.abs(r.gamma - gam)) <= 1e-6 * np.max(np.abs(gam))


# ---------------------------------------------------------------- R9
_LEVELS = {"Med": 0.0, "Med+": 1.0, "Med2+": 2.0, "P": 0.0, "Q": 3.0}


def _uptake_and_dissolution():
    """A chain taking up P into S0 (Γ_max 2Γ_T) and dissolving its S2 into Q (level 3)."""
    xs = (Exchange(0, "P", 1e4, 0.1), Dissolution(2, "Q", 1e-3, S0_mM=2e-3))
    sol = MechanismSpec("spectators", (SpeciesSpec("P", 1e-5, 0.05), SpeciesSpec("Q", 1e-5)), ())
    return MixedModel(sol, _chain(1e-10), xs, Gamma_max_mol_cm2=2e-10)


@pytest.mark.parametrize("which, R", [("med", 0.0), ("med", 260.0), ("uptake", 0.0)])
def test_r9_mass_and_charge_balance_with_dissolution(which, R):
    """R9: Σ_i ∫c_i dV (the scheme's node volumes, plus what leaked into the held far
    node) + Σ_j Γ_j is constant, and the faradaic charge q_F is F·A·Δ(Σ_j L_j·Γ_j +
    Σ_i L_i·∫c_i dV) (L the electrons removed from the reduced state), both to 1e-8 of
    the material, on a run through both waves with release, uptake and dissolution.
    Without the leak the balance closes to ~2e-6 only, old block and new alike."""
    model = _med_solid() if which == "med" else _uptake_and_dissolution()
    model = replace(model, Ru_ohm=R)
    w = _wave(0.1, -0.1, 0.6) if which == "med" else _wave(0.1, -0.4, 0.4)
    blk = LawLayerBlock(model, AREA, w)
    spec = replace(model.solution, Ru_ohm=R)
    sim = solution.simulate(spec, EL, w, boundary=blk, charge=True)
    vol, gf = solution._metric(sim.x)  # the scheme's volumes and face factors (box1Y)
    sp = model.solution.species
    gam = blk.amounts(sim.boundary_states)

    def out(i):
        """What species i has lost into the held far node (bulk 0): ∫D·gf·c_{n-2} dt, the
        semi-infinite grid's own leak (~1e-6 of the material here), trapezoid in time."""
        c = sim.profiles[sp[i].name]
        rate = sp[i].D_cm2_s * 1e-4 * gf[-1] * (c[:, -2] - c[:, -1])
        return np.concatenate([[0.0], np.cumsum(0.5 * (rate[1:] + rate[:-1]) * np.diff(sim.time))])

    # mM = mol m⁻³ against volumes in m: mol m⁻²
    held = [sim.profiles[x.name] @ vol + out(i) for i, x in enumerate(sp)]
    total = sum(held) + gam.sum(axis=1)
    g0 = total[0]
    assert np.max(np.abs(total - g0)) <= 1e-8 * g0
    lev = np.asarray(blk.law.N, float)
    e = gam @ lev + sum(_LEVELS[x.name] * h for x, h in zip(sp, held))
    q = FARADAY * AREA * (e - e[0])
    assert np.max(np.abs(q)) > 0.1 * FARADAY * AREA * g0  # charge did pass
    qf = sim.charge_at(sim.time)[0]
    assert np.max(np.abs(qf - q)) <= 1e-8 * FARADAY * AREA * g0
    # the channels did act (not a vacuous balance): Q and Med(aq) come only from the solid
    # (Med(aq) also from Med⁺ reduced in solution), and the uptake fills the layer past Γ_T
    if which == "med":
        assert gam[-1, 0] < 0.9 * gam[0, 0]
        assert held[0][-1] > 0.05 * g0
    else:
        assert held[1][-1] > 0.05 * blk.gamma  # dissolved into Q
        assert gam.sum(axis=1).max() > 1.05 * blk.gamma  # took up P past Γ_T


# ---------------------------------------------------------------- R11
def _sol3():
    """Ox/Red in solution with Ox in the bulk, and two spectators P, Q."""
    return MechanismSpec(
        "sol",
        (SpeciesSpec("Ox", 1e-5, 0.5), SpeciesSpec("Red", 1e-5), SpeciesSpec("P", 8e-6),
         SpeciesSpec("Q", 8e-6)),
        (ElectronTransfer("Ox", "Red", 0.3, 1, 1e-2),),
    )  # fmt: skip


def _r11_blocks():
    """(name, block, gate scale) for the Jacobian checks: every exchange kind, one site and
    a dispersion's sites, and the Frumkin, square and Marcus laws (built directly as
    blocks, without going through MixedModel.validate)."""
    sol = _sol3()
    xs = (Exchange(0, "P", 1e3, 5.0), Exchange(2, "Red", 0.0, 2.0),
          Dissolution(1, "Q", 1e-3, S0_mM=0.3))  # fmt: skip
    yield (
        "chain-uptake",
        LawLayerBlock(MixedModel(sol, _chain(1e-10), xs, Gamma_max_mol_cm2=3e-10), AREA, _wave()),
    )
    henry = (Exchange(1, "P", 0.0, 2.0),
             Dissolution(0, "Q", 1e-3, S0_mM=0.3, reprecipitate=True))  # fmt: skip
    yield "henry-reprecipitate", LawLayerBlock(MixedModel(sol, _lang(), henry), AREA, _wave())
    up = (Exchange(0, "P", 1e4, 0.1), Exchange(1, "Red", 1e3, 1.0),
          Dissolution(1, "Q", 1e-3, S0_mM=0.3))  # fmt: skip
    disp = _lang(sigma_E0_V=0.03)
    yield "dispersion", LawLayerBlock(MixedModel(sol, disp, up, Gamma_max_mol_cm2=2e-10),
                                      AREA, _wave())  # fmt: skip
    for name, lay in (("frumkin-g1", _lang(beta=1.0)),
                      ("marcus", SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=50.0,
                                                                     lambda_eV=0.8),),
                                              Gamma_mol_cm2=1e-10))):  # fmt: skip
        yield name, LawLayerBlock(MixedModel(sol, lay, up, Gamma_max_mol_cm2=2e-10), AREA,
                                  _wave())  # fmt: skip
    sq = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=20.0),), Gamma_mol_cm2=1e-10,
                      square=SurfaceSquare(ks_s=20.0, kH_ox=1e9, kH_red=1e10))  # fmt: skip
    sqx = (Exchange(3, "P", 1e3, 1.0), Dissolution(2, "Q", 1e-3, S0_mM=0.3))
    # channels sharing a species from states of different levels, interleaved kinds
    shared = (Exchange(2, "P", 0.0, 3.0), Dissolution(0, "P", 1e-3, S0_mM=0.3),
              Exchange(1, "P", 1e3, 0.5), Dissolution(1, "Q", 1e-3, S0_mM=0.3))  # fmt: skip
    yield (
        "shared-species",
        LawLayerBlock(
            MixedModel(sol, _chain(1e-10), shared, Gamma_max_mol_cm2=3e-10), AREA, _wave()
        ),
    )
    yield "square", LawLayerBlock(MixedModel(sol, sq, sqx, Gamma_max_mol_cm2=2e-10), AREA,
                                  _wave())  # fmt: skip


R11 = {name: blk for name, blk in _r11_blocks()}


@pytest.mark.parametrize("name", sorted(R11))
def test_r11_jacobian_is_finite_differences(name):
    """R11: solution.check_block at four potentials (two past the rate cap; the
    Marcus table's inside), states perturbed off the start and an empty and a partial
    dissolution gate: Jacobian = central differences (1e-6 rel.), nothing outside the
    pattern, the current identity with the channels' electrons, current() = evaluate."""
    blk = R11[name]
    rng = np.random.default_rng(3)
    ns = len(blk.species)
    eps = blk.g_eps / blk.gamma
    z0 = blk.initial(0.0, np.array([0.5, 0.0, 0.0, 0.0]))
    solid = np.concatenate([blk._base + s for s, *_ in blk.dis]) if blk.dis else []
    for E in (-0.15, 0.25, 2.4, -2.4):
        if name == "marcus":
            E = max(min(E, 0.29), -0.29)  # inside the table (FD across a clamp: no slope)
        # the solid's amount: off the gate (random), empty (0), inside it, above it; Q
        # (the dissolved species) under- and, for the reprecipitating solid, supersaturated
        for gate in (None, 0.0, 0.5, 3.0):
            for c_q in (0.1, 0.6):
                z = z0 * (1 + 0.3 * rng.uniform(-1, 1, z0.shape)) + 1e-3 * rng.uniform(0, 1)
                h_z = np.full(blk.size, 1e-6)
                if gate is not None:
                    z[solid] = gate * eps
                    h_z[solid] = 1e-4 * eps  # gate-scale steps on the solid only
                c0 = rng.uniform(0.1, 1.0, ns)
                c0[blk.species.index("Q")] = c_q  # S₀ 0.3 mM
                err = solution.check_block(blk, 0.0, E, c0, z, h_z=h_z)
                _r11_asserts(err, E, gate)


def _r11_asserts(err, E, gate):
    """The contract gates of R11."""
    assert err["jacobian"] <= 1e-6, (E, gate, err)
    assert err["outside"] <= 1e-9, (E, gate, err)
    assert err["identity"] <= 1e-8, (E, gate, err)
    assert err["current"] <= 1e-12, (E, gate, err)


# ---------------------------------------------------------------- the block itself
def test_fill_is_the_law_part_and_no_exchange_is_the_layer_block():
    """The split: SurfaceLayerBlock.evaluate is its _fill; with no exchange
    LawLayerBlock has the layer block's pattern, rates, current and partials exactly (a
    chain, a dispersion, the square: the small-float and the vector fills)."""
    w = _wave()
    sq = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=20.0),), Gamma_mol_cm2=1e-10,
                      square=SurfaceSquare(ks_s=20.0, kH_ox=1e9, kH_red=1e10))  # fmt: skip
    for lay in (_chain(), _lang(sigma_E0_V=0.03), sq, _lang(beta=1.0)):
        a = layers.SurfaceLayerBlock(lay, AREA, w)
        b = LawLayerBlock(MixedModel(_pq(), lay), AREA, w)
        assert a._n_zz == len(a.pattern.zz[0]) == len(b.pattern.zz[0])
        np.testing.assert_array_equal(a.pattern.zz[0], b.pattern.zz[0])
        np.testing.assert_array_equal(a.pattern.zz[1], b.pattern.zz[1])
        z = a.initial(-0.05, np.zeros(0)) * 1.1
        for jac in (False, True):
            ta = solution.BoundaryTerms(a.pattern, a.size)
            tb = solution.BoundaryTerms(b.pattern, b.size)
            a.evaluate(0.0, 0.02, np.zeros(0), z, ta, jac)
            b.evaluate(0.0, 0.02, np.zeros(2), z, tb, jac)
            for k in ("dz", "zz", "dz_dE", "dcur_dz"):
                np.testing.assert_array_equal(getattr(ta, k), getattr(tb, k))
            assert ta.current == tb.current and ta.dcur_dE == tb.dcur_dE


def test_sites_carry_their_share_of_the_exchange():
    """A dispersion's sites (σ 30 mV, n sites, weights w_s): at equal fractions on every
    site the uptake flux and each site's rate are those of one site (Σw = 1: each class
    has the capacity w_s·Γ_max and its own free sites); a release flux reads each site's
    own amount."""
    one = LawLayerBlock(MixedModel(_pq(), _lang(), (Exchange(0, "P", 1e4, 0.1),),
                                   Gamma_max_mol_cm2=2e-10), AREA, _wave())  # fmt: skip
    many = LawLayerBlock(MixedModel(_pq(), _lang(sigma_E0_V=0.03), (Exchange(0, "P", 1e4, 0.1),),
                                    Gamma_max_mol_cm2=2e-10), AREA, _wave())  # fmt: skip
    assert many.ns >= surface.MIN_DISPERSION_NODES
    assert np.sum(many._w) == pytest.approx(1.0, rel=1e-12)
    c0 = np.array([0.05, 0.0])
    x = np.array([0.3, 0.6])
    law = LawLayerBlock(MixedModel(_pq(), _lang(sigma_E0_V=0.03)), AREA, _wave())
    t1 = solution.dense_terms(one, 0.0, -0.5, c0, x)
    tm = solution.dense_terms(many, 0.0, -0.5, c0, np.tile(x, many.ns))
    tl = solution.dense_terms(law, 0.0, -0.5, c0, np.tile(x, many.ns))  # the law alone
    assert tm.flux[0] == pytest.approx(t1.flux[0], rel=1e-9)
    up = 1e4 * 1e-3 * 0.05 * (2.0 - 0.9) - 0.1 * 0.3  # k_ads·c·(ρ − Σx) − k_des·x, s⁻¹
    np.testing.assert_allclose((tm.dz - tl.dz)[0::2], up, rtol=1e-9)
    np.testing.assert_allclose((tm.dz - tl.dz)[1::2], 0.0, atol=1e-9 * up)
    assert t1.flux[0] == pytest.approx(-up * one.gamma, rel=1e-12)
    rel = LawLayerBlock(MixedModel(_pq(), _lang(sigma_E0_V=0.03), (Exchange(1, "P", 0.0, 2.0),)),
                        AREA, _wave())  # fmt: skip
    z = np.zeros(rel.size)
    z[1::2] = np.linspace(0.0, 1.0, rel.ns)
    t = solution.dense_terms(rel, 0.0, -0.5, np.zeros(2), z)
    assert t.flux[0] == pytest.approx(2.0 * rel.gamma * float(rel._w @ z[1::2]), rel=1e-12)


def test_start_empties_an_exchanged_state_site_by_site():
    """_emptied_start: a release of S1 to a species absent from the bulk starts every site
    with S1 empty and the site full of S0 (each site sums to 1, so the layer holds Γ_T); a
    dissolving solid is kept; a species in the bulk leaves the split alone; the film's
    start (FilmBlock.initial) is the one-site rule."""
    w = _wave(0.1, 0.05, 0.4)  # E_start above E0': the split favours S1
    lay = _lang(sigma_E0_V=0.03)
    blk = LawLayerBlock(MixedModel(_pq(), lay, (Exchange(1, "P", 0.0, 2.0),)), AREA, w)
    x = blk.initial(0.05, np.zeros(2)).reshape(blk.ns, 2)
    np.testing.assert_array_equal(x[:, 1], 0.0)
    np.testing.assert_allclose(x.sum(axis=1), 1.0, rtol=1e-15)
    assert blk.amounts(x.ravel()).sum() == pytest.approx(blk.gamma, rel=1e-12)
    kept = LawLayerBlock(MixedModel(_pq(c_P=0.1), lay, (Exchange(1, "P", 0.0, 2.0),)), AREA, w)
    np.testing.assert_allclose(kept.initial(0.05, np.array([0.1, 0.0])),
                               layers.SurfaceLayerBlock(lay, AREA, w).initial(0.05, None),
                               rtol=0, atol=0)  # fmt: skip
    solid = MixedModel(_pq(), _lang(), (Exchange(1, "P", 0.0, 2.0),
                                        Dissolution(1, "Q", 1e-3, S0_mM=0.3)))  # fmt: skip
    z = LawLayerBlock(solid, AREA, w).initial(0.05, np.zeros(2))
    assert z[1] > 0.5  # S1 dissolves too: not emptied
    film = MixedModel(_pq(), _lang(ks=math.inf, tau_film_s=0.5), (Exchange(1, "P", 0.0, 2.0),))
    fb = mixed.FilmBlock(film, AREA, w)
    y = fb.initial(0.05, np.zeros(2))[: fb.n_film].reshape(fb.n_st, fb.cells)
    np.testing.assert_allclose(y[0], fb.gamma_T, rtol=1e-15)
    np.testing.assert_array_equal(y[1], 0.0)


def test_programme_gamma_is_in_mol_per_m2():
    """The programme path reports Γ_j in mol m⁻² from the block's fractions
    (LawLayerBlock.amounts), as the ramp path: a CA of a layer with no exchange holds Γ_T
    throughout and ends on the step's side."""
    lay = _lang(gamma=2e-10)
    w = Waveform("CA", E_start=-0.3, E_step=0.3, duration_s=1.0)
    r = mixed.simulate(MixedModel(_pq(), lay), EL, w, t_eval=np.linspace(0.01, 1.0, 50))
    g = 2e-10 * MOL_CM2_TO_MOL_M2
    np.testing.assert_allclose(r.gamma.sum(axis=1), g, rtol=1e-9, atol=0)
    assert r.gamma[-1, 1] > 0.99 * g


def test_dissolution_per_site_closed_form():
    """A dispersion's sites dissolving S1 into Q (Γ_max = 2Γ_T, so
    Γ_ε = 1e-6·Γ_max), the sites' amounts spanning empty, partial and full gates: per site
    dz = −k·(S₀ − c)·g(Γ_T·x/Γ_ε)/Γ_T (smoothstep g, written out here) on S1 only, and the
    channel's flux Σ_s w_s·k·(S₀ − c)·g, independently of rates.dissolution."""
    lay = _lang(sigma_E0_V=0.03)
    x_ = (Dissolution(1, "Q", 1e-3, S0_mM=0.3),)
    blk = LawLayerBlock(MixedModel(_pq(), lay, x_, Gamma_max_mol_cm2=2e-10), AREA, _wave())
    law = LawLayerBlock(MixedModel(_pq(), lay), AREA, _wave())
    g_t, g_eps = blk.gamma, 1e-6 * 2e-10 * MOL_CM2_TO_MOL_M2
    assert blk.g_eps == pytest.approx(g_eps, rel=1e-15)
    u = np.linspace(-0.2, 1.5, blk.ns)  # Γ_T·x/Γ_ε per site: empty, partial, full
    z = np.zeros(blk.size)
    z[0::2] = 0.4
    z[1::2] = u * g_eps / g_t
    c = 0.1  # mM = mol m⁻³, below S₀
    gate = np.where(u <= 0, 0.0, np.where(u >= 1, 1.0, u * u * (3 - 2 * u)))
    r = 1e-5 * (0.3 - c) * gate  # k_dis m/s · mol m⁻³
    t = solution.dense_terms(blk, 0.0, -0.5, np.array([0.0, c]), z)
    tl = solution.dense_terms(law, 0.0, -0.5, np.array([0.0, c]), z)
    np.testing.assert_allclose((t.dz - tl.dz)[1::2], -r / g_t, rtol=1e-12, atol=0)
    np.testing.assert_array_equal((t.dz - tl.dz)[0::2], 0.0)
    assert t.flux[1] == pytest.approx(float(blk._w @ r), rel=1e-12)  # per species: Q
    assert list(blk.pattern.species) == [1] and list(blk.pattern.flux_electrons) == [1.0]


def test_fill_against_the_law_and_leaves_the_rest():
    """SurfaceLayerBlock._fill against the law's own dense terms
    (law.terms, independent of the per-transition fill), scattered onto the pattern; and it
    writes only dz, current, zz[:_n_zz], dz_dE, dcur_dz, dcur_dE (sentinels elsewhere stay)."""
    w = _wave()
    sq = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=20.0),), Gamma_mol_cm2=1e-10,
                      square=SurfaceSquare(ks_s=20.0, kH_ox=1e9, kH_red=1e10))  # fmt: skip
    for lay in (_chain(), _lang(sigma_E0_V=0.03), sq, _lang(beta=1.0)):
        a = layers.SurfaceLayerBlock(lay, AREA, w)
        z = a.initial(-0.05, None) * 1.1
        ref = a.law.terms(0.0, 0.02, None, z)
        p = solution.BlockPattern.build([0], [1.0], (np.concatenate([a.pattern.zz[0], [0]]),
                                        np.concatenate([a.pattern.zz[1], [0]])),
                                        ([0], [0]), ([0], [0]), ([0], [0]))  # fmt: skip
        for jac in (False, True):
            out = solution.BoundaryTerms(p, a.size)
            for k in ("zz", "zc", "fz", "fc", "flux", "dflux_dE", "dcur_dc"):
                getattr(out, k)[:] = 7.0
            a._fill(0.02, z, out, jac)
            np.testing.assert_allclose(
                out.dz, ref.dz, rtol=1e-12, atol=1e-12 * np.abs(ref.dz).max()
            )
            assert out.current == pytest.approx(a.fg * ref.current, rel=1e-12)
            assert out.zz[-1] == 7.0 and np.all(out.zc == 7.0) and np.all(out.fz == 7.0)
            assert np.all(out.fc == 7.0) and np.all(out.flux == 7.0)
            assert np.all(out.dflux_dE == 7.0) and np.all(out.dcur_dc == 7.0)
            if not jac:  # the rates only: the Jacobian buffer is untouched
                assert np.all(out.zz == 7.0)
            if jac:
                d_e = np.abs(ref.dz_dE).max()
                np.testing.assert_allclose(out.dz_dE, ref.dz_dE, rtol=1e-12, atol=1e-12 * d_e)
                assert out.dcur_dE == pytest.approx(a.fg * ref.dcur_dE, rel=1e-12)
                dense = np.zeros((a.size, a.size))
                np.add.at(dense, a.pattern.zz, out.zz[: a._n_zz])
                np.testing.assert_allclose(dense, ref.dz_dz, rtol=1e-12,
                                           atol=1e-12 * np.abs(ref.dz_dz).max())  # fmt: skip
                scale = a.fg * np.abs(ref.dcur_dz).max()
                np.testing.assert_allclose(out.dcur_dz, a.fg * ref.dcur_dz, rtol=1e-12,
                                           atol=1e-12 * scale)  # fmt: skip


def test_emptied_start_redistributes_in_proportion():
    """Three states, a dispersion's sites: emptying S1 gives its share
    to S0 and S2 in their own ratio, site by site; a site whose kept states hold nothing,
    and a model emptying every state, keep their split."""
    m = MixedModel(_pq(), _chain(1e-10), (Exchange(1, "P", 0.0, 2.0),))
    x = np.array([[0.2, 0.5, 0.3], [0.0, 1.0, 0.0], [0.6, 0.1, 0.3]])
    y = mixed._emptied_start(m, x, np.zeros(2))
    np.testing.assert_allclose(y[0], [0.4, 0.0, 0.6], rtol=1e-15)
    np.testing.assert_array_equal(y[1], x[1])  # nothing kept to give it to
    np.testing.assert_allclose(y[2], [2 / 3, 0.0, 1 / 3], rtol=1e-15)
    every = MixedModel(_pq(), _chain(1e-10), tuple(Exchange(j, "P", 0.0, 1.0) for j in range(3)))
    np.testing.assert_array_equal(mixed._emptied_start(every, x, np.zeros(2)), x)


def test_pulse_with_a_release():
    """A DPV of a mixed layer releasing S1 runs through the pulse
    branch on LawLayerBlock: with k_des 1e-9 s⁻¹ it is the run without exchange (to 1e-6
    of the largest datum; the run with a channel has no rate cap, so its steps differ:
    measured 7e-8), with 5 s⁻¹ the data move by more than 1 %."""
    from echemlab.params import Pulse

    w = Waveform("DPV", E_start=-0.3, pulse=Pulse(E_end=0.3, step_V=0.04, t_pulse_s=0.05,
                                                 t_base_s=0.2, pulse_V=0.05))  # fmt: skip
    base = mixed.simulate(MixedModel(_pq(), _lang(ks=20.0)), EL, w)
    slow = mixed.simulate(MixedModel(_pq(), _lang(ks=20.0), (Exchange(1, "P", 0.0, 1e-9),)), EL, w)
    fast = mixed.simulate(MixedModel(_pq(), _lang(ks=20.0), (Exchange(1, "P", 0.0, 5.0),)), EL, w)
    scale = np.max(np.abs(base.current))
    assert np.max(np.abs(slow.current - base.current)) <= 1e-6 * scale
    assert np.max(np.abs(fast.current - base.current)) > 1e-2 * scale


def test_no_rate_cap_against_competing_channels():
    """The layer block's rate cap (RATE_CAP_T/t_scale, 3.9e5 s⁻¹
    on a 1 µV/s ramp) slowed a couple that competes with a release at 1e7 s⁻¹ (93 % less
    turnover at 1.2 V). With a channel the couple runs uncapped, as the former block did: the
    layer's current at 1.2 V is F·Γ·k_s·(e^((1−α)fE)·x_0 − e^(−αfE)·x_1) to round-off.
    Without a channel the cap stays (layer-alone behaviour)."""
    w = _wave(1e-6, -0.2, 1.3)
    lay = _lang(ks=100.0)
    xs = (Exchange(0, "P", 1e10, 0.0), Exchange(1, "Q", 0.0, 1e7))
    blk = LawLayerBlock(MixedModel(_pq(), lay, xs, Gamma_max_mol_cm2=1e-10), AREA, w)
    x = np.array([0.5, 0.2])
    t = solution.dense_terms(blk, 0.0, 1.2, np.array([1.0, 0.0]), x)
    f = FARADAY / (GAS_CONSTANT * lay.T_K)
    R = 100.0 * (math.exp(0.5 * f * 1.2) * x[0] - math.exp(-0.5 * f * 1.2) * x[1])
    assert t.current == pytest.approx(FARADAY * blk.gamma * R, rel=1e-12)
    capped = LawLayerBlock(MixedModel(_pq(), lay), AREA, w)
    assert solution.dense_terms(capped, 0.0, 1.2, np.zeros(2), x).current < 1e-3 * t.current


def test_old_reference_block_is_gone_from_mixed():
    """mixed.LayerBlock no longer exists: every mixed layer runs on LawLayerBlock."""
    assert not hasattr(mixed, "LayerBlock") and "LayerBlock" not in mixed.__all__


# ---------------------------------------------------------------- the channel-scaled rate cap
def _wide(c_P=1e-6):
    """P, Q with Q/P reversible 3 V up: no solution current, and no stiff solution rate, in
    ±2.1 V (a kinetic couple there would run at k⁰·e^97: a stiff solution, not the layer)."""
    return MechanismSpec("P", (SpeciesSpec("P", 1e-5, c_P), SpeciesSpec("Q", 1e-5)),
                         (ElectronTransfer("Q", "P", 3.0, 1, None),))  # fmt: skip


def _fast_lay(**kw):
    """The fast couple: k_s 1e6 s⁻¹, Γ 1e-10 mol cm⁻², `kw` its n or α."""
    return SurfaceModel(couples=(SurfaceCouple(ks_s=1e6, **kw),), Gamma_mol_cm2=1e-10)


_WIDE_CHANNELS = {
    "release": (Exchange(1, "P", 0.0, 1.0),),
    "fast-release": (Exchange(0, "P", 0.0, 1e7),),
    "dissolution": (Dissolution(0, "P", 1e-3, S0_mM=5e-3),),
}


def _wide_grid(w):
    """The output times: 500 per volt of travel."""
    return np.linspace(0.0, surface.duration(w), int(500 * w.travel_V) + 1)


def test_the_cap_rises_with_the_fastest_channel(monkeypatch):
    """With a channel the layer block's cap (RATE_CAP_T/t_scale) stays unless
    CHANNEL_CAP_FACTOR times the fastest channel's rate is above it; never above EXP_CAP."""
    w = _wave(0.1, -2.0, 2.0)
    plain = layers.SurfaceLayerBlock(_fast_lay(), AREA, w)
    blk = LawLayerBlock(MixedModel(_wide(), _fast_lay(), (Exchange(1, "P", 0.0, 1.0),)), AREA, w)
    np.testing.assert_array_equal(blk.law.cap, plain.law.cap)
    # a dissolution at the gate's scale Γ_ε: k_dis·(S₀ + c)/Γ_ε, c the
    # layer over √(D·t_scale) (above the bulk's 1e-6 mM)
    dis = (Dissolution(0, "P", 1e-3, S0_mM=5e-3),)
    blk = LawLayerBlock(MixedModel(_wide(), _fast_lay(), dis), AREA, w)
    c = blk.gamma / math.sqrt(1e-9 * blk.t_scale)
    k = 1e-5 * (5e-3 + c) / (mixed.DISSOLUTION_GATE * blk.gamma)
    assert blk.law.cap[0] == pytest.approx(math.log(1e6 * k / 1e6))
    assert blk.law.cap[0] > plain.law.cap[0]
    blk = LawLayerBlock(MixedModel(_wide(), _fast_lay(), _WIDE_CHANNELS["fast-release"]), AREA, w)
    assert mixed.CHANNEL_CAP_FACTOR == 1e6
    want = math.log(1e6 * 1e7 / 1e6)
    assert blk.law.cap == pytest.approx([want], rel=1e-14) and want > plain.law.cap[0]
    assert blk._small[0][7] == pytest.approx(want, rel=1e-14)
    # an uptake: k_ads·c, c the largest bulk (1 mM = 1 mol m⁻³ against Γ_max over the
    # diffusion length, 0.13 mol m⁻³): 1e12 M⁻¹ s⁻¹ · 1e-3 M = 1e9 s⁻¹
    up = (Exchange(0, "P", 1e12, 0.0),)
    blk = LawLayerBlock(MixedModel(_wide(1.0), _fast_lay(), up, Gamma_max_mol_cm2=2e-10), AREA, w)
    assert blk.law.cap[0] == pytest.approx(math.log(1e6 * 1e9 / 1e6))
    # a fast release beside an uptake: c over the
    # release's diffusion length √(D/k_des) = 10 nm, Γ_max/1e-8 m = 200 mol m⁻³, so the
    # uptake runs at 1e10·1e-3·200 = 2e9 s⁻¹ (over √(D·t_scale): 0.12 mol m⁻³, 1.2e6 s⁻¹,
    # and the release's 1e7 would be the fastest)
    both = (Exchange(0, "P", 1e10, 0.0), Exchange(1, "P", 0.0, 1e7))
    blk = LawLayerBlock(MixedModel(_wide(), _fast_lay(), both, Gamma_max_mol_cm2=2e-10), AREA, w)
    assert blk.law.cap[0] == pytest.approx(math.log(1e6 * 2e9 / 1e6))
    # never above EXP_CAP (a factor large enough to saturate)
    monkeypatch.setattr(mixed, "CHANNEL_CAP_FACTOR", 1e40)
    blk = LawLayerBlock(MixedModel(_wide(), _fast_lay(), (Exchange(1, "P", 0.0, 1.0),)), AREA, w)
    assert blk.law.cap[0] == surface.EXP_CAP == blk._small[0][7]


def _wide_run(lay, xs, w, R, c_P=1e-6):
    """A mixed run on the fast-couple grid (C_dl 1 µF behind R_u: at C_dl 0 a solution couple
    far out is solution.py's documented stiff case, with or without a channel) and the
    layer alone on the same grid, R_u and C_dl; and the scale max(|i_ref|, i_p)."""
    cdl = 1e-6 if R else 0.0
    t = _wide_grid(w)
    r = mixed.simulate(MixedModel(_wide(c_P), lay, xs, Ru_ohm=R), EL, w, t_eval=t, Cdl_F=cdl)
    ref = layers.simulate(replace(lay, Ru_ohm=R), AREA, w, t_eval=t, Cdl_F=cdl).current
    n = lay.couples[0].n
    ip = n * n * FARADAY**2 * AREA * w.scan_rate_V_s * 1e-6 / (4 * GAS_CONSTANT * 298.15)
    return r, ref, max(np.max(np.abs(ref)), ip)


@pytest.mark.parametrize("ch", sorted(_WIDE_CHANNELS))
@pytest.mark.parametrize("kw", [{"n": 2}, {"alpha": 0.1}], ids=["n2", "alpha0.1"])
@pytest.mark.parametrize("window", [(1.9, 2.1), (-2.1, -1.9)], ids=["anodic", "cathodic"])
@pytest.mark.parametrize("R", [0.0, 200.0])
def test_a_fast_couple_held_two_volts_out_with_a_channel(ch, kw, window, R):
    """Holds 2 V past E⁰ (k_s 1e6, n 2 or α 0.1) on a mixed layer with a
    channel: uncapped the anodic α 0.1 hold with a dissolution took 64k
    evaluations (6.9 s; capped 404); with the channel-scaled cap every hold finishes in
    under 10k (the slowest, a cathodic fast release, ~6k) with the layer alone's current
    (measured ≤ 4e-9 of the scale; the channels pass no current here)."""
    w = Waveform("CV", *window, 0.1)
    r, ref, scale = _wide_run(_fast_lay(**kw), _WIDE_CHANNELS[ch], w, R)
    assert np.all(np.isfinite(r.current))
    assert np.max(np.abs(r.current - ref)) <= 1e-7 * scale
    assert r.metadata["integrator"]["nfev"] < 10_000


@pytest.mark.parametrize(
    "kw", [pytest.param({"n": 2}, marks=pytest.mark.slow), {"alpha": 0.1}], ids=["n2", "alpha0.1"]
)
def test_a_two_volt_cv_with_a_dissolution_finishes(kw):
    """±2 V at 0.1 V/s, k_s 1e6, R_u 0, a dissolution of the reduced state: uncapped
    both failed ('Required step size', the last piece); capped they finish, the
    layer dissolving (its peak 0.53 of the layer alone's) with no spike."""
    w = Waveform("CV", -2.0, 2.0, 0.1)
    r, ref, scale = _wide_run(_fast_lay(**kw), _WIDE_CHANNELS["dissolution"], w, 0.0)
    assert np.all(np.isfinite(r.current))
    assert 0.3 * scale < np.max(np.abs(r.current)) < 0.7 * scale
    # the forward (anodic) peak has the layer alone's sign and lies inside its wave: a
    # spike would sit far out (the run starts 2 V from E⁰), not at the layer's own peak
    half = len(r.current) // 2
    k, k_ref = np.argmax(np.abs(r.current[:half])), np.argmax(np.abs(ref[:half]))
    assert np.sign(r.current[k]) == np.sign(ref[k_ref])
    assert abs(k - k_ref) <= 0.02 * half


@pytest.mark.parametrize(
    "kw",
    [{}, pytest.param({"n": 2}, marks=pytest.mark.slow), {"alpha": 0.1}],
    ids=["n1", "n2", "alpha0.1"],
)
def test_a_two_volt_cv_behind_ru_with_a_channel_is_the_layer_alone(kw):
    """±2 V, k_s 1e6, behind 200 Ω (C_dl 1 µF), a release at 1e-9 s⁻¹ (the channel's own
    effect ≤ 1e-7): within 1e-5 of i_p of the layer alone (measured 5.7e-7, 8.6e-8, 2.1e-6)."""
    w = Waveform("CV", -2.0, 2.0, 0.1)
    r, ref, scale = _wide_run(_fast_lay(**kw), (Exchange(1, "P", 0.0, 1e-9),), w, 200.0)
    assert np.max(np.abs(r.current - ref)) <= 1e-5 * scale


def test_a_chain_with_a_channel_runs_uncapped():
    """S0/S1 at E⁰ +0.71 V, S1/S2 at −0.71 V (k_s 1e6), S2 released,
    held at 0 V for 1e5 s: capped per transition, the flux through the rare intermediate
    (x_1 5e-13) is k_cap·x_1, 1e6 times too small whatever the channel factor. A chain
    (more than one transition per site) with a channel runs uncapped, as the former block did;
    a single couple keeps the channel-scaled cap."""
    e0 = 0.709912196
    chain = SurfaceModel(couples=(SurfaceCouple(E0=e0, ks_s=1e6), SurfaceCouple(E0=-e0, ks_s=1e6)),
                         Gamma_mol_cm2=1e-10)  # fmt: skip
    prog = Programme((Leg(0.0, 1e5, 0.0, 0.0),), E_start=0.0)
    xs = (Exchange(2, "P", 0.0, 1.0),)
    blk = LawLayerBlock(MixedModel(_wide(), chain, xs), AREA, prog)
    assert np.all(blk.law.cap == surface.EXP_CAP)
    capped = layers.SurfaceLayerBlock(chain, AREA, prog)
    assert np.all(capped.law.cap < surface.EXP_CAP)
    z = np.array([1.0, 5e-13, 0.0])
    f = FARADAY / (GAS_CONSTANT * chain.T_K)
    # S1 → S2 at E = 0, 0.71 V past its E⁰: k_s·e^((1−α)·f·0.71), α 0.5, on x_1 (x_2 = 0)
    want = 1e6 * math.exp(0.5 * f * e0) * z[1]
    t = solution.dense_terms(blk, 0.0, 0.0, np.array([1e-6, 0.0]), z)
    assert t.dz[2] == pytest.approx(want, rel=1e-6)
    alone = LawLayerBlock(MixedModel(_wide(), chain), AREA, prog)  # no channel: capped
    assert solution.dense_terms(alone, 0.0, 0.0, np.zeros(2), z).dz[2] < 1e-3 * want
    # the kinetic square (two transitions on one site) with a channel: uncapped too
    sq = SurfaceModel(couples=(SurfaceCouple(E0=0.0, ks_s=1e6),), Gamma_mol_cm2=1e-10,
                      square=SurfaceSquare(ks_s=1e6, kH_ox=1e9, kH_red=1e10))  # fmt: skip
    blk = LawLayerBlock(MixedModel(_wide(), sq, (Exchange(3, "P", 0.0, 1.0),)), AREA, prog)
    assert blk.law.src.size > blk.ns and np.all(blk.law.cap == surface.EXP_CAP)
    assert np.all(layers.SurfaceLayerBlock(sq, AREA, prog).law.cap < surface.EXP_CAP)
