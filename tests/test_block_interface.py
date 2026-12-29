"""The frozen BoundaryBlock interface of echem-lab 2.0: contract checks on every block.

Every block in echemlab (the transfers' TransferBlock, mixed.LawLayerBlock,
mixed.FilmBlock), the test blocks of test_native_solver.py and an adapter of
surface._LayerLaw pass solution.check_block: analytic Jacobian = central differences, no
finite-difference entry outside the BlockPattern, the current identity
current = F·(∂electrons/∂z·dz + flux_electrons·flux), current() = evaluate's, and
∂i/∂E_eff ≥ 0. Closed forms: a layer alone (n_s = 0) against Laviron's
reversible CV; the adapter against _LayerLaw.terms()·FΓ. No literature value beyond the
Laviron 1979 peak formula, written out below.
"""

import math
from dataclasses import dataclass, replace

import numpy as np
import pytest
from _dense_block import DenseBlock
from test_native_solver import ButlerVolmerBlock, ExchangeBlock, NullBlock, SinkBlock
from test_ohmic_layer_speed import LAWS, _kin_layer, _kin_layer_wave

from echemlab import layers, rates, solution, surface
from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.mixed import Dissolution, Exchange, FilmBlock, LawLayerBlock, MixedModel
from echemlab.params import Electrode, Numerics, Waveform
from echemlab.surface import FARADAY, GAS_CONSTANT, SurfaceCouple, SurfaceModel

AREA_MM2 = 7.0
AREA = AREA_MM2 * 1e-6
EL = Electrode(area_mm2=AREA_MM2)
CV = Waveform("CV", E_start=-0.2, E_vertex=0.6, scan_rate_V_s=0.1)
NO_SOLUTION = MechanismSpec("no solution", (), ())  # n_s = 0: the block alone
# check_block bounds: measured worst 3.3e-9 (Jacobian), 0 (outside), 3.8e-13 (identity, Ridders),
# 0 (current()); the Jacobian bound is the central difference's own error.
JAC_TOL, OUTSIDE_TOL, IDENTITY_TOL, CURRENT_TOL = 1e-6, 1e-9, 1e-10, 1e-12


class LayerLawBlock(solution.BlockBase):
    """The surface._LayerLaw adapter as a BoundaryBlock (this adapter lives in the test).

    States are the law's absolute fractions (the block's own units); the current is F·Γ
    times the law's per-FΓ current; electrons(z) = Γ·Σ_sites w·Σ_j N_j·x_j, the electrons
    removed from the fully reduced site. No species: an empty BlockPattern apart from a
    dense ∂dz/∂z (this adapter keeps the dense block). rtol() is OHMIC_LAYER_RTOL behind
    R_u, the core's otherwise.
    """

    def __init__(self, model: SurfaceModel, wave: Waveform):
        self.law = surface._LayerLaw(model, wave)
        self.gamma = model.Gamma_mol_cm2 * surface.MOL_CM2_TO_MOL_M2
        self.size, self.names = self.law.size, self.law.names
        self.ohmic = model.Ru_ohm > 0
        r, c = np.meshgrid(np.arange(self.size), np.arange(self.size), indexing="ij")
        self.pattern = solution.BlockPattern.build(zz=(r.ravel(), c.ravel()))
        self.e_w = self.gamma * np.kron(self.law.weights, self.law.N)
        self.n_max = max(c_.n for c_ in model.couples)

    def initial(self, E_start, c_bulk):
        """The law's equilibrium fractions at E_start."""
        return self.law.initial(E_start)

    def atol(self):
        """The law's KINETIC_ATOL on every fraction."""
        return self.law.atol()

    def rtol(self):
        """OHMIC_LAYER_RTOL behind R_u, else the core's."""
        return surface.OHMIC_LAYER_RTOL if self.ohmic else None

    def scales(self, area_m2, t_scale, D_min):
        """No dissolved scale; the layer's reversible peak per electron."""
        rate = self.n_max / t_scale
        return 0.0, self.n_max * FARADAY * area_m2 * self.gamma * rate

    def electrons(self, z):
        """Γ·Σ w·N_j·x_j, for z (m,) or (m, n)."""
        return self.e_w @ np.asarray(z)

    def evaluate(self, t, E, c0, z, out, jac):
        """The law's rates (RHS) or terms (Jacobian), scaled to A m⁻²."""
        fg = FARADAY * self.gamma
        if not jac:
            dz, cur = self.law.rates(E, z)
            out.dz[:], out.current = dz, fg * cur
            return
        tm = self.law.terms(t, E, surface._NO_SPECIES, z)
        out.dz[:], out.current = tm.dz, fg * tm.current
        out.zz[:] = tm.dz_dz.ravel()
        out.dz_dE[:] = tm.dz_dE
        out.dcur_dz[:] = fg * tm.dcur_dz
        out.dcur_dE = fg * tm.dcur_dE

    def current(self, t, E, c0, z):
        """(i, ∂i/∂E_eff) from the law's terms."""
        tm = self.law.terms(t, E, surface._NO_SPECIES, z)
        fg = FARADAY * self.gamma
        return fg * tm.current, fg * tm.dcur_dE


def _sol(c=0.5, k0=1e-2, E0=0.3, marcus=False):
    """Ox/Red in solution (Ox in the bulk) and a product P, one transfer."""
    lam = 0.6 if marcus else None
    return MechanismSpec(
        "sol",
        (SpeciesSpec("Ox", 1e-5, c), SpeciesSpec("Red", 1e-5), SpeciesSpec("P", 8e-6)),
        (ElectronTransfer("Ox", "Red", E0, 1, k0, lambda_eV=lam),),
    )


def _chain(ks=20.0):
    """A two-couple surface chain S0 ⇌ S1 ⇌ S2 (n = 1, 2)."""
    return SurfaceModel(
        couples=(SurfaceCouple(E0=0.1, ks_s=ks), SurfaceCouple(E0=0.35, ks_s=ks, n=2)),
        Gamma_mol_cm2=1e-10,
    )


def _transfer(spec):
    """The TransferBlock solution.simulate builds for spec."""
    index = {s.name: i for i, s in enumerate(spec.species)}
    return solution.TransferBlock(spec.transfers, index, eta_max=100.0)


def _points(block, ns, rng, scale=1.0):
    """A few (E, c0, z) at which to check a block: inside and beyond the exponent cap."""
    z0 = block.initial(0.2, np.full(ns, 0.5))
    for E in (-0.15, 0.25, 2.4, -2.4):
        z = z0 * (1 + 0.3 * rng.uniform(-1, 1, z0.shape)) + scale * 1e-3 * rng.uniform(0, 1)
        yield E, rng.uniform(0.1, 1.0, ns), z


def _blocks():
    """(name, block, n_s, z step) for every block in echemlab and the test blocks."""
    g = 1e-6  # mol m⁻²: the layers' amounts
    sol = _sol()
    yield "transfer-BV", _transfer(sol), 3, None
    yield "transfer-Marcus", _transfer(_sol(marcus=True)), 3, None
    two = replace_transfers(sol)
    yield "transfer-two", _transfer(two), 3, None
    xs = (Exchange(1, "Ox", 1e3, 5.0), Exchange(2, "P", 0.0, 2.0),
          Dissolution(0, "Red", 1e-3, S0_mM=0.3))  # fmt: skip
    # LawLayerBlock's states are fractions of Γ_T: a z step of 1e-6
    yield "layer", LawLayerBlock(MixedModel(sol, _chain(), xs), AREA, CV), 3, 1e-6
    gm = MixedModel(sol, _chain(), xs[:2], Gamma_max_mol_cm2=2e-10)
    yield "layer-Gmax", LawLayerBlock(gm, AREA, CV), 3, 1e-6
    nernst = _chain(ks=math.inf).couples
    film_lay = SurfaceModel(couples=nernst, Gamma_mol_cm2=1e-10, tau_film_s=0.5)
    # two channels into P from states 2 and 1 (different electron counts), as test_7
    fx = (Exchange(2, "P", 0.0, 3.0), Dissolution(1, "Red", 1e-3, S0_mM=1.0),
          Exchange(1, "P", 0.0, 0.5))  # fmt: skip
    yield "film-nernst", FilmBlock(MixedModel(sol, film_lay, fx), AREA, CV), 3, 1e-6 * g
    kin = SurfaceModel(couples=_chain(ks=2.0).couples, Gamma_mol_cm2=1e-10, tau_film_s=0.5)
    yield "film-kinetic", FilmBlock(MixedModel(sol, kin, fx), AREA, CV), 3, 1e-6 * g
    yield "test-exchange", ExchangeBlock(ns=2), 2, 1e-12
    yield "test-butler-volmer", ButlerVolmerBlock(ns=2, k0=1e-5), 2, None
    yield "test-sink", SinkBlock(ns=2), 2, 1e-12
    yield "test-null", NullBlock(ns=2), 2, None
    for name in sorted(LAWS):
        yield f"layer-law-{name}", LayerLawBlock(LAWS[name], CV), 0, None
    # the node-0 Nernst block (an EE pair sharing Red, n 1 and 2), and the composite
    # the core builds when a caller's block shares node 0 with it
    # z step 1e-6: _points then gives the multipliers nonzero values (initial() is 0), so
    # the current identity and current() are checked off zero
    yield "nernst-EE", solution.NernstBlock([(0, 1, 0.3, 1), (1, 2, 0.1, 2)]), 3, 1e-6
    lay = LawLayerBlock(MixedModel(sol, _chain(), xs), AREA, CV)
    both = solution.NodeZeroBlock(lay, solution.NernstBlock([(0, 1, 0.3, 1)]))
    yield "layer+nernst", both, 3, 1e-6
    # a reversible layer as Nernst constraints (ln-content states, the pivot's u and
    # the other multipliers), a chain and a Frumkin couple; z step 1e-6 as above
    rev = _chain(ks=math.inf)
    yield "layer-reversible-chain", layers.ReversibleLayerBlock(rev, AREA, CV), 0, 1e-6
    frum = SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=math.inf),), Gamma_mol_cm2=1e-10,
                        lam=0.6, beta=0.3)  # fmt: skip
    yield "layer-reversible-frumkin", layers.ReversibleLayerBlock(frum, AREA, CV), 0, 1e-6


def replace_transfers(spec):
    """spec with a second transfer Red/P, so the incidence has two columns."""
    from dataclasses import replace

    extra = ElectronTransfer("Red", "P", -0.1, 2, 3e-3, alpha=0.4)
    return replace(spec, transfers=spec.transfers + (extra,))


BLOCKS = {name: (blk, ns, hz) for name, blk, ns, hz in _blocks()}


@pytest.mark.parametrize("name", sorted(BLOCKS))
def test_every_block_meets_the_contract(name):
    """check_block at four potentials (two past EXP_CAP): Jacobian = FD, nothing
    outside the pattern, the current identity, current() = evaluate (both to
    round-off), ∂i/∂E_eff ≥ 0 to round-off."""
    blk, ns, hz = BLOCKS[name]
    rng = np.random.default_rng(11)
    for E, c0, z in _points(blk, ns, rng, scale=0.0 if hz is None else hz * 1e6):
        if "marcus" in name.lower():
            E = max(min(E, 0.6), -0.6)  # inside the tables (FD across a clamp is not a slope)
        h_z = None if hz is None else np.full(blk.size, hz)
        err = solution.check_block(blk, 0.0, E, c0, z, h_z=h_z)
        assert err["jacobian"] <= JAC_TOL, (E, err)
        assert err["outside"] <= OUTSIDE_TOL, (E, err)
        assert err["identity"] <= IDENTITY_TOL, (E, err)
        assert err["current"] <= CURRENT_TOL, (E, err)
        assert err["dcur_dE"] <= 1e-12, (E, err)


@pytest.mark.parametrize("name", sorted(BLOCKS))
def test_frozen_defaults_of_every_block(name):
    """Every block: integer `algebraic`, all 0 but the Nernst rows' 2 (the
    multipliers, after the caller's states in the composite), electrons() takes (m,) and
    (m, n) alike, breakpoints on a constant leg give no times and max_step [inf], dparams
    gives nothing, content() names its entries."""
    blk, ns, _ = BLOCKS[name]
    assert blk.algebraic.dtype.kind == "i" and blk.algebraic.shape == (blk.size,)
    rows = {
        "nernst-EE": [2, 2],
        "layer+nernst": [0, 0, 0, 2],
        "layer-reversible-chain": [0, 0, 0, 2, 2],
        "layer-reversible-frumkin": [0, 0, 2],
    }
    assert list(blk.algebraic) == rows.get(name, [0] * blk.size)
    z = blk.initial(0.2, np.full(ns, 0.5))
    Z = np.stack([z, 0.5 * z, 2 * z], axis=1)
    many = np.asarray(blk.electrons(Z))
    assert many.shape == (3,)
    for k in range(3):
        assert many[k] == pytest.approx(float(blk.electrons(Z[:, k])), rel=1e-14, abs=1e-300)
    times, max_step = blk.breakpoints(0.0, 2.0, 0.3, 0.0)
    assert times.size == 0 and list(max_step) == [np.inf]
    out = solution.ParamTerms(("k",), blk.size, len(blk.pattern.species))
    assert blk.dparams(0.0, 0.2, np.full(ns, 0.5), z, out) is False
    assert isinstance(blk.content(z), dict)


def test_electrons_are_removed_on_oxidation():
    """An oxidising layer (all S0, E well above both E0'): its current is anodic (> 0) and
    its electrons grow at current/F, the sign the core's sampled rule relies on."""
    blk = LawLayerBlock(MixedModel(_sol(), _chain()), AREA, CV)
    z = np.array([1.0, 0.0, 0.0])
    t = solution.dense_terms(blk, 0.0, 0.8, np.zeros(3), z)
    de = blk.e_w @ t.dz
    assert t.current > 0 and de > 0
    assert t.current == pytest.approx(FARADAY * de, rel=1e-14)


def test_transfer_block_weights_solve_the_incidence():
    """TransferBlock: flux_electrons is the minimum-norm w with Iᵀw = -n (the earlier code's
    least squares on the flux-form current), exact at full column rank; a cycle whose
    electron counts close (1, 1, 2) has an exact w too and takes the flux form, one whose
    counts do not (1, 1, 1) keeps the rate form (flux_form False)."""
    tb = _transfer(replace_transfers(_sol()))
    w = tb.pattern.flux_electrons
    np.testing.assert_allclose(tb.incidence.T @ w, [-1.0, -2.0], rtol=0, atol=1e-14)
    np.testing.assert_allclose(w, np.linalg.pinv(tb.incidence.T) @ [-1.0, -2.0], atol=1e-14)
    assert tb.flux_form
    sol = _sol()
    more = (ElectronTransfer("Red", "P", 0.0, 1, 1e-3), ElectronTransfer("Ox", "P", 0.1, 2, 1e-3))
    cyc = MechanismSpec("cycle", sol.species, sol.transfers + more)
    assert _transfer(cyc).flux_form
    open_ = (more[0], replace(more[1], n=1))
    assert not _transfer(MechanismSpec("cycle", sol.species, sol.transfers + open_)).flux_form


def test_marcus_table_clamps_instead_of_raising():
    """Outside its table a Marcus law keeps its edge rates and zero slope: bounded,
    monotone, no ValueError (the earlier code raised there)."""
    table = rates.MarcusTable(0.6 * solution.F_RT, 50.0)
    nf = solution.F_RT
    inside = table.factors(50.0 / nf, 0.0, nf)
    for E in (3.0, 30.0):
        f_ox, f_red, d_ox, d_red = table.factors(E, 0.0, nf)
        assert (f_ox, f_red) == pytest.approx(inside[:2], rel=1e-12)
        assert d_ox == 0.0 and d_red == 0.0
    tb = _transfer(_sol(marcus=True))
    i_far, di = tb.current(0.0, 40.0, np.array([0.5, 0.5, 0.0]), np.zeros(0))
    assert math.isfinite(i_far) and di == 0.0


def test_layer_law_adapter_equals_terms_times_f_gamma():
    """The layer of test_ohmic_layer_speed.py (R_u = 0) through evaluate equals
    _LayerLaw.terms()·FΓ to round-off, RHS and Jacobian, for that file's layer and every law
    in its LAWS."""
    for name in sorted(LAWS) + ["kinetic_layer"]:
        model = replace_ru(_kin_layer()) if name == "kinetic_layer" else LAWS[name]
        blk = LayerLawBlock(model, CV)
        rng = np.random.default_rng(5)
        z = blk.initial(0.1, np.zeros(0)) * rng.uniform(0.9, 1.1, blk.size)
        fg = FARADAY * blk.gamma
        for E in (-0.15, 0.17, 0.4):
            tm = blk.law.terms(0.0, E, surface._NO_SPECIES, z)
            d = solution.dense_terms(blk, 0.0, E, np.zeros(0), z)
            np.testing.assert_array_equal(d.dz, tm.dz)
            np.testing.assert_array_equal(d.dz_dz, tm.dz_dz)
            assert d.current == fg * tm.current and d.dcur_dE == fg * tm.dcur_dE
            np.testing.assert_array_equal(d.dcur_dz, fg * tm.dcur_dz)
            rhs = solution.BoundaryTerms(blk.pattern, blk.size)
            blk.evaluate(0.0, E, np.zeros(0), z, rhs, False)
            np.testing.assert_allclose(rhs.dz, tm.dz, rtol=1e-12, atol=1e-12 * np.abs(tm.dz).max())
            assert rhs.current == pytest.approx(fg * tm.current, rel=1e-12, abs=1e-300)


def replace_ru(model, ru=0.0):
    """model at another R_u."""
    from dataclasses import replace

    return replace(model, Ru_ohm=ru)


def _laviron(E, lay: SurfaceModel, v: float):
    """Laviron 1979 reversible layer: i = n²F²vAΓ/(RT)·θ(1 - θ), θ = 1/(1 + e^(-nf(E-E0)))
    (anodic sweep; i_p = n²F²vAΓ/(4RT) at E0)."""
    c = lay.couples[0]
    f = FARADAY / (GAS_CONSTANT * lay.T_K)
    theta = 1.0 / (1.0 + np.exp(-c.n * f * (E - c.E0)))
    g = lay.Gamma_mol_cm2 * surface.MOL_CM2_TO_MOL_M2
    return c.n**2 * FARADAY * f * v * AREA * g * theta * (1 - theta)


def test_layer_alone_is_laviron():
    """n_s = 0 (no mesh, no species): a reversible layer (Butler–Volmer at REVERSIBLE_KS_S)
    through the core equals Laviron's closed form within 0.5 % of i_p (the fast-BV-against-
    Nernst tolerance) on both sweeps (measured 3.8e-4); its own current is the whole
    current."""
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.2),), Gamma_mol_cm2=1e-10)
    w = Waveform("CV", E_start=-0.1, E_vertex=0.5, scan_rate_V_s=0.1)
    blk = LawLayerBlock(MixedModel(NO_SOLUTION, lay), AREA, w)
    r = solution.simulate(NO_SOLUTION, EL, w, boundary=blk)
    assert r.x.size == 0 and r.profiles == {}
    sign = np.sign(surface._sweep_rate(w, r.time))
    ref = sign * _laviron(r.potential, lay, 0.1)
    ip = np.max(np.abs(ref))
    assert np.max(np.abs(r.current[1:] - ref[1:])) <= 5e-3 * ip
    np.testing.assert_array_equal(r.current_boundary[1:], r.current[1:])


def test_layer_alone_behind_ru_and_scales_without_species():
    """n_s = 0 behind R_u runs (u, z and q only; D_min None in scales), its charge is the
    layer's; scales take a step programme's t_scale (its shortest leg)."""
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.2, ks_s=50.0),), Gamma_mol_cm2=1e-10)
    w = Waveform("CV", E_start=-0.1, E_vertex=0.5, scan_rate_V_s=0.1)
    blk = LawLayerBlock(MixedModel(NO_SOLUTION, lay), AREA, w)
    c, i = blk.scales(AREA, 0.25, None)
    assert c == 0.0 and i > 0
    spec = MechanismSpec("no solution", (), (), Ru_ohm=500.0)
    r = solution.simulate(spec, EL, w, Cdl_F=1e-7, boundary=blk, charge=True)
    assert np.all(np.isfinite(r.current)) and r.potential_eff is not None
    q = r.charge_at(r.time)
    np.testing.assert_allclose(q[0], q[1], rtol=0, atol=1e-12)
    held = FARADAY * AREA * (blk.electrons(r.boundary_states.T) - blk.electrons(
        r.boundary_states[0]))  # fmt: skip
    np.testing.assert_allclose(q[1], held, rtol=0, atol=1e-9 * np.max(np.abs(held)))
    ca = Waveform("CA", E_step=0.4, duration_s=2.0)
    assert solution._time_scale(solution._programme(ca)) == 2.0
    assert solution._time_scale(solution._programme(w)) == pytest.approx(1 / (solution.F_RT * 0.1))


class _CoreRtolLayer(LayerLawBlock):
    """The surface-layer adapter with the core's rtol (rtol() None): the global-rtol comparison."""

    def rtol(self):
        """The core's."""
        return None


def test_block_rtol_runs_on_the_vendored_radau_with_a_vector_rtol():
    """A block that asks for its own rtol (layer behind 200 Ω, OHMIC_LAYER_RTOL 1e-9) runs
    on the vendored MassMatrixRadau with a vector rtol (once refused): the layer's rows at
    1e-9, the E_eff row (C_dl 1 µF) at the core's 1e-8. Acceptance: it matches a global-1e-9
    run on the block's rows, here within 5e-10 of the fractions (measured 1.3e-10), closer
    than a global-1e-8 run (7.7e-10). At C_dl = 0 every row is the block's, so the rtol is
    the scalar 1e-9, on the vendored copy too (a block with states: its Newton floor)."""
    wave = _kin_layer_wave(0.1)
    spec = MechanismSpec("no solution", (), (), Ru_ohm=200.0)
    blk = LayerLawBlock(_kin_layer(), wave)
    assert blk.rtol() == surface.OHMIC_LAYER_RTOL == 1e-9
    own = solution.simulate(spec, EL, wave, Cdl_F=1e-6, boundary=blk, _integrator="Radau")
    assert own.metadata["integrator"]["method"] == "MassMatrixRadau"
    glob = {rt: solution.simulate(spec, EL, wave, Cdl_F=1e-6, boundary=_CoreRtolLayer(_kin_layer(),
                                  wave), numerics=Numerics(rtol=rt, engine="native"),
                                  _integrator="Radau")
            for rt in (1e-8, 1e-9)}  # fmt: skip
    # a block with states runs the vendored copy for its Newton floor
    assert glob[1e-9].metadata["integrator"]["method"] == "MassMatrixRadau"
    d9 = np.max(np.abs(own.boundary_states - glob[1e-9].boundary_states))
    d8 = np.max(np.abs(own.boundary_states - glob[1e-8].boundary_states))
    assert d9 <= 5e-10 and d9 < d8
    zero = solution.simulate(spec, EL, wave, boundary=blk, _integrator="Radau")
    assert zero.metadata["integrator"]["method"] == "MassMatrixRadau"


def test_block_rtol_is_refused_by_bdf_and_checked():
    """scipy's BDF takes a scalar rtol: a run with a block's own rtol and another row at the
    core's is refused, not run at one of them. A block rtol outside [RTOL_FLOOR, 1) is an
    error, as the preset's."""
    wave = _kin_layer_wave(0.1)
    spec = MechanismSpec("no solution", (), (), Ru_ohm=200.0)
    with pytest.raises(NotImplementedError, match="MassMatrixRadau"):
        solution.simulate(spec, EL, wave, Cdl_F=1e-6, boundary=LayerLawBlock(_kin_layer(), wave),
                          _integrator="BDF")  # fmt: skip
    for bad in (0.0, 1e-12, 1.0, math.nan):

        class Bad(LayerLawBlock):
            def rtol(self, bad=bad):
                """An rtol no integrator takes."""
                return bad

        with pytest.raises(ValueError, match="rtol"):
            solution.simulate(spec, EL, wave, Cdl_F=1e-6, boundary=Bad(_kin_layer(), wave),
                              _integrator="Radau")  # fmt: skip


# ---------------------------------------------------------------- regressions
def _releasing_layer():
    """A layer (k_s 20 s⁻¹, Γ 1e-10 mol cm⁻²) releasing Red (k_des 5 s⁻¹) beside an Ox/Red
    couple in solution: the block's flux feeds a species of the transfers."""
    sol = MechanismSpec("s", (SpeciesSpec("Ox", 1e-5, 0.5), SpeciesSpec("Red", 1e-5)),
                        (ElectronTransfer("Ox", "Red", 0.3, 1, 1e-2),))  # fmt: skip
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=20.0),), Gamma_mol_cm2=1e-10)
    return sol, LawLayerBlock(MixedModel(sol, lay, (Exchange(1, "Red", 0.0, 5.0),)), AREA, CV)


def test_sampled_current_subtracts_the_block_flux_from_the_transfers():
    """Sampled current rule: the transfers' flux-form current is F·w·(received − Σ
    other blocks' flux). A layer releasing Red beside Ox/Red: the sampled total current
    equals dq_F/dt (q_F integrates the rate-form currents) to 5.9e-7 of i_p (measured);
    without the subtraction (solution.py, `received[k] -= np.bincount(...)`) the released
    Red counts twice and the error is 1.3e-2 of i_p."""
    sol, blk = _releasing_layer()
    w = Waveform("CV", E_start=-0.2, E_vertex=0.6, scan_rate_V_s=0.1)
    t = np.linspace(0, 16, 321)
    r = solution.simulate(sol, EL, w, t, boundary=blk, charge=True)
    tt, h = t[1:-1], 1e-5  # h far below the solver's steps, far above round-off
    dq = (r.charge_at(tt + h)[0] - r.charge_at(tt - h)[0]) / (2 * h)
    ip = np.max(np.abs(r.current))
    assert np.max(np.abs(r.current[1:-1] - dq)) <= 1e-5 * ip


def test_failed_leg_is_retried_in_local_time(monkeypatch):
    """A leg (t0 > 0) whose first Radau attempt fails is integrated again in τ = t − t0
    (`_solve_local`): the same currents and charges as the run that never failed, and the
    retry is recorded in metadata["legs_retried"]. A leg that fails both times reports
    both messages (before this test the retry was reached only by the round-off of one
    test_film_dissolution case)."""
    sol, blk = _releasing_layer()
    # no grading (LawLayerBlock's step pieces): one solve_ivp call per leg, so the
    # call numbers below are the legs
    monkeypatch.setattr(blk, "breakpoints", solution.BlockBase.breakpoints.__get__(blk))
    w = Waveform("CV", E_start=-0.2, E_vertex=0.6, scan_rate_V_s=0.1)
    t = np.linspace(0, 16, 161)
    ref = solution.simulate(sol, EL, w, t, Cdl_F=1e-6, boundary=blk, charge=True)
    assert "legs_retried" not in ref.metadata
    real = solution.solve_ivp
    calls = []

    def fail_at(*which):
        """solve_ivp whose calls numbered `which` (from 1) report failure."""

        def fake(fun, span, y0, **kw):
            calls.append(span)
            out = real(fun, span, y0, **kw)
            if len(calls) in which:
                out.success, out.message = False, f"forced at call {len(calls)}"
            return out

        return fake

    monkeypatch.setattr(solution, "solve_ivp", fail_at(2))  # the second leg, from t = 8 s
    r = solution.simulate(sol, EL, w, t, Cdl_F=1e-6, boundary=blk, charge=True)
    assert calls[1][0] == 8.0 and calls[2] == (0.0, 8.0)  # retried in local time
    assert r.metadata["legs_retried"] == 1
    ip = np.max(np.abs(ref.current))
    np.testing.assert_allclose(r.current, ref.current, rtol=0, atol=1e-10 * ip)
    q, q_ref = r.charge_at(t), ref.charge_at(t)
    np.testing.assert_allclose(q, q_ref, rtol=0, atol=1e-10 * np.max(np.abs(q_ref)))
    calls.clear()
    monkeypatch.setattr(solution, "solve_ivp", fail_at(2, 3))
    with pytest.raises(RuntimeError, match="forced at call 2.*retried.*forced at call 3"):
        solution.simulate(sol, EL, w, t, Cdl_F=1e-6, boundary=blk)


@pytest.mark.parametrize("with_block", [False, True])
def test_no_current_scale_behind_ru_is_refused(with_block):
    """n_s = 0 behind R_u with no block, or with a block on BlockBase's scales (0, 0):
    u would get atol 0 (Radau's Newton matrix singular: "Factor is exactly
    singular"); the core refuses and names scales(). At R_u = 0 the same spec runs (C_dl·v
    alone)."""
    spec = MechanismSpec("no solution", (), (), Ru_ohm=100.0)
    w = Waveform("CV", E_start=-0.1, E_vertex=0.5, scan_rate_V_s=0.1)
    blk = NullBlock(ns=0) if with_block else None
    with pytest.raises(ValueError, match=r"current scale.*scales\(\)"):
        solution.simulate(spec, EL, w, Cdl_F=1e-7, boundary=blk)
    r = solution.simulate(replace_ru(spec), EL, w, Cdl_F=1e-7, boundary=blk)
    np.testing.assert_allclose(np.abs(r.current), 1e-7 * 0.1, rtol=1e-12)


@dataclass
class SensitiveExchange(ExchangeBlock):
    """ExchangeBlock with dparams for its desorption constant, under the fit key
    "X1.k_des" (keys are the fit keys of params/config)."""

    by_position: bool = False  # a contract breaker: writes row 0 whatever the key

    def dparams(self, t, E, c0, z, out):
        """∂/∂kd of dz (−z·e1), of Ox's flux (+z·e1) and of the current (0)."""
        if "X1.k_des" not in out.keys:
            return False
        j = 0 if self.by_position else out.keys.index("X1.k_des")
        e1 = math.exp(self.beta * (E - self.E1))
        out.dz[j, 0], out.flux[j, self.o] = -z[0] * e1, z[0] * e1
        return True


def test_dparams_rows_by_fit_key_and_owned_only():
    """check_block's "dparams" entry: a block that finds
    its row by fit key passes (and its row equals central differences of the rebuilt
    block); one that writes by position is caught; a block with no sensitivities leaves
    every row zero; without param_keys the entry is 0."""
    c0, z, E = np.array([0.4, 0.2]), np.array([3e-7]), 0.05
    keys = ("ads.ET1.E0", "X1.k_des", "X1.k_ads")
    good = SensitiveExchange(ns=2)
    assert solution.check_block(good, 0.0, E, c0, z, h_z=[1e-12], param_keys=keys)[
        "dparams"] == 0.0  # fmt: skip
    out = solution.ParamTerms(keys, 1, 2)
    assert good.dparams(0.0, E, c0, z, out)
    h = 1e-6 * good.kd
    up = solution.dense_terms(replace(good, kd=good.kd + h), 0.0, E, c0, z)
    dn = solution.dense_terms(replace(good, kd=good.kd - h), 0.0, E, c0, z)
    np.testing.assert_allclose(out.dz[1], (up.dz - dn.dz) / (2 * h), rtol=1e-8)
    np.testing.assert_allclose(out.flux[1], (up.flux - dn.flux) / (2 * h), rtol=1e-8, atol=1e-30)
    assert not np.any(out.dz[[0, 2]]) and not np.any(out.flux[[0, 2]])
    bad = SensitiveExchange(ns=2, by_position=True)
    assert solution.check_block(bad, 0.0, E, c0, z, param_keys=keys)["dparams"] > 1.0
    for name in ("layer", "film-kinetic", "transfer-BV"):
        blk, ns, _ = BLOCKS[name]
        z0 = blk.initial(0.2, np.full(ns, 0.5))
        err = solution.check_block(blk, 0.0, 0.2, np.full(ns, 0.5), z0, param_keys=keys)
        assert err["dparams"] == 0.0
    assert solution.check_block(good, 0.0, E, c0, z, h_z=[1e-12])["dparams"] == 0.0


# ---------------------------------------------------------------- regressions
def test_no_transfers_need_no_matrix_rank(monkeypatch):
    """A spec without transfers builds an empty flux-form TransferBlock without asking
    NumPy for the rank of a 0 × 0 incidence matrix: NumPy 2.4.4 raises there, which broke
    every species-free layer run (NumPy 2.5.5 returns 0, so the failure is emulated)."""
    real = np.linalg.matrix_rank

    def strict(a, *args, **kw):
        """matrix_rank as NumPy 2.4.4: an empty matrix has no rank."""
        if np.asarray(a).size == 0:
            raise ValueError("zero-size array to reduction operation maximum")
        return real(a, *args, **kw)

    monkeypatch.setattr(np.linalg, "matrix_rank", strict)
    tb = solution.TransferBlock((), {}, 50.0)
    assert tb.flux_form and tb.incidence.shape == (0, 0) and tb.pattern.species.size == 0
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.2, ks_s=50.0),), Gamma_mol_cm2=1e-10)
    w = Waveform("CV", E_start=-0.1, E_vertex=0.5, scan_rate_V_s=0.1)
    blk = LawLayerBlock(MixedModel(NO_SOLUTION, lay), AREA, w)
    r = solution.simulate(NO_SOLUTION, EL, w, boundary=blk)
    np.testing.assert_array_equal(r.current_boundary[1:], r.current[1:])


def _cycle(n_ac):
    """A/B, B/C, A/C in solution (A in the bulk), electron counts 1, 1, n_ac; the A/C
    formal potential closes the cycle for n_ac = 2 (2·0.2 = 0.3 + 0.1)."""
    return MechanismSpec(
        "cycle",
        (SpeciesSpec("A", 1e-5, 0.5), SpeciesSpec("B", 1e-5), SpeciesSpec("C", 1e-5)),
        (ElectronTransfer("A", "B", 0.3, 1, 1e-3), ElectronTransfer("B", "C", 0.1, 1, 1e-3),
         ElectronTransfer("A", "C", 0.2, n_ac, 1e-3)),
    )  # fmt: skip


def _cycle_run(n_ac, ks):
    """The cycle beside a layer (k_s ks) releasing B (k_des 5 s⁻¹), with charges."""
    sol = _cycle(n_ac)
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.15, ks_s=ks),), Gamma_mol_cm2=1e-10)
    blk = LawLayerBlock(MixedModel(sol, lay, (Exchange(1, "B", 0.0, 5.0),)), AREA, CV)
    w = Waveform("CV", E_start=-0.2, E_vertex=0.6, scan_rate_V_s=0.1)
    t = np.linspace(0, 16, 321)
    return sol, blk, t, solution.simulate(sol, EL, w, t, boundary=blk, charge=True)


def test_consistent_cycle_of_transfers_uses_the_flux_form():
    """A/B, B/C, A/C with n 1, 1, 2: the incidence matrix is rank deficient, but Iᵀw = -n
    has an exact solution, so the transfers' current is F·w·(their flux) exactly and the
    flux form applies: the sampled total current equals dq_F/dt as in the full-rank case."""
    tb = _transfer(_cycle(2))
    assert np.linalg.matrix_rank(tb.incidence) == 2 and tb.flux_form
    np.testing.assert_allclose(tb.incidence.T @ tb.pattern.flux_electrons, [-1, -1, -2],
                               rtol=0, atol=1e-13)  # fmt: skip
    _, _, t, r = _cycle_run(2, ks=20.0)
    tt, h = t[1:-1], 1e-5
    dq = (r.charge_at(tt + h)[0] - r.charge_at(tt - h)[0]) / (2 * h)
    ip = np.max(np.abs(r.current))
    assert np.max(np.abs(r.current[1:-1] - dq)) <= 1e-5 * ip


def test_rate_form_fallback_keeps_the_sampled_block_current():
    """A cycle whose electron counts do not close (1, 1, 1: Iᵀw = -n has no solution)
    keeps the transfers' rate form, and the reported current is that plus the block's
    sampled current, not plus the block's own rate law (the fallback once reported Σ
    rate laws, the fast layer's tolerance noise included)."""
    sol, blk, t, r = _cycle_run(1, ks=1e4)
    tb = _transfer(sol)
    assert not tb.flux_form
    c0 = np.stack([r.profiles[s.name][:, 0] for s in sol.species], axis=1)
    i_tr = np.array([AREA * tb.current(tk, ek, ck, np.zeros(0))[0]
                     for tk, ek, ck in zip(t, r.potential, c0)])  # fmt: skip
    ip = np.max(np.abs(r.current))
    np.testing.assert_allclose(r.current[1:] - r.current_boundary[1:], i_tr[1:], rtol=0,
                               atol=1e-12 * ip)  # fmt: skip


class CubicStorage(DenseBlock):
    """One state z holding z³ electrons (nonlinear storage, allowed):
    dz = k·e^{β(E-E1)} - k·z, current F·3z²·dz, no species."""

    ns, size, names = 0, 1, ("z",)
    k, beta, E1 = 1.0, 5.0, 0.0
    e_weights = w = np.zeros(0)  # unused: electrons() below

    def initial(self, E_start, c_bulk):
        """Half full."""
        return np.array([0.5])

    def atol(self):
        """z is O(1)."""
        return np.array([1e-10])

    def electrons(self, z):
        """z³, for z (1,) or (1, n)."""
        return np.asarray(z, float)[0] ** 3

    def dense(self, t, E, c0, z):
        """Rate, current F·3z²·dz and their exact partials."""
        F, zz = solution.FARADAY, float(z[0])
        a = self.k * math.exp(self.beta * (E - self.E1))
        dz = a - self.k * zz
        e = np.zeros(0)
        return solution.DenseTerms(
            dz=np.array([dz]), flux=e, current=3 * F * zz**2 * dz,
            dz_dz=np.array([[-self.k]]), dz_dc=np.zeros((1, 0)), dz_dE=np.array([self.beta * a]),
            dflux_dz=np.zeros((0, 1)), dflux_dc=np.zeros((0, 0)), dflux_dE=e,
            dcur_dz=np.array([F * (6 * zz * dz - 3 * zz**2 * self.k)]), dcur_dc=e,
            dcur_dE=3 * F * zz**2 * self.beta * a,
        )  # fmt: skip


@pytest.mark.parametrize("z0", [0.5, 1.0, 3e-4, 40.0])
def test_identity_holds_for_nonlinear_storage(z0):
    """current = F·∂electrons/∂z·dz for electrons(z) = z³ to IDENTITY_TOL: the identity
    check's directional derivative is Richardson-extrapolated (Ridders), where its fixed
    central difference read 3.3e-7 at z = 0.5."""
    blk = CubicStorage()
    for E in (-0.3, 0.0, 0.2):
        err = solution.check_block(blk, 0.0, E, np.zeros(0), np.array([z0]), h_z=[1e-7 * z0])
        assert err["identity"] <= IDENTITY_TOL, (E, err)
        assert err["jacobian"] <= JAC_TOL and err["current"] <= CURRENT_TOL, (E, err)
    wrong = CubicStorage()
    wrong.electrons = lambda z: 1.01 * np.asarray(z, float)[0] ** 3  # a 1 % miscount
    assert solution.check_block(wrong, 0.0, 0.2, np.zeros(0), np.array([z0]))["identity"] > 1e-3


class TypoExchange(SensitiveExchange):
    """SensitiveExchange looking for a key that is not the fit key: it never finds its row
    and returns False, which ParamTerms' contract alone allows."""

    def dparams(self, t, E, c0, z, out):
        """Nothing: "X1.kdes" is never asked for."""
        if "X1.kdes" not in out.keys:
            return False
        return super().dparams(t, E, c0, z, out)


def test_dparams_owned_keys_are_found_and_match_rebuilt_blocks():
    """check_block's param_fd: every key a block owns must be answered (dparams True) and
    its row must equal central differences of the block rebuilt at p ± δ (a block whose key
    had a typo once wrote nothing and scored 0)."""
    c0, z, E = np.array([0.4, 0.2]), np.array([3e-7]), 0.05
    keys = ("ads.ET1.E0", "X1.k_des", "X1.k_ads")

    def fd(cls):
        """X1.k_des → the block of class cls rebuilt at that desorption constant."""
        return {"X1.k_des": (lambda kd: cls(ns=2, kd=kd), cls(ns=2).kd)}

    good = solution.check_block(SensitiveExchange(ns=2), 0.0, E, c0, z, h_z=[1e-12],
                                param_keys=keys, param_fd=fd(SensitiveExchange))  # fmt: skip
    assert good["dparams"] <= 1e-7
    typo = solution.check_block(TypoExchange(ns=2), 0.0, E, c0, z, h_z=[1e-12],
                                param_keys=keys, param_fd=fd(TypoExchange))  # fmt: skip
    assert typo["dparams"] == math.inf

    # a row by key that is wrong in value (twice the sensitivity) is caught too
    class Doubled(SensitiveExchange):
        """Writes 2·∂/∂kd."""

        def dparams(self, t, E, c0, z, out):
            """SensitiveExchange's rows, doubled."""
            ok = super().dparams(t, E, c0, z, out)
            out.dz *= 2
            out.flux *= 2
            return ok

    bad = solution.check_block(Doubled(ns=2), 0.0, E, c0, z, h_z=[1e-12], param_keys=keys,
                               param_fd=fd(Doubled))  # fmt: skip
    assert bad["dparams"] > 0.4


def test_dparams_nonfinite_rebuilt_rows_fail():
    """param_fd with a rebuilt block whose terms are NaN (or a NaN row from dparams) reads
    inf, not the 0 a NaN left by max() gave."""
    c0, z, E = np.array([0.4, 0.2]), np.array([3e-7]), 0.05
    keys = ("X1.k_des",)
    nan_fd = {"X1.k_des": (lambda kd: SensitiveExchange(ns=2, kd=math.nan), 2.0)}
    err = solution.check_block(TypoExchange(ns=2), 0.0, E, c0, z, h_z=[1e-12],
                               param_keys=keys, param_fd=nan_fd)  # fmt: skip
    assert err["dparams"] == math.inf
    err = solution.check_block(SensitiveExchange(ns=2), 0.0, E, c0, z, h_z=[1e-12],
                               param_keys=keys, param_fd=nan_fd)  # fmt: skip
    assert err["dparams"] == math.inf
