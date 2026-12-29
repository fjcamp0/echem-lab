"""Every surface law in mixed models (Frumkin at any g ≥ 0 with the phase law past
g = 2, E0' dispersion, the square, Marcus), on mixed.LawLayerBlock.

Cases, labelled R1 ... R10 and G7 in the test names and comments:
- R1 (each law): no exchange, a spectator solution: the layer alone (layers.simulate);
- R3: g → 0 (β = 1e-9) with exchanges: the Langmuir mixed run;
- R5: no exchange, R_u = 0: parallel channels add (layer alone + solution alone);
- R6: coupled case per law (uptake and release with a solution couple, one CV, R_u 0 and
  200 Ω) against the independent IE + ODE reference tests/oracle_mixed.py;
- R7: the phase law draining by release during the sweep, against the oracle on graded
  nodes, and halving the grading's step limits (test id i3);
- R8: pure release of a reversible Frumkin layer against its scalar ODE;
- R10: behind R_u, each law as the layer alone behind R_u;
- G7: coupled nonlinear CV on a sphere and a cylinder (Frumkin, uptake) against the oracle.
Plus the refusal list, the lifted validate/param_keys/at_pH, the reversible square's φ_H
mapping, the phase-start rule (test ids d3) with an emptied state, the envelope grading,
the metadata notes (g_eff, exchange activity, phase constant legs), fit's pH and phase
warnings, and the model card.

Oracle rules: bin means, not nodal currents; start at rest and bin
0 left out (om.error); graded nodes for the phase row; no reversible square in the oracle
(a fast finite square instead).
"""

import math
import sys
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

from echemlab import fit, layers, mixed, solution, surface
from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.mixed import Dissolution, Exchange, LawLayerBlock, MixedModel
from echemlab.params import Acquisition, Electrode, Numerics, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel, SurfaceSquare

sys.path.insert(0, str(Path(__file__).resolve().parent))
import oracle_mixed as om  # noqa: E402

GT = 1e-10  # mol cm⁻²
A = 1e-6  # m²
EL = Electrode(area_mm2=A * 1e6)
NF = surface.FARADAY / (surface.GAS_CONSTANT * 298.15)
FAR = 2.5  # V: a spectator couple out of reach
STRICT = Numerics(rtol=1e-10, mesh_refine=4)  # strict: rtol 1e-10, mesh × 4
INF = math.inf


def _cv(lo=-0.35, hi=0.35, v=0.1, **kw):
    """CV lo → hi → lo."""
    return Waveform("CV", E_start=lo, E_vertex=hi, scan_rate_V_s=v, **kw)


def _pq(c_P=0.0, c_Q=0.0):
    """P ⇌ Q far out of the window: P only takes or gives what the layer exchanges."""
    return MechanismSpec("P", (SpeciesSpec("P", 1e-5, c_P), SpeciesSpec("Q", 1e-5, c_Q)),
                         (ElectronTransfer("Q", "P", FAR, 1, None),))  # fmt: skip


def _bv(ks=50.0, E0=0.0, **kw):
    """One Butler–Volmer couple."""
    return SurfaceCouple(E0=E0, ks_s=ks, **kw)


SQ_KIN = SurfaceSquare(pH=7.0, pKa_ox=5.0, pKa_red=9.0, ks_s=20.0, kH_ox=1e9, kH_red=1e10)
SQ_REV = SurfaceSquare(pH=7.0, pKa_ox=5.0, pKa_red=9.0, ks_s=INF, kH_ox=INF, kH_red=INF)
LAWS = {
    "frumkin_g1": SurfaceModel((_bv(),), GT, beta=1.0),
    "frumkin_shift": SurfaceModel((_bv(),), GT, beta=0.5, lam=0.5, mu=0.2),
    "phase_g4": SurfaceModel((_bv(100.0),), GT, beta=4.0),
    "dispersion": SurfaceModel((_bv(),), GT, sigma_E0_V=0.03),
    "marcus": SurfaceModel((_bv(lambda_eV=0.8),), GT),
    "square_kinetic": SurfaceModel((_bv(),), GT, square=SQ_KIN),
    "square_reversible": SurfaceModel((_bv(INF),), GT, square=SQ_REV),
}
# R1/R10 gates (of i_p): 1e-6, Marcus 1e-5 (deviation vs absolute form); the
# reversible square is one couple at REVERSIBLE_KS_S (1e6 s⁻¹) on the absolute block, whose
# error is ~k_s·t_scale·rtol (manual 12.2, k_s ≳ 1e4 out of the 1e-5 bound): measured 6.8e-5 at
# R_u 0 against the layer alone's deviation form, gated at 1e-4 (the reversible class's
# gate of test_no_solution_is_the_surface_model is 5e-4); behind R_u (R10) 1.1e-7, so the
# default 1e-6 would do, but the R1 exception does not cover R10: the layer alone behind
# R_u is exact Nernst constraints, so R10 compares the mixed model's BV at 1e6 s⁻¹ with
# Nernst: 1.44e-6 (BV against BV it was 1.1e-7); gated at 1e-5 until mixed models get the
# constraint block
R1_GATE = {("marcus", "R1"): 1e-5, ("marcus", "R10"): 1e-5, ("square_reversible", "R1"): 1e-4,
           ("square_reversible", "R10"): 1e-5}  # fmt: skip
# measured at A 78.5 mm² (R_u 0; R_u 200 Ω, C_dl 1 µF): Frumkin g 1
# 2.6e-8, 2.5e-8; phase g 4 3.6e-9, 1.3e-8 (1.6e-7 at A 1 mm²); dispersion 2.1e-9, 9.9e-10;
# Marcus 5.2e-8, 4.0e-8; kinetic square 9.0e-8, 4.1e-8; reversible square 6.8e-5, 1.1e-7
R1_LAWS = ["frumkin_g1", "phase_g4", "dispersion", "marcus", "square_kinetic",
           "square_reversible"]  # fmt: skip


# ---------------------------------------------------------------- refusals
def _model(lay, xs=(), gm=None, sol=None, **kw):
    """A mixed model on the spectator solution."""
    return MixedModel(sol or _pq(), lay, tuple(xs), Gamma_max_mol_cm2=gm, **kw)


REFUSALS = {
    # what stays refused in mixed models, each naming why
    "repulsive Frumkin (M5)": (_model(SurfaceModel((_bv(),), GT, gamma=0.5)), "not yet planned"),
    "interactions past the site capacity (Q21b)": (
        _model(
            SurfaceModel((_bv(),), GT, beta=1.0),
            [Dissolution(0, "P", 1e-3, S0_mM=0.1, reprecipitate=True)],
        ),  # fmt: skip
        "monolayer",
    ),
    "uptake past G_PHASE_MAX (note 4)": (
        _model(SurfaceModel((_bv(),), GT, beta=6.0), [Exchange(0, "P", 1e3, 1.0)], gm=2 * GT),
        "beyond the accepted phase range",
    ),
    "reversible couple taken past G_LIMIT by uptake (note 4)": (
        _model(SurfaceModel((_bv(INF),), GT, beta=1.5), [Exchange(0, "P", 1e3, 1.0)], gm=2 * GT),
        "finite kinetics",
    ),
    "g past G_PHASE_MAX": (_model(SurfaceModel((_bv(),), GT, beta=11.0)), "beyond the accepted"),
    "reversible past G_LIMIT": (_model(SurfaceModel((_bv(INF),), GT, beta=2.5)), "reversible"),
    "interactions × dispersion": (
        _model(SurfaceModel((_bv(),), GT, beta=1.0, sigma_E0_V=0.02)),
        "dispersion cannot be combined",
    ),
    "interactions × a chain": (
        _model(SurfaceModel((_bv(), _bv(E0=0.2)), GT, beta=1.0)),
        "single couple",
    ),
    "Marcus on a film": (
        _model(SurfaceModel((_bv(lambda_eV=0.8),), GT, tau_film_s=1.0)),
        "film in a mixed model takes Butler",
    ),
    "R_u on a side": (_model(SurfaceModel((_bv(),), GT, beta=1.0, Ru_ohm=10.0)), "once"),
}


@pytest.mark.parametrize("name", sorted(REFUSALS))
def test_the_refusals_that_stay(name):
    """The remaining refusals of surface laws in mixed models, each with
    the reason in its message (g < 0, not yet planned; growth past the site capacity →
    the monolayer assumption; uptake past the surface's g limits; the surface's own
    combinations; a film's Marcus)."""
    model, msg = REFUSALS[name]
    with pytest.raises(ValueError, match=msg):
        model.validate()


LIFTED = {
    **{name: _model(lay) for name, lay in LAWS.items()},
    "phase_g10": _model(SurfaceModel((_bv(),), GT, beta=10.0)),
    "frumkin_uptake_into_phase": _model(
        SurfaceModel((_bv(),), GT, beta=1.5), [Exchange(0, "P", 1e3, 1.0)], gm=2 * GT
    ),
    "frumkin_henry_release": _model(SurfaceModel((_bv(),), GT, beta=1.0), [Exchange(1, "P")]),
    "frumkin_g0_shift": _model(SurfaceModel((_bv(),), GT, beta=0.3, gamma=0.3)),
    "square_exchange_on_HOx": _model(
        LAWS["square_reversible"], [Exchange(3, "P", 1e3, 1.0)], gm=2 * GT
    ),  # fmt: skip
    "marcus_dissolution": _model(LAWS["marcus"], [Dissolution(0, "P", 1e-3, S0_mM=0.1)]),
}


@pytest.mark.parametrize("name", sorted(LIFTED))
def test_the_lifted_laws_validate(name):
    """Frumkin at 0 ≤ g ≤ G_PHASE_MAX (the phase law), dispersion, both squares
    (an exchange on any of its 4 states) and Marcus pass MixedModel.validate."""
    LIFTED[name].validate()


def test_coverage_and_g_eff_max():
    """Σx_max = Γ_max/Γ_T with an uptake (≥ 1), else 1; g_eff_max = g·Σx_max."""
    lay = SurfaceModel((_bv(),), GT, beta=1.5)
    up = _model(lay, [Exchange(0, "P", 1e3, 1.0)], gm=2 * GT)
    assert mixed.coverage_max(up) == pytest.approx(2.0)
    assert mixed.g_eff_max(up) == pytest.approx(3.0)
    rel = _model(lay, [Exchange(0, "P", 0.0, 1.0)], gm=2 * GT)
    assert mixed.coverage_max(rel) == 1.0 and mixed.g_eff_max(rel) == pytest.approx(1.5)


# ---------------------------------------------------------------- keys, pH, card
def test_param_keys_pass_every_surface_key():
    """param_keys: every key of the surface's regime prefixed ads. (interactions, σ_E0,
    Marcus λ, the square's), never its R_u; get/with_value round trip, bounds."""
    cases = {
        "frumkin_g1": {"ads.S.beta", "ads.S.gamma", "ads.S.lambda", "ads.S.mu"},
        "dispersion": {"ads.S.sigma_E0"},
        "marcus": {"ads.ET1.lambda_eV", "ads.ET1.ks"},
        "square_kinetic": {"ads.SQ.pKa_ox", "ads.SQ.kH_red", "ads.SQ.ks", "ads.SQ.alpha"},
        "square_reversible": {"ads.SQ.pKa_ox", "ads.SQ.pKa_red"},
    }
    for name, want in cases.items():
        m = _model(LAWS[name], Ru_ohm=50.0)
        keys = m.param_keys()
        assert want <= set(keys), name
        assert "ads.S.Ru_ohm" not in keys and "S.Ru_ohm" in keys
        for k in keys:
            val = m.get(k)
            # additive keys move by 0.01 from any value, zero included (a zero γ, λ, μ
            # "updated" to zero would hide a no-op setter)
            add = ("pKa_ox", "pKa_red", "beta", "gamma", "lambda", "mu", "E0")
            new = val + 0.01 if k.endswith(add) else val * 1.1 if val else 0.01
            assert m.with_value(k, new).get(k) == pytest.approx(new)
            log, lo, hi = m.bounds_for(k)
            assert lo < hi


def test_at_ph_reaches_the_square_only():
    """MixedModel.at_pH: the square's pH changes (SurfaceModel.at_pH), nothing else; a
    model without a square, or pH None, is returned as is."""
    m = _model(LAWS["square_kinetic"])
    m2 = m.at_pH(4.5)
    assert m2.surface.square.pH == 4.5 and m2.solution is m.solution
    assert m.at_pH(None) is m
    plain = _model(LAWS["frumkin_g1"])
    assert plain.at_pH(3.0) is plain


def test_fit_passes_the_ph_to_a_mixed_model(monkeypatch):
    """fit's plain and coupled runs give mixed.simulate the sweep's pH (spec.at_pH)."""
    seen = []

    def fake(spec, *a, **k):
        seen.append(spec.surface.square.pH)
        return type("R", (), {"current": np.zeros(3)})()

    monkeypatch.setattr(mixed, "simulate", fake)
    m = _model(LAWS["square_kinetic"])
    fit._simulate_plain((m, EL, _cv(), np.zeros(3), 5.5, Numerics()))
    fit._simulate_coupled((m, EL, _cv(), np.zeros(3), 6.5, 1e-6, None, Numerics()))
    assert seen == [5.5, 6.5]


def test_card_names_each_law_and_its_sources():
    """describe: the law's regime, its assumptions and references; the Langmuir chain's
    card is unchanged; an interacting layer with an exchange states the Langmuir exchange
    (EXCHANGE_ACTIVITY_NOTE)."""
    want = {
        "frumkin_g1": ({"laviron1974", "laviron_roullier1980"}, "Frumkin"),
        "phase_g4": ({"laviron1974", "laviron_roullier1980", "scholz2005"}, "phase"),
        "dispersion": ({"clark_bowden1997"}, "Clark & Bowden"),
        "square_kinetic": ({"laviron1980_square"}, "square"),
        "marcus": ({"weber_creager1994"}, "Marcus"),
    }
    for name, (cites, word) in want.items():
        card = mixed.describe(_model(LAWS[name]))
        assert cites <= set(card["cite"]), name
        assert word in card["regime"] or any(word in a for a in card["assumptions"]), name
        assert card["assumptions"][0] == mixed.MIXED_LAW_ASSUMPTION
    lang = mixed.describe(_model(SurfaceModel((_bv(),), GT)))
    assert lang["assumptions"][0] == mixed.MIXED_ASSUMPTIONS[0]
    assert "Langmuir layer" in lang["regime"]
    ex = mixed.describe(_model(LAWS["frumkin_g1"], [Exchange(1, "P")]))
    assert mixed.EXCHANGE_ACTIVITY_NOTE in ex["assumptions"]


def test_card_classifies_by_the_interaction_uptake_reaches():
    """describe names the regime at g_eff_max, not the entered g:
    g = 1.5 with uptake onto Γ_max = 2Γ_T reaches g_eff = 3, the phase law (Scholz 2005)."""
    lay = SurfaceModel((_bv(),), GT, beta=1.5)
    up = _model(lay, [Exchange(0, "P", 1e3, 1.0)], gm=2 * GT)
    up.validate()
    card = mixed.describe(up)
    assert "phase transition" in card["regime"] and "g_eff = 3" in card["regime"]
    assert "scholz2005" in card["cite"]
    alone = mixed.describe(_model(lay, [Exchange(0, "P", 0.0, 1.0)], gm=2 * GT))
    assert "phase transition" not in alone["regime"] and "scholz2005" not in alone["cite"]


def test_card_states_the_law_start_and_the_exchange_flag():
    """A lifted law's card states its own start (not the Langmuir
    Nernst split), and carries "exchange_activity" itself so fit cards have it too; the
    Langmuir chain's card is unchanged."""
    card = mixed.describe(_model(LAWS["frumkin_g1"], [Exchange(1, "P")]))
    assert mixed.MIXED_LAW_START in card["assumptions"]
    assert mixed.MIXED_ASSUMPTIONS[2] not in card["assumptions"]
    assert card["exchange_activity"] == mixed.EXCHANGE_ACTIVITY_NOTE
    assert "exchange_activity" not in mixed.describe(_model(LAWS["frumkin_g1"]))
    assert "exchange_activity" not in mixed.describe(_model(LAWS["marcus"], [Exchange(1, "P")]))
    lang = mixed.describe(_model(SurfaceModel((_bv(),), GT), [Exchange(1, "P")]))
    assert mixed.MIXED_ASSUMPTIONS[2] in lang["assumptions"]
    assert mixed.MIXED_LAW_START not in lang["assumptions"]


# ---------------------------------------------------------------- R1, R10
@pytest.mark.parametrize("R, cdl", [(0.0, 0.0), (200.0, 1e-6)], ids=["R1", "R10"])
@pytest.mark.parametrize("name", R1_LAWS)
def test_r1_r10_no_exchange_is_the_layer_alone(name, R, cdl):
    """R1 (R_u 0) and R10 (R_u 200 Ω, C_dl 1 µF): a spectator solution and no exchange,
    so the mixed run is the layer alone (layers.simulate, same R_u and C_dl), averaged
    current against averaged current, to R1_GATE of i_p (measured: R1_LAWS comment)."""
    lay, w = LAWS[name], _cv()
    r = mixed.simulate(_model(lay, Ru_ohm=R), EL, w, Cdl_F=cdl)
    ref = layers.simulate(replace(lay, Ru_ohm=R), A, w, t_eval=r.time, Cdl_F=cdl).current
    err = np.max(np.abs(r.current - ref)) / np.max(np.abs(ref))
    assert err <= R1_GATE.get((name, "R1" if R == 0 else "R10"), 1e-6), err


# ---------------------------------------------------------------- R3
@pytest.mark.parametrize("R", [0.0, 200.0])
def test_r3_g_to_zero_is_the_langmuir_mixed_run(R):
    """R3: β = 1e-9 (g → 0) with uptake, release and a dissolution: the Langmuir mixed
    run (the same block at g = 0), to 1e-6 of i_p."""
    xs = (Exchange(0, "P", 1e4, 0.5), Exchange(1, "Q", 0.0, 0.2),
          Dissolution(0, "Q", 1e-3, S0_mM=0.05))  # fmt: skip
    w = _cv(-0.3, 0.3, 0.1)
    lang = SurfaceModel((_bv(),), GT)
    ref = mixed.simulate(_model(lang, xs, 2 * GT, _pq(0.05), Ru_ohm=R), EL, w, Cdl_F=1e-7)
    r = mixed.simulate(_model(replace(lang, beta=1e-9), xs, 2 * GT, _pq(0.05), Ru_ohm=R), EL, w,
                       Cdl_F=1e-7)  # fmt: skip
    assert np.max(np.abs(r.current - ref.current)) <= 1e-6 * np.max(np.abs(ref.current))


# ---------------------------------------------------------------- R5
def _sol_ox(c=0.2):
    """Ox + e⁻ ⇌ Red in solution at 0.15 V, bulk Red."""
    return MechanismSpec("E", (SpeciesSpec("Ox", 1e-5, 0.0), SpeciesSpec("Red", 1e-5, c)),
                         (ElectronTransfer("Ox", "Red", 0.15, 1, 1e-2),))  # fmt: skip


@pytest.mark.parametrize("name", ["frumkin_shift", "phase_g4", "dispersion", "marcus",
                                  "square_kinetic"])  # fmt: skip
def test_r5_parallel_channels_add(name):
    """R5: no exchange, R_u = 0: the mixed current is the layer alone plus the solution
    alone (solution.simulate), to 1e-4 of i_p (the existing tolerance)."""
    lay, w = LAWS[name], _cv()
    sol = _sol_ox()
    r = mixed.simulate(_model(lay, sol=sol), EL, w)
    i_lay = layers.simulate(lay, A, w, t_eval=r.time).current
    s = solution.simulate(sol, EL, w, t_eval=r.time, charge=True)
    i_sol = mixed._averaged(s, w)[0]
    ref = i_lay + i_sol
    assert np.max(np.abs(r.current - ref)) <= 1e-4 * np.max(np.abs(ref))


# ---------------------------------------------------------------- R8
def test_r8_pure_release_of_a_frumkin_layer():
    """R8: a reversible Frumkin layer (g 1.2, shift 0.4) releasing S1 (k_ads 0) into a
    species with no transfer in reach: Σx(t) obeys dΣx/dt = −k_des·x_O(Σx, E), x_O the
    Frumkin equilibrium at the current amount (exponents on fractions of Γ_T), a
    scalar ODE solved here at rtol 1e-12; the generalisation of
    test_pure_release_closed_form (Langmuir: Σx = exp(−k_des∫f₁dt)), to 2e-4."""
    k_des = 0.2
    lay = SurfaceModel((_bv(INF),), 3 * GT, beta=0.4, lam=0.8)  # g 1.2, s 0.4
    w = _cv(-0.3, 0.3, 0.05, n_cycles=2)
    r = mixed.simulate(_model(lay, [Exchange(1, "P", 0.0, k_des)], sol=_pq(0.0, 1e-9)), EL, w)

    def x_o(S, E):
        """Frumkin equilibrium x_O at amount S: ln(x_O/x_R) = nf(E − E0') − 2(λ − γ)x_R
        − 2(μ − β)x_O, x_R + x_O = S (Laviron & Roullier 1980 eq. 3 at equilibrium)."""

        def fun(xo):
            return (np.log(xo / (S - xo)) - NF * E + 2 * lay.lam * (S - xo)
                    - 2 * lay.beta * xo)  # fmt: skip

        return brentq(fun, S * 1e-300, S * (1 - 1e-16), xtol=1e-300, rtol=1e-15)

    sol = solve_ivp(lambda t, y: [-k_des * x_o(y[0], float(surface.potential_at(w, t)))],
                    (0.0, r.time[-1]), [1.0], t_eval=r.time, rtol=1e-12, atol=1e-14,
                    max_step=0.01)  # fmt: skip
    expected = 3 * GT * 1e4 * sol.y[0]
    np.testing.assert_allclose(r.gamma.sum(axis=1), expected, rtol=2e-4)
    assert expected[-1] < 0.6 * expected[0]  # the release acted


# ---------------------------------------------------------------- notes
def test_g_eff_note_when_uptake_grows_the_layer(monkeypatch):
    """Uptake onto Γ_max = 2Γ_T grows an interacting layer past Γ_T: the result
    says how far g_eff = g·Σx went (metadata "g_eff"), and that its exchanges are
    Langmuir ("exchange_activity"); G_EFF_WARNING False drops the g_eff note only."""
    lay = SurfaceModel((_bv(),), GT, beta=0.8)
    m = _model(lay, [Exchange(0, "P", 1e4, 0.05)], 2 * GT, _pq(0.05))
    w = _cv(-0.3, 0.3, 0.1)
    r = mixed.simulate(m, EL, w)
    sx = r.gamma.sum(axis=1).max() / (GT * 1e4)
    assert sx > 1.05
    assert f"{0.8 * sx:.4g}" in r.metadata["g_eff"]
    assert r.metadata["exchange_activity"] == mixed.EXCHANGE_ACTIVITY_NOTE
    monkeypatch.setattr(mixed, "G_EFF_WARNING", False)
    r2 = mixed.simulate(m, EL, w)
    assert "g_eff" not in r2.metadata and "exchange_activity" in r2.metadata
    np.testing.assert_array_equal(r2.current, r.current)
    plain = mixed.simulate(_model(lay), EL, w)
    assert "exchange_activity" not in plain.metadata and "g_eff" not in plain.metadata


@pytest.mark.slow  # 8.6 s alone
def test_phase_constant_legs_flag_on_mixed_programmes():
    """On mixed models, a layer that can pass g = 2 (entered, or by uptake) on a
    staircase is flagged (metadata "phase_constant_legs"), and fit's warning names the
    staircase files of a MixedModel too; a CV is not flagged."""
    lay = SurfaceModel((_bv(100.0),), GT, beta=1.5)
    m = _model(lay, [Exchange(0, "P", 1e3, 0.5)], 2 * GT, _pq(1e-3))  # g_eff_max 3
    st = _cv(-0.3, 0.3, 0.1, acquisition=Acquisition("staircase", "sampled", step_V=0.005))
    r = mixed.simulate(m, EL, st)
    assert r.metadata["phase_constant_legs"] == surface.PHASE_CONSTANT_LEG_FLAG
    assert "phase_constant_legs" not in mixed.simulate(m, EL, _cv(-0.3, 0.3)).metadata
    sweeps = [type("S", (), {"name": "stair.txt", "wave": st})(),
              type("S", (), {"name": "cv.txt", "wave": _cv()})()]  # fmt: skip
    (warn,) = fit.phase_constant_leg_warnings(m, sweeps)
    assert warn.startswith("stair.txt:") and "cv.txt" not in warn
    assert fit.phase_constant_leg_warnings(_model(replace(lay, beta=1.0)), sweeps) == []


# ---------------------------------------------------------------- phase start × emptied state
def test_d3_is_skipped_when_the_start_empties_a_state():
    """A phase layer (g 4) starting inside its window on the product side
    is refused by the phase-start rule when full, but with its oxidised state released
    into a species absent from the bulk it starts all reduced (the emptied rule), runs, and says so
    (metadata "phase_start")."""
    lay = LAWS["phase_g4"]
    lo, hi = surface.phase_spinodals_V(lay)
    E_start = 0.5 * (surface._phase_centre_V(lay) + hi)  # product side before an anodic sweep
    w = _cv(E_start, 0.35, 0.1)
    with pytest.raises(ValueError, match="product side"):
        mixed.simulate(_model(lay), EL, w)
    m = _model(lay, [Exchange(1, "P", 0.0, 0.5)])
    blk = LawLayerBlock(m, A, w)
    assert blk.d3_skipped
    np.testing.assert_array_equal(blk.initial(E_start, np.zeros(2)), [1.0, 0.0])
    r = mixed.simulate(m, EL, w)
    assert r.metadata["phase_start"] == mixed.PHASE_EMPTIED_START_NOTE
    assert np.all(np.isfinite(r.current))
    # a start the phase-start rule accepts, with the emptied state: the same rule, no
    # judgement needed
    assert not LawLayerBlock(_model(lay), A, _cv(-0.35, 0.35)).d3_skipped


def test_d3_judged_on_the_bulk_the_run_starts_from():
    """The phase-start skip is decided on the c_bulk initial() receives (a
    solution equilibrium may fill a species the model's c_mM leaves at 0), not on c_mM: with
    P present at the start the state is not emptied, the rule judges the start and refuses the
    product side, and no "phase_start" note follows."""
    lay = LAWS["phase_g4"]
    lo, hi = surface.phase_spinodals_V(lay)
    E_start = 0.5 * (surface._phase_centre_V(lay) + hi)
    blk = LawLayerBlock(_model(lay, [Exchange(1, "P", 0.0, 0.5)], sol=_pq(0.0, 1.0)), A,
                        _cv(E_start, 0.35, 0.1))  # fmt: skip
    assert blk.d3_skipped  # the estimate from c_mM (P absent)
    with pytest.raises(ValueError, match="product side"):
        blk.initial(E_start, np.array([0.5, 0.5]))
    assert not blk.d3_skipped
    np.testing.assert_array_equal(blk.initial(E_start, np.array([0.0, 1.0])), [1.0, 0.0])
    assert blk.d3_skipped


# ---------------------------------------------------------------- the square's φ_H
def test_reversible_square_maps_exchanges_onto_its_pools():
    """On a reversible square (collapsed to one couple) an exchange on
    Red, Ox, HRed or HOx acts on pool 0 (Red + HRed) or 1 (Ox + HOx), releasing k_des·φ
    of it, φ the form's share at the square's pH (protonated 1/(1 + 10^(pH − pKa)))."""
    m = _model(LAWS["square_reversible"],
               [Exchange(j, "P", 1e3, 1.0) for j in range(4)], 2 * GT)  # fmt: skip
    blk = LawLayerBlock(m, A, _cv())
    phr, pho = 1 / (1 + 10 ** (7.0 - 9.0)), 1 / (1 + 10 ** (7.0 - 5.0))
    want = [(0, 1 - phr), (1, 1 - pho), (0, phr), (1, pho)]
    assert len(blk.ex) == len(want)  # zip would hide a dropped channel
    for (st, _, kads, kdes), (pool, phi) in zip(blk.ex, want):
        assert st == pool and kdes == pytest.approx(phi) and kads == pytest.approx(1.0)
    kin = LawLayerBlock(_model(LAWS["square_kinetic"], [Exchange(3, "P", 1e3, 1.0)], 2 * GT),
                        A, _cv())  # fmt: skip
    assert kin.ex[0][0] == 3 and kin.ex[0][3] == 1.0  # the kinetic square: no mapping


def test_reversible_square_keeps_a_rare_bare_form():
    """At pH 0 and pKa_red 16 the bare Red share is 1e-16, which
    1 − φ_H rounds to 0; computed on its own, a release of 1e16 s⁻¹ from bare Red folds to
    ≈ 1 s⁻¹ on pool 0, not 0."""
    sq = SurfaceSquare(pH=0.0, pKa_ox=5.0, pKa_red=16.0, ks_s=INF, kH_ox=INF, kH_red=INF)
    lay = SurfaceModel((_bv(INF),), GT, square=sq)
    blk = LawLayerBlock(_model(lay, [Exchange(0, "P", 0.0, 1e16)]), A, _cv())
    st, _, _, k = blk.ex[0]
    assert st == 0 and k == pytest.approx(1.0, rel=1e-9)


def test_reversible_square_jacobian_with_mapped_channels():
    """R11 on the mapped square: an exchange on HOx and a dissolution of HRed (its gate on
    φ·Γ of pool 0): solution.check_block within the R11 gates."""
    m = _model(LAWS["square_reversible"],
               [Exchange(3, "P", 1e3, 1.0), Dissolution(2, "Q", 1e-3, S0_mM=0.3)],
               2 * GT, _pq(0.1))  # fmt: skip
    blk = LawLayerBlock(m, A, _cv())
    rng = np.random.default_rng(5)
    for E in (-0.2, 0.0, 0.25):
        for amount in (None, 0.5):  # off the gate; inside it (u = ½ on φ·Γ_T·x)
            z = blk.initial(0.0, np.array([0.1, 0.0])) * (1 + 0.2 * rng.uniform(-1, 1, 2))
            h = np.full(blk.size, 1e-6)
            if amount is not None:
                z[0] = amount * blk.g_eps / (blk._dis_phi[0] * blk.gamma)
                h[0] = 1e-4 * blk.g_eps / (blk._dis_phi[0] * blk.gamma)
            err = solution.check_block(blk, 0.0, E, np.array([0.3, 0.2]), z, h_z=h)
            assert err["jacobian"] <= 1e-6 and err["outside"] <= 1e-9, (E, amount, err)
            assert err["identity"] <= 1e-8 and err["current"] <= 1e-12, (E, amount, err)


# ---------------------------------------------------------------- the envelope grading
def test_envelope_grades_every_coverage_the_layer_passes():
    """With an exchange, the step limit at each frozen-coverage jump
    E_s+(Σx) + ΔE_s(Σx) (the layer's coefficients × Σx, so its centre moves with the same
    factor as g) is at most that coverage's own grading there, for Σx in (2/g, Σx_max]
    sampled off the envelope's own samples; without an exchange the layer block's
    grading is unchanged."""
    lay = LAWS["phase_g4"]
    m = _model(lay, [Exchange(1, "P", 0.0, 2e-2)])
    w = _cv(-0.35, 0.35, 0.01)
    blk = LawLayerBlock(m, A, w)
    t1 = 0.7 / 0.01
    cuts, steps = blk.breakpoints(0.0, t1, -0.35, 0.01)
    edges = np.concatenate([[0.0], cuts, [t1]])
    for sx in (0.55, 0.7, 0.83, 0.97):
        ms = replace(lay, beta=4.0 * sx)
        lo, hi = surface.phase_spinodals_V(ms)
        e_jump = hi + surface.phase_fold_delay_V(ms, 0.01, True)
        t_jump = (e_jump + 0.35) / 0.01
        own = surface._phase_step_pieces(ms, 0.0, t1, -0.35, 0.01)
        h_own = next(p[2] for p in own if p[0] <= t_jump < p[1])
        h_env = steps[np.searchsorted(edges, t_jump, side="right") - 1]
        assert h_env <= h_own * (1 + 1e-12), sx
    bare = LawLayerBlock(_model(lay), A, w)
    ref = layers.SurfaceLayerBlock(lay, A, w).breakpoints(0.0, t1, -0.35, 0.01)
    got = bare.breakpoints(0.0, t1, -0.35, 0.01)
    np.testing.assert_array_equal(got[0], ref[0])
    np.testing.assert_array_equal(got[1], ref[1])


# ---------------------------------------------------------------- R6, G7 (the oracle)
CP = 0.1  # mM of P, the exchanged species, in the bulk
RHO, KADS = 1.5, 1e3  # Γ_max/Γ_T; k_ads M⁻¹ s⁻¹
ES, EV, V_R6 = -0.3, 0.4, 0.1  # the CV
E0_SOL = 0.1  # O + e⁻ ⇌ P in solution, k⁰ 1e-2 cm/s


def _r6_case(name):
    """(SurfaceModel, om.Layer, exchanged state) of R6's laws; the reversible square is a
    fast finite square in the oracle (k_s 1e6 s⁻¹, protonation k_H·10^-pH 1e7 s⁻¹)."""
    oc = om.Couple(0.0, 1, 50.0, 0.5)
    if name == "frumkin":
        return (SurfaceModel((_bv(),), GT, beta=0.5, lam=0.5),
                om.Layer((oc,), GT, beta=0.5, lam=0.5), 0)  # fmt: skip
    if name == "dispersion":
        return SurfaceModel((_bv(),), GT, sigma_E0_V=0.03), om.Layer((oc,), GT, sigma_E0_V=0.03,
                                                                     n_hermite=40), 0  # fmt: skip
    if name == "marcus":
        return (SurfaceModel((_bv(lambda_eV=0.8),), GT),
                om.Layer((om.Couple(0.0, 1, 50.0, 0.5, lambda_eV=0.8),), GT), 0)  # fmt: skip
    if name == "square_kinetic":
        return (
            SurfaceModel((_bv(),), GT, square=SQ_KIN),
            om.Layer((oc,), GT, square=om.Square(7.0, 5.0, 9.0, 20.0, 0.5, 1e9, 1e10)),
            2,
        )
    if name == "square_reversible":
        sq = replace(SQ_REV, pKa_red=7.5)  # HRed a third of the reduced pool
        return (SurfaceModel((_bv(INF),), GT, square=sq),
                om.Layer((om.Couple(0.0, 1, 1e6, 0.5),), GT,
                         square=om.Square(7.0, 5.0, 7.5, 1e6, 0.5, 1e14, 1e14)), 2)  # fmt: skip
    raise KeyError(name)


def _at_rest(lay, el, st, w):
    """(MixedModel without R_u, x0): uptake of P on state `st` balanced against its release
    at the start, k_ads·c_P·(ρ − 1) = k_des·x_st (one site; the dispersion's sites by the
    mean, so only near rest), and O at its Nernst share with P: the start at rest the
    oracle needs for order 2."""
    sol = MechanismSpec("s", (SpeciesSpec("P", 1e-5, CP),
                              SpeciesSpec("O", 1e-5, CP * math.exp(NF * (ES - E0_SOL)))),
                        (ElectronTransfer("O", "P", E0_SOL, 1, 1e-2),))  # fmt: skip
    probe = MixedModel(sol, lay, (Exchange(st, "P", KADS, 1.0),), Gamma_max_mol_cm2=RHO * GT)
    blk = LawLayerBlock(probe, 1e-6, w)
    c_bulk = np.array([s.c_mM for s in sol.species])
    x = blk.initial(ES, c_bulk).reshape(blk.ns, blk.nst)
    pool, phi = blk._lump(st)
    k_des = KADS * 1e-3 * CP * (RHO - 1.0) / float(np.mean(x[:, pool]) * phi)
    m = MixedModel(sol, lay, (Exchange(st, "P", KADS, k_des),), Gamma_max_mol_cm2=RHO * GT)
    return m, blk.initial(ES, c_bulk), k_des


def _oracle(m, olay, st, k_des, cell, x0, n_steps=32_000):
    """The oracle's run of R6/G7's model."""
    E, T = om.cv(ES, EV, V_R6)
    sp = [om.Species(s.name, s.D_cm2_s, s.c_mM) for s in m.solution.species]
    return om.solve(E, T, species=sp, couples=[om.SolutionCouple("O", "P", E0_SOL, 1, 1e-2)],
                    layer=olay, exchanges=[om.Exchange(st, "P", KADS, k_des)],
                    Gamma_max_mol_cm2=RHO * GT, cell=cell, n_steps=n_steps, x0=x0,
                    E_start=ES)  # fmt: skip


# measured (R_u 0 / 5e4 Ω; strict, Normal), oracle 32k steps: Frumkin 1.07e-6 / 1.03e-6,
# 1.67e-5 / 1.60e-5; dispersion 1.47e-6 / 1.33e-6, 2.23e-5 / 2.01e-5; Marcus 1.45e-6 /
# 1.30e-6, 2.24e-5 / 2.01e-5; kinetic square 1.08e-6 / 1.06e-6, 1.68e-5 / 1.64e-5;
# reversible square (oracle 16k, fast finite square) 1.38e-6 / 1.27e-6, 2.09e-5 / 1.94e-5.
# Normal's error is the solution grid's (mesh_refine 1), under the 1e-4 bound.
@pytest.mark.slow
@pytest.mark.parametrize("R", [0.0, 5e4])  # 5e4 Ω: i_p·R_u ≈ 5 mV at 1 mm²
@pytest.mark.parametrize("name", ["frumkin", "dispersion", "marcus", "square_kinetic",
                                  "square_reversible"])  # fmt: skip
def test_r6_coupled_case_against_the_oracle(name, R):
    """R6: each law with uptake and release of P (balanced at the start, so at rest),
    a solution couple O/P sharing P, one CV, R_u 0 and 5e4 Ω (C_dl 0): the mixed run at
    the strict preset within 1e-5 of i_p of tests/oracle_mixed.py (IE + ODE, written
    independently; bin means, bin 0 out; 32k steps, 16k for the fast finite square), and
    Normal within 1e-4. The dispersion starts near rest only (its sites balanced by their
    mean; the oracle's own sites from x0 None), measured within the same gate. The
    reversible square against a fast finite square: its exchange on HRed mapped onto the
    reduced pool with φ_H."""
    lay, olay, st = _r6_case(name)
    w = _cv(ES, EV, V_R6)
    m, x0, k_des = _at_rest(lay, EL, st, w)
    m = replace(m, Ru_ohm=R)
    x0_or = None if name in ("dispersion", "square_reversible") else x0  # oracle's own sites
    n = 16_000 if name == "square_reversible" else 32_000  # the measured settings
    ref = _oracle(m, olay, st, k_des, om.Cell(area_m2=A, Ru_ohm=R), x0_or, n_steps=n)
    r = mixed.simulate(m, EL, w, numerics=STRICT)
    assert om.error(r.current, ref.faradaic(r.time))[0] <= 1e-5
    r = mixed.simulate(m, EL, w)
    assert om.error(r.current, ref.faradaic(r.time))[0] <= 1e-4


@pytest.mark.slow
@pytest.mark.parametrize("geo, R", [("sphere", 0.0), ("sphere", 1e7), ("cylinder", 0.0),
                                    ("cylinder", 3e5)])  # fmt: skip
def test_g7_coupled_frumkin_on_sphere_and_cylinder(geo, R):
    """G7: R6's Frumkin case (g 1, uptake from P at rest) on a 10 µm sphere and a 10 µm
    × 1 mm cylinder, R_u 0 and > 0 (i_p·R_u ≈ 10 mV): the oracle's sphere kernel and the
    cylinder weights, strict within 2e-5 of i_p."""
    lay, olay, st = _r6_case("frumkin")
    el = Electrode(geometry=geo, radius_um=10.0, length_mm=1.0)
    w = _cv(ES, EV, V_R6)
    m, x0, k_des = _at_rest(lay, el, st, w)
    m = replace(m, Ru_ohm=R)
    cell = om.Cell(geometry=geo, area_m2=None, r0_m=10e-6, length_m=1e-3, Ru_ohm=R)
    ref = _oracle(m, olay, st, k_des, cell, x0)
    r = mixed.simulate(m, el, w, numerics=STRICT)
    assert om.error(r.current, ref.faradaic(r.time))[0] <= 2e-5


# ---------------------------------------------------------------- R7, I3 (the phase law)
def _r7_model(g):
    """Phase layer (k_s 100 s⁻¹, β = g) releasing its oxidised state (k_des 5e-3 s⁻¹) into
    P (a trace in the bulk, so the start is the phase-start rule's), two cycles at 10 mV/s: the
    layer drains to ~0.45 Γ_T, so the jumps move and g_eff falls below 2 in the second cycle."""
    lay = SurfaceModel((_bv(100.0),), GT, beta=g)
    m = _model(lay, [Exchange(1, "P", 0.0, 5e-3)], sol=_pq(1e-9))
    lo, hi = -0.35 - 0.02 * (g - 4), 0.35 + 0.02 * (g - 4)
    return m, _cv(lo, hi, 0.01, n_cycles=2), lo, hi


# measured: g 3 2.9e-7, g 4 3.2e-7 of i_p (Normal and strict alike); at g 7 the oracle does
# not reach its asymptotic range on affordable graded grids (Richardson moves 2–4e-5 with
# the windows) while the mixed run is converged in steps (I3), rtol and mesh (strict)
@pytest.mark.slow
@pytest.mark.parametrize("g", [3.0, 4.0])
def test_r7_phase_law_draining_against_the_oracle(g):
    """R7: the phase law with a release draining it during two cycles, against the
    oracle on nodes graded around the jumps it finds on a coarse run (h_min T/256000 and
    T/512000, Richardson-extrapolated: second order), within 1e-5 of i_p."""
    m, w, lo, hi = _r7_model(g)
    r = mixed.simulate(m, EL, w)
    x0 = LawLayerBlock(m, A, w).initial(lo, np.array([1e-9, 0.0]))
    E, T = om.cv(lo, hi, 0.01, cycles=2)
    kw = dict(species=[om.Species("P", 1e-5, 1e-9)],
              layer=om.Layer((om.Couple(0.0, 1, 100.0, 0.5),), GT, beta=g),
              exchanges=[om.Exchange(1, "P", 0.0, 5e-3)], x0=x0)  # fmt: skip
    coarse = om.solve(E, T, n_steps=8000, **kw)
    i = np.abs(coarse.i_F)
    k = np.nonzero((i[1:-1] > i[:-2]) & (i[1:-1] >= i[2:]) & (i[1:-1] > 0.03 * i.max()))[0] + 1
    assert k.size >= 3  # the jumps move as the layer drains
    refs = [om.solve(E, T, t_nodes=om.graded_nodes(T, T / 16000, [(coarse.t[j], 2.0, h)
                                                                for j in k]), **kw)
            .faradaic(r.time) for h in (T / 256000, T / 512000)]  # fmt: skip
    ref = refs[1] + (refs[1] - refs[0]) / 3.0
    assert om.error(r.current, ref)[0] <= 1e-5


@pytest.mark.slow
@pytest.mark.parametrize("g", [4.0, 7.0])
def test_i3_halving_the_envelope_steps(g, monkeypatch):
    """On R7's runs, halving every step limit of the envelope grading moves the current
    by ≤ 1e-6 of i_p (measured 2.5e-9 at g 4, 4.6e-9 at g 7); the strict preset (rtol
    1e-10, mesh × 4) by ≤ 1e-6 too: the run is converged in steps, tolerance and mesh."""
    m, w, *_ = _r7_model(g)
    base = mixed.simulate(m, EL, w).current
    strict = mixed.simulate(m, EL, w, numerics=STRICT).current
    orig = mixed._envelope_pieces
    monkeypatch.setattr(mixed, "_envelope_pieces",
                        lambda *a: [(p, q, h / 2) for p, q, h in orig(*a)])  # fmt: skip
    half = mixed.simulate(m, EL, w).current
    ip = np.max(np.abs(base))
    assert np.max(np.abs(half - base)) <= 1e-6 * ip
    assert np.max(np.abs(strict - base)) <= 1e-6 * ip
