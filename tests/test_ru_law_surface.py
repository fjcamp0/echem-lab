"""R_u laws and R_p on surface layers and films.

surface.simulate takes `resistance` (an elements.SeriesResistance) and
`R_p_ohm`; behind R_u they run on the native core only (layers/films/transport_films pass
them to solution.simulate). Checks:

- R_red = R_ox equals the constant R_u (layer, film, D(θ) film, a CPE behind R_u);
  ConstantResistance(R) is model.Ru_ohm = R on every path, the old ones included;
- the mixing law 300 → 150 Ω on the layer (the module's layer on its CV, −0.4 →
  0.4 V at 0.1 V/s) through surface.simulate against a hand integration of the layer, in
  surface.simulate's convention (faradaic averaged, charging sampled; ≤ 1e-5 of i_p);
- a film's "S1" reads its mean oxidised fraction, and the law's curve lies between the
  constant R_red and R_ox runs;
- R_p without R_u is E/R_p added exactly; behind R_u on a near-blank layer, the closed
  form of R_u + (C_dl ∥ R_p);
- the routing table: a reversible or slow layer goes to the core with a note,
  g < 0 and C_dl = 0 above K 300 are refused, programmes run, a law with
  model.Ru_ohm, a dispersed layer, an amount key, and paths routed off;
- no negligible shortcut with a law or R_p behind R_u: the core runs them.
"""

import math
from dataclasses import replace

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from echemlab import films, layers, solution, surface, transport_films
from echemlab.elements import ConstantResistance, MixingResistance, SigmoidResistance
from echemlab.params import Acquisition, Pulse, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

FARADAY = 96485.33212
F_RT = FARADAY / (8.314462618 * 298.15)
AREA = 7.2e-6  # m² (wooster2001's GC)
GAMMA = 1e-8  # mol cm⁻²
KS, ALPHA = 100.0, 0.5
CDL = 1.4e-6  # F
LAW_CV = Waveform(technique="CV", E_start=-0.4, E_vertex=0.4, scan_rate_V_s=0.1)
LAYER = SurfaceModel(couples=(SurfaceCouple(ks_s=KS, alpha=ALPHA),), Gamma_mol_cm2=GAMMA)
FILM = replace(LAYER, tau_film_s=0.5)
MIX = MixingResistance(300.0, 150.0)


def _t(n=401, wave=LAW_CV):
    """n output times over the programme."""
    return np.linspace(0.0, surface.duration(wave), n)


def _rel(a, b):
    """max |a − b| over the peak of b."""
    return float(np.max(np.abs(a - b)) / np.max(np.abs(b)))


# ---- equal ends, ConstantResistance --------------------------------------------------------


@pytest.mark.parametrize(
    "model, cpe",
    [
        (LAYER, None),
        (LAYER, (CDL, 0.9)),  # the CPE's ladder as the core's series element behind the law
        (FILM, None),
        (replace(FILM, tau_ratio=3.0), None),  # D(θ): transport_films' block, "mean.theta"
    ],
    ids=["layer", "layer+cpe", "film", "film D(θ)"],
)
def test_equal_ends_are_the_constant_ru(model, cpe):
    """MixingResistance(300, 300) through surface.simulate equals model.Ru_ohm = 300 on the
    same core path (∂R/∂θ = 0: 1e-10 of the peak), and records the law and its key."""
    t = _t(201)
    cdl = 0.0 if cpe else CDL
    ref = surface.simulate(replace(model, Ru_ohm=300.0), AREA, LAW_CV, t, Cdl_F=cdl, cpe=cpe)
    got = surface.simulate(model, AREA, LAW_CV, t, Cdl_F=cdl, cpe=cpe,
                           resistance=MixingResistance(300.0, 300.0))  # fmt: skip
    assert _rel(got.current, ref.current) < 1e-10
    assert got.metadata["surface_path"] == ref.metadata["surface_path"]
    key = {None: "S1", 1.0: "mean.S1", 3.0: "mean.theta"}[
        None if model.tau_film_s is None else model.tau_ratio
    ]
    assert got.metadata["resistance"]["reads"] == key
    assert "R_u law MixingResistance" in got.metadata["regime"]


@pytest.mark.parametrize(
    "model", [LAYER, replace(LAYER, couples=(SurfaceCouple(),))], ids=["core", "held"]
)
def test_constant_resistance_is_model_ru(model):
    """ConstantResistance(R) is model.Ru_ohm = R, bit for bit, on the core and on a held
    class's old path (a reversible layer stays on _ohmic_layer: no law to read)."""
    t = _t(201)
    ref = surface.simulate(replace(model, Ru_ohm=300.0), AREA, LAW_CV, t, Cdl_F=CDL)
    got = surface.simulate(model, AREA, LAW_CV, t, Cdl_F=CDL, resistance=ConstantResistance(300.0))
    assert np.array_equal(got.current, ref.current)
    assert got.metadata == ref.metadata


# ---- the hand integration through surface.simulate -------------------------------------


def _hand_averaged(r_red, r_ox, t_out, R_p=math.inf, r_of=None):
    """The hand integration of the layer at C_dl = CDL, in surface.simulate's
    convention: Radau at rtol 1e-12 on (θ, E_eff); the faradaic current averaged over
    surface._interval_average's bins from θ, the charging (E − E_eff)/R − i_F sampled
    (R_p's E_eff/R_p in it). R = R_red·(1 − θ) + R_ox·θ, or r_of(θ, E_eff)."""
    if r_of is None:

        def r_of(th, x):
            """The mixing law in the oxidised fraction θ."""
            return r_red * (1 - th) + r_ox * th

    fag = FARADAY * AREA * GAMMA * 1e4

    def rate(th, x):
        """dθ/dt (s⁻¹), E0 = 0."""
        return KS * ((1 - th) * math.exp(ALPHA * F_RT * x) - th * math.exp(-(1 - ALPHA) * F_RT * x))

    v, e1, e2 = LAW_CV.scan_rate_V_s, LAW_CV.E_start, LAW_CV.E_vertex
    tv = (e2 - e1) / v

    def applied(t):
        """E(t) of the CV."""
        return e1 + v * t if t <= tv else e2 - v * (t - tv)

    def f(t, y):
        th, x = y
        dth = rate(th, x)
        return [dth, ((applied(t) - x) / r_of(th, x) - fag * dth - x / R_p) / CDL]

    y0, sols = [1.0 / (1.0 + math.exp(-F_RT * e1)), e1], []
    for a, b in ((0.0, tv), (tv, 2 * tv)):
        s = solve_ivp(f, (a, b), y0, method="Radau", rtol=1e-12, atol=[1e-14, 1e-13],
                      dense_output=True)  # fmt: skip
        y0 = s.y[:, -1]
        sols.append(s)

    def state(tq):
        """(θ, E_eff) at the times tq."""
        tq = np.atleast_1d(tq)
        return np.array([sols[0 if q <= tv else 1].sol(q) for q in tq]).T

    th, x = state(t_out)
    E = np.array([applied(q) for q in t_out])
    total = (E - x) / np.array([r_of(a, b) for a, b in zip(th, x)])
    i_f = fag * np.array([rate(a, b) for a, b in zip(th, x)])
    averaged = fag * surface._interval_average(t_out, lambda tq: state(tq)[0], LAW_CV)
    return total - i_f + averaged


def test_mixing_law_through_surface():
    """surface.simulate with MixingResistance(300, 150) on the layer at C_dl 1.4 µF
    within 1e-5 of i_p of the hand integration (the law moves the curve 16–20 % of i_p);
    t = 0 excluded (its own convention)."""
    t = _t(801)
    got = surface.simulate(LAYER, AREA, LAW_CV, t, Cdl_F=CDL, resistance=MIX).current
    ref = _hand_averaged(300.0, 150.0, t)
    assert _rel(got[1:], ref[1:]) < 1e-5


# ---- films ---------------------------------------------------------------------------------


@pytest.mark.slow
@pytest.mark.parametrize("model", [FILM, replace(FILM, couples=(SurfaceCouple(),))],
                         ids=["kinetic", "nernst"])  # fmt: skip
def test_film_mixing_law_mirrors_and_moves_the_curve(model):
    """A film behind MixingResistance reading its mean oxidised fraction. With α = 0.5,
    E0 = 0 and a CV symmetric about 0 V, swapping R_red and R_ox mirrors the run (i(t) =
    −i'(t + T/2); within 1e-5 of the peak: the reverse leg starts from the
    forward leg's end state, not from rest, which breaks the mirror by ~2e-6), and the law
    moves the curve by > 1 % of the peak from both constant ends (the law is read)."""
    t = _t(201)
    got = surface.simulate(model, AREA, LAW_CV, t, Cdl_F=CDL, resistance=MIX)
    swap = surface.simulate(model, AREA, LAW_CV, t, Cdl_F=CDL,
                            resistance=MixingResistance(150.0, 300.0))  # fmt: skip
    assert _rel(got.current[1:100], -swap.current[101:200]) < 1e-5
    for r in (300.0, 150.0):
        const = surface.simulate(replace(model, Ru_ohm=r), AREA, LAW_CV, t, Cdl_F=CDL)
        assert _rel(got.current, const.current) > 1e-2
    assert got.metadata["resistance"]["reads"] == "mean.S1"
    assert got.metadata["surface_path"] == surface.FILM_CORE_PATH_NOTE


def test_film_reads_an_explicit_key():
    """A key other than the default "S1" is passed as given (e.g. the reduced fraction)."""
    law = MixingResistance(150.0, 300.0, "mean.S0")
    assert surface._film_reads(FILM, law) is law
    assert surface._film_reads(FILM, MIX).reads == "mean.S1"
    assert surface._film_reads(replace(FILM, tau_ratio=3.0), MIX).reads == "mean.theta"


# ---- R_p -------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model, kw",
    [
        (LAYER, {"Cdl_F": CDL}),
        (replace(LAYER, couples=(SurfaceCouple(),)), {"Cdl_F": CDL}),  # closed form
        (LAYER, {"cpe": (CDL, 0.9)}),
        (FILM, {}),
    ],
    ids=["layer", "reversible", "cpe", "film"],
)
def test_rp_without_ru_is_e_over_rp(model, kw):
    """No R_u: E_eff = E, so R_p adds E/R_p to the run exactly, on every path."""
    t = _t(201)
    plain = surface.simulate(model, AREA, LAW_CV, t, **kw)
    got = surface.simulate(model, AREA, LAW_CV, t, R_p_ohm=1e4, **kw)
    assert np.array_equal(got.current, plain.current + plain.potential / 1e4)
    assert got.metadata["R_p_ohm"] == 1e4 and got.metadata["parallel"] == surface.PARALLEL_NOTE


def test_rp_behind_ru_on_a_near_blank_layer_is_the_closed_form():
    """A layer of negligible Γ behind R_u 300 Ω with C_dl and R_p 10 kΩ: the current is
    the R_u + (C_dl ∥ R_p) circuit's from E_eff(0) = E_start (≤ 1e-6 of its peak, t > 0)."""
    blank = replace(LAYER, Gamma_mol_cm2=1e-18, Ru_ohm=300.0)
    t = _t(401)
    got = surface.simulate(blank, AREA, LAW_CV, t, Cdl_F=CDL, R_p_ohm=1e4)
    assert got.metadata["R_p_ohm"] == 1e4 and "R_p = 1e+04 Ω" in got.metadata["regime"]
    v, e1, e2 = LAW_CV.scan_rate_V_s, LAW_CV.E_start, LAW_CV.E_vertex
    tv = (e2 - e1) / v

    def applied(tq):
        return e1 + v * tq if tq <= tv else e2 - v * (tq - tv)

    def f(tq, y):
        return [((applied(tq) - y[0]) / 300.0 - y[0] / 1e4) / CDL]

    x = np.empty_like(t)
    y0 = [e1]
    for a, b in ((0.0, tv), (tv, 2 * tv)):
        s = solve_ivp(f, (a, b), y0, method="Radau", rtol=1e-12, atol=1e-14, dense_output=True)
        sel = (t >= a) & (t <= b)
        x[sel] = s.sol(t[sel])[0]
        y0 = s.y[:, -1]
    ref = (np.array([applied(q) for q in t]) - x) / 300.0
    assert _rel(got.current[1:], ref[1:]) < 1e-6


# ---- the routing table --------------------------------------------------------------

REV = replace(LAYER, couples=(SurfaceCouple(),))  # reversible: Nernst constraints behind R_u
SLOW = replace(LAYER, couples=(SurfaceCouple(ks_s=0.5),))  # k_s·t_scale 0.13 < 1: held
REPULSIVE = replace(LAYER, gamma=0.5)  # g < 0: held
HUGE_KS = replace(LAYER, couples=(SurfaceCouple(ks_s=1e12),))  # K > 300 even at 1e-6 Ω
REV_REPULSIVE = replace(REV, gamma=0.5)  # g < 0 at equilibrium: refused behind R_u, limit
FAST = replace(LAYER, couples=(SurfaceCouple(ks_s=1e4),))  # K ≈ 2e3 behind 300 Ω at C_dl 0


@pytest.mark.parametrize(
    "model, cdl, kind",
    [(REV, CDL, None), (SLOW, CDL, "slow"), (REPULSIVE, CDL, "repulsive"),
     (FAST, 0.0, "feedback"), (FAST, CDL, None), (LAYER, CDL, None)],
)  # fmt: skip
def test_hold_reason_names_each_class(model, cdl, kind):
    """_hold_reason gives _held_back's class by name (behind R_u 300 Ω); _held_back is
    unchanged (True exactly for a class). A reversible layer is no class
    (Nernst constraints), "reversible" again with constraints=False (R_p's case)."""
    ohmic = replace(model, Ru_ohm=300.0)
    assert surface._hold_reason(ohmic, AREA, LAW_CV, cdl)[0] == kind
    assert surface._held_back(ohmic, AREA, LAW_CV, cdl) is (kind is not None)
    if model is REV:
        assert surface._hold_reason(ohmic, AREA, LAW_CV, cdl, constraints=False)[0] == "reversible"


@pytest.mark.parametrize("cell", ["law", "rp"])
@pytest.mark.parametrize("model, kind", [(REV, "reversible"), (SLOW, "slow")])
def test_held_classes_run_on_the_core_with_a_law_or_rp(model, kind, cell):
    """A reversible or slow layer with a law or R_p (behind R_u) runs on the
    core, with a note naming the class; without them it stays on its old path."""
    t = _t(201)
    kw = {"resistance": MIX} if cell == "law" else {"R_p_ohm": 1e5}
    model_kw = model if cell == "law" else replace(model, Ru_ohm=300.0)
    res = surface.simulate(model_kw, AREA, LAW_CV, t, Cdl_F=CDL, **kw)
    assert res.metadata["surface_path"] == surface.CORE_PATH_NOTE
    assert np.all(np.isfinite(res.current))
    if model is REV:
        # with a law the Nernst constraints, no class; with R_p too
        assert "surface_path_held" not in res.metadata
        assert res.metadata["layer_form"] == layers.REVERSIBLE_NOTE
        return
    assert res.metadata["surface_path_held"] == surface.CELL_HELD_NOTES[kind]
    old = surface.simulate(replace(model, Ru_ohm=300.0), AREA, LAW_CV, t, Cdl_F=CDL)
    assert "surface_path" not in old.metadata or old.metadata["surface_path"] != (
        surface.CORE_PATH_NOTE
    )


@pytest.mark.parametrize(
    "model, cdl, match",
    [(REPULSIVE, CDL, "repulsive Frumkin"), (FAST, 0.0, r"K = .* > 300.*give C_dl > 0")],
)
@pytest.mark.parametrize("cell", ["law", "rp"])
def test_classes_the_core_cannot_take_are_refused(model, cdl, match, cell):
    """g < 0 and C_dl = 0 above K 300 are refused with a law or R_p behind R_u
    (by name, before any run); with C_dl > 0 the fast layer routes to the core."""
    kw = {"resistance": MIX} if cell == "law" else {"R_p_ohm": 1e5}
    m = model if cell == "law" else replace(model, Ru_ohm=300.0)
    with pytest.raises(ValueError, match=match):
        surface.simulate(m, AREA, LAW_CV, _t(51), Cdl_F=cdl, **kw)
    assert surface._cell_route(replace(FAST, Ru_ohm=300.0), None, AREA, LAW_CV, CDL) == (
        "layer",
        None,
    )


def test_route_held_switch_lets_the_refused_classes_through(monkeypatch):
    """ROUTE_HELD_LAYERS_TO_CORE (tests, benchmarks) routes them as it does without a law."""
    monkeypatch.setattr(surface, "ROUTE_HELD_LAYERS_TO_CORE", True)
    route = surface._cell_route(replace(REPULSIVE, Ru_ohm=300.0), None, AREA, LAW_CV, CDL)
    assert route == ("layer", None)


@pytest.mark.parametrize(
    "switch, model",
    [
        ("ROUTE_LAYERS_TO_CORE", LAYER),
        ("ROUTE_TRANSPORT_FILMS_TO_CORE", replace(FILM, tau_ratio=3.0)),
    ],
)
def test_paths_routed_off_are_refused(monkeypatch, switch, model):
    """With the core routed off, a law has no path: refused by name (a D(θ) film; the
    single-τ film's switch went with its old paths)."""
    monkeypatch.setattr(surface, switch, False)
    with pytest.raises(ValueError, match=f"no native-core path .*{switch}"):
        surface.simulate(model, AREA, LAW_CV, _t(51), Cdl_F=CDL, resistance=MIX)


STAIR = replace(LAW_CV, acquisition=Acquisition("staircase", "averaged", step_V=0.01, gamma=1.0))
CA = Waveform(technique="CA", E_start=-0.4, E_step=0.3, duration_s=0.05)
DPV = Waveform("DPV", E_start=-0.3, pulse=Pulse(E_end=0.3, step_V=0.01, t_pulse_s=0.05,
                                                t_base_s=0.45, pulse_V=0.05))  # fmt: skip


@pytest.mark.parametrize("wave", [STAIR, CA, DPV], ids=["staircase", "CA", "DPV"])
@pytest.mark.parametrize("kw", [{"resistance": MIX}, {"R_p_ohm": 1e4}], ids=["law", "rp"])
def test_programmes_run_with_a_law_or_rp(wave, kw):
    """A staircase, a step or a pulse with a law or R_p runs on the core (it used to be
    refused by name, CELL_REFUSALS["programme"]); its record names them
    (tests/test_ru_law_cell.py checks the values)."""
    res = surface.simulate(LAYER, AREA, wave, Cdl_F=CDL, **kw)
    assert np.all(np.isfinite(res.current))
    if "resistance" in kw:
        assert res.metadata["resistance"]["law"] == "MixingResistance"
        assert "R_u law MixingResistance" in res.metadata["regime"]
    else:
        assert res.metadata["R_p_ohm"] == 1e4


@pytest.mark.parametrize(
    "model, kw, match",
    [
        (replace(LAYER, Ru_ohm=10.0), {"resistance": MIX}, "one or the other"),
        (LAYER, {"R_p_ohm": 0.0}, "R_p must be > 0"),
        (LAYER, {"R_p_ohm": math.nan}, "R_p must be > 0"),
        (replace(LAYER, sigma_E0_V=0.05), {"resistance": MIX}, "dispersed layer"),
        (LAYER, {"resistance": MixingResistance(300.0, 150.0, "Gamma.S1")}, "is an amount"),
        (LAYER, {"resistance": MixingResistance(300.0, 150.0, "S7")}, "content does not hold"),
        (replace(FILM, tau_ratio=1e3), {"resistance": MIX}, "tau_ratio = 1000 behind R_u"),
    ],
    ids=["law+Ru", "rp0", "rpnan", "dispersion", "amount", "key", "ratio"],
)
def test_validation(model, kw, match):
    """One R_u; R_p > 0; a law reading the state needs a fraction the block holds; the
    model's own rules behind R_u's bound (the D(θ) ratio)."""
    with pytest.raises(ValueError, match=match):
        surface.simulate(model, AREA, LAW_CV, _t(51), Cdl_F=CDL, **kw)


def _sigmoid_r(law):
    """The sigmoid's R(E_eff), written out (no elements code): R_red below E_s, R_ox above."""

    def r_of(th, x):
        """R at E_eff = x (θ unused)."""
        s = 1.0 / (1.0 + math.exp(-(x - law.E_s) / law.w))
        return law.R_red * (1 - s) + law.R_ox * s

    return r_of


@pytest.mark.slow  # ~7-8 s
def test_sigmoid_on_a_layer_records_the_core_check():
    """A sigmoid reads E_eff (no block key); at C_dl = 0 the core's root-check counts come
    through, at C_dl > 0 whether E_eff jumped and the current is the hand
    integration's with R(E_eff), not R(E) (≤ 1e-6 of i_p)."""
    law = SigmoidResistance(300.0, 150.0, 0.0, 0.02)
    t = _t(201)
    root = surface.simulate(LAYER, AREA, LAW_CV, t, resistance=law).metadata["resistance"]
    assert root["reads"] is None and root["uniqueness"]
    ode = surface.simulate(LAYER, AREA, LAW_CV, t, Cdl_F=CDL, resistance=law)
    assert ode.metadata["resistance"]["e_eff_jumped"] is False
    assert ode.metadata["resistance"]["R_min_ohm"] == 150.0
    ref = _hand_averaged(0.0, 0.0, t, r_of=_sigmoid_r(law))
    assert _rel(ode.current[1:], ref[1:]) < 1e-6


def test_law_with_rp_behind_ru_is_the_hand_integration():
    """MixingResistance(300, 150) and R_p 10 kΩ on the layer at C_dl 1.4 µF: the hand
    integration with E_eff/R_p on the Kirchhoff row, ≤ 1e-6 of i_p (R_p moves the curve
    ~57 % of i_p)."""
    t = _t(401)
    got = surface.simulate(LAYER, AREA, LAW_CV, t, Cdl_F=CDL, resistance=MIX, R_p_ohm=1e4)
    ref = _hand_averaged(300.0, 150.0, t, R_p=1e4)
    assert _rel(got.current[1:], ref[1:]) < 1e-6
    assert "R_u law MixingResistance (150–300 Ω" in got.metadata["regime"]
    assert got.metadata["regime"].endswith("R_p = 1e+04 Ω")
    assert "R_u = 300 Ω" not in got.metadata["regime"]


# ---- negligible ------------------------------------------------------------------------------


def test_negligible_rp_takes_the_bounded_limit():
    """R_p 10 MΩ behind 10 µΩ is the
    R_u → 0 limit (it once ran on the core), its bound recorded (≤ CELL_SHORTCUT_TOL): the plain
    layer + E/R_p."""
    t = _t(201)
    plain = surface.simulate(LAYER, AREA, LAW_CV, t)
    got = surface.simulate(replace(LAYER, Ru_ohm=1e-5), AREA, LAW_CV, t, R_p_ohm=1e7)
    route = got.metadata["cell_route"]
    assert route["route"] == "R_u → 0 limit" and route["bound"] <= surface.CELL_SHORTCUT_TOL
    assert got.metadata["R_p_ohm"] == 1e7 and "parallel" not in got.metadata
    assert _rel(got.current, plain.current + plain.potential / 1e7) < 1e-12


def test_a_tiny_law_keeps_the_cores_checks():
    """A law of 10 µΩ at C_dl = 0 keeps the core's checks
    whatever R's size (it takes the bounded R_u → 0 limit): a key the layer does
    not hold is refused, and a sigmoid with three Kirchhoff roots at t = 0 too."""
    t = _t(201)
    got = surface.simulate(LAYER, AREA, LAW_CV, t, resistance=MixingResistance(1e-5, 5e-6))
    # within its bound the R_u → 0 limit, the law recorded
    assert got.metadata["cell_route"]["route"] == "R_u → 0 limit"
    assert got.metadata["resistance"]["reads"] == "S1"
    with pytest.raises(ValueError, match="S7"):
        surface.simulate(LAYER, AREA, LAW_CV, t, resistance=MixingResistance(1e-5, 5e-6, "S7"))
    lsv = Waveform(technique="LSV", E_start=0.1, E_vertex=0.1001, scan_rate_V_s=0.1)
    blank = replace(LAYER, Gamma_mol_cm2=1e-18)
    law = SigmoidResistance(1e-5, 5e-6, 0.1 - 7.5e-11, 1e-13)
    with pytest.raises(solution.KirchhoffMultipleRootsError):
        surface.simulate(blank, AREA, lsv, resistance=law, R_p_ohm=1e4)


def test_direct_core_calls_name_the_law():
    """layers.simulate called directly with a law (model.Ru_ohm its
    bound) gives surface.simulate's current (to rounding) and names the law in its regime,
    not "R_u = R_max Ω"; R_p alone appends to the regime (given as a string, as
    solution.simulate takes it)."""
    t = _t(201)
    via = surface.simulate(LAYER, AREA, LAW_CV, t, Cdl_F=CDL, resistance=MIX)
    got = layers.simulate(replace(LAYER, Ru_ohm=300.0), AREA, LAW_CV, t, Cdl_F=CDL,
                          resistance=MIX)  # fmt: skip
    assert _rel(got.current, via.current) < 1e-12  # surface rescales by FΓA
    assert "R_u law MixingResistance (150–300 Ω" in got.metadata["regime"]
    assert "R_u = 300 Ω" not in got.metadata["regime"]
    rp = layers.simulate(replace(LAYER, Ru_ohm=300.0), AREA, LAW_CV, t, Cdl_F=CDL,
                         R_p_ohm="1e4")  # fmt: skip
    assert rp.metadata["regime"].endswith("R_p = 1e+04 Ω")


@pytest.mark.slow
def test_film_law_reads_the_oxidised_fraction():
    """A thin film (τ_film 1 ms, uniform) behind
    MixingResistance(300, 150) is the layer behind it within 3e-3 of i_p (measured
    1e-3), where the swapped law, a film reading its reduced fraction, is 0.14 off."""
    t = _t(201)
    lay = surface.simulate(LAYER, AREA, LAW_CV, t, Cdl_F=CDL, resistance=MIX).current
    thin = surface.simulate(replace(FILM, tau_film_s=1e-3), AREA, LAW_CV, t, Cdl_F=CDL,
                            resistance=MIX)  # fmt: skip
    assert _rel(thin.current, lay) < 3e-3


@pytest.mark.slow
def test_film_rp_and_d_theta_law_called_directly():
    """R_p 10 kΩ behind R_u 30 Ω on a film adds about
    E/R_p for t > 0 (within 5 % of its peak, measured 0.85 %: E_eff ≠ E moves the wave);
    transport_films.simulate with
    an unequal law reading "mean.theta" equals surface.simulate's D(θ) run and differs
    from both constant ends by > 1 % of the peak."""
    t = _t(201)
    film = replace(FILM, Ru_ohm=30.0)
    plain = surface.simulate(film, AREA, LAW_CV, t, Cdl_F=CDL)
    got = surface.simulate(film, AREA, LAW_CV, t, Cdl_F=CDL, R_p_ohm=1e4)
    # t = 0 excluded: the core starts at rest with E_eff = E_start, no current
    off = _rel(got.current[1:] - plain.current[1:], plain.potential[1:] / 1e4)
    assert 1e-3 < off < 5e-2  # > 0: R_p is on the Kirchhoff row, not added after
    dth = replace(FILM, tau_ratio=3.0)
    via = surface.simulate(dth, AREA, LAW_CV, t, Cdl_F=CDL, resistance=MIX)
    law = MixingResistance(300.0, 150.0, "mean.theta")
    direct = transport_films.simulate(replace(dth, Ru_ohm=300.0), AREA, LAW_CV, t_eval=t,
                                      Cdl_F=CDL, resistance=law)  # fmt: skip
    assert _rel(direct.current, via.current) < 1e-12
    assert "R_u law MixingResistance" in direct.metadata["regime"]
    for r in (300.0, 150.0):
        const = surface.simulate(replace(dth, Ru_ohm=r), AREA, LAW_CV, t, Cdl_F=CDL)
        assert _rel(direct.current, const.current) > 1e-2


def test_pass_through_signatures():
    """layers, films and transport_films take `resistance` and `R_p_ohm` by keyword."""
    import inspect

    for fn in (layers.simulate, layers._simulate_parts, films.simulate, transport_films.simulate):
        params = inspect.signature(fn).parameters
        assert params["resistance"].kind is inspect.Parameter.KEYWORD_ONLY
        assert params["R_p_ohm"].default == math.inf


def test_held_classes_at_cdl_zero_above_k_are_refused():
    """A reversible (or slow) layer at C_dl = 0 with K > 300 is refused
    like the feedback class, not routed (reversible, Γ 1e-8, 300 Ω: K ≈ 2e5)."""
    # a reversible layer is Nernst constraints, no K limit; with R_p too (it used to keep
    # the Butler–Volmer stand-in and so the refusal)
    for rp in (math.inf, 1e5):
        got = surface._cell_route(replace(REV, Ru_ohm=300.0), None, AREA, LAW_CV, 0.0, R_p_ohm=rp)
        assert got == ("layer", None)
    slow = replace(SLOW, Ru_ohm=1e6)  # K ≈ 338
    assert surface._hold_reason(slow, AREA, LAW_CV, 0.0)[0] == "slow"
    with pytest.raises(ValueError, match="give C_dl > 0"):
        surface._cell_route(slow, None, AREA, LAW_CV, 0.0)
    assert surface._cell_route(replace(SLOW, Ru_ohm=300.0), None, AREA, LAW_CV, 0.0) == (
        "layer",
        "slow",
    )


def test_constant_resistance_validates_like_model_ru():
    """ConstantResistance(R) checks the model at R_u = R (the D(θ) ratio)."""
    with pytest.raises(ValueError, match="tau_ratio = 1000 behind R_u"):
        surface.simulate(replace(FILM, tau_ratio=1e3), AREA, LAW_CV, _t(51),
                         resistance=ConstantResistance(1e-10))  # fmt: skip


# ---- the θ gradient's cost (part 1) ---------------------------------------------------


def _columnwise_gradient(block, key, z):
    """The earlier reference: 2m scalar content calls."""
    g = np.empty(z.size)
    for j in range(z.size):
        h = 1e-6 * max(abs(z[j]), 1e-3)
        zp, zm = z.copy(), z.copy()
        zp[j] += h
        zm[j] -= h
        g[j] = (float(block.content(zp)[key]) - float(block.content(zm)[key])) / (2 * h)
    return g


@pytest.mark.parametrize(
    "model, key",
    [(replace(FILM, Ru_ohm=300.0), "mean.S1"),
     (replace(FILM, Ru_ohm=300.0, tau_ratio=3.0), "mean.theta"),
     (replace(LAYER, couples=(SurfaceCouple(ks_s=100.0, E0=-0.05),
                              SurfaceCouple(ks_s=100.0, E0=0.05)), Ru_ohm=300.0), "S1")],
    ids=["film", "d_theta_film", "two_couple_layer"],
)  # fmt: skip
def test_batched_theta_gradient_is_the_columnwise_one(model, key):
    """The θ gradient's 2m shifted states go to the block's content in one (m, 2m)
    call (the frozen content takes z (m, n)); it equals the 2m scalar calls ≤ 1e-7 of its
    largest entry (round-off) (the film's θ gradient cost ×5.9 → ×1.7 of a constant R_u)."""
    if model.tau_film_s is not None:
        block = films.make_film_block(model, AREA, LAW_CV, CDL)
    else:
        block = layers.make_block(model, AREA, LAW_CV, CDL)
    z = block.initial(-0.02, np.zeros(0)).astype(float)
    rng = np.random.default_rng(3)
    z[:-1] += 1e-3 * rng.standard_normal(z.size - 1)  # off the equilibrium start
    calls = []
    real = block.content

    def counted(zz):
        calls.append(np.shape(zz))
        return real(zz)

    block.content = counted
    got = solution._content_gradient(block, key, z)
    block.content = real
    assert len(calls) == 1 and calls[0] == (z.size, 2 * z.size)
    ref = _columnwise_gradient(block, key, z)
    # the same differences summed in another order: round-off of h ~ 1e-9 (≈ 1e-8 seen)
    assert np.max(np.abs(got - ref)) <= 1e-7 * np.max(np.abs(ref))
    assert np.max(np.abs(ref)) > 0


def test_film_x_of_batch_is_columnwise():
    """KDeviationFilmBlock.x_of on a batch computes p once per distinct e_r (one
    vectorised _p_cols call over them); each column equals the single-state
    call exactly."""
    block = films.make_film_block(replace(FILM, Ru_ohm=300.0), AREA, LAW_CV, CDL)
    z = block.initial(0.01, np.zeros(0)).astype(float)
    zs = np.stack([z, z + 1e-4, z, z - 2e-4], axis=1)
    zs[-1, 1] = 0.03
    calls = []
    cols_orig = block._p_cols
    block._p_cols = lambda e: (calls.extend(np.atleast_1d(e)), cols_orig(e))[1]
    got = block.x_of(zs)
    block._p_cols = cols_orig
    assert len(calls) == np.unique(zs[-1]).size == 3  # was 4 before the batch call
    for j in range(zs.shape[1]):
        assert np.array_equal(got[:, j], block.x_of(zs[:, j]))


# ---- the R_u → 0 limit within a bound (part 2) ----------------------------------------

LIMIT = "R_u → 0 limit"


def _route(res):
    """The run's route: the limit, or the core (no cell_route record)."""
    return res.metadata.get("cell_route", {}).get("route", "core")


@pytest.mark.parametrize(
    "model",
    [LAYER, REV, SLOW, REV_REPULSIVE, HUGE_KS],
    ids=["kinetic", "reversible", "slow", "repulsive", "k_above_300"],
)
@pytest.mark.parametrize("cell", ["rp", "law_rp"])
def test_limit_is_continuous_as_ru_goes_to_zero(monkeypatch, model, cell):
    """At R_u 1e-6 and 1e-5 Ω (C_dl = 0; above ~1 Ω a reversible layer's K > 300 is
    refused, and a repulsive one is refused wherever the bound fails; k_s 1e12 has K > 300
    there, refused by the core) the run takes the R_u → 0 limit,
    its bound ≤ 1e-5 and ∝ R_u, and it is the R_u = 0 run + E/R_p."""
    t = _t(201)
    plain = surface.simulate(model, AREA, LAW_CV, t)
    bounds = []
    if model is HUGE_KS:  # the core refuses it (K = 676 at 1e-6 Ω): the limit runs it
        monkeypatch.setattr(surface, "CELL_SHORTCUT_TOL", -1.0)
        with pytest.raises(ValueError, match=r"K = .* > 300"):
            surface.simulate(replace(model, Ru_ohm=1e-6), AREA, LAW_CV, t, R_p_ohm=1e5)
        monkeypatch.undo()
    for r in (1e-6, 1e-5):
        if cell == "rp":
            got = surface.simulate(replace(model, Ru_ohm=r), AREA, LAW_CV, t, R_p_ohm=1e5)
        else:
            got = surface.simulate(model, AREA, LAW_CV, t, resistance=MixingResistance(r, r / 2),
                                   R_p_ohm=1e5)  # fmt: skip
        assert _route(got) == LIMIT
        bounds.append(got.metadata["cell_route"]["bound"])
        assert _rel(got.current, plain.current + plain.potential / 1e5) < 1e-12
    assert bounds[1] <= surface.CELL_SHORTCUT_TOL
    assert bounds[1] / bounds[0] == pytest.approx(10.0, rel=1e-6)


def test_limit_against_the_core_within_its_bound(monkeypatch):
    """At R_u 1e-4 Ω (law 1e-4 → 5e-5 Ω, R_p 100 kΩ, C_dl = 0) the limit and the
    core differ by less than the bound (measured 1.2e-7 against 2.4e-6 of the peak). At
    C_dl > 0 a kinetic layer runs the core (test below)."""
    t = _t(201)
    kw = {"resistance": MixingResistance(1e-4, 5e-5), "R_p_ohm": 1e5, "Cdl_F": 0.0}
    got = surface.simulate(LAYER, AREA, LAW_CV, t, **kw)
    assert _route(got) == LIMIT
    monkeypatch.setattr(surface, "CELL_SHORTCUT_TOL", -1.0)
    core = surface.simulate(LAYER, AREA, LAW_CV, t, **kw)
    assert _route(core) == "core"
    peak = np.max(np.abs(surface.simulate(LAYER, AREA, LAW_CV, t).current))
    err = np.max(np.abs(got.current - core.current)) / peak
    assert err < got.metadata["cell_route"]["bound"]
    assert err > 1e-9  # the limit is not the core's run


def test_just_outside_the_bound_goes_to_the_core_or_is_refused():
    """R_u 6e-4 Ω puts the bound just above 1e-5 (∝ R_u, 2.4e-6 at 1e-4): a kinetic
    layer runs on the core (its law recorded, no limit), a repulsive one at equilibrium
    runs on the Nernst constraints there (it used to be refused on the BV stand-in) and
    takes the limit at 3e-4 Ω.
    A repulsive kinetic layer has no bound (its rates read its state), so it is refused however
    small R_u."""
    t = _t(101)
    b = surface.cell_shortcut_bound(LAYER, None, 1e5, 6e-4, AREA, LAW_CV, t, 0.0,
                                    surface.simulate(LAYER, AREA, LAW_CV, t).current)  # fmt: skip
    assert surface.CELL_SHORTCUT_TOL < b < 2 * surface.CELL_SHORTCUT_TOL
    got = surface.simulate(replace(LAYER, Ru_ohm=6e-4), AREA, LAW_CV, t, R_p_ohm=1e5)
    assert _route(got) == "core" and got.metadata["surface_path"] == surface.CORE_PATH_NOTE
    # a repulsive layer at equilibrium runs on the Nernst constraints with R_p (it
    # was refused on the Butler–Volmer stand-in), and takes the limit at 3e-4 Ω
    rev = surface.simulate(replace(REV_REPULSIVE, Ru_ohm=6e-4), AREA, LAW_CV, t, R_p_ohm=1e5)
    assert _route(rev) == "core" and rev.metadata["layer_form"] == layers.REVERSIBLE_NOTE
    ok = surface.simulate(replace(REV_REPULSIVE, Ru_ohm=3e-4), AREA, LAW_CV, t, R_p_ohm=1e5)
    assert _route(ok) == LIMIT
    with pytest.raises(ValueError, match="repulsive Frumkin"):
        surface.simulate(replace(REPULSIVE, Ru_ohm=1e-6), AREA, LAW_CV, t, R_p_ohm=1e5)
    # the same with a law: 6e-4 → core with the law in its regime,
    # 3e-4 → the limit with the law recorded; a repulsive one refused at 6e-4
    f = surface.simulate(LAYER, AREA, LAW_CV, t).current
    lo = surface.cell_shortcut_bound(LAYER, MixingResistance(3e-4, 1.5e-4), 1e5, 3e-4, AREA,
                                     LAW_CV, t, 0.0, f)  # fmt: skip
    hi = surface.cell_shortcut_bound(LAYER, MixingResistance(6e-4, 3e-4), 1e5, 6e-4, AREA,
                                     LAW_CV, t, 0.0, f)  # fmt: skip
    assert lo <= surface.CELL_SHORTCUT_TOL < hi
    core = surface.simulate(LAYER, AREA, LAW_CV, t, resistance=MixingResistance(6e-4, 3e-4),
                            R_p_ohm=1e5)  # fmt: skip
    assert _route(core) == "core" and "R_u law MixingResistance" in core.metadata["regime"]
    lim = surface.simulate(LAYER, AREA, LAW_CV, t, resistance=MixingResistance(3e-4, 1.5e-4),
                           R_p_ohm=1e5)  # fmt: skip
    assert _route(lim) == LIMIT and lim.metadata["resistance"]["law"] == "MixingResistance"
    rev = surface.simulate(REV_REPULSIVE, AREA, LAW_CV, t, resistance=MixingResistance(6e-4, 3e-4),
                           R_p_ohm=1e5)  # fmt: skip
    assert _route(rev) == "core" and rev.metadata["layer_form"] == layers.REVERSIBLE_NOTE


def test_transient_case_is_on_the_core():
    """k_s 100, R_u 100 Ω, R_p 1e10 Ω, LSV 0 → 10 nV at 0.1 µV/s
    (1.x's drop bound passed; the kinetic start-up made the limit 6.6× off). The current
    bound sees the start-up jump: far above 1e-5, so the core runs it."""
    lsv = Waveform(technique="LSV", E_start=0.0, E_vertex=1e-8, scan_rate_V_s=1e-7)
    t = np.linspace(0.0, surface.duration(lsv), 51)
    plain = surface.simulate(LAYER, AREA, lsv, t)
    b = surface.cell_shortcut_bound(LAYER, None, 1e10, 100.0, AREA, lsv, t, 0.0, plain.current)
    assert b > 1e3 * surface.CELL_SHORTCUT_TOL
    got = surface.simulate(replace(LAYER, Ru_ohm=100.0), AREA, lsv, t, R_p_ohm=1e10)
    assert _route(got) == "core"


def test_limit_metadata_and_bound_cases():
    """The limit records its route, bound and tolerance, the law and R_p, and the
    regime (a reversible layer: a kinetic one at C_dl > 0 runs the core);
    no bound for an unknown law, the phase path, or a sigmoid that may have several
    Kirchhoff roots (the root check's global tier fails); a narrow sigmoid's 4w enters the bound."""
    t = _t(101)
    sig = SigmoidResistance(1e-5, 5e-6, 0.0, 0.02)
    got = surface.simulate(REV, AREA, LAW_CV, t, Cdl_F=CDL, resistance=sig, R_p_ohm=1e6)
    meta = got.metadata
    assert meta["cell_route"]["tol"] == surface.CELL_SHORTCUT_TOL
    assert meta["resistance"]["law"] == "SigmoidResistance" and meta["R_p_ohm"] == 1e6
    assert "R_u law SigmoidResistance" in meta["regime"] and "R_u → 0 limit" in meta["ohmic_drop"]
    f = surface.simulate(REV, AREA, LAW_CV, t).current
    args = (1e-5, AREA, LAW_CV, t, CDL, f)
    wide = surface.cell_shortcut_bound(REV, SigmoidResistance(1e-5, 5e-6, 0.0, 0.02), 1e6,
                                       *args)  # fmt: skip
    narrow = surface.cell_shortcut_bound(REV, SigmoidResistance(1e-5, 5e-6, 0.0, 1e-3), 1e6,
                                         *args)  # fmt: skip
    assert narrow > wide
    assert surface.cell_shortcut_bound(REV, SigmoidResistance(1e-5, 1e-12, 0.0, 1e-12), 1e6,
                                       *args) == math.inf  # fmt: skip

    phase = replace(LAYER, beta=2.5)  # kinetic, g 2.5 > G_LIMIT: the phase path
    assert surface._on_phase_path(phase)
    f_ph = surface.simulate(phase, AREA, LAW_CV, t).current
    assert surface.cell_shortcut_bound(phase, None, 1e6, 1e-5, AREA, LAW_CV, t, 0.0,
                                       f_ph) == math.inf  # fmt: skip
    assert surface._cell_shortcut(phase, None, 1e6, 1e-5, AREA, LAW_CV, t, 0.0) is None

    class Odd:
        reads, r_min, r_max = None, 1e-6, 1e-5

    assert surface.cell_shortcut_bound(REV, Odd(), 1e6, *args) == math.inf


# ---- sampled outputs and corner samples ---------------

FAST5 = replace(LAYER, couples=(SurfaceCouple(ks_s=1e5, alpha=ALPHA),))
LSV_1MV = Waveform(technique="LSV", E_start=0.0, E_vertex=1e-3, scan_rate_V_s=1e-3)
LSV_E0 = Waveform(technique="LSV", E_start=0.0, E_vertex=0.1, scan_rate_V_s=0.1)
CV_VERTEX = Waveform(technique="CV", E_start=-0.1, E_vertex=0.0, scan_rate_V_s=0.1)


@pytest.mark.parametrize(
    "model, wave, t, kw",
    [
        # k_s 1e5 at t = 5 µs (limit 7.8e-5 off the core against a bound of 1.1e-6)
        (replace(FAST5, Ru_ohm=1e-6), LSV_1MV, [5e-6], {"R_p_ohm": 1e20}),
        # a reversible layer sampled at t = 0 (limit 6.76e-5 A, core 0) and at a vertex
        (replace(REV, Ru_ohm=1e-6), LSV_E0, [0.0], {"R_p_ohm": 1e10, "Cdl_F": 1e-6}),
        (replace(REV, Ru_ohm=1e-6), CV_VERTEX, [1.0], {"R_p_ohm": 1e10, "Cdl_F": 1e-6}),
        (replace(REV, Ru_ohm=1e-6), CV_VERTEX, [1.0, 1.0], {"R_p_ohm": 1e10, "Cdl_F": 1e-6}),
    ],
    ids=["kinetic_5us", "reversible_t0", "reversible_vertex", "repeated_vertex"],
)
def test_one_output_time_runs_the_core(model, wave, t, kw):
    """One distinct output time is a sampled current, not an interval mean, which
    is what cell_shortcut_bound bounds: no bound, the core runs it."""
    plain = surface.simulate(replace(model, Ru_ohm=0.0), AREA, wave, t)
    b = surface.cell_shortcut_bound(replace(model, Ru_ohm=0.0), None, kw["R_p_ohm"],
                                    model.Ru_ohm, AREA, wave, t, kw.get("Cdl_F", 0.0),
                                    plain.current)  # fmt: skip
    assert b == math.inf
    got = surface.simulate(model, AREA, wave, t, **kw)
    assert _route(got) == "core"
    if t == [0.0]:
        assert got.current[0] == 0.0  # the core starts at rest


def test_start_jump_is_seen_from_rest_with_a_sample_at_t0():
    """A reversible layer started at E0' jumps from rest to
    its peak at t = 0; a sample at t = 0 (bin [0, Δt/2]) must not hide that jump, and
    without one the cap stands in for it."""
    T = surface.duration(LSV_E0)
    t = np.linspace(0.0, T, 201)
    f = surface.simulate(REV, AREA, LSV_E0, t).current
    assert surface._corner_jump(f, t, 0.0, True, np.inf) >= abs(f[0])
    assert surface._corner_jump(f, t, T, False, np.inf) == 0.0  # no output after the end
    # a vertex before the first output: no bin before it, the cap (2·i_b)
    tv = np.linspace(1.1, 2.0, 11)
    fv = surface.simulate(REV, AREA, CV_VERTEX, tv).current
    assert surface._corner_jump(fv, tv, 1.0, False, 7.0) == 7.0
    # no output at t = 0: the first bin's mean need not show the start jump, the cap
    assert surface._corner_jump(f[1:], t[1:], 0.0, True, 7.0) == 7.0
    args = (REV, None, 1e10, 1e-5, AREA, LSV_E0)
    with0 = surface.cell_shortcut_bound(*args, t, 1e-6, f)
    without = surface.cell_shortcut_bound(*args, t[1:], 1e-6, f[1:])
    assert without >= with0 > 0


def test_bound_reads_unsorted_and_repeated_times():
    """t_eval unsorted or with a repeated time gives the bound of its sorted
    distinct times (the faradaic current is matched to them, not to np.unique's order)."""
    t = _t(101)
    f = surface.simulate(LAYER, AREA, LAW_CV, t).current
    law = MixingResistance(1e-4, 5e-5)
    ref = surface.cell_shortcut_bound(LAYER, law, 1e5, 1e-4, AREA, LAW_CV, t, 0.0, f)
    assert 0 < ref < surface.CELL_SHORTCUT_TOL  # finite (C_dl = 0: a kinetic layer's bound)
    perm = np.random.default_rng(0).permutation(t.size)
    tp = np.concatenate([t[perm], t[:3]])
    fp = np.concatenate([f[perm], f[:3]])
    assert surface.cell_shortcut_bound(LAYER, law, 1e5, 1e-4, AREA, LAW_CV, tp, 0.0, fp) == ref
    # a mismatched current (f in np.unique's order would not be) changes it
    assert surface.cell_shortcut_bound(LAYER, law, 1e5, 1e-4, AREA, LAW_CV, tp, 0.0,
                                       fp[::-1]) != ref  # fmt: skip


@pytest.mark.parametrize(
    "wave, cell",
    [(LSV_E0, "rp"), (CV_VERTEX, "rp"), (CV_VERTEX, "law")],
    ids=["lsv_t0", "cv_vertex", "cv_vertex_law"],
)
def test_corner_samples_within_the_bound(monkeypatch, wave, cell):
    """A reversible layer at C_dl > 0 on a grid with
    samples at t = 0 and at the vertex takes the limit, and the part of its difference
    from the core that moves with R_u (R_u 1e-5 against 1e-7 Ω: the core's own ~1e-4 for a
    reversible step, manual ch. 12, does not) is within the bound (measured margin ×1.7–2.3)."""
    t = np.linspace(0.0, surface.duration(wave), 201)

    def runs(r):
        if cell == "rp":
            model, kw = replace(REV, Ru_ohm=r), {"R_p_ohm": 1e10, "Cdl_F": 1e-6}
        else:
            model, kw = REV, {"resistance": MixingResistance(r, r / 2), "R_p_ohm": 1e5,
                              "Cdl_F": CDL}  # fmt: skip
        got = surface.simulate(model, AREA, wave, t, **kw)
        monkeypatch.setattr(surface, "CELL_SHORTCUT_TOL", -1.0)
        core = surface.simulate(model, AREA, wave, t, **kw)
        monkeypatch.undo()
        return got, core

    got, core = runs(1e-5)
    got0, core0 = runs(1e-7)
    assert _route(got) == LIMIT and _route(core) == "core"
    peak = np.max(np.abs(surface.simulate(REV, AREA, wave, t).current))
    moved = np.abs((core.current - core0.current) - (got.current - got0.current)) / peak
    assert 1e-9 < moved.max() < got.metadata["cell_route"]["bound"]


def test_kinetic_layer_at_cdl_runs_the_core():
    """The sampled charging carries −τ·di_F/dt, which a kinetic
    layer's start-up transient makes large while the averaging bins hide it (k_s 1e5,
    C_dl 1e-4 F, t = [5 µs, 1 s]: the limit was 9.5e-5 of the peak off at R_u 1e-5 Ω,
    bound 3.6e-7): no bound at C_dl > 0 off equilibrium, the core runs it; at C_dl = 0
    the limit stands."""
    t = [5e-6, 1.0]
    kw = {"R_p_ohm": 1e20, "Cdl_F": 1e-4}
    plain = surface.simulate(FAST5, AREA, LSV_E0, t)
    assert surface.cell_shortcut_bound(FAST5, None, 1e20, 1e-5, AREA, LSV_E0, t, 1e-4,
                                       plain.current) == math.inf  # fmt: skip
    assert _route(surface.simulate(replace(FAST5, Ru_ohm=1e-5), AREA, LSV_E0, t, **kw)) == "core"
    for model in (replace(LAYER, tau_film_s=0.5), replace(LAYER, couples=(SurfaceCouple(),
                  SurfaceCouple(E0=0.2, ks_s=10.0)))):  # fmt: skip
        assert not surface._equilibrium_layer(model)
    assert surface._equilibrium_layer(REV)
    got = surface.simulate(replace(LAYER, Ru_ohm=1e-6), AREA, LAW_CV, _t(101), R_p_ohm=1e5)
    assert _route(got) == LIMIT


def test_kinetic_layer_with_interactions_has_no_bound():
    """A kinetic layer whose rates read its state (λ = γ = 5,
    k_s e⁵, LSV −0.2 → 0.5 V at 1 V/s) peaks ~31·i_b, far narrower than peak_scale_V: the
    R_u-dependent error reached 1.5e-4 to 5e-3 against accepted bounds ≤ 3.8e-6. No bound
    (inf): with C_dl = 0 it runs the core; the same layer at equilibrium keeps one."""
    model = SurfaceModel(couples=(SurfaceCouple(ks_s=math.exp(5)),), lam=5.0, gamma=5.0)
    wave = Waveform(technique="LSV", E_start=-0.2, E_vertex=0.5, scan_rate_V_s=1.0)
    t = np.linspace(0.0, 0.7, 701)
    f = surface.simulate(model, 1e-4, wave, t).current
    assert surface.cell_shortcut_bound(model, None, 1e20, 6e-5, 1e-4, wave, t, 0.0, f) == math.inf
    got = surface.simulate(replace(model, Ru_ohm=6e-5), 1e-4, wave, t, R_p_ohm=1e20)
    assert _route(got) == "core"
    rev = replace(model, couples=(SurfaceCouple(),))
    f_rev = surface.simulate(rev, 1e-4, wave, t).current
    assert surface.cell_shortcut_bound(rev, None, 1e20, 6e-5, 1e-4, wave, t, 0.0, f_rev) < 1.0
