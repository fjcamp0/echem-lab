"""Constant phase element in place of C_dl: background.CPE, its column, the fit wiring.

Closed forms for the constant phase element (Allagui, Freeborn, Elwakil and Maundy, Sci. Rep.
2016): α = 1 is the C_dl fit; an LSV from rest and its charge; the v^α scaling at a fixed
point of the programme; ψ_α against the Grünwald–Letnikov derivative; and fits that recover
α and Q, with and without a faradaic part.
"""

import json
from dataclasses import replace
from math import gamma

import numpy as np
import pytest
from scipy.signal import fftconvolve

from echemlab import background as bgm
from echemlab import batch, config, fit, surface
from echemlab.config import FitConfig, ReadSpec
from echemlab.params import Chemistry, Electrode, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

PLANAR = Electrode(geometry="planar", area_mm2=7.07)
AREA_M2 = 7.07e-6
LAYER = SurfaceModel(couples=(SurfaceCouple(E0=0.05),), Gamma_mol_cm2=2e-10)
START = replace(LAYER, couples=(SurfaceCouple(E0=0.07),), Gamma_mol_cm2=1.5e-10)
# A layer whose wave lies 1.2 V outside the window: its current is ~e^(−47) of the peak.
SILENT = SurfaceModel(couples=(SurfaceCouple(E0=1.5),), Gamma_mol_cm2=2e-10)
RATES_Q = {0.01: 3.0e-6, 0.1: 3.3e-6, 1.0: 2.7e-6}  # F s^(α−1), a different Q per sweep


def _cv(v: float, cycles: int = 2) -> Waveform:
    """−0.2 → 0.3 → −0.2 V at v, `cycles` times."""
    return Waveform("CV", E_start=-0.2, E_vertex=0.3, scan_rate_V_s=v, n_cycles=cycles)


def _sweeps(model, alpha, q_of_rate, background=None, extra=None):
    """Synthetic layer + CPE sweeps, noise-free (extra(E, ψ) adds a background current)."""
    out = []
    for v, q in q_of_rate.items():
        w = _cv(v)
        s = surface.simulate(model, AREA_M2, w)
        psi = bgm.cpe_column(w, s.time, alpha)
        i = s.current + q * psi + (extra(s.potential, psi) if extra else 0.0)
        out.append(fit.Sweep(f"{v:g} V/s", s.potential, i, w, s.time, background=background))
    return out


# ---- the element and its column -------------------------------------------------------


def test_cpe_checks_and_record_round_trip():
    """α in [0.5, 1], share_Q boolean; fit.yaml's record reads back; double_layer is None."""
    cpe = bgm.CPE(0.8, share_Q=True)
    cpe.validate()
    assert bgm.cpe_from_record(cpe.record()) == cpe
    assert bgm.cpe_from_record({"kind": "double_layer"}) is None
    for bad in (bgm.CPE(0.49), bgm.CPE(1.01), bgm.CPE(0.8, share_Q=1)):
        with pytest.raises(ValueError):
            bad.validate()
    for body, match in (
        ({"kind": "cpe", "alpha": 0.8, "Q": 1}, "unknown"),
        ({"kind": "warburg"}, "kind"),
        ({"kind": "double_layer", "alpha": 0.8}, "no alpha"),
        ({"kind": "cpe", "alpha": "0.8"}, "number"),
        ({"kind": "cpe", "alpha": 0.3}, r"\[0.5, 1\]"),
    ):
        with pytest.raises(ValueError, match=match):
            bgm.cpe_from_record(body)


@pytest.mark.parametrize("alpha", [0.5, 0.75, 0.99])
def test_single_ramp_from_rest_and_its_charge(alpha):
    """An LSV from rest gives i = Q·v·t^(1−α)/Γ(2 − α) (Allagui et al. 2016, eq. 22,
    R_s → 0).
    Its charge, eq. (20) Q·v·t^(2−α)/Γ(3 − α), by the trapezoid on a grid graded toward
    t = 0 (t = T·s³), converges at second order to 1e-7 (measured 2e-8 at worst)."""
    v, q = 0.05, 2e-6
    w = Waveform("LSV", E_start=0.0, E_vertex=0.5, scan_rate_V_s=v)
    t = np.linspace(0.0, 10.0, 1001)
    want = q * v * t ** (1 - alpha) / gamma(2 - alpha)
    np.testing.assert_allclose(bgm.cpe_current(w, t, q, alpha), want, rtol=1e-12, atol=0)
    T = 10.0
    exact = q * v * T ** (2 - alpha) / gamma(3 - alpha)
    errs = []
    for n in (500, 1000, 2000, 4000):
        tg = T * np.linspace(0.0, 1.0, n + 1) ** 3
        errs.append(abs(np.trapezoid(bgm.cpe_current(w, tg, q, alpha), tg) / exact - 1))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert orders == pytest.approx([2.0] * 3, abs=0.1)
    assert errs[-1] < 1e-7


@pytest.mark.parametrize("alpha", [0.6, 0.8])
def test_current_scales_as_v_alpha_and_c_eff_as_v_alpha_minus_one(alpha):
    """At a fixed point of the programme (same E, same branch, same cycle) the CPE
    current is ∝ v^α across 0.01-1 V/s to 1e-12, so C_eff = Δi/2v ∝ v^(α−1)."""
    frac = np.array([0.05, 0.13, 0.3, 0.44, 0.6, 0.71, 0.9, 0.97])  # of the 2-cycle programme
    i_by_v, c_eff = {}, {}
    for v in (0.01, 0.1, 1.0):
        w = _cv(v)
        T = surface.duration(w)
        i_by_v[v] = bgm.cpe_current(w, frac * T, 1e-6, alpha)
        # E = 0.05 V on cycle 1: forward at 0.25 V of travel, reverse at 0.75 V
        fwd, rev = bgm.cpe_current(w, np.array([0.25, 0.75]) / v, 1e-6, alpha)
        c_eff[v] = (fwd - rev) / (2 * v)
    for v in (0.1, 1.0):
        np.testing.assert_allclose(i_by_v[v], i_by_v[0.01] * (v / 0.01) ** alpha, rtol=1e-12)
        assert c_eff[v] == pytest.approx(c_eff[0.01] * (v / 0.01) ** (alpha - 1), rel=1e-12, abs=0)
    assert c_eff[0.01] > 0


def _grunwald_letnikov(f: np.ndarray, h: float, alpha: float) -> np.ndarray:
    """D^α f on a uniform grid from f(0) = 0, rest before: h^−α Σ_j w_j f(t − jh)."""
    j = np.arange(1, f.size)
    w = np.concatenate([[1.0], np.cumprod(1.0 - (alpha + 1.0) / j)])  # (−1)^j binom(α, j)
    return fftconvolve(w, f)[: f.size] / h**alpha


@pytest.mark.parametrize("alpha", [0.6, 0.85])
def test_cv_superposition_equals_grunwald_letnikov(alpha):
    """ψ_α of a three-segment, two-cycle programme equals the Grünwald–Letnikov
    derivative of E(t) − E_start, error max|Δ|/max|ψ_α| outside a 3 % neighbourhood of each
    knot (where GL converges only at order 1 − α): first order in h, ≤ 1e-3 at the finest."""
    w = Waveform("CV", E_start=0.0, E_vertex=0.2, E_vertex2=-0.2, scan_rate_V_s=0.1, n_cycles=2)
    T = surface.duration(w)
    t_k, _ = bgm.cpe_knots(w)
    leg = 2.0  # s, the shortest leg (0.2 V at 0.1 V/s)
    errs = []
    for n in (8000, 16000, 32000):
        t = np.linspace(0.0, T, n + 1)
        h = t[1]
        psi = bgm.cpe_column(w, t, alpha)
        gl = _grunwald_letnikov(surface.potential_at(w, t) - w.E_start, h, alpha)
        far = np.min(np.abs(t[:, None] - t_k[None, :]), axis=1) > 0.03 * leg
        errs.append(np.max(np.abs(gl - psi)[far]) / np.max(np.abs(psi)))
    orders = np.log2(np.array(errs[:-1]) / np.array(errs[1:]))
    assert orders == pytest.approx([1.0, 1.0], abs=0.15)
    assert errs[-1] <= 1e-3


def test_alpha_near_one_is_the_programmed_slope_away_from_the_vertices():
    """The α → 1 limit on the column: α = 1 − 1e-6 equals the data's np.gradient column to 1e-5 of v
    away from the vertex samples; at α = 1 the column is the programmed slope."""
    w = _cv(0.1)
    s = surface.simulate(LAYER, AREA_M2, w)
    grad = np.gradient(s.potential, s.time)
    near = bgm.cpe_column(w, s.time, 1 - 1e-6)
    t_k, _ = bgm.cpe_knots(w)
    step = s.time[1] - s.time[0]
    # The start and the vertices: np.gradient straddles them, and the deviation of ψ_α,
    # (1 − α)·Σ_k Δv_k·ln(t − t_k), grows logarithmically toward each knot.
    away = np.min(np.abs(s.time[:, None] - t_k[None, :]), axis=1) > 5 * step
    assert np.max(np.abs(near - grad)[away]) < 1e-5 * 0.1
    np.testing.assert_allclose(bgm.cpe_column(w, s.time, 1.0)[away], grad[away], rtol=1e-9)
    assert np.max(np.abs(bgm.cpe_column(w, s.time, 1.0) - grad)) > 0.05  # vertex samples


# ---- the fit ------------------------------------------------------------------------------


@pytest.mark.parametrize("with_background", [False, True])
def test_alpha_one_held_is_todays_c_dl(with_background):
    """A CPE with α held at 1 reproduces the C_dl fit (Q = C_dl, same curves to
    1e-12), with and without a background (whose ΔC then multiplies the same column)."""
    bg = bgm.Background({1: ((-0.2, -0.1),), 2: ((-0.2, -0.1),)}, 1, 1) if with_background else None
    w = _cv(0.1, cycles=1)
    s = surface.simulate(LAYER, AREA_M2, w)
    dEdt = np.gradient(s.potential, s.time)
    i = s.current + 4e-6 * dEdt + 1e-6 * s.potential * dEdt + 2e-8 * (1 + s.potential)
    sweeps = [fit.Sweep("cv", s.potential, i, w, s.time, background=bg)]
    names = ["ET1.E0", "Cdl_uF"]
    plain = fit.fit_sweeps(sweeps, START, PLANAR, names, workers=1)
    cpe = fit.fit_sweeps(sweeps, START, PLANAR, names, workers=1, capacitance=bgm.CPE(1.0))
    a, b = plain.sweeps[0], cpe.sweeps[0]
    assert b.cpe_Q_uF == pytest.approx(a.cdl_uF, rel=1e-12)
    assert b.cpe_Q_err_uF == pytest.approx(a.cdl_err_uF, rel=1e-9)
    assert np.isnan(b.cdl_uF)
    np.testing.assert_allclose(b.simulated_A, a.simulated_A, rtol=0, atol=1e-12 * np.abs(i).max())
    assert cpe.values["ET1.E0"] == pytest.approx(plain.values["ET1.E0"], abs=1e-12)
    if with_background:
        for k, val in zip(bgm.cpe_labels(list(a.background_coef)), a.background_coef.values()):
            assert b.background_coef[k] == pytest.approx(val, rel=1e-9, abs=1e-18)
    assert plain.capacitance is None
    assert cpe.capacitance["kind"] == "cpe" and cpe.capacitance["alpha"] == 1.0
    assert cpe.capacitance["alpha_fitted"] is False
    assert cpe.capacitance["column"].startswith("np.gradient")  # held at 1


def test_a_fitted_alpha_reaches_one_on_an_ideal_capacitor():
    """An ideal 4 µF double layer, α fitted from 0.9: α ends at 1 and Q at 4 µF. A fitted α
    keeps ψ_α at its bound (no switch to np.gradient, whose vertex samples would jump)."""
    sweeps = []
    for v in (0.1, 1.0):
        w = _cv(v, cycles=1)
        s = surface.simulate(SILENT, AREA_M2, w)
        sweeps.append(fit.Sweep(f"{v:g}", s.potential, s.current
                                + 4e-6 * bgm.cpe_column(w, s.time, 1.0), w, s.time))  # fmt: skip
    out = fit.fit_sweeps(sweeps, SILENT, PLANAR, ["Cdl_uF", "CPE.alpha"], workers=1,
                         capacitance=bgm.CPE(0.9))  # fmt: skip
    assert out.values["CPE.alpha"] == pytest.approx(1.0, abs=1e-4)
    assert out.capacitance["column"].startswith("ψ_α")  # fitted: never np.gradient
    assert [sf.cpe_Q_uF for sf in out.sweeps] == pytest.approx([4.0, 4.0], rel=1e-3)


def test_round_trip_layer_plus_cpe_per_sweep_q():
    """Layer + CPE (α = 0.75), three scan rates, two cycles, noise-free: E0', Γ, α
    within 1e-3 from a start 0.1 off in α, and each sweep's own Q within 1e-3."""
    sweeps = _sweeps(LAYER, 0.75, RATES_Q)
    out = fit.fit_sweeps(sweeps, START, PLANAR, ["ET1.E0", "S.Gamma", "Cdl_uF", "CPE.alpha"],
                         workers=1, capacitance=bgm.CPE(0.85))  # fmt: skip
    assert out.values["CPE.alpha"] == pytest.approx(0.75, abs=1e-3)
    assert np.isfinite(out.errors["CPE.alpha"])
    assert out.values["S.Gamma"] == pytest.approx(2e-10, rel=1e-3)
    assert out.values["ET1.E0"] == pytest.approx(0.05, abs=1e-4)
    for sf, q in zip(out.sweeps, RATES_Q.values()):
        assert sf.cpe_Q_uF == pytest.approx(q * 1e6, rel=1e-3)
    assert out.capacitance["alpha_fitted"] is True and out.capacitance["share_Q"] is False


def test_round_trip_cpe_alone_and_shared_q():
    """The fit without a faradaic part: α and Q only. Per sweep, each Q; with share_Q one Q
    for all sweeps from a joint projection, the same on every sweep."""
    names = ["Cdl_uF", "CPE.alpha"]
    sweeps = _sweeps(SILENT, 0.7, RATES_Q)
    out = fit.fit_sweeps(sweeps, SILENT, PLANAR, names, workers=1, capacitance=bgm.CPE(0.9))
    assert out.values["CPE.alpha"] == pytest.approx(0.7, abs=1e-3)
    assert [sf.cpe_Q_uF for sf in out.sweeps] == pytest.approx(
        [q * 1e6 for q in RATES_Q.values()], rel=1e-3
    )
    same = _sweeps(SILENT, 0.7, dict.fromkeys(RATES_Q, 3e-6))
    shared = fit.fit_sweeps(same, SILENT, PLANAR, names, workers=1,
                            capacitance=bgm.CPE(0.9, share_Q=True))  # fmt: skip
    assert shared.values["CPE.alpha"] == pytest.approx(0.7, abs=1e-3)
    qs = [sf.cpe_Q_uF for sf in shared.sweeps]
    assert qs == pytest.approx([3.0] * 3, rel=1e-3) and len(set(qs)) == 1
    assert np.isfinite(shared.sweeps[0].cpe_Q_err_uF)
    assert shared.capacitance["share_Q"] is True
    # shared Q on sweeps whose Q differ cannot fit them all: the per-sweep fit is better
    forced = fit.fit_sweeps(sweeps, SILENT, PLANAR, names, workers=1,
                            capacitance=bgm.CPE(0.9, share_Q=True))  # fmt: skip
    assert forced.rmse_A > 100 * out.rmse_A


def test_background_capacitance_multiplies_the_cpe_column():
    """ΔC(E) multiplies ψ_α; with α held, Q, ΔQ1 and a linear faradaic background
    are recovered in one projection (no optimiser variable)."""
    bg = bgm.Background({1: ((-0.2, -0.1),), 2: ((-0.2, -0.1),)}, 1, 1)
    x = lambda E: (E - 0.05) / 0.25  # noqa: E731  background.basis' x on [−0.2, 0.3]
    sweeps = _sweeps(SILENT, 0.8, {0.1: 3e-6}, background=bg,
                     extra=lambda E, psi: 1e-6 * x(E) * psi + 1e-8 + 2e-8 * x(E))  # fmt: skip
    out = fit.fit_sweeps(sweeps, SILENT, PLANAR, ["Cdl_uF"], workers=1, capacitance=bgm.CPE(0.8))
    sf = out.sweeps[0]
    assert sf.cpe_Q_uF == pytest.approx(3.0, rel=1e-6)
    assert "dC1_F" not in sf.background_coef  # a ΔQ in F s^(α−1), not a ΔC
    assert sf.background_coef["dQ1_F_s^(a-1)"] == pytest.approx(1e-6, rel=1e-6)
    assert sf.background_coef["B0_A"] == pytest.approx(1e-8, rel=1e-6)
    assert sf.background_coef["B1_A"] == pytest.approx(2e-8, rel=1e-6)


def test_refusals():
    """α only with a CPE; a CPE needs Cdl_uF; α takes no limits. (A CPE behind R_u runs on
    every model kind: tests/test_cpe_ru.py, tests/test_mixed_cpe.py.)"""
    sweeps = _sweeps(SILENT, 0.8, {0.1: 3e-6})
    cpe = bgm.CPE(0.8)
    with pytest.raises(ValueError, match="only with a CPE"):
        fit.fit_sweeps(sweeps, SILENT, PLANAR, ["Cdl_uF", "CPE.alpha"], workers=1)
    with pytest.raises(ValueError, match="through 'Cdl_uF'"):
        fit.fit_sweeps(sweeps, SILENT, PLANAR, ["ET1.E0"], workers=1, capacitance=cpe)
    with pytest.raises(ValueError, match="takes no limits"):
        fit.fit_sweeps(sweeps, SILENT, PLANAR, ["Cdl_uF", "CPE.alpha"], workers=1,
                       capacitance=cpe, limits={"CPE.alpha": (0.6, 0.9)})  # fmt: skip
    with pytest.raises(ValueError, match=r"\[0.5, 1\]"):
        fit.fit_sweeps(sweeps, SILENT, PLANAR, ["Cdl_uF"], workers=1, capacitance=bgm.CPE(0.4))


# ---- fit.yaml and the batch runner ---------------------------------------------------------

CPE_CFG = FitConfig(
    chemistry=START,
    electrode=PLANAR,
    waveform=Waveform(technique="CV"),
    fit=["ET1.E0", "S.Gamma", "Cdl_uF", "CPE.alpha"],
    read=ReadSpec(potential=0, current=1, time=2, current_unit="A", pattern="*.txt"),
    capacitance=bgm.CPE(0.85),
)


def test_fit_yaml_carries_the_cpe_and_refuses_what_cannot_run():
    """`capacitance` writes and reads back; C_dl files write no such key; refusals at load."""
    text = config.to_yaml(CPE_CFG)
    assert "capacitance:\n  kind: cpe\n  alpha: 0.85\n  share_Q: false\n" in text
    assert config.from_yaml(text) == CPE_CFG
    assert "capacitance" not in config.to_yaml(replace(CPE_CFG, capacitance=None, fit=["Cdl_uF"]))
    behind = replace(CPE_CFG, chemistry=Chemistry(Ru_ohm=100.0), fit=["Cdl_uF"])
    assert config.from_yaml(config.to_yaml(behind)) == behind  # no longer refused
    for cfg, match in (
        (replace(CPE_CFG, capacitance=None), "only with `capacitance"),
        (replace(CPE_CFG, fit=["ET1.E0"]), "through Cdl_uF"),
        (replace(CPE_CFG, bounds={"CPE.alpha": (0.6, 0.9)}), "no bounds"),
    ):
        with pytest.raises(ValueError, match=match):
            config.from_yaml(config.to_yaml(cfg))


def test_batch_fits_a_cpe_per_file(tmp_path):
    """fit_folder with a CPE: Q (µF s^(α−1)) beside where C_dl goes, α fitted, the manifest
    records the capacitance and its notes."""
    data = tmp_path / "data"
    data.mkdir()
    for v, q in ((0.1, 3e-6), (1.0, 2e-6)):
        w = _cv(v, cycles=1)
        s = surface.simulate(LAYER, AREA_M2, w)
        i = s.current + bgm.cpe_current(w, s.time, q, 0.75)
        rows = "\n".join(f"{e:.10f}, {c:.10e}, {t:.10e}" for e, c, t in zip(s.potential, i, s.time))
        (data / f"layer_{v:g}Vs.txt").write_text(
            f"Scan Rate (V/s) = {v}\n\nPotential/V, Current/A, Time/s\n{rows}\n", encoding="utf-8"
        )
    out, table = batch.run(data, config.to_yaml(CPE_CFG), tmp_path / "out", workers=1)
    assert (table["status"] == "ok").all(), table["message"].tolist()
    assert "Cdl_uF" not in table
    assert table["CPE_Q_uF"].tolist() == pytest.approx([3.0, 2.0], rel=1e-3)
    assert table["CPE.alpha"].tolist() == pytest.approx([0.75, 0.75], abs=1e-3)
    man = json.loads((out / "manifests" / "layer_1Vs.json").read_text(encoding="utf-8"))
    assert man["fit"]["capacitance"]["kind"] == "cpe"
    assert man["fit"]["capacitance"]["notes"] == list(bgm.CPE_NOTES)
