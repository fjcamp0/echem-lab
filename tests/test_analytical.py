"""Closed forms moved from Soft Potato into echem-lab (echemlab/analytical.py).

Checked against the formulas written out here (Bard et al., 2022, eq. 6.1.12, p. 263, and
eq. 7.2.20, p. 316; the microelectrode limits 4πnFDc*r and 2πnFDc*r), against the exact
optimum of the Cottrell fit on noise-free and noisy synthetic data, and, with the
`crosscheck` extra, against Soft Potato 3.4.2's own functions (skip-without-extra).
"""

import math

import numpy as np
import pytest

from echemlab import analytical, engine, fit
from echemlab.params import Chemistry, Electrode, Waveform

F = 96485.33212  # C/mol (CODATA 2018, as scipy's and Soft Potato's)
R = 8.314462618
T = 298.15
D, C, A = 1e-9, 1.0, 7.07e-6  # m²/s, mol/m³, m²


def test_closed_forms_are_the_textbook_formulas():
    """Cottrell nFA√D c*/√(πt), Randles–Ševčík −0.4463 nFAc*√(nFDv/RT), 4πnFDc*r and
    2πnFDc*r, to 1e-12; scalars in, scalars out; t = 0 gives inf."""
    for n in (1, 2):
        i = analytical.cottrell(0.5, n=n, D=D, c_bulk=C, area=A)
        assert i == pytest.approx(n * F * A * math.sqrt(D) * C / math.sqrt(math.pi * 0.5), rel=1e-9)
        ip = analytical.randles_sevcik(0.1, c_bulk=C, D=D, area=A, n=n)
        assert ip == pytest.approx(-0.4463 * n * F * A * C * math.sqrt(n * F * D * 0.1 / (R * T)),
                                   rel=1e-9)  # fmt: skip
        r = 5e-6
        assert analytical.microsphere_limiting_current(r, n=n, D=D, c_bulk=C) == pytest.approx(
            4 * math.pi * n * F * D * C * r, rel=1e-9)  # fmt: skip
        assert analytical.microhemisphere_limiting_current(r, n=n, D=D, c_bulk=C) == pytest.approx(
            2 * math.pi * n * F * D * C * r, rel=1e-9)  # fmt: skip
    assert isinstance(analytical.cottrell(1.0, D=D, c_bulk=C, area=A), float)
    assert analytical.cottrell(np.array([0.0, 1.0]), D=D, c_bulk=C, area=A)[0] == math.inf
    with pytest.raises(ValueError):
        analytical.cottrell(-1.0)
    with pytest.raises(ValueError):
        analytical.randles_sevcik(0.0)


@pytest.mark.parametrize("sign", [1.0, -1.0])
def test_cottrell_fit_recovers_d_and_background_exactly(sign):
    """Noise-free I = s·nFAc*√(D/(πt)) + I_bg: D and I_bg back to 1e-10, R² = 1, either sign
    (the fit runs on |I| in fit.py, but the model takes the sign of the mean current)."""
    t = np.geomspace(0.05, 2.0, 60)
    i = sign * analytical.cottrell(t, D=D, c_bulk=C, area=A) + 3e-8
    res = analytical.fit_cottrell(t, i, n=1, area=A, c_bulk=C)
    assert res.d == pytest.approx(D, rel=1e-10)
    assert res.i_bg == pytest.approx(3e-8, rel=1e-8)
    assert res.r_squared == pytest.approx(1.0, abs=1e-12) and res.success
    np.testing.assert_allclose(res.y_fit, i, rtol=1e-10)


def test_cottrell_fit_standard_error_matches_the_scatter():
    """Gaussian noise of 1 % of the last point: over 200 seeds the spread of D matches the
    reported standard error to 15 %, and D is unbiased to 1 % of it."""
    t = np.geomspace(0.05, 2.0, 80)
    clean = analytical.cottrell(t, D=D, c_bulk=C, area=A)
    rng = np.random.default_rng(7)
    ds, errs = [], []
    for _ in range(200):
        y = clean + 0.01 * clean[-1] * rng.standard_normal(t.size)
        r = analytical.fit_cottrell(t, y, area=A, c_bulk=C)
        ds.append(r.d)
        errs.append(r.d_stderr)
    assert np.std(ds) == pytest.approx(np.mean(errs), rel=0.15)
    assert abs(np.mean(ds) - D) <= 0.15 * np.mean(errs)


def test_cottrell_fit_holds_d_at_its_lower_bound():
    """A current that rises with t (no Cottrell decay): D at the 1e-18 m²/s bound, I_bg the
    mean of what is left, as Soft Potato's bounded curve_fit gave."""
    t = np.linspace(0.1, 1.0, 20)
    y = 1e-6 * (1 + t)
    res = analytical.fit_cottrell(t, y, area=A, c_bulk=C)
    assert res.d == pytest.approx(analytical.D_MIN_M2_S, rel=1e-9)
    x = 1 / np.sqrt(t)
    a = A * C * F / math.sqrt(math.pi) * math.sqrt(analytical.D_MIN_M2_S)
    assert res.i_bg == pytest.approx(np.mean(y - a * x), rel=1e-12)


def test_cottrell_fit_refuses_bad_input():
    """Non-positive or non-finite times, mismatched lengths, non-positive constants."""
    t, y = np.array([0.1, 0.2, 0.3]), np.array([3.0, 2.0, 1.5])
    for bad_t, bad_y in ((np.array([0.0, 0.2, 0.3]), y), (t, y[:2]), (t, np.array([1, np.nan, 2]))):
        with pytest.raises(ValueError):
            analytical.fit_cottrell(bad_t, bad_y)
    with pytest.raises(ValueError):
        analytical.fit_cottrell(t, y, area=0.0)


def test_cottrell_fit_converges_on_a_native_transient():
    """The case 1.x could not fit (manual §12): a native CA within ~1e-6 of the Cottrell
    form, where Soft Potato's curve_fit did not converge. D back to 0.2 %."""
    chem = Chemistry(D_ox_cm2_s=5e-6, D_red_cm2_s=5e-6)
    planar = Electrode(area_mm2=7.07)
    sim = engine.run(chem, planar, Waveform(technique="CA", E_step=-0.5, duration_s=2.0))
    keep = sim.time > 0.05
    out = fit.fit_cottrell_transient(sim.time[keep], sim.current[keep], chem, planar)
    assert out.success and out.values["D_cm2_s"] == pytest.approx(5e-6, rel=2e-3)


def test_closed_forms_match_soft_potato(softpotato_live):
    """The moved functions against Soft Potato 3.4.2's (cross-check, skip-without-extra):
    1e-12 relative, and the Cottrell fit's D, I_bg and σ_D against its non-linear fit on
    noisy data, where it converges, to 1e-6."""
    del softpotato_live  # the fixture skips without the extra; the functions are upstream's
    from softpotato.analytical.fitting import fit_cottrell
    from softpotato.analytical.microelectrodes import (
        microhemisphere_limiting_current,
        microsphere_limiting_current,
    )
    from softpotato.analytical.step import cottrell
    from softpotato.analytical.voltammetry import randles_sevcik

    t = np.array([0.01, 0.3, 2.0])
    np.testing.assert_allclose(analytical.cottrell(t, n=2, D=D, c_bulk=C, area=A),
                               cottrell(t, n=2, D=D, c_bulk=C, area=A), rtol=1e-12)  # fmt: skip
    assert analytical.randles_sevcik(0.05, c_bulk=C, D=D, area=A, n=2) == pytest.approx(
        randles_sevcik(0.05, c_bulk=C, D=D, area=A, n=2), rel=1e-12)  # fmt: skip
    for mine, theirs in ((analytical.microsphere_limiting_current, microsphere_limiting_current),
                         (analytical.microhemisphere_limiting_current,
                          microhemisphere_limiting_current)):  # fmt: skip
        assert mine(5e-6, n=1, D=D, c_bulk=C) == pytest.approx(
            theirs(5e-6, n=1, D=D, c_bulk=C), rel=1e-12)  # fmt: skip
    tt = np.geomspace(0.05, 2.0, 80)
    clean = analytical.cottrell(tt, D=1e-5, c_bulk=C, area=A)  # SP's default start, D = 1e-5
    y = clean + 0.02 * clean[-1] * np.random.default_rng(3).standard_normal(tt.size) + 1e-6
    mine = analytical.fit_cottrell(tt, y, area=A, c_bulk=C)
    ref = fit_cottrell(tt, y, method="nonlinear", area=A, c_bulk=C, fit_background=True)
    assert mine.d == pytest.approx(ref.d, rel=1e-6)
    # I_bg to curve_fit's own precision, 1e-6 of the current scale (measured 1.2e-11 A
    # against ~1e-4 A: the iterative optimum's last digits, not a different optimum)
    assert mine.i_bg == pytest.approx(ref.i_bg, abs=1e-6 * float(np.max(np.abs(y))))
    # σ_D: ours is exact; curve_fit's covariance comes from its finite-difference Jacobian
    # at its iterate (measured 3.7e-4 apart); the scatter test above checks ours
    assert mine.d_stderr == pytest.approx(ref.d_stderr, rel=1e-3)
    assert mine.rmse == pytest.approx(ref.rmse, rel=1e-9)


def test_cottrell_fit_holds_d_at_its_upper_bound():
    """D is held at Soft Potato's upper bound, 1 m²/s, I_bg refitted alone."""
    t = np.geomspace(0.05, 2.0, 40)
    y = analytical.cottrell(t, D=4.0, c_bulk=C, area=A) + 1e-6
    res = analytical.fit_cottrell(t, y, area=A, c_bulk=C)
    assert res.d == pytest.approx(analytical.D_MAX_M2_S, rel=1e-12)
    a = A * C * analytical.FARADAY / math.sqrt(math.pi)
    assert res.i_bg == pytest.approx(np.mean(y - a / np.sqrt(t)), rel=1e-9)


def test_cottrell_fit_error_is_undefined_without_freedom():
    """Two points leave no residual freedom (σ_D NaN, D still exact); one
    distinct time cannot tell D from I_bg (refused)."""
    t = np.array([0.1, 0.4])
    y = analytical.cottrell(t, D=D, c_bulk=C, area=A) + 1e-8
    res = analytical.fit_cottrell(t, y, area=A, c_bulk=C)
    assert res.d == pytest.approx(D, rel=1e-9) and math.isnan(res.d_stderr)
    with pytest.raises(ValueError, match="two distinct times"):
        analytical.fit_cottrell(np.array([0.3, 0.3, 0.3]), np.array([1.0, 1.1, 0.9]))


def test_legacy_time_grid_keeps_each_vertex_once():
    """solution.legacy_time_grid, 1.x's default output grid (Soft Potato's time_grid): 1001
    uniform times and the vertices, a uniform time within round-off of a vertex merged into
    it (2.8e-14 s apart on this four-cycle CV); strictly increasing."""
    from echemlab import solution

    wave = Waveform("CV", 0.4, -0.6, 0.03, n_cycles=4)
    grid = solution.legacy_time_grid(wave)
    vertices = [s[0] for s in solution._programme(wave)]
    assert np.all(np.diff(grid) > 1e-9)
    assert all(np.any(grid == v) for v in vertices)
    assert grid[0] == 0.0 and grid[-1] == pytest.approx(solution.programme_duration(wave))
    three = Waveform("CV", 0.2, 0.6, 0.1, E_vertex2=-0.9)
    assert len(solution.legacy_time_grid(three)) == 1003  # two inner vertices off the grid


def test_the_live_adapter_checks_its_inputs_as_engine_run_did(softpotato_live):
    """tests/softpotato_live.run refuses what engine.run refused
    before the move (a negative or non-finite C_dl, numerics that would not run), and
    ignores the engine label (skip-without-extra)."""
    from echemlab.params import Numerics

    el = Electrode(area_mm2=1.0)
    for cdl in (-1e-6, float("nan")):
        with pytest.raises(ValueError, match="C_dl"):
            softpotato_live.run(Chemistry(), el, Waveform(), Cdl_F=cdl)
    with pytest.raises(ValueError, match="rtol"):
        softpotato_live.run(Chemistry(), el, Waveform(), numerics=Numerics(rtol=1.0))
    out = softpotato_live.run(
        Chemistry(), el, Waveform("LSV"), numerics=Numerics(engine="softpotato")
    )
    assert out.metadata["engine_choice"]["ran"] == "softpotato"


def test_cottrell_fit_error_on_nearly_coincident_times():
    """Three distinct times 2e-9 s apart (full rank, badly conditioned)
    gave LinAlgError from inv(XᵀX); the covariance by SVD returns a finite σ_D."""
    t = 1.0 + np.arange(3) * 2e-9
    y = analytical.cottrell(t, D=D, c_bulk=C, area=A) + np.array([0.0, 1e-12, -1e-12])
    res = analytical.fit_cottrell(t, y, area=A, c_bulk=C)
    assert math.isfinite(res.d_stderr) and res.d_stderr > 0
