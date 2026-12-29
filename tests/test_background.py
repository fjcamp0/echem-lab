"""Background baseline fitted with the model: echemlab.background and fit.Sweep.background."""

from dataclasses import replace

import numpy as np
import pytest

from echemlab import background as bgm
from echemlab import config, deltaep, engine, fit, provenance
from echemlab.params import Chemistry, Electrode, Waveform

PLANAR = Electrode(geometry="planar", area_mm2=7.07)
WAVE = Waveform(technique="CV", scan_rate_V_s=0.1)  # 0.5 → −0.5 → 0.5 V
TRUTH = Chemistry(kinetics="butler_volmer", k0_cm_s=2e-3, D_ox_cm2_s=7e-6, D_red_cm2_s=7e-6)
GUESS = replace(TRUTH, k0_cm_s=2e-2, D_ox_cm2_s=4e-6, D_red_cm2_s=4e-6)
NAMES = ["k0_cm_s", "D_cm2_s", "Cdl_uF"]


@pytest.fixture(scope="module")
def sim():
    """The true CV: potential, time, Faradaic current, on 1001 output times (2 mV apart: the
    point counts below were set on them; the native default is 0.5 mV)."""
    s = engine.run(TRUTH, PLANAR, WAVE, t_eval=np.linspace(0.0, 20.0, 1001))
    return s.potential, s.time, s.current


def test_background_checks_and_record_round_trip():
    """A background needs a part and a window; record() reads back through from_record."""
    bg = bgm.Background({1: ((0.3, 0.5),), 2: ((-0.5, -0.4), (0.3, 0.5))}, 1, 2, True)
    bg.validate()
    assert bgm.from_record(bg.record()) == bg
    assert bg.n_terms() == 4
    for bad in (
        bgm.Background({1: ((0.3, 0.5),)}, None, None),
        bgm.Background({}, 1, None),
        bgm.Background({1: ((0.5, 0.3),)}, 1, None),
        bgm.Background({0: ((0.3, 0.5),)}, 1, None),
        bgm.Background({1: ((0.3, 0.5),)}, 3, None),
        bgm.Background({1: ((0.3, 0.5),)}, 1, 0),  # a constant ΔC would be C_dl again
    ):
        with pytest.raises(ValueError):
            bad.validate()
    with pytest.raises(ValueError, match="unknown"):
        bgm.from_record({**bg.record(), "order": 2})


def test_capacitive_basis_has_no_constant_term_and_flips_with_the_sweep(sim):
    """The capacitive columns vanish at the centre of the range and change sign with dE/dt;
    the faradaic ones do not depend on the direction."""
    E, t, _ = sim
    dEdt = np.gradient(E, t)
    cols, labels = bgm.basis(E, dEdt, bgm.Background({1: ((0.3, 0.5),)}, 1, 1))
    assert labels == ["B0_A", "B1_A", "dC1_F"]
    mid = np.argmin(np.abs(E))
    assert cols[mid, 2] == pytest.approx(0.0, abs=1e-3 * np.abs(cols[:, 2]).max())
    seg = deltaep.segment_index(E)
    a = np.flatnonzero((seg == 1) & np.isclose(E, 0.3, atol=1e-3))[0]
    b = np.flatnonzero((seg == 2) & np.isclose(E, 0.3, atol=1e-3))[0]
    assert cols[a, 1] == pytest.approx(cols[b, 1], rel=1e-2)
    assert cols[a, 2] == pytest.approx(-cols[b, 2], rel=1e-2)
    mask = bgm.window_mask(E, seg, bgm.Background({2: ((0.3, 0.5),)}, 1, None))
    assert mask.any() and set(seg[mask]) == {2} and E[mask].min() >= 0.3


def test_linear_terms_are_solved_with_c_dl_and_c_dl_is_not_counted_twice(sim):
    """Only C_dl fitted (one simulation round): a constant 5 µF, a sloping extra capacitance
    and a linear faradaic background are all recovered, and with a constant capacitance
    alone the capacitive term stays at zero (C_dl holds the constant)."""
    E, t, i_F = sim
    dEdt = np.gradient(E, t)
    bg = bgm.Background({1: ((0.3, 0.5),), 2: ((-0.5, -0.3),)}, 1, 1)
    x = E / 0.5  # background.basis' x on this range
    i = i_F + 5e-6 * dEdt + 2e-6 * x * dEdt + (1e-7 + 3e-7 * x)
    out = fit.fit_sweeps([fit.Sweep("cv", E, i, WAVE, time_s=t, background=bg)], TRUTH,
                         PLANAR, ["Cdl_uF"], workers=1)  # fmt: skip
    sf = out.sweeps[0]
    assert sf.cdl_uF == pytest.approx(5.0, rel=1e-6)
    assert sf.background_coef["dC1_F"] == pytest.approx(2e-6, rel=1e-6)
    assert sf.background_coef["B0_A"] == pytest.approx(1e-7, rel=1e-6)
    assert sf.background_coef["B1_A"] == pytest.approx(3e-7, rel=1e-6)
    np.testing.assert_allclose(sf.background_A, (1e-7 + 3e-7 * x) + 2e-6 * x * dEdt, atol=1e-15)
    plain = fit.fit_sweeps(
        [fit.Sweep("cv", E, i_F + 5e-6 * dEdt, WAVE, time_s=t, background=bg)], TRUTH, PLANAR,
        ["Cdl_uF"], workers=1,
    )  # fmt: skip
    assert plain.sweeps[0].cdl_uF == pytest.approx(5.0, rel=1e-6)
    assert abs(plain.sweeps[0].background_coef["dC1_F"]) < 1e-12
    # the background windows join the fitted points
    assert out.sweeps[0].fitted.all()


def test_a_constant_background_and_c_dl_on_one_direction_are_refused(sim):
    """On one sweep direction dE/dt is constant: a constant faradaic term is C_dl again."""
    E, t, i_F = sim
    bg = bgm.Background({1: ((0.3, 0.5),)}, 0, None)
    sw = fit.Sweep("cv", E, i_F, WAVE, time_s=t, segments=(1,), background=bg)
    with pytest.raises(ValueError, match="cannot be told apart from C_dl"):
        fit.fit_sweeps([sw], TRUTH, PLANAR, NAMES, workers=1)


def test_a_background_behind_r_u_is_refused(sim):
    """Behind R_u the background drops across R_u too: not linear, refused."""
    E, t, i_F = sim
    bg = bgm.Background({1: ((0.3, 0.5),)}, 1, None)
    with pytest.raises(ValueError, match="uncompensated resistance"):
        fit.fit_sweeps([fit.Sweep("cv", E, i_F, WAVE, time_s=t, background=bg)],
                       replace(TRUTH, Ru_ohm=50.0), PLANAR, NAMES, workers=1)  # fmt: skip


def test_windows_with_no_point_are_refused(sim):
    """A background whose windows hold no point of their segment names the sweep."""
    E, t, i_F = sim
    bg = bgm.Background({1: ((0.6, 0.7),)}, 1, None)
    with pytest.raises(ValueError, match="no point inside the background window segment 1"):
        fit.fit_sweeps([fit.Sweep("cv", E, i_F, WAVE, time_s=t, background=bg)], TRUTH,
                       PLANAR, ["Cdl_uF"], workers=1)  # fmt: skip


def test_fit_yaml_and_records_carry_the_background():
    """fit.yaml writes and reads the background; a CA config refuses one; records say it."""
    bg = bgm.Background({1: ((0.3, 0.5),), 2: ((-0.5, -0.4),)}, 1, 1)
    cfg = config.FitConfig(TRUTH, PLANAR, WAVE, fit=NAMES, background=bg)
    text = config.to_yaml(cfg)
    assert "background:" in text
    assert config.from_yaml(text).background == bg
    assert "background" not in config.to_yaml(replace(cfg, background=None))
    ca = config.to_yaml(replace(cfg, background=None, waveform=Waveform(technique="CA")))
    with pytest.raises(ValueError, match="CV or LSV"):
        config.from_yaml(ca + "background: " + str(bg.record()).replace("'", '"') + "\n")
    rec = provenance.fit_choice_record(None, {}, 10, bg)
    assert rec["background"]["windows_V"] == {"1": [[0.3, 0.5]], "2": [[-0.5, -0.4]]}
    assert provenance.fit_choice_record(None, {})["background"] == "none"


@pytest.mark.slow
def test_a_sloping_capacitance_is_fitted_and_k0_d_recovered(sim):
    """C(E) rising 80 % over 0.5 V: k⁰ and D recovered within 2 % with a linear capacitive
    background, C_dl reading the constant part."""
    E, t, i_F = sim
    dEdt = np.gradient(E, t)
    i = i_F + 5e-6 * (1 + 0.8 * (E - 0.2) / 0.5) * dEdt
    bg = bgm.Background({1: ((0.3, 0.5),), 2: ((0.3, 0.5),)}, None, 1)
    out = fit.fit_sweeps([fit.Sweep("cv", E, i, WAVE, time_s=t, background=bg)], GUESS,
                         PLANAR, NAMES, workers=1)  # fmt: skip
    assert out.values["D_cm2_s"] == pytest.approx(7e-6, rel=0.02)
    assert out.values["k0_cm_s"] == pytest.approx(2e-3, rel=0.02)
    assert out.sweeps[0].cdl_uF == pytest.approx(5 * (1 - 0.8 * 0.4), rel=0.02)


@pytest.mark.slow
def test_the_foot_of_a_cathodic_background_is_fitted_with_a_fit_window(sim):
    """A sigmoidal cathodic background (RuHex-like, half the peak current) rising below
    −0.4 V: a fit window ending at −0.35 V alone still leaves its foot, D off by > 2.5 %;
    with a linear background over windows at both ends, D and k⁰ within 2 %."""
    E, t, i_F = sim
    ip = np.abs(i_F).max()
    i = i_F - 0.5 * ip / (1 + np.exp((E + 0.5) / 0.08))
    win = {1: (-0.35, 0.5), 2: (-0.35, 0.5)}
    bg = bgm.Background({1: ((0.35, 0.5), (-0.35, -0.3)), 2: ((-0.35, -0.3),)}, 1, None)
    plain = fit.fit_sweeps([fit.Sweep("cv", E, i, WAVE, time_s=t, windows=win)], GUESS,
                           PLANAR, NAMES, workers=1)  # fmt: skip
    out = fit.fit_sweeps([fit.Sweep("cv", E, i, WAVE, time_s=t, windows=win, background=bg)],
                         GUESS, PLANAR, NAMES, workers=1)  # fmt: skip
    assert abs(plain.values["D_cm2_s"] / 7e-6 - 1) > 0.025
    assert out.values["D_cm2_s"] == pytest.approx(7e-6, rel=0.02)
    assert out.values["k0_cm_s"] == pytest.approx(2e-3, rel=0.02)


@pytest.mark.slow
def test_a_peak_baseline_subtracted_on_the_reverse_sweep_biases_the_fit_and_warns(sim):
    """A line through both sides of the reverse peak (how Diagnose measures it) subtracted
    before the fit removes the forward wave's tail: D off by > 5 %. The same windows as a
    background fitted with the model trip the overlap warning."""
    E, t, i_F = sim
    seg = deltaep.segment_index(E)
    rev = seg == 2
    sides = rev & (((E > -0.25) & (E < -0.15)) | ((E > 0.25) & (E < 0.35)))
    line = np.polyval(np.polyfit(E[sides], i_F[sides], 1), E)
    cut = np.where(rev, i_F - line, i_F)
    sub = fit.fit_sweeps([fit.Sweep("cv", E, cut, WAVE, time_s=t, segments=(2,))], GUESS,
                         PLANAR, ["k0_cm_s", "D_cm2_s"], workers=1)  # fmt: skip
    assert abs(sub.values["D_cm2_s"] / 7e-6 - 1) > 0.05
    bg = bgm.Background({2: ((-0.25, -0.15), (0.25, 0.35))}, 1, None)
    out = fit.fit_sweeps([fit.Sweep("cv", E, i_F, WAVE, time_s=t, background=bg)], GUESS,
                         PLANAR, NAMES, workers=1)  # fmt: skip
    assert any("segment 2" in w and "background windows" in w for w in out.warnings)
    assert out.values["D_cm2_s"] == pytest.approx(7e-6, rel=0.02)  # fitted, not subtracted


def test_points_are_counted_with_the_background_windows(sim):
    """Four ordinary points plus a background window's forty are
    a valid objective; the count of ten is made on their union."""
    E, t, i_F = sim
    bg = bgm.Background({2: ((-0.5, -0.42),)}, 1, None)
    sw = fit.Sweep("cv", E, i_F, WAVE, time_s=t, segments=(1,), windows={1: (0.494, 0.5)},
                   background=bg)  # fmt: skip
    p = fit._prepare(sw)
    assert int(p.w.sum()) == int(p.bgw.sum()) + 4 and int(p.bgw.sum()) >= 10
    with pytest.raises(ValueError, match="fewer than 10 points"):
        fit._prepare(replace(sw, background=None))


def test_every_background_window_must_hold_points(sim):
    """A window on a segment the sweep lacks, or outside its
    range, is refused by name even when another window holds points."""
    E, t, i_F = sim
    for wins in ({1: ((0.3, 0.5),), 99: ((0.3, 0.5),)}, {1: ((0.3, 0.5), (0.6, 0.7))}):
        bg = bgm.Background(wins, 1, None)
        with pytest.raises(ValueError, match="no point inside the background window segment"):
            fit._prepare(fit.Sweep("cv", E, i_F, WAVE, time_s=t, background=bg))
