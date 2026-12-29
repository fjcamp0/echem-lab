"""Peak charge and electroactive amount from a fit (echemlab.peak_charge).

Oracles: Γ_Q = |Q|/nFA of a reversible layer equals the Γ simulated (Bard, Faulkner and
White 2022, §17.2.2(a), p. 760: the area under the wave is nFAΓ), also with C_dl and a
polynomial background added and fitted; a thick film's Γ_Q falls short of Γ at high v
and reaches it at low v; the limit sensitivity of a constant current is i·δE/v. The fit's
own numbers are compared bit for bit with a fixture frozen before the peak-charge feature touched
fit.py.
"""

from __future__ import annotations

import json
import math
import platform
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from _peak_charge_cases import (
    CDL_F,
    ELECTRODE,
    LAYER,
    LAYER_WAVE,
    SOLUTION,
    SOLUTION_WAVE,
    layer_fit,
    layer_sweep,
    snapshot,
    solution_fit,
)

from echemlab import api, batch, engine, fit, peak_charge, surface
from echemlab import background as bgm
from echemlab.config import FitConfig, ReadSpec
from echemlab.mixed import MixedModel
from echemlab.params import Pulse, Waveform
from echemlab.surface import FARADAY, SurfaceCouple, SurfaceModel

FIXTURE = Path(__file__).parent / "fixtures" / "fit_before_peak_charge.json"
AREA_CM2 = ELECTRODE.area_m2 * 1e4


# ------------------------------------------------------------- the fit is unchanged
# The fixture was frozen on an Apple M2 (arm64, Accelerate BLAS); only there is a bitwise
# comparison meaningful. Elsewhere (Windows x86 with OpenBLAS) the fitted values
# are bit-identical but the last bits of the BLAS and libm move quantities that are round-off
# by construction: the rmse of a noise-free fit (1.3e-19 A, 6.5e-23 A) and the σ that scale
# with it moved by 7e-6 and 6.9x relative. So the exact comparison runs on darwin/arm64 only.
FROZEN_HERE = sys.platform == "darwin" and platform.machine() == "arm64"
VALUE_RTOL = 1e-12  # fitted values, C_dl, background coefficients, R²
FLOOR_OF_MAX_I = 1e-12  # rmse floor, as a fraction of the sweep's max |i|
CORRELATION_ATOL = 1e-10  # a correlation lies in [-1, 1]; measured off macOS 3.2e-14


def _close(x: str | None, frozen: str | None, rtol: float = 0.0, atol: float = 0.0) -> bool:
    """Two float.hex strings (or None) agree within rtol·|frozen| + atol."""
    if x is None or frozen is None:
        return x is frozen
    a, b = float.fromhex(x), float.fromhex(frozen)
    return abs(a - b) <= rtol * abs(b) + atol


def _assert_near_frozen(out: fit.FitOutcome, frozen: dict) -> None:
    """The fit equals the frozen one off the platform it was frozen on: values to 1e-12 relative,
    and the round-off quantities (rmse, σ, cdl_err) against an absolute floor of
    1e-12·max|i|. A σ is proportional to the rmse, so its floor is σ_frozen·floor/rmse_frozen:
    the σ an rmse of 1e-12·max|i| would give. Hashes of float arrays are not compared here
    (they are last-bit records); those of integer and boolean arrays are."""
    snap = snapshot(out)
    floor = FLOOR_OF_MAX_I * max(float(np.max(np.abs(sf.measured_A))) for sf in out.sweeps)
    for key in ("n_evaluations", "n_points", "success", "message", "warnings"):
        assert snap[key] == frozen[key], key
    assert snap["values"].keys() == frozen["values"].keys()
    for k, v in snap["values"].items():
        assert _close(v, frozen["values"][k], rtol=VALUE_RTOL), k
    assert _close(snap["r2"], frozen["r2"], rtol=VALUE_RTOL)
    assert _close(snap["rmse_A"], frozen["rmse_A"], atol=floor)
    rmse0 = float.fromhex(frozen["rmse_A"])
    assert snap["errors"].keys() == frozen["errors"].keys()
    for k, v in snap["errors"].items():
        sigma0 = abs(float.fromhex(frozen["errors"][k]))
        assert _close(v, frozen["errors"][k], atol=sigma0 * floor / rmse0), k
    if frozen["correlation"] is None:
        assert snap["correlation"] is None
    else:
        for k, row in frozen["correlation"].items():
            for j, x in row.items():
                assert _close(snap["correlation"][k][j], x, atol=CORRELATION_ATOL), (k, j)
    assert len(snap["sweeps"]) == len(frozen["sweeps"])
    for s, f in zip(snap["sweeps"], frozen["sweeps"], strict=True):
        for key in ("n_points", "fitted", "segment"):
            assert s[key] == f[key], key
        for key in ("cdl_uF", "r2", "scan_rate_V_s", "cpe_Q_uF"):
            assert _close(s[key], f[key], rtol=VALUE_RTOL), key
        assert s["background_coef"].keys() == f["background_coef"].keys()
        for k, v in s["background_coef"].items():
            assert _close(v, f["background_coef"][k], rtol=VALUE_RTOL), k
        assert _close(s["rmse_A"], f["rmse_A"], atol=floor)
        srmse0 = float.fromhex(f["rmse_A"])
        for key in ("cdl_err_uF", "cpe_Q_err_uF"):
            if f[key] is None:
                assert s[key] is None, key
                continue
            sigma0 = abs(float.fromhex(f[key]))
            assert _close(s[key], f[key], atol=sigma0 * floor / srmse0), key


def test_fit_numbers_are_bit_identical_to_before_peak_charge():
    """Every number fit_sweeps reports (values, σ, C_dl, background, R², the simulated
    curve's bytes) equals the fixture captured before SweepFit kept its parts.
    Bit for bit on darwin/arm64, where it was frozen (Accelerate BLAS); elsewhere another
    BLAS moves the last bits, so `_assert_near_frozen` applies."""
    frozen = json.loads(FIXTURE.read_text(encoding="utf-8"))
    for name, out in (("layer", layer_fit()), ("solution", solution_fit())):
        if FROZEN_HERE:
            assert snapshot(out) == frozen[name], name
        else:
            _assert_near_frozen(out, frozen[name])


def test_kept_parts_sum_to_the_simulated_current_exactly():
    """simulated = faradaic + capacitive + background, the same sum the fit made."""
    sf = layer_fit().sweeps[0]
    assert np.array_equal(sf.faradaic_A + sf.capacitive_A + sf.background_A, sf.simulated_A)
    assert sf.time_s is not None and sf.time_s.shape == sf.potential.shape


# ------------------------------------------------------------------------ oracles
def test_reversible_layer_gamma_q_equals_gamma():
    """A reversible layer alone (C_dl fitted, ~0): Γ_Q = Γ to the trapezoid's accuracy,
    forward and back, |Q_b/Q_f| = 1, and the model's charge equals the data's."""
    sw = layer_sweep(cdl_F=0.0, bg=(0.0, 0.0))
    sw = replace(sw, background=None)
    out = fit.fit_sweeps([sw], LAYER, ELECTRODE, ["Cdl_uF"], workers=1)
    rep = peak_charge.report(LAYER, ELECTRODE, out, LAYER_WAVE)
    s = rep["sweeps"][0]
    fwd, back = s["segments"]
    assert rep["n"] == 1 and rep["area_cm2"] == pytest.approx(AREA_CM2)
    assert fwd["Gamma_Q_mol_cm2"] == pytest.approx(LAYER.Gamma_mol_cm2, rel=1e-5, abs=0)
    assert back["Gamma_Q_mol_cm2"] == pytest.approx(LAYER.Gamma_mol_cm2, rel=1e-5, abs=0)
    assert fwd["Q_meas_C"] > 0 > back["Q_meas_C"]  # anodic forward, cathodic back (IUPAC)
    assert fwd["N_mol"] == pytest.approx(LAYER.Gamma_mol_cm2 * AREA_CM2, rel=1e-5, abs=0)
    assert fwd["Q_mod_C"] == pytest.approx(fwd["Q_meas_C"], rel=1e-9, abs=0)
    assert s["Q_back_over_fwd"] == pytest.approx(1.0, abs=1e-6)
    assert s["coherence"]["verdict"].startswith("agrees")


def test_cdl_and_polynomial_background_fitted_then_gamma_q_recovered():
    """C_dl and a quadratic background added to a reversible layer, 0.3 % noise, then
    fitted with Γ and E0′ from starts 25 % and 20 mV off: Γ_Q of the data within 2 % of
    the true Γ, forward and back."""
    area = engine.electrode_area_m2(ELECTRODE)
    sim = surface.simulate(LAYER, area, LAYER_WAVE, points_per_volt=1000)
    E = sim.potential
    i = sim.current + CDL_F * np.gradient(E, sim.time) + 3e-8 + 4e-8 * E + 6e-8 * E**2
    i = i + 0.003 * np.abs(i).max() * np.random.default_rng(5).standard_normal(i.size)
    windows = {1: ((-0.3, -0.12), (0.36, 0.5)), 2: ((0.36, 0.5), (-0.3, -0.12))}
    bg = bgm.Background(windows=windows, faradaic=2)
    sw = fit.Sweep("bg", E, i, LAYER_WAVE, sim.time, background=bg)
    start = SurfaceModel(couples=(SurfaceCouple(E0=0.08),), Gamma_mol_cm2=1.5e-10)
    out = fit.fit_sweeps([sw], start, ELECTRODE, ["S.Gamma", "ET1.E0", "Cdl_uF"], workers=1)
    rep = peak_charge.report(start, ELECTRODE, out, LAYER_WAVE)
    fwd, back = rep["sweeps"][0]["segments"]
    assert out.sweeps[0].background_coef is not None and len(out.sweeps[0].background_coef) == 3
    assert fwd["Gamma_Q_mol_cm2"] == pytest.approx(2e-10, rel=0.02, abs=0)
    assert back["Gamma_Q_mol_cm2"] == pytest.approx(2e-10, rel=0.02, abs=0)
    assert rep["Gamma_model_mol_cm2"] == pytest.approx(out.values["S.Gamma"], rel=1e-12, abs=0)
    assert rep["sweeps"][0]["coherence"]["verdict"].startswith("agrees")


@pytest.mark.slow
def test_thick_film_gamma_q_short_at_high_v_plateau_at_low_v():
    """A film with τ = 0.2 s: at 0.005 and 0.01 V/s (thin-layer) Γ_Q = c·d within 1 %, the
    plateau; at 5 V/s (semi-infinite in the film) Γ_Q < 0.8 Γ and the check names
    incomplete conversion. The series is the data, sorted by v."""
    film = SurfaceModel(Gamma_mol_cm2=5e-9, tau_film_s=0.2)
    area = engine.electrode_area_m2(ELECTRODE)
    sweeps, waves = [], []
    for v in (5.0, 0.01, 0.005):
        wave = Waveform("CV", E_start=-0.4, E_vertex=0.4, scan_rate_V_s=v)
        sim = surface.simulate(film, area, wave, points_per_volt=1000)
        sweeps.append(fit.Sweep(f"{v} V/s", sim.potential, sim.current, wave, sim.time))
        waves.append(wave)
    out = fit.fit_sweeps(sweeps, film, ELECTRODE, ["Cdl_uF"], workers=1)
    rep = peak_charge.report(film, ELECTRODE, out, waves)
    series = rep["series"]
    assert [r["scan_rate_V_s"] for r in series] == [0.005, 0.01, 5.0]
    low, mid, high = (r["Gamma_Q_fwd_mol_cm2"] for r in series)
    assert low == pytest.approx(5e-9, rel=0.01, abs=0)
    assert mid == pytest.approx(5e-9, rel=0.01, abs=0)
    assert high < 0.8 * 5e-9
    fast = next(s for s in rep["sweeps"] if s["scan_rate_V_s"] == 5.0)
    assert fast["coherence"]["verdict"].startswith("incomplete conversion")
    assert rep["kind"] == "film" and "plateau" in rep["series_note"]


def test_limit_sensitivity_of_a_constant_current_is_i_delta_e_over_v():
    """A constant faradaic current i on a 0.1 V/s ramp: moving a limit inward by δE takes
    i·δE/v off Q (outward is clipped at the segment's end, so the inward move decides)."""
    E = np.linspace(-0.3, 0.5, 801)
    v, i0 = 0.1, 1e-6
    t = (E - E[0]) / v
    sf = SimpleNamespace(
        name="flat", scan_rate_V_s=v, potential=E, measured_A=np.full_like(E, i0),
        simulated_A=np.full_like(E, i0), faradaic_A=np.full_like(E, i0),
        capacitive_A=np.zeros_like(E), background_A=None, time_s=t,
        fitted=np.ones(E.size, bool), segment=np.ones(E.size, int), cdl_uF=0.0,
        cdl_err_uF=0.0,
    )  # fmt: skip
    out = SimpleNamespace(sweeps=[sf], values={}, capacitance=None, resistance=None)
    rep = peak_charge.report(LAYER, ELECTRODE, out, LAYER_WAVE, delta_E_V=0.01)
    seg = rep["sweeps"][0]["segments"][0]
    assert seg["Q_meas_C"] == pytest.approx(i0 * 8.0, rel=1e-12, abs=0)  # 0.8 V at 0.1 V/s
    assert seg["dQ_start_C"] == pytest.approx(i0 * 0.01 / v, rel=1e-9, abs=0)
    assert seg["dQ_end_C"] == pytest.approx(i0 * 0.01 / v, rel=1e-9, abs=0)
    assert seg["dQ_limits_C"] == pytest.approx(math.sqrt(2) * i0 * 0.1, rel=1e-9, abs=0)
    assert rep["sweeps"][0]["notes"] == [peak_charge.NO_CDL_NOTE]  # C_dl not fitted: said
    with pytest.raises(ValueError, match="delta_E_V"):
        peak_charge.report(LAYER, ELECTRODE, out, LAYER_WAVE, delta_E_V=0.0)


def test_fit_window_sets_the_integration_limits():
    """Only the fitted points bound the integral: a window that cuts the wave's tail
    gives a smaller charge and a larger limit sensitivity than the whole segment."""
    sw = replace(layer_sweep(cdl_F=0.0, bg=(0.0, 0.0)), background=None, window=(0.0, 0.5))
    out = fit.fit_sweeps([sw], LAYER, ELECTRODE, ["Cdl_uF"], workers=1)
    seg = peak_charge.report(LAYER, ELECTRODE, out, LAYER_WAVE)["sweeps"][0]["segments"][0]
    assert seg["E_from_V"] == pytest.approx(0.0, abs=1.5e-3)
    assert seg["Gamma_Q_mol_cm2"] < 0.99 * LAYER.Gamma_mol_cm2
    assert seg["dQ_limits_C"] > 1e-3 * abs(seg["Q_meas_C"])


# ----------------------------------------------------------------------- refusals
def test_cpe_is_refused_clearly():
    """A CPE fit (Q projected per sweep): no charge, the CPE named as the reason."""
    sw = replace(layer_sweep(bg=(0.0, 0.0)), background=None)
    out = fit.fit_sweeps([sw], LAYER, ELECTRODE, ["Cdl_uF"], workers=1,
                         capacitance=bgm.CPE(alpha=0.9))  # fmt: skip
    rep = peak_charge.report(LAYER, ELECTRODE, out, LAYER_WAVE)
    assert rep["available"] is False
    assert rep["reason"] == peak_charge.REFUSALS["cpe"] and "CPE" in rep["reason"]
    assert peak_charge.csv_columns(rep) == {"peak_charge": peak_charge.REFUSALS["cpe"]}


def test_solution_model_has_q_but_no_gamma_q():
    """A solution model: Q forward and back, but Γ_Q, N and the coherence absent."""
    rep = peak_charge.report(SOLUTION, ELECTRODE, solution_fit(), SOLUTION_WAVE)
    s = rep["sweeps"][0]
    assert rep["kind"] == "solution" and rep["n"] is None
    assert all(seg["Gamma_Q_mol_cm2"] is None and seg["N_mol"] is None
               for seg in s["segments"])  # fmt: skip
    assert s["segments"][0]["Q_meas_C"] > 0 and "coherence" not in s
    assert peak_charge.SOLUTION_NOTE in s["notes"]
    cols = peak_charge.csv_columns(rep)
    assert math.isnan(cols["Gamma_Q_fwd_mol_cm2"]) and cols["Q_fwd_C"] > 0
    assert "series" not in rep


def _fake(**sweep):
    """A one-sweep outcome with the layer's arrays (for the refusal checks)."""
    sf = layer_fit().sweeps[0]
    return SimpleNamespace(sweeps=[replace(sf, **sweep)], values={}, capacitance=None,
                           resistance=None)  # fmt: skip


@pytest.mark.parametrize(
    ("model", "outcome_edit", "wave", "key"),
    [
        (replace(LAYER, Ru_ohm=50.0), {}, LAYER_WAVE, "behind_ru"),
        (LAYER, {"resistance": {"law": "mixing"}}, LAYER_WAVE, "behind_ru"),
        (LAYER, {"resistance": {"R_p_ohm": 1e6}}, LAYER_WAVE, "r_p"),
        (MixedModel.__new__(MixedModel), {}, LAYER_WAVE, "mixed"),
    ],
)
def test_fit_wide_refusals_are_named(model, outcome_edit, wave, key):
    """R_u (the model's or a law), R_p and a mixed model: refused fit-wide, by name."""
    out = _fake()
    for k, v in outcome_edit.items():
        setattr(out, k, v)
    rep = peak_charge.report(model, ELECTRODE, out, wave)
    assert rep["available"] is False and rep["reason"] == peak_charge.REFUSALS[key]


def test_pulse_staircase_and_unkept_parts_are_refused_per_sweep():
    """A pulse or staircase waveform, or a sweep without its parts (behind R_u)."""
    dpv = Waveform("DPV", E_start=-0.3, E_vertex=0.5, pulse=Pulse())
    stair = replace(LAYER_WAVE, acquisition=replace(LAYER_WAVE.acquisition, mode="staircase"))
    for wave, key in ((dpv, "pulse"), (stair, "staircase")):
        rep = peak_charge.report(LAYER, ELECTRODE, _fake(), wave)
        assert rep["sweeps"][0]["reason"] == peak_charge.REFUSALS[key]
        assert rep["reason"] == peak_charge.REFUSALS[key]
    rep = peak_charge.report(LAYER, ELECTRODE, _fake(faradaic_A=None), LAYER_WAVE)
    assert rep["reason"] == peak_charge.REFUSALS["not_kept"]


# ------------------------------------------- regressions
def test_zero_charge_never_agrees():
    """Q = 0 against a positive Γ used to get an infinite tolerance and 'agrees'."""
    seg = {"Gamma_Q_mol_cm2": 0.0, "Gamma_Q_mod_mol_cm2": 0.0, "Q_meas_C": 0.0,
           "dQ_limits_C": 0.0}  # fmt: skip
    coh = peak_charge.coherence(seg, 2e-10)
    assert coh["tolerance"] == peak_charge.AGREE_REL
    assert not coh["verdict"].startswith("agrees")


def test_no_waveform_is_refused_not_read_as_a_ramp():
    """Without its waveform a sweep cannot be told from a staircase: refused."""
    rep = peak_charge.report(LAYER, ELECTRODE, _fake())
    assert rep["available"] is False and rep["reason"] == peak_charge.REFUSALS["no_wave"]


def test_limit_shift_between_coarse_samples_still_moves_q():
    """Samples 80 mV apart, δE = 10 mV, 1 µA at 0.1 V/s: each limit's sensitivity is
    i·δE/v = 1e-7 C (it snapped to the same sample, 0, before)."""
    E = np.linspace(-0.3, 0.5, 11)  # 80 mV apart
    v, i0 = 0.1, 1e-6
    sf = SimpleNamespace(
        name="coarse", scan_rate_V_s=v, potential=E, measured_A=np.full_like(E, i0),
        simulated_A=np.full_like(E, i0), faradaic_A=np.full_like(E, i0),
        capacitive_A=np.zeros_like(E), background_A=None, time_s=(E - E[0]) / v,
        fitted=np.ones(E.size, bool), segment=np.ones(E.size, int), cdl_uF=1.0,
        cdl_err_uF=0.1,
    )  # fmt: skip
    out = SimpleNamespace(sweeps=[sf], values={}, capacitance=None, resistance=None)
    seg = peak_charge.report(LAYER, ELECTRODE, out, LAYER_WAVE)["sweeps"][0]["segments"][0]
    assert seg["dQ_start_C"] == pytest.approx(1e-7, rel=1e-9, abs=0)
    assert seg["dQ_end_C"] == pytest.approx(1e-7, rel=1e-9, abs=0)


def test_two_forward_legs_are_not_a_forward_and_back():
    """Segments 1 and 3 of a two-cycle CV run the same way: no back, no ratio."""
    wave = replace(LAYER_WAVE, n_cycles=2)
    area = engine.electrode_area_m2(ELECTRODE)
    sim = surface.simulate(LAYER, area, wave, points_per_volt=500)
    sw = fit.Sweep("two", sim.potential, sim.current, wave, sim.time, segments=(1, 3))
    out = fit.fit_sweeps([sw], LAYER, ELECTRODE, ["Cdl_uF"], workers=1)
    rep = peak_charge.report(LAYER, ELECTRODE, out, wave)
    s = rep["sweeps"][0]
    assert [g["segment"] for g in s["segments"]] == [1, 3]
    assert s["back_segment"] is None and s["Q_back_over_fwd"] is None
    cols = peak_charge.csv_columns(rep)
    assert math.isnan(cols["Q_back_C"]) and math.isnan(cols["Q_back_over_fwd"])
    assert cols["Gamma_Q_fwd_mol_cm2"] == pytest.approx(LAYER.Gamma_mol_cm2, rel=1e-4, abs=0)


def test_coupled_fit_behind_ru_keeps_no_parts():
    """Behind R_u fit_sweeps takes the coupled path: no parts kept, and the report says
    why (the model's Ru_ohm)."""
    model = replace(LAYER, Ru_ohm=100.0)
    area = engine.electrode_area_m2(ELECTRODE)
    sim = surface.simulate(model, area, LAYER_WAVE, Cdl_F=CDL_F)
    sw = fit.Sweep("ru", sim.potential, sim.current, LAYER_WAVE, sim.time)
    out = fit.fit_sweeps([sw], model, ELECTRODE, ["Cdl_uF"], workers=1, cdl_start_uF=2.0)
    assert out.sweeps[0].faradaic_A is None and out.sweeps[0].capacitive_A is None
    rep = peak_charge.report(model, ELECTRODE, out, LAYER_WAVE)
    assert rep["reason"] == peak_charge.REFUSALS["behind_ru"]


# ------------------------------------------------------------- where users see it
def test_api_fit_carries_the_report_and_the_manifest_block():
    """api.fit: FitResult.peak_charge and the manifest's fit.peak_charge, equal, not aliased."""
    sw = layer_sweep()
    ds = api.Dataset("layer", sw.potential, sw.current_A, LAYER_WAVE, sw.time_s,
                     background=sw.background)  # fmt: skip
    spec = api.FitSpec(shared=("S.Gamma", "ET1.E0"), per_dataset=("Cdl_uF",), workers=1,
                       resolution_check=False)  # fmt: skip
    start = SurfaceModel(couples=(SurfaceCouple(E0=0.08),), Gamma_mol_cm2=1.5e-10)
    res = api.fit(start, [ds], spec, ELECTRODE)
    block = res.manifest["fit"]["peak_charge"]
    assert block == res.peak_charge and block is not res.peak_charge
    fwd = res.peak_charge["sweeps"][0]["segments"][0]
    assert fwd["Gamma_Q_mol_cm2"] == pytest.approx(2e-10, rel=1e-3, abs=0)
    json.dumps(res.manifest)  # JSON-ready


def test_cli_row_and_manifest_carry_the_peak_charge(tmp_path):
    """fit_folder.py's fit_one: results.csv columns and the manifest's fit block."""
    sw = layer_sweep(bg=(0.0, 0.0))
    path = tmp_path / "layer.txt"
    np.savetxt(path, np.column_stack([sw.potential, sw.current_A]))
    cfg = FitConfig(
        chemistry=SurfaceModel(couples=(SurfaceCouple(E0=0.08),), Gamma_mol_cm2=1.5e-10),
        electrode=ELECTRODE, waveform=LAYER_WAVE, fit=["S.Gamma", "ET1.E0", "Cdl_uF"],
        read=ReadSpec(potential=0, current=1, current_unit="A", pattern="*.txt"),
    )  # fmt: skip
    res = batch.fit_one(str(path), cfg, check=False, root=str(tmp_path))
    row = res["row"]
    assert row["status"] == "ok", row.get("message")
    assert row["peak_charge"] == "ok"
    assert row["Gamma_Q_fwd_mol_cm2"] == pytest.approx(2e-10, rel=2e-3, abs=0)
    assert row["Q_back_over_fwd"] == pytest.approx(1.0, abs=2e-3)
    assert row["peak_charge_check"].startswith("agrees")
    block = res["manifest"]["fit"]["peak_charge"]
    assert block["available"] and block["sweeps"][0]["available"]
    assert block["sweeps"][0]["segments"][0]["Q_meas_C"] == row["Q_fwd_C"]


def test_cli_row_says_why_with_a_cpe(tmp_path):
    """A CPE in fit.yaml: the row's peak_charge column holds the refusal, no numbers."""
    sw = layer_sweep(bg=(0.0, 0.0))
    path = tmp_path / "layer.txt"
    np.savetxt(path, np.column_stack([sw.potential, sw.current_A]))
    cfg = FitConfig(chemistry=LAYER, electrode=ELECTRODE, waveform=LAYER_WAVE, fit=["Cdl_uF"],
                    read=ReadSpec(potential=0, current=1, current_unit="A", pattern="*.txt"),
                    capacitance=bgm.CPE(alpha=0.9))  # fmt: skip
    row = batch.fit_one(str(path), cfg, check=False, root=str(tmp_path))["row"]
    assert row["status"] == "ok", row.get("message")
    assert row["peak_charge"] == peak_charge.REFUSALS["cpe"] and "Q_fwd_C" not in row


def test_app_table_reads_gamma_q_against_v():
    """The app's Fit data table: one row per file by ascending v, Γ_Q and Γ_Q/Γ shown."""
    from app_parts import fit_cv

    rep = {"available": True, "sweeps": []}
    for v, g in ((1.0, 4e-9), (0.01, 5e-9)):
        seg = {"Q_meas_C": 1e-6, "dQ_limits_C": 1e-9, "Gamma_Q_mol_cm2": g, "segment": 1,
               "direction": "positive"}  # fmt: skip
        back = {**seg, "segment": 2, "direction": "negative"}
        rep["sweeps"].append({
            "file": f"{v}", "scan_rate_V_s": v, "available": True, "segments": [seg, back],
            "Q_back_over_fwd": 0.98, "coherence": {"Gamma_Q_over_model": g / 5e-9},
        })  # fmt: skip
    rep["sweeps"].append({"file": "x", "scan_rate_V_s": 0.1, "available": False})
    table = fit_cv.peak_charge_table(rep)
    assert list(table["file"]) == ["0.01", "1.0"]
    assert list(table["Γ_Q / Γ"]) == ["1.0000", "0.8000"]
    assert table["Q fwd (µC)"].iloc[0] == "1 ± 0.001"


def test_app_report_falls_back_to_the_fit_waveform():
    """Records without a waveform: the fit's one is used for every file."""
    from app_parts import fit_cv

    out = layer_fit()
    rep = fit_cv.peak_charge_report(out, LAYER, ELECTRODE, LAYER_WAVE, [{}])
    assert rep["available"] and rep["sweeps"][0]["segments"]


def test_gamma_q_uses_n_of_every_couple_and_a_fitted_area():
    """n = Σn over the couples; a fitted area (E.area_mm2, mm²) replaces the electrode's."""
    two = SurfaceModel(couples=(SurfaceCouple(E0=0.0, n=1), SurfaceCouple(E0=0.3, n=2)))
    out = _fake()
    out.values = {fit.AREA_KEY: 2.0}
    rep = peak_charge.report(two, ELECTRODE, out, LAYER_WAVE)
    seg = rep["sweeps"][0]["segments"][0]
    assert rep["n"] == 3 and rep["area_cm2"] == pytest.approx(0.02)
    expected = abs(seg["Q_meas_C"]) / (3 * FARADAY * 0.02)
    assert seg["Gamma_Q_mol_cm2"] == pytest.approx(expected, rel=1e-12, abs=0)


def test_a_failing_read_out_is_a_reason_not_a_lost_fit():
    """report_or_reason: an exception inside the read-out becomes available False with
    its type and message (the CLI, the API and the app call it)."""
    out = _fake()
    rep = peak_charge.report_or_reason(LAYER, ELECTRODE, out, [LAYER_WAVE, LAYER_WAVE])
    assert rep["available"] is False and rep["reason"].startswith("failed: ValueError")
    assert peak_charge.csv_columns(rep)["peak_charge"].startswith("failed: ValueError")


# ------------------------------------------- regressions, API and series
def test_api_matches_each_dataset_to_its_own_waveform():
    """Two datasets at 0.05 and 0.5 V/s fitted together: each report row carries its own
    file and scan rate, Γ_Q = Γ for both, and the series runs by ascending v."""
    area = engine.electrode_area_m2(ELECTRODE)
    datasets = []
    for name, v in (("fast", 0.5), ("slow", 0.05)):
        wave = replace(LAYER_WAVE, scan_rate_V_s=v)
        sim = surface.simulate(LAYER, area, wave, points_per_volt=1000)
        datasets.append(api.Dataset(name, sim.potential, sim.current, wave, sim.time))
    spec = api.FitSpec(shared=(), per_dataset=("Cdl_uF",), workers=1, resolution_check=False)
    res = api.fit(LAYER, datasets, spec, ELECTRODE)
    rows = {s["file"]: s for s in res.peak_charge["sweeps"]}
    assert rows["fast"]["scan_rate_V_s"] == 0.5 and rows["slow"]["scan_rate_V_s"] == 0.05
    for s in rows.values():
        g = s["segments"][0]["Gamma_Q_mol_cm2"]
        assert g == pytest.approx(LAYER.Gamma_mol_cm2, rel=1e-4, abs=0)
    assert [r["file"] for r in res.peak_charge["series"]] == ["slow", "fast"]


def test_api_ca_fit_says_why():
    """A CA (Cottrell) fit through api.fit: the block says not available, as a CA."""
    wave = Waveform("CA", E_start=0.0, E_vertex=0.5)
    sim = engine.run(fit.from_chemistry(SOLUTION), ELECTRODE, wave)
    ds = api.Dataset("step", None, sim.current, wave, sim.time)
    res = api.fit(SOLUTION, [ds], api.FitSpec((), resolution_check=False), ELECTRODE)
    assert res.peak_charge["available"] is False
    assert res.peak_charge["reason"] == peak_charge.REFUSALS["ca"]
    assert res.manifest["fit"]["peak_charge"] == res.peak_charge
