"""The resolution check in provenance and at the end of every fit.

Every manifest carries `numerics.convergence`: the check of these same inputs, or
`"checked": false` and why. A fit reruns each dataset once at Numerics.refined() with the
best-fit parameters and records one table per dataset and a global verdict.
"""

import json
import math
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from echemlab import batch, convergence, engine, fit, provenance
from echemlab.config import FitConfig, ReadSpec, to_yaml
from echemlab.params import NUMERICS_PRESETS, RTOL_FLOOR, Chemistry, Electrode, Numerics, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

F_RT = 96485.33212 / (8.314462618 * 298.15)
# The wide-window case of tests/test_numerics.py: n·E = ±1 V, ψ = 10, ΔE_p ≈ 59.85 mV.
WIDE_CHEM = Chemistry(
    D_ox_cm2_s=1e-5,
    D_red_cm2_s=1e-5,
    kinetics="butler_volmer",
    k0_cm_s=10 * math.sqrt(math.pi * 1e-5 * F_RT * 1.0),
)
WIDE_WAVE = Waveform(E_start=1.0, E_vertex=-1.0, scan_rate_V_s=1.0)
EL = Electrode(area_mm2=1.0)
# A coarse native run: since the stale-Jacobian fix the wide window converges at every
# preset (Fast: largest change 0.011 mV in ΔE_p), so a coarse run takes a loose custom rtol.
# At 3e-3 against refined() (rtol 3e-5, mesh ×2): whole curve 2.7 %, i_p reverse 0.72 %,
# ΔE_p 4.5 mV (measured).
COARSE = Numerics(rtol=3e-3)
PLANAR = Electrode(geometry="planar", area_mm2=7.07)
WAVE = Waveform(technique="CV", scan_rate_V_s=0.1)
SERIES = Path(__file__).resolve().parents[1] / "examples" / "synthetic_scan_rate_series"


def _strict(man: dict) -> dict:
    """The manifest through strict JSON (no NaN, no Infinity), as a reader gets it."""
    return json.loads(json.dumps(man, allow_nan=False))


def _series(truth, rates, noise=0.0):
    """Scan-rate series of synthetic CVs (no capacitance), as tests/test_fit.py's."""
    out = []
    for k, v in enumerate(rates):
        wave = replace(WAVE, scan_rate_V_s=v)
        sim = engine.run(truth, PLANAR, wave)
        i = sim.current + noise * np.abs(sim.current).max() * np.random.default_rng(
            k
        ).standard_normal(sim.current.size)
        out.append(fit.Sweep(f"{v} V/s", sim.potential, i, wave))
    return out


# ------------------------------------------------------------------ simulations


def test_a_coarse_native_run_is_flagged_and_its_manifest_records_it():
    """The wide window on a coarse run (COARSE, rtol 3e-3; at Fast it read 0.31 % and
    0.12 mV until the stale Jacobian behind them was fixed). Measured: the reverse peak
    moves 0.72 % and ΔE_p 4.5 mV when rerun at refined() (rtol 3e-5, mesh ×2), the whole
    curve 2.7 %: not converged, and said."""
    coarse = COARSE
    table = convergence.check(
        lambda n: engine.run(WIDE_CHEM, EL, WIDE_WAVE, numerics=n), coarse, WIDE_WAVE,
        "nicholson",
    )  # fmt: skip
    assert not convergence.converged(table)
    rows = table.set_index("quantity")
    assert rows.loc["i_p reverse (A)", "change"] > 0.1  # %: 0.72 measured
    assert abs(rows.loc["ΔE_p (V)", "change"]) > 0.1  # mV: 4.5 measured
    block = convergence.record(table, coarse)
    man = _strict(provenance.manifest(WIDE_CHEM, EL, WIDE_WAVE, kind="simulation",
                                      numerics=coarse, check=block))  # fmt: skip
    got = man["numerics"]["convergence"]
    assert got["checked"] is True and got["converged"] is False
    assert got["verdict"] == "not converged" and got["check"] == "resolution"
    assert got["refined_numerics"] == {"preset": "custom", "rtol": 3e-5, "mesh_refine": 2.0}
    assert got["tolerances"] == {"potential_mV": 0.1, "relative_percent": 0.1}
    assert {r["quantity"] for r in got["table"]} >= {"ΔE_p (V)", "i_p reverse (A)"}
    dep = next(r for r in got["table"] if r["quantity"] == "ΔE_p (V)")
    assert dep["unit"] == "mV" and dep["converged"] is False
    assert got["echem-lab"] and got["checked_utc"].endswith("+00:00")
    assert "resolution check" in got["note"] and "not whether" in got["note"]
    # the run's own numerics stay beside the block, unchanged
    assert man["numerics"]["preset"] == "custom" and man["numerics"]["rtol"] == 3e-3


def test_a_manifest_without_a_check_says_checked_false():
    """No check run: the block is there, `"checked": false`, with the reason; a surface
    model (which takes no Numerics) says it is not covered, under a numerics key that holds
    only this block."""
    man = _strict(provenance.manifest(Chemistry(), Electrode(), Waveform(), kind="simulation",
                                      numerics=Numerics()))  # fmt: skip
    assert man["numerics"]["convergence"] == {"checked": False, "reason": convergence.NOT_RUN}
    layer = SurfaceModel(couples=(SurfaceCouple(),))
    man = _strict(provenance.manifest(layer, Electrode(), Waveform(), kind="simulation"))
    assert list(man["numerics"]) == ["convergence"]
    block = man["numerics"]["convergence"]
    assert block["checked"] is False and block["reason"].startswith("not checked: surface")
    # a manifest with no numerics given still says it
    bare = _strict(provenance.manifest(Chemistry(), Electrode(), Waveform(), kind="fit"))
    assert bare["numerics"] == {"convergence": {"checked": False, "reason": convergence.NOT_RUN}}


def test_table_record_is_strict_json_and_keeps_absent_quantities_as_null():
    """A quantity absent in both runs (an LSV's reverse peak) has NaN change and verdict
    None: null in the record, and the verdict ignores it."""
    rows = [
        convergence._row("i_p reverse (A)", math.nan, math.nan, potential=False),
        convergence._row("E_p forward (V)", 0.1, 0.10001, potential=True),
    ]
    table = convergence.pd.DataFrame(rows)
    rec = convergence.table_record(table)
    assert rec[0]["converged"] is None and rec[0]["change"] is None and rec[0]["value"] is None
    assert rec[1]["converged"] is True and rec[1]["change"] == pytest.approx(0.01)
    json.dumps(rec, allow_nan=False)


def test_coverage_by_model_kind():
    """Solution models are covered whole, mixed ones partly (a scope note), surface ones
    not at all (a reason)."""
    from echemlab.mixed import MixedModel

    assert convergence.coverage(Chemistry()) == (True, None)
    from echemlab.mechanism import from_chemistry

    assert convergence.coverage(from_chemistry(Chemistry())) == (True, None)
    # coverage reads the kind only: an uninitialised instance is enough
    covered, note = convergence.coverage(MixedModel.__new__(MixedModel))
    assert covered and note.startswith("partial")
    assert convergence.coverage(SurfaceModel(couples=(SurfaceCouple(),)))[0] is False


# ------------------------------------------------------------------ fits


@pytest.mark.slow
def test_a_global_fit_leaves_one_check_per_dataset():
    """Three scan rates, C_dl only fitted (one round, no optimiser; ~7 s): each dataset
    rerun once at refined(), its own table and verdict, a global verdict; and the fit
    manifest carries the same block under numerics.convergence."""
    sweeps = _series(Chemistry(), [0.05, 0.1, 0.2])
    out = fit.fit_sweeps(sweeps, Chemistry(), PLANAR, ["Cdl_uF"], workers=1,
                         resolution_check=True)  # fmt: skip
    block = out.convergence
    assert block["checked"] is True and block["parameters"] == "best fit"
    assert [d["dataset"] for d in block["datasets"]] == [s.name for s in sweeps]
    for d in block["datasets"]:
        assert d["converged"] is True and d["verdict"] == "converged"
        names = {r["quantity"] for r in d["table"]}
        assert {"Whole curve, max |Δi| / max |i|", "ΔE_p (V)", "i_p reverse (A)"} <= names
    assert block["converged"] is True and block["seconds"] > 0
    assert "scope" not in block  # a solution model: refined whole
    man = _strict(provenance.manifest(Chemistry(), PLANAR, WAVE, kind="fit",
                                      numerics=Numerics(), check=out.convergence))  # fmt: skip
    assert man["numerics"]["convergence"]["datasets"][2]["dataset"] == "0.2 V/s"


@pytest.mark.slow
def test_a_global_k0_fit_checks_each_dataset_at_the_best_fit():
    """A real optimisation (k0 from a decade off, 3 scan rates, workers=2): the check runs
    at the fitted values, one per dataset, all converged at Normal."""
    truth = Chemistry(kinetics="butler_volmer", k0_cm_s=2e-3)
    sweeps = _series(truth, [0.02, 0.1, 0.5], noise=0.002)
    out = fit.fit_sweeps(sweeps, replace(truth, k0_cm_s=2e-2), PLANAR, ["k0_cm_s"],
                         workers=2, resolution_check=True)  # fmt: skip
    assert out.success and out.values["k0_cm_s"] == pytest.approx(2e-3, rel=0.03)
    assert len(out.convergence["datasets"]) == 3 and out.convergence["converged"] is True


@pytest.mark.resolution_check
def test_the_check_is_on_by_default_in_the_library_and_the_opt_out_says_so():
    """fit_sweeps checks by default, scripts included; turned off
    (resolution_check=False) it makes no extra runs and the block says it was off rather
    than leaving it out."""
    sweeps = _series(Chemistry(), [0.1])
    on = fit.fit_sweeps(sweeps, Chemistry(), PLANAR, ["Cdl_uF"], workers=1)
    assert on.convergence["checked"] is True and len(on.convergence["datasets"]) == 1
    out = fit.fit_sweeps(sweeps, Chemistry(), PLANAR, ["Cdl_uF"], workers=1,
                         resolution_check=False)  # fmt: skip
    assert out.convergence == {"checked": False, "reason": convergence.TURNED_OFF,
                               "turned_off": True}  # fmt: skip
    man = _strict(provenance.manifest(Chemistry(), PLANAR, WAVE, kind="fit",
                                      check=out.convergence))  # fmt: skip
    assert man["numerics"]["convergence"]["turned_off"] is True


def test_the_suite_turns_the_default_off_unless_marked():
    """tests/conftest.py: an unmarked test's fits make no refined runs (suite cost)."""
    assert fit.RESOLUTION_CHECK is False


def test_a_coarse_fit_is_flagged_not_converged():
    """The fit's check flags what the Simulate check flags: the wide window fitted (C_dl
    only) on the coarse run (COARSE; at Fast until the stale Jacobian was fixed) is not
    converged, and the table says which quantities moved."""
    sim = engine.run(WIDE_CHEM, EL, WIDE_WAVE)
    sweep = fit.Sweep("wide", sim.potential, sim.current, WIDE_WAVE, sim.time)
    out = fit.fit_sweeps([sweep], WIDE_CHEM, EL, ["Cdl_uF"], workers=1,
                         numerics=COARSE, resolution_check=True)  # fmt: skip
    block = out.convergence
    assert block["checked"] is True and block["converged"] is False
    assert block["verdict"] == "not converged"
    moved = {r["quantity"] for r in block["datasets"][0]["table"] if r["converged"] is False}
    assert "i_p reverse (A)" in moved


def test_a_surface_fit_is_not_checked_and_says_why():
    """A surface model takes no Numerics: no refined run, the reason recorded."""
    from echemlab import surface

    layer = SurfaceModel(couples=(SurfaceCouple(),))
    sim = surface.simulate(layer, engine.electrode_area_m2(PLANAR), WAVE)
    sweep = fit.Sweep("layer", sim.potential, sim.current, WAVE, sim.time)
    out = fit.fit_sweeps([sweep], layer, PLANAR, ["Cdl_uF"], workers=1, resolution_check=True)
    assert out.convergence["checked"] is False
    assert out.convergence["reason"].startswith("not checked: surface.simulate")


def test_the_check_never_loses_a_fit():
    """A refined run that fails, and numerics already at both limits, give a block that
    says why; the check itself does not raise."""
    p = fit._prepare(_series(Chemistry(), [0.1])[0])
    spec = fit.from_chemistry(Chemistry())

    def broken(_):
        raise RuntimeError("solver gave up")

    block = fit._resolution_check(True, spec, [p], Numerics(), [p.cur], broken)
    assert block["checked"] is False and "solver gave up" in block["reason"]
    finest = Numerics(rtol=RTOL_FLOOR, mesh_refine=8)
    block = fit._resolution_check(True, spec, [p], finest, [p.cur], broken)
    assert block["checked"] is False and "finest" in block["reason"]


@pytest.mark.slow
def test_a_fit_behind_ru_checks_its_coupled_runs():
    """Behind R_u (the coupled path, C_dl an optimiser variable) the refined runs carry the
    fitted C_dl through R_u; one block per dataset all the same."""
    truth = Chemistry(Ru_ohm=50.0)
    wave = WAVE
    sim = engine.run(truth, PLANAR, wave, Cdl_F=5e-6)
    sweep = fit.Sweep("ru", sim.potential, sim.current, wave, sim.time)
    out = fit.fit_sweeps([sweep], truth, PLANAR, ["Cdl_uF"], workers=1, resolution_check=True)
    assert out.convergence["checked"] is True
    assert [d["dataset"] for d in out.convergence["datasets"]] == ["ru"]
    assert out.convergence["converged"] is True


# ------------------------------------------------------------------ fit_folder.py


@pytest.mark.parametrize("check", [True, False])
def test_batch_records_the_check_or_that_it_was_off(tmp_path, check):
    """fit_folder.py: on by default, results.csv's `resolution_check` column and each
    manifest's block; --no-resolution-check (check=False) is recorded as off, in run.json
    too."""
    data = tmp_path / "data"
    data.mkdir()
    shutil.copy(SERIES / "ferro_200mVs.txt", data / "ferro_200mVs.txt")
    cfg = FitConfig(
        chemistry=Chemistry(
            kinetics="butler_volmer", k0_cm_s=3e-3, E0=0.22, D_ox_cm2_s=6.5e-6, D_red_cm2_s=6.5e-6
        ),  # fmt: skip
        electrode=Electrode(area_mm2=7.07),
        waveform=Waveform(technique="CV"),
        fit=["Cdl_uF"],
        read=ReadSpec(potential=0, current=1, current_unit=None, pattern="*.txt"),
    )
    out, table = batch.run(data, to_yaml(cfg), tmp_path / "out", workers=1, check=check)
    assert (table["status"] == "ok").all()
    man = json.loads((out / "manifests" / "ferro_200mVs.json").read_text(encoding="utf-8"))
    block = man["numerics"]["convergence"]
    run_json = json.loads((out / "run.json").read_text(encoding="utf-8"))
    if check:
        assert table["resolution_check"].tolist() == ["converged"]
        assert block["checked"] is True and block["datasets"][0]["dataset"] == "ferro_200mVs.txt"
        assert run_json["numerics"]["convergence"]["reason"] == batch.BATCH_CHECKED
    else:
        assert table["resolution_check"].tolist() == ["off"]
        assert block == {"checked": False, "reason": convergence.TURNED_OFF, "turned_off": True}
        assert run_json["numerics"]["convergence"]["turned_off"] is True


def test_fit_folder_has_the_opt_out_flag(monkeypatch, tmp_path):
    """--no-resolution-check reaches batch.run as check=False."""
    seen = {}

    def fake_run(data_dir, cfg_text, out_dir, workers, check=True, include=()):
        seen["check"] = check
        import pandas as pd

        return tmp_path, pd.DataFrame({"status": ["ok"]})

    monkeypatch.setattr(batch, "run", fake_run)
    cfg = tmp_path / "fit.yaml"
    cfg.write_text(to_yaml(FitConfig(chemistry=Chemistry(), electrode=Electrode(),
                                     waveform=Waveform(), fit=["Cdl_uF"],
                                     read=ReadSpec())), encoding="utf-8")  # fmt: skip
    batch.main(["--data-dir", str(tmp_path), "--config", str(cfg), "--no-resolution-check"])
    assert seen["check"] is False
    batch.main(["--data-dir", str(tmp_path), "--config", str(cfg)])
    assert seen["check"] is True


def test_a_check_binds_to_its_inputs_and_model_kind():
    """A simulation's check given with other inputs is discarded and
    said; a checked block given with a surface model (which the check cannot cover) is
    replaced by the not-covered reason."""
    fast = NUMERICS_PRESETS["Fast"]
    table = convergence.pd.DataFrame([convergence._row("E_p forward (V)", 0.1, 0.1, True)])
    key = convergence.fingerprint(WIDE_CHEM, EL, WIDE_WAVE, fast)
    block = convergence.record(table, fast, inputs=key)
    same = provenance.manifest(WIDE_CHEM, EL, WIDE_WAVE, kind="simulation", numerics=fast,
                               check=block)  # fmt: skip
    assert same["numerics"]["convergence"]["checked"] is True
    other = provenance.manifest(WIDE_CHEM, EL, replace(WIDE_WAVE, scan_rate_V_s=0.5),
                                kind="simulation", numerics=fast, check=block)  # fmt: skip
    assert other["numerics"]["convergence"] == {"checked": False,
                                                "reason": convergence.OTHER_INPUTS}  # fmt: skip
    layer = SurfaceModel(couples=(SurfaceCouple(),))
    man = provenance.manifest(layer, EL, WIDE_WAVE, kind="simulation",
                              check=convergence.record(table, fast))  # fmt: skip
    got = man["numerics"]["convergence"]
    assert got["checked"] is False and got["reason"].startswith("not checked: surface")


@pytest.mark.parametrize("check", [True, False])
def test_a_cottrell_batch_fit_says_off_when_off(tmp_path, check):
    """A CA (Cottrell) file in fit_folder.py says `off` when the check
    was turned off, as run.json does; on, it says why a closed form is not checked."""
    t = np.linspace(0.01, 2.0, 400)
    i = 1.018e-5 / np.sqrt(t)
    path = tmp_path / "step.csv"
    rows = "".join(f"{a:.5f}, {b:.6e}\n" for a, b in zip(t, i))
    path.write_text("Time (s), Current (A)\n" + rows)
    cfg = FitConfig(chemistry=Chemistry(), electrode=PLANAR, waveform=Waveform(technique="CA"),
                    fit=["D_cm2_s"], read=ReadSpec(potential=None, current=1, time=0,
                                                   current_unit=None, pattern="*.csv"))  # fmt: skip
    res = batch.fit_one(str(path), cfg, check=check)
    assert res["row"]["status"] == "ok", res["row"]
    block = res["manifest"]["numerics"]["convergence"]
    if check:
        assert res["row"]["resolution_check"] == "not checked" and "closed-form" in block["reason"]
    else:
        assert res["row"]["resolution_check"] == "off" and block["turned_off"] is True


def test_whole_curve_includes_t0():
    """The whole-curve row compares every output time, t = 0 included (it was once left out,
    while i(0) of a non-rest Nernst-row start was low by O(first
    mesh step); test_polcyn_shain_ee_i0_converges is the regression of i(0) itself). A
    difference at t = 0 alone fails, as one later does."""
    from types import SimpleNamespace

    from echemlab import convergence

    t = np.linspace(0.0, 1.0, 101)
    i = np.sin(3 * t) + 1.0
    wave = SimpleNamespace(technique="CA", is_pulse=False)
    run = SimpleNamespace(time=t, potential=t, current=i)
    for k in (0, 50):
        moved = i.copy()
        moved[k] *= 1.01  # 1 % at one time
        row = convergence.compare(run, SimpleNamespace(time=t, potential=t, current=moved),
                                  wave, "nicholson").iloc[0]  # fmt: skip
        assert not row["converged"], k


@pytest.mark.slow  # two runs of the case, ~2-6 s depending on load
def test_polcyn_shain_ee_i0_converges():
    """Regression of i(0): the Polcyn-Shain EE case starts 130 mV from E0_1 with
    no B in the bulk, a step from the bulk. Before the t = 0 projection's charge was counted
    its i(0) read 3.8 % low on Normal and moved 1.9e-2 to the refined run (first order in
    the mesh); now 1.3e-6, and the whole-curve row, t = 0 included, equals its value after
    t = 0 (0.0015 %; 0.22 % before)."""
    from pathlib import Path

    from echemlab import config, convergence, engine
    from echemlab.params import NUMERICS_PRESETS

    case = Path(__file__).resolve().parents[1] / "examples/literature/polcyn_shain1966_ee"
    cfg = config.from_yaml((case / "case.yaml").read_text(encoding="utf-8"))
    chem, el, wave = cfg.chemistry, cfg.electrode, cfg.waveform
    normal = NUMERICS_PRESETS["Normal"]
    runs = [engine.run(chem, el, wave, numerics=n) for n in (normal, normal.refined())]
    i0 = [float(r.current[0]) for r in runs]
    assert runs[0].time[0] == 0.0 and runs[0].metadata["algebraic"]["start_charge_C"] < 0.0
    assert i0[0] == pytest.approx(i0[1], rel=1e-5)
    table = convergence.compare(runs[0], runs[1], wave, "nicholson")
    assert table.iloc[0]["change"] < 0.01  # %, t = 0 included


@pytest.mark.slow  # two runs of the case, ~2-6 s depending on load
def test_polcyn_shain_ee_case_converges_at_normal():
    """The Polcyn-Shain EE case starts 130 mV from E0_1 with no B in the bulk: its whole
    curve failed (0.22 % on Normal, 0.11 % on Strict) only at t = 0, while the t = 0
    projection's charge went uncounted and left i(0) low by O(first mesh step); counted,
    the whole curve, t = 0 included, moves 1.5e-5."""
    from pathlib import Path

    from echemlab import config, convergence, engine
    from echemlab.params import NUMERICS_PRESETS

    case = Path(__file__).resolve().parents[1] / "examples/literature/polcyn_shain1966_ee"
    cfg = config.from_yaml((case / "case.yaml").read_text(encoding="utf-8"))
    chem, el, wave = cfg.chemistry, cfg.electrode, cfg.waveform
    table = convergence.check(lambda n: engine.run(chem, el, wave, numerics=n),
                              NUMERICS_PRESETS["Normal"], wave, "nicholson")  # fmt: skip
    assert convergence.converged(table), table.to_string()
    assert table.iloc[0]["change"] < 0.01  # %, well under the 0.1 % tolerance
