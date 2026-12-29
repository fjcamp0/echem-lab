"""The public facade echemlab.api: types, refusals, manifests, and parity per path.

Parity: api.fit against fit.fit_sweeps (the function the app's Fit data tab calls) on a
scan-rate series and a pH series, and against fit_folder.py's per-file fit (batch.fit_one).
The facade calls the very same library function with the very same inputs, on one worker
process, so the numbers must be identical: the tests compare them exactly (==), not
within a tolerance. A tolerance would hide a facade that changed an input (a unit, the
order of the fitted names, a dropped option) by a little.
"""

from __future__ import annotations

import json
import math
import re
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from _drafts import blank

from echemlab import api, batch, config, engine, fit, io, model_file, provenance, series, surface
from echemlab.mechanism import TEMPLATES
from echemlab.params import Chemistry, Electrode, Numerics, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

ROOT = Path(__file__).resolve().parents[1]
EXAMPLES = ROOT / "examples"
FRUMKIN = EXAMPLES / "synthetic_frumkin_phase_series"
FERRO = EXAMPLES / "synthetic_scan_rate_series"

GAMMA = 1e-10  # mol cm⁻², about a monolayer
ELECTRODE = Electrode(area_mm2=1.0)
LAYER = SurfaceModel(couples=(SurfaceCouple(E0=0.05),), Gamma_mol_cm2=GAMMA)
CHEM = Chemistry(kinetics="butler_volmer", k0_cm_s=1e-2, E0=0.2)
CV = Waveform("CV", E_start=0.5, E_vertex=-0.1, scan_rate_V_s=0.1)


def _layer_series(model=LAYER, rates=(0.02, 0.1, 0.5), cdl_uF=(5.0, 6.0, 7.0)):
    """A synthetic scan-rate series of a surface layer, with a C_dl per file, as Datasets."""
    out = []
    for v, c in zip(rates, cdl_uF):
        wave = Waveform("CV", E_start=-0.4, E_vertex=0.5, scan_rate_V_s=v)
        sim = surface.simulate(model, ELECTRODE.area_m2, wave, points_per_volt=400,
                               Cdl_F=c * 1e-6)  # fmt: skip
        out.append(api.Dataset(f"v{v:g}", sim.potential, sim.current, wave, sim.time))
    return out


def _sweeps(datasets):
    """The fit.Sweep each Dataset is, built by hand as the app builds them."""
    return [fit.Sweep(d.name, d.potential_V, d.current, d.waveform, d.time_s, pH=d.pH)
            for d in datasets]  # fmt: skip


def _same_outcome(res: api.FitResult, out: fit.FitOutcome) -> None:
    """Every number of the facade's result is the library's own, exactly."""
    assert res.values == out.values and res.errors.keys() == out.errors.keys()
    for k, v in out.errors.items():
        assert res.errors[k] == v or (math.isnan(v) and math.isnan(res.errors[k]))
    assert (res.r2, res.rmse_A, res.n_points, res.n_evaluations) == (
        out.r2, out.rmse_A, out.n_points, out.n_evaluations)  # fmt: skip
    for d, sf in zip(res.datasets, out.sweeps, strict=True):
        assert d.name == sf.name and d.capacitance == sf.cdl_uF and d.r2 == sf.r2
        np.testing.assert_array_equal(d.fitted_A, sf.simulated_A)


# ------------------------------------------------------------------------ load_model
def test_load_model_takes_text_or_path_exactly_once(tmp_path):
    """text and path are separate: both or neither is refused; each gives the same model."""
    text = (FRUMKIN / "fit.yaml").read_text(encoding="utf-8")
    for kw in ({}, {"text": text, "path": FRUMKIN / "fit.yaml"}):
        with pytest.raises(api.InputError, match="exactly one"):
            api.load_model(**kw)
    a, b = api.load_model(text=text), api.load_model(path=FRUMKIN / "fit.yaml")
    assert a.kind == b.kind == "surface" and a.model == b.model
    assert a.source_sha256 == b.source_sha256 and len(a.source_sha256) == 64


def test_load_model_refuses_a_network_file_object_and_unreadable_text():
    """A parsed NetworkFile is not a model; bad YAML and a template are ModelErrors, which
    are ValueErrors (callers that caught the readers' ValueError still work)."""
    text = (FRUMKIN / "fit.yaml").read_text(encoding="utf-8")
    nf = model_file.read_network(text)
    with pytest.raises(api.InputError, match="NetworkFile"):
        api.load_model(text=nf)
    with pytest.raises(api.InputError, match="NetworkFile"):
        api.simulate(nf, CV, ELECTRODE)
    with pytest.raises(ValueError, match="not a readable YAML file"):
        api.load_model(text="a: [1, 2")
    with pytest.raises(api.ModelError, match="top level"):
        api.load_model(text="- 1\n- 2\n")
    # a draft (the shipped templates carry values): its constants still to fill in
    draft = config.legacy_mechanism_to_yaml(blank(TEMPLATES["EE"]()))
    with pytest.raises(api.ModelError, match="fill in"):
        api.load_model(text=draft)
    with pytest.raises(api.ModelError, match="holds no model"):
        api.load_model(text="schema: 2\n")


def test_load_model_reads_every_kind_from_files():
    """A network file of each kind loads as its model; a network file read back from the
    library's own writer gives the same model."""
    folders = ("synthetic_frumkin_phase_series", "synthetic_frumkin_uptake_series")
    kinds = [api.load_model(path=EXAMPLES / f / "fit.yaml").kind for f in folders]
    assert kinds == ["surface", "mixed"]
    text = model_file.network_to_yaml(model_file.translate(CHEM))
    m = api.load_model(text=text)
    assert m.kind == "simple" and m.model == CHEM
    assert "E0" in m.fit_keys() and api.CAPACITANCE in m.fit_keys()


# ------------------------------------------------------------------------ simulate
def test_simulate_is_the_library_run_with_a_manifest():
    """Solution: engine.run's curve, exactly; surface: surface.simulate's. Each result has
    its manifest, the resolution check said as not run (it was not asked)."""
    res = api.simulate(CHEM, CV, ELECTRODE, Cdl_uF=5.0)
    ref = engine.run(CHEM, ELECTRODE, CV, Cdl_F=5.0 * 1e-6)  # µF → F as the API converts
    np.testing.assert_array_equal(res.current_A, ref.current)
    np.testing.assert_array_equal(res.time_s, ref.time)
    assert res.manifest["kind"] == "simulation"
    assert res.manifest["numerics"]["convergence"]["checked"] is False
    # the app's Simulate record and field names
    cap = res.manifest["capacitance"]
    assert cap["kind"] == "cdl" and cap["C_dl_uF"] == pytest.approx(5.0)
    assert cap == provenance.capacitance_record("cdl", 5.0e-6, 1.0, "library")
    wave = Waveform("CV", E_start=-0.4, E_vertex=0.5, scan_rate_V_s=0.1)
    res = api.simulate(LAYER, wave, ELECTRODE)
    ref = surface.simulate(LAYER, ELECTRODE.area_m2, wave)
    np.testing.assert_array_equal(res.current_A, ref.current)
    assert "model" in res.manifest and "surfacemodel" in res.manifest["parameters"]


def test_simulate_passes_numerics_through_unchanged(monkeypatch):
    """The Numerics object given reaches engine.run as it is (fields may be added to it)."""
    seen = {}

    def spy(model, electrode, wave, **kw):
        seen["numerics"] = kw["numerics"]
        return real(model, electrode, wave, **kw)

    real = engine.run
    monkeypatch.setattr(engine, "run", spy)
    num = Numerics(rtol=1e-6)
    api.simulate(CHEM, CV, ELECTRODE, numerics=num)
    assert seen["numerics"] is num
    api.simulate(CHEM, CV, ELECTRODE)
    assert seen["numerics"] == Numerics()


def test_surface_models_take_no_numerics():
    """A surface model integrates at fixed tolerances: None or the default is
    accepted, anything else refused by name, in simulate, run_series and fit alike."""
    wave = Waveform("CV", E_start=-0.4, E_vertex=0.5, scan_rate_V_s=0.1)
    api.simulate(LAYER, wave, ELECTRODE, numerics=Numerics())
    with pytest.raises(api.InputError, match="fixed internal tolerances"):
        api.simulate(LAYER, wave, ELECTRODE, numerics=Numerics(rtol=1e-6))
    with pytest.raises(api.InputError, match="fixed internal tolerances"):
        api.run_series(LAYER, wave, ELECTRODE, series.SCAN_RATE, [0.1],
                       numerics=Numerics(mesh_refine=2))  # fmt: skip
    with pytest.raises(api.InputError, match="fixed internal tolerances"):
        api.fit(LAYER, _layer_series(), api.FitSpec(("S.Gamma",)), ELECTRODE,
                numerics=Numerics(rtol=1e-6))  # fmt: skip


def test_simulate_refusals_are_input_errors():
    """Arguments the library would refuse, refused up front with the API's types."""
    with pytest.raises(api.InputError, match="pH reaches"):
        api.simulate(CHEM, CV, ELECTRODE, pH=7.0)
    with pytest.raises(api.InputError, match="not both"):
        api.simulate(CHEM, CV, ELECTRODE, Cdl_uF=1.0, cpe=api.ConstantPhase(1.0, 0.9))
    with pytest.raises(api.InputError, match="Electrode"):
        api.simulate(CHEM, CV, "planar")
    with pytest.raises(api.InputError, match="area must be positive"):
        api.simulate(CHEM, CV, Electrode(area_mm2=-1.0))
    with pytest.raises(api.InputError):  # the library's own refusal, as an InputError
        api.simulate(CHEM, replace(CV, scan_rate_V_s=-1.0), ELECTRODE)
    with pytest.raises(api.ModelError):
        api.simulate(replace(CHEM, D_ox_cm2_s=-1.0), CV, ELECTRODE)


def test_simulate_resolution_check_is_recorded_for_these_inputs():
    """resolution_check=True: the block is the app's (convergence.record with the inputs'
    fingerprint), so provenance keeps it; a surface model says why there is none."""
    res = api.simulate(CHEM, replace(CV, scan_rate_V_s=1.0), ELECTRODE, resolution_check=True)
    block = res.manifest["numerics"]["convergence"]
    assert block["checked"] is True and block["verdict"] in ("converged", "not converged")
    assert len(block["inputs_sha256"]) == 64
    wave = Waveform("CV", E_start=-0.4, E_vertex=0.5, scan_rate_V_s=0.1)
    block = api.simulate(LAYER, wave, ELECTRODE, resolution_check=True).manifest["numerics"]
    assert block["convergence"]["checked"] is False
    assert "fixed tolerances" in block["convergence"]["reason"]


def test_simulate_takes_a_square_schemes_ph():
    """pH reaches a surface square scheme (its at_pH), as a pH series' fit does."""
    sq = surface.SurfaceSquare(pH=7.0, pKa_ox=4.0, pKa_red=9.0)
    model = replace(LAYER, couples=(SurfaceCouple(E0=-0.1),), square=sq)
    wave = Waveform("CV", E_start=-0.6, E_vertex=0.6, scan_rate_V_s=0.1)
    res = api.simulate(model, wave, ELECTRODE, pH=3.0)
    ref = surface.simulate(model.at_pH(3.0), ELECTRODE.area_m2, wave)
    np.testing.assert_array_equal(res.current_A, ref.current)
    assert res.manifest["parameters"]["surfacemodel"]["square"]["pH"] == 3.0


# ------------------------------------------------------------------------ run_series
def test_run_series_is_series_run_without_a_callback():
    """The same table as series.run with engine.run; a value that fails is a row with its
    reason, listed in `failed`, and the series goes on; one manifest for the series."""
    res = api.run_series(CHEM, CV, ELECTRODE, "P.D_ox_cm2_s", [1e-5, -1.0, 2e-5])
    ref = series.run(CHEM, ELECTRODE, CV, "P.D_ox_cm2_s", [1e-5, -1.0, 2e-5],
                     lambda m, e, w: engine.run(m, e, w, numerics=Numerics()))  # fmt: skip
    assert res.table.equals(ref.table)
    assert res.failed == (-1.0,) and res.values == (1e-5, -1.0, 2e-5)
    assert res.manifest["kind"] == "series"
    assert res.manifest["series"]["failed"] == [-1.0]
    assert sorted(res.curves) == [1e-5, 2e-5]


def test_run_series_refuses_a_mixed_model_and_a_bad_key():
    """A mixed model is not varied by series.py; an unknown key is the library's refusal."""
    mixed_model = api.load_model(path=EXAMPLES / "synthetic_frumkin_uptake_series" / "fit.yaml")
    with pytest.raises(api.InputError, match="mixed model"):
        api.run_series(mixed_model, CV, ELECTRODE, series.SCAN_RATE, [0.1])
    with pytest.raises(api.InputError, match="cannot be varied"):
        api.run_series(CHEM, CV, ELECTRODE, "nonsense", [0.1])


# ------------------------------------------------------------------------ fit
def test_fit_spec_says_what_is_shared_and_what_is_per_dataset():
    """Only the capacitance may differ between datasets; a name is given once."""
    with pytest.raises(api.InputError, match="per dataset"):
        api.FitSpec(("S.Gamma", "Cdl_uF")).names()
    with pytest.raises(api.InputError, match="only 'Cdl_uF'"):
        api.FitSpec(("S.Gamma",), per_dataset=("ET1.E0",)).names()
    with pytest.raises(api.InputError, match="twice"):
        api.FitSpec(("S.Gamma", "S.Gamma")).names()
    with pytest.raises(api.InputError, match="not one string"):
        api.FitSpec("S.Gamma").names()
    assert api.FitSpec(("ET1.E0", "S.Gamma"), ("Cdl_uF",)).names() == [
        "ET1.E0", "S.Gamma", "Cdl_uF"]  # fmt: skip


def test_fit_refuses_malformed_datasets():
    """Datasets are Dataset objects with distinct names and a known current unit."""
    data = _layer_series()
    spec = api.FitSpec(("S.Gamma",))
    with pytest.raises(api.InputError, match="no datasets"):
        api.fit(LAYER, [], spec, ELECTRODE)
    with pytest.raises(api.InputError, match="Dataset objects"):
        api.fit(LAYER, [(1, 2)], spec, ELECTRODE)
    with pytest.raises(api.InputError, match="distinct"):
        api.fit(LAYER, [data[0], data[0]], spec, ELECTRODE)
    with pytest.raises(api.InputError, match="current_unit"):
        api.fit(LAYER, [replace(data[0], current_unit="amps")], spec, ELECTRODE)
    with pytest.raises(api.InputError, match="FitSpec"):
        api.fit(LAYER, data, ["S.Gamma"], ELECTRODE)


def test_fit_scan_rate_series_matches_fit_sweeps_exactly():
    """Global fit of a layer's scan-rate series (Γ and E⁰′ shared, C_dl per file): the API's
    numbers are fit_sweeps' numbers, and its manifest records every dataset."""
    data = _layer_series()
    start = replace(LAYER, Gamma_mol_cm2=0.7 * GAMMA, couples=(SurfaceCouple(E0=0.0),))
    spec = api.FitSpec(("S.Gamma", "ET1.E0"), ("Cdl_uF",), workers=1)
    res = api.fit(start, data, spec, ELECTRODE)
    out = fit.fit_sweeps(_sweeps(data), start, ELECTRODE, ["S.Gamma", "ET1.E0", "Cdl_uF"],
                         workers=1)  # fmt: skip
    _same_outcome(res, out)
    assert res.values["S.Gamma"] == pytest.approx(GAMMA, rel=1e-3)
    assert [d.capacitance for d in res.datasets] == pytest.approx([5.0, 6.0, 7.0], rel=1e-3)
    man = res.manifest
    assert man["kind"] == "fit" and [d["file"] for d in man["data"]] == ["v0.02", "v0.1", "v0.5"]
    assert all(len(d["sha256"]) == 64 and d["hashed"] == "float64 arrays" for d in man["data"])
    assert man["fit"]["parameters"] == ["S.Gamma", "ET1.E0", "Cdl_uF"]
    assert man["numerics"]["convergence"]["checked"] is False  # surface: not covered
    json.dumps(man)  # JSON-ready


def test_fit_ph_series_matches_fit_sweeps_exactly():
    """Global fit of a square scheme's pH series (each Dataset its pH; pKa_ox and pKa_red
    shared): identical to fit_sweeps, and the true pKa come back."""
    sq = surface.SurfaceSquare(pH=7.0, pKa_ox=4.0, pKa_red=9.0)
    truth = replace(LAYER, couples=(SurfaceCouple(E0=-0.1),), square=sq)
    wave = Waveform("CV", E_start=-0.6, E_vertex=0.6, scan_rate_V_s=0.1)
    data = []
    for pH in (2.0, 6.5, 11.0):
        sim = surface.simulate(truth.at_pH(pH), ELECTRODE.area_m2, wave, points_per_volt=400)
        data.append(api.Dataset(f"pH{pH:g}", sim.potential, sim.current, wave, sim.time, pH=pH))
    start = truth.with_value("SQ.pKa_ox", 5.0).with_value("SQ.pKa_red", 8.0)
    res = api.fit(start, data, api.FitSpec(("SQ.pKa_ox", "SQ.pKa_red"), workers=1), ELECTRODE)
    out = fit.fit_sweeps(_sweeps(data), start, ELECTRODE, ["SQ.pKa_ox", "SQ.pKa_red"],
                         workers=1)  # fmt: skip
    _same_outcome(res, out)
    assert res.values["SQ.pKa_ox"] == pytest.approx(4.0, abs=1e-3)
    assert res.values["SQ.pKa_red"] == pytest.approx(9.0, abs=1e-3)
    assert [d["pH"] for d in res.manifest["data"]] == [2.0, 6.5, 11.0]


def test_dataset_units_and_source_bytes():
    """A current in µA is the same fit as in A; source_bytes, when given, is what is hashed."""
    data = _layer_series()
    micro = [replace(d, current=np.asarray(d.current) * 1e6, current_unit="µA",
                     source_bytes=b"file " + d.name.encode()) for d in data]  # fmt: skip
    spec = api.FitSpec(("S.Gamma",), ("Cdl_uF",), workers=1)
    a, b = api.fit(LAYER, data, spec, ELECTRODE), api.fit(LAYER, micro, spec, ELECTRODE)
    assert b.values["S.Gamma"] == pytest.approx(a.values["S.Gamma"], rel=1e-9)
    rec = b.manifest["data"][0]
    assert rec["hashed"] == "file bytes" and rec["current_unit"] == "µA"
    assert rec["sha256"] == provenance.sha256(b"file v0.02")


def test_fit_stopped_by_its_time_limit_is_its_own_error():
    """FitStoppedError (a RuntimeError) carries the best values so far."""
    spec = api.FitSpec(("S.Gamma", "ET1.E0"), ("Cdl_uF",), workers=1, time_limit_s=1e-9)
    with pytest.raises(api.FitStoppedError) as err:
        api.fit(LAYER, _layer_series(), spec, ELECTRODE)
    assert isinstance(err.value, RuntimeError) and isinstance(err.value.best_values, dict)


def test_ca_dataset_is_a_cottrell_fit():
    """A CA dataset: the closed-form Cottrell fit, fit_cottrell_transient's numbers; the
    check block says closed form; other model kinds are refused."""
    t = np.linspace(0.01, 2.0, 200)
    i = 96485.33212 * 7.07e-6 * np.sqrt(7e-10 / (np.pi * t)) + 2e-7
    wave = Waveform("CA", E_step=-0.3)
    el = Electrode(area_mm2=7.07)
    res = api.fit(CHEM, [api.Dataset("step", None, i, wave, t)], api.FitSpec(()), el)
    out = fit.fit_cottrell_transient(t, i, CHEM, el)
    assert res.values == out.values and res.values["D_cm2_s"] == pytest.approx(7e-6, rel=1e-6)
    assert "closed-form" in res.convergence["reason"]
    with pytest.raises(api.InputError, match="Cottrell fit of a simple model"):
        api.fit(LAYER, [api.Dataset("step", None, i, wave, t)], api.FitSpec(()), el)


# ------------------------------------------------------------------------ CLI parity
def _read_like_the_cli(path: Path, cfg):
    """A text file read as fit_folder.py reads it: arrays in SI, the waveform from the data."""
    raw, E, i, t, how, _ = batch._read(path, cfg)
    rate, _ = io.detect_scan_rate(raw, path.name, t, E)
    e_start, e_vertex, e_vertex2 = io.sweep_vertices(E)
    wave = replace(cfg.waveform, E_start=e_start, E_vertex=e_vertex, E_vertex2=e_vertex2,
                   scan_rate_V_s=rate or cfg.waveform.scan_rate_V_s)  # fmt: skip
    return api.Dataset(path.name, E, i, wave, t, source_bytes=raw, columns=how)


@pytest.mark.slow
def test_api_matches_the_cli_per_file():
    """fit_folder.py's per-file fit (batch.fit_one, through api.fit), api.fit,
    and a direct fit.fit_sweeps call built as fit_folder.py built it before the facade (an
    independent reference), on the same file read the same way: the
    same values, exactly. One file of the Frumkin example (each fit costs about a minute)."""
    cfg = config.from_yaml((FRUMKIN / "fit.yaml").read_text(encoding="utf-8"))
    names = list(cfg.fit)
    spec = api.FitSpec(tuple(n for n in names if n != "Cdl_uF"),
                       ("Cdl_uF",) if "Cdl_uF" in names else (),
                       capacitance=cfg.capacitance, limits=cfg.bounds,
                       max_evaluations=cfg.max_iterations, workers=1)  # fmt: skip
    for path in [FRUMKIN / "frumkin_200mVs.txt"]:
        row = batch.fit_one(str(path), cfg)["row"]
        assert row["status"] == "ok", row
        res = api.fit(cfg.chemistry, [_read_like_the_cli(path, cfg)], spec, cfg.electrode)
        ds = _read_like_the_cli(path, cfg)
        legacy = fit.fit_sweeps([fit.Sweep(path.name, ds.potential_V, ds.current, ds.waveform,
                                           ds.time_s)], cfg.chemistry, cfg.electrode, cfg.fit,
                                max_evaluations=cfg.max_iterations, workers=1,
                                limits=cfg.bounds, numerics=cfg.numerics,
                                capacitance=cfg.capacitance, resistance=cfg.resistance)  # fmt: skip
        assert legacy.values == res.values and legacy.r2 == res.r2
        for k, v in res.values.items():
            assert row[k] == v, (path.name, k)
        assert row["r2"] == res.r2


@pytest.mark.slow
def test_solution_scan_rate_series_matches_fit_sweeps(tmp_path):
    """The README's walk-through, a solution model's global fit (k⁰, D, E⁰ shared, C_dl per
    file) on three files of the synthetic series: the API's numbers are fit_sweeps'."""
    cfg = config.FitConfig(chemistry=CHEM, electrode=Electrode(area_mm2=7.07),
                           waveform=Waveform(technique="CV"), fit=[])  # fmt: skip
    data = [_read_like_the_cli(FERRO / f"ferro_{v}mVs.txt", cfg) for v in (20, 100, 500)]
    spec = api.FitSpec(("k0_cm_s", "D_cm2_s", "E0"), ("Cdl_uF",), max_evaluations=30,
                       workers=1, resolution_check=False)  # fmt: skip
    res = api.fit(CHEM, data, spec, cfg.electrode)
    out = fit.fit_sweeps(_sweeps(data), CHEM, cfg.electrode, spec.names(), max_evaluations=30,
                         workers=1, resolution_check=False)  # fmt: skip
    _same_outcome(res, out)
    assert res.values["k0_cm_s"] == pytest.approx(3e-3, rel=0.05)


# ------------------------------------------------------------------------ manifests, errors
def test_write_manifest_never_overwrites_by_default(tmp_path):
    """The manifest as JSON; an existing file is kept unless overwrite=True."""
    res = api.simulate(CHEM, CV, ELECTRODE)
    path = api.write_manifest(res, tmp_path / "m.json")
    assert json.loads(path.read_text(encoding="utf-8"))["kind"] == "simulation"
    with pytest.raises(FileExistsError):
        api.write_manifest(res, path)
    api.write_manifest({"kind": "x"}, path, overwrite=True)
    # a dict is published as a result's manifest is: marked, nothing else added
    written = json.loads(path.read_text(encoding="utf-8"))
    assert written["kind"] == "x" and written["untrusted_text"]["fields"] == []
    with pytest.raises(api.InputError):
        api.write_manifest(object(), tmp_path / "n.json")


def test_exceptions_keep_callers_working():
    """ModelError, InputError and LimitError are ValueErrors; SimulationError and
    FitStoppedError RuntimeErrors; all are EchemLabError. LimitError names its limit."""
    for cls in (api.ModelError, api.InputError, api.LimitError):
        assert issubclass(cls, ValueError) and issubclass(cls, api.EchemLabError)
    for cls in (api.SimulationError, api.FitStoppedError):
        assert issubclass(cls, RuntimeError) and issubclass(cls, api.EchemLabError)
    err = api.LimitError("max_species", 500, 200, "species in the model")
    assert (err.limit, err.value, err.maximum) == ("max_species", 500, 200)
    assert str(err).startswith("max_species: 500 exceeds the budget of 200 (species in the model)")


def test_batch_reports_the_librarys_error_not_the_facades():
    """results.csv's message names the library's error type, as before the facade."""
    with pytest.raises(api.EchemLabError) as err:
        api.fit(CHEM, [api.Dataset("a", None, [1.0, 0.5, 0.4], Waveform("CA"), [1.0, 2, 3])],
                api.FitSpec(()), Electrode(geometry="sphere"))  # fmt: skip
    assert batch._reason(err.value) == "ValueError: Cottrell analysis assumes a planar electrode"
    # too few points: the library's own message, as results.csv showed it before the facade
    E = np.linspace(0.5, -0.1, 2)
    with pytest.raises(api.EchemLabError) as err:
        api.fit(CHEM, [api.Dataset("short", E, [1e-6, 2e-6], replace(CV, technique="LSV"))],
                api.FitSpec(("E0",)), ELECTRODE)  # fmt: skip
    assert batch._reason(err.value).startswith("ValueError: short")
    assert batch._reason(api.InputError("plain")) == "InputError: plain"


def test_public_surface_is_declared():
    """__all__ names the five functions and every public type, each importable."""
    for name in ("load_model", "simulate", "run_series", "fit", "write_manifest", "Model",
                 "Dataset", "FitSpec", "FitResult", "ModelError", "LimitError"):  # fmt: skip
        assert name in api.__all__
    assert all(hasattr(api, n) for n in api.__all__)


# ------------------------------------------------------------------------ manual example
MANUAL = ROOT / "docs" / "manual" / "14_python_api.md"


def test_manual_python_api_example_runs(tmp_path, monkeypatch):
    """Chapter 14's worked global fit (the block marked `# manual: python`) runs as written,
    from the echem-lab folder, and its own asserts hold."""
    text = MANUAL.read_text(encoding="utf-8")
    blocks = re.findall(r"```python\n(# manual: python\n.*?)```", text, flags=re.S)
    assert blocks, "chapter 14 has no runnable example"
    monkeypatch.chdir(ROOT)
    shutil.copy(FRUMKIN / "fit.yaml", tmp_path / "fit.yaml")
    for block in blocks:
        exec(compile(block, str(MANUAL), "exec"), {"__name__": "manual_example",
                                                    "OUT": tmp_path})  # fmt: skip


# ------------------------------------------------------------------------ facade edge cases
def test_algebraic_only_mechanism_is_a_model():
    """A mechanism lumping refuses but the algebraic rows run (Marcus on a
    lumped form) is a Model; the run checks the form its numerics ask for."""
    from test_equilibrium_rows import _refused

    spec = _refused("Marcus on a lumped form", 1e7, True)
    with pytest.raises(ValueError, match="numerics.equilibrium 'algebraic'"):
        spec.validate()
    model = api.Model.from_object(spec)
    assert model.kind == "mechanism"
    with pytest.raises(api.InputError, match="numerics.equilibrium 'algebraic'"):
        api.simulate(model, CV, ELECTRODE)
    api.simulate(model, CV, ELECTRODE, numerics=Numerics(equilibrium="algebraic"))


def test_model_checks_itself():
    """A Model built by hand with the wrong kind, or around a non-model, is refused."""
    with pytest.raises(api.InputError, match="is a 'simple' model"):
        api.Model("surface", CHEM)
    with pytest.raises(api.InputError, match="not a model"):
        api.Model("simple", object())
    with pytest.raises(api.ModelError):
        api.Model("simple", replace(CHEM, D_ox_cm2_s=-1.0))


def test_boundary_errors_are_the_apis(tmp_path):
    """A missing file is a ModelError; a bad number, times or dataset arrays InputErrors."""
    with pytest.raises(api.ModelError, match="cannot be read"):
        api.load_model(path=tmp_path / "nope.yaml")
    with pytest.raises(api.ModelError, match="cannot be read"):
        api.load_model(path=tmp_path)
    with pytest.raises(api.InputError, match="Cdl_uF must be a number"):
        api.simulate(CHEM, CV, ELECTRODE, Cdl_uF="five")
    with pytest.raises(api.InputError, match="times must be"):
        api.simulate(CHEM, CV, ELECTRODE, times=[[0.0, 1.0]])
    d = _layer_series()[0]
    with pytest.raises(api.InputError, match="differ in length"):
        api.fit(LAYER, [replace(d, potential_V=d.potential_V[:-1])], api.FitSpec(("S.Gamma",)),
                ELECTRODE)  # fmt: skip


def test_results_do_not_alias_the_library():
    """Result arrays are read-only copies; chronocoulometry returns its charge."""
    res = api.simulate(CHEM, CV, ELECTRODE)
    assert not res.current_A.flags.writeable and res.current_A is not res.raw.current
    assert res.charge_C is None
    cc = Waveform("CA", E_start=0.5, E_step=-0.1, duration_s=1.0, observation="charge")
    q = api.simulate(CHEM, cc, ELECTRODE)
    assert q.charge_C is not None and np.nanmax(np.abs(q.charge_C)) > 0
    assert q.manifest.get("observation") == q.raw.metadata.get("observation")


def test_times_and_window_are_recorded():
    """Pinned output times are in the manifest; a fit's one window too."""
    res = api.simulate(CHEM, CV, ELECTRODE, times=np.linspace(0.0, 1.0, 50))
    rec = res.manifest["output_times"]
    assert rec["n"] == 50 and rec["last_s"] == 1.0 and len(rec["sha256"]) == 64
    data = [replace(d, window=(-0.2, 0.3)) for d in _layer_series()]
    out = api.fit(LAYER, data, api.FitSpec(("S.Gamma",), workers=1), ELECTRODE)
    assert out.manifest["data"][0]["fit_window_V"] == [-0.2, 0.3]


def test_ca_refuses_what_it_ignores_and_returns_its_curve():
    """Limits (and the rest) are refused on a CA fit; its DatasetFit is there."""
    t = np.linspace(0.01, 2.0, 200)
    i = 96485.33212 * 7.07e-6 * np.sqrt(7e-10 / (np.pi * t)) + 2e-7
    ds = api.Dataset("step", None, i, Waveform("CA", E_step=-0.3), t)
    el = Electrode(area_mm2=7.07)
    with pytest.raises(api.InputError, match="takes no limits"):
        api.fit(CHEM, [ds], api.FitSpec(("D_cm2_s",), limits={"D_cm2_s": (1e-6, 2e-6)}), el)
    with pytest.raises(api.InputError, match="shared names other than D_cm2_s"):
        api.fit(CHEM, [ds], api.FitSpec(("k0_cm_s",)), el)
    res = api.fit(CHEM, [ds], api.FitSpec(("D_cm2_s",)), el)
    (part,) = res.datasets
    assert part.n_points == res.n_points == 200 and part.time_s.size == 200
    np.testing.assert_allclose(part.fitted_A, part.measured_A, rtol=1e-6)


def test_shared_cpe_q_goes_in_shared():
    """A CPE with share_Q fits one Q: Cdl_uF in shared; per dataset is refused, and
    the reverse for a CPE with a Q per dataset."""
    one = api.CPE(alpha=0.9, share_Q=True)
    assert api.FitSpec(("S.Gamma", "Cdl_uF"), capacitance=one).names() == ["S.Gamma", "Cdl_uF"]
    with pytest.raises(api.InputError, match="put 'Cdl_uF' in shared"):
        api.FitSpec(("S.Gamma",), ("Cdl_uF",), capacitance=one).names()
    with pytest.raises(api.InputError, match="per dataset"):
        api.FitSpec(("S.Gamma", "Cdl_uF"), capacitance=api.CPE(alpha=0.9)).names()
