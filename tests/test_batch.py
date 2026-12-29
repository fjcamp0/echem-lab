"""Batch runner on the bundled synthetic series: per-file fits, outputs, error handling."""

import json
import shutil
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from echemlab import batch, config, fit, provenance, surface
from echemlab.config import FitConfig, ReadSpec, from_yaml, legacy_to_yaml, to_yaml
from echemlab.params import Chemistry, Electrode, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

SERIES = Path(__file__).resolve().parents[1] / "examples" / "synthetic_scan_rate_series"
CFG = FitConfig(
    chemistry=Chemistry(kinetics="butler_volmer", k0_cm_s=1e-2, E0=0.2),
    electrode=Electrode(area_mm2=7.07),
    waveform=Waveform(technique="CV"),
    fit=["k0_cm_s", "D_cm2_s", "E0", "Cdl_uF"],
    max_iterations=60,
    read=ReadSpec(potential=0, current=1, current_unit=None, pattern="*.txt"),
)


def test_config_round_trip():
    """What the app exports is what the batch runner reads."""
    assert from_yaml(to_yaml(CFG)) == CFG


def test_config_segments_and_windows_round_trip_and_old_files_read_as_before():
    """Segments and per-segment windows survive fit.yaml both ways; a file without them
    writes no such key and reads as every point fitted; malformed ones are refused."""
    assert "segments" not in to_yaml(CFG) and "windows" not in to_yaml(CFG)
    assert CFG.segments is None and CFG.windows == {}
    cfg = replace(CFG, segments=[2], windows={2: (-0.1, 0.5)})
    text = to_yaml(cfg)
    assert "segments:\n- 2\n" in text and "windows:\n  2:\n  - -0.1\n  - 0.5\n" in text
    assert from_yaml(text) == cfg
    for bad, msg in (("segments: []", "non-empty list"), ("segments: [0]", "whole number ≥ 1"),
                     ("segments: [1.5]", "whole number"),
                     ("windows: {1: [0.5, 0.1]}", "E_low < E_high"),
                     ("windows: {1: [0.5]}", "E_low, E_high")):  # fmt: skip
        with pytest.raises(ValueError, match=msg):
            from_yaml(to_yaml(CFG) + bad + "\n")
    ca = to_yaml(replace(CFG, waveform=Waveform(technique="CA"), fit=["D_cm2_s"]))
    with pytest.raises(ValueError, match="CV or LSV fit only"):
        from_yaml(ca + "segments: [1]\n")


@pytest.mark.slow
def test_batch_fits_the_segments_its_config_names(tmp_path):
    """fit_folder.py fits only the chosen segment, and the manifest records the choice."""
    data = tmp_path / "data"
    data.mkdir()
    shutil.copy(SERIES / "ferro_200mVs.txt", data / "ferro_200mVs.txt")
    cfg = replace(CFG, fit=["Cdl_uF"], segments=[2], windows={2: (-0.1, 0.5)})
    out, table = batch.run(data, to_yaml(cfg), tmp_path / "out", workers=1)
    assert (table["status"] == "ok").all()
    man = json.loads((out / "manifests" / "ferro_200mVs.json").read_text(encoding="utf-8"))
    rec = man["data"][0]
    assert rec["fit_segments"] == [2] and rec["fit_windows_V"] == {"2": [-0.1, 0.5]}
    assert 10 < rec["n_points_fitted"] < 0.5 * len(pd.read_csv(out / "curves" / "ferro_200mVs.csv"))


def test_config_rejects_typos():
    """An unknown key is an error, not a silently ignored setting (in the legacy `chemistry`
    body; to_yaml writes simple mode as its network)."""
    with pytest.raises(ValueError, match="k0_cms"):
        from_yaml(legacy_to_yaml(CFG).replace("k0_cm_s: 0.01", "k0_cms: 0.01"))


@pytest.mark.slow
def test_batch_fits_each_file_and_reports_bad_ones(tmp_path):
    """Two good files fitted one by one (k0, D, E0, C_dl); a broken one reported, run goes on."""
    data = tmp_path / "data"
    data.mkdir()
    for name in ("ferro_50mVs.txt", "ferro_200mVs.txt"):
        shutil.copy(SERIES / name, data / name)
    (data / "broken.txt").write_text("no numbers here\n")
    out, table = batch.run(data, to_yaml(CFG), tmp_path / "out", workers=2)

    by_file = table.set_index("file")
    assert by_file.loc["broken.txt", "status"] == "error"
    good = by_file.loc[["ferro_50mVs.txt", "ferro_200mVs.txt"]]
    assert (good["status"] == "ok").all()
    assert good["scan_rate_V_s"].tolist() == pytest.approx([0.05, 0.2])
    # Single-file fits of 1 %-noise data: looser than the global fit, still within 5 %.
    assert good["k0_cm_s"].tolist() == pytest.approx([3e-3, 3e-3], rel=0.05)
    assert good["D_cm2_s"].tolist() == pytest.approx([6.5e-6, 6.5e-6], rel=0.05)
    assert good["Cdl_uF"].tolist() == pytest.approx([8.0, 9.0], rel=0.05)

    assert pd.read_csv(out / "results.csv").shape[0] == 3
    assert (out / "curves" / "ferro_50mVs.csv").exists()
    man = json.loads((out / "manifests" / "ferro_200mVs.json").read_text(encoding="utf-8"))
    # "auto" ran these native: echem-lab cited, Soft Potato not
    assert list(man["cite"]) == ["echem-lab"] and not provenance.cites_softpotato(man)
    run_json = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert not provenance.cites_softpotato(run_json)
    assert len(man["data"][0]["sha256"]) == 64
    assert from_yaml((out / "fit.yaml").read_text(encoding="utf-8")) == CFG


def test_mechanism_config_round_trip():
    """A general mechanism (dopamine template, filled in) survives YAML both ways."""
    from echemlab.mechanism import TEMPLATES

    spec = TEMPLATES["Dopamine (2e⁻/2H⁺, cyclization)"]()
    for k, v in {"D.all": 6e-6, "ET1.E0": 0.75, "ET2.E0": 0.4, "C1.k": 10.0, "C1.pKa": 9.0}.items():
        spec = spec.with_value(k, v)
    cfg = FitConfig(spec, CFG.electrode, CFG.waveform, ["ET1.E0", "C1.pKa"], 40, CFG.read)
    text = to_yaml(cfg)
    # a mechanism is written as its network (it reads back to this very mechanism)
    assert "network:" in text and "mechanism:" not in text and "chemistry:\n  E0" not in text
    assert from_yaml(text) == cfg


# ------------------------------------------------------------------ surface models
SURFACE_TRUTH = SurfaceModel(
    couples=(SurfaceCouple(E0=0.12, ks_s=3.0, alpha=0.5),), Gamma_mol_cm2=2e-10
)
SURFACE_CFG = FitConfig(
    # Starting values off the truth by 30 % in Γ, 3× in ks and 40 mV in E0'.
    chemistry=replace(
        SURFACE_TRUTH,
        couples=(SurfaceCouple(E0=0.08, ks_s=10.0, alpha=0.5),),
        Gamma_mol_cm2=1.4e-10,
    ),
    electrode=Electrode(area_mm2=1.0),
    waveform=Waveform(technique="CV"),
    fit=["S.Gamma", "ET1.E0", "ET1.ks", "Cdl_uF"],
    max_iterations=60,
    read=ReadSpec(potential=0, current=1, current_unit=None, pattern="*.txt"),
    bounds={"ET1.ks": (0.1, 100.0)},
)


def write_surface_cv(path: Path, rate: float, seed: int) -> None:
    """Synthetic kinetic-layer CV with a 2 µF double layer and 0.3 % noise, as µA."""
    wave = Waveform("CV", E_start=-0.4, E_vertex=0.6, scan_rate_V_s=rate)
    sim = surface.simulate(SURFACE_TRUTH, 1e-6, wave, points_per_volt=400)
    i = sim.current + 2e-6 * np.gradient(sim.potential, sim.time)
    i += 0.003 * np.abs(i).max() * np.random.default_rng(seed).standard_normal(i.size)
    rows = "\n".join(f"{e:.6f}, {c * 1e6:.8g}" for e, c in zip(sim.potential, i))
    path.write_text(
        f"Scan Rate (V/s) = {rate}\n\nPotential/V, Current/µA\n{rows}\n", encoding="utf-8"
    )


@pytest.mark.parametrize(
    "model",
    [
        SURFACE_CFG.chemistry,
        SurfaceModel(couples=(SurfaceCouple(E0=0.1), SurfaceCouple(E0=0.4, n=2))),
        SurfaceModel(tau_film_s=0.5, Gamma_mol_cm2=3e-9),
        SurfaceModel(sigma_E0_V=0.04),
        SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),), beta=0.3, lam=0.6),
        SurfaceModel(square=surface.SurfaceSquare(pH=6.0, pKa_ox=4.5, pKa_red=8.5)),
        SurfaceModel(
            couples=(SurfaceCouple(ks_s=5.0, alpha=0.4),),
            square=surface.SurfaceSquare(ks_s=20.0, kH_ox=1e9, kH_red=1e10),
        ),
        SurfaceModel(
            couples=(SurfaceCouple(ks_s=5.0, lambda_eV=0.8), SurfaceCouple(E0=0.3, ks_s=2.0))
        ),
        SurfaceModel(couples=(SurfaceCouple(ks_s=5.0),), Ru_ohm=150.0),
        SurfaceModel(tau_film_s=0.5, Gamma_mol_cm2=3e-9, Ru_ohm=150.0),
    ],
    ids=[
        "kinetic",
        "chain",
        "film",
        "dispersion",
        "frumkin",
        "square-rev",
        "square-kin",
        "marcus",
        "ohmic",
        "ohmic-film",
    ],  # fmt: skip
)
def test_surface_config_round_trip(model):
    """Every surface regime survives fit.yaml, reversible ks included (.inf)."""
    cfg = replace(SURFACE_CFG, chemistry=model, fit=["S.Gamma"], bounds={})
    assert "network:" in to_yaml(cfg) and from_yaml(to_yaml(cfg)) == cfg  # its network
    text = config.legacy_to_yaml(cfg)  # the legacy body, which every reader still loads
    assert "surface:" in text and "chemistry:" not in text and "bounds" not in text
    assert from_yaml(text) == cfg
    assert from_yaml(to_yaml(SURFACE_CFG)) == SURFACE_CFG  # with bounds
    # lambda_eV is written only for Marcus couples: Butler–Volmer files read as before
    assert text.count("lambda_eV") == sum(c.marcus for c in model.couples)
    assert ("Ru_ohm" in text) == (model.Ru_ohm > 0)  # files without R_u read as before


@pytest.mark.parametrize(
    "edit, match",
    [
        (lambda c: replace(c, bounds={"ET1.ks": (0.1, 1e7)}), "inside the model's range"),
        (lambda c: replace(c, bounds={"ET1.ks": (10.0, 1.0)}), "lower < upper"),
        (lambda c: replace(c, bounds={"ET1.alpha": (0.3, 0.7)}), "only fitted"),
        (lambda c: replace(c, fit=["S.tau_film"]), "surface regime"),
        (lambda c: replace(c, waveform=Waveform(technique="CA")), "not CA"),
        (
            lambda c: replace(c, chemistry=replace(c.chemistry, lam=10.5)),
            "phase transition",
        ),
    ],
    ids=["outside-table", "inverted", "not-fitted", "wrong-regime", "CA", "invalid-model"],
)
def test_surface_config_rejects_what_cannot_run(edit, match):
    """Errors at load time, before a folder fails file by file."""
    with pytest.raises(ValueError, match=match):
        from_yaml(to_yaml(edit(SURFACE_CFG)))


def test_config_rejects_two_models():
    """A file naming both a surface model and a simple chemistry is ambiguous."""
    text = to_yaml(SURFACE_CFG) + "chemistry:\n  E0: 0.1\n"
    with pytest.raises(ValueError, match="give one model"):
        from_yaml(text)


def test_limits_narrow_the_search():
    """A limit below the truth stops Γ there and says so; it is not silently ignored."""
    wave = Waveform("CV", E_start=-0.3, E_vertex=0.5, scan_rate_V_s=0.1)
    truth = SurfaceModel(couples=(SurfaceCouple(E0=0.1),), Gamma_mol_cm2=2e-10)
    sim = surface.simulate(truth, 1e-6, wave, points_per_volt=400)
    sweep = fit.Sweep("one", sim.potential, sim.current, wave, sim.time)
    out = fit.fit_sweeps(
        [sweep], replace(truth, Gamma_mol_cm2=1e-10), Electrode(area_mm2=1.0),
        ["S.Gamma"], workers=1, limits={"S.Gamma": (5e-11, 1.5e-10)},
    )  # fmt: skip
    assert out.values["S.Gamma"] == pytest.approx(1.5e-10, rel=1e-6)
    assert any("bound" in w for w in out.warnings)


@pytest.mark.slow
def test_batch_fits_surface_layer_per_file(tmp_path):
    """fit.yaml with a surface model: Γ, E0', ks and C_dl recovered per file.

    Single-file fits of 0.3 %-noise kinetic-layer CVs (ks = 3 s⁻¹ at 0.1 and 1 V/s,
    so both sweeps are quasi-reversible and ks is identifiable from one file).
    """
    data = tmp_path / "data"
    data.mkdir()
    for k, rate in enumerate((0.1, 1.0)):
        write_surface_cv(data / f"layer_{rate:g}Vs.txt", rate, seed=k)
    out, table = batch.run(data, to_yaml(SURFACE_CFG), tmp_path / "out", workers=2)

    assert (table["status"] == "ok").all(), table["message"].tolist()
    assert table["scan_rate_V_s"].tolist() == pytest.approx([0.1, 1.0])
    assert table["S.Gamma"].tolist() == pytest.approx([2e-10, 2e-10], rel=0.02)
    assert table["ET1.E0"].tolist() == pytest.approx([0.12, 0.12], abs=2e-3)
    assert table["ET1.ks"].tolist() == pytest.approx([3.0, 3.0], rel=0.05)
    assert table["Cdl_uF"].tolist() == pytest.approx([2.0, 2.0], rel=0.05)
    assert table["model_regime"].str.startswith("kinetic layer").all()
    assert table["model_assumptions"].str.contains("Butler–Volmer").all()

    man = json.loads((out / "manifests" / "layer_1Vs.json").read_text(encoding="utf-8"))
    assert man["solver"].startswith("echemlab.surface")
    assert man["model"]["regime"].startswith("kinetic layer")
    assert man["fit"]["model"]["cite"] == list(surface.SURFACE_CITATIONS)
    assert man["parameters"]["surfacemodel"]["couples"][0]["ks_s"] == 10.0  # the start
    assert list(man["cite"]) == ["echem-lab"]  # Soft Potato computed nothing
    run = json.loads((out / "run.json").read_text(encoding="utf-8"))
    assert run["fit"]["bounds"] == {"ET1.ks": [0.1, 100.0]}


def test_reversible_couple_manifest_is_strict_json():
    """ks = inf is written as "inf": strict JSON parsers reject Infinity."""
    man = provenance.manifest(SurfaceModel(), Electrode(), Waveform(), kind="simulation")
    text = json.dumps(man, allow_nan=False)  # raises on inf/nan
    assert json.loads(text)["parameters"]["surfacemodel"]["couples"][0]["ks_s"] == "inf"


def test_limits_reject_keys_the_model_does_not_have():
    """ET9.E0 on a one-couple model: the 'E0' suffix alone must not pass."""
    with pytest.raises(ValueError, match="not a parameter of this model"):
        fit.check_limits(SurfaceModel(), ["ET9.E0"], {"ET9.E0": (0.0, 0.2)})


def test_search_range_is_the_widest_range_check_limits_accepts():
    """The app's default range per parameter: the model's table, in lab units, and its start."""
    assert fit.search_range(SurfaceModel(), "S.Gamma") == (True, 1e-14, 1e-4, 1e-10)
    is_log, lo, hi, start = fit.search_range(Chemistry(kinetics="butler_volmer"), "k0_cm_s")
    assert (is_log, lo, hi) == (True, 1e-7, 10.0) and lo < start < hi
    for model, name in ((SurfaceModel(), "S.Gamma"), (Chemistry(), "D_cm2_s")):
        _, lo, hi, _ = fit.search_range(model, name)
        assert fit.check_limits(model, [name], {name: (lo, hi)})  # accepted as is


def test_limits_reject_a_start_outside_them():
    """The optimiser must start where the manifest says, not at a silently clipped value."""
    with pytest.raises(ValueError, match="starting value of 'S.Gamma'"):
        fit.check_limits(SurfaceModel(), ["S.Gamma"], {"S.Gamma": (2e-10, 3e-10)})
    with pytest.raises(ValueError, match="starting value"):
        from_yaml(to_yaml(replace(SURFACE_CFG, bounds={"ET1.ks": (20.0, 100.0)})))


def test_surface_notes_survive_yaml():
    """notes has compare=False, so equality cannot see it: assert it explicitly."""
    model = replace(SURFACE_CFG.chemistry, notes={"sample": "Med drop-cast, batch 3"})
    back = from_yaml(to_yaml(replace(SURFACE_CFG, chemistry=model))).chemistry
    assert back.notes == {"sample": "Med drop-cast, batch 3"}


def test_mechanism_config_rejects_unknown_fit_name():
    """A general mechanism's fit names are checked at load, not once per file."""
    from echemlab.mechanism import TEMPLATES

    spec = TEMPLATES["Dopamine (2e⁻/2H⁺, cyclization)"]()
    cfg = FitConfig(spec, CFG.electrode, CFG.waveform, ["ET9.E0"], 40, CFG.read)
    with pytest.raises(ValueError, match="in this mechanism"):
        from_yaml(to_yaml(cfg))


SQUARE_CFG = replace(
    SURFACE_CFG,
    chemistry=SurfaceModel(square=surface.SurfaceSquare(pH=6.0)),
    fit=["S.Gamma", "SQ.pKa_ox", "Cdl_uF"],
    bounds={"SQ.pKa_ox": (3.0, 6.0)},
)


def test_square_config_round_trip_and_load_checks():
    """The square block survives fit.yaml; kinetic keys on a reversible square and a
    mixed (finite ks, equilibrium protonation) square fail at load."""
    assert from_yaml(to_yaml(SQUARE_CFG)) == SQUARE_CFG  # its network
    text = config.legacy_to_yaml(SQUARE_CFG)  # the legacy body, still loaded
    assert "square:" in text and "kH_ox: .inf" in text
    assert from_yaml(text) == SQUARE_CFG
    assert "square:" not in config.legacy_to_yaml(SURFACE_CFG)  # only a square writes the key
    with pytest.raises(ValueError, match="surface regime"):
        from_yaml(to_yaml(replace(SQUARE_CFG, fit=["SQ.kH_ox"], bounds={})))
    mixed = replace(SQUARE_CFG.chemistry, couples=(SurfaceCouple(ks_s=5.0),))
    with pytest.raises(ValueError, match="either every rate constant"):
        from_yaml(to_yaml(replace(SQUARE_CFG, chemistry=mixed)))
    with pytest.raises(ValueError, match="unknown SurfaceSquare keys"):
        from_yaml(text.replace("pKa_red:", "pKa_rd:"))


def test_disc_radius_sets_the_area_and_survives_fit_yaml():
    """A disc given by its radius has area πr², and fit.yaml keeps the radius, not the area."""
    disc = Electrode.disc(1.5)
    assert disc.area_mm2 == pytest.approx(np.pi * 1.5**2)
    cfg = replace(CFG, electrode=disc)
    text = to_yaml(cfg)
    assert "disc_radius_mm: 1.5" in text and "area_mm2" not in text
    back = from_yaml(text)
    assert back.electrode == disc
    # A file written with an area reads as before and gains no radius key.
    assert "disc_radius_mm" not in to_yaml(CFG)
    assert from_yaml(to_yaml(CFG)).electrode == CFG.electrode


def test_disc_radius_and_area_together_are_rejected():
    """Both keys at once are ambiguous: which one did the user measure?"""
    text = to_yaml(replace(CFG, electrode=Electrode.disc(1.0)))
    text = text.replace("disc_radius_mm: 1.0", "disc_radius_mm: 1.0\n  area_mm2: 7.07")
    with pytest.raises(ValueError, match="not both"):
        from_yaml(text)
    with pytest.raises(ValueError, match="disc radius"):
        Electrode(geometry="sphere", disc_radius_mm=1.0).validate()
    with pytest.raises(ValueError, match="positive"):
        Electrode.disc(0.0).validate()


def test_disc_area_and_radius_are_not_both_and_must_be_finite():
    """A replaced area must not vanish under πr², and NaN/inf are no radius."""
    disc = Electrode.disc(1.5)
    with pytest.raises(ValueError, match="not both"):
        replace(disc, area_mm2=1.0)
    # A new radius over the old derived area is just as ambiguous: say how instead.
    with pytest.raises(ValueError, match=r"Electrode\.disc"):
        replace(disc, disc_radius_mm=1.0)
    with pytest.raises(ValueError, match="not both"):
        from_yaml(to_yaml(CFG).replace("area_mm2: 7.07", "area_mm2: 3.0\n  disc_radius_mm: 1.0"))
    for bad in (float("nan"), float("inf")):
        with pytest.raises(ValueError, match="finite"):
            Electrode.disc(bad).validate()
        with pytest.raises(ValueError, match="finite"):
            Electrode(area_mm2=bad).validate()


def test_search_range_of_the_area_starts_at_the_electrode():
    """The area's range is AREA_BOUNDS and its start the electrode's area, as check_limits
    reads it; without an electrode the start is unknown, not an error."""
    planar = Electrode(geometry="planar", area_mm2=7.0)
    assert fit.search_range(Chemistry(), "area_mm2", planar) == (True, 1e-4, 1e4, 7.0)
    assert fit.search_range(Chemistry(), "area_mm2")[3] is None
    _, lo, hi, _ = fit.search_range(Chemistry(), "area_mm2", planar)
    assert fit.check_limits(Chemistry(), ["area_mm2"], {"area_mm2": (lo, hi)}, planar)


# ------------------------------------------------------------------ PalmSens sessions
def _ps_session(measurements):
    """A .pssession as PSTrace writes it (helpers shared with test_palmsens)."""
    from test_palmsens import _session

    return _session(measurements)


def _ps_cv(E, i_uA, n_scans, stop_after, rate=0.05, time_factor=1.075):
    """A CV measurement: every scan the same curve, the last stopped after stop_after
    points; times written nominal for a PalmSens3 step that runs time_factor long."""
    from test_palmsens import METHOD_CV, _array

    t = np.r_[0.0, np.cumsum(np.abs(np.diff(E)))] / (rate * time_factor)
    values = [_array(0, "time", t)]
    for k in range(1, n_scans + 1):
        keep = slice(None) if k < n_scans else slice(stop_after)
        values += [_array(1, f"scan{k}", E[keep]), _array(2, f"scan{k}", i_uA[keep])]
    return {"Title": "Cyclic Voltammetry", "Method": METHOD_CV.format(n=n_scans),
            "DataSet": {"Values": values}}  # fmt: skip


@pytest.mark.slow
def test_batch_fits_each_session_curve_and_skips_a_stopped_scan(tmp_path):
    """A session's CV scans are fitted one by one at the method's rate; a stopped scan,
    another technique and a session without CVs are reported, not fitted."""
    from test_palmsens import _array

    data = tmp_path / "data"
    data.mkdir()
    table = pd.read_csv(SERIES / "ferro_50mVs.txt", skiprows=4, skipinitialspace=True)
    E, i_uA = table.iloc[:, 0].to_numpy(), table.iloc[:, 1].to_numpy()
    ocp = {"Title": "Open Circuit Potentiometry", "Method": "TECHNIQUE=10\r\n",
           "DataSet": {"Values": [_array(0, "time", [0.0, 1.0]),
                                  _array(1, "potential", [0.2, 0.2])]}}  # fmt: skip
    (data / "ferro.pssession").write_bytes(_ps_session([_ps_cv(E, i_uA, 2, 30), ocp]))
    (data / "only_ocp.pssession").write_bytes(_ps_session([ocp]))
    (data / "bad.pssession").write_bytes(b"not a session")
    cfg = replace(CFG, read=ReadSpec(pattern="*.pssession"))
    out, res = batch.run(data, to_yaml(cfg), tmp_path / "out", workers=2)

    rows = {(r.file, r.curve if isinstance(r.curve, str) else None): r for r in res.itertuples()}
    good = rows[("ferro.pssession", "Cyclic Voltammetry · scan 1")]
    assert good.status == "ok"
    # The method's 50 mV/s, not the 53.75 mV/s that the nominal times give.
    assert good.scan_rate_V_s == pytest.approx(0.05)
    assert good.scan_rate_from.startswith("method; E vs t says 0.05375")
    assert good.k0_cm_s == pytest.approx(3e-3, rel=0.05)
    assert good.D_cm2_s == pytest.approx(6.5e-6, rel=0.05)
    stopped = rows[("ferro.pssession", "Cyclic Voltammetry · scan 2 (stopped)")]
    assert stopped.status == "skipped"
    no_cv = rows[("only_ocp.pssession", None)].message
    assert "no CV curve in the session (it holds: OCP)" in no_cv
    assert rows[("bad.pssession", None)].status == "error"
    assert len(res) == 4  # the OCP inside ferro.pssession is not a row

    assert (out / "curves" / "ferro__01.csv").exists()
    man = json.loads((out / "manifests" / "ferro__01.json").read_text(encoding="utf-8"))
    d = man["data"][0]
    assert d["file"] == "ferro.pssession" and d["columns"]["curve"].endswith("scan 1")
    assert d["instrument"]["scan_rate_V_s"] == 0.05


def test_batch_ca_from_a_session(tmp_path):
    """A CA session gives D through Cottrell with its own times."""
    from test_palmsens import METHOD_CA, _array

    D, area, c = 6.5e-6, 7.07e-6, 1.0  # cm²/s, m², mol/m³
    t = np.linspace(0.0, 2.0, 201)
    i = np.r_[0.0, 96485.33 * area * c * np.sqrt(D * 1e-4 / (np.pi * t[1:]))]
    ca = {"Title": "Chronoamperometry", "Method": METHOD_CA, "DataSet": {"Values": [
        _array(0, "time", t), _array(1, "potential", np.full(t.size, 0.1)),
        _array(2, "current", i * 1e6)]}}  # µA, as PSTrace stores it  # fmt: skip
    data = tmp_path / "data"
    data.mkdir()
    (data / "step.pssession").write_bytes(_ps_session([ca]))
    cfg = replace(CFG, waveform=Waveform(technique="CA"), fit=["D_cm2_s"],
                  read=ReadSpec(pattern="*.pssession"))  # fmt: skip
    out, res = batch.run(data, to_yaml(cfg), tmp_path / "out", workers=1)
    (row,) = res.itertuples()
    assert row.status == "ok" and row.curve == "Chronoamperometry"
    assert row.D_cm2_s == pytest.approx(D, rel=1e-3)
    # a script's config naming the retired engine is refused per file, even
    # on the Cottrell path, which simulates nothing
    from echemlab.params import Numerics

    soft = replace(cfg, numerics=Numerics(engine="softpotato"))
    (step,) = sorted(data.iterdir())
    bad = batch.fit_one(str(step), soft, 0)
    assert bad["row"]["status"] == "error" and "retired" in bad["row"]["message"]
    # echem-lab's own Cottrell fit (Soft Potato's fit_cottrell once, which was cited
    # then): its manifest and run.json cite echem-lab alone
    (man,) = [json.loads(p.read_text(encoding="utf-8")) for p in (out / "manifests").iterdir()]
    assert list(man["cite"]) == ["echem-lab"]
    assert not provenance.cites_softpotato(json.loads((out / "run.json").read_text("utf-8")))


# ------------------------------------------------------------------ DropView .exp
def _exp_file(tech, params, curves):
    """A DropView SPELEC .exp (helpers shared with test_spelec)."""
    from test_spelec import _exp

    return _exp(tech, params, curves)


def test_batch_ca_from_a_dropview_file(tmp_path):
    """A DropView AD (read as CA, µA) gives D through Cottrell with its own times."""
    D, area, c = 6.5e-6, 7.07e-6, 1.0  # cm²/s, m², mol/m³
    t = np.linspace(0.0, 2.0, 201)
    i = np.r_[0.0, 96485.33 * area * c * np.sqrt(D * 1e-4 / (np.pi * t[1:]))]
    data = tmp_path / "data"
    data.mkdir()
    ad = {"Interval": 0.01, "t": 2.0, "Current": 5.0, "E": 0.1}
    (data / "step.exp").write_bytes(_exp_file("AD", ad, [(t, np.zeros(t.size), i * 1e6)]))
    cfg = replace(CFG, waveform=Waveform(technique="CA"), fit=["D_cm2_s"],
                  read=ReadSpec(pattern="*.exp"))  # fmt: skip
    out, res = batch.run(data, to_yaml(cfg), tmp_path / "out", workers=1)
    (row,) = res.itertuples()
    assert row.status == "ok" and row.curve == "Experiment_1"
    assert row.D_cm2_s == pytest.approx(D, rel=1e-3)
    (man,) = [json.loads(p.read_text(encoding="utf-8")) for p in (out / "manifests").iterdir()]
    d = man["data"][0]
    assert d["columns"]["source"] == "DropView SPELEC file"
    assert d["instrument"]["E_V"] == 0.1 and d["instrument"]["dropview_technique"] == "AD"


@pytest.mark.slow
def test_batch_fits_a_dropview_cv(tmp_path):
    """A DropView CV is fitted at its method's rate and recovers the series' k0 and D."""
    table = pd.read_csv(SERIES / "ferro_50mVs.txt", skiprows=4, skipinitialspace=True)
    E, i_uA = table.iloc[:, 0].to_numpy(), table.iloc[:, 1].to_numpy()
    step = float(np.median(np.abs(np.diff(E))))
    t = np.r_[0.0, np.cumsum(np.abs(np.diff(E)))] / 0.05
    cv = {"Estep": step, "Srate": 0.05, "nscans": 1.0, "Current": 5.0,
          "Ebegin": float(E[0]), "Evtx1": float(E.min()), "Evtx2": float(E[-1])}  # fmt: skip
    data = tmp_path / "data"
    data.mkdir()
    (data / "ferro.exp").write_bytes(_exp_file("CV", cv, [(t, E, i_uA)]))
    cfg = replace(CFG, read=ReadSpec(pattern="*.exp"))
    out, res = batch.run(data, to_yaml(cfg), tmp_path / "out", workers=1)
    (row,) = res.itertuples()
    assert row.status == "ok", row.message
    assert row.scan_rate_V_s == pytest.approx(0.05)
    assert row.k0_cm_s == pytest.approx(3e-3, rel=0.05)
    assert row.D_cm2_s == pytest.approx(6.5e-6, rel=0.05)


@pytest.mark.slow
def test_batch_session_outputs_never_collide_and_bad_sessions_do_not_stop_the_run(tmp_path):
    """foo__01.txt beside foo.pssession, and sessions that break the reader
    with TypeError/KeyError, are reported per file while the rest still runs."""
    from test_palmsens import _cv_measurement

    data = tmp_path / "data"
    data.mkdir()
    table = pd.read_csv(SERIES / "ferro_50mVs.txt", skiprows=4, skipinitialspace=True)
    E, i_uA = table.iloc[:, 0].to_numpy(), table.iloc[:, 1].to_numpy()
    (data / "foo.pssession").write_bytes(_ps_session([_ps_cv(E, i_uA, 1, None)]))
    shutil.copy(SERIES / "ferro_50mVs.txt", data / "foo__01.txt")
    (data / "null.pssession").write_bytes('{"measurements": null}'.encode("utf-16"))
    no_unit = _cv_measurement()
    del no_unit["DataSet"]["Values"][1]["Unit"]
    (data / "no_unit.pssession").write_bytes(_ps_session([no_unit]))
    cfg = replace(CFG, read=ReadSpec(pattern="*"))
    out, res = batch.run(data, to_yaml(cfg), tmp_path / "out", workers=2)

    by = res.set_index("file")
    assert by.loc["null.pssession", "status"] == "error"
    assert by.loc["no_unit.pssession", "status"] == "error"
    assert by.loc["foo.pssession", "status"] == "ok" and by.loc["foo__01.txt", "status"] == "ok"
    assert {by.loc["foo.pssession", "output"], by.loc["foo__01.txt", "output"]} == {
        "foo__01", "foo__01~2"}  # fmt: skip
    assert len(list((out / "curves").glob("foo__01*.csv"))) == 2


# ------------------------------------------------------------------ mixed models
def _parallel_mixed():
    """A layer beside a dissolved couple with a bulk, no exchange, no site blocking."""
    from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
    from echemlab.mixed import MixedModel

    sol = MechanismSpec("E", (SpeciesSpec("Ox", 7e-6, 0.0), SpeciesSpec("Red", 7e-6, 0.5)),
                        (ElectronTransfer("Ox", "Red", 0.3, 1, 1e-2),))  # fmt: skip
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.1), SurfaceCouple(E0=0.5)),
                       Gamma_mol_cm2=1e-10)  # fmt: skip
    return MixedModel(sol, lay)


def _mixed_models():
    """Med dissolution behind R_u (an exchange, Γ_max), and parallel couples."""
    from echemlab import mixed

    return [mixed.med_model(0.35, 1e-10, 2e-10, Ru_ohm=50.0), _parallel_mixed()]


MIXED_CFG_KW = dict(
    electrode=Electrode(area_mm2=7.07),
    waveform=Waveform("CV", E_start=-0.2, E_vertex=0.9),
    max_iterations=30,
    read=ReadSpec(),
)


@pytest.mark.parametrize("which", [0, 1], ids=["med-ru", "parallel"])
def test_mixed_config_round_trip(which):
    """A mixed model survives fit.yaml (write → read → the same model), native engine."""
    from echemlab.params import Numerics

    model = _mixed_models()[which]
    names = ["ads.S.Gamma", "ads.ET1.E0", "Cdl_uF"]
    names += ["X1.k_des", "S.Gamma_max", "S.Ru_ohm"] if which == 0 else ["sol.ET1.k0"]
    bounds = {"ads.ET1.E0": (0.0, 0.6)}
    cfg = FitConfig(model, fit=names, bounds=bounds, numerics=Numerics(engine="native"),
                    **MIXED_CFG_KW)  # fmt: skip
    text = to_yaml(cfg)
    assert "network:" in text and "mixed:" not in text  # its network
    assert "native solver" in text and "wopschall1967" in text
    back = from_yaml(text)
    assert back == cfg
    assert back.chemistry == model and back.chemistry.exchanges == model.exchanges
    assert back.numerics.engine == "native"
    # A script's FitConfig with the default (Soft Potato) numerics is written as native:
    # mixed.py runs on nothing else.
    soft = replace(cfg, numerics=Numerics(engine="softpotato"))
    assert from_yaml(to_yaml(soft)).numerics.engine == "native"


def test_mixed_config_without_numerics_reads_as_native():
    """A hand-written mixed fit.yaml with no numerics runs on the native engine."""
    cfg = FitConfig(_parallel_mixed(), fit=["ads.S.Gamma"], **MIXED_CFG_KW)
    text = to_yaml(cfg).split("numerics:")[0]
    assert from_yaml(text).numerics.engine == "native"


@pytest.mark.parametrize(
    "edit, match",
    [
        (lambda t: t.replace("waveform:\n  technique: CV", "waveform:\n  technique: CA"),
         "not CA"),
        # (a mixed file naming softpotato reads as auto)
        (lambda t: t.replace("- ads.S.Gamma", "- ET1.E0"), "mixed model"),
        (lambda t: t.replace("- ads.S.Gamma", "- E.area_mm2"), "mixed model"),
        (lambda t: t.replace("  Gamma_max_mol_cm2: 2.0e-10\n", "  Gamma_max_mol_cm2: null\n"),
         "needs Gamma_max"),
        (lambda t: t.replace("species: Med+\n", "species: Med3+\n"), "unknown species"),
        (lambda t: t.replace("mixed:\n  solution:", "mixed:\n  solutio:"), "solution"),
    ],
    ids=["CA", "unprefixed-key", "area", "uptake-without-gmax", "species",
         "no-solution"],
)  # fmt: skip
def test_mixed_config_rejects_what_cannot_run(edit, match):
    """Errors at load time, before a folder fails file by file (the legacy `mixed:` body,
    which every reader still loads; the writer writes the network)."""
    cfg = FitConfig(_mixed_models()[0], fit=["ads.S.Gamma"], **MIXED_CFG_KW)
    text = edit(config.legacy_to_yaml(cfg))
    with pytest.raises(ValueError, match=match):
        from_yaml(text)


def test_mixed_model_file_round_trip_and_reads_a_fit_yaml():
    """The app's 'Save mixed model' file and a mixed fit.yaml both load the same model."""
    from echemlab.config import mixed_from_yaml, mixed_to_yaml

    for model in _mixed_models():
        assert mixed_from_yaml(mixed_to_yaml(model)) == model
        cfg = FitConfig(model, fit=["ads.S.Gamma"], **MIXED_CFG_KW)
        assert mixed_from_yaml(to_yaml(cfg)) == model
    with pytest.raises(ValueError, match="no 'mixed'"):
        mixed_from_yaml(to_yaml(CFG))


def _dissolving_mixed(**kw):
    """A solid state S0 dissolving into P beside a Langmuir release of S1."""
    from echemlab import mixed
    from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
    from echemlab.mixed import Exchange, MixedModel

    sol = MechanismSpec("P", (SpeciesSpec("P", 7e-6, 0.0), SpeciesSpec("Q", 7e-6, 0.0)),
                        (ElectronTransfer("Q", "P", 0.4, 1, 1e-2),))  # fmt: skip
    lay = SurfaceModel(couples=(SurfaceCouple(E0=0.1, ks_s=5.0),), Gamma_mol_cm2=1e-9)
    xs = (Exchange(1, "Q", 0.0, 0.05), mixed.Dissolution(0, "P", 1e-2, **kw))
    return MixedModel(sol, lay, xs)


@pytest.mark.parametrize(
    "kw",
    [dict(S0_mM=5e-3), dict(S0_mM=5e-3, reprecipitate=True),
     dict(kind="ksp", Ksp=5e-7, counter_mM=100.0, nu=2)],
    ids=["solubility", "reprecipitate", "ksp"],
)  # fmt: skip
def test_mixed_dissolution_yaml_round_trip(kw):
    """A Dissolution survives fit.yaml and the mixed-model file: `kind:` picks the class,
    unset keys are not written, and its fit keys and citations come with it."""
    from echemlab.config import mixed_from_yaml, mixed_to_yaml
    from echemlab.mixed import Dissolution
    from echemlab.params import Numerics

    model = _dissolving_mixed(**kw)
    law = kw.get("kind", "solubility")
    names = ["ads.S.Gamma", "X2.k_dis", "X2.Ksp" if law == "ksp" else "X2.S0"]
    cfg = FitConfig(model, fit=names, numerics=Numerics(engine="native"), **MIXED_CFG_KW)
    assert from_yaml(to_yaml(cfg)) == cfg and "law: dissolution" in to_yaml(cfg)
    text = config.legacy_to_yaml(cfg)  # the legacy body, which every reader still loads
    assert f"kind: {law}" in text and "noyes_whitney1897" in text
    entry = text.split("kind:")[1].split("Gamma_max")[0]
    assert text.split("kind:")[0].endswith("species: P\n    ")  # the law right after
    for absent in ("null", "reprecipitate: false", *(["nu:", "Ksp"] if law != "ksp" else [])):
        assert absent not in entry, absent
    back = from_yaml(text)
    assert back == cfg and isinstance(back.chemistry.exchanges[1], Dissolution)
    assert mixed_from_yaml(mixed_to_yaml(model)) == model
    # a file without any `kind` reads Langmuir exchanges, as before
    assert "kind:" not in config.legacy_to_yaml(replace(cfg, chemistry=_mixed_models()[0]))


def test_mixed_dissolution_yaml_numpy_scalars():
    """numpy scalars that validate (ν np.int64, reprecipitate np.bool_) are
    written as plain YAML, and a numpy False is still left out."""
    import numpy as np

    from echemlab.config import mixed_from_yaml, mixed_to_yaml
    from echemlab.mixed import Dissolution, Exchange

    m = _dissolving_mixed(S0_mM=5e-3)
    salt = Dissolution(0, "P", np.float64(1e-2), None, "ksp", 5e-7, 100.0, np.int64(2),
                       np.bool_(False))  # fmt: skip
    m = replace(m, exchanges=(m.exchanges[0], salt))
    m.validate()
    text = mixed_to_yaml(m)
    assert "nu: 2" in text and "reprecipitate" not in text
    back = mixed_from_yaml(text).exchanges[1]
    assert back == replace(salt, k_dis_cm_s=1e-2, nu=2, reprecipitate=False)
    # np.longdouble stays numpy after .item(); a Langmuir exchange too
    long = replace(m, exchanges=(Exchange(1, "Q", np.longdouble(0), np.longdouble(0.05)),
                                 replace(salt, k_dis_cm_s=np.longdouble(1e-2))))  # fmt: skip
    assert mixed_from_yaml(mixed_to_yaml(long)).exchanges[0].k_des_s == 0.05


@pytest.mark.parametrize(
    "edit, match",
    [
        (lambda t: t.replace("kind: solubility", "kind: langmuir"), "not one of"),
        (lambda t: t.replace("k_dis_cm_s: 0.01", "k_dis_cm_s: false"), "must be a number"),
        (lambda t: t.replace("kind: solubility", "kind: solubility\n    k_des_s: 1.0"),
         "unknown Dissolution keys"),
        (lambda t: t.replace("S0_mM: 0.005", "S0_mM: -1.0"), "S0"),
        (lambda t: t.replace("S0_mM: 0.005", "S0_mM: 0.005\n    Ksp: 1.0e-07"),
         "Ksp and counter_mM"),
    ],
    ids=["bad-kind", "bool-k_dis", "langmuir-key", "negative-S0", "ksp-key-on-solubility"],
)  # fmt: skip
def test_mixed_dissolution_yaml_refusals(edit, match):
    """A dissolution entry fails loudly at load, naming what is wrong."""
    from echemlab.config import mixed_from_yaml

    text = config.legacy_mixed_to_yaml(_dissolving_mixed(S0_mM=5e-3))  # the legacy file
    assert "S0_mM: 0.005" in text
    with pytest.raises(ValueError, match=match):
        mixed_from_yaml(edit(text))


def test_mixed_manifest_names_the_native_solver_and_is_strict_json():
    """A mixed manifest: its own solver line, model card, parameters, no bare Infinity."""
    from echemlab.params import Numerics

    model = _parallel_mixed()  # a reversible couple: ks = inf
    man = provenance.manifest(model, MIXED_CFG_KW["electrode"], MIXED_CFG_KW["waveform"],
                              kind="simulation", numerics=Numerics(engine="native"))  # fmt: skip
    text = json.dumps(man, allow_nan=False)
    assert "echemlab.mixed" in man["solver"] and "no Soft Potato" in man["solver"]
    assert man["model"]["model"] == "mixed" and "wopschall1967" in man["model"]["cite"]
    assert man["parameters"]["mixedmodel"]["surface"]["couples"][0]["ks_s"] == "inf"
    assert man["numerics"]["engine"] == "native"
    assert list(man["cite"]) == ["echem-lab"]  # not Soft Potato's
    assert "Infinity" not in text


def test_mixed_fit_yaml_keeps_geometry_needs_a_pulse_block_and_records_the_native_engine():
    """A mixed fit.yaml for a technique but CV/LSV is refused at load, and a manifest given
    Soft Potato numerics still records the native engine mixed.simulate actually ran on.
    A non-planar mixed fit.yaml loads (mixed models run on every geometry), its electrode
    kept."""
    from echemlab.params import Numerics

    cfg = FitConfig(_parallel_mixed(), fit=["ads.S.Gamma"], **MIXED_CFG_KW)
    sphere = replace(cfg, electrode=Electrode(geometry="sphere", radius_um=5.0))
    back = from_yaml(to_yaml(sphere))
    assert back.electrode.geometry == "sphere" and back.electrode.radius_um == 5.0
    swv = to_yaml(cfg).replace("technique: CV", "technique: SWV")  # any non-CV/LSV
    with pytest.raises(ValueError, match="SWV needs its pulse block"):  # SWV is real
        from_yaml(swv)
    # a well-formed SWV (with its pulse block) loads: mixed pulse fits run
    from echemlab.params import Pulse

    pulse = Pulse(E_end=-0.3, step_V=0.01, t_pulse_s=0.02, amplitude_V=0.025)
    swv_cfg = replace(cfg, waveform=Waveform("SWV", E_start=0.3, pulse=pulse))
    assert from_yaml(to_yaml(swv_cfg)).waveform == swv_cfg.waveform
    man = provenance.manifest(cfg.chemistry, cfg.electrode, cfg.waveform, kind="simulation",
                              numerics=Numerics())  # fmt: skip
    assert man["numerics"]["engine"] == "native"
