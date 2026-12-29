"""Multi-cycle CV files in the batch fitter: cycle counting, `cycles: all | each | k`.

Self-consistency: a layer simulated over N cycles is fitted back in each mode and gives its
parameters; a steady-state layer gives equal rows with `each`; a one-cycle file is fitted
exactly as without cycle cutting, in every mode; a CPE fitted on a cut cycle keeps the
earlier cycles' memory (closed form: the cut column equals the whole programme's column,
shifted).
"""

import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from echemlab import background as bgm
from echemlab import batch, config, deltaep, fit, io, surface
from echemlab.config import FitConfig, ReadSpec, from_yaml, to_yaml
from echemlab.params import Electrode, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

AREA_M2 = 1e-6
TRUTH = SurfaceModel(couples=(SurfaceCouple(E0=0.12, ks_s=3.0, alpha=0.5),), Gamma_mol_cm2=2e-10)
CFG = FitConfig(
    chemistry=replace(
        TRUTH, couples=(SurfaceCouple(E0=0.08, ks_s=10.0, alpha=0.5),), Gamma_mol_cm2=1.4e-10
    ),
    electrode=Electrode(area_mm2=1.0),
    waveform=Waveform(technique="CV"),
    fit=["S.Gamma", "ET1.E0", "ET1.ks", "Cdl_uF"],
    max_iterations=60,
    read=ReadSpec(potential=0, current=1, time=2, current_unit="A", pattern="*.txt"),
    bounds={"ET1.ks": (0.1, 100.0)},
)
CDL_F = 2e-6
# Without C_dl: a cut puts np.gradient's one-sided ends where the synthetic charging current
# was central, which moves C_dl and, through their correlation, Γ by a few 0.1 % (checked:
# without C_dl every cycle gives Γ, E0' and ks to round-off). The cut tests use this one.
CFG_FARADAIC = replace(CFG, fit=["S.Gamma", "ET1.E0", "ET1.ks"])


def _wave(cycles: int, three: bool = False, rate: float = 0.5) -> Waveform:
    """−0.4 → 0.6 → −0.4 V (or −0.2 → 0.6 → −0.4 → −0.2 V), `cycles` times."""
    if three:
        return Waveform("CV", -0.2, 0.6, rate, cycles, E_vertex2=-0.4)
    return Waveform("CV", -0.4, 0.6, rate, cycles)


def _layer(wave: Waveform, cpe: tuple[float, float] | None = None, cdl: bool = True):
    """(E, i, t) of the layer over the whole programme, with C_dl, a CPE (Q, α) or neither."""
    s = surface.simulate(TRUTH, AREA_M2, wave, points_per_volt=400)
    if not cdl:
        i = s.current
    elif cpe is None:
        i = s.current + CDL_F * np.gradient(s.potential, s.time)
    else:
        i = s.current + bgm.cpe_current(wave, s.time, *cpe)
    return s.potential, i, s.time


def _write(path: Path, E, i, t) -> None:
    """A text export: potential (V), current (A), time (s)."""
    rows = "\n".join(f"{e:.9f}, {c:.10e}, {x:.10e}" for e, c, x in zip(E, i, t))
    path.write_text(f"Potential/V, Current/A, Time/s\n{rows}\n", encoding="utf-8")


def _run(tmp_path: Path, files: dict, cfg: FitConfig):
    """Write the files (name: (E, i, t)) and fit the folder with cfg."""
    data = tmp_path / "data"
    data.mkdir(exist_ok=True)
    for name, arrays in files.items():
        _write(data / name, *arrays)
    return batch.run(data, to_yaml(cfg), tmp_path / f"out_{cfg.cycles}", workers=1)


# ---- counting cycles --------------------------------------------------------------------


@pytest.mark.parametrize("three", [False, True])
def test_cycles_are_counted_on_the_recorded_potential(three):
    """N complete cycles, each closed at E_start; a rest at the start, 0.5 mV of noise and
    a sampled vertex change nothing; a stopped last cycle is left out and said."""
    wave = _wave(3, three)
    E = surface.simulate(TRUTH, AREA_M2, wave, points_per_volt=400).potential
    per = E.size // 3
    bounds, note = batch.count_cycles(E)
    assert len(bounds) == 3 and note == ""
    assert bounds[0][0] == 0 and bounds[-1][1] == E.size - 1
    assert all(b[1] == c[0] for b, c in zip(bounds, bounds[1:]))  # they share a sample
    assert [abs(E[b] - wave.E_start) for _, b in bounds] == pytest.approx([0, 0, 0], abs=3e-3)
    assert [b - a for a, b in bounds] == pytest.approx([per] * 3, abs=2)

    rest = np.r_[np.full(25, E[0]), E]  # 25 samples held at E_start before the sweep
    held = batch.count_cycles(rest)[0]
    assert len(held) == 3 and held[0][0] == 25  # cycle 1 starts where the sweep does
    noisy = E + 5e-4 * np.random.default_rng(0).standard_normal(E.size)
    bounds = batch.count_cycles(noisy)[0]
    assert len(bounds) == 3 and bounds[0][0] <= 2  # no hold: the sweep starts at once
    # a noisy 200-sample hold: cycle 1 starts within a step of its end,
    # not at the hold's lowest noisy sample
    rng = np.random.default_rng(0)
    held = np.r_[np.full(200, E[0]), E] + 5e-4 * rng.standard_normal(E.size + 200)
    bounds = batch.count_cycles(held)[0]
    assert len(bounds) == 3 and abs(bounds[0][0] - 200) <= 1

    cut = E[: int(2.6 * per)]  # stopped in cycle 3
    bounds, note = batch.count_cycles(cut)
    assert len(bounds) == 2 and note == "cycle 3 stops before it ends: left out"


def test_a_changed_programme_and_files_without_cycles():
    """A cycle turning elsewhere ends the count, said; one cycle is one; an LSV-like sweep
    and an empty curve hold none."""
    E1 = surface.simulate(TRUTH, AREA_M2, _wave(1), points_per_volt=400).potential
    E2 = surface.simulate(TRUTH, AREA_M2, replace(_wave(1), E_vertex=0.5),
                          points_per_volt=400).potential  # fmt: skip
    bounds, note = batch.count_cycles(np.r_[E1, E1[1:], E2[1:]])
    assert len(bounds) == 2
    assert note.startswith("cycle 3 turns at 0.500 V, not at the first cycle's 0.600 V")
    assert batch.count_cycles(E1) == ([(0, E1.size - 1)], "")
    half = E1[: E1.size // 2 + 1]
    assert batch.count_cycles(half)[0] == []
    assert batch.count_cycles(np.array([0.1])) == ([], "")
    assert deltaep.cycle_bounds(half, -0.4, 0.6)[1] == "cycle 1 stops before it ends: left out"


# ---- fit.yaml -----------------------------------------------------------------------------


def test_fit_yaml_cycles_round_trip_and_old_files_read_as_all():
    """`cycles` writes only when not `all`; every value reads back; bad ones are refused."""
    text = to_yaml(CFG)
    assert "\ncycles:" not in text and from_yaml(text).cycles == "all"
    for value in ("each", 3):
        cfg = replace(CFG, cycles=value)
        assert f"cycles: {value}\n" in to_yaml(cfg)
        assert from_yaml(to_yaml(cfg)) == cfg
    assert from_yaml(text + "cycles: Each\n").cycles == "each"
    for bad in ("0", "true", "some", "1.5", "[1, 2]"):
        with pytest.raises(ValueError, match="cycles is `all`, `each` or a cycle number"):
            from_yaml(text + f"cycles: {bad}\n")
    lsv = replace(CFG, waveform=Waveform(technique="LSV"))
    with pytest.raises(ValueError, match="applies to a CV fit only"):
        from_yaml(to_yaml(lsv) + "cycles: each\n")
    assert from_yaml(to_yaml(lsv)).cycles == "all"


# ---- fitting -----------------------------------------------------------------------------


@pytest.mark.slow
def test_each_mode_on_a_steady_layer_gives_equal_rows_and_all_recovers_it(tmp_path):
    """A 3-cycle layer: `all` is one fit over three simulated cycles (Γ, E0', ks and C_dl to
    0.1 %); without C_dl (CFG_FARADAIC), `each` gives three equal rows and `cycles: 2` the
    second of them, all at the truth to 1e-6."""
    files = {"layer.txt": _layer(_wave(3))}
    truth = {"S.Gamma": 2e-10, "ET1.E0": 0.12, "ET1.ks": 3.0, "Cdl_uF": 2.0}

    out, table = _run(tmp_path, files, CFG)
    assert table["status"].tolist() == ["ok"], table["message"].tolist()
    row = table.iloc[0]
    assert row["cycles_in_file"] == 3 and "cycle" not in table
    for k, v in truth.items():
        assert row[k] / v == pytest.approx(1.0, abs=1e-3), k
    man = json.loads((out / "manifests" / "layer.json").read_text(encoding="utf-8"))
    assert man["parameters"]["waveform"]["n_cycles"] == 3
    assert man["fit"]["cycles"] == {"mode": "all", "in_file": 3, "note": ""}

    files = {"layer.txt": _layer(_wave(3), cdl=False)}
    truth.pop("Cdl_uF")
    out, each = _run(tmp_path, files, replace(CFG_FARADAIC, cycles="each"))
    assert each["cycle"].tolist() == [1, 2, 3] and (each["status"] == "ok").all()
    assert (each["cycles_in_file"] == 3).all()
    for k, v in truth.items():
        assert (each[k] / v).tolist() == pytest.approx([1.0] * 3, abs=1e-6), k
    assert sorted(p.name for p in (out / "manifests").iterdir()) == [
        f"layer__c0{k}.json" for k in (1, 2, 3)
    ]
    man = json.loads((out / "manifests" / "layer__c02.json").read_text(encoding="utf-8"))
    assert man["parameters"]["waveform"]["n_cycles"] == 1 and man["fit"]["cycles"]["fitted"] == 2
    assert "rest_samples_dropped" not in man["fit"]["cycles"]  # no hold in this file

    _, one = _run(tmp_path, files, replace(CFG_FARADAIC, cycles=2))
    assert one["cycle"].tolist() == [2]
    for k in truth:
        assert one[k].iloc[0] == pytest.approx(each[k].iloc[1], rel=1e-9)


@pytest.mark.slow
def test_three_segment_cycles_are_cut_at_e_start(tmp_path):
    """−0.2 → 0.6 → −0.4 → −0.2 V twice (a programme that starts between its vertices):
    both modes fit it."""
    files = {"three.txt": _layer(_wave(2, three=True))}
    _, table = _run(tmp_path, files, CFG)
    assert table["status"].tolist() == ["ok"] and table["cycles_in_file"].tolist() == [2]
    assert table["S.Gamma"].iloc[0] / 2e-10 == pytest.approx(1.0, abs=1e-3)
    _, each = _run(tmp_path, files, replace(CFG, cycles="each"))
    assert (each["status"] == "ok").all() and each["cycle"].tolist() == [1, 2]
    # the cut lands on the sample nearest E_start, so cycle 2 starts up to a step late
    assert (each["S.Gamma"] / 2e-10).tolist() == pytest.approx([1.0] * 2, abs=5e-3)
    assert each["ET1.E0"].tolist() == pytest.approx([0.12] * 2, abs=1e-3)


@pytest.mark.slow
def test_a_one_cycle_file_is_fitted_as_before_in_every_mode(tmp_path):
    """One cycle: `all`, `each` and `cycles: 1` give the same numbers as the old path
    (n_cycles = 1, the whole file), and `cycles: 2` is an error row saying why."""
    E, i, t = _layer(_wave(1))
    files = {"one.txt": (E, i, t)}
    _, base = _run(tmp_path, files, CFG)
    keys = ["S.Gamma", "ET1.E0", "ET1.ks", "Cdl_uF", "r2"]
    # the path without cycle cutting, written out: the whole file, one cycle of the
    # detected programme
    E, i, t = batch._read(tmp_path / "data" / "one.txt", CFG)[1:4]  # as the file holds them
    old_wave = Waveform("CV", *io.sweep_vertices(E)[:2], base["scan_rate_V_s"].iloc[0], 1)
    old = fit.fit_sweeps([fit.Sweep("one.txt", E, i, old_wave, t)], CFG.chemistry,
                         CFG.electrode, CFG.fit, max_evaluations=CFG.max_iterations,
                         workers=1, limits=CFG.bounds)  # fmt: skip
    expected = {**old.values, "Cdl_uF": old.sweeps[0].cdl_uF, "r2": old.r2}
    for k in keys:
        assert base[k].iloc[0] == pytest.approx(expected[k], rel=1e-12), k
    for mode in ("each", 1):
        _, table = _run(tmp_path, files, replace(CFG, cycles=mode))
        assert table[keys].to_numpy().tolist() == base[keys].to_numpy().tolist()
        assert table["cycle"].tolist() == [1]
    _, bad = _run(tmp_path, files, replace(CFG, cycles=2))
    assert bad["status"].tolist() == ["error"]
    assert "no cycle 2: the file holds 1 complete cycle(s)" in bad["message"].iloc[0]


@pytest.mark.slow
def test_a_rest_before_the_first_cycle_is_dropped_in_every_mode(tmp_path):
    """A 1 s hold at E_start with recorded times: the programme has no hold,
    so `all` and cycle 1 start at the sweep; the last cycle is kept whole."""
    E, i, t = _layer(_wave(2))
    dt = t[1] - t[0]
    n = int(round(1.0 / dt))
    held = (np.r_[np.full(n, E[0]), E], np.r_[np.full(n, i[0]), i],
            np.r_[np.arange(n) * dt, t + n * dt])  # fmt: skip
    out, table = _run(tmp_path, {"held.txt": held}, CFG)
    row = table.iloc[0]
    assert row["status"] == "ok" and row["cycles_in_file"] == 2
    assert row["S.Gamma"] / 2e-10 == pytest.approx(1.0, abs=1e-3)
    assert row["ET1.E0"] == pytest.approx(0.12, abs=1e-4)
    man = json.loads((out / "manifests" / "held.json").read_text(encoding="utf-8"))
    assert man["fit"]["cycles"]["rest_samples_dropped"] == n
    assert man["data"][0]["n_points_fitted"] == E.size


@pytest.mark.slow
def test_a_stopped_last_cycle_is_left_out_and_said(tmp_path):
    """2.5 cycles: `all` simulates two and says the third was left out."""
    E, i, t = _layer(_wave(3), cdl=False)
    keep = slice(0, int(E.size * 2.5 / 3))
    _, table = _run(tmp_path, {"cut.txt": (E[keep], i[keep], t[keep])}, CFG_FARADAIC)
    row = table.iloc[0]
    assert row["status"] == "ok" and row["cycles_in_file"] == 2
    assert "cycle 3 stops before it ends: left out" in row["warnings"]
    assert row["S.Gamma"] / 2e-10 == pytest.approx(1.0, abs=1e-6)


# ---- the CPE keeps the memory of the cycles before a cut ---------------------------------


@pytest.mark.parametrize("three", [False, True])
def test_cpe_column_of_a_cut_cycle_is_the_whole_programmes(three):
    """Closed form: ψ_α of cycle k cut from the file (cycles_before = k − 1, t from 0)
    equals ψ_α of the whole programme over cycle k, to round-off (α = 1 included);
    without the history it does not (the earlier cycles' memory is what cycles_before
    carries)."""
    whole = _wave(3, three)
    one = replace(whole, n_cycles=1)
    T = surface.duration(one)
    t = np.linspace(0.0, T, 801)[:-1] + T / 1600  # between knots: no sample sits on one
    for alpha in (0.6, 0.85, 1.0):
        for k in (2, 3):
            cut = bgm.cpe_column(one, t, alpha, cycles_before=k - 1)
            ref = bgm.cpe_column(whole, t + (k - 1) * T, alpha)
            assert np.abs(cut - ref).max() <= 1e-9 * np.abs(ref).max()
        if alpha < 1:
            fresh = bgm.cpe_column(one, t, alpha)
            assert np.abs(fresh - ref).max() > 1e-3 * np.abs(ref).max()
    # on the knots themselves: at α = 1 the column is the incoming programmed rate,
    # with or without history, so a sample on a reversal must not see it early
    knots = bgm.cpe_knots(one)[0]
    for k in (1, 2):
        cut = bgm.cpe_column(one, knots, 1.0, cycles_before=k)
        assert cut[1:].tolist() == bgm.cpe_column(one, knots, 1.0)[1:].tolist()


@pytest.mark.slow
def test_each_mode_recovers_a_cpe_in_every_cycle(tmp_path):
    """A 3-cycle layer under a CPE (Q = 3 µF s^(α−1), α = 0.75): `each` gets Q and α back
    in every cycle, which a column restarted at the cut would not."""
    files = {"cpe.txt": _layer(_wave(3), cpe=(3e-6, 0.75))}
    cfg = replace(CFG, fit=[*CFG.fit, "CPE.alpha"], capacitance=bgm.CPE(0.9))
    _, all_ = _run(tmp_path, files, cfg)
    assert all_["CPE_Q_uF"].tolist() == pytest.approx([3.0], rel=1e-3)
    _, each = _run(tmp_path, files, replace(cfg, cycles="each"))
    assert (each["status"] == "ok").all(), each["message"].tolist()
    assert each["CPE_Q_uF"].tolist() == pytest.approx([3.0] * 3, rel=2e-3)
    assert each["CPE.alpha"].tolist() == pytest.approx([0.75] * 3, abs=2e-3)
    assert (each["S.Gamma"] / 2e-10).tolist() == pytest.approx([1.0] * 3, abs=2e-3)


@pytest.mark.slow
def test_each_mode_on_a_session_fits_every_curve_as_its_own_cycle(tmp_path):
    """A .pssession keeps each scan as a curve of one cycle: `each` fits them all, cycle 1."""
    from test_batch import _ps_cv, _ps_session

    E, i, _ = _layer(_wave(1, rate=0.05))
    data = tmp_path / "data"
    data.mkdir()
    (data / "s.pssession").write_bytes(_ps_session([_ps_cv(E, i * 1e6, 2, E.size)]))
    cfg = replace(CFG, read=ReadSpec(pattern="*.pssession"), cycles="each")
    _, table = batch.run(data, config.to_yaml(cfg), tmp_path / "out", workers=1)
    assert (table["status"] == "ok").all(), table["message"].tolist()
    assert table["cycle"].tolist() == [1, 1] and table["cycles_in_file"].tolist() == [1, 1]
    assert (table["S.Gamma"] / 2e-10).tolist() == pytest.approx([1.0] * 2, abs=1e-2)
