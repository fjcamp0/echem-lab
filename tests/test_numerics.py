"""Accuracy presets and the convergence check (params.Numerics, echemlab.convergence)."""

import json
import math
from dataclasses import replace

import pytest

from echemlab import convergence, engine, provenance
from echemlab.config import FitConfig, ReadSpec, from_yaml, to_yaml
from echemlab.params import (
    NUMERICS_PRESETS,
    RTOL_FLOOR,
    Chemistry,
    Electrode,
    Numerics,
    Waveform,
)
from echemlab.surface import SurfaceCouple, SurfaceModel

F_RT = 96485.33212 / (8.314462618 * 298.15)
# The wide-window case of engine.SOLVER_RTOL: n·E = ±1 V, ψ = 10, ΔE_p ≈ 59.85 mV.
WIDE_CHEM = Chemistry(
    D_ox_cm2_s=1e-5,
    D_red_cm2_s=1e-5,
    kinetics="butler_volmer",
    k0_cm_s=10 * math.sqrt(math.pi * 1e-5 * F_RT * 1.0),
)
WIDE_WAVE = Waveform(E_start=1.0, E_vertex=-1.0, scan_rate_V_s=1.0)
EL = Electrode(area_mm2=1.0)


def _check(numerics: Numerics, run=None):
    """The convergence check of the wide-window case on `run` (engine.run by default)."""
    run = run or engine.run
    return convergence.check(
        lambda n: run(WIDE_CHEM, EL, WIDE_WAVE, numerics=n), numerics, WIDE_WAVE,
        "nicholson",
    )  # fmt: skip


@pytest.mark.slow
def test_check_flags_fast_and_passes_normal_and_strict(softpotato_live):
    """Fast (rtol 1e-6) breaks Soft Potato's reverse wave here; the check must say so, and
    must not cry wolf at Normal or Strict. It skips without the extra (the native core
    does not break this wave at Fast); the check's verdict logic is pinned without it in
    test_convergence_verdict_logic_lost_peak_and_finest_limits."""

    def soft(name):
        return NUMERICS_PRESETS[name]

    def run(*args, **kw):
        return softpotato_live.run(*args, **kw)

    fast = _check(soft("Fast"), run)
    assert not convergence.converged(fast)
    dep = fast.set_index("quantity").loc["ΔE_p (V)"]
    assert abs(dep["change"]) > 10  # mV: 1.0 against 59.85
    assert convergence.converged(_check(soft("Normal"), run))
    assert convergence.converged(_check(soft("Strict"), run))


@pytest.mark.slow
def test_presets_agree_where_converged():
    """Normal and Strict give the same ΔE_p to 0.02 mV; refined() stays at the floor."""
    from echemlab import series

    reads = {}
    for name in ("Normal", "Strict"):
        sim = engine.run(WIDE_CHEM, EL, WIDE_WAVE, numerics=NUMERICS_PRESETS[name])
        reads[name] = series.peaks(sim.time, sim.potential, sim.current, WIDE_WAVE,
                                   "nicholson")["dEp_V"]  # fmt: skip
    assert reads["Normal"] == pytest.approx(0.05985, abs=2e-4)
    assert reads["Strict"] == pytest.approx(reads["Normal"], abs=2e-5)
    assert NUMERICS_PRESETS["Strict"].refined().rtol == RTOL_FLOOR
    assert Numerics(mesh_refine=8).refined().mesh_refine == 8


def test_mesh_refine_on_default_and_capped_meshes(softpotato_live):
    """mesh_refine reaches both mesh branches of Soft Potato's mesh shim: its default and
    the capped one (the shim lives in tests/softpotato_live.py)."""
    from echemlab.engine import as_spec

    _mesh_kwargs = softpotato_live._mesh_kwargs

    spec = as_spec(Chemistry())
    assert _mesh_kwargs(spec, Electrode()) is None
    assert _mesh_kwargs(spec, Electrode(), Numerics(mesh_refine=2)) == {
        "n_points": 200, "gamma": pytest.approx(1.025)}  # fmt: skip
    sphere = Electrode(geometry="sphere", radius_um=5.0)
    base, fine = _mesh_kwargs(spec, sphere), _mesh_kwargs(spec, sphere, Numerics(mesh_refine=2))
    assert fine["dx_min"] == pytest.approx(base["dx_min"] / 2)
    assert fine["gamma"] - 1 == pytest.approx((base["gamma"] - 1) / 2)


def test_numerics_validation():
    """Out-of-range numerics fail loudly, before a long run."""
    for bad in (Numerics(rtol=1e-12), Numerics(rtol=float("nan")), Numerics(rtol=1.0),
                Numerics(mesh_refine=0.5), Numerics(mesh_refine=float("inf"))):  # fmt: skip
        with pytest.raises(ValueError):
            bad.validate()
    with pytest.raises(ValueError, match="round-off"):
        engine.run(Chemistry(), EL, Waveform(), numerics=Numerics(rtol=1e-11))


def test_numerics_travel_in_fit_yaml_and_manifests():
    """fit.yaml keeps the numerics (raw values allowed there); manifests name the preset."""
    cfg = FitConfig(
        chemistry=Chemistry(kinetics="butler_volmer"),
        electrode=Electrode(),
        waveform=Waveform(),
        fit=["k0_cm_s"],
        read=ReadSpec(),
        numerics=NUMERICS_PRESETS["Strict"],
    )
    text = to_yaml(cfg)
    assert "numerics:" in text and "rtol: 1.0e-10" in text
    assert from_yaml(text).numerics == NUMERICS_PRESETS["Strict"]
    custom = from_yaml(text.replace("rtol: 1.0e-10", "rtol: 3.0e-9"))
    assert custom.numerics.rtol == 3e-9
    with pytest.raises(ValueError, match="round-off"):
        from_yaml(text.replace("rtol: 1.0e-10", "rtol: 1.0e-13"))
    # A file written before numerics existed reads as Normal.
    dropped = ("numerics:", "  rtol:", "  mesh_refine:", "  engine:")
    old = "\n".join(line for line in text.splitlines() if not line.startswith(dropped))
    assert from_yaml(old).numerics == Numerics()

    man = provenance.manifest(Chemistry(), Electrode(), Waveform(), kind="simulation",
                              numerics=NUMERICS_PRESETS["Fast"])  # fmt: skip
    assert man["numerics"] == {
        "preset": "Fast",
        "rtol": 1e-6,
        "mesh_refine": 1.0,
        "engine": "native",  # "auto" resolved: the core runs this model
        "engine_requested": "auto",
        # no check of these inputs, said rather than left out
        "convergence": {"checked": False, "reason": convergence.NOT_RUN},
    }
    json.dumps(man)
    assert (
        provenance.manifest(
            replace(cfg, numerics=Numerics(rtol=3e-9)).chemistry,
            Electrode(),
            Waveform(),
            kind="simulation",
            numerics=Numerics(rtol=3e-9),
        )["numerics"]["preset"]
        == "custom"
    )
    # The surface module has its own integrator: no numerics written or recorded, only
    # the convergence block saying it is not covered
    layer = SurfaceModel(couples=(SurfaceCouple(),))
    assert "numerics" not in to_yaml(replace(cfg, chemistry=layer, fit=["S.Gamma"]))
    assert list(
        provenance.manifest(layer, Electrode(), Waveform(), kind="simulation",
                            numerics=Numerics())["numerics"]
    ) == ["convergence"]  # fmt: skip


def test_convergence_verdict_logic_lost_peak_and_finest_limits():
    """A peak lost in the finer run is not converged; a run at both limits
    cannot be checked against itself."""
    import numpy as np

    row = convergence._row("E_p forward (V)", 0.1, math.nan, potential=True)
    assert row["converged"] is False
    assert convergence._row("x", math.nan, math.nan, potential=True)["converged"] is None
    finest = Numerics(rtol=RTOL_FLOOR, mesh_refine=8)
    with pytest.raises(ValueError, match="finest"):
        convergence.check(lambda n: None, finest, WIDE_WAVE, "nicholson")
    table = convergence.pd.DataFrame([row, dict(converged=True)])
    assert not convergence.converged(table)
    assert np.isnan(row["change"])


def test_atol_follows_the_preset_rtol():
    """Normal keeps its atol exactly; Fast and Strict scale it with their rtol."""
    from echemlab.engine import as_spec
    from echemlab.solution import SOLVER_ATOL_MAX, solver_atol

    for c in (1.0, 1e-3):  # mM: 1 mM bulk and 1 µM
        spec = as_spec(Chemistry(c_ox_mM=c))
        assert solver_atol(spec, NUMERICS_PRESETS["Normal"].rtol) == solver_atol(spec)
        for p in NUMERICS_PRESETS.values():
            assert solver_atol(spec, p.rtol) == min(SOLVER_ATOL_MAX, p.rtol * c)
