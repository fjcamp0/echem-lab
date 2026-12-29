"""Fit cases shared by tests/test_peak_charge.py and its frozen bit-identity fixture (F5).

Each case is a small fit at R_u = 0 that F5's SweepFit fields must leave untouched: a
reversible layer with C_dl and a linear background, and a solution model with C_dl only.
`snapshot` reduces a FitOutcome to every number it reports, as float.hex strings (and a
sha256 of each array), so a comparison is exact.
"""

from __future__ import annotations

import hashlib

import numpy as np

from echemlab import background as bgm
from echemlab import engine, fit, surface
from echemlab.params import Chemistry, Electrode, Waveform
from echemlab.surface import SurfaceCouple, SurfaceModel

AREA_MM2 = 1.0
ELECTRODE = Electrode(geometry="planar", area_mm2=AREA_MM2)
LAYER = SurfaceModel(couples=(SurfaceCouple(E0=0.1),), Gamma_mol_cm2=2e-10)
LAYER_WAVE = Waveform("CV", E_start=-0.3, E_vertex=0.5, scan_rate_V_s=0.1)
CDL_F = 2e-6  # 2 µF double layer
BG_A = (3e-8, 4e-8)  # background a + b·E (A, A/V), not in the model


def layer_sweep(model: SurfaceModel = LAYER, wave: Waveform = LAYER_WAVE, cdl_F: float = CDL_F,
                bg: tuple[float, float] = BG_A, name: str = "layer") -> fit.Sweep:  # fmt: skip
    """A simulated layer CV with C_dl·dE/dt and a linear background added."""
    area = engine.electrode_area_m2(ELECTRODE)
    sim = surface.simulate(model, area, wave, points_per_volt=1000)
    i = sim.current + cdl_F * np.gradient(sim.potential, sim.time) + bg[0] + bg[1] * sim.potential
    background = bgm.Background(windows={1: ((-0.3, -0.15),), 2: ((-0.3, -0.15),)}, faradaic=1)
    return fit.Sweep(name, sim.potential, i, wave, sim.time, background=background)


def layer_fit() -> fit.FitOutcome:
    """Γ and E0′ of a reversible layer, C_dl and a linear background solved with them."""
    start = SurfaceModel(couples=(SurfaceCouple(E0=0.08),), Gamma_mol_cm2=1.5e-10)
    return fit.fit_sweeps([layer_sweep()], start, ELECTRODE, ["S.Gamma", "ET1.E0", "Cdl_uF"],
                          workers=1, resolution_check=False)  # fmt: skip


SOLUTION = Chemistry(E0=0.2, D_ox_cm2_s=1e-5, D_red_cm2_s=1e-5, c_red_mM=1.0, c_ox_mM=0.0)
SOLUTION_WAVE = Waveform("CV", E_start=0.0, E_vertex=0.45, scan_rate_V_s=0.1)


def solution_fit() -> fit.FitOutcome:
    """A solution model's C_dl alone (one linear round), on its own curve + C_dl·dE/dt."""
    sim = engine.run(fit.from_chemistry(SOLUTION), ELECTRODE, SOLUTION_WAVE)
    i = sim.current + CDL_F * np.gradient(sim.potential, sim.time)
    sweep = fit.Sweep("solution", sim.potential, i, SOLUTION_WAVE, sim.time)
    return fit.fit_sweeps([sweep], SOLUTION, ELECTRODE, ["Cdl_uF"], workers=1,
                          resolution_check=False)  # fmt: skip


def _hex(x) -> str | None:
    return None if x is None else float(x).hex()


def _sha(a) -> str | None:
    return (
        None if a is None else hashlib.sha256(np.ascontiguousarray(a, float).tobytes()).hexdigest()
    )


def snapshot(out: fit.FitOutcome) -> dict:
    """What a FitOutcome reports that F5 could touch: values, σ, quality, counts, message,
    warnings, correlation, and per sweep its scalars and the sha256 of its arrays (the
    model card, capacitance, resistance and convergence records are not frozen)."""
    sweeps = []
    for sf in out.sweeps:
        sweeps.append({
            "cdl_uF": _hex(sf.cdl_uF), "cdl_err_uF": _hex(sf.cdl_err_uF),
            "rmse_A": _hex(sf.rmse_A), "r2": _hex(sf.r2), "n_points": sf.n_points,
            "simulated_A": _sha(sf.simulated_A), "measured_A": _sha(sf.measured_A),
            "background_A": _sha(sf.background_A),
            "background_coef": {k: _hex(v) for k, v in (sf.background_coef or {}).items()},
            "potential": _sha(sf.potential), "fitted": _sha(sf.fitted),
            "segment": _sha(sf.segment), "scan_rate_V_s": _hex(sf.scan_rate_V_s),
            "cpe_Q_uF": _hex(sf.cpe_Q_uF), "cpe_Q_err_uF": _hex(sf.cpe_Q_err_uF),
        })  # fmt: skip
    return {
        "values": {k: _hex(v) for k, v in out.values.items()},
        "errors": {k: _hex(v) for k, v in out.errors.items()},
        "rmse_A": _hex(out.rmse_A), "r2": _hex(out.r2), "n_evaluations": out.n_evaluations,
        "n_points": out.n_points, "success": out.success, "message": out.message,
        "warnings": list(out.warnings),
        "correlation": None if out.correlation is None else {
            k: {j: _hex(x) for j, x in row.items()} for k, row in out.correlation.items()},
        "simulated_current": _sha(out.simulated_current),
        "sweeps": sweeps,
    }  # fmt: skip
