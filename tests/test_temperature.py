"""Temperature: a run at T enters F/RT only (Nernst, Butler–Volmer, Marcus–Hush–Chidsey,
pH slope, cycle checks), and model files keep it.

The engine tests use an exact similarity: the dimensionless problem depends on E through
f·(E − E⁰), on the sweep through f·v and on λ through f·λ. Scaling every potential, the
scan rate and λ by r = T₂/T₁ leaves it unchanged, so the run at T₂ must return the run
at T₁'s current at the same times. Any F/RT left at 25 °C in a law, an initial
equilibrium, a lumped E⁰ or a cycle check breaks the identity.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from echemlab import engine, mixed
from echemlab.config import mixed_from_yaml, mixed_to_yaml
from echemlab.mechanism import TEMPLATES, MechanismSpec, f_at, from_chemistry
from echemlab.model_file import network_from_yaml, network_to_yaml, to_model, translate
from echemlab.params import Chemistry, Electrode, Waveform

T1, T2 = 298.15, 338.15
R = T2 / T1
WAVE = Waveform(technique="CV", E_start=0.4, E_vertex=-0.6, scan_rate_V_s=0.1)
T_EVAL = np.linspace(0.0, 2 * (0.4 + 0.6) / 0.1, 801)[1:]


def _scaled_spec(spec: MechanismSpec, r: float, T_K: float) -> MechanismSpec:
    """The spec at T_K with every E⁰ and λ scaled by r (the similarity above)."""
    transfers = tuple(
        replace(t, E0=t.E0 * r, lambda_eV=None if t.lambda_eV is None else t.lambda_eV * r)
        for t in spec.transfers
    )
    return replace(spec, transfers=transfers, T_K=T_K)


def _scaled_wave(wave: Waveform, r: float) -> Waveform:
    """The sweep with its potentials and scan rate scaled by r: same times, same f·E."""
    return replace(
        wave, E_start=wave.E_start * r, E_vertex=wave.E_vertex * r,
        scan_rate_V_s=wave.scan_rate_V_s * r,
    )  # fmt: skip


def _assert_same_current(a, b, rtol: float = 1e-6) -> None:
    """Two runs' currents agree to rtol of the larger peak."""
    ia, ib = np.asarray(a.current), np.asarray(b.current)
    scale = max(np.abs(ia).max(), np.abs(ib).max())
    assert np.abs(ia - ib).max() <= rtol * scale


@pytest.mark.parametrize("kinetics", ["nernst", "butler_volmer", "marcus"])
def test_simple_couple_is_similar_at_two_temperatures(kinetics):
    """E, quasi-reversible BV and MHC: the scaled run at T₂ repeats the run at T₁."""
    chem = Chemistry(E0=-0.1, kinetics=kinetics, k0_cm_s=5e-3, lambda_eV=0.8)
    cold = from_chemistry(chem)
    hot = _scaled_spec(cold, R, T2)
    el = Electrode()
    a = engine.run(cold, el, WAVE, t_eval=T_EVAL)
    b = engine.run(hot, el, _scaled_wave(WAVE, R), t_eval=T_EVAL)
    _assert_same_current(a, b)


@pytest.mark.parametrize("name", ["ECE", "EE", "Square scheme (1e⁻/1H⁺)"])
def test_mechanisms_are_similar_at_two_temperatures(name):
    """Routed Nernst couples, a chemical step, and a square scheme whose pKa comes from
    its cycle (ln K of an E⁰ is n·f·E⁰) and whose bulk splits by pH."""
    cold = TEMPLATES[name]()
    hot = _scaled_spec(cold, R, T2)
    el = Electrode()
    a = engine.run(cold, el, WAVE, t_eval=T_EVAL)
    b = engine.run(hot, el, _scaled_wave(WAVE, R), t_eval=T_EVAL)
    _assert_same_current(a, b)


def test_proton_coupled_transfer_moves_by_the_slope_at_its_temperature():
    """E⁰ at the run's pH moves by ln10·RT/F per pH unit (59.16 mV at 25 °C)."""
    spec = TEMPLATES["Dopamine (2e⁻/2H⁺, cyclization)"]()
    for T in (T1, T2):
        at = replace(spec, T_K=T)
        e7 = at.at_pH(7.0).transfers[0].E0
        e8 = at.at_pH(8.0).transfers[0].E0
        assert e7 - e8 == pytest.approx(math.log(10) / f_at(T), rel=1e-12)  # 2e⁻/2H⁺: m/n = 1


def test_reversible_peak_current_scales_as_one_over_root_T():
    """Randles–Ševčík at fixed v: |i_p| ∝ T^-½, and the engine follows it."""
    el = Electrode()
    peaks = []
    for T in (T1, T2):
        res = engine.run(from_chemistry(Chemistry(T_K=T)), el, WAVE)
        peaks.append(np.abs(np.asarray(res.current)).max())
    assert peaks[1] / peaks[0] == pytest.approx(math.sqrt(T1 / T2), rel=2e-3)


def test_mixed_model_shares_one_temperature():
    """A layer and a solution at different T are refused; at one T the scaled mixed run
    repeats the run at 25 °C."""
    cold = mixed.med_model(E0_1=0.2, Gamma0_mol_cm2=1e-10, Gamma_max_mol_cm2=2e-10)
    with pytest.raises(ValueError, match="share one temperature"):
        replace(cold, surface=replace(cold.surface, T_K=T2)).validate()
    lay = cold.surface
    hot_lay = replace(lay, T_K=T2, couples=tuple(replace(c, E0=c.E0 * R) for c in lay.couples))
    hot = replace(cold, solution=_scaled_spec(cold.solution, R, T2), surface=hot_lay)
    hot.validate()
    wave = Waveform(technique="CV", E_start=-0.2, E_vertex=0.8, scan_rate_V_s=0.1)
    t_eval = np.linspace(0.0, 20.0, 401)[1:]
    el = Electrode()
    a = mixed.simulate(cold, el, wave, t_eval=t_eval)
    b = mixed.simulate(hot, el, _scaled_wave(wave, R), t_eval=t_eval)
    _assert_same_current(a, b, rtol=1e-5)


def test_temperature_must_be_positive():
    """T ≤ 0 or NaN is refused by the simple form and by a mechanism."""
    with pytest.raises(ValueError, match="T must be"):
        Chemistry(T_K=0.0).validate()
    spec = replace(TEMPLATES["EE"](), T_K=math.nan)
    assert any(p.startswith("T must be") for p in spec.problems())


def _round_trip(model):
    """A model written as a network file and read back."""
    return to_model(network_from_yaml(network_to_yaml(translate(model))))


def test_model_files_keep_the_temperature():
    """A mechanism and a simple couple away from 25 °C write T_K and read it back; at
    25 °C the file has no T_K, so files written before read as they did."""
    spec = replace(TEMPLATES["ECE"](), T_K=T2)
    assert _round_trip(spec).T_K == T2
    assert "T_K" not in network_to_yaml(translate(TEMPLATES["ECE"]()))
    chem = Chemistry(kinetics="butler_volmer", T_K=T2)
    back = _round_trip(chem)
    assert isinstance(back, Chemistry) and back.T_K == T2


def test_mixed_yaml_gives_the_temperature_once():
    """fit.yaml's mixed model writes T_K on the layer only; the solution reads it back."""
    m = mixed.med_model(E0_1=0.2, Gamma0_mol_cm2=1e-10, Gamma_max_mol_cm2=2e-10)
    m = replace(m, solution=replace(m.solution, T_K=T2), surface=replace(m.surface, T_K=T2))
    back = mixed_from_yaml(mixed_to_yaml(m))
    assert back.solution.T_K == T2 and back.surface.T_K == T2


# ------------------------------------------------- paths that once stayed at 25 °C
def test_a_network_file_carries_its_temperature():
    """A model at T translates and reads back as itself (the inverse check compares the
    networks, T included), and a network read from YAML holds the file's T_K, so ln K of
    an E⁰ is n·f(T)·E⁰."""
    chem = Chemistry(kinetics="butler_volmer", T_K=350.0)
    assert to_model(translate(from_chemistry(chem))).T_K == 350.0
    nf = network_from_yaml(network_to_yaml(translate(from_chemistry(chem))))
    assert nf.network.T_K == 350.0
    assert nf.network.f == pytest.approx(f_at(350.0))


def test_rate_start_values_read_the_working_curve_at_the_model_temperature(monkeypatch):
    """The solution k⁰ start value reads ΔE_p at the model's T, as it converts ψ at it."""
    from echemlab import deltaep, start_values

    seen = {}

    def spy(*args, **kwargs):
        seen.update(kwargs)
        raise RuntimeError("stop")

    monkeypatch.setattr(deltaep, "estimate_solution", spy)
    model = Chemistry(kinetics="butler_volmer", T_K=330.0)
    rows = [{"file": "a", "E_half_V": 0.0, "dEp_V": 0.09, "v_Vs": 0.1}]
    with pytest.raises(RuntimeError, match="stop"):
        start_values.rate_estimates(model, rows, {"a": (0.4, -0.4, None)})
    assert seen["T_K"] == 330.0


def test_sense_checks_use_the_mechanism_temperature(monkeypatch):
    """The RHE window and the rate ceilings of the chemical-sense notes are at spec.T_K."""
    from echemlab import sense

    temps = []
    real_window, real_rates = sense._window_she, sense._rate_notes
    monkeypatch.setattr(sense, "_window_she", lambda r, p, T=298.15: temps.append(T)
                        or real_window(r, p, T))  # fmt: skip
    monkeypatch.setattr(sense, "_rate_notes", lambda w, k, pKa, T: temps.append(T)
                        or real_rates(w, k, pKa, T))  # fmt: skip
    spec = replace(TEMPLATES["Square scheme (1e⁻/1H⁺)"](), T_K=T2, reference="RHE")
    sense.mechanism_notes(spec)
    assert temps and all(t == T2 for t in temps)


def test_api_budget_counts_the_mesh_at_the_run_temperature(monkeypatch):
    """The resource check sizes the first mesh step with the spec's F/RT, as the run."""
    from echemlab import api, solution

    fs = []
    real = solution.step_first_time

    def spy(*args, **kwargs):
        fs.append(kwargs.get("f"))
        return real(*args, **kwargs)

    monkeypatch.setattr(solution, "step_first_time", spy)
    api.simulate(from_chemistry(Chemistry(T_K=T2)), WAVE, Electrode())
    assert fs and fs[0] == pytest.approx(f_at(T2))


@pytest.mark.parametrize("kinetics", ["butler_volmer", "marcus"])
def test_integral_equation_follows_the_couple_temperature(kinetics):
    """The integral-equation oracle obeys the same similarity as the engine."""
    from echemlab import integral_equation as ie

    cold = Chemistry(E0=-0.1, kinetics=kinetics, k0_cm_s=5e-3, lambda_eV=0.8)
    hot = replace(cold, E0=cold.E0 * R, lambda_eV=cold.lambda_eV * R, T_K=T2)
    el = Electrode()
    a = ie.current(cold, el, WAVE, T_EVAL, n_steps=800)
    b = ie.current(hot, el, _scaled_wave(WAVE, R), T_EVAL, n_steps=800)
    assert np.abs(a - b).max() <= 1e-9 * np.abs(a).max()
