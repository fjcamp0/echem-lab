"""Literature cases and the EC₂ and DISP schemes of the solution menu.

Each case under examples/literature/<folder>/case.yaml is a fit.yaml (model with the
paper's values, electrode, waveform, numerics) plus a `case:` block holding the printed
targets; the tests read the targets from that file, so the numbers live in one place.
Every target was checked on the rendered PDF page:

- nicholson1965_table2: Nicholson 1965 Table II, p. 1354 (n·ΔE_p, Cd²⁺ at four v).
- olmstead1969_dimerization: Olmstead 1969 Table II, p. 263 (ρ = 0); Andrieux 1970
  pp. 160-161, 166 (pure-kinetic E_p, 0.527, 19.7 mV per decade, zone limit).
- olmstead_nicholson1969_disp: Olmstead & Nicholson 1969 Table III, p. 864 (ρ = 0), run on
  the DISP scheme of Bard 2022 §13.3.7 in its DISP2 regime.
- laviron1984_quinone: Laviron 1984 eq. 11 p. 215 and
  eqs. 18-19 p. 218 (1983 eqs. 81-82 p. 30), constants pp. 216-218; the CV midpoint
  against the closed-form E° at seven pH, three slopes per pH, the measured 0.700 V line.

Further cases, every target read on a page render:
- laviron1974_frumkin: Laviron 1974 eqs. 15-16 p. 397, 18-19 p. 398; Ψ_p, nδ
  and the shift of a Frumkin layer, the targets test_surface.py already checks.
- polcyn_shain1966_ee: Polcyn & Shain 1966 pp. 371, 373, 375 (R-R results, the
  Cu(II) peak separation); Flanagan 1978 eqs. 5 and 9 (the statistical ΔE⁰ = −(RT/F) ln 4).
- bourdillon1993_gox: Bourdillon 1993 pp. 3-6, the σ → 0 plateau λ^½ at each
  printed k₃ (Figs. 3-5 captions).
- miles_compton2000_swv_ec, _ece: Miles & Compton 2000 Figs. 3-5 and 10-12, digitised
  (J. Phys. Chem. B 104 (2000) 5331–5342); SWV on the pulse reader.

The templates' own tests: EC₂ in its pure kinetic zone, E_p −19.7 mV per decade of v
(Andrieux 1970 p. 161: "cathodically for an increase" of v; Nadjo & Savéant 1973 p. 127,
eq. 30 and Table 5, J. Electroanal. Chem. 48 (1973) 113–145); DISP in its DISP1 limit, the
limit derived in test_second_order_native for DISP1 against ECE (E_p(ECE) − (RT/2F) ln 2,
ψ_p 0.992); Nadjo & Savéant 1973 p. 135 print the DISP1 limit, ξ_p → 0.783 − ½ ln(λ/2),
which gives the same shift.
"""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest
from _drafts import blank

from echemlab import api, config, engine, literature, model_file, series, solution
from echemlab import reference as refel
from echemlab.mechanism import TEMPLATES
from echemlab.params import Chemistry, Electrode, Numerics, Waveform

CASES = literature.cases()
# The cases built on digitised figures (Miles & Compton 2000) are kept out of the public
# repository: a test or parameter that names one skips when its folder is absent.
SWV_CASES = ("miles_compton2000_swv_ec", "miles_compton2000_swv_ece")
NEEDS_SWV = pytest.mark.skipif(
    not set(SWV_CASES) <= CASES.keys(), reason="Miles & Compton cases not present"
)


def _case(key: str):
    """The parameter for case `key`, skipped when its folder is not in this checkout."""
    return pytest.param(key, marks=pytest.mark.skipif(key not in CASES, reason=f"{key} absent"))


# rows that take ≥ 5 s on a loaded machine (KT1: a very thin reaction layer)
SLOW_ROWS = {
    ("saveant_su1984_catalysis", "KT1"),
    # SWV rows with a thin reaction layer, 3-4 s alone on the native core
    ("miles_compton2000_swv_ec", "K 1 log 2.9"),
    ("miles_compton2000_swv_ec", "K 1000 log 2"),
    ("miles_compton2000_swv_ece", "log -2.9"),
    ("miles_compton2000_swv_ece", "log 2"),
    ("miles_compton2000_swv_ece", "log 2.9"),
}
ROWS = [
    pytest.param(key, t.label, marks=[pytest.mark.slow] if (key, t.label) in SLOW_ROWS else [])
    for key, case in CASES.items()
    for t in case.targets
]
# cases whose potentials are against a declared reference electrode, and which one
CITED_POTENTIALS = {"laviron1984_quinone": "SHE", "polcyn_shain1966_ee": "SCE",
                    "bourdillon1993_gox": "SCE", "young_babbitt1983_dopamine": "SCE"}  # fmt: skip
RT_F = 1.0 / solution.F_RT
F = 96485.33212


def test_every_case_folder_holds_a_case_and_a_readme():
    """One folder per case, each with case.yaml and a README naming the source; keys are
    the folder names."""
    folders = sorted(p for p in literature.CASES_DIR.iterdir() if p.is_dir())
    assert [p.name for p in folders] == list(CASES)
    for folder in folders:
        readme = (folder / "README.md").read_text(encoding="utf-8")
        case = CASES[folder.name]
        assert case.doi.split(";")[0] in readme, folder.name
        assert case.short_citation.split(",")[0].split(" ")[0] in readme, folder.name


@pytest.mark.parametrize("key", list(CASES))
def test_case_file_loads_everywhere_and_its_model_reads_back(key):
    """The same file is a fit.yaml (config.from_yaml, fit_folder.py), a model for the API
    (api.load_model), and a session-loader file (the app); the model the writer saves
    from it reads back to the very same model."""
    case = CASES[key]
    text = case.text
    cfg = config.from_yaml(text)
    assert cfg.fit and cfg.waveform == case.config.waveform
    model = api.load_model(text=text).model
    assert model == case.model
    assert config.read_session(text).kind == "fit"
    if isinstance(model, Chemistry):
        nf = model_file.translate(model)
        assert model_file.to_chemistry(model_file.network_from_yaml(
            model_file.network_to_yaml(nf))) == model  # fmt: skip
    else:
        nf = model_file.network_form(model)
        assert nf is not None, key  # written as its network: it reads back exactly
        assert model_file.to_model(model_file.network_from_yaml(
            model_file.network_to_yaml(nf))) == model  # fmt: skip
    # most cases state every potential relative to E⁰′: nothing to convert; the quinone
    # case cites potentials vs NHE, declared SHE, and converts (test_quinone_case_converts);
    # the EE and GOx cases are vs SCE, as their papers print them
    if key in CITED_POTENTIALS:
        assert model.reference == CITED_POTENTIALS[key]
        return
    assert not getattr(model, "reference", None)
    assert literature.rebased(case, refel.named("SCE")) == (case.config, None)


@pytest.mark.parametrize("key, label", ROWS)
def test_case_reproduces_its_printed_row(key, label):
    """Each printed row within the case's own tolerance (case.yaml, with the reasons
    it states): the paper's number, the simulated one and the difference are printed."""
    case = CASES[key]
    rows, _ = literature.check_target(case, case.target(label))
    for r in rows:
        print(f"{key} {label} {r.observable}: printed {r.expected:g}, simulated "
              f"{r.measured:.4f} ({r.measured - r.expected:+.4f}, tol {r.tol:g})")  # fmt: skip
    assert all(r.ok for r in rows), rows


@pytest.mark.slow
@pytest.mark.parametrize("key", [k for k, c in CASES.items() if c.slopes])
def test_case_slopes(key):
    """The slopes a case declares (EC₂: −19.72 mV per decade of v, +19.72 per decade of
    C⁰, Andrieux 1970 p. 161), from the rows they name."""
    case = CASES[key]
    labels = {s.start for s in case.slopes} | {s.end for s in case.slopes}
    measured = {lab: literature.check_target(case, case.target(lab))[1] for lab in labels}
    for slope in case.slopes:
        row = literature.check_slope(case, slope, measured)
        print(f"{key} {row.label} {row.observable}: {row.measured:+.3f} (paper {row.expected})")
        assert row.ok, row


def test_dimerization_case_carries_the_papers_k_by_loss():
    """The dimerization case's file states k₂ by loss of B (rate_convention: loss), the
    papers' convention; echem-lab reads it as the rate of reaction, k₂/2."""
    case = CASES["olmstead1969_dimerization"]
    assert "rate_convention: loss" in case.text and "C1.k: 1000.0" in case.text
    assert case.model.chemistry[0].k == 500.0


SCE_CASE = """\
schema: 2
network:
  rate_convention: IUPAC
  name: shifted
  reference: SCE
  species:
  - {name: Ox, phase: sol, D_cm2_s: 1.0e-05, amount: 1.0}
  - {name: Red, phase: sol, D_cm2_s: 1.0e-05, amount: 0.0}
  reactions:
  - {label: ET1, lhs: {Ox: 1}, rhs: {Red: 1}, electrons: 1, protons: 0, law: bv,
     params: {E0: ET1.E0}}
  values: {ET1.E0: 0.2}
waveform: {technique: CV, E_start: 0.5, E_vertex: -0.1, scan_rate_V_s: 0.1}
fit: [ET1.E0]
case:
  key: sce
  type: E
  title: t
  caption: c
  citation: x
  source: y
  tolerance: {Ep_mV: 1}
  targets: [{label: a, expect: {Ep_mV: -28.5}}]
"""


def test_a_case_with_cited_potentials_loads_converted():
    """Potentials declared against SCE load converted into the working reference,
    the model's E⁰ and the waveform's potentials by the same offset; against SCE itself,
    unchanged."""
    case = literature.read_case(SCE_CASE)
    she = refel.named("SHE")
    delta = refel.offset("SCE") - refel.offset(she)
    cfg, note = literature.rebased(case, she)
    assert cfg.chemistry.transfers[0].E0 == pytest.approx(0.2 + delta)
    assert cfg.waveform.E_start == pytest.approx(0.5 + delta)
    assert cfg.waveform.E_vertex == pytest.approx(-0.1 + delta)
    assert cfg.chemistry.reference == "SHE" and "waveform moved" in note
    same, note = literature.rebased(case, refel.named("SCE"))
    assert same.waveform == case.config.waveform and note is None


def test_case_block_errors_are_named():
    """A malformed block fails with its field named; config.from_yaml skips the block."""
    with pytest.raises(ValueError, match="no 'case' block"):
        literature.read_case(SCE_CASE.split("case:")[0])
    bad = SCE_CASE.replace("expect: {Ep_mV: -28.5}", "expect: {E_p: -28.5}")
    with pytest.raises(ValueError, match="observables"):
        literature.read_case(bad)
    with pytest.raises(ValueError, match="missing"):
        literature.read_case(SCE_CASE.replace("  citation: x\n", ""))
    with pytest.raises(ValueError, match="missing"):
        literature.read_case(SCE_CASE.replace("  type: E\n", ""))
    with pytest.raises(ValueError, match="type must be one of"):
        literature.read_case(SCE_CASE.replace("  type: E\n", "  type: ECE\n"))
    case = literature.read_case(SCE_CASE)
    assert (case.entry, case.year) == ("E — t", 0)  # no label: the title; no "(YYYY)"
    assert config.from_yaml(SCE_CASE).fit == ["ET1.E0"]


# the selector's order: solution, surface, mixed; by type
# in literature.TYPES order, then year
SELECTOR = [
    "E — Nicholson 1965, quasi-reversible",
    "EC — Nicholson & Shain 1964, Case VI",
    "EC′ — Nicholson & Shain 1964, Case VII",
    "EC′ — Savéant & Su 1984, zone diagram",
    "EC′ enzymatic — Bourdillon 1993, GOx",
    "EC₂ — Olmstead 1969, dimerization",
    "DISP — Olmstead & Nicholson 1969",
    "EE — Polcyn & Shain 1966",
    "2e⁻/2H⁺ ECE — Young & Babbitt 1983, dopamine",
    "2e⁻/2H⁺ square — Laviron 1983–84, quinone",
    "SWV EC — Miles & Compton 2000",
    "SWV ECE — Miles & Compton 2000",
    "Layer, Frumkin — Laviron 1974",
    "Layer, MHC — Chidsey 1991",
]
if not set(SWV_CASES) <= CASES.keys():  # the selector lists only the cases present
    SELECTOR = [e for e in SELECTOR if "Miles & Compton" not in e]


def test_selector_lists_cases_by_kind_then_type_then_year():
    """Every case declares its mechanism type; the selector shows "<type> — <label>"
    in solution, surface, mixed order, by type, then year."""
    from app_parts import literature_panel as lp

    keys = lp.ordered(CASES)
    assert [CASES[k].entry for k in keys] == SELECTOR
    kinds = [lp.GROUPS.index(lp._kind(CASES[k].model)) for k in keys]
    assert kinds == sorted(kinds)
    assert all(CASES[k].year > 1900 for k in keys)


def test_the_app_selector_shows_the_ordered_entries():
    """The app's Load literature case selector offers the cases in that order."""
    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT

    from app_parts import literature_panel as lp

    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    box = at.selectbox(key=lp.CHOICE_KEY)
    assert box.options == [lp.NONE, *SELECTOR]


def test_same_model_sees_an_edit_but_not_the_reference_label():
    """The manifest's model_as_cited: True for the cited model relabelled with a working
    reference, False once a value changes."""
    case = CASES["olmstead1969_dimerization"]
    model = case.model
    assert literature.same_model(replace(model, reference="SHE"), model)
    assert not literature.same_model(model.with_value("C1.k", 600.0), model)
    simple = CASES["nicholson1965_table2"].model
    assert literature.same_model(simple, simple)
    assert not literature.same_model(replace(simple, k0_cm_s=0.3), simple)


# ------------------------------------------------------------------ the menu entries
def _filled(name: str, **values) -> object:
    """The blank template (Nernstian, no value) with D 1e-5 cm²/s everywhere, E⁰ 0 and the
    given step values: the test sets every number its closed form depends on."""
    spec = blank(TEMPLATES[name]())
    spec = replace(spec, species=tuple(replace(s, D_cm2_s=1e-5) for s in spec.species))
    spec = spec.with_value("ET1.E0", 0.0)
    for key, value in values.items():
        spec = spec.with_value(key.replace("_", "."), value)
    return spec


def _lsv_peak(spec, v: float, e0: float = 0.4, e1: float = -0.3) -> tuple[float, float]:
    """(E_p V, ψ_p) of one reduction LSV, a point every 0.5 mV, native engine."""
    wave = Waveform("LSV", e0, e1, v)
    n = round(abs(e0 - e1) / 5e-4) + 1
    t = np.linspace(0.0, abs(e0 - e1) / v, n)
    sim = engine.run(spec, Electrode(), wave, t_eval=t, numerics=Numerics(engine="native"))
    p = series.peaks(sim.time, sim.potential, sim.current, wave, "nicholson")
    area = engine.electrode_area_m2(Electrode())
    psi = abs(p["ip_f_A"]) / (F * area * 1.0 * math.sqrt(1e-9 * solution.F_RT * v))
    return p["Ep_f_V"], psi


@pytest.mark.parametrize("name", ["EC₂", "DISP"])
def test_new_templates_run_as_loaded_and_write_their_network(name):
    """EC₂ and DISP carry illustrative values (nothing to fill in) and are written as
    their network, which reads back to the template."""
    spec = TEMPLATES[name]()
    assert not spec.missing()
    assert "network:" in config.mechanism_to_yaml(spec)
    assert model_file.network_form(spec) is not None
    assert repr(config.mechanism_from_yaml(config.mechanism_to_yaml(spec))) == repr(spec)


def test_ec2_template_shifts_19_7_mV_per_decade_of_v_in_its_pure_kinetic_zone():
    """The EC₂ template filled at λ = (RT/F) k_loss c⁰/v = 10³ and 10⁴ (k_loss = 2k):
    E_p moves −(RT/3F) ln 10 = −19.72 mV per decade of v within 0.5 mV (Andrieux 1970
    p. 161, a reduction: cathodic as v grows; Nadjo & Savéant 1973 p. 127), and sits on the
    closed form within 0.5 mV."""
    lam_slow = 1e4
    k_loss = lam_slow * solution.F_RT * 0.01 / 1e-3  # λ = 10⁴ at 10 mV/s, 1 mM
    spec = _filled("EC₂", C1_k=k_loss / 2)
    e_slow, _ = _lsv_peak(spec, 0.01)
    e_fast, _ = _lsv_peak(spec, 0.1)
    slope = 1e3 * (e_fast - e_slow)
    closed = RT_F * (math.log(2 * lam_slow / 3) / 3 - 0.902)
    print(f"EC₂ template: {slope:+.3f} mV per decade of v; E_p − closed form "
          f"{1e3 * (e_slow - closed):+.3f} mV")  # fmt: skip
    assert slope == pytest.approx(-1e3 * RT_F * math.log(10) / 3, abs=0.5)
    assert e_slow == pytest.approx(closed, abs=5e-4)


@pytest.mark.slow
def test_disp_template_disp1_limit():
    """The DISP template with B → C one-way (k_b = 0) and B + C fast (DISP1): ψ_p within
    1 % of 0.992 and E_p within 0.5 mV of E_p(ECE) − (RT/2F) ln 2, ECE's pure-kinetic peak
    (RT/F)[−0.780 + ½ ln(kRT/Fv)] (Nicholson & Shain 1964 eq. 83 with two electrons; the
    limit derived in test_second_order_native; Nadjo & Savéant 1973 p. 135 print it
    as ξ_p → 0.783 − ½ ln(λ/2)); −29.6 mV per decade of v."""
    v, lam = 0.1, 1e4
    k1 = lam * solution.F_RT * v
    spec = _filled("DISP", C1_k=k1, C1_kb=0.0, C2_k=1e10)
    e_p, psi = _lsv_peak(spec, v)
    limit = RT_F * (-0.780 + 0.5 * math.log(lam)) - RT_F * math.log(2) / 2
    e_slow, _ = _lsv_peak(spec, v / 10)
    print(f"DISP1: ψ_p {psi:.4f}, E_p − limit {1e3 * (e_p - limit):+.3f} mV, "
          f"{1e3 * (e_p - e_slow):+.3f} mV per decade of v")  # fmt: skip
    assert psi == pytest.approx(0.992, rel=0.01)
    assert e_p == pytest.approx(limit, abs=5e-4)
    assert 1e3 * (e_p - e_slow) == pytest.approx(-1e3 * RT_F * math.log(10) / 2, abs=0.5)


# ------------------------------------------------------------------ the app's selector
@pytest.mark.slow
@pytest.mark.parametrize(
    "key",
    [
        "nicholson1965_table2",
        "olmstead1969_dimerization",
        "chidsey1991_mhc",
        "laviron1974_frumkin",
        "polcyn_shain1966_ee",
        _case("miles_compton2000_swv_ec"),
        _case("miles_compton2000_swv_ece"),
        "bourdillon1993_gox",
    ],  # fmt: skip
)
def test_load_literature_case_in_simulate(monkeypatch, key):
    """Simulate → Load literature case: the case's caption and citation are shown; Load
    puts its model (the quick E form, the builder under Custom, or the surface form), its
    waveform and electrode into the app; the manifest records the case and that the model
    is as cited; a solution curve is the engine's for the file."""
    import json

    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT, capture_downloads

    from app_parts import literature_panel as lp
    from echemlab import io
    from echemlab.surface import SurfaceModel

    case = CASES[key]
    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.selectbox(key=lp.CHOICE_KEY).set_value(key).run()
    assert case.caption in [m.value for m in at.markdown]
    assert any(case.citation in c.value for c in at.caption)
    at.button(key="lit_case_load").click().run()
    assert not at.exception and not at.error
    ss = at.session_state
    wave = case.config.waveform
    prefix = "s_" if isinstance(case.model, SurfaceModel) else "sol_"
    if wave.is_pulse:  # an SWV case: the technique and its start, no sweep rate
        assert (ss[f"{prefix}technique"], ss[f"{prefix}Estart"]) == ("SWV", wave.E_start)
    else:
        shown = tuple(ss[f"{prefix}{k}"] for k in ("technique", "rate", "Estart", "Evert"))
        assert shown == (wave.technique, wave.scan_rate_V_s, wave.E_start, wave.E_vertex)
    man = json.loads(downloads["Manifest (JSON)"])
    assert man["literature_case"]["key"] == key
    assert man["literature_case"]["citation"] == case.citation
    assert man["literature_case"]["model_as_cited"] is True
    if isinstance(case.model, SurfaceModel):
        return
    if wave.is_pulse:  # the app exports an SWV as its datum frame (simulate_tab.pulse_frame)
        from app_parts import simulate_tab

        assert ss["sol_mechanism"] == "Custom (builder)"
        sim = engine.run(case.model, case.config.electrode, simulate_tab.pulse_run_wave(wave),
                         numerics=case.config.numerics)  # fmt: skip
        frame = simulate_tab.pulse_frame(sim, wave)
        assert downloads["Curve (CSV)"] == io.to_csv_bytes(frame).decode()
        return
    expected = "E" if isinstance(case.model, Chemistry) else "Custom (builder)"
    assert ss["sol_mechanism"] == expected
    sim = engine.run(case.model, case.config.electrode, wave, numerics=case.config.numerics)
    assert downloads["Curve (CSV)"] == io.to_csv_bytes(sim.to_frame()).decode()


@pytest.mark.slow
def test_cited_potentials_load_converted_and_the_case_is_left_behind(monkeypatch):
    """A case whose potentials are against SCE, loaded with SHE as the working reference:
    the builder holds E⁰ and the sidebar the window moved by the SCE offset, the working
    reference stays SHE (the session loader's reset does not take it), the manifest says
    model_as_cited (the converted model is the cited one); an edit makes it false; a switch
    to a surface model carries no case."""
    import json

    from streamlit.testing.v1 import AppTest
    from test_app import APP, APP_TIMEOUT, capture_downloads

    from app_parts import display as dsp
    from app_parts import literature_panel as lp

    case = literature.read_case(SCE_CASE)
    monkeypatch.setattr(lp, "_cases", lambda: {case.key: case})
    delta = refel.offset("SCE") - refel.offset(refel.named("SHE"))
    downloads = capture_downloads(monkeypatch)
    at = AppTest.from_file(APP, default_timeout=APP_TIMEOUT).run()
    at.selectbox(key=dsp.REF_CHOICE_KEY).set_value("SHE").run()
    at.selectbox(key=lp.CHOICE_KEY).set_value(case.key).run()
    at.button(key="lit_case_load").click().run()
    assert not at.exception and not at.error
    ss = at.session_state
    assert ss[dsp.REF_CHOICE_KEY] == "SHE"
    assert ss["tpl"].transfers[0].E0 == pytest.approx(0.2 + delta)
    assert ss["sol_Estart"] == pytest.approx(0.5 + delta)
    assert any("waveform moved" in i.value for i in at.info)
    man = json.loads(downloads["Manifest (JSON)"])
    assert man["literature_case"]["key"] == "sce"
    assert man["literature_case"]["model_as_cited"] is True
    at.session_state[lp.LOADED_KEY] = (case.key, ss["tpl"].with_value("ET1.E0", 0.3))
    at.run()  # as if the model were edited after loading
    assert json.loads(downloads["Manifest (JSON)"])["literature_case"]["model_as_cited"] is False


def test_the_record_leaves_the_case_behind_on_another_kind_of_model(monkeypatch):
    """record(): the case's entry for the model kind it loaded (solution: the quick form or
    the builder), nothing for another kind (surface, mixed),
    model_as_cited against the model as loaded (converted), not the file's."""
    from app_parts import literature_panel as lp
    from echemlab.surface import SurfaceModel

    case = CASES["olmstead1969_dimerization"]
    loaded = replace(case.model, transfers=(replace(case.model.transfers[0], E0=0.24),))
    monkeypatch.setattr(lp, "loaded", lambda: (case, loaded))
    assert lp.record(SurfaceModel()) == {}
    # the quick form after a builder case: still a solution model, no longer the cited one
    other = lp.record(CASES["nicholson1965_table2"].model)["literature_case"]
    assert other["key"] == case.key and other["model_as_cited"] is False
    entry = lp.record(replace(loaded, reference="SHE"))["literature_case"]
    assert entry["key"] == case.key and entry["model_as_cited"] is True
    assert lp.record(case.model)["literature_case"]["model_as_cited"] is False


def test_a_rate_law_row_applies_its_other_keys():
    """A rate-law row's keys other than eta_V change the model it evaluates:
    ten times k_s is one decade more."""
    case = CASES["chidsey1991_mhc"]
    row = literature.Target("x", {"eta_V": 0.3}, {"log10_kf_kb": 0.0})
    fast = literature.Target("y", {"ET1.ks": 13.0134, "eta_V": 0.3}, {"log10_kf_kb": 0.0})
    base = literature.rate_law(case, row)
    assert literature.rate_law(case, fast) == pytest.approx(base + 1.0, abs=1e-9)


def test_the_manuals_python_example_runs(capsys):
    """Manual 8.1's Python block runs as written and prints the four n·ΔE_p and every
    row of Nicholson's Table II as passing."""
    import re

    text = (literature.CASES_DIR.parents[1] / "docs" / "manual" / "08_literature_cases.md"
            ).read_text(encoding="utf-8")  # fmt: skip
    blocks = re.findall(r"```python\n(.*?)```", text, flags=re.S)
    assert len(blocks) == 1
    exec(compile(blocks[0], "08_literature_cases.md", "exec"), {})
    out = capsys.readouterr().out.splitlines()
    assert len(out) == 1 + len(CASES["nicholson1965_table2"].targets)
    assert all(line.endswith("True") for line in out[1:])


# ------------------------------------------------------------------ quinone square
QUINONE = "laviron1984_quinone"
LN10_RT_F = math.log(10) * RT_F  # 59.16 mV at 25 °C, the engine's temperature


def _laviron_E0(pH: float) -> float:
    """Laviron 1984 eq. 11 with eqs. 18-19 and 3-5 (pp. 214-218), K1 neglected (p. 216)."""
    K = {i: 10.0 ** (pk - pH) for i, pk in ((2, -1.0), (3, -7.0), (4, 4.1), (5, 9.85),
                                            (6, 11.4))}  # fmt: skip
    f13, f24, f56 = 1 + 1 / K[3], K[2] + 1 + 1 / K[4], K[5] + 1 + 1 / K[6]
    e_r1 = 0.756 + RT_F * math.log(f24 / f13)
    e_r2 = 0.459 + RT_F * math.log(f56 / f24)
    return 0.5 * (e_r1 + e_r2)


def test_quinone_case_targets_are_the_closed_form():
    """Each closed-form row of the quinone case is Laviron's E° at its pH to 0.01 mV (the file's
    numbers are this function's, rounded), and the cited values are in the model."""
    case = CASES[QUINONE]
    for t in case.targets:
        if t.label.startswith("pH "):
            assert t.expect["E_mid_mV"] == pytest.approx(1e3 * _laviron_E0(t.set["pH"]),
                                                         abs=0.01), t.label  # fmt: skip
    spec = case.model
    assert spec.get("ET3.E0") == 0.459  # E5°, p. 218
    assert [spec.get(f"C{i}.pKa") for i in (1, 2, 3, 4)] == [4.1, 11.4, -1.0, 9.85]
    # E3° inferred from E2° = 0.756 and pKa3 = −7 (1983 eq. 19): the printed 0.099 V to 0.5 mV
    assert spec.get("ET1.E0") == pytest.approx(0.756 - LN10_RT_F * (4.1 + 7.0), abs=1e-9)
    assert spec.get("ET1.E0") == pytest.approx(0.099, abs=5e-4)


def test_quinone_case_raises_no_sense_warning_at_any_row():
    """The cited square is chemically sensible at every pH its rows set."""
    from echemlab import sense

    case = CASES[QUINONE]
    assert sense.notes(case.model) == []
    for t in case.targets:
        model, _ = literature.conditions(case, t)
        assert sense.notes(model) == [], t.label


def test_quinone_case_converts_to_the_working_reference():
    """Potentials vs NHE (declared SHE) load converted, waveform and every E⁰ alike."""
    case = CASES[QUINONE]
    cfg, note = literature.rebased(case, refel.named("SCE"))
    delta = -refel.offset("SCE")
    assert cfg.chemistry.transfers[2].E0 == pytest.approx(0.459 + delta)
    assert cfg.waveform.E_start == pytest.approx(1.0 + delta) and note
    assert literature.rebased(case, refel.named("SHE")) == (case.config, None)


def test_slope_per_unit_is_read_and_checked():
    """`per_unit` takes the change per unit of the key (pH), `per_decade` per decade; a
    slope with both or neither is refused."""
    case = CASES[QUINONE]
    first = case.slopes[0]
    assert first.linear and first.per_decade == -59.16 and first.key == "pH"
    measured = {"pH 0": {"E_mid_mV": 691.8}, "pH 7": {"E_mid_mV": 277.7}}
    row = literature.check_slope(case, first, measured)
    assert row.measured == pytest.approx((277.7 - 691.8) / 7) and row.observable.endswith("/dpH")
    both = case.text.replace("per_unit: -59.16,", "per_unit: -59.16, per_decade: 1,")
    with pytest.raises(ValueError, match="exactly one"):
        literature.read_case(both)


# ------------------------------------------------- scheme and parameter tables
@pytest.mark.parametrize("key", list(CASES))
def test_readme_and_manual_tables_match_the_yaml(key):
    """Each case's README.md and its manual ch. 8 section hold the block case_tables writes
    from case.yaml, unedited: the two cannot drift apart (`python -m echemlab.literature`
    rewrites them)."""
    case = CASES[key]
    want = literature.case_tables(case)
    readme = (case.path.parent / "README.md").read_text(encoding="utf-8")
    assert literature.tables_in(readme, key) == want
    if case.public:  # a private case has no section in the manual
        manual = literature.MANUAL.read_text(encoding="utf-8")
        assert literature.tables_in(manual, key) == want


@pytest.mark.parametrize("key", list(CASES))
def test_every_constant_has_its_provenance(key):
    """Every constant of the model (D, c, pH, each network value) says whether it is
    printed, inferred or chosen, and no `parameters` entry names a constant the model lacks."""
    import fnmatch

    case = CASES[key]
    rows = literature.constant_rows(case)
    assert rows
    for name, value, unit in rows:
        assert literature.provenance(case, name).split(":")[0] in literature.PROVENANCE, name
        assert unit or name == "pH", name
    for pattern in case.parameters:
        assert any(fnmatch.fnmatchcase(n, pattern) for n, _, _ in rows), pattern


def test_scheme_writes_every_reaction():
    """The scheme has one line per reaction of the network, with its equation."""
    case = CASES[QUINONE]
    lines = literature.scheme_lines(case)
    assert len(lines) == 8
    assert lines[0].split()[:5] == ["ET1", "Q", "+", "e⁻", "⇌"]
    assert "Q_rad + H⁺ ⇌ QH" in lines[4] and "fast" in lines[4]
    dimer = literature.scheme_lines(CASES["olmstead1969_dimerization"])
    assert "2 B → B2" in dimer[1]
    simple = literature.scheme_lines(CASES["nicholson1965_table2"])
    assert "Ox + 2e⁻ ⇌ Red" in simple[0] and "Butler–Volmer" in simple[0]
    units = dict((n, u) for n, _, u in literature.constant_rows(CASES[QUINONE]))
    assert units["C1.k"] == "M⁻¹ s⁻¹" and units["ET1.E0"] == "V" and units["D.Q"] == "cm²/s"
    assert dict((n, u) for n, _, u in literature.constant_rows(CASES["chidsey1991_mhc"]))[
        "ET1.ks"] == "s⁻¹"  # fmt: skip


def test_short_citation_is_also_read_under_its_old_name():
    """A case written before 2.0 names the short citation `card`: it is still read."""
    text = CASES[QUINONE].text
    assert "short_citation:" in text
    old = literature.read_case(text.replace("short_citation:", "card:", 1))
    assert old.short_citation == CASES[QUINONE].short_citation != ""


def test_public_is_a_boolean_that_defaults_to_true():
    """`public` is true unless a case says false; anything but a boolean is refused."""
    text = CASES[QUINONE].text
    assert "public:" not in text and CASES[QUINONE].public is True
    marked = text.replace("  type:", "  public: false\n  type:", 1)
    assert literature.read_case(marked).public is False
    with pytest.raises(ValueError, match="public"):
        literature.read_case(text.replace("  type:", "  public: no-thanks\n  type:", 1))


def test_cases_on_digitised_figures_are_private():
    """The Miles & Compton cases (targets read off figures) are marked private; every
    other case is public."""
    assert {k for k, c in CASES.items() if not c.public} == set(SWV_CASES) & CASES.keys()


def test_bad_provenance_is_refused():
    """A `parameters` entry must start with printed, inferred or chosen."""
    bad = CASES[QUINONE].text.replace('"C1.pKa": "printed:', '"C1.pKa": "guessed:')
    with pytest.raises(ValueError, match="printed"):
        literature.read_case(bad)


# ------------------------------------------------- Frumkin layer, EE, GOx and SWV cases
def test_frumkin_case_targets_are_laviron_closed_forms():
    """Case 11's rows are Laviron 1974's closed forms at 25 °C for each row's νGθ_T =
    λ − γ − μ + β and shift λ − γ + μ − β: Ψ_p = 1/(4 − 2g) (eq. 15), nδ of eqs. 18-19,
    E_p − E⁰′ = (RT/F)·shift (eq. 16), to the file's rounding."""
    case = CASES["laviron1974_frumkin"]
    for t in case.targets:
        model, _ = literature.conditions(case, t)
        g, shift = model.g, model.lam - model.gamma + model.mu - model.beta
        b = math.sqrt(2 - g) / math.sqrt(4 - g)
        width = 2e3 * RT_F * abs(math.log((1 + b) / (1 - b)) - g * b)
        assert t.expect["psi_p_ads"] == pytest.approx(1 / (4 - 2 * g), abs=1e-6), t.label
        assert t.expect["fwhm_mV"] == pytest.approx(width, abs=1e-3), t.label
        assert t.expect["Ep_mV"] == pytest.approx(1e3 * RT_F * shift, abs=1e-3), t.label


def test_ee_case_statistical_row_is_flanagans_spacing():
    """Case 9: the statistical row's ΔE⁰ is −(RT/F) ln 4 (Flanagan eq. 5, n = 2) and its
    E_p is the one-electron wave's −28.50 mV from E_m⁰ = E⁰₁ − (RT/F) ln 2; the
    two-electron row's E_p is 14.25 mV before the mean E⁰ and √πχ_p is 2^3/2 × 0.4463."""
    case = CASES["polcyn_shain1966_ee"]
    stat = case.target("statistical")
    model, _ = literature.conditions(case, stat)
    e1, e2 = model.get("ET1.E0"), model.get("ET2.E0")
    assert e2 - e1 == pytest.approx(-RT_F * math.log(4), abs=1e-7)
    em = e1 - RT_F * math.log(2)
    assert stat.expect["Ep_mV"] == pytest.approx(1e3 * (em - e1) - 1.109 * 1e3 * RT_F,
                                                 abs=0.01)  # fmt: skip
    assert stat.expect["psi_p"] == pytest.approx(2 * 0.4463)
    two = case.target("dE0 +300 mV")
    model, _ = literature.conditions(case, two)
    mean = 0.5 * (model.get("ET1.E0") + model.get("ET2.E0"))
    assert two.expect["Ep_mV"] == pytest.approx(1e3 * (mean - model.get("ET1.E0")) - 14.25)
    assert two.expect["psi_p"] == pytest.approx(2**1.5 * 0.4463, abs=1e-4)


def test_gox_case_rows_are_the_sigma_zero_plateau_of_their_k3():
    """GOx case: each k₃ row's C1.k is 2k₃C_E⁰ with C_E⁰ = 2.7 µM (Fig. 1) and k₃ printed for
    its mediator and pH (the captions print k₃ × 10⁻⁵ in M⁻¹ s⁻¹, so k₃ = value × 10⁵), and
    its target λ^½ with λ = 2k₃C_E⁰RT/(Fv) (eq. II; eq. VIII at σ → 0)."""
    printed = {"FcMeOH pH 4.25": 0.7, "FcMeOH pH 6.0": 11.5, "FcMeOH pH 7.0": 60,
               "FcMeOH pH 8.4": 120, "FcCOO pH 5.6": 0.55, "FcCOO pH 7.85": 2.2,
               "FcCH2NMe2H pH 5.0": 5.5, "FcCH2NMe2H pH 6.0": 33,
               "FcCH2NMe2H pH 7.0": 100}  # fmt: skip
    case = CASES["bourdillon1993_gox"]
    v = case.config.waveform.scan_rate_V_s
    for label, k3 in printed.items():
        t = case.target(label)
        k = 2 * k3 * 1e5 * 2.7e-6
        assert t.set["C1.k"] == pytest.approx(k, rel=1e-6), label
        assert t.expect["psi_end"] == pytest.approx(math.sqrt(k / (solution.F_RT * v)),
                                                    abs=1e-4), label  # fmt: skip
    assert {t.label for t in case.targets} == set(printed) | {"no enzyme"}


@pytest.mark.parametrize(
    "key",
    [
        "bourdillon1993_gox",
        "polcyn_shain1966_ee",
        _case("miles_compton2000_swv_ec"),
        _case("miles_compton2000_swv_ece"),
    ],
)
def test_frumkin_ee_gox_and_swv_cases_raise_no_sense_warning(key):
    """No chemical-sense note on any of the Frumkin, EE, GOx and SWV cases, at any row."""
    from echemlab import sense

    case = CASES[key]
    assert sense.notes(case.model) == []
    for t in case.targets:
        assert sense.notes(literature.conditions(case, t)[0]) == [], t.label


@NEEDS_SWV
def test_swv_case_rows_match_their_labels():
    """The Miles & Compton rows set k_EC = 10^log/(2t_p) split by K (EC) or k (ECE), as
    their labels say; the waveform is the paper's (50 mV, 10 mV, 10 ms, sampled, net)."""
    for key in SWV_CASES:
        case = CASES[key]
        pulse = case.config.waveform.pulse
        assert (pulse.amplitude_V, pulse.step_V, pulse.t_pulse_s) == (0.05, 0.01, 0.01)
        assert pulse.sampling == "sampled" and pulse.residual == "net"
        for t in case.targets:
            words = t.label.split()
            log = float(words[-1])
            k = 10**log / (2 * pulse.t_pulse_s)
            if key.endswith("_ec"):
                K = float(words[1])
                total = t.set["C1.k"] + t.set["C1.kb"]
                assert total == pytest.approx(k, rel=1e-5), t.label
                assert t.set["C1.k"] / t.set["C1.kb"] == pytest.approx(K, rel=1e-5), t.label
            else:
                assert t.set["C1.k"] == pytest.approx(k, rel=1e-5), t.label


def test_forward_peaks_and_width_read_two_waves():
    """The two-wave observables: two prominent maxima in sweep order, each refined on a
    parabola (exact on a parabola), and the full width at half height of a triangle."""
    E = np.linspace(0.0, -1.0, 2001)
    y = np.exp(-(((E + 0.3) / 0.05) ** 2)) + 2 * np.exp(-(((E + 0.6) / 0.05) ** 2))
    peaks = literature._forward_peaks(E, y)
    assert [round(p[0], 4) for p in peaks] == [-0.3, -0.6]
    assert literature._vertex(E, 1 - (E + 0.25003) ** 2, 500)[0] == pytest.approx(-0.25003)
    tri = 1 - np.abs(E + 0.5) / 0.1
    assert literature._fwhm(E, tri, 1000) == pytest.approx(0.1, abs=1e-9)
    assert math.isnan(literature._fwhm(E, np.ones_like(E), 1000))  # never falls to half


@pytest.mark.slow
@NEEDS_SWV
def test_ece_case_second_couple_is_far_enough():
    """The ECE case's E⁰₂ = −0.6 V stands in for the paper's [C] = 0 at the electrode
    (Miles & Compton p. 5335): moving it to −0.8 V changes the fastest row's net peak by
    < 1e-4 (at −0.3 V, the first choice, a reverse pulse left ~2 % of C: +0.005)."""
    case = CASES["miles_compton2000_swv_ece"]
    row = case.target("log 2.9")
    base = literature.check_target(case, row)[1]["dI_DL_p"]
    far = literature.Target("far", {**row.set, "ET2.E0": -0.8}, row.expect)
    assert literature.check_target(case, far)[1]["dI_DL_p"] == pytest.approx(base, abs=1e-4)


# ------------------------------------------------------------------ dopamine
DOPAMINE = "young_babbitt1983_dopamine"


def test_dopamine_template_is_the_literature_case():
    """The Dopamine template carries its literature case's values and nothing else
    (the template rule): species, transfers, chemistry and reference all equal."""
    spec = TEMPLATES["Dopamine (2e⁻/2H⁺, cyclization)"]()
    case = CASES[DOPAMINE].model
    assert not spec.missing()
    assert spec.species == case.species
    assert spec.transfers == case.transfers
    assert spec.chemistry == case.chemistry
    assert (spec.reference, spec.pH_ref) == (case.reference, case.pH_ref)


def test_dopamine_observed_rate_is_the_gate_and_is_not_simulated(monkeypatch):
    """log10_k_obs is kc/(1 + 10^(pKa − pH)) of the gated step at the row's pH, read
    without a run: Young & Babbitt's eq. 1 with k1 fast. Ten-fold per pH well below the
    pKa (Table III's trend)."""
    case = CASES[DOPAMINE]
    monkeypatch.setattr(literature, "run", lambda *a: pytest.fail("a rate row is not run"))
    for target in case.targets[:5]:
        pH = target.set["pH"]
        want = math.log10(25.6 / (1.0 + 10.0 ** (9.58 - pH)))
        assert literature.observed_rate(case, target) == pytest.approx(want, abs=1e-12)
        rows, _ = literature.check_target(case, target)
        assert [r.observable for r in rows] == ["log10_k_obs"]
    a, b = case.target("pH 6.33"), case.target("pH 7.26")
    per_pH = (literature.observed_rate(case, b) - literature.observed_rate(case, a)) / 0.93
    assert per_pH == pytest.approx(1.0, abs=0.01)


def test_observed_rate_needs_a_gated_step():
    """A case whose model has no pH-gated first-order step cannot ask for log10_k_obs."""
    case = CASES["nicholson_shain1964_ec"]
    with pytest.raises(ValueError, match="log10_k_obs needs"):
        literature.observed_rate(case, case.targets[0])
