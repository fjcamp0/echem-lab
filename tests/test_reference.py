"""Reference electrodes: offsets, conversion on load, RHE beside the pH layer."""

from __future__ import annotations

import math
from dataclasses import replace

import numpy as np
import pytest

from echemlab import engine
from echemlab import reference as refel
from echemlab.config import mechanism_body, mechanism_from_yaml, mechanism_to_yaml
from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec
from echemlab.params import Electrode, Numerics, Waveform
from echemlab.surface import SurfaceModel, SurfaceSquare

K25 = refel.nernst_slope(298.15)  # 59.16 mV per pH
MY_REF = refel.Working("my Ag/AgCl", custom_offset_V=0.2)  # a Custom offset, test value


def _pcet(m: int = 1, n: int = 1, pH: float = 7.0, pH_ref: float = 0.0, ref=None):
    """ox + n e⁻ + m H⁺ ⇌ red, reversible, E0 = 0.3 V at pH_ref (test values)."""
    return MechanismSpec(
        "pcet", (SpeciesSpec("O", 1e-5, 1.0), SpeciesSpec("R", 1e-5)),
        (ElectronTransfer("O", "R", 0.3, n=n, protons=m),), pH=pH, pH_ref=pH_ref,
        reference=ref,
    )  # fmt: skip


def test_slope_is_59_16_mv_at_25c_and_scales_with_t():
    """ln10·RT/F: 59.16 mV/pH at 298.15 K, proportional to T."""
    assert refel.nernst_slope() == pytest.approx(0.059159, abs=1e-6)
    assert refel.nernst_slope(350.0) == pytest.approx(refel.nernst_slope() * 350 / 298.15)


def test_she_is_zero_and_rhe_needs_a_ph():
    """SHE is 0 V by definition; RHE is -slope·pH vs SHE and refuses without a pH."""
    assert refel.offset(refel.SHE) == 0.0
    assert refel.offset(refel.RHE, 7.0) == pytest.approx(-7 * K25)
    with pytest.raises(ValueError, match="RHE: no pH"):
        refel.offset(refel.RHE)
    with pytest.raises(ValueError, match="RHE: no pH"):
        refel.convert(0.1, refel.SHE, refel.RHE)


def test_round_trip_returns_the_input():
    """A → B → A is the identity for SHE, RHE (same pH) and a Custom offset."""
    refs = (refel.SHE, refel.RHE, MY_REF)
    for a in refs:
        for b in refs:
            there = refel.convert(0.123, a, b, pH=4.5)
            assert refel.convert(there, b, a, pH=4.5) == pytest.approx(0.123, abs=1e-15)
    assert refel.convert(0.5, refel.SHE, refel.RHE, pH=7.0) == pytest.approx(0.5 + 7 * K25)
    assert refel.convert(0.5, refel.SHE, MY_REF) == pytest.approx(0.3)


def test_custom_empty_converts_nothing_and_is_not_zero():
    """A Custom label without an offset only labels: no offset, conversion refused."""
    label = refel.Working("Ag/AgCl (3 M KCl)")
    assert refel.offset_kind(label) == "unknown" and not label.converts
    with pytest.raises(ValueError, match="no offset known"):
        refel.convert(0.1, refel.SHE, label)
    assert refel.vs_she(0.1, label, 7.0) is None
    rec = refel.record(label)
    assert rec["offset_V_vs_SHE"] is None and "nothing converted" in rec["source"]


def test_a_custom_label_reading_like_a_built_in_only_labels():
    """A Custom 'RHE' (an old free-text session) never acts as the RHE, in
    conversion or in the RHE term; files record it as 'RHE (Custom)'."""
    label = refel.Working("rhe")
    assert refel.offset_kind(label) == "unknown" and label.declared == "rhe (Custom)"
    assert refel.offset_kind(refel.Working(" SHE ")) == "unknown"
    typed = refel.Working("RHE", custom_offset_V=0.1)
    assert refel.offset(typed, pH=7.0) == 0.1 and not refel.is_rhe(typed.declared)
    spec, note = refel.rebase_mechanism(_pcet(ref="RHE", pH_ref=7.0), label)
    assert spec.transfers[0].E0 == 0.3 and "Not converted" in note
    assert spec.reference == "rhe (Custom)"
    assert spec.at_pH(9.0).transfers[0].E0 == pytest.approx(0.3 - 2 * K25)  # no RHE term


def test_simple_mode_e0_and_surface_and_mixed_files_convert():
    """Simple-mode 'E0' reports vs SHE; surface couples and both sides of a
    mixed model convert on load."""
    from echemlab.mixed import MixedModel
    from echemlab.surface import SurfaceCouple

    assert refel.e0_vs_she({"E0": 0.1}, None, MY_REF) == {"E0": pytest.approx(0.3)}
    layer = SurfaceModel(couples=(SurfaceCouple(E0=0.25),), reference="SHE")
    moved, note = refel.rebase_mechanism(layer, MY_REF)
    assert moved.couples[0].E0 == pytest.approx(0.05) and "-200.0 mV" in note
    sol = MechanismSpec("s", (SpeciesSpec("O", 1e-5, 1.0), SpeciesSpec("R", 1e-5)),
                        (ElectronTransfer("O", "R", 0.3),), reference="SHE")  # fmt: skip
    mixed, notes = refel.rebase_mixed(MixedModel(sol, layer), MY_REF)
    assert mixed.solution.transfers[0].E0 == pytest.approx(0.1)
    assert mixed.surface.couples[0].E0 == pytest.approx(0.05) and len(notes) == 2


# Read off Smith and Stevenson, "Reference Electrodes", ch. 4 in C. G. Zoski (ed.), Handbook
# of Electrochemistry, Elsevier 2007 (Table 4.1, p. 75; Table 4.14, p. 108), by hand: a
# change to TABULATED that the chapter does not show fails here.
ZOSKI = {
    "SCE": (0.241, -6.61e-4),
    "Ag/AgCl (sat. KCl)": (0.197, None),
    "Ag/AgCl (3 M KCl)": (0.209, None),
    "Hg/Hg₂SO₄ (sat. K₂SO₄)": (0.640, None),
}


def test_tabulated_values_equal_the_cited_chapter():
    """Every TABULATED entry is the chapter's offset and drift (Smith and Stevenson 2007, ch. 4),
    cited by table and page; the electrodes the chapter does not support (3.5 M KCl,
    Hg/HgO) are absent."""
    assert set(refel.TABULATED) == set(ZOSKI)
    for name, (off, drift) in ZOSKI.items():
        entry = refel.TABULATED[name]
        assert entry.offset_V == off and entry.dE_dT_V_K == drift
        assert entry.source.startswith(
            "Smith & Stevenson, ch. 4 in Zoski (ed.), Handbook of Electrochemistry, "
            "Elsevier 2007, Table 4.1, p. 75"
        )
        assert refel.offset(name) == off and refel.source(name) == entry.source
    assert "Table 4.14, p. 108" in refel.TABULATED["SCE"].source
    assert not any("3.5" in k or "HgO" in k for k in refel.TABULATED)


def test_selector_lists_the_tabulated_electrodes_after_she_and_before_rhe():
    """SHE, the TABULATED electrodes in their order, RHE, Custom last."""
    assert refel.CHOICES == (refel.SHE, *ZOSKI, refel.RHE, refel.CUSTOM)
    for name in ZOSKI:
        assert refel.named(name) == refel.Working(name, custom=False)
        assert refel.offset_kind(refel.named(name)) == "fixed"


def test_tabulated_electrodes_round_trip_and_keep_the_tabulated_differences():
    """A → B → A is the identity among tabulated electrodes, SHE and RHE; SCE ↔ Ag/AgCl moves
    by the difference printed in Table 4.1 (+0.044 V sat., +0.032 V 3 M)."""
    refs = (refel.SHE, refel.RHE, MY_REF, *ZOSKI)
    for a in refs:
        for b in refs:
            there = refel.convert(0.123, a, b, pH=4.5)
            assert refel.convert(there, b, a, pH=4.5) == pytest.approx(0.123, abs=1e-15)
    assert refel.convert(0.0, "SCE", "Ag/AgCl (sat. KCl)") == pytest.approx(0.044, abs=1e-12)
    assert refel.convert(0.0, "SCE", "Ag/AgCl (3 M KCl)") == pytest.approx(0.032, abs=1e-12)
    assert refel.convert(0.0, "Hg/Hg₂SO₄ (sat. K₂SO₄)", "SCE") == pytest.approx(0.399, abs=1e-12)


def test_a_file_declared_vs_sce_loads_into_an_ag_agcl_session_shifted():
    """E0 = 0.3 V vs SCE loads into a sat. Ag/AgCl session as 0.344 V; the
    note says +44.0 mV; the manifest record names its source."""
    ag = refel.named("Ag/AgCl (sat. KCl)")
    spec, note = refel.rebase_mechanism(_pcet(ref="SCE"), ag)
    assert spec.transfers[0].E0 == pytest.approx(0.344, abs=1e-12)
    assert spec.reference == "Ag/AgCl (sat. KCl)" and "+44.0 mV" in note
    rec = refel.record(ag)
    assert rec["offset_V_vs_SHE"] == 0.197 and rec["source"].startswith("Smith & Stevenson")


def test_a_custom_label_equal_to_a_tabulated_name_only_labels():
    """An old free-text 'SCE' session is a Custom label: no offset, files say 'SCE (Custom)'."""
    label = refel.Working("sce")
    assert refel.offset_kind(label) == "unknown" and label.declared == "sce (Custom)"


# ------------------------------------------------------------------ RHE and the pH layer
@pytest.mark.parametrize(("m", "n"), [(1, 1), (2, 2), (1, 2), (2, 1)])
def test_rhe_term_and_ph_layer_are_one_expression(m, n):
    """E0'(pH) vs RHE moves by slope·(1 - m/n) per pH; vs SHE by -slope·m/n; the two differ
    at each pH by exactly the RHE offset (on the resolved E0')."""
    she = _pcet(m, n, pH_ref=2.0, ref="SHE")
    rhe = replace(she, reference="RHE",
                  transfers=(replace(she.transfers[0], E0=0.3 + 2.0 * K25),))  # fmt: skip
    for pH in (2.0, 4.0, 7.0, 11.0):
        e_she = she.at_pH(pH).transfers[0].E0
        e_rhe = rhe.at_pH(pH).transfers[0].E0
        assert e_she == pytest.approx(0.3 - K25 * m / n * (pH - 2.0), abs=1e-12)
        assert e_rhe == pytest.approx(0.3 + 2.0 * K25 + K25 * (1 - m / n) * (pH - 2.0),
                                      abs=1e-12)  # fmt: skip
        assert e_rhe - e_she == pytest.approx(pH * K25, abs=1e-12)  # = -offset(RHE, pH)


def test_a_ph_independent_mechanism_vs_rhe_is_a_constant_frame():
    """No H⁺ anywhere: no pH layer, so no RHE term either (its E0 is vs RHE at the run's
    one pH; there is no pH series for it)."""
    spec = _pcet(m=0, ref="RHE")
    assert not spec.pH_dependent and spec.at_pH(9.0).transfers[0].E0 == 0.3


def test_rhe_at_ph_ref_adds_nothing():
    """At pH = pH_ref the RHE term is zero: E0 is typed vs RHE at pH_ref."""
    spec = _pcet(pH=5.0, pH_ref=5.0, ref="RHE")
    assert spec.at_pH().transfers[0].E0 == pytest.approx(0.3)


def test_a_ph_series_vs_rhe_and_vs_she_differs_point_by_point_by_the_offset():
    """Simulated: the same 1H⁺/1e⁻ couple and window, once vs SHE and once vs RHE, gives
    identical currents with potentials shifted by exactly -offset(RHE, pH) at each pH;
    so the peak is constant vs RHE and moves -59.16 mV/pH vs SHE."""
    el = Electrode(area_mm2=1.0)
    she = _pcet(1, 1, ref="SHE")
    rhe = replace(she, reference="RHE")  # pH_ref 0: E0 vs RHE at pH 0 = vs SHE
    num = replace(Numerics(), engine="native")
    peaks = {"SHE": [], "RHE": []}
    for pH in (3.0, 7.0):
        w_she = Waveform("CV", E_start=0.6 - pH * K25, E_vertex=-0.1 - pH * K25,
                         scan_rate_V_s=0.1)  # fmt: skip
        w_rhe = replace(w_she, E_start=w_she.E_start + pH * K25,
                        E_vertex=w_she.E_vertex + pH * K25)  # fmt: skip
        a = engine.run(she, el, w_she, pH=pH, numerics=num)
        b = engine.run(rhe, el, w_rhe, pH=pH, numerics=num)
        np.testing.assert_allclose(b.current, a.current, rtol=1e-6, atol=1e-12)
        np.testing.assert_allclose(b.potential - a.potential, pH * K25, atol=1e-12)
        peaks["SHE"].append(a.potential[np.argmin(a.current)])
        peaks["RHE"].append(b.potential[np.argmin(b.current)])
    assert peaks["RHE"][1] - peaks["RHE"][0] == pytest.approx(0.0, abs=2e-3)
    assert peaks["SHE"][1] - peaks["SHE"][0] == pytest.approx(-4 * K25, abs=2e-3)


def test_surface_square_moves_with_the_rhe_frame_and_is_path_independent():
    """Square scheme vs RHE: every E0' moves +slope(T)·(pH - own pH); at_pH composes."""
    model = SurfaceModel(square=SurfaceSquare(pH=7.0), T_K=310.0, reference="RHE")
    k = refel.nernst_slope(310.0)
    at9 = model.at_pH(9.0)
    assert at9.couples[0].E0 == pytest.approx(2 * k) and at9.square.pH == 9.0
    assert model.at_pH(4.0).at_pH(9.0).couples[0].E0 == pytest.approx(2 * k)
    plain = replace(model, reference="SHE").at_pH(9.0)
    assert plain.couples[0].E0 == 0.0


# ------------------------------------------------------------------ files
def test_reference_is_written_only_when_set_and_round_trips():
    """`schema: 1`, `reference` written only when declared; files without it as before."""
    assert "reference" not in mechanism_body(_pcet())
    text = mechanism_to_yaml(_pcet(ref="RHE"))
    assert "reference: RHE" in text and "schema: 2" in text
    assert mechanism_from_yaml(text).reference == "RHE"
    assert mechanism_from_yaml(mechanism_to_yaml(_pcet())).reference is None


def test_a_file_declared_vs_one_reference_loads_shifted_into_another():
    """E0 of a file declared vs SHE loads into a Custom +0.2 V session 0.2 V lower; back
    again it is the input; the note says by how much."""
    spec, note = refel.rebase_mechanism(_pcet(ref="SHE"), MY_REF)
    assert spec.transfers[0].E0 == pytest.approx(0.1) and spec.reference == "my Ag/AgCl"
    assert "-200.0 mV" in note and "SHE" in note
    assert refel.convert(spec.transfers[0].E0, MY_REF, refel.SHE) == pytest.approx(0.3)
    # a Custom offset does not travel in the file: declared "my Ag/AgCl" has none elsewhere
    kept, note = refel.rebase_mechanism(spec, refel.Working("SHE", custom=False))
    assert kept.transfers[0].E0 == pytest.approx(0.1) and "Not converted" in note


def test_a_file_declared_vs_rhe_converts_at_its_ph_ref():
    """E0 vs RHE refers to pH_ref: into SHE it moves by -slope·pH_ref, whatever the pH."""
    spec, note = refel.rebase_mechanism(_pcet(pH=9.0, pH_ref=7.0, ref="RHE"),
                                        refel.Working("SHE", custom=False))  # fmt: skip
    assert spec.transfers[0].E0 == pytest.approx(0.3 - 7 * K25)
    assert "pH 7" in note and "pH_ref" in note
    # pH-independent mechanism without a pH: refused, loaded as written
    bare = MechanismSpec("x", (SpeciesSpec("O", 1e-5, 1.0), SpeciesSpec("R", 1e-5)),
                         (ElectronTransfer("O", "R", 0.3),), reference="RHE")  # fmt: skip
    kept, note = refel.rebase_mechanism(bare, refel.Working("SHE", custom=False))
    assert kept.transfers[0].E0 == 0.3 and "Not converted" in note


def test_unknown_offsets_and_same_reference_load_as_written():
    """Same name: no note. A label without offset: unchanged, a warning-note."""
    same, note = refel.rebase_mechanism(_pcet(ref="my ag/agcl"), MY_REF)
    assert note is None and same.transfers[0].E0 == 0.3
    kept, note = refel.rebase_mechanism(_pcet(ref="Hg/HgO"), MY_REF)
    assert kept.transfers[0].E0 == 0.3 and "Not converted" in note
    none, note = refel.rebase_mechanism(_pcet(), MY_REF)
    assert note is None and none.reference == "my Ag/AgCl"


def test_fitted_e0_against_she_uses_the_anchor_ph():
    """Fitted E0 vs RHE at pH_ref → vs SHE; {} when the offset is unknown."""
    spec = _pcet(pH_ref=7.0)
    out = refel.e0_vs_she({"ET1.E0": 0.5, "ET1.k0": 1.0}, spec,
                          refel.Working("RHE", custom=False))  # fmt: skip
    assert out == {"ET1.E0": pytest.approx(0.5 - 7 * K25)}
    assert refel.e0_vs_she({"ET1.E0": 0.5}, spec, refel.Working("Hg/HgO")) == {}
    assert math.isclose(refel.anchor(SurfaceModel(square=SurfaceSquare(pH=4.0)))[0], 4.0)


def test_named_maps_declared_names_back_to_references():
    """A declared name: built-ins by name, others (and 'X (Custom)') a label-only Custom."""
    assert refel.named("rhe") == refel.Working("RHE", custom=False)
    assert refel.named("sce") == refel.Working("SCE", custom=False)
    assert refel.named("Hg/HgO") == refel.Working("Hg/HgO")
    assert refel.named("SCE (Custom)") == refel.Working("SCE")
    assert refel.named("RHE (Custom)") == refel.Working("RHE")
