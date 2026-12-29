"""Display helpers (app_parts.display): SI prefixes, sign convention, titles, records."""

import math

import numpy as np
import pandas as pd
import pytest

from app_parts import display as dsp
from echemlab import provenance
from echemlab.params import Chemistry, Electrode, Waveform

US = dsp.Display(reference="Ag/AgCl (3 M KCl)", convention=dsp.US)
IUPAC = dsp.Display()


@pytest.mark.parametrize(
    "values, unit",
    [
        ([1e-6], "µA"),  # exactly 1 µA: the larger prefix
        ([999e-9], "nA"),  # just below: still nA
        ([999.96e-9], "µA"),  # shown as "1000 nA" at four figures: promoted
        ([-2.5e-5, 1e-7], "µA"),  # sign ignored, the largest magnitude decides
        ([3e-3, np.nan, -np.inf], "mA"),  # NaN and inf left out
        ([1e-15], "pA"),  # below the smallest prefix: pA, the scale that is left
        ([5e3], "A"),  # above the largest: A
        ([np.nan, np.nan], "µA"),  # nothing finite: the bench fallback
        ([0.0, 0.0], "µA"),  # all zero: the same fallback
        ([], "µA"),
    ],
)
def test_si_scale_picks_one_prefix_from_the_largest_magnitude(values, unit):
    """Boundaries, negative currents, NaN, empty input and the ends of the prefix range."""
    label, factor = dsp.si_scale(values)
    assert label == unit
    finite = [abs(v) for v in values if math.isfinite(v) and v != 0]
    if finite and 1e-12 <= max(finite) < 1e3:
        assert 1 <= float(f"{max(finite) / factor:.4g}") < 1000


def test_si_scale_takes_other_units():
    """Charges and CA slopes take the same prefixes."""
    assert dsp.si_scale([2e-7], "C") == ("nC", 1e-9)
    assert dsp.si_scale([4e-5], "A·s½")[0] == "µA·s½"


def test_fmt_si_formats_one_value():
    """'15.89 µA', negative kept, NaN said as such."""
    assert dsp.fmt_si(1.589e-5) == "15.89 µA"
    assert dsp.fmt_si(-3.2e-9, digits=2) == "-3.2 nA"
    assert dsp.fmt_si(float("nan")) == "nan A"


def test_scaled_currents_one_scale_per_overlay_and_the_display_sign():
    """Two traces share the scale of the larger; US flips the sign, magnitudes do not."""
    df = pd.DataFrame({"a": [1e-6, -2e-5], "b": [3e-9, 0.0]})
    out, unit = dsp.scaled_currents(df, ["a", "b"], IUPAC)
    assert unit == "µA" and out["a"].tolist() == pytest.approx([1.0, -20.0])
    assert out["b"].tolist() == pytest.approx([0.003, 0.0])
    us, _ = dsp.scaled_currents(df, ["a"], US)
    assert us["a"].tolist() == pytest.approx([-1.0, 20.0])
    mag, _ = dsp.scaled_currents(df, ["a"], US, signed=False)
    assert mag["a"].tolist() == pytest.approx([1.0, -20.0])
    assert df["a"].tolist() == [1e-6, -2e-5]  # the SI frame is left as it was


def test_axis_titles_name_the_reference_and_the_sign():
    """'E / V vs <ref>', or the reference marked unspecified; cathodic positive marked."""
    assert dsp.potential_title(US) == "E / V vs Ag/AgCl (3 M KCl)"
    assert dsp.potential_title(IUPAC) == "E / V (reference unspecified)"
    assert dsp.current_title("µA", IUPAC) == "I / µA"
    assert dsp.current_title("nA", US) == "I / nA (cathodic positive)"
    assert dsp.x_title("time_s", US) == "t / s"


def test_deviation_text_percent_for_currents_mv_for_potentials():
    """The deviation column's units: % for currents and charges, mV for potentials, a dash
    where undefined."""
    assert dsp.deviation_text(1.01e-5, 1e-5, "A") == "+1.00 %"
    assert dsp.deviation_text(0.98e-6, 1e-6, "C") == "-2.00 %"
    assert dsp.deviation_text(0.1032, 0.1, "V") == "+3.20 mV"
    assert dsp.deviation_text(1e-6, 0.0, "A") == "—"
    assert dsp.deviation_text(float("nan"), 1e-6, "A") == "—"


@pytest.mark.parametrize(
    "name, label, unit",
    [
        ("Randles–Ševčík |ip| (reversible), A", "Randles–Ševčík |ip| (reversible)", "A"),
        ("Complete conversion, ΣnFAΓ (C)", "Complete conversion, ΣnFAΓ", "C"),
        ("Peak potential, E_r of Laviron 1980 eq. 41 (V)",
         "Peak potential, E_r of Laviron 1980 eq. 41", "V"),
        ("Something else", "Something else", ""),
    ],
)  # fmt: skip
def test_split_unit_reads_the_closed_form_names(name, label, unit):
    """engine.reference_values and surface_references name their unit at the end."""
    assert dsp.split_unit(name) == (label, unit)


def test_display_record_says_exports_stay_si_iupac():
    """The manifest's record: reference, convention, units shown, and the export note."""
    rec = dsp.display_record(US, current="µA")
    assert rec["reference_electrode"] == "Ag/AgCl (3 M KCl)"
    assert rec["sign_convention"] == dsp.CONVENTIONS[dsp.US]
    assert rec["units_shown"] == {"current": "µA"}
    assert "IUPAC" in rec["note"] and "SI" in rec["note"]


def test_manifest_without_display_records_an_unspecified_reference():
    """Batch and fit_folder manifests carry the reference electrode too, unspecified."""
    man = provenance.manifest(Chemistry(), Electrode(), Waveform(), kind="simulation")
    assert man["display"] == {"reference_electrode": "unspecified"}
    assert man["units"]["current"] == "A, IUPAC (anodic positive)"
    rec = dsp.display_record(US)
    man = provenance.manifest(Chemistry(), Electrode(), Waveform(), kind="simulation",
                              display=rec)  # fmt: skip
    assert man["display"]["reference_electrode"] == "Ag/AgCl (3 M KCl)"


# ------------------------------------------------------------------ regressions
def test_fmt_si_promotes_on_the_precision_it_prints():
    """999.6 nA at three figures is '1 µA', not '1e+03 nA'."""
    assert dsp.fmt_si(999.6e-9, digits=3) == "1 µA"
    assert dsp.fmt_si(999.6e-9) == "999.6 nA"


def test_solution_chip_gate_centres_on_e_half_and_the_bulk_direction():
    """Unequal D moves the wave to E½: a step 0.21 V past E⁰′ is short of the plateau when
    D_Ox/D_Red = 1e4, past it at −0.5 V; EC, a reduced bulk swept down and a sphere: no."""
    from app_parts.simulate_tab import solution_check_applies

    planar = Electrode.disc(1.5)
    ca = Waveform(technique="CA", E_start=0.21, E_step=-0.21)
    assert solution_check_applies(Chemistry(), planar, ca)
    uneq = Chemistry(D_ox_cm2_s=7e-6, D_red_cm2_s=7e-10)
    assert not solution_check_applies(uneq, planar, ca)
    assert solution_check_applies(uneq, planar, Waveform(technique="CA", E_start=0.21, E_step=-0.5))
    cv = Waveform(technique="CV")
    assert solution_check_applies(Chemistry(), planar, cv)
    assert not solution_check_applies(Chemistry(mechanism="EC"), planar, cv)
    assert not solution_check_applies(Chemistry(c_ox_mM=0, c_red_mM=1), planar, cv)
    assert solution_check_applies(
        Chemistry(c_ox_mM=0, c_red_mM=1), planar, Waveform(E_start=-0.5, E_vertex=0.5)
    )
    assert not solution_check_applies(Chemistry(), Electrode(geometry="sphere"), cv)


def test_surface_chip_gate_centres_a_square_on_its_apparent_e_r():
    """E⁰′ = 0, pKa 0 and 16 at pH 0: E_r ≈ 0.93 V, so a ±0.3 V sweep misses the peak."""
    from app_parts.simulate_tab import surface_window_clears
    from echemlab.surface import SurfaceModel, SurfaceSquare

    sq = SurfaceModel(square=SurfaceSquare(pH=0.0, pKa_ox=0.0, pKa_red=16.0))
    assert not surface_window_clears(sq, Waveform(technique="LSV", E_start=-0.3, E_vertex=0.3))
    assert surface_window_clears(sq, Waveform(technique="LSV", E_start=-0.3, E_vertex=1.5))
    assert surface_window_clears(SurfaceModel(), Waveform(E_start=-0.3, E_vertex=0.3))


def test_signed_tables_follow_the_display_sign():
    """Peak and series tables flip signed currents under US (titles marked), magnitudes and
    the IUPAC frame are left alone."""
    from app_parts.peaks_panel import peak_table

    row = {"source": "measured", "file": "a", "v_Vs": 0.1, "status": "ok",
           "f_Ip_A": -2e-6, "f_Q_C": -1e-7, "Ip_ratio": 0.9}  # fmt: skip
    iupac, us = peak_table([row]), peak_table([row], -1.0)
    assert iupac["Ip fwd (µA)"].iloc[0] == pytest.approx(-2.0)
    assert us["Ip fwd (µA, cathodic +)"].iloc[0] == pytest.approx(2.0)
    # one SI prefix per quantity: 1e-7 C reads 100 nC, not 0.1 µC
    assert us["Q fwd (nC, cathodic +)"].iloc[0] == pytest.approx(100.0)
    assert us["|Ip rev / Ip fwd|"].iloc[0] == pytest.approx(0.9)
    t = pd.DataFrame({"ip_f_A": [-1e-5], "dEp_V": [0.059]})
    shown = dsp.signed_columns(t, ["ip_f_A", "absent"], US)
    assert shown["ip_f_A"].iloc[0] == 1e-5 and shown["dEp_V"].iloc[0] == 0.059
    assert t["ip_f_A"].iloc[0] == -1e-5


def test_display_record_gives_the_rhe_offset_of_the_anchor_and_of_the_run():
    """Against RHE the record gives the offset at the pH the E⁰ refer
    to (pH_ref) and at the pH the run used."""
    from echemlab import reference as refel
    from echemlab.mechanism import ElectronTransfer, MechanismSpec, SpeciesSpec

    spec = MechanismSpec("p", (SpeciesSpec("O", 1e-5, 1.0), SpeciesSpec("R", 1e-5)),
                         (ElectronTransfer("O", "R", 0.3, protons=1),), pH=9.0)  # fmt: skip
    shown = dsp.Display(reference="RHE", working=refel.Working("RHE", custom=False))
    rec = dsp.display_record(shown, model=spec)["reference"]
    assert rec["pH"] == 0.0 and rec["offset_V_vs_SHE"] == 0.0
    run = rec["offset_V_vs_SHE_per_run"]
    assert run == [{"pH": 9.0, "offset_V_vs_SHE": pytest.approx(-9 * refel.nernst_slope())}]
    custom = dsp.display_record(dsp.Display(reference="SCE"))["reference"]
    assert custom["name"] == "SCE" and custom["offset_V_vs_SHE"] is None


def test_peak_ph_reference_slope_vs_rhe_is_zero_for_one_proton_per_electron():
    """The Nernstian reference of the pH trends follows the working
    reference: −59 mV/pH vs SHE, 0 vs RHE for 1H⁺/1e⁻, +29.6 mV/pH for 1H⁺/2e⁻."""
    from app_parts.peaks_panel import ph_table

    base = {"source": "data", "f_status": "ok", "r_status": "ok", "cycle": 1}
    rows = [dict(base, file=str(p), pH=p, E_half_V=0.5, f_Ep_V=0.5, r_Ep_V=0.5)
            for p in (3.0, 5.0, 7.0)]  # fmt: skip
    col = "d E1/2 / d pH (mV/pH)"
    she = ph_table(rows, (1, 1, ""))
    rhe = ph_table(rows, (1, 1, ""), rhe=True)
    assert she[col].iloc[-1] == pytest.approx(-59.16, abs=0.01)
    assert rhe[col].iloc[-1] == pytest.approx(0.0, abs=1e-9) and "vs RHE" in rhe["source"].iloc[-1]
    assert ph_table(rows, (1, 2, ""), rhe=True)[col].iloc[-1] == pytest.approx(29.58, abs=0.01)
