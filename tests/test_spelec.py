"""DropView SPELEC .exp reader (echemlab.spelec) on synthetic files built like real ones.

The layout mirrors 804 real files (DropView SPELEC 3.2.2 and 3.69: CV, LSV, AD, MAD, OCP,
with and without spectra) read while writing the reader; those files are project data and
stay out of the repository. Set ECHEMLAB_EXP_DIR to a folder of real .exp files to also
run the reader over them.
"""

import gzip
import math
import os
from pathlib import Path

import numpy as np
import pytest

from echemlab import io, limits, palmsens, spelec


def _join(values) -> str:
    return ",".join(repr(float(v)) for v in values)


def _cv_points(e0=0.1, v1=-0.5, v2=0.1, step=0.002, rate=0.1):
    """One CV scan as DropView writes it: e0 → v1 → v2 → e0, both ends included."""
    legs = [(e0, v1), (v1, v2), (v2, e0)]
    E = [e0]
    for a, b in legs:
        n = int(round(abs(b - a) / step))
        if n:
            E.extend(np.linspace(a, b, n + 1)[1:])
    E = np.array(E)
    t = np.arange(E.size) * step / rate
    i_uA = 5.0 * np.sin(np.linspace(0, 2 * np.pi, E.size))
    return t, E, i_uA


def _exp(tech: str, params: dict, curves: list[tuple] | None = None, spectra=None,
         version: str = "3.69", gz: bool = True, prolog: str = "") -> bytes:  # fmt: skip
    """Bytes of a .exp: gzip of the XML DropView writes (CRLF, comma-separated values)."""
    chan = ("Ebegin", "Evtx1", "Evtx2", "Eend", "E", "Current")
    common = "".join(f'<parameter id="{k}">{v}</parameter>' for k, v in params.items()
                     if k not in chan)  # fmt: skip
    channel = "".join(f'<parameter id="{k}">{v}</parameter>' for k, v in params.items()
                      if k in chan)  # fmt: skip
    eq = ""
    for k, (t, E, i) in enumerate(curves or [], 1):
        eq += (f'<eqcurve channel="0" color="-1" name="EcCurve_ch1_{k}" sg="" visible="1">'
               f"<points><time>{_join(t)}</time><potential>{_join(E)}</potential>"
               f"<i1>{_join(i)}</i1><i2>{_join(np.zeros(len(t)))}</i2>"
               "</points></eqcurve>")  # fmt: skip
    wl = np.linspace(205.0, 1000.0, 8)
    spec = ""
    if spectra is not None:
        spec = "".join(f'<spectrum color="-1" data="{_join(row)}" name="Spectrum_{k}" '
                       f'sg="" time="{0.5 * k}" visible="1"/>'
                       for k, row in enumerate(spectra))  # fmt: skip
    xml = (
        '<?xml version="1.0" encoding="UTF-8" standalone="no"?>\r\n' + prolog + "<root>\r\n"
        f'<file softwareversion="{version}" type="normal" version="1"/>\r\n<experiments>\r\n'
        f'<experiment devicemodel="SPELEC" name="Experiment_1" visible="1">\r\n'
        f'<tech id="{tech}"><interval>0.02</interval><numchannels>1</numchannels>'
        "<cellon>false</cellon><pretreatmentUserParameters>"
        '<parameter id="Econd">0.0</parameter><parameter id="tcond">0.0</parameter>'
        '<parameter id="Edep">0.0</parameter><parameter id="tdep">0.0</parameter>'
        '<parameter id="tequil">3.0</parameter></pretreatmentUserParameters>'
        f"<commonUserParameters>{common}</commonUserParameters>"
        f'<channelUserParameters><channel id="0">{channel}</channel></channelUserParameters>'
        "</tech>\r\n"
        '<opticalmethod integrationtime="200.0" scanstoavg="1"/>'
        '<representation-mode><eq-representation value="Current vs. Potential"/>'
        '<spectrum-representation value="Counts"/></representation-mode>'
        f"<eqcurves>{eq}</eqcurves><eclcurves/><nscan-ecl-curves/><nscan-ec-curves/>"
        f'<dark color="-1" data="{_join(np.ones(8))}" name="Dark" wavelength="{_join(wl)}"/>'
        f'<reference color="-1" data="{_join(2 * np.ones(8))}" name="Reference" '
        f'wavelength="{_join(wl)}"/>'
        f'<spectrums interval="0" laserwavelength="200.0" wavelength="{_join(wl)}">{spec}'
        "</spectrums></experiment>\r\n</experiments>\r\n</root>\r\n"
    ).encode()
    return gzip.compress(xml) if gz else xml


CV = {"Estep": 0.002, "Srate": 0.1, "nscans": 1.0, "Current": 5.0,
      "Ebegin": 0.1, "Evtx1": -0.5, "Evtx2": 0.1}  # fmt: skip


@pytest.mark.parametrize("version", ["3.2.2", "3.69"])
def test_single_scan_cv_reads_in_si_with_its_method(version):
    """A CV: one curve, current µA → A, the method's values named as palmsens names them."""
    t, E, i = _cv_points()
    (c,) = spelec.read_exp(_exp("CV", CV, [(t, E, i)], version=version))
    assert isinstance(c, palmsens.Curve)
    assert c.technique == "CV" and c.label == "Experiment_1"
    assert list(c.table.columns) == ["Time (s)", "Potential (V)", "Current (A)"]
    np.testing.assert_allclose(c.table["Current (A)"], i * 1e-6)
    np.testing.assert_allclose(c.table["Potential (V)"], E)
    assert c.meta["scan_rate_V_s"] == 0.1 and c.meta["dropview_E_step_V"] == 0.002
    assert "E_step_V" not in c.meta  # not PalmSens's staircase default
    assert c.meta["E_vertex1_V"] == -0.5 and c.meta["dropview_version"] == version
    assert not c.meta.get("incomplete") and not c.meta.get("irregular_E_steps")
    rate, source = palmsens.scan_rate(c.table, c.meta)
    assert rate == 0.1 and source == "instrument method"


def test_plain_xml_reads_too():
    """An .exp written without gzip (none seen, cheap to accept) reads the same."""
    t, E, i = _cv_points()
    (c,) = spelec.read_exp(_exp("CV", CV, [(t, E, i)], gz=False))
    assert len(c.table) == E.size


def test_concatenated_scans_are_split_and_a_stopped_last_scan_is_marked():
    """3.2.2 writes a multi-scan CV as one curve; each scan is path/Estep + 1 points."""
    t, E, i = _cv_points()
    n = E.size  # 601: 1.2 V / 2 mV + 1
    assert n == 601
    E3 = np.concatenate([E, E, E[:200]])
    t3 = np.arange(E3.size) * 0.02
    i3 = np.concatenate([i, 2 * i, 3 * i[:200]])
    curves = spelec.read_exp(_exp("CV", {**CV, "nscans": 3.0}, [(t3, E3, i3)]))
    assert [len(c.table) for c in curves] == [n, n, 200]
    assert [c.meta["scan"] for c in curves] == [1, 2, 3]
    assert curves[2].meta["incomplete"] and curves[2].label.endswith("· scan 3 (stopped)")
    assert not curves[0].meta.get("incomplete")
    np.testing.assert_allclose(curves[1].table["Current (A)"], 2 * i * 1e-6)


def test_one_curve_per_scan_is_kept_as_stored():
    """3.69 may write one eqcurve per scan; the last is often one point short: complete."""
    t, E, i = _cv_points()
    curves = spelec.read_exp(_exp("CV", {**CV, "nscans": 2.0}, [(t, E, i), (t[:-1], E[:-1],
                                                                          i[:-1])]))  # fmt: skip
    assert len(curves) == 2
    assert not any(c.meta.get("incomplete") for c in curves)
    assert [c.label for c in curves] == ["Experiment_1 · scan 1", "Experiment_1 · scan 2"]
    # two steps short is a stop
    (t2, E2, i2) = (t[:-2], E[:-2], i[:-2])
    (c,) = spelec.read_exp(_exp("CV", CV, [(t2, E2, i2)]))
    assert c.meta.get("incomplete")


def test_split_refused_when_the_method_does_not_match_the_potential():
    """A concatenated curve whose scans are not the method's length is refused, not cut wrong."""
    t, E, i = _cv_points()
    E2 = np.concatenate([E[:-50], E])  # first scan 50 points short
    with pytest.raises(ValueError, match="not E_begin"):
        spelec.read_exp(_exp("CV", {**CV, "nscans": 2.0}, [(np.arange(E2.size) * 0.02, E2,
                                                              np.zeros(E2.size))]))  # fmt: skip


def test_fast_scan_with_skipped_steps_is_complete_but_irregular():
    """At 2 ms sampling DropView skips potential steps: complete sweep, irregular steps."""
    t, E, i = _cv_points(rate=1.0)
    keep = np.ones(E.size, bool)
    keep[10:400:8] = False  # drop ~50 points, as a 1 V/s file does (553 of 601)
    (c,) = spelec.read_exp(_exp("CV", {**CV, "Srate": 1.0}, [(t[keep], E[keep], i[keep])]))
    assert not c.meta.get("incomplete")
    assert c.meta["irregular_E_steps"] is True


def test_lsv_ad_ocp_mad():
    """LSV ends at Eend; AD is a CA without its zero potential; OCP without its zero current."""
    E = np.arange(0.1, 0.9 + 1e-9, 0.002)
    t = np.arange(E.size) * 0.04
    lsv = {"Estep": 0.002, "Srate": 0.05, "Current": 5.0, "Ebegin": 0.1, "Eend": 0.9}
    (c,) = spelec.read_exp(_exp("LSV", lsv, [(t, E, np.ones(E.size))]))
    assert c.technique == "LSV" and c.meta["E_end_V"] == 0.9 and not c.meta.get("incomplete")
    (s,) = spelec.read_exp(_exp("LSV", lsv, [(t[:100], E[:100], np.ones(100))]))
    assert s.meta["incomplete"]

    tt = np.arange(0, 120, 0.2)
    i = 30.0 / np.sqrt(tt + 0.2)
    ad = {"Interval": 0.2, "t": 120.0, "Current": 5.0, "E": 0.5}
    (ca,) = spelec.read_exp(_exp("AD", ad, [(tt, np.zeros(tt.size), i)]))
    assert ca.technique == "CA"
    # PalmSens CA's columns, the method's E in the potential column (Codex chunk 2 #2)
    assert list(ca.table.columns) == ["Time (s)", "Potential (V)", "Current (A)"]
    assert (ca.table["Potential (V)"] == 0.5).all()
    no_e = {k: v for k, v in ad.items() if k != "E"}
    (bare,) = spelec.read_exp(_exp("AD", no_e, [(tt, np.zeros(tt.size), i)]))
    assert list(bare.table.columns) == ["Time (s)", "Current (A)"]
    assert ca.meta["E_V"] == 0.5 and ca.meta["t_run_s"] == 120.0

    ocp = {"Interval": 0.5, "t": 60.0}
    (o,) = spelec.read_exp(_exp("OCP", ocp, [(tt[:121], np.full(121, 0.2), np.zeros(121))]))
    assert o.technique == "OCP" and list(o.table.columns) == ["Time (s)", "Potential (V)"]

    mad = {"Interval": 0.1, "Repeat": 1.0, "E1": 0.1, "t1": 1.0}
    (m,) = spelec.read_exp(_exp("MAD", mad, [(tt[:20], np.full(20, 0.1), np.ones(20))]))
    assert m.technique == "MAD"


def test_spectra():
    """read_spectra: wavelengths, one row per spectrum with its time, dark and reference."""
    rows = np.arange(24, dtype=float).reshape(3, 8)
    s = spelec.read_spectra(_exp("LSV", {"Estep": 0.002, "Srate": 0.05}, None, spectra=rows))
    assert s.counts.shape == (3, 8) and s.wavelength_nm.size == 8
    np.testing.assert_allclose(s.counts, rows)
    np.testing.assert_allclose(s.time_s, [0.0, 0.5, 1.0])
    np.testing.assert_allclose(s.dark, np.ones(8))
    np.testing.assert_allclose(s.reference, 2 * np.ones(8))
    assert s.meta["representation"] == "Counts"
    with pytest.raises(ValueError, match="no electrochemical curve"):
        spelec.read_exp(_exp("LSV", {"Estep": 0.002, "Srate": 0.05}, None, spectra=rows))
    t, E, i = _cv_points()
    with pytest.raises(ValueError, match="no spectra"):
        spelec.read_spectra(_exp("CV", CV, [(t, E, i)]))
    bad = rows[:, :5]
    with pytest.raises(ValueError, match="5 values for 8 wavelengths"):
        spelec.read_spectra(_exp("LSV", {}, None, spectra=bad))


def test_refusals():
    """Not gzip/XML, truncated gzip, DTDs, mismatched arrays, non-numbers: a ValueError."""
    with pytest.raises(ValueError, match="XML unreadable"):
        spelec.read_exp(b"Potential/V, Current/A\n0.1, 1e-6\n")
    t, E, i = _cv_points()
    good = _exp("CV", CV, [(t, E, i)])
    with pytest.raises(ValueError, match="truncated|gzip unreadable"):
        spelec.read_exp(good[: len(good) // 2])
    bomb = '<!DOCTYPE root [<!ENTITY a "aaaaaaaaaa">]>\r\n'
    with pytest.raises(ValueError, match="DOCTYPE or ENTITY"):
        spelec.read_exp(_exp("CV", CV, [(t, E, i)], prolog=bomb))
    with pytest.raises(ValueError, match="different lengths"):
        spelec.read_exp(_exp("CV", CV, [(t, E[:-3], i)]))
    xml = gzip.decompress(good).replace(b"<i1>", b"<i1>abc,", 1)
    with pytest.raises(ValueError, match="not a number"):
        spelec.read_exp(gzip.compress(xml))
    with pytest.raises(ValueError, match="no experiments"):
        spelec.read_exp(gzip.compress(b"<root><file/></root>"))


def test_budgets():
    """A gzip bomb stops at max_text_chars; points past max_rows are refused by name."""
    bomb = gzip.compress(b"<root>" + b" " * 2_000_000 + b"</root>")
    assert len(bomb) < 10_000
    with limits.applied(limits.Limits(max_text_chars=1_000_000)):
        with pytest.raises(limits.LimitError, match="max_text_chars"):
            spelec.read_exp(bomb)
    t, E, i = _cv_points()
    with limits.applied(limits.Limits(max_rows=100)):
        with pytest.raises(limits.LimitError, match="max_rows"):
            spelec.read_exp(_exp("CV", CV, [(t, E, i)]))


def test_is_exp():
    """The extension test is case-blind and exact."""
    assert spelec.is_exp("a/b/CV_100mVs.EXP") and not spelec.is_exp("x.expx")


REAL = os.environ.get("ECHEMLAB_EXP_DIR")


@pytest.mark.skipif(not REAL, reason="set ECHEMLAB_EXP_DIR to run over real .exp files")
def test_real_files_read():
    """Every real .exp reads or is refused as spectra-only, and every complete regular CV's
    E-vs-t rate is within 2 % of its method."""
    files = [f for f in sorted(Path(REAL).rglob("*.exp")) if not f.name.startswith("._")]
    assert files
    for f in files:
        try:
            curves = spelec.read_exp(f.read_bytes())
        except ValueError as exc:
            assert "no electrochemical curve" in str(exc), (f, exc)
            continue
        for c in curves:
            m = c.meta
            if c.technique != "CV" or m.get("incomplete") or m.get("irregular_E_steps"):
                continue
            rate, _ = io.detect_scan_rate(b"", "", c.table["Time (s)"], c.table["Potential (V)"])
            assert math.isclose(rate, c.scan_rate_V_s, rel_tol=0.02), (f.name, c.label, rate)


# ------------------------------------------------------------- hardening
def _xml(good: bytes) -> bytes:
    return gzip.decompress(good)


def test_utf16_cannot_hide_a_doctype():
    """a UTF-16 document with a DOCTYPE and an entity is refused, not expanded."""
    body = ('<?xml version="1.0" encoding="UTF-16"?><!DOCTYPE root [<!ENTITY a "0123456789">]>'
            "<root><experiments/></root>")  # fmt: skip
    for enc in ("utf-16", "utf-16-le", "utf-16-be"):
        with pytest.raises(ValueError, match="not UTF-8"):
            spelec.read_exp(gzip.compress(body.encode(enc)))
    with pytest.raises(ValueError, match="not UTF-8"):
        spelec.read_spectra(gzip.compress(body.encode("utf-16")))
    # any markup declaration, in any case and wherever it sits
    t, E, i = _cv_points()
    xml = _xml(_exp("CV", CV, [(t, E, i)]))
    for decl in (b"<!doctype root>", b"<!ELEMENT root ANY>"):
        bad = xml.replace(b"<experiments>", decl + b"<experiments>", 1)
        with pytest.raises(ValueError, match="DOCTYPE or ENTITY"):
            spelec.read_exp(gzip.compress(bad))
    # a comment is not a declaration
    ok = xml.replace(b"<experiments>", b"<!-- written by hand --><experiments>", 1)
    assert spelec.read_exp(gzip.compress(ok))


def test_unknown_encoding_is_a_value_error():
    """an unknown declared encoding is a ValueError from both readers, not LookupError."""
    bad = gzip.compress(b'<?xml version="1.0" encoding="nosuch"?><root><experiments/></root>')
    for reader in (spelec.read_exp, spelec.read_spectra):
        with pytest.raises(ValueError, match="not UTF-8"):
            reader(bad)
    with pytest.raises(ValueError, match="not UTF-8"):
        spelec.read_exp(gzip.compress(b"<root>\xff\xfe</root>"))  # invalid UTF-8 bytes


def test_split_count_is_budgeted_before_slicing():
    """a tiny method window over a long curve is refused by count, before slicing."""
    n = 20_000
    params = {**CV, "nscans": 3.0, "Estep": 0.001, "Ebegin": 0.0, "Evtx1": 0.001, "Evtx2": 0.0}
    curve = (np.arange(n) * 0.01, np.zeros(n), np.zeros(n))
    with pytest.raises(limits.LimitError, match="max_measurements"):
        spelec.read_exp(_exp("CV", params, [curve]))


def test_empty_fields_are_refused_not_skipped():
    """an empty field would shift one column against the others: refused."""
    t, E, i = _cv_points()
    xml = _xml(_exp("CV", CV, [(t, E, i)]))
    for old, new in ((b"<time>0.0,", b"<time>0.0,,"), (b"</potential>", b",</potential>"),
                     (b"<i1>", b"<i1>,")):  # fmt: skip
        with pytest.raises(ValueError, match="empty or not a number"):
            spelec.read_exp(gzip.compress(xml.replace(old, new, 1)))


def test_trailing_gzip_data_is_refused():
    """bytes after the gzip member are not part of the file: refused."""
    t, E, i = _cv_points()
    good = _exp("CV", CV, [(t, E, i)])
    with pytest.raises(ValueError, match="data after the gzip stream"):
        spelec.read_exp(good + gzip.compress(b"not XML"))


def test_empty_curve_is_refused():
    """an eqcurve with empty arrays is not a complete zero-point curve."""
    with pytest.raises(ValueError, match="a curve without points"):
        spelec.read_exp(_exp("CV", CV, [(np.empty(0), np.empty(0), np.empty(0))]))


def test_irregular_concatenated_scans_are_refused_by_name():
    """concatenated scans with skipped steps cannot be split on the method's count:
    refused with the likely reason (none seen in 804 real files)."""
    t, E, i = _cv_points(rate=1.0)
    keep = np.ones(E.size, bool)
    keep[10:400:8] = False
    E2 = np.concatenate([E[keep], E])
    with pytest.raises(ValueError, match="skipped or repeated potential steps"):
        spelec.read_exp(_exp("CV", {**CV, "nscans": 2.0, "Srate": 1.0},
                             [(np.arange(E2.size) * 0.002, E2, np.zeros(E2.size))]))  # fmt: skip


# ----------------------------------------------------------- app integration
def test_app_reads_exp_blank_rate_from_the_method_and_ca_columns_match_palmsens():
    """a gzipped .exp blank has no text header: its rate comes from the method (a
    name without a rate used to drop it). DropView CA and PalmSens CA tables share
    their columns, so an upload mixing both maps them alike."""
    from test_palmsens import METHOD_CA, _array, _session

    from app_parts import data, fit_cv

    t, E, i = _cv_points(rate=0.1)
    raw = _exp("CV", CV, [(t, E, i)])
    ((name, df),) = data.read_file("blank.exp", raw)
    assert name == "blank.exp › Experiment_1" and df.attrs["technique"] == "CV"
    # the time column halves the method's rate: the method wins, as for PalmSens
    assert fit_cv.blank_rate(df, raw, "blank.exp", t * 2, E) == 0.1
    assert fit_cv.blank_rate(df.copy(), raw, "blank.exp", None, E) == 0.1

    tt = np.linspace(0.0, 2.0, 21)
    ad = {"Interval": 0.1, "t": 2.0, "Current": 5.0, "E": 0.1}
    ((_, dv),) = data.read_file("step.exp", _exp("AD", ad, [(tt, np.zeros(21), np.ones(21))]))
    ps = _session([{"Title": "Chronoamperometry", "Method": METHOD_CA, "DataSet": {"Values": [
        _array(0, "time", tt), _array(1, "potential", np.full(21, 0.1)),
        _array(2, "current", np.ones(21))]}}])  # fmt: skip
    ((_, dp),) = data.read_file("step.pssession", ps)
    assert list(dv.columns) == list(dp.columns)
