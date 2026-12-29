"""Peak diagnostics panel: surface-confined or diffusion-controlled, measured and fitted CVs.

Step 2 (Diagnose) of the Fit tab. The peak table is shown as soon as data are loaded, no fit
needed: E_p, I_p, ΔE_p, E₁/₂ and the rest per file and wave, currents in one SI prefix
and the display sign. Settings (baseline per sweep, waves per sweep with a range and a
baseline each, the pair of segments read) sit in an expander under it and are saved in the
session file (session.peak_key); the detailed charts, trends and comparison in another.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from app_parts import cycles_panel
from app_parts import display as dsp
from app_parts import restore as rs
from echemlab import deltaep, io, peaks
from echemlab import reference as refel
from echemlab.surface import SurfaceModel

# Width (px) of each diagnostic plot: two per row fit the main column at 1280 px; three of
# 250 px did not (the right-hand column was cut off).
PEAK_CHART_WIDTH = 280


PEAK_BASELINES = {
    "linear": "Linear, fitted in a window before the peak",
    "two_sided": "Linear through two windows, before and after the peak",
    "constant": "Constant, median of a window before the peak",
    "imodpoly": "Polynomial with iterative peak exclusion (pybaselines imodpoly)",
    "modpoly": "Polynomial, modified (pybaselines modpoly)",
    "two_point": "Straight line through the current at two potentials",
    "none": "None",
}
# Defaults per sweep: the forward sweep usually has a clean stretch before its wave; the
# reverse one starts on the forward wave's tail, so a line through both sides of its peak.
PEAK_DEFAULT = {"f": "linear", "r": "two_sided"}
SWEEP_NAMES = {"f": "Forward scan", "r": "Reverse scan"}


# (key in peaks.measure_cv, column title, factor to the displayed unit). Currents and
# charges ("A", "C") take one SI prefix per table (display.si_scale), in the display sign.
PEAK_COLUMNS = [
    ("f_Ep_V", "Ep fwd (V)", 1.0),
    ("f_Ip_A", "Ip fwd ({A})", "A"),
    ("f_Ep_half_V", "Ep − Ep/2 fwd (mV)", 1e3),
    ("f_tail", "tail fwd", 1.0),
    ("f_Q_C", "Q fwd ({C})", "C"),
    ("r_Ep_V", "Ep rev (V)", 1.0),
    ("r_Ip_A", "Ip rev ({A})", "A"),
    ("r_Ep_half_V", "Ep − Ep/2 rev (mV)", 1e3),
    ("r_tail", "tail rev", 1.0),
    ("r_Q_C", "Q rev ({C})", "C"),
    ("dEp_V", "ΔEp (mV)", 1e3),
    ("E_half_V", "E1/2 (V)", 1.0),
    ("Ip_ratio", "|Ip rev / Ip fwd|", 1.0),
]
PAIR_KEY = "pk_pair"  # forward segment read; 0 = automatic (deltaep.sweep_pair)
WAVES_KEY = "pk_nwaves"  # waves per sweep
CYCLES_KEY = "pk_cycles"  # every cycle read; off = the first cycle only
NIC_KEY = "pk_nic"  # Nicholson's reverse-peak ratio
# Columns added when several cycles are read, and when Nicholson's ratio is on.
CYCLE_COLUMNS = [
    ("Q_fwd_vs_prev", "Q fwd / previous cycle", 1.0),
    ("Q_fwd_vs_first", "Q fwd / first cycle", 1.0),
    ("Ip_fwd_vs_prev", "Ip fwd / previous cycle", 1.0),
    ("Ep_fwd_vs_prev_V", "Ep fwd shift from previous (mV)", 1e3),
]
NIC_COLUMNS = [
    ("nic_ratio", "|Ip rev / Ip fwd|, Nicholson", 1.0),
    ("nic_Ip_rev_A", "Ip rev, Nicholson ({A})", "A"),
]
# Every key the cycle, pH and Nicholson columns of peaks.csv carry (SI, as measured).
PEAK_EXPORT_COLUMNS = ["cycle", "cycle_note", "pH", *(k for k, _, _ in CYCLE_COLUMNS),
               "nic_status", "nic_warning", "nic_background", "nic_ratio", "nic_Ip_rev_A",
               "nic_Ip_fwd0_A", "nic_Ip_rev0_A", "nic_I_switch0_A",
               "nic_switch_past_mV"]  # fmt: skip


def wkey(wave: int, name: str) -> str:
    """Session key of a per-wave field: wave 1 keeps the unnumbered keys (pk_base_f,
    pk_wf0, ...), wave k ≥ 2 has its own (pk2_base_f, pk2_wf0, ...)."""
    return f"pk_{name}" if wave == 1 else f"pk{wave}_{name}"


@dataclass(frozen=True)
class PeakSettings:
    """Everything the peak measurement reads from step 2's form."""

    specs: tuple  # one peaks.BaselineSpec per wave (crop = the analysis range)
    ranges: tuple  # one (lo, hi) per wave, None = found from the peaks; (None,) for one wave
    smooth_V: float
    ru: float
    n: int  # electrons of the ideal references
    pair: int | None  # forward segment read; None = automatic
    cycles: bool = False  # every cycle; False = the first cycle only
    nicholson: bool = False  # Nicholson's reverse-peak ratio (one wave only)

    @property
    def spec(self) -> peaks.BaselineSpec:
        """The first wave's spec (the working plot's Diagnose windows)."""
        return self.specs[0]


def _window(label: str, key: str) -> tuple[float, float] | None:
    """Two optional potentials (V) side by side; None unless both are given."""
    a, b = st.columns(2)
    rs.take(f"{key}0")
    rs.take(f"{key}1")
    lo = a.number_input(f"{label} from", value=None, format="%.3f", key=f"{key}0",
                        placeholder="auto")  # fmt: skip
    hi = b.number_input(f"{label} to", value=None, format="%.3f", key=f"{key}1",
                        placeholder="auto")  # fmt: skip
    return (min(lo, hi), max(lo, hi)) if lo is not None and hi is not None else None


def _baseline_tabs(wave: int, nicholson: bool = False) -> dict:
    """Baseline method and windows (or points) of each sweep of one wave, in two tabs; with
    `nicholson`, the reverse tab also offers Nicholson's ratio (choice["nic"])."""
    choice = {"nic": False}
    for tab, tag in zip(st.tabs([SWEEP_NAMES["f"], SWEEP_NAMES["r"]]), ("f", "r")):
        with tab:
            names = list(PEAK_BASELINES)
            key = wkey(wave, f"base_{tag}")
            rs.take(key)
            method = st.selectbox(
                "Baseline", names, index=names.index(PEAK_DEFAULT[tag]),
                format_func=PEAK_BASELINES.get, key=key,
            )  # fmt: skip
            before = after = points = None
            if method in peaks.WINDOWED:
                before = _window("Window before the peak", wkey(wave, f"w{tag}"))
            if method == "two_sided":
                after = _window("Window after the peak", wkey(wave, f"a{tag}"))
            if method in peaks.POINTED:
                points = _window("Baseline through the potentials", wkey(wave, f"p{tag}"))
                if points is not None and points[0] == points[1]:
                    st.error("The two baseline potentials must differ: automatic used.")
                    points = None
            choice[tag] = (method, before, after, points)
            if tag == "r" and nicholson:
                rs.take(NIC_KEY)
                choice["nic"] = st.checkbox(
                    "Also Nicholson's reverse-peak ratio (zero-current axis)", key=NIC_KEY,
                    help="For a diffusion CV (E, or EC with kτ 0.05–1.25) whose reverse sweep "
                    "has no clean stretch for a baseline. Nicholson 1966, eq. 1: "
                    "|i_rev/i_fwd| = (i_rev)₀/(i_fwd)₀ + 0.485·(i_sp)₀/(i_fwd)₀ + 0.086, every "
                    "current read from the zero-current axis, i_sp at the switching "
                    "potential; about 1 % (2 % at worst) with the switch at least 60/n mV "
                    "past the forward peak. The zero axis is right only once the background "
                    "is removed: subtract a blank in step 1, or the value carries a warning. "
                    "Reported as a ratio and I_p,rev = ratio × the zero-axis forward peak; "
                    "no baseline is drawn.",
                )  # fmt: skip
    return choice


def pair_options(n_seg: int) -> list[int]:
    """Choices of the pair read: 0 (automatic), then each forward segment k (k, k + 1)."""
    stored = st.session_state.get(PAIR_KEY)
    top = max(n_seg - 1, stored if isinstance(stored, int) else 0)
    return list(range(top + 1))  # a loaded choice the files lack is kept and reported


def peak_spec_form(chem, n_seg: int = 2) -> PeakSettings:
    """Baseline of each sweep and wave, analysis range, smoothing, R_u correction, n, the
    pair of segments read and the number of waves."""
    st.caption(
        "Choose the baseline of each sweep in its tab. The forward sweep usually has a clean "
        "stretch before its wave (linear or constant there); the reverse one starts on the "
        "forward wave's tail, so a line through both sides of its peak (two windows) is the "
        "safer default. Leave a window empty for the automatic one (2–15 % of the sweep's "
        "span from its start, or back from its end for the window after the peak). A "
        "two-point line goes through the smoothed current at two potentials: two clicks on "
        "the working plot fill them."
    )
    c1, c2 = st.columns(2)
    rs.take(PAIR_KEY)
    opts = pair_options(n_seg)
    if st.session_state.get(PAIR_KEY) not in opts:
        st.session_state.pop(PAIR_KEY, None)
    pair = c1.selectbox(
        "Sweeps read", opts, key=PAIR_KEY,
        format_func=lambda k: ("automatic (first cycle)" if k == 0
                               else f"segments {k} and {k + 1}"),
        help="Segments are numbered on the working plot. Automatic reads the first cycle's "
        "forward and reverse sweeps (1-2, or 2-3 when the first leg is the shorter); choose "
        "the pair yourself when the potential alone cannot tell, as in 0 → -0.5 → 0.5 → 0 V "
        "with the wave at 0.25 V (it is on 2-3).",
    )  # fmt: skip
    rs.take(WAVES_KEY)
    n_waves = int(c2.number_input(
        "Waves per sweep", 1, peaks.MAX_WAVES, 1, key=WAVES_KEY,
        help="Several waves are measured one by one, each in its own potential range with "
        "its own baselines; the forward and reverse peaks of one range are paired (ΔE_p, "
        "E₁/₂, I_p ratio per wave). Ranges left empty are set from the forward sweep's most "
        "prominent peaks.",
    ))  # fmt: skip
    choices, ranges = [], []
    if n_waves == 1:
        choices.append(_baseline_tabs(1, nicholson=True))
        ranges.append(None)
    else:
        for wave, tab in enumerate(st.tabs([f"Wave {k}" for k in range(1, n_waves + 1)]), 1):
            with tab:
                ranges.append(_window("Potential range of this wave", wkey(wave, "rng")))
                choices.append(_baseline_tabs(wave))
    c1, c2, c3, c4 = st.columns([1, 1, 2, 1])
    rs.take("pk_smooth")
    smooth_mV = c1.number_input("Smoothing (mV)", 0.0, 50.0, 4.0, 1.0, key="pk_smooth")
    rs.take("pk_order")
    order = c2.number_input("Polynomial order", 0, 6, 1, key="pk_order",
                            help="For modpoly and imodpoly.")  # fmt: skip
    ru = float(getattr(chem, "Ru_ohm", 0.0) or 0.0)
    rs.take("pk_ru")
    use_ru = c3.checkbox(
        f"Correct E − i·R_u (sidebar R_u = {ru:g} Ω)", value=ru > 0, disabled=ru == 0,
        key="pk_ru",
    )  # fmt: skip
    if isinstance(chem, SurfaceModel):
        n_default = chem.couples[0].n
    else:
        n_default = int(getattr(chem, "n", 1) or 1)
    rs.take("pk_n")
    n = c4.number_input("n (reference)", 1, 4, int(n_default), key="pk_n")
    crop = None
    rs.take("pk_crop_on")
    if st.checkbox(
        "Analysis range (leave out processes at the edges)", key="pk_crop_on",
        help="Only the points of each sweep inside this range are measured, after the sweeps "
        "are found on the whole CV. Use it to keep a second wave near the vertex or O₂ "
        "reduction out of the baseline and the charge. A peak that moves when the range is "
        f"widened by {peaks.CROP_PROBE_V * 1e3:.0f} mV is flagged.",
    ):  # fmt: skip
        crop = _window("Range", "pk_crop")
    rs.take(CYCLES_KEY)
    cycles = st.checkbox(
        "Every cycle (multi-cycle files)", key=CYCLES_KEY,
        help="Reads each cycle's pair of segments, two segments after the previous one, "
        "with the same settings: E_p, I_p and Q per wave and cycle, their change from the "
        "previous and the first cycle, and the charge kept per cycle (a film losing "
        "material). The first cycle is flagged as often anomalous, not dropped. Off: the "
        "first cycle only.",
    )  # fmt: skip
    specs = []
    for choice in choices:
        (mf, wf, af, pf), (mr, wr, ar, pr) = choice["f"], choice["r"]
        specs.append(peaks.BaselineSpec(mf, wf, wr, poly_order=int(order), method_r=mr,
                                        after_f=af, after_r=ar, crop=crop, points_f=pf,
                                        points_r=pr))  # fmt: skip
    return PeakSettings(tuple(specs), tuple(ranges), smooth_mV / 1000, ru if use_ru else 0.0,
                        int(n), int(pair) or None, bool(cycles),
                        n_waves == 1 and choices[0]["nic"])  # fmt: skip


def peak_rows(curves, spec, smooth_V: float, ru: float, pair: int | None = None
              ) -> list[dict]:  # fmt: skip
    """measure_cv on each (source, file, v, E, I); a failure becomes the row's status."""
    rows = []
    for source, name, v, E, i in curves:
        try:
            m = peaks.measure_cv(E, i, v, spec, Ru_ohm=ru, smooth_V=smooth_V, detail=True,
                                 pair=pair)  # fmt: skip
        except ValueError as exc:
            m = {"v_Vs": v, "status": str(exc)}
        rows.append({"source": source, "file": name, **m})
    return rows


def wave_rows(curves, ps: PeakSettings, blanked=frozenset(), layer: bool = False
              ) -> list[dict]:  # fmt: skip
    """peaks.measure_waves (measure_cycles with every cycle) on each (source, file, v, E,
    I): one row per curve, cycle and wave, with the wave's number, range and pairing; a
    failure becomes the rows' status. With Nicholson's ratio on (one wave), each row adds
    peaks.nicholson's keys for its cycle's pair; a file in `blanked` (and its fitted curve)
    counts as background removed. `layer`: the model is surface-confined, which the
    equation does not describe (a warning)."""
    rows = []
    for source, name, v, E, i in curves:
        try:
            measure = peaks.measure_cycles if ps.cycles else peaks.measure_waves
            ms = measure(E, i, v, ps.specs, ps.ranges, Ru_ohm=ps.ru, smooth_V=ps.smooth_V,
                         detail=True, pair=ps.pair)  # fmt: skip
        except ValueError as exc:
            ms = [{"v_Vs": v, "status": str(exc), "wave": k + 1, "wave_range_V": r,
                   "pairing": "no peak"} for k, r in enumerate(ps.ranges)]  # fmt: skip
        if ps.nicholson:
            pairs = peaks.cycle_pairs(E, ps.pair) if ps.cycles else [ps.pair]
            bg = "blank subtracted" if name in blanked else None
            for m in ms:
                p = pairs[int(m.get("cycle", 1)) - 1]
                m.update(peaks.nicholson(E, i, v, ps.n, bg, ps.ru, ps.smooth_V, p,
                                         crop=ps.specs[0].crop))  # fmt: skip
                if layer and m["nic_status"] == "ok":
                    msg = ("a surface-confined model: the equation is for diffusion (E, or "
                           "EC with kτ 0.05–1.25)")  # fmt: skip
                    prev = m.get("nic_warning")
                    m["nic_warning"] = f"{prev}; {msg}" if prev else msg
        rows += [{"source": source, "file": name, **m} for m in ms]
    return rows


def n_cycles(rows: list[dict]) -> int:
    """Cycles read in these rows (1 when only the first cycle is)."""
    return max((int(r.get("cycle", 1)) for r in rows), default=1)


def n_waves(rows: list[dict]) -> int:
    """Waves per sweep in these rows (1 for rows with no wave column)."""
    return max((int(r.get("wave", 1)) for r in rows), default=1)


def series_name(row: dict, waves: int, cycles: int = 1) -> str:
    """The source of a row, with its wave and cycle when there are several (trends,
    charts)."""
    name = row["source"] if waves == 1 else f"{row['source']}, wave {row.get('wave', 1)}"
    return name if cycles == 1 else f"{name}, cycle {row.get('cycle', 1)}"


def peak_table(rows: list[dict], sign: float = 1.0) -> pd.DataFrame:
    """Display table: one row per curve and wave, values in the units of PEAK_COLUMNS
    (currents and charges in one SI prefix each); peak currents and charges in the display
    sign (-1: cathodic positive, marked in their titles). Several cycles add a *cycle*
    column and the changes from cycle to cycle; Nicholson's ratio, its columns and status."""
    signed = {"f_Ip_A", "f_Q_C", "r_Ip_A", "r_Q_C", "nic_Ip_rev_A"}
    cycles = n_cycles(rows)
    nic = any("nic_status" in r for r in rows)
    columns = [*PEAK_COLUMNS, *(CYCLE_COLUMNS if cycles > 1 else ()),
               *(NIC_COLUMNS if nic else ())]  # fmt: skip
    scale = {}
    for unit in ("A", "C"):
        vals = [r.get(k) for r in rows for k, _, f in columns if f == unit]
        scale[unit] = dsp.si_scale([x for x in vals if isinstance(x, float)], unit)
    out = []
    for r in rows:
        status = r.get("status", "")
        if status != "ok":
            status = f"{status}: fwd {r.get('f_status', '–')}, rev {r.get('r_status', '–')}"
        row = {"source": r["source"], "file": r["file"], "v (V/s)": r["v_Vs"],
               "wave": int(r.get("wave", 1)), "sweeps": r.get("sweeps", "")}  # fmt: skip
        if cycles > 1:
            row["cycle"] = int(r.get("cycle", 1))
        for key, title, k in columns:
            val = r.get(key)
            if k in scale:
                label, factor = scale[k]
                k, title = 1 / factor, title.format(**{k: label})
            if key in signed and sign < 0:
                k, title = -k, title.replace(")", ", cathodic +)")
            row[title] = val * k if isinstance(val, float) else math.nan
        warns = [f"{tag}: {r[f'{tag[:1]}_warning']}" for tag in ("fwd", "rev")
                 if r.get(f"{tag[:1]}_warning")]  # fmt: skip
        if r.get("cycle_note"):
            warns.append(r["cycle_note"])
        row["status"] = "; ".join([status, *warns]) if warns else status
        row["pairing"] = r.get("pairing", "")
        if nic:
            row["Nicholson"] = "; ".join(x for x in (r.get("nic_status"), r.get("nic_warning"))
                                         if x)  # fmt: skip
        out.append(row)
    order = ["source", "v (V/s)", *(["cycle"] if cycles > 1 else []), "wave"]
    return pd.DataFrame(out).sort_values(order)


def slopes_table(rows: list[dict], n: int, T_K: float = 298.15) -> pd.DataFrame:
    """Series slopes per source, with the ideal layer and diffusion values below them.

    The flagged columns count the peaks next to their baseline window that went into the
    forward (I_p, E_p fwd) and reverse (E_p rev) trends, so the CSV carries the warning.
    """
    ref = peaks.reference(n, T_K)
    out = []
    waves, cycles = n_waves(rows), n_cycles(rows)
    for source in sorted({series_name(r, waves, cycles) for r in rows}):
        sel = [r for r in rows if series_name(r, waves, cycles) == source]
        flags = peaks.series_flags(sel)
        out.append({"source": source, **peaks.series_slopes(sel),
                    "flagged_fwd": flags["dEpf_dlogv_V"],
                    "flagged_rev": flags["dEpr_dlogv_V"]})  # fmt: skip
    for case in ("layer", "diffusion"):
        out.append({"source": f"ideal {case}", "dlogIp_dlogv": ref[case]["dlogIp_dlogv"],
                    "dlogQ_dlogv": ref[case]["dlogQ_dlogv"]})  # fmt: skip
    titles = {
        "dlogIp_dlogv": "d log Ip / d log v",
        "dlogQ_dlogv": "d log Q / d log v",
        "dEpf_dlogv_V": "d Ep fwd / d log v (V)",
        "dEpr_dlogv_V": "d Ep rev / d log v (V)",
        "flagged_fwd": "flagged fwd peaks used",
        "flagged_rev": "flagged rev peaks used",
    }
    return pd.DataFrame(out).rename(columns=titles)


def diagnostic_charts(rows: list[dict], n: int, T_K: float = 298.15) -> alt.VConcatChart | None:
    """Six diagnostics against v, data and fit, with the ideal layer and diffusion values."""
    ref = peaks.reference(n, T_K)
    recs = []
    waves, cycles = n_waves(rows), n_cycles(rows)
    for r in rows:
        if r.get("status") != "ok" and r.get("f_status") != "ok":
            continue
        recs.append({
            "source": series_name(r, waves, cycles), "file": r["file"], "v": r["v_Vs"],
            "Ip": abs(r.get("f_Ip_A", math.nan)),
            "Q": abs(r.get("f_Q_C", math.nan)),
            "dEp_mV": r.get("dEp_V", math.nan) * 1e3,
            # Nernstian ΔE_p at this file's own switch (Nicholson and Shain 1964, Table II)
            "dEp_ref_mV": peaks.diffusion_dep(r.get("switch_past_V", math.inf), n, T_K) * 1e3,
            "half_mV": r.get("f_Ep_half_V", math.nan) * 1e3,
            "tail": r.get("f_tail", math.nan),
            "Ep_f": r.get("f_Ep_V", math.nan),
            "Ep_r": r.get("r_Ep_V", math.nan),
        })  # fmt: skip
    if not recs:
        return None
    df = pd.DataFrame(recs)
    # Magnitudes on log axes: one SI prefix per chart, no sign to convert.
    i_unit, i_factor = dsp.si_scale(df["Ip"], "A")
    q_unit, q_factor = dsp.si_scale(df["Q"], "C")
    df["Ip"], df["Q"] = df["Ip"] / i_factor, df["Q"] / q_factor

    def chart(col, title, log_y=False, refs=(), ref_col=None, ref_name=""):
        d = df[np.isfinite(df[col]) & ((df[col] > 0) if log_y else True)]
        # a reference that changes from file to file (ΔEp: the switching potential)
        dr = df[np.isfinite(df[ref_col])].sort_values("v") if ref_col else df.iloc[:0]
        extra = dr[ref_col].to_numpy(float) if ref_col else []
        # the ideal lines share the axis: they count in its tick format
        ya = dsp.axis_kw(np.r_[d[col].to_numpy(float), [r[0] for r in refs], extra])
        base = alt.Chart(d).mark_line(point=True).encode(
            x=alt.X("v:Q", scale=alt.Scale(type="log"), title="v (V/s)", **dsp.axis_kw(d["v"])),
            y=alt.Y(f"{col}:Q", title=title, **ya,
                    scale=alt.Scale(type="log" if log_y else "linear", zero=False)),
            color=alt.Color("source:N", title=None),
            tooltip=["source", "file", "v", alt.Tooltip(f"{col}:Q", format=".4g")],
        )  # fmt: skip
        layers = [base]
        for value, dash, name in refs:
            rule = pd.DataFrame({"y": [value], "ideal": [name]})
            layers.append(alt.Chart(rule).mark_rule(color="gray", strokeDash=dash)
                          .encode(y=alt.Y("y:Q", **ya),
                                  tooltip="ideal:N"))  # fmt: skip
        if len(dr):
            line = dr[["v", ref_col]].rename(columns={ref_col: "y"}).assign(ideal=ref_name)
            x = alt.X("v:Q", scale=alt.Scale(type="log"), title="v (V/s)", **dsp.axis_kw(d["v"]))
            tip = ["ideal:N", alt.Tooltip("y:Q", format=".1f")]
            layers.append(alt.Chart(line).mark_line(color="gray", strokeDash=[2, 2])
                          .encode(x=x, y=alt.Y("y:Q", **ya), tooltip=tip))  # fmt: skip
        return alt.layer(*layers).properties(width=PEAK_CHART_WIDTH, height=190)

    lay, dif = ref["layer"], ref["diffusion"]
    ep = df.melt(id_vars=["source", "file", "v"], value_vars=["Ep_f", "Ep_r"],
                 var_name="sweep", value_name="Ep")  # fmt: skip
    ep = ep[np.isfinite(ep["Ep"])]
    ep_chart = alt.Chart(ep).mark_line(point=True).encode(
        x=alt.X("v:Q", scale=alt.Scale(type="log"), title="v (V/s)", **dsp.axis_kw(ep["v"])),
        y=alt.Y("Ep:Q", title=dsp.potential_title(dsp.settings(), "Ep fwd and rev"),
                scale=alt.Scale(zero=False), **dsp.axis_kw(ep["Ep"])),
        color=alt.Color("source:N", title=None),
        strokeDash=alt.StrokeDash("sweep:N", title=None),
        tooltip=["source", "file", "v", "sweep", alt.Tooltip("Ep:Q", format=".4f")],
    ).properties(width=PEAK_CHART_WIDTH, height=190)  # fmt: skip
    row1 = alt.hconcat(
        chart("Ip", f"|Ip fwd| ({i_unit}) — layer ∝ v, diffusion ∝ v^½", log_y=True),
        chart("Q", f"|Q fwd| ({q_unit}) — layer constant, diffusion ∝ v^-½", log_y=True),
    )
    row2 = alt.hconcat(
        chart("dEp_mV", "ΔEp (mV)", refs=((lay["dEp_V"] * 1e3, [6, 3], "layer, reversible"),),
              ref_col="dEp_ref_mV",
              ref_name="diffusion, Nernstian, at each file's switch (Nicholson–Shain Table II)"),
        chart("half_mV", "Ep − Ep/2 fwd (mV)",
              refs=((lay["Ep_half_V"] * 1e3, [6, 3], "layer, reversible"),
                    (dif["Ep_half_V"] * 1e3, [2, 2], "diffusion, Nernstian"))),
    )  # fmt: skip
    row3 = alt.hconcat(
        chart("tail", "I(Ep + 100 mV) / Ip fwd",
              refs=((lay["tail"], [6, 3], "layer, reversible"),
                    *(((dif["tail"], [2, 2], "diffusion, Nernstian (n = 1, 25 °C)"),)
                      if math.isfinite(dif["tail"]) else ()))),
        ep_chart,
    )  # fmt: skip
    return alt.vconcat(row1, row2, row3)


def peak_cv_chart(row: dict, crop: tuple[float, float] | None = None) -> alt.LayerChart:
    """One curve with its smoothed current, each sweep's baseline and the peaks marked.

    A sweep with a warning draws its baseline dashed in orange; the analysis range, if any,
    is shaded. Currents in one SI prefix for the whole chart, in the display sign.
    """
    shown = dsp.settings()
    traces = [np.ravel(row[f"{t}_{c}"]) for t in "fr" if f"{t}_E" in row for c in ("I", "base")]
    unit, factor = dsp.si_scale(np.concatenate(traces) if traces else [], "A")
    k = shown.sign / factor
    parts, marks = [], []
    for tag, sweep in (("f", "forward"), ("r", "reverse")):
        if f"{tag}_E" not in row:
            continue
        E, base = row[f"{tag}_E"], row[f"{tag}_base"]
        flagged = "flagged baseline" if row.get(f"{tag}_warning") else "baseline"
        parts += [
            pd.DataFrame({"E": E, "I": row[f"{tag}_I"] * k, "curve": "measured", "sweep": sweep}),
            pd.DataFrame({"E": E, "I": row[f"{tag}_I_smooth"] * k, "curve": "smoothed",
                          "sweep": sweep}),
            pd.DataFrame({"E": E, "I": base * k, "curve": flagged, "sweep": sweep}),
        ]  # fmt: skip
        if row.get(f"{tag}_status") == "ok":
            o = np.argsort(E)
            b = float(np.interp(row[f"{tag}_Ep_V"], E[o], base[o]))
            marks.append({"E": row[f"{tag}_Ep_V"], "I": (b + row[f"{tag}_Ip_A"]) * k,
                          "peak": f"Ep {sweep} = {row[f'{tag}_Ep_V']:.3f} V"})  # fmt: skip
    df = pd.concat(parts, ignore_index=True).reset_index(names="idx")
    # every layer the same, from everything drawn
    xa = dsp.axis_kw(np.r_[df["E"].to_numpy(float), list(crop or ()),
                           [m["E"] for m in marks]])  # fmt: skip
    ya = dsp.axis_kw(np.r_[df["I"].to_numpy(float), [m["I"] for m in marks]])
    lines = alt.Chart(df).mark_line().encode(
        x=alt.X("E:Q", title=dsp.potential_title(shown), **xa),
        y=alt.Y("I:Q", title=dsp.current_title(unit, shown), **ya),
        color=alt.Color("curve:N", title=None, scale=alt.Scale(
            domain=["measured", "smoothed", "baseline", "flagged baseline"],
            range=["#bbbbbb", "#1f77b4", "#d62728", "#ff7f0e"])),
        strokeDash=alt.condition(alt.datum.curve == "flagged baseline", alt.value([5, 4]),
                                 alt.value([1, 0])),
        detail="sweep:N", order="idx:Q",
    )  # fmt: skip
    layers = [lines]
    if crop is not None:
        band = pd.DataFrame({"lo": [crop[0]], "hi": [crop[1]]})
        layers.insert(0, alt.Chart(band).mark_rect(opacity=0.08, color="gray")
                      .encode(x=alt.X("lo:Q", **xa), x2="hi:Q"))  # fmt: skip
    if marks:
        layers.append(alt.Chart(pd.DataFrame(marks)).mark_point(size=90, filled=True,
                      color="black").encode(x=alt.X("E:Q", **xa), y=alt.Y("I:Q", **ya),
                                            tooltip="peak:N"))  # fmt: skip
    return alt.layer(*layers).interactive()


def spec_settings(spec) -> dict:
    """The baseline settings of each sweep, as text columns for the CSV exports."""
    out = {}
    for tag, name in (("f", "fwd"), ("r", "rev")):
        method, before, after = spec.sweep(tag)
        out[f"baseline_{name}"] = method
        out[f"window_{name}_V"] = str(before or "auto") if method in peaks.WINDOWED else ""
        out[f"window_after_{name}_V"] = str(after or "auto") if method == "two_sided" else ""
        points = spec.points(tag)
        out[f"points_{name}_V"] = str(points or "auto") if method in peaks.POINTED else ""
    out["poly_order"] = spec.poly_order
    out["analysis_range_V"] = str(spec.crop or "whole sweep")
    return out


def peak_export_table(rows: list[dict], spec, smooth_V: float, ru: float,
                      pair: int | None = None, cycles: bool = False,
                      nicholson: bool = False) -> pd.DataFrame:  # fmt: skip
    """Peaks CSV: SI values, one row per curve and wave, warnings, pairing and the settings
    that produced it. `spec` is one BaselineSpec, or one per wave (the row's own).

    The baseline-window warnings travel with the values: a CSV read
    on its own must not present a flagged peak as plain "ok".
    """
    keep = ["source", "file", "v_Vs", "wave", "wave_range_V", "sweeps", "pairing", "status",
            "f_status", "r_status", "f_warning", "r_warning",
            *(k for k, _, _ in PEAK_COLUMNS), *PEAK_EXPORT_COLUMNS]  # fmt: skip
    specs = [spec] if isinstance(spec, peaks.BaselineSpec) else list(spec)
    out = []
    for r in rows:
        rec = {k: r.get(k) for k in keep}
        rec["wave"] = int(r.get("wave", 1))
        rec["cycle"] = int(r.get("cycle", 1))
        rng = r.get("wave_range_V")
        rec["wave_range_V"] = str(tuple(round(x, 6) for x in rng)) if rng else "whole sweep"
        out.append(rec | spec_settings(specs[min(rec["wave"], len(specs)) - 1]))
    raw = pd.DataFrame(out, columns=[*keep, *spec_settings(specs[0])])
    raw["pair_read"] = "automatic" if pair is None else f"{pair}-{pair + 1}"
    raw["smooth_V"] = smooth_V
    raw["Ru_ohm_corrected"] = ru
    raw["cycles_read"] = "every" if cycles else "first"
    raw["nicholson"] = bool(nicholson)
    return raw


def cycle_table(rows: list[dict]) -> pd.DataFrame:
    """Charge kept per cycle, per source, file and wave with several cycles: the retention
    r fitted from cycle 2 (the default: the first is often anomalous) and from cycle 1, the
    loss per cycle 1 − r, and why a fit was not possible (peaks.cycle_retention)."""
    groups: dict[tuple, list[dict]] = {}
    for r in rows:
        groups.setdefault((r["source"], r["file"], int(r.get("wave", 1))), []).append(r)
    out = []
    for (source, name, wave), sel in sorted(groups.items()):
        if len({int(r.get("cycle", 1)) for r in sel}) < 2:
            continue
        two, one = peaks.cycle_retention(sel, 2), peaks.cycle_retention(sel, 1)
        out.append({"source": source, "file": name, "wave": wave,
                    "cycles": max(int(r.get("cycle", 1)) for r in sel),
                    "Q kept per cycle, from cycle 2": two["retention"],
                    "± (1σ)": two["retention_err"],
                    "loss per cycle, from cycle 2": two["loss_per_cycle"],
                    "Q kept per cycle, from cycle 1": one["retention"],
                    "note": two["note"] or one["note"]})  # fmt: skip
    return pd.DataFrame(out)


def ph_stoichiometry(chem) -> tuple[int, int, str] | None:
    """(m, n, note) of the mechanism's proton-coupled transfer for the pH reference slope,
    or None when it is not known (no transfer with protons, or several transfers)."""
    if isinstance(chem, SurfaceModel):
        if getattr(chem, "square", None) is None:
            return None
        return 1, 1, "square scheme: between pKa_ox and pKa_red, flat outside"
    transfers = getattr(chem, "transfers", ())
    if len(transfers) == 1 and transfers[0].protons:
        return transfers[0].protons, transfers[0].n, ""
    return None


def ph_table(rows: list[dict], stoich, T_K: float = 298.15, rhe: bool = False) -> pd.DataFrame:
    """Slopes of E₁/₂ and E_p against pH (mV/pH) per source and wave (first cycle only),
    with the Nernstian −(ln10·RT/F)·(m/n) when the mechanism gives m and n; against RHE
    the frame's +ln10·RT/F is added, (ln10·RT/F)·(1 − m/n)."""
    waves = n_waves(rows)
    sel_rows = [r for r in rows if int(r.get("cycle", 1)) == 1 and r.get("pH") is not None]
    out = []
    for source in sorted({series_name(r, waves) for r in sel_rows}):
        sel = [r for r in sel_rows if series_name(r, waves) == source]
        sl = peaks.ph_slopes(sel)
        out.append({"source": source,
                    "d E1/2 / d pH (mV/pH)": sl["dEhalf_dpH_V"] * 1e3,
                    "d Ep fwd / d pH (mV/pH)": sl["dEpf_dpH_V"] * 1e3,
                    "d Ep rev / d pH (mV/pH)": sl["dEpr_dpH_V"] * 1e3,
                    "points (E1/2)": sl["n_dEhalf_dpH_V"],
                    "pH values": len({round(r["pH"], peaks.PH_DECIMALS)
                                      for r in sel})})  # fmt: skip
    if stoich is not None:
        m, n, note = stoich
        ref = peaks.ph_reference(m, n, T_K) * 1e3
        if rhe:  # vs RHE the reference itself moves −(ln10·RT/F) per pH
            ref -= peaks.ph_reference(1, 1, T_K) * 1e3
            note = ("vs RHE; " + note.replace("flat outside", "+ln10·RT/F outside")
                    if note else "vs RHE")  # fmt: skip
        out.append({"source": f"Nernstian, {m} H⁺ / {n} e⁻ at {T_K:.1f} K"
                    + (f" ({note})" if note else ""),
                    "d E1/2 / d pH (mV/pH)": ref, "d Ep fwd / d pH (mV/pH)": ref,
                    "d Ep rev / d pH (mV/pH)": ref})  # fmt: skip
    return pd.DataFrame(out)


# (quantity, key in measure_cv, key in peaks.reference, factor, sweeps it needs)
ROBUST_QUANTITIES = [
    ("ΔEp (mV)", "dEp_V", "dEp_V", 1e3, "fr"),
    ("Ep − Ep/2 fwd (mV)", "f_Ep_half_V", "Ep_half_V", 1e3, "f"),
    ("tail fwd", "f_tail", "tail", 1.0, "f"),
]


def robustness_table(curves, spec, smooth_V: float, ru: float, n: int, T_K: float,
                     methods_f: list[str], methods_r: list[str], pair: int | None = None,
                     ranges: list | None = None, wave: int | None = None
                     ) -> tuple[pd.DataFrame, pd.DataFrame]:  # fmt: skip
    """(summary, long) comparison of baseline pairs, forward × reverse.

    Summary: one row per curve and quantity, the value under each pair and the verdict
    their DISTINCT relevant baselines share (peaks.compare): forward quantities count each
    forward method once, however many reverse methods it was paired with; ΔEp counts each
    pair. A sweep with a warning is not valid; at least min(3, distinct baselines) must be
    valid (two at least). Long: one row per curve and pair, with both sweeps' statuses, warnings and
    settings, for the CSV. Windows and the
    analysis range are those of `spec`; a method without windows uses its automatic ones.
    `pair` is the pair of segments read; `ranges`, one wave range per curve (None = the
    analysis range alone), measures one wave of several; the long CSV then records
    each curve's own analysis range, the wave and the pair read.
    """
    ref = peaks.reference(n, T_K)
    by_pair, specs, used = {}, {}, {}  # used: the spec each curve was measured with
    for mf in methods_f:
        for mr in methods_r:
            s = peaks.BaselineSpec(
                mf, spec.window_f if mf in peaks.WINDOWED else None,
                spec.window_r if mr in peaks.WINDOWED else None, spec.poly_order,
                method_r=mr, after_f=spec.after_f if mf == "two_sided" else None,
                after_r=spec.after_r if mr == "two_sided" else None, crop=spec.crop,
                points_f=spec.points_f if mf in peaks.POINTED else None,
                points_r=spec.points_r if mr in peaks.POINTED else None,
            )  # fmt: skip
            specs[(mf, mr)] = s
            used[(mf, mr)] = [s] * len(curves)
            if ranges is None:
                by_pair[(mf, mr)] = peak_rows(curves, s, smooth_V, ru, pair)
                continue
            rows = []
            for k, (c, rng) in enumerate(zip(curves, ranges)):
                try:
                    used[(mf, mr)][k] = peaks.with_range(s, rng)
                    rows += peak_rows([c], used[(mf, mr)][k], smooth_V, ru, pair)
                except ValueError as exc:
                    rows.append({"source": c[0], "file": c[1], "v_Vs": c[2],
                                 "status": str(exc)})  # fmt: skip
            by_pair[(mf, mr)] = rows

    def valid(r: dict, sweeps: str) -> bool:
        return all(r.get(f"{t}_status") == "ok" and not r.get(f"{t}_warning") for t in sweeps)

    summary, long = [], []
    for k, (_, name, v, _, _) in enumerate(curves):
        for (mf, mr), rows in by_pair.items():
            r = rows[k]
            long.append({
                "file": name, "v_Vs": v, "pair": f"{mf} / {mr}",
                **{c: r.get(c) for c in ("f_status", "r_status", "f_warning", "r_warning")},
                **{key: r.get(key) for _, key, _, _, _ in ROBUST_QUANTITIES},
                **{key: r.get(key) for key in ("f_Ep_V", "r_Ep_V", "f_Ip_A", "r_Ip_A")},
                **spec_settings(used[(mf, mr)][k]), "smooth_V": smooth_V,
                "Ru_ohm_corrected": ru, "n_reference": n, "T_K_reference": T_K,
                "wave": wave or 1, "pair_read": "automatic" if pair is None
                else f"{pair}-{pair + 1}",
            })  # fmt: skip
        for title, key, rkey, factor, sweeps in ROBUST_QUANTITIES:
            shown, distinct = {}, {}
            for (mf, mr), rows in by_pair.items():
                r = rows[k]
                val = r.get(key) if valid(r, sweeps) else None
                val = val if isinstance(val, float) else math.nan
                shown[f"{mf} / {mr}"] = val
                # forward-only quantities depend on the forward method alone
                distinct.setdefault(mf if sweeps == "f" else (mf, mr), val)
            # ΔEp's diffusion ideal follows the file's switch, read where the pair was valid
            ref_k = ref
            if rkey == "dEp_V":
                sw = [rs[k].get("switch_past_V", math.nan) for rs in by_pair.values()
                      if valid(rs[k], sweeps)]  # fmt: skip
                sw = [x for x in sw if isinstance(x, float) and math.isfinite(x)]
                ref_k = peaks.reference(n, T_K, float(np.median(sw)) if sw else math.inf)
            # a comparison needs two baselines at least; three when there are three or more
            c = peaks.compare(distinct, rkey, ref_k, min_valid=min(3, max(2, len(distinct))))
            summary.append({"file": name, "v (V/s)": v, "quantity": title,
                            "conclusion": c["conclusion"],
                            "valid baselines": f"{c['n_valid']} of {len(distinct)}",
                            **{p: x * factor for p, x in shown.items()}})  # fmt: skip
    return (pd.DataFrame(summary).sort_values(["quantity", "v (V/s)"]),
            pd.DataFrame(long))  # fmt: skip


def robustness(curves, spec, smooth_V: float, ru: float, n: int, T_K: float,
               pair: int | None = None, ranges: list | None = None,
               wave: int | None = None) -> None:  # fmt: skip
    """Expander: which conclusions hold under several baseline pairs (of one wave)."""
    with st.expander("Compare baselines: which conclusions hold under all of them?"
                     + (f" (wave {wave}, in its range)" if wave else "")):  # fmt: skip
        st.caption(
            "Measures every file under each forward × reverse pair chosen here (windows and "
            "analysis range as above, automatic where a method has none). A sweep with a "
            "warning is left out. Forward quantities count each forward baseline once; ΔEp "
            "counts each pair. The conclusion is the verdict they all share: "
            "layer, between, diffusion, or beyond either. Both ideals are reversible: "
            "'beyond diffusion' on ΔEp or the width means 'not ideal' (slow transfer or R_u "
            "do that too), not 'diffusion'."
        )
        names = list(PEAK_BASELINES)
        mf = st.multiselect("Forward baselines", names, default=["linear", "constant"],
                            format_func=PEAK_BASELINES.get, key="pk_cmp_f")  # fmt: skip
        mr = st.multiselect("Reverse baselines", names, default=["two_sided", "modpoly"],
                            format_func=PEAK_BASELINES.get, key="pk_cmp_r")  # fmt: skip
        if not (mf and mr and curves):
            return
        if not st.toggle("Run the comparison", key="pk_cmp_run",
                         help="Each pair measures every file again."):  # fmt: skip
            return
        table, long = robustness_table(curves, spec, smooth_V, ru, n, T_K, mf, mr, pair,
                                       ranges, wave)  # fmt: skip
        st.dataframe(table, hide_index=True, width="stretch")
        st.download_button("Baseline comparison (CSV, one row per file and pair)",
                           io.to_csv_bytes(long), "peak_baseline_comparison.csv", "text/csv",
                           key="pk_dl_cmp")  # fmt: skip


def effective_range(row: dict, crop: tuple[float, float] | None) -> tuple | None:
    """The potential range a row was measured in: its wave's range cut to the analysis
    range, or the analysis range alone (shaded on its chart)."""
    rng = row.get("wave_range_V")
    if rng is None:
        return crop
    if crop is None:
        return tuple(rng)
    lo, hi = max(rng[0], crop[0]), min(rng[1], crop[1])
    return (lo, hi) if lo < hi else None


def comparison_ranges(rows: list[dict], wave: int) -> list:
    """One range of `wave` per data file, in the files' order, for the baseline comparison:
    the first cycle's (with every cycle read, file B would take file A's
    second-cycle range)."""
    return [r.get("wave_range_V") for r in rows
            if r["source"] == "data" and int(r.get("wave", 1)) == wave
            and int(r.get("cycle", 1)) == 1]  # fmt: skip


def segment_count(chosen: pd.DataFrame, data: dict) -> int:
    """Most segments in any chosen file (deltaep.segment_bounds, as the working plot)."""
    return max((len(deltaep.segment_bounds(np.asarray(data[f][1], float)))
                for f in chosen["file"]), default=2)  # fmt: skip


def peak_diagnostics(
    chem, chosen: pd.DataFrame, data: dict, blanked=frozenset()
) -> tuple[peaks.BaselineSpec, list, float, PeakSettings]:
    """Peaks of the chosen files (and of the last fit's curves): table, settings, diagnostics.

    `data` holds the curves the fit uses ({file: (raw, E, I, t)}, blank-subtracted where a
    blank is matched). The table is drawn first, visible without a fit; the settings
    and the surface-or-diffusion diagnostics sit in expanders under it. Returns the first
    wave's baseline spec and the measured rows (with their baselines and peaks), which the
    working plot draws as diagnostic only, then R_u and the settings themselves (the
    suggested-start refinement measures its simulated peaks with them). `blanked`:
    the files with a blank subtracted (Nicholson's ratio needs the background removed). A
    *pH* column of `chosen` gives the trends against pH.
    """
    st.markdown("**Peaks of the measured data** (no fit needed)")
    table_slot = st.container()  # filled once the settings below are read
    with st.expander("Peak settings: baselines, waves per sweep, sweeps read"):
        ps = peak_spec_form(chem, segment_count(chosen, data))
    spec, smooth_V, ru, n = ps.spec, ps.smooth_V, ps.ru, ps.n
    T_K = float(getattr(chem, "T_K", 298.15))  # the model's temperature
    curves, stale = [], 0
    for _, row in chosen.iterrows():
        _, E, i, _ = data[row["file"]]
        curves.append(("data", row["file"], float(row["scan rate (V/s)"]), E, i))
    # Fitted curves only for files still selected and read with the same scan rate: a
    # deselected file or an edited rate must not leave stale model rows.
    last = st.session_state.get("last_fit")
    if last and st.session_state.get("last_fit_inputs") == st.session_state.get("fit_inputs"):
        rates = {r["file"]: float(r["scan rate (V/s)"]) for _, r in chosen.iterrows()}
        for sf in last[0].sweeps:
            name = cycles_panel.file_of(sf.name)  # a fitted cycle names its file first
            v = rates.get(name)
            if v is None or not math.isclose(v, sf.scan_rate_V_s, rel_tol=1e-6):
                stale += 1
                continue
            curves.append(("fit", name, sf.scan_rate_V_s, sf.potential, sf.simulated_A))
    rows = wave_rows(curves, ps, frozenset(blanked), isinstance(chem, SurfaceModel))
    if "pH" in chosen.columns:  # detected or edited in step 1, as the fit reads it
        file_pH = {r["file"]: float(r["pH"]) for _, r in chosen.iterrows() if pd.notna(r["pH"])}
        for r in rows:
            r["pH"] = file_pH.get(r["file"])
    raw = peak_export_table(rows, ps.specs, smooth_V, ru, ps.pair, ps.cycles, ps.nicholson)

    with table_slot:
        shown = dsp.settings()
        st.caption(
            "Each CV's forward and reverse peaks above the chosen baselines (Peak settings "
            "below), per file and wave: E_p, I_p, the half-peak width E_p − E_p/2, the tail "
            "I(E_p + 100 mV)/I_p, the charge Q of each sweep, ΔE_p, E₁/₂ = (E_p,fwd + "
            "E_p,rev)/2 and the I_p ratio. *sweeps* names the segments read (numbered on the "
            "working plot); *pairing* says whether each wave's forward and reverse peaks "
            "form a clean pair. Potentials in V "
            + ("(reference unspecified)" if shown.reference == dsp.UNSPECIFIED
               else f"vs {shown.reference}")
            + "; peaks are marked on the working plot."
        )  # fmt: skip
        if stale:
            st.caption(
                f"{stale} fitted curve(s) left out: their file is no longer selected "
                "or its scan rate was edited since the fit. Fit again to compare."
            )
        flagged = [f"{r['source']} {r['file']}"
                   + (f" wave {r.get('wave', 1)}" if n_waves(rows) > 1 else "") + f" ({tag})"
                   for r in rows
                   for tag, key in (("forward", "f_warning"), ("reverse", "r_warning"))
                   if r.get(key)]  # fmt: skip
        if flagged:
            st.warning(
                "Suspect baseline (see the status column: peak next to a window, a point or "
                "the range edge, charge of the wrong sign, negative tail, or a peak that "
                f"moves with the analysis range): {', '.join(flagged)}. Check the curve and "
                "change that sweep's baseline."
            )
        loose = sorted({f"{r['file']} wave {r.get('wave', 1)}" for r in rows
                        if r.get("source") == "data"
                        and str(r.get("pairing", "paired")).startswith("ambiguous")})  # fmt: skip
        if loose:
            st.warning(
                f"Ambiguous pairing: {', '.join(loose)} (see the pairing column). Give each "
                "wave its own range, or change the number of waves."
            )
        nic_warned = sorted({f"{r['file']}" for r in rows
                             if r.get("source") == "data" and r.get("nic_warning")})  # fmt: skip
        if nic_warned:
            st.warning(
                f"Nicholson's ratio outside its conditions: {', '.join(nic_warned)} (see the "
                "Nicholson column: background not removed, switch too close to the peak, "
                "or a reverse peak still on the forward side of zero)."
            )
        st.dataframe(peak_table(rows, shown.sign), hide_index=True, width="stretch")
        st.download_button("Peak diagnostics (CSV)", io.to_csv_bytes(raw), "peaks.csv",
                           "text/csv", key="pk_dl_rows")  # fmt: skip
        if n_cycles(rows) > 1:
            st.markdown("**Cycle to cycle** (charge kept per cycle, ln Q fitted against the "
                        "cycle number; the first cycle is often anomalous, Shaw 1996)")  # fmt: skip
            cyc = cycle_table(rows)
            st.dataframe(cyc, hide_index=True, width="stretch")
            st.download_button("Cycle to cycle (CSV)", io.to_csv_bytes(cyc),
                               "peak_cycles.csv", "text/csv", key="pk_dl_cycles")  # fmt: skip

    with st.expander("Peak diagnostics: surface-confined or diffusion-controlled?"):
        st.caption(
            "The table's peaks in detail, then their trends with v. Grey lines are the "
            "ideal reversible layer (dashed) and Nernstian planar diffusion (dotted). The "
            "same measurement runs on the last fit's curves, so data and model are compared "
            "in the same space."
        )
        names = list(dict.fromkeys(r["file"] for r in rows if r["source"] == "data"))
        c1, c2 = st.columns([3, 1])
        pick = c1.selectbox("Curve to inspect", names, key="pk_pick")
        waves = n_waves(rows)
        wave = (c2.selectbox("Wave", list(range(1, waves + 1)), key="pk_pick_wave")
                if waves > 1 else 1)  # fmt: skip
        for r in rows:
            if r["file"] != pick or int(r.get("wave", 1)) != wave:
                continue
            if r.get("f_E") is None and r.get("r_E") is None:
                st.warning(f"{r['source']}, {pick}: {r.get('status')}")
                continue
            st.markdown(f"**{r['source']}** — {pick}" + (f", wave {wave}" if waves > 1 else ""))
            st.altair_chart(peak_cv_chart(r, effective_range(r, spec.crop)), width="stretch")
            for tag in ("f", "r"):
                if r.get(f"{tag}_warning"):
                    st.caption(f"⚠ {SWEEP_NAMES[tag]}: {r[f'{tag}_warning']}")

        charts = diagnostic_charts(rows, n, T_K)
        if charts is None:
            st.warning("No curve gave a forward peak: nothing to plot.")
        else:
            st.altair_chart(charts, width="content")
        slopes = slopes_table(rows, n, T_K)
        st.markdown("**Trends with the scan rate** (fits over files with a measured peak; "
                    "fewer than 3 give NaN; flagged peaks are included and counted)")  # fmt: skip
        st.dataframe(slopes, hide_index=True, width="stretch")
        settings = {**spec_settings(spec), "smooth_V": smooth_V, "Ru_ohm_corrected": ru,
                    "n_reference": n, "T_K_reference": T_K,
                    "pair_read": "automatic" if ps.pair is None
                    else f"{ps.pair}-{ps.pair + 1}"}  # fmt: skip
        if waves > 1:  # each wave's settings are in peaks.csv, one row per wave
            settings = {k: v for k, v in settings.items()
                        if not k.startswith(("baseline_", "window_", "points_"))}  # fmt: skip
        slopes = slopes.assign(**settings)
        st.download_button("Scan-rate trends (CSV)", io.to_csv_bytes(slopes),
                           "peak_trends.csv", "text/csv", key="pk_dl_slopes")  # fmt: skip
        if any(r.get("pH") is not None for r in rows):
            st.markdown("**Trends with pH** (first cycle; fewer than 3 points or one pH "
                        "give NaN)")  # fmt: skip
            ph = ph_table(rows, ph_stoichiometry(chem), T_K,
                          rhe=refel.offset_kind(dsp.working_reference()) == "rhe")  # fmt: skip
            rates = {round(r["v_Vs"], 6) for r in rows
                     if r.get("pH") is not None and r["source"] == "data"}  # fmt: skip
            if len(rates) > 1:
                st.caption("The pH points span several scan rates: E_p moves with v unless "
                           "the couple is reversible; E₁/₂ is the safer slope.")  # fmt: skip
            st.dataframe(ph, hide_index=True, width="stretch")
            st.download_button("pH trends (CSV)", io.to_csv_bytes(ph.assign(**settings)),
                               "peak_ph_trends.csv", "text/csv", key="pk_dl_ph")  # fmt: skip
        ranges = comparison_ranges(rows, wave) if waves > 1 else None
        if waves > 1 and any(x is None for x in ranges):
            st.caption("The baseline comparison needs every file's wave range: one was not "
                       "found (see the table's status).")  # fmt: skip
        else:
            robustness([c for c in curves if c[0] == "data"], ps.specs[wave - 1], smooth_V,
                       ru, n, T_K, ps.pair, ranges, wave if waves > 1 else None)  # fmt: skip
    return spec, rows, ru, ps
