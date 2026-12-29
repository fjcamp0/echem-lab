"""
calibrate.py — a calibration line from measured voltammograms: peak current
against concentration, with the sensitivity, LOD, LOQ, linear range, residuals, a
lack-of-fit test, and the method of standard additions.

Post-processing only: no simulation. Each file's peak is read by the library's own
readers, unchanged: `pulse_peaks.measure` for DPV and SWV, `peaks.measure_cv`
for CV. The signal is the baseline-corrected peak current's magnitude, |i_p| (A); the
concentration comes from the file name (`io.detect_conc`) or is given.

Statistics (each formula's source is in the manual, chapter 16, and in `SOURCES`):

- Least squares of |i_p| on c: unweighted, or weighted by 1/s_i² when every level has
  replicates (`weights`), with the weights scaled to sum to N (Miller & Miller 2018,
  eqs. 5.10.1–5.10.3, 5.10.5). Slope b, intercept a, their standard errors, s_y/x.
- LOD = 3.3·s/b, LOQ = 10·s/b (ICH Q2(R1) Part II §6.3 and §7.3): s is the standard
  deviation of the blanks' responses when there are at least MIN_BLANKS blanks (§6.3.1),
  else the residual standard deviation s_y/x of the line (§6.3.2). The result says which.
  A blank's response is its baseline-corrected datum at the standards' median E_p (a
  blank has no peak to read).
- Linear range: from the larger of the LOQ and the lowest standard fitted, to the highest
  standard fitted; every standard's residual is reported, fitted or not.
- Lack of fit (replicates at ≥ 3 levels): F = [SS_LOF/(m − 2)] / [SS_PE/(N − m)] against
  F(m − 2, N − m), SS_PE the replicates' scatter about their level means, SS_LOF the rest
  of the residual sum of squares.
- Standard addition: c_x = a/b on the added-concentration axis, s_xE from Miller & Miller
  2018 eq. 5.8.1, 95 % interval t(n − 2)·s_xE; times `dilution` for the original sample.

Inputs:  Curve objects (x in V, current in A, bytes or arrays hashed), or a folder read
         with the bounded readers (`read_folder`).
Outputs: `analyse` → a summary dict and a per-file table (pandas); `manifest` → the
         provenance record (provenance's whitelist applies when it is published).
"""

from __future__ import annotations

import math
import platform
import re
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path

import numpy as np
import pandas as pd
import scipy
from scipy import stats

from . import __version__, io, peaks, provenance, pulse_peaks
from . import limits as _limits
from .peaks import BaselineSpec

TECHNIQUES = ("DPV", "SWV", "CV")
MODES = ("calibration", "standard_addition")
WEIGHTS = ("auto", "none", "model", "replicates")
SWEEPS = ("out", "return")  # a CV's forward and reverse sweep, a CSWV's two sweeps
# 'auto' weights (by a variance function of the level SDs) only with at least this many
# replicates at every level (replicate_weights)
MIN_REPLICATES_FOR_WEIGHTS = 3
VARIANCE_FLOOR = 0.25  # the variance function's s floored at this × the median level SD
MIN_BLANKS = 2  # blanks needed for their SD (one degree of freedom); fewer: s_y/x
FEW_DOF = 5  # an s with fewer degrees of freedom than this gets a warning
LEVEL_RTOL = 1e-6  # concentrations equal to this relative tolerance are one level
LOD_K = 3.3  # ICH Q2(R1) §6.3: DL = 3.3 σ/S
LOQ_K = 10.0  # ICH Q2(R1) §7.3: QL = 10 σ/S
ALPHA = 0.05  # the lack-of-fit test's level, and 1 − the intervals' confidence
CM2_PER_M2 = 1e4

SOURCES = {
    "LOD_LOQ": "ICH Q2(R1), Validation of Analytical Procedures: Text and Methodology "
    "(Step 4, November 2005), Part II §6.3 (DL = 3.3σ/S) and §7.3 (QL = 10σ/S); σ from "
    "the blanks (§6.3.1, §7.3.1) or the residual SD of the line (§6.3.2, §7.3.2).",
    "LOD_IUPAC": "IUPAC: L.A. Currie, Pure Appl. Chem. 67 (1995) 1699–1723, "
    "doi:10.1351/pac199567101699 (detection limit for α = β = 0.05 and known, constant "
    "σ: 2 × 1.645 σ = 3.29 σ in the signal domain, σ = σ_o the SD of the net signal at "
    "zero, eqs. 16–18, pp. 1712–1713; with an estimated σ, slope and intercept Currie "
    "uses t, δ and eq. 20 instead).",
    "regression": "J.N. Miller, J.C. Miller, R.D. Miller, Statistics and Chemometrics for "
    "Analytical Chemistry, 7th ed., Pearson, 2018: §5.4–5.5 (line, s_y/x), §5.7 "
    "(s_y/x in place of s_B), §5.10 eqs. 5.10.1–5.10.5 (weighted line).",
    "standard_addition": "Miller, Miller & Miller 2018 §5.8, eq. 5.8.1 (s_xE) and Example 5.8.1.",
    "lack_of_fit": "Lack-of-fit F test with pure error from replicates (N.R. Draper, H. "
    "Smith, Applied Regression Analysis, 3rd ed., Wiley, 1998, §2.1); formula standard, "
    "not checked on a PDF of that book.",
}


# ---------------------------------------------------------------- concentration in a name
_PREFIX = {"": 0, "m": -3, "u": -6, "µ": -6, "μ": -6, "n": -9, "p": -12, "f": -15}  # 10^k
# "10uM", "c=0.5mM", "2.5 µM", "1e-6M", "0p5mM", "2,5uM", "10 mmol/L", "1 mol L-1". The
# unit must be molar with a capital M (or mol/L): "um" and "mm" are lengths, "mV" a
# potential. No digit, '.' or ',' just before the number, no letter just after the unit.
_CONC = re.compile(
    r"(?<![\d.,])(?P<label>(?<![A-Za-z])c\s*[=_:-]\s*)?"
    r"(?P<num>\d+(?:[.,p]\d+)?(?:[eE][+-]?\d+)?)\s*[_-]?\s*"
    r"(?P<prefix>[fpnuµμm]?)(?P<unit>M|mol\s*/\s*[Ll]|mol\s*[Ll]-1|mol\s*dm-3)(?![A-Za-z])"
)
# Concentrations in units this reader does not convert (mass per volume, ppm): refused
_OTHER_UNITS = re.compile(
    r"\d\s*[_-]?\s*(ppm|ppb|ppt|[mµμunp]?g\s*/\s*[mµμu]?[Ll]|[mµμunp]?g\s*[mµμu]?L-1|w/v|%)",
    re.IGNORECASE,
)
_BLANK = re.compile(r"(?<![A-Za-z])(blank|blanco)(?![A-Za-z])", re.IGNORECASE)


def _leaf(name: str) -> str:
    """The last component of a name that may carry folders (either separator)."""
    parts = [p for p in re.split(r"[\\/]", str(name)) if p]
    return parts[-1] if parts else str(name)


def detect_conc(name: str) -> float | None:
    """Molar concentration written in a file name, in M ('DA_10uM.txt' → 1e-5,
    'c=0.5mM' → 5e-4, '2.5 µM', '1e-6M', '0p5mM', '10 mmol L-1'), else None.

    Only the name's last component is read (a folder called '1M_KCl' says nothing about
    the file). Refused with ValueError, naming the file: two different concentrations
    ('DA_10uM_KCl_0.1M', unless exactly one is labelled 'c=' or 'c_'), or a concentration
    in a unit this reader does not convert (ppm, mg L-1, %; also beside a molar one), a
    signed or malformed number, or one outside a float's range. The name is untrusted text:
    the message quotes it with repr()."""
    leaf = _leaf(name)
    other = _OTHER_UNITS.search(leaf)
    found = []
    for m in _CONC.finditer(leaf):
        _signed_or_malformed(leaf, m.start("num"))
        found.append((_to_molar(leaf, m), bool(m.group("label"))))
    if other:  # also beside a molar value: which one is the analyte's?
        raise ValueError(f"{leaf!r}: a concentration in a unit other than mol/L (ppm, "
                         "mass per volume, %): rename it in M, mM, µM, nM…")  # fmt: skip
    if not found:
        return None
    labelled = [v for v, lab in found if lab]
    if len(labelled) == 1:
        return labelled[0]
    values = sorted({v for v, _ in found})
    if len(values) > 1 or len(labelled) > 1:
        shown = ", ".join(f"{v:g} M" for v in values)
        raise ValueError(f"{leaf!r}: more than one concentration in the name ({shown}): "
                         "label the analyte's as 'c=…' or rename the file")  # fmt: skip
    return values[0]


_NUMBER_CHARS = set("0123456789.,eE+-")


def _signed_or_malformed(leaf: str, start: int) -> None:
    """ValueError when the number at `start` is the tail of a larger numeric token
    ('1e--3M', '1ee3M', '1e3.5uM', '5-10uM': a digit in the run of number characters just
    before it), or carries a sign ('c=-5uM', 'c=- 5uM', 'x_+5uM': a sign after the start,
    a separator, '=' or ':'). A hyphen after a word is a separator ('DA-10uM',
    'sample-10uM')."""
    k = start
    while k > 0 and leaf[k - 1] == " ":
        k -= 1
    run = k
    while run > 0 and leaf[run - 1] in _NUMBER_CHARS:
        run -= 1
    token = leaf[run:k]
    if any(ch.isdigit() for ch in token):
        raise ValueError(f"{leaf!r}: a malformed number, or a range, before the unit: write "
                         "one concentration ('c=5uM')")  # fmt: skip
    if token and token[-1] in "+-":
        j = k - 1  # the sign; what stands before it (spaces skipped) decides
        while j > 0 and leaf[j - 1] == " ":
            j -= 1
        # within the run there are no digits, so e/E before the sign belong to a word
        before = leaf[j - 1] if j > 0 else ""
        if before == "" or before in "=:_ ([+-":
            raise ValueError(f"{leaf!r}: a signed number before the unit: a concentration "
                             "is written without a sign ('c=5uM')")  # fmt: skip


def _to_molar(leaf: str, m) -> float:
    """The match's value in M, in decimal arithmetic ('5uM' is exactly 5e-6); ValueError
    when it is not a finite non-zero float, or a non-zero value underflows to 0."""
    text = m.group("num").replace(",", ".").replace("p", ".")
    try:
        num = Decimal(text)
        value = float(num.scaleb(_PREFIX[m.group("prefix")]))
    except (ArithmeticError, ValueError):
        raise ValueError(f"{leaf!r}: {m.group(0)!r} is not a usable number") from None
    if not math.isfinite(value) or (value == 0.0 and num != 0):
        raise ValueError(f"{leaf!r}: {m.group(0)!r} is outside the range of a float")
    return value


def name_concentration(name: str, mode: str = "calibration") -> tuple[float, bool]:
    """(concentration in M, is a blank) from a file name. A calibration blank is a name
    with the word 'blank' (or 'blanco') and no concentration, or a concentration of 0. In
    a standard addition, 0 is the unspiked sample, not a blank, and a 'blank' is refused.
    ValueError (naming the file) when there is no concentration or it is ambiguous."""
    leaf = _leaf(name)
    conc = detect_conc(leaf)
    blank = bool(_BLANK.search(leaf))
    if mode == "standard_addition":
        if blank:
            raise ValueError(f"{leaf!r}: a blank has no place in a standard addition (every "
                             "file is the sample, spiked or not)")  # fmt: skip
        if conc is None:
            raise ValueError(f"{leaf!r}: no added concentration in the name ('add_10uM', "
                             "'c=0M' for the unspiked sample)")  # fmt: skip
        return conc, False
    if blank:
        if conc not in (None, 0.0):
            raise ValueError(f"{leaf!r}: called a blank but names {conc:g} M")
        return 0.0, True
    if conc is None:
        raise ValueError(f"{leaf!r}: no concentration in the name (e.g. '10uM', 'c=0.5mM') "
                         "and not a blank")  # fmt: skip
    return conc, conc == 0.0


# ---------------------------------------------------------------- one measured curve
@dataclass(frozen=True, eq=False)
class Curve:
    """One measured voltammogram: x (V; a pulse's base potential or tread, a CV's
    potential) and the current or pulse datum (A, IUPAC sign) in time order. `digest` the
    bytes hashed into the manifest (the file's, or the float64 arrays'), `hashed` which.
    `conc_M` given (None: read from the name). `sign` the pulse peak's sign if known
    (DPV: the pulse's; SWV: the scan's), `scan_rate_V_s` a CV's (only its charge uses it).
    `columns` and `current_unit` how a file was read (recorded as given)."""

    name: str
    x: np.ndarray
    current: np.ndarray
    digest: bytes
    hashed: str = "file bytes"
    conc_M: float | None = None
    sign: float | None = None
    scan_rate_V_s: float | None = None
    columns: dict | None = None
    current_unit: str | None = None


@dataclass(frozen=True)
class PeakSettings:
    """How every file's peak is read: the technique, the sweep ('out', or 'return' for a
    CV's reverse sweep or a CSWV's return), the baseline (peaks.BaselineSpec; None the
    reader's default: two_sided for pulses, linear for CV) and the Savitzky–Golay span
    (V; None the reader's default: none for pulses, 4 mV for CV)."""

    technique: str
    sweep: str = "out"
    baseline: BaselineSpec | None = None
    smooth_V: float | None = None

    def spec(self) -> BaselineSpec:
        """The baseline used."""
        if self.baseline is not None:
            return self.baseline
        return pulse_peaks.DEFAULT_BASELINE if self.technique != "CV" else BaselineSpec()

    def smooth(self) -> float:
        """The smoothing span used (V)."""
        if self.smooth_V is not None:
            return float(self.smooth_V)
        return 0.0 if self.technique != "CV" else 0.004

    def validate(self) -> None:
        """ValueError for an unknown technique or sweep, a bad baseline or span."""
        if self.technique not in TECHNIQUES:
            raise ValueError(f"technique must be one of {TECHNIQUES}, not {self.technique!r}")
        if self.sweep not in SWEEPS:
            raise ValueError(f"sweep must be one of {SWEEPS}, not {self.sweep!r}")
        self.spec().validate()
        s = self.smooth()
        if not (math.isfinite(s) and s >= 0):
            raise ValueError(f"smooth_V must be a finite span ≥ 0 V, not {self.smooth_V!r}")

    def record(self) -> dict:
        """The manifest's record of the reading."""
        reader = "peaks.measure_cv" if self.technique == "CV" else "pulse_peaks.measure"
        return {"reader": f"echemlab.{reader}", "technique": self.technique,
                "sweep": self.sweep, "baseline": asdict(self.spec()),
                "smooth_V": self.smooth()}  # fmt: skip


def read_peak(curve: Curve, how: PeakSettings, sign: float | None = None) -> dict:
    """The peak of one curve: Ep_V, ip_A (signed), sign, status ('ok' or why not),
    warning, and the sweep's x and baseline-corrected datum `corr` (for a blank's
    response) when a baseline could be drawn. `sign` forces a pulse peak's sign."""
    x, i = np.asarray(curve.x, float), np.asarray(curve.current, float)
    spec, sm = how.spec(), how.smooth()
    if how.technique == "CV":
        v = curve.scan_rate_V_s if curve.scan_rate_V_s else 1.0  # only Q_C uses it
        out = peaks.measure_cv(x, i, v, spec, smooth_V=sm, detail=True)
        t = "f" if how.sweep == "out" else "r"
        row = {"status": out.get(f"{t}_status", out.get("status", "no peak")),
               "Ep_V": out.get(f"{t}_Ep_V"), "ip_A": out.get(f"{t}_Ip_A"),
               "warning": out.get(f"{t}_warning")}  # fmt: skip
        if f"{t}_E" in out:
            row["x"], row["corr"] = out[f"{t}_E"], out[f"{t}_I_smooth"] - out[f"{t}_base"]
        d = row["x"][-1] - row["x"][0] if "x" in row else 0.0
        row["sign"] = math.copysign(1.0, d) if d else None
        return row
    s = sign if sign is not None else curve.sign
    rows = pulse_peaks.measure(x, i, how.technique, sign=s, spec=spec, smooth_V=sm,
                               detail=True)  # fmt: skip
    hit = [r for r in rows if r["sweep"] == how.sweep]
    if not hit:
        return {"status": f"no {how.sweep} sweep in the data", "sign": None}
    r = hit[0]
    row = {"status": r["status"], "Ep_V": r.get("Ep_V"), "ip_A": r.get("ip_A"),
           "warning": r.get("warning"), "sign": r.get("sign")}  # fmt: skip
    if "base" in r:
        row["x"], row["corr"] = r["x"], r["y_smooth"] - r["base"]
    return row


def blank_response(row: dict, E_ref: float, sign: float) -> tuple[float | None, str]:
    """A blank's response: its baseline-corrected datum at E_ref (the standards' median
    E_p), signed as the standards' peaks, so that a blank with no wave reads about 0 and
    its spread is the noise of a peak reading. Read as a standard's i_p is: a parabola
    through the points within ±peaks.PEAK_FIT_V of E_ref (peaks._vertex_fit's window),
    here evaluated at E_ref; linear interpolation with fewer than 5 points there. A single
    interpolated point would carry the full point-to-point noise, about twice what the
    parabola leaves in i_p (measured: 5.0 nA against 2.4 nA at 2 mV steps), and so
    double the LOD. (None, why) when it cannot be read."""
    if "corr" not in row:
        return None, f"no baseline: {row.get('status')}"
    x, c = np.asarray(row["x"], float), np.asarray(row["corr"], float)
    if not (x.min() <= E_ref <= x.max()):
        return None, f"the standards' E_p ({E_ref:.3f} V) is outside this file's sweep"
    near = np.abs(x - E_ref) <= peaks.PEAK_FIT_V
    if near.sum() >= 5:
        coef = np.polyfit(x[near] - E_ref, c[near], 2)
        return float(sign * coef[-1]), "ok"
    order = np.argsort(x)
    return float(sign * np.interp(E_ref, x[order], c[order])), "ok"


# ---------------------------------------------------------------- statistics
def levels(x: np.ndarray) -> np.ndarray:
    """An integer label per point: concentrations equal to LEVEL_RTOL share one."""
    x = np.asarray(x, float)
    order = np.argsort(x, kind="stable")
    lab = np.empty(x.size, int)
    k, ref = -1, None
    for j in order:
        if ref is None or abs(x[j] - ref) > LEVEL_RTOL * max(abs(ref), abs(x[j]), 1e-300):
            k, ref = k + 1, x[j]
        lab[j] = k
    return lab


def _vector(a, what: str) -> np.ndarray:
    """A finite 1-D float array, else ValueError naming it."""
    v = np.asarray(a, float)
    if v.ndim != 1 or not np.all(np.isfinite(v)):
        raise ValueError(f"{what} must be a 1-D array of finite numbers")
    return v


def _in_range(conc: float | None, range_M) -> bool:
    """True when a concentration lies inside range_M (None: every one)."""
    return conc is not None and (range_M is None or range_M[0] <= conc <= range_M[1])


def _nominal(x: np.ndarray) -> np.ndarray:
    """Each concentration replaced by its level's smallest value, so that the line and the
    lack-of-fit test see one x per level. `levels` opens a level at
    its smallest value and keeps what lies within LEVEL_RTOL of it, so the snapped values
    fall into the same levels again (stable)."""
    lab = levels(x)
    low = {int(k): float(np.min(x[lab == k])) for k in np.unique(lab)}
    return np.array([low[int(k)] for k in lab])


def fit_line(x, y, w=None) -> dict:
    """Least-squares line y = a + b·x, weighted by w (None: unweighted). Weights are
    scaled to sum to N (Miller & Miller eq. 5.10.1). Returns a, b, their standard errors,
    s_y/x (eq. 5.10.5 when weighted), r², N, the weighted centroid, Σw(x − x̄w)², the
    residuals and the (scaled) weights."""
    x, y = _vector(x, "x"), _vector(y, "y")
    n = x.size
    if y.size != n:
        raise ValueError(f"x and y differ in length ({n}, {y.size})")
    if n < 3 or np.unique(levels(x)).size < 2:
        raise ValueError("a line needs at least 3 points at 2 or more concentrations")
    w = np.ones(n) if w is None else _vector(w, "weights")
    if w.size != n or not np.all(w > 0):
        raise ValueError("weights are one finite value > 0 per point")
    w = w * n / w.sum()
    xw, yw = float(np.sum(w * x) / n), float(np.sum(w * y) / n)
    sxx = float(np.sum(w * (x - xw) ** 2))
    if not sxx > 0:
        raise ValueError("the concentrations do not spread under these weights")
    b = float(np.sum(w * (x - xw) * (y - yw)) / sxx)
    a = yw - b * xw
    res = y - a - b * x
    ss_res = float(np.sum(w * res**2))
    syx = math.sqrt(ss_res / (n - 2))
    ss_tot = float(np.sum(w * (y - yw) ** 2))
    return {
        "a": a, "b": b,
        "s_a": syx * math.sqrt(1.0 / n + xw**2 / sxx),  # Var(a) = σ²(1/Σw + x̄w²/Sxx)
        "s_b": syx / math.sqrt(sxx),
        "s_yx": syx, "r2": 1.0 - ss_res / ss_tot if ss_tot > 0 else math.nan,
        "n": n, "dof": n - 2, "x_mean": xw, "y_mean": yw, "sxx": sxx,
        "residuals": res, "weights": w, "ss_res": ss_res,
    }  # fmt: skip


def replicate_weights(x, y, rule: str) -> tuple[np.ndarray | None, str]:
    """Weights from replicates, and why they were or were not used. `rule`:

    - 'none': unweighted.
    - 'replicates': 1/s_i² of each level's own replicates (Miller & Miller eq. 5.10.1);
      every level needs ≥ 2 replicates with some scatter, else ValueError.
    - 'model': 1/s(ȳ)² from a straight line s = s0 + s1·ȳ fitted to the levels' standard
      deviations against their means (a variance function, Miller & Miller §5.10: weights
      "estimated using a model"), floored at VARIANCE_FLOOR × the median level SD; every
      level needs ≥ 2 replicates and there must be ≥ 3 levels, else ValueError.
    - 'auto': 'model' when every level has ≥ MIN_REPLICATES_FOR_WEIGHTS replicates and
      there are ≥ 3 levels, else unweighted.

    Why not the raw 1/s_i² by default: from 3 replicates s_i has 2 degrees of freedom, and
    weighting by it made the slope's 95 % interval cover the true slope 81–83 % of the
    time on simulated homoscedastic lines (5 levels × 3 replicates, 2,000 seeds); the
    variance function covers 90 % there and 89–92 % (vs 73 % unweighted) when the scatter
    grows 3 % per unit signal."""
    if rule not in WEIGHTS:
        raise ValueError(f"weights must be one of {WEIGHTS}, not {rule!r}")
    if rule == "none":
        return None, "unweighted (asked)"
    lab = levels(x)
    y = np.asarray(y, float)
    counts = np.bincount(lab)
    m = counts.size
    need = MIN_REPLICATES_FOR_WEIGHTS if rule == "auto" else 2
    sd = np.array([np.std(y[lab == k], ddof=1) if counts[k] > 1 else math.nan
                   for k in range(m)])  # fmt: skip
    short = counts.min() < need or (rule != "replicates" and m < 3)
    if short or not np.all(np.isfinite(sd) & (sd > 0)):
        why = (f"weights need ≥ {need} replicates with some scatter at every concentration"
               f"{'' if rule == 'replicates' else ' and ≥ 3 concentrations'} (fewest "
               f"replicates: {counts.min()}, concentrations: {m})")  # fmt: skip
        if rule != "auto":
            raise ValueError(why)
        return None, f"unweighted: {why}"
    if rule == "replicates":
        return 1.0 / sd[lab] ** 2, (f"weighted by 1/s² of each concentration's own "
                                    f"{counts.min()}–{counts.max()} replicates")  # fmt: skip
    ybar = np.array([np.mean(y[lab == k]) for k in range(m)])
    s1, s0 = np.polyfit(ybar, sd, 1)
    s_model = np.maximum(s0 + s1 * ybar, VARIANCE_FLOOR * float(np.median(sd)))
    return 1.0 / s_model[lab] ** 2, (
        f"weighted by 1/s² with s = {s0:.3g} A + {s1:.3g}·ȳ fitted to the SDs of "
        f"{m} concentrations ({counts.min()}–{counts.max()} replicates each)"
    )


def lack_of_fit(x, y, line: dict) -> dict | None:
    """The lack-of-fit F test of a line with replicates (pure error), with the line's own
    weights (fixed, known weights only: analyse() passes the unweighted line); None when
    it cannot be made (fewer than 3 levels or no replicate)."""
    x, y = np.asarray(x, float), np.asarray(y, float)
    lab, w = levels(x), line["weights"]
    m, n = int(lab.max()) + 1, x.size
    if m < 3 or n <= m:
        return None
    ss_pe = 0.0
    for k in range(m):
        sel = lab == k
        ybar = np.sum(w[sel] * y[sel]) / np.sum(w[sel])
        ss_pe += float(np.sum(w[sel] * (y[sel] - ybar) ** 2))
    ss_lof = max(line["ss_res"] - ss_pe, 0.0)  # ≥ 0 but for rounding
    df_lof, df_pe = m - 2, n - m
    if ss_pe <= 0:
        return {"levels": m, "n": n, "df_lack_of_fit": df_lof, "df_pure_error": df_pe,
                "F": math.inf if ss_lof > 0 else math.nan, "p": 0.0 if ss_lof > 0 else math.nan,
                "verdict": "no scatter between replicates: the test cannot be made"}  # fmt: skip
    F = (ss_lof / df_lof) / (ss_pe / df_pe)
    p = float(stats.f.sf(F, df_lof, df_pe))
    verdict = ("lack of fit: the line does not describe these levels (narrow the range)"
               if p < ALPHA else "no significant lack of fit")  # fmt: skip
    return {"levels": m, "n": n, "df_lack_of_fit": df_lof, "df_pure_error": df_pe,
            "ss_lack_of_fit": ss_lof, "ss_pure_error": ss_pe, "F": float(F), "p": p,
            "alpha": ALPHA, "verdict": verdict}  # fmt: skip


def _qualify_lof(lof: dict, x, y, weighted: bool) -> None:
    """Say what the lack-of-fit p assumes: equal variances at every level (the F law of
    the unweighted test). When the line was weighted, or Bartlett's test rejects equal
    variances at ALPHA, `approximate` is True: with unequal variances the nominal 5 % test
    rejected a simulated straight line 22 % of the time."""
    lab = levels(x)
    groups = [y[lab == k] for k in np.unique(lab)]
    p_eq = math.nan
    if all(g.size > 1 for g in groups) and all(np.var(g) > 0 for g in groups):
        p_eq = float(stats.bartlett(*groups).pvalue)
    lof["equal_variance_p"] = p_eq
    lof["approximate"] = bool(weighted or (p_eq == p_eq and p_eq < ALPHA))
    lof["note"] = ("on the unweighted line, assuming one variance at every level"
                   + ("; approximate: the variances differ (the line is weighted or "
                      "Bartlett's test rejects equal variances)" if lof["approximate"]
                      else ""))  # fmt: skip


def t95(dof: int) -> float:
    """Two-sided 95 % Student t quantile."""
    return float(stats.t.ppf(1 - ALPHA / 2, dof))


def standard_addition(added_M, signal, dilution: float = 1.0) -> dict:
    """Method of standard additions: c_x = a/b (signed: minus the line's x-intercept; ≤ 0
    means no analyte is quantified, and analyse() warns), its
    standard deviation s_xE = (s_y/x/|b|)·√(1/n + ȳ²/(b²Σ(x − x̄)²)) (Miller & Miller
    2018 eq. 5.8.1, unweighted) and the 95 % interval ± t(n − 2)·s_xE; c_sample =
    `dilution`·c_x (the factor from the measured solution back to the sample)."""
    if not (math.isfinite(dilution) and dilution > 0):
        raise ValueError(f"dilution must be a finite factor > 0, not {dilution!r}")
    line = fit_line(added_M, signal)
    a, b, n = line["a"], line["b"], line["n"]
    if not b > 0:
        raise ValueError("the signal does not grow with the added concentration (slope ≤ 0): "
                         "no standard-addition estimate")  # fmt: skip
    cx = a / b
    s = (line["s_yx"] / abs(b)) * math.sqrt(1.0 / n + line["y_mean"] ** 2 / (b**2 * line["sxx"]))
    t = t95(line["dof"])
    return {"c_x_M": cx, "s_c_x_M": s, "ci95_M": t * s, "t95": t,
            "c_sample_M": cx * dilution, "s_c_sample_M": s * dilution,
            "ci95_sample_M": t * s * dilution, "dilution": dilution,
            "line": line}  # fmt: skip


# ---------------------------------------------------------------- the whole calibration
@dataclass
class _Point:
    """One file's place in the calibration."""

    name: str
    conc_M: float | None = None
    blank: bool = False
    Ep_V: float | None = None
    ip_A: float | None = None
    signal_A: float | None = None
    status: str = "ok"
    warning: str | None = None
    used: bool = False
    row: dict = field(default_factory=dict, repr=False)


def analyse(curves: list[Curve], how: PeakSettings, *, mode: str = "calibration",
            weights: str = "auto", range_M: tuple[float, float] | None = None,
            area_cm2: float | None = None, dilution: float = 1.0,
            refused: list[tuple[str, str]] | None = None) -> tuple[dict, pd.DataFrame]:  # fmt: skip
    """Read every curve's peak, fit the line and derive the figures of merit. Returns
    (summary, table): the summary is the manifest's `calibration` block without the file
    list; the table one row per file (name, conc_M, role, Ep_V, ip_A, signal_A, used,
    fitted_A, residual_A, std_residual, status, warning). `refused` holds files already
    refused while reading (name, reason); they appear in the table too. ValueError when
    no line can be fitted (too few standards), naming why."""
    how.validate()
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, not {mode!r}")
    if range_M is not None:
        lo, hi = (float(v) for v in range_M)
        if not (math.isfinite(lo) and math.isfinite(hi) and 0 <= lo < hi):
            raise ValueError(f"range_M is (low, high) in M with 0 ≤ low < high, not {range_M!r}")
    if area_cm2 is not None and not (math.isfinite(area_cm2) and area_cm2 > 0):
        raise ValueError(f"area_cm2 must be a finite area > 0, not {area_cm2!r}")
    warnings: list[str] = []
    pts: list[_Point] = [_Point(n, status=f"refused: {why}") for n, why in refused or []]
    live: list[tuple[_Point, Curve]] = []
    for c in curves:
        p = _Point(c.name)
        pts.append(p)
        try:
            if c.conc_M is not None:
                conc = float(c.conc_M)
                if not (math.isfinite(conc) and conc >= 0):
                    raise ValueError(f"{_leaf(c.name)!r}: concentration {c.conc_M!r} is not "
                                     "a finite value ≥ 0 M")  # fmt: skip
                p.conc_M, p.blank = conc, conc == 0.0 and mode == "calibration"
            else:
                p.conc_M, p.blank = name_concentration(c.name, mode)
        except ValueError as exc:
            p.status = f"refused: {exc}"
            continue
        live.append((p, c))

    # standards first: their peaks set the sign and the potential a blank is read at
    for p, c in live:
        if p.blank:
            continue
        try:
            p.row = read_peak(c, how)
        except ValueError as exc:
            p.status = f"no peak read: {exc}"
            continue
        p.status, p.warning = p.row["status"], p.row.get("warning")
        if p.status == "ok":
            p.Ep_V, p.ip_A = float(p.row["Ep_V"]), float(p.row["ip_A"])
    read = [p for p, _ in live if not p.blank and p.status == "ok"]
    if not read:
        raise ValueError("no standard's peak could be read: " + _why(pts))
    # the sign and the potential blanks are read at come from the standards that will be
    # fitted: standards outside range_M do not vote
    inside = [p for p in read if _in_range(p.conc_M, range_M)] or read
    sign = 1.0 if sum(math.copysign(1.0, p.ip_A) for p in inside) >= 0 else -1.0
    for p in read:
        if math.copysign(1.0, p.ip_A) != sign:
            p.status = "peak of the other sign than the other standards' (not used)"
        else:
            p.signal_A = sign * p.ip_A
    voters = [p for p in inside if p.signal_A is not None]
    E_ref = float(np.median([p.Ep_V for p in voters]))

    blanks = []
    for p, c in live:
        if not p.blank:
            continue
        try:
            row = read_peak(c, how, sign=sign if how.technique != "CV" else None)
        except ValueError as exc:
            p.status = f"blank not read: {exc}"
            continue
        value, why = blank_response(row, E_ref, sign)
        p.status = "blank" if value is not None else f"blank not read: {why}"
        if value is not None:
            p.signal_A = value
            blanks.append(value)

    stds = [p for p in pts if not p.blank and p.signal_A is not None]
    for p in stds:
        p.used = _in_range(p.conc_M, range_M)
        if not p.used:
            p.status = "outside the fitted range"
    used = [p for p in stds if p.used]
    x = _nominal(np.array([p.conc_M for p in used], float))
    x_of = dict(zip((id(p) for p in used), x))  # the snapped x a fitted point was fitted at
    y = np.array([p.signal_A for p in used])
    if len(used) < 3 or np.unique(levels(x)).size < 2:
        raise ValueError(f"{len(used)} standard(s) read in the range: a line needs at least 3 "
                         "at 2 or more concentrations. " + _why(pts))  # fmt: skip

    summary: dict = {"mode": mode, "peak": how.record(), "peak_sign": sign,
                     "signal": "|i_p|: the baseline-corrected peak current's magnitude (A)",
                     "E_ref_V": E_ref,
                     "range_M": None if range_M is None else list(range_M)}  # fmt: skip
    if mode == "standard_addition":
        sa = standard_addition(x, y, dilution)
        line = sa.pop("line")
        weight_note = "unweighted (Miller & Miller eq. 5.8.1 is for the unweighted line)"
        summary["standard_addition"] = sa
        if not sa["c_x_M"] > 0:
            warnings.append(f"c_x = {sa['c_x_M']:.3g} M ≤ 0: the unspiked signal is at or "
                            "below the line's zero; no analyte is quantified (a baseline "
                            "offset or a wrong blank correction?)")  # fmt: skip
    else:
        w, weight_note = replicate_weights(x, y, weights)
        line = fit_line(x, y, w)
    summary["fit"] = _line_record(line, weight_note)
    # weights estimated from these same replicates do not give the F distribution its
    # nominal law: the test runs on the unweighted line
    lof = lack_of_fit(x, y, fit_line(x, y))
    if lof is not None:
        _qualify_lof(lof, x, y, weighted=not np.allclose(line["weights"], 1.0))
    summary["lack_of_fit"] = lof
    if lof is not None and not math.isnan(lof.get("p", math.nan)) and lof["p"] < ALPHA:
        approx = " (approximate: unequal variances)" if lof.get("approximate") else ""
        warnings.append(f"lack of fit (p = {lof['p']:.3g}{approx}): the response is not "
                        "linear over the levels fitted; narrow range_M")  # fmt: skip
    b = line["b"]
    summary["sensitivity_A_per_M"] = b
    summary["sensitivity_err_A_per_M"] = line["s_b"]
    summary["area_cm2"] = area_cm2
    summary["sensitivity_A_per_M_cm2"] = None if area_cm2 is None else b / area_cm2
    if mode == "calibration":
        summary["detection"] = _detection(line, x, blanks, warnings)
        lo, hi = float(min(x)), float(max(x))
        loq = summary["detection"]["LOQ_M"]
        summary["fitted_span_M"] = [lo, hi]
        # the linear range is a quantifiable interval: none without an LOQ, or above the
        # highest standard
        if not math.isfinite(loq):
            summary["linear_range_M"] = None
            warnings.append("no LOQ: no linear range is reported (fitted_span_M is the span)")
        elif loq > hi:
            summary["linear_range_M"] = None
            warnings.append("the LOQ lies above the highest standard fitted: no linear range "
                            "above the LOQ")  # fmt: skip
        else:
            summary["linear_range_M"] = [max(lo, float(loq)), hi]
            if loq > lo:
                warnings.append(f"the lowest standard(s) fitted lie below the LOQ ({loq:.3g} M)")
    if line["r2"] == line["r2"] and line["dof"] < FEW_DOF:
        warnings.append(f"the line has {line['dof']} degrees of freedom: s_y/x and every "
                        "interval are rough")  # fmt: skip
    summary["warnings"] = warnings
    summary["sources"] = dict(SOURCES)

    a, s = line["a"], line["s_yx"]
    wmap = dict(zip((id(p) for p in used), line["weights"]))  # fmt: skip
    unweighted = bool(np.allclose(line["weights"], 1.0))
    rows = []
    for p in pts:
        conc = x_of.get(id(p), p.conc_M)
        fitted = a + b * conc if conc is not None and not p.blank else None
        res = None if fitted is None or p.signal_A is None else p.signal_A - fitted
        std = None
        if res is not None and s > 0 and (id(p) in wmap or unweighted):
            # a point left out of a weighted fit has no weight: no standardised residual
            std = res * math.sqrt(wmap.get(id(p), 1.0)) / s
        rows.append({"file": p.name, "conc_M": p.conc_M,
                     "role": _role(p, mode),
                     "Ep_V": p.Ep_V, "ip_A": p.ip_A, "signal_A": p.signal_A, "used": p.used,
                     "fitted_A": fitted, "residual_A": res, "std_residual": std,
                     "status": p.status, "warning": p.warning})  # fmt: skip
    return summary, pd.DataFrame(rows)


def _role(p: _Point, mode: str) -> str:
    """A file's role in the table: blank, standard, addition, or refused."""
    if p.status.startswith("refused"):
        return "refused"
    if p.blank:
        return "blank"
    return "standard" if mode == "calibration" else "addition"


def _why(pts: list[_Point]) -> str:
    """The files and their statuses, briefly (for an error message)."""
    bad = [f"{_leaf(p.name)!r}: {p.status}" for p in pts if p.status not in ("ok", "blank")]
    return "; ".join(bad[:8]) + (" …" if len(bad) > 8 else "") if bad else ""


def _line_record(line: dict, weight_note: str) -> dict:
    """The fitted line, as the manifest records it."""
    t = t95(line["dof"])
    return {"slope_A_per_M": line["b"], "slope_err_A_per_M": line["s_b"],
            "slope_ci95_A_per_M": t * line["s_b"], "intercept_A": line["a"],
            "intercept_err_A": line["s_a"], "intercept_ci95_A": t * line["s_a"],
            "s_yx_A": line["s_yx"], "r2": line["r2"], "n_points": line["n"],
            "dof": line["dof"], "weights": weight_note,
            "errors_meaning": "1σ standard errors of the least-squares line; ci95 = "
            "t(0.975, dof)·σ"}  # fmt: skip


def _detection(line: dict, x: np.ndarray, blanks: list[float], warnings: list[str]) -> dict:
    """LOD and LOQ (ICH Q2(R1) §6.3, §7.3) with the s used and where it came from."""
    b = line["b"]
    if len(blanks) >= MIN_BLANKS:
        s, dof = float(np.std(blanks, ddof=1)), len(blanks) - 1
        source = "blank"
        basis = ("standard deviation of the blanks' responses (ICH Q2(R1) §6.3.1, §7.3.1; "
                 "Currie 1995 eq. 16: σ_o ≈ σ_B only when the intercept's variance is "
                 "negligible)")  # fmt: skip
    else:
        if blanks:
            warnings.append(f"{len(blanks)} blank: at least {MIN_BLANKS} are needed for their "
                            "SD; s_y/x used instead")  # fmt: skip
        w = line["weights"]
        if np.allclose(w, 1.0):
            s = line["s_yx"]
            basis = ("residual standard deviation of the line, s_y/x (ICH Q2(R1) §6.3.2, "
                     "§7.3.2; Miller & Miller §5.7)")  # fmt: skip
        else:  # weighted: the scatter the weights give the lowest standard (eq. 5.10.4)
            low = int(np.argmin(x))
            s = line["s_yx"] / math.sqrt(w[low])
            basis = ("residual standard deviation of the weighted line at the lowest "
                     "standard, s_(y/x)w/√w_low (ICH Q2(R1) §6.3.2; Miller & Miller "
                     "eqs. 5.10.4–5.10.5)")  # fmt: skip
        source, dof = "residual", line["dof"]
    if source == "residual" and not np.allclose(line["weights"], 1.0):
        warnings.append(f"the weighted s is the variance function's scatter at the lowest "
                        f"standard ({float(np.min(x)):.3g} M), not measured near the LOD: "
                        "validate with blanks or standards near the limits (ICH Q2(R1) "
                        "§6.3.2)")  # fmt: skip
    if not s > 0:
        warnings.append("s = 0: no scatter to estimate the noise from (identical blanks, or "
                        "points exactly on the line); no LOD or LOQ")  # fmt: skip
    if dof < FEW_DOF:
        warnings.append(f"s has {dof} degree(s) of freedom: the LOD and LOQ are rough")
    ok = b > 0 and s > 0
    if not b > 0:
        warnings.append("slope ≤ 0: no LOD or LOQ")
    return {"s_A": s, "s_source": source, "s_basis": basis, "s_dof": dof,
            "n_blanks": len(blanks), "LOD_M": LOD_K * s / b if ok else math.nan,
            "LOQ_M": LOQ_K * s / b if ok else math.nan, "k_LOD": LOD_K, "k_LOQ": LOQ_K,
            "formula": "LOD = 3.3·s/b, LOQ = 10·s/b (ICH Q2(R1) Part II §6.3, §7.3)"}  # fmt: skip


# ---------------------------------------------------------------- manifest
def manifest(curves: list[Curve], summary: dict, table: pd.DataFrame,
             unread: list[dict] | None = None,
             via: str = "echemlab.calibrate") -> dict:  # fmt: skip
    """The calibration's provenance record (not yet redacted or marked: provenance.redact
    and provenance.mark_untrusted do that where it leaves the process): software, citation,
    each file's base name, SHA-256 and how it was read (DATASET_FIELDS), and the
    `calibration` block (reading, line, LOD/LOQ, lack of fit, standard addition, per-file
    points and refusals)."""
    data = []
    for c in curves:
        extra = {"hashed": c.hashed}
        if c.columns is not None:
            extra["columns"] = c.columns
        if c.current_unit is not None:
            extra["current_unit"] = c.current_unit
        data.append(provenance.dataset_record(c.name, c.digest, **extra))
    data += list(unread or [])
    points = _json_rows(table)
    calib = {**summary, "points": points, "via": via}
    return {
        "kind": "calibration",
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "software": {
            "echem-lab": __version__,
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "pandas": pd.__version__,
            "python": platform.python_version(),
        },  # fmt: skip
        "cite": provenance.cite_record(False),
        "units": {
            "potential": "V",
            "current": "A, IUPAC (anodic positive)",
            "concentration": "M (mol/L)",
            "area": "cm²",
        },  # fmt: skip
        "data": data,
        "calibration": _jsonable(calib),
    }


def _json_rows(table: pd.DataFrame) -> list[dict]:
    """The table's rows as JSON-ready dicts (NaN → None)."""
    return [_jsonable(r) for r in table.to_dict(orient="records")]


def _jsonable(x):
    """A JSON-ready copy: NumPy scalars as Python ones, arrays as lists, NaN as None."""
    if isinstance(x, dict):
        return {str(k): _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return [_jsonable(v) for v in x.tolist()]
    if isinstance(x, (np.bool_, bool)):
        return bool(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (float, np.floating)):
        x = float(x)
        return x if math.isfinite(x) else ("inf" if x == math.inf else "-inf" if x == -math.inf
                                           else None)  # fmt: skip
    return x


# ---------------------------------------------------------------- a folder of files
@dataclass(frozen=True)
class ReadSettings:
    """How a folder's text exports are read: the glob `pattern` (files only, inside the
    folder, no links), the potential and current columns (0-based; None: the first column
    named like a potential / current, else 0 and 1), the current unit (None: from the
    column's name) and, for a DPV, the pulse's sign (None: from the data)."""

    pattern: str = "*.txt"
    potential_column: int | None = None
    current_column: int | None = None
    current_unit: str | None = None
    sign: float | None = None


UNIT_FACTORS = {"A": 1.0, "mA": 1e-3, "µA": 1e-6, "uA": 1e-6, "nA": 1e-9}


def discover(folder: Path, pattern: str) -> tuple[list[Path], list[tuple[str, str]]]:
    """The regular files `pattern` finds inside `folder`, and those left out with why (a
    symbolic link, outside the folder, a PalmSens session or DropView file). As
    fit_folder.py's discovery: the pattern is not trusted to name what may be read."""
    root = folder.resolve()
    files, left = [], []
    for p in sorted(folder.glob(pattern)):
        parts = p.relative_to(folder).parts
        chain = [folder.joinpath(*parts[:k]) for k in range(1, len(parts) + 1)]
        if any(q.is_symlink() for q in chain):
            left.append((p.name, "a symbolic link: not followed"))
        elif not p.resolve().is_relative_to(root):
            left.append((p.name, "outside the data folder"))
        elif p.is_file() and p.suffix.lower() == ".pssession":
            left.append((p.name, "a PalmSens session: export its curves as text (2.1)"))
        elif p.is_file() and p.suffix.lower() == ".exp":
            left.append((p.name, "a DropView file: export its curves as text"))
        elif p.is_file():
            files.append(p)
    return files, left


def read_curve(path: Path, root: Path, technique: str, how: ReadSettings) -> Curve:
    """One text export as a Curve: bounded read (io.read_path: one descriptor, no links
    between root and the file, at most max_file_bytes; io.read_numeric_table's budgets),
    columns and unit as `how` says, the scan rate of a CV from its header, time column or
    name. ValueError (or LimitError) with the reason."""
    raw = io.read_path(path, follow_symlinks=False, root=root)
    table = io.read_numeric_table(raw)
    names = list(table.columns)
    ce = how.potential_column
    ci = how.current_column
    if ce is None:
        ce = io.find_column(names, "potential")
        ce = 0 if ce is None else ce
    if ci is None:
        ci = io.find_column(names, "current")
        ci = 1 if ci is None else ci
    if max(ce, ci) >= table.shape[1] or ce == ci:
        raise ValueError(f"has {table.shape[1]} columns: potential {ce} and current {ci} "
                         "cannot be read")  # fmt: skip
    unit = how.current_unit or io.detect_current_unit(names[ci])
    if unit not in UNIT_FACTORS:
        raise ValueError(f"current unit not in column name {str(names[ci])!r}: give it "
                         "(--current-unit)")  # fmt: skip
    E = table.iloc[:, ce].to_numpy(float)
    i = table.iloc[:, ci].to_numpy(float) * UNIT_FACTORS[unit]
    rate = None
    if technique == "CV":
        t_col = io.find_column(names, "time")
        t = table.iloc[:, t_col].to_numpy(float) if t_col is not None else None
        rate = io.detect_scan_rate(raw, path.name, t, E)[0]
    cols = {"potential": int(ce), "current": int(ci), "names": [str(names[ce]), str(names[ci])]}
    return Curve(name=path.name, x=E, current=i, digest=raw, hashed="file bytes",
                 sign=how.sign, scan_rate_V_s=rate, columns=cols, current_unit=unit)  # fmt: skip


def read_folder(folder, technique: str, how: ReadSettings = ReadSettings()
                ) -> tuple[list[Curve], list[tuple[str, str]], list[dict]]:  # fmt: skip
    """Every file of a folder as a Curve, under the budgets in force (limits.current()):
    the number of files (max_calibration_files) is checked before any is read, and each
    read is bounded. Returns (curves, refused (name, reason), unread dataset records). A
    file that cannot be read is refused with its reason; a LimitError on a file's size is
    raised (a budget is not a property of one file to report and go on)."""
    folder = Path(folder)
    if not folder.is_dir():
        raise ValueError(f"{folder} is not a folder")
    if technique not in TECHNIQUES:
        raise ValueError(f"technique must be one of {TECHNIQUES}, not {technique!r}")
    files, left = discover(folder, how.pattern)
    _limits.current().check("max_calibration_files", len(files), "files in one calibration")
    curves, refused, unread = [], list(left), []
    for p in files:
        try:
            curves.append(read_curve(p, folder, technique, how))
        except _limits.LimitError:
            raise
        except (OSError, ValueError) as exc:
            # an OSError names the path: only its type and reason are recorded
            # (replacing only the data folder's prefix would still leave a sub-folder's name)
            if isinstance(exc, OSError):
                why = f"{type(exc).__name__}: {exc.strerror or 'cannot be read'}"
            else:
                why = f"{type(exc).__name__}: {exc}"
            refused.append((p.name, f"not read: {why}"))
            unread.append({"file": p.name, "sha256": None, "unread": why})
    return curves, refused, unread


# ---------------------------------------------------------------- command line
def _floats(text: str, n: int, what: str) -> tuple[float, ...]:
    """Comma-separated numbers ('1e-6,5e-5'), exactly n of them."""
    try:
        vals = tuple(float(v) for v in text.split(","))
    except ValueError:
        raise ValueError(f"{what}: numbers separated by a comma, not {text!r}") from None
    if len(vals) != n:
        raise ValueError(f"{what}: {n} numbers separated by a comma, not {text!r}")
    return vals


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point (calibrate_folder.py): calibrate a folder of exports,
    write results.csv and calibration.json (atomic, exclusive unless --overwrite)."""
    import argparse
    import os
    import sys

    from . import ECHEMLAB_CITATION, ECHEMLAB_CREDIT, api
    from .console import utf8_stdio

    utf8_stdio()  # σ, ⁻, ≥ in the help and the report: a redirected cp1252 stream failed
    ap = argparse.ArgumentParser(
        prog="calibrate_folder.py",
        description="A calibration line (or a standard addition) from a folder of DPV, SWV "
        "or CV exports, each file's concentration in its name ('DA_10uM_r1.txt', "
        "'blank_2.txt').",
    )  # fmt: skip
    ap.add_argument("--data-dir", required=True, type=Path, help="folder with the exports")
    ap.add_argument("--technique", required=True, choices=TECHNIQUES)
    ap.add_argument("--mode", default="calibration", choices=MODES)
    ap.add_argument("--pattern", default="*.txt", help="files to read (glob; default *.txt)")
    ap.add_argument("--potential-column", type=int, help="0-based (default: by name, else 0)")
    ap.add_argument("--current-column", type=int, help="0-based (default: by name, else 1)")
    ap.add_argument("--current-unit", choices=sorted(UNIT_FACTORS),
                    help="default: from the current column's name")  # fmt: skip
    ap.add_argument("--sign", type=int, choices=(1, -1),
                    help="a pulse peak's sign (+1 anodic, −1 cathodic); default from the "
                    "data")  # fmt: skip
    ap.add_argument("--sweep", default="out", choices=SWEEPS,
                    help="out (a CV's forward sweep) or return")  # fmt: skip
    ap.add_argument("--baseline", choices=peaks.BASELINES,
                    help="the peak reader's baseline (default: two_sided for pulses, linear "
                    "for CV)")  # fmt: skip
    ap.add_argument("--smooth-mV", type=float, help="Savitzky–Golay span (mV)")
    ap.add_argument("--weights", default="auto", choices=WEIGHTS)
    ap.add_argument("--range-M", help="low,high: the standards fitted (M)")
    ap.add_argument("--area-cm2", type=float, help="electrode area, for A M⁻¹ cm⁻²")
    ap.add_argument("--dilution", type=float, default=1.0,
                    help="standard addition: factor from the measured solution to the "
                    "sample")  # fmt: skip
    ap.add_argument("--out", type=Path, help="output folder (default: inside --data-dir)")
    ap.add_argument("--overwrite", action="store_true", help="replace calibration.json")
    ap.add_argument("--manifest-include", default="", metavar="paths",
                    help="what the manifest records beyond file base names and SHA-256: "
                    "'paths'")  # fmt: skip
    args = ap.parse_args(argv)
    if not args.data_dir.is_dir():
        ap.error(f"{args.data_dir} is not a folder")
    include = [n.strip() for n in args.manifest_include.split(",") if n.strip()]
    try:
        provenance.include_set(include)
        rng = None if args.range_M is None else _floats(args.range_M, 2, "--range-M")
    except ValueError as exc:
        ap.error(str(exc))
    base = None if args.baseline is None else BaselineSpec(method=args.baseline)
    try:
        res = api.calibrate(
            args.data_dir, technique=args.technique, mode=args.mode, sweep=args.sweep,
            baseline=base, smooth_V=None if args.smooth_mV is None else args.smooth_mV / 1e3,
            area_cm2=args.area_cm2, weights=args.weights, range_M=rng,
            dilution=args.dilution, pattern=args.pattern,
            potential_column=args.potential_column, current_column=args.current_column,
            current_unit=args.current_unit, sign=args.sign,
        )  # fmt: skip
    except api.EchemLabError as exc:  # LimitError, InputError: said, nothing written
        print(f"calibrate_folder.py: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 2
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    out = args.out or args.data_dir / "echem-lab_calibration" / stamp
    csv, man = out / "results.csv", out / "calibration.json"
    if not args.overwrite and (csv.exists() or man.exists()):
        print(f"calibrate_folder.py: {out} already holds results (--overwrite to replace "
              "them)", file=sys.stderr)  # fmt: skip
        return 2
    # the table is written to a temporary first and takes its name only once the manifest
    # is written: a failure leaves neither half of a new result
    tmp = out / f".results.{os.getpid()}.csv.tmp"
    # with --overwrite the earlier pair is moved aside first and put back if the new pair
    # cannot be completed, so the folder ends with the old pair or the new one, never a
    # mix
    saved: dict[Path, Path] = {}
    made: list[Path] = []
    try:
        out.mkdir(parents=True, exist_ok=True)
        res.table.to_csv(tmp, index=False, lineterminator="\n")  # LF on every OS
        for f in (csv, man):
            if f.exists():
                bak = out / f".{f.name}.{os.getpid()}.bak"
                os.replace(f, bak)
                saved[f] = bak  # only once moved: a locked file is not "restored" from nothing
        api.write_manifest(res, man, overwrite=False, include=include)
        made.append(man)
        os.replace(tmp, csv)
    except (OSError, api.EchemLabError) as exc:
        for f in made:
            f.unlink(missing_ok=True)
        for f, bak in saved.items():
            os.replace(bak, f)
        print(f"calibrate_folder.py: outputs not written: {type(exc).__name__}: {exc}",
              file=sys.stderr)  # fmt: skip
        return 2
    finally:
        tmp.unlink(missing_ok=True)
    for bak in saved.values():
        bak.unlink(missing_ok=True)
    print(_report(res))
    print(f"\nResults: {out / 'results.csv'}\nManifest: {out / 'calibration.json'}")
    print(f"\n{ECHEMLAB_CREDIT}\nPlease cite:\n  {ECHEMLAB_CITATION}")
    return 0


def _report(res) -> str:
    """A calibration result in a few printed lines."""
    lines = [f"{res.mode} ({res.technique}), {int(res.table['used'].sum())} standards fitted, "
             f"weights: {res.manifest['calibration']['fit']['weights']}",
             f"  sensitivity b = {res.sensitivity_A_per_M:.4g} ± "
             f"{res.sensitivity_err_A_per_M:.2g} A/M (1σ)"
             + ("" if res.sensitivity_A_per_M_cm2 is None
                else f", {res.sensitivity_A_per_M_cm2:.4g} A M⁻¹ cm⁻²"),
             f"  intercept a = {res.intercept_A:.4g} ± {res.intercept_err_A:.2g} A, "
             f"r² = {res.r2:.6f}"]  # fmt: skip
    if res.mode == "calibration":
        src = "blanks" if res.s_source == "blank" else "residuals"
        lines.append(f"  LOD = {res.lod_M:.3g} M, LOQ = {res.loq_M:.3g} M (s = {res.s_A:.3g} A "
                     f"from the {src})")  # fmt: skip
        if res.linear_range_M is not None:
            lo, hi = res.linear_range_M
            lines.append(f"  linear range {lo:.3g}–{hi:.3g} M")
    if res.standard_addition is not None:
        sa = res.standard_addition
        lines.append(f"  c_x = {sa['c_x_M']:.4g} ± {sa['ci95_M']:.2g} M (95 %); sample "
                     f"{sa['c_sample_M']:.4g} ± {sa['ci95_sample_M']:.2g} M")  # fmt: skip
    if res.lack_of_fit is not None:
        lof = res.lack_of_fit
        lines.append(f"  lack of fit: F = {lof['F']:.3g}, p = {lof['p']:.3g}: {lof['verdict']}")
    lines += [f"  ! {w}" for w in res.warnings]
    bad = res.table[~res.table["status"].isin(["ok", "blank", "outside the fitted range"])]
    lines += [f"  - {f}: {s}" for f, s in zip(bad["file"], bad["status"])]
    return "\n".join(lines)
