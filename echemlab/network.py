"""
network.py — the reaction network and its compile step.

A mechanism is a set of species (with a phase) and reactions with integer stoichiometry
on both sides, electrons and H⁺ as reservoirs, and a rate law whose parameters are
variable keys, never numbers. Every
model kind is translated into this one structure (`from_mechanism` for a MechanismSpec);
`compile_network` derives what the core needs once:

- the stoichiometric matrix N (species × reactions), split into volume reactions (all
  species dissolved, no electron) and boundary reactions (Bieniasz 1996c p. 408, from the
  species attributes of Table 1, p. 407; 1996a Assumption 2, p. 34);
- `K_lin`, the constant chemistry matrix, when every volume reaction is first order,
  and otherwise the volume source N_vol·r(c) and its Jacobian values on a fixed local
  pattern, closed form per law, no automatic differentiation;
- conservation laws (left null space of N), the thermodynamic cycles (right null space of
  N with e⁻ and H⁺ counted) and the Wegscheider check on every cycle: Σ ω_r ln K_r = 0
  (Bieniasz 1996a eq. 25, p. 37). An empty constant (None) is
  derived when the cycles fix it, i.e. when its unit vector lies in the row space of the
  cycle matrix restricted to the empty constants; otherwise it is named as underivable.
  The unknowns are the unique empty keys (a key shared by several reactions is one
  unknown), and the completed values are checked against every cycle;
  an empty constant in no cycle is underivable too. ln K is formed in logs (ln k_f −
  ln k_b), never as a ratio. Given constants that disagree are
  refused;
- the equilibrated bulk: every reversible volume reaction at equilibrium with the total
  of each conserved group kept (equilibrium rows: Bieniasz 1996a eq. 38, p. 40; totals
  kept and the Newton in ln c: echem-lab's own choice, applied to every model); the
  constants of an accepted loop (closed to CYCLE_TOL_V) are first projected onto an
  exactly consistent set. Species that a
  conserved group with zero total forces to zero are found first (a linear programme)
  and left out of the Newton; each conserved total is judged on
  its own scale, so a small nonzero total is kept;
- the parameter map (key → reactions and law parameters), boundary groups, the
  characteristic lengths √(D/k_eff) for the mesh, and warnings: no positive conservation
  law (an inactive product `B →`: a warning, never a refusal; the
  e⁻ and H⁺ rows are left out by design, `_positive_conservation`), duplicate reactions,
  irreversible reactions whose reactants are all in the bulk, and illegal loops through
  irreversible steps (`illegal_loops`, Bieniasz 1996a §3.1, p. 38).

- on request, fast first-order steps a ⇌ b as equilibrium rows
  (`equilibrium_rows`: species pair, ln K, bounded weights; `without` drops them from
  the network whose chemistry runs on rates), for solution.simulate's
  equilibrium="algebraic".

Surface, film and mixed models are networks too, saved and read by model_file.py
but not compiled here: their states are `ads` or `film` species, their couples bv or marcus
reactions (k0 in s⁻¹ on a surface), a square's protonations mass_action, their exchanges
with dissolved species the BOUNDARY_LAWS, and Γ_T, Frumkin, dispersion and film transport a
Phase (an activity model, not a reaction). The core runs them as boundary blocks
from the surface or mixed model the network reads back to.

Rate convention: IUPAC rate of reaction, r = k_f Π c^ν (lhs) − k_b Π c^ν (rhs) and
dc/dt = N·r, so `2 B = B2` at k gives dc_B/dt = −2k c_B² (Soft Potato's "k by dimer
formation"). k is typed in M^(1−order) s⁻¹ and converted to SI here; H⁺ is a buffered
reservoir at 10^−pH M. The saved format declares this convention.

Equilibrium constants used by the cycle check (standard state a_H⁺ = 1, E = 0):
transfer Ox + n e⁻ + m H⁺ = Red, ln K = n f E⁰ + m ln10 pH_ref (E⁰ typed at pH_ref, as
mechanism.at_pH reads it); protonation base + H⁺ = acid, ln K = ln10 pKa; reversible
mass action, ln K = ln(k_f/k_b), or ln K when typed as K.

Inputs:  a Network and a mapping of variable key → value (None = empty, derived if a
         cycle fixes it; NaN = still to be filled in, propagates).
Outputs: Compiled (matrices, rates, IC, checks), used by solution.simulate and
         mechanism.MechanismSpec (cycle_pKa, problems, at_pH, param_keys).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field, replace
from fractions import Fraction
from typing import Mapping

import numpy as np
from scipy.special import expit

# Second-order kinds (mechanism.SECOND_ORDER_KINDS, not imported: mechanism imports this)
SECOND_ORDER = ("second_order", "dimerization", "disproportionation")
# Same constants as mechanism.F_RT_25C and M_TO_MOL_M3 (this module imports nothing from
# mechanism, which imports it).
FARADAY_C_MOL, GAS_J_MOL_K = 96485.33212, 8.314462618  # CODATA 2018, as solution
T_25C_K = 298.15
F_RT = FARADAY_C_MOL / (GAS_J_MOL_K * T_25C_K)  # 1/V at 25 °C (a network's default f)
LN10 = math.log(10)
M_TO_MOL_M3 = 1e3  # 1 M = 1000 mol/m³
# A cycle must close to within this, in volts per electron moved around it (a pure
# chemical cycle: RT/F·|Σ ω ln K|). Rounding margin only (mechanism.CYCLE_TOL_V).
CYCLE_TOL_V = 1e-6
# Newton in ln c for the equilibrated bulk: residual target (ln units and relative totals)
# and the residual below which a bulk is already at equilibrium and is returned unchanged
# (so an at_pH-equilibrated bulk is not moved by round-off in the core).
IC_TOL = 1e-13
IC_MAX_ITER = 200

PHASES = ("sol", "ads", "film")
LAWS = ("mass_action", "bv", "marcus")
# Laws of the exchanges between a surface state and a dissolved species ("langmuir" and
# "dissolution"): saved in a network file and run by the mixed model's
# boundary blocks (mixed.py), never compiled here.
BOUNDARY_LAWS = ("langmuir", "dissolution")


@dataclass(frozen=True)
class Species:
    """A species: name, phase, D (cm²/s; sol) and amount (bulk mM; ads/film: share)."""

    name: str
    phase: str = "sol"
    D_cm2_s: float = math.nan
    amount: float = 0.0


@dataclass(frozen=True)
class Reaction:
    """lhs + n e⁻ + m H⁺ = rhs with a rate law; `params` maps law parameter → variable key.

    mass_action parameters: kf, and for a reversible reaction one of kb, pKa (base + H⁺ =
    acid, K = 10^pKa) or K; a pH gate: gate = "base" | "acid" with
    gate_pKa. bv: E0, k0, alpha. marcus: E0, k0, lambda.
    """

    lhs: tuple[tuple[str, int], ...]
    rhs: tuple[tuple[str, int], ...]
    electrons: int = 0
    protons: int = 0
    law: str = "mass_action"
    params: tuple[tuple[str, str], ...] = ()
    label: str = ""
    gate: str | None = None

    @property
    def keys(self) -> dict[str, str]:
        """Law parameter → variable key."""
        return dict(self.params)

    @property
    def reversible(self) -> bool:
        """True when the reaction has an equilibrium constant (a cycle constrains it)."""
        if self.law in ("bv", "marcus"):
            return True
        return any(p in self.keys for p in ("kb", "pKa", "K"))

    @property
    def constant(self) -> str | None:
        """Law parameter that holds the equilibrium constant (derived when empty)."""
        if self.law in ("bv", "marcus"):
            return "E0"
        return next((p for p in ("pKa", "K", "kb") if p in self.keys), None)


@dataclass(frozen=True)
class Phase:
    """The laws of a surface phase that are not reactions.

    name: "ads" (a layer) or "film". params maps law parameter → variable key: Gamma (Γ_T,
    mol/cm²), Gamma_max (site capacity, ads), beta/gamma/lambda/mu (Frumkin interaction
    coefficients × θ_T, ads), sigma_E0 (Gaussian dispersion of E0', V, ads), tau (d²/D_ct,
    s, film) and tau_ratio (τ_ox/τ_red, film). They are the isotherm, site distribution and
    charge transport of surface.SurfaceModel, which the core runs as boundary blocks.
    """

    name: str
    params: tuple[tuple[str, str], ...] = ()

    @property
    def keys(self) -> dict[str, str]:
        """Law parameter → variable key."""
        return dict(self.params)


@dataclass(frozen=True)
class Network:
    """Species and reactions; pH resolves the H⁺ reservoir, pH_ref the typed E⁰; phases
    hold the laws of a surface phase that are not reactions."""

    species: tuple[Species, ...]
    reactions: tuple[Reaction, ...]
    pH: float | None = None
    pH_ref: float = 0.0
    phases: tuple[Phase, ...] = ()
    # Temperature, K: sets f = F/RT, the E⁰ term of every ln K and the cycle tolerance.
    T_K: float = T_25C_K

    @property
    def f(self) -> float:
        """F/RT at the network's temperature, 1/V."""
        return FARADAY_C_MOL / (GAS_J_MOL_K * self.T_K)

    @property
    def names(self) -> list[str]:
        """Species names in order."""
        return [s.name for s in self.species]

    def matrix(self, reservoirs: bool = False) -> np.ndarray:
        """N (n_s × n_r), integer; with `reservoirs`, two more rows: e⁻ and H⁺ (consumed
        on the lhs, so −n and −m)."""
        index = {n: i for i, n in enumerate(self.names)}
        rows = len(index) + (2 if reservoirs else 0)
        N = np.zeros((rows, len(self.reactions)), dtype=int)
        for r, rx in enumerate(self.reactions):
            for name, nu in rx.lhs:
                N[index[name], r] -= nu
            for name, nu in rx.rhs:
                N[index[name], r] += nu
            if reservoirs:
                N[-2, r] -= rx.electrons
                N[-1, r] -= rx.protons
        return N

    def is_volume(self, r: int) -> bool:
        """Volume reaction: no electron and every species dissolved (else boundary)."""
        rx = self.reactions[r]
        phase = {s.name: s.phase for s in self.species}
        return rx.electrons == 0 and all(phase[n] == "sol" for n, _ in rx.lhs + rx.rhs)

    def parameter_map(self) -> dict[str, list[tuple[int, str]]]:
        """Variable key → [(reaction index, law parameter)]: fit keys and ∂f/∂p."""
        out: dict[str, list[tuple[int, str]]] = {}
        for r, rx in enumerate(self.reactions):
            for par, key in rx.params:
                out.setdefault(key, []).append((r, par))
        return out


# ---------------------------------------------------------------------- exact algebra
def _rref(rows: list[list[Fraction]]) -> tuple[list[list[Fraction]], list[int]]:
    """Reduced row echelon form over the rationals and its pivot columns."""
    m = [list(r) for r in rows]
    pivots: list[int] = []
    n_cols = len(m[0]) if m else 0
    lead = 0
    for col in range(n_cols):
        piv = next((i for i in range(lead, len(m)) if m[i][col] != 0), None)
        if piv is None:
            continue
        m[lead], m[piv] = m[piv], m[lead]
        p = m[lead][col]
        m[lead] = [v / p for v in m[lead]]
        for i in range(len(m)):
            if i != lead and m[i][col] != 0:
                f = m[i][col]
                m[i] = [a - f * b for a, b in zip(m[i], m[lead])]
        pivots.append(col)
        lead += 1
        if lead == len(m):
            break
    return m, pivots


def nullspace(M: np.ndarray) -> np.ndarray:
    """Integer basis (k × n_cols) of {x : M·x = 0}, exact (stoichiometry is integer)."""
    M = np.asarray(M)
    n = M.shape[1]
    if n == 0:
        return np.zeros((0, 0), dtype=int)
    rows = [[Fraction(int(v)) for v in row] for row in M] or [[Fraction(0)] * n]
    red, pivots = _rref(rows)
    basis = []
    for free in (c for c in range(n) if c not in pivots):
        vec = [Fraction(0)] * n
        vec[free] = Fraction(1)
        for i, p in enumerate(pivots):
            vec[p] = -red[i][free]
        scale = math.lcm(*(v.denominator for v in vec))
        ints = [int(v * scale) for v in vec]
        g = math.gcd(*ints) or 1
        basis.append([v // g for v in ints])
    return np.array(basis, dtype=int).reshape(len(basis), n)


# ---------------------------------------------------------------------- constants
def _log(v: float) -> float:
    """ln v for v > 0 (inf for inf), NaN otherwise: log arithmetic, never a ratio that
    overflows or underflows."""
    return math.log(v) if v > 0 else math.nan  # NaN fails the test too


def _exp(x: float) -> float:
    """e^x, inf instead of an OverflowError (a derived K or k_b out of range)."""
    try:
        return math.exp(x)
    except OverflowError:
        return math.inf


def ln_K(network: Network, r: int, values: Mapping[str, float | None]) -> float | None:
    """Standard ln K of reaction r (module docstring); None when its constant is empty
    (or the reaction is irreversible); NaN when a value is still to be filled in; ±inf
    when a given value is infinite (refused by the cycle check, never skipped)."""
    rx = network.reactions[r]
    keys = rx.keys
    const = rx.constant
    if const is None:
        return None

    def val(par):
        """A law parameter's value, None when empty."""
        v = values.get(keys[par])
        return None if v is None else float(v)

    c = val(const)
    if c is None:
        return None
    if const == "E0":
        return rx.electrons * network.f * c + rx.protons * LN10 * network.pH_ref
    if const == "pKa":
        return LN10 * c
    if const == "K":
        return _log(c)
    kf = val("kf")
    if kf is None:
        return math.nan
    lf, lb = _log(kf), _log(c)
    if math.isinf(lf) and math.isinf(lb):
        return math.inf  # inf/inf: no ln K, but never NaN (that would mean "to fill in")
    return lf - lb


def _occurrences(network: Network, r: int) -> list[tuple[str, str, float, int]]:
    """The parameters of reaction r that enter its ln K, as (parameter, unit tag, u, m):
    ln K_r = Σ m·u·y + b, y the value (E⁰, pKa) or its ln (K, k_f, k_b), b the E⁰'s H⁺
    term. Occurrences of one empty key with one tag share one unknown z = u·y; m stays an
    integer, so the cycle algebra stays exact."""
    rx = network.reactions[r]
    const = rx.constant
    if const == "E0":
        return [("E0", "E0", network.f, rx.electrons)]
    if const == "pKa":
        return [("pKa", "pKa", LN10, 1)]
    if const == "K":
        return [("K", "ln", 1.0, 1)]
    return [("kf", "ln", 1.0, 1), ("kb", "ln", 1.0, -1)]  # ln K = ln k_f − ln k_b


def _given(tag: str, u: float, m: int, v: float) -> float:
    """A given parameter's term m·u·y of ln K (NaN for a non-positive K or k)."""
    return m * (_log(v) if tag == "ln" else u * v)


def _from_z(tag: str, u: float, z: float) -> float:
    """The value of a parameter from its unknown z = u·y (`_occurrences`)."""
    return _exp(z) if tag == "ln" else z / u


@dataclass
class CycleReport:
    """Wegscheider analysis: derived constants (key → value), underivable empty keys,
    keys that cannot move alone without opening a cycle, and refusal messages."""

    cycles: np.ndarray
    derived: dict[str, float] = field(default_factory=dict)
    underivable: list[str] = field(default_factory=list)
    locked: set[str] = field(default_factory=set)
    problems: list[str] = field(default_factory=list)


def cycles(network: Network) -> tuple[np.ndarray, list[int]]:
    """Basis of thermodynamic cycles (rows, over the reversible reactions only, listed by
    the returned indices): N·ω = 0 with e⁻ and H⁺ counted.
    A cycle through an irreversible reaction puts no constraint on the constants and is
    not listed; `illegal_loops` judges it (a warning, Bieniasz 1996a §3.1)."""
    rev = [r for r, rx in enumerate(network.reactions) if rx.reversible]
    if not rev:
        return np.zeros((0, 0), dtype=int), rev
    return nullspace(network.matrix(reservoirs=True)[:, rev]), rev


def _electrons_moved(network: Network, rev: list[int], omega) -> float:
    """Electrons moved one way around a cycle (≥ 1): the volts-per-electron scale."""
    moved = sum(abs(float(w)) * network.reactions[r].electrons for r, w in zip(rev, omega))
    return max(moved / 2, 1.0)


def _closure_problem(network: Network, rev: list[int], omega, resid: float) -> str | None:
    """Refusal for a cycle ω (over `rev`) whose Σ ω ln K is `resid`, None when it closes.
    A non-finite residual (an infinite constant, or ∞ − ∞) is refused too."""
    labels = [network.reactions[r].label or f"R{r + 1}" for r in rev]
    tag = "/".join(labels[j] for j, w in enumerate(omega) if w)
    if not math.isfinite(resid):
        return (f"{tag}: the thermodynamic cycle cannot be checked: a constant in it is "
                "infinite or out of floating-point range")  # fmt: skip
    mismatch = resid / (network.f * _electrons_moved(network, rev, omega))
    if abs(mismatch) <= CYCLE_TOL_V:
        return None
    return (f"{tag}: the thermodynamic cycle does not close (its E⁰, pKa and K values "
            f"disagree by {abs(mismatch) * 1e3:.2f} mV per electron); leave one constant "
            "empty to derive it")  # fmt: skip


def wegscheider(network: Network, values: Mapping[str, float | None]) -> CycleReport:
    """Check every thermodynamic cycle and derive the empty constants it fixes.

    The unknowns are the unique empty keys, not the reactions: reactions sharing an empty
    key share one unknown. The cycle rows are reduced over the
    rationals, unknown columns first; a row left with given constants only must close, a
    row with one unknown fixes it. The completed values are then checked against every
    cycle. Empty constants of reactions in no cycle are underivable.
    """
    basis, rev = cycles(network)
    report = CycleReport(basis)
    occ = {j: _occurrences(network, r) for j, r in enumerate(rev)}
    keys_of = {j: network.reactions[r].keys for j, r in enumerate(rev)}
    # Every empty occurrence (j, parameter, tag, u, m) and, per reaction, the given part b.
    empty, offset = [], []
    for j, r in enumerate(rev):
        rx = network.reactions[r]
        b = rx.protons * LN10 * network.pH_ref if rx.constant == "E0" else 0.0
        for par, tag, u, m in occ[j]:
            v = values.get(keys_of[j][par])
            if v is None:
                empty.append((j, keys_of[j][par], tag, u, m))
            else:
                b += _given(tag, u, m, float(v))
        offset.append(b)
    keys = list(dict.fromkeys(e[1] for e in empty))  # unique empty keys, in order
    unit = {k: {(e[2], e[3]) for e in empty if e[1] == k} for k in keys}
    if basis.size == 0:
        report.underivable = keys
        return report
    # Columns: one per empty key (a key used with two tags, E⁰ and K alike, is not one
    # linear unknown: one column per occurrence, never derived), then the given part b of
    # every reaction (coefficient ω_r: the row's own cycle).
    cols_u = [(k,) for k in keys if len(unit[k]) == 1]
    cols_u += [(e[1], i) for i, e in enumerate(empty) if len(unit[e[1]]) > 1]
    rows = []
    for row in basis:
        u = [sum(Fraction(int(row[e[0]]) * e[4]) for i, e in enumerate(empty)
                 if e[1] == col[0] and (len(col) == 1 or i == col[1]))
             for col in cols_u]  # fmt: skip
        rows.append(u + [Fraction(int(w)) for w in row])
    red, _ = _rref(rows)
    nu = len(cols_u)
    for row in red:
        coef_u, coef_k = row[:nu], row[nu:]
        terms = [(float(w), v) for w, v in zip(coef_k, offset) if w != 0]
        nz = [i for i, v in enumerate(coef_u) if v != 0]
        if not nz:
            if not terms or any(math.isnan(v) for _, v in terms):
                continue  # empty row, or a value still to fill in: judged once it is in
            omega = [float(w) for w in coef_k]
            msg = _closure_problem(network, rev, omega, sum(w * v for w, v in terms))
            if msg:
                report.problems.append(msg)
            continue
        if len(nz) == 1 and len(cols_u[nz[0]]) == 1:  # a determined unknown z = −Σ w·v / a
            key = cols_u[nz[0]][0]
            z = -sum(w * v for w, v in terms) / float(coef_u[nz[0]]) if terms else 0.0
            ((tag, u),) = unit[key]
            report.derived[key] = _from_z(tag, u, z)
    report.underivable = [k for k in keys if k not in report.derived]
    for key, v in report.derived.items():
        ((tag, _),) = unit[key]
        if math.isinf(v) or (tag == "ln" and v == 0):  # e^z out of range
            report.problems.append(f"{key}: the value the cycles fix is out of floating-point "
                                   "range")  # fmt: skip
    # Every cycle against the completed values (one check whatever derived them).
    full = {**values, **report.derived}
    done = [ln_K(network, r, full) for r in rev]
    tags = {p.partition(":")[0] for p in report.problems}
    for omega in basis:
        terms = [(int(w), done[j]) for j, w in enumerate(omega) if w]
        if any(v is None or math.isnan(v) for _, v in terms):
            continue
        msg = _closure_problem(network, rev, omega, sum(w * v for w, v in terms))
        if msg and msg.partition(":")[0] not in tags:
            report.problems.append(msg)
            tags.add(msg.partition(":")[0])
    _lock(rev, basis, values, occ, keys_of, keys, report)
    return report


def _lock(rev, basis, values, occ, keys_of, keys, report) -> None:
    """Given keys that cannot move alone without opening a cycle: their column (∂ of each
    cycle's Σ ω ln K with respect to the key, every occurrence summed, so a k_f shared by
    parallel steps cancels) lies outside the span of the empty keys' columns."""

    def column(key):
        """Σ_r ω_r ∂lnK_r/∂y_key."""
        col = np.zeros(basis.shape[0])
        for j in range(len(rev)):
            for par, _, u, m in occ[j]:
                if keys_of[j][par] == key:
                    col += basis[:, j] * (m * u)
        return col

    span = np.column_stack([column(k) for k in keys] or [np.zeros(basis.shape[0])])
    rank_u = np.linalg.matrix_rank(span) if keys else 0
    given = {keys_of[j][par] for j in occ for par, *_ in occ[j]} - set(keys)
    for key in sorted(given):
        col = column(key)
        if col.any() and np.linalg.matrix_rank(np.column_stack([span, col])) > rank_u:
            report.locked.add(key)


# ---------------------------------------------------------------------- compile
@dataclass
class Compiled:
    """What the core receives; concentrations in mol/m³ (= mM)."""

    network: Network
    names: list[str]
    N: np.ndarray  # (n_s, n_r) float
    volume: np.ndarray  # (n_r,) bool
    kf: np.ndarray  # (n_vol,) SI, at the network's pH (gate and H⁺ applied)
    kb: np.ndarray  # (n_vol,) SI; 0 for an irreversible reaction
    # (n_vol,) ln K at the pH in SI concentrations; inf without an equilibrium (irreversible
    # or a frozen direction), NaN while a constant is still to fill in
    lnK: np.ndarray
    lhs: list[tuple[tuple[int, int], ...]]  # per volume reaction: (species, ν)
    rhs: list[tuple[tuple[int, int], ...]]
    report: CycleReport
    jac_rows: np.ndarray  # local pattern of ∂(dc_i/dt)/∂c_s, fixed
    jac_cols: np.ndarray
    K_lin: np.ndarray | None  # (n_s, n_s) s⁻¹ when every volume reaction is first order
    _warnings: list[str] | None = None
    # the values compiled with (derived constants included), for the warnings only
    values: Mapping[str, float | None] | None = None

    @property
    def warnings(self) -> list[str]:
        """Compiler warnings (module docstring), computed on first use: the mass-balance
        check is a linear programme, kept off the core's per-run path."""
        if self._warnings is None:
            self._warnings = _warnings(self.network, self)
        return self._warnings

    @property
    def N_vol(self) -> np.ndarray:
        """Columns of the volume reactions."""
        return self.N[:, self.volume]

    @property
    def N_bnd(self) -> np.ndarray:
        """Columns of the boundary reactions."""
        return self.N[:, ~self.volume]

    @property
    def conservation(self) -> np.ndarray:
        """Integer basis of the conservation laws, rows L with L·N = 0."""
        return nullspace(self.N.T.astype(int))

    def rates(self, c: np.ndarray) -> np.ndarray:
        """Net rate of each volume reaction (..., n_vol), mol m⁻³ s⁻¹."""
        out = np.zeros(c.shape[:-1] + (len(self.kf),))
        for r, (kf, kb) in enumerate(zip(self.kf, self.kb)):
            rate = kf * _power(c, self.lhs[r])
            if kb:
                rate = rate - kb * _power(c, self.rhs[r])
            out[..., r] = rate
        return out

    def volume_source(self, c: np.ndarray) -> np.ndarray:
        """dc/dt from the volume reactions, c of shape (..., n_s), mol m⁻³ s⁻¹.

        Each net rate once, then its stoichiometry, reaction by reaction: for first-order
        chemistry the same floating-point operations as a hand-written first-order closure.
        """
        dc = np.zeros_like(c)
        cols = np.flatnonzero(self.volume)
        for r, (kf, kb) in enumerate(zip(self.kf, self.kb)):
            rate = kf * _power(c, self.lhs[r])
            if kb:
                rate = rate - kb * _power(c, self.rhs[r])
            for i in np.flatnonzero(self.N[:, cols[r]]):
                nu = self.N[i, cols[r]]
                if nu == -1:
                    dc[..., i] -= rate
                elif nu == 1:
                    dc[..., i] += rate
                else:
                    dc[..., i] += nu * rate
        return dc

    def volume_jac_values(self, c: np.ndarray) -> np.ndarray:
        """Values (..., n_pairs) on (jac_rows, jac_cols): ∂(dc_i/dt)/∂c_s, closed form."""
        out = np.zeros(c.shape[:-1] + (len(self.jac_rows),))
        slot = {(int(i), int(s)): p for p, (i, s) in enumerate(zip(self.jac_rows, self.jac_cols))}
        cols = np.flatnonzero(self.volume)
        for r, (kf, kb) in enumerate(zip(self.kf, self.kb)):
            sides = [(kf, self.lhs[r])] + ([(-kb, self.rhs[r])] if kb else [])
            for k, side in sides:
                for s, nu_s in side:
                    d = k * nu_s * _power(c, side, skip=s) * c[..., s] ** (nu_s - 1)
                    for i in np.flatnonzero(self.N[:, cols[r]]):
                        out[..., slot[(int(i), s)]] += self.N[i, cols[r]] * d
        return out

    def lengths(self, D_min_m2_s: float, c_max: float) -> list[float]:
        """√(D_min/k_eff) per volume reaction (m), k_eff = k·c_max^(order−1)
        (solution.mesh_lengths' rule for any order)."""
        out = []
        for r, (kf, kb) in enumerate(zip(self.kf, self.kb)):
            order = sum(nu for _, nu in self.lhs[r])
            rate = kf * c_max ** (order - 1) if order > 1 else kf
            rate = max(rate, kb)
            if rate > 0:
                out.append((D_min_m2_s / rate) ** 0.5)
        return out

    def boundary_groups(self) -> list[tuple[str, list[int]]]:
        """Boundary reactions by block: ('transfer', reactions between dissolved species,
        a size-0 TransferBlock) and one group per connected set of ads/film species."""
        phase = {s.name: s.phase for s in self.network.species}
        transfer, other = [], []
        for r in np.flatnonzero(~self.volume):
            rx = self.network.reactions[r]
            names = [n for n, _ in rx.lhs + rx.rhs]
            (transfer if all(phase[n] == "sol" for n in names) else other).append(int(r))
        groups: list[tuple[str, list[int]]] = [("transfer", transfer)] if transfer else []
        seen: list[tuple[set[str], list[int]]] = []
        for r in other:
            rx = self.network.reactions[r]
            mine = {n for n, _ in rx.lhs + rx.rhs if phase[n] != "sol"}
            hit = [g for g in seen if g[0] & mine]
            merged = (set(mine), [r])
            for g in hit:
                merged[0].update(g[0])
                merged[1].extend(g[1])
                seen.remove(g)
            seen.append(merged)
        for names, rs in seen:
            kind = "film" if any(phase[n] == "film" for n in names) else "layer"
            groups.append((kind, sorted(rs)))
        return groups

    def equilibrium_bulk(self, c0: np.ndarray) -> np.ndarray:
        """Bulk with every reversible volume reaction at equilibrium, totals kept."""
        return equilibrium_bulk(self, np.asarray(c0, float))


def _power(c: np.ndarray, side, skip: int | None = None):
    """Π c_s^ν over one side of a reaction (one factor without its power for `skip`)."""
    out = None
    for s, nu in side:
        if s == skip:
            continue
        term = c[..., s] if nu == 1 else c[..., s] ** nu
        out = term if out is None else out * term
    return 1.0 if out is None else out


def _rate_constants(network: Network, rx: Reaction, values: Mapping) -> tuple[float, float]:
    """(k_f, k_b) in SI at the network's pH: units, H⁺ reservoir and pH gate applied."""
    keys = rx.keys

    def val(par, default=None):
        """A law parameter's value, `default` when absent or empty."""
        v = values.get(keys[par]) if par in keys else default
        return default if v is None else float(v)

    kf = val("kf", math.nan)
    order_f = sum(nu for _, nu in rx.lhs) + rx.protons
    order_b = sum(nu for _, nu in rx.rhs)
    if "pKa" in keys:  # base + H⁺ ⇌ acid: k_b = k·Ka (mechanism.at_pH)
        kb = kf * 10.0 ** (-val("pKa", math.nan))
    elif "K" in keys:
        kb = kf / val("K", math.nan)
    elif "kb" in keys:  # empty: still to fill in, never a silently frozen reverse step
        kb = val("kb", math.nan)
    else:
        kb = 0.0
    if rx.protons:
        if network.pH is None:
            raise ValueError(f"{rx.label or 'a reaction'} takes up H⁺: set a pH")
        kf = kf * 10.0 ** (-network.pH * rx.protons)  # [H⁺] = 10^-pH M, buffered
    # M^(1−order) s⁻¹ → (mol/m³)^(1−order) s⁻¹; H⁺ was taken in M above
    order_f -= rx.protons
    if order_f > 1:
        kf = kf / M_TO_MOL_M3 ** (order_f - 1)
    if order_b > 1:
        kb = kb / M_TO_MOL_M3 ** (order_b - 1)
    if rx.gate is not None:  # only one acid/base form reacts (mechanism.at_pH)
        if network.pH is None:
            raise ValueError(f"{rx.label or 'a reaction'} is pH-gated: set a pH")
        f_base = 1.0 / (1.0 + 10.0 ** (val("gate_pKa", math.nan) - network.pH))
        f = f_base if rx.gate == "base" else 1.0 - f_base
        kf, kb = kf * f, kb * f
    return kf, kb


def _ln_K_at_pH(network: Network, r: int, values: Mapping, kf: float, kb: float) -> float:
    """ln K of a volume reaction at the network's pH, concentrations in mol/m³; from its
    constant (so a protonation frozen at k = 0 keeps K = 10^(pKa − pH)), else k_f/k_b."""
    rx = network.reactions[r]
    if not rx.reversible:
        return math.inf  # no equilibrium: left out of the bulk
    if rx.constant in ("pKa", "K"):
        lnk = ln_K(network, r, values)
        if lnk is None or math.isnan(lnk):
            return math.nan  # still to fill in: the bulk it splits is unknown
        if rx.protons:
            lnk -= rx.protons * LN10 * network.pH
        # K in M^Δ → (mol/m³)^Δ, Δ = Σν(rhs) − Σν(lhs) without H⁺
        delta = sum(nu for _, nu in rx.rhs) - sum(nu for _, nu in rx.lhs)
        return lnk + delta * math.log(M_TO_MOL_M3)
    if math.isnan(kf) or math.isnan(kb):
        return math.nan
    if kf > 0 and kb > 0:
        return math.log(kf) - math.log(kb)
    return math.inf  # one direction frozen: no equilibrium constant


def compile_network(
    network: Network, values: Mapping[str, float | None], check_cycles: bool = True
) -> Compiled:
    """Compile once (module docstring). Raises ValueError for an open cycle, an empty
    constant no cycle fixes, or a protonation loop with no equilibrium; `check_cycles`
    False skips those refusals (a pH-resolved MechanismSpec, whose cycles were judged
    before resolution: 'reversible' steps carry their H⁺ implicitly at the run's pH)."""
    names = network.names
    if len(set(names)) != len(names):
        raise ValueError("species names must be unique")
    for s in network.species:
        if s.phase not in PHASES:
            raise ValueError(f"species {s.name}: phase must be one of {', '.join(PHASES)}")
    if network.phases:
        # a layer or film runs as a boundary block built from its model (layers.py,
        # films.py, mixed.py): its isotherm and transport have no place in this compile
        raise ValueError("a network with a surface phase runs as its surface or mixed model, "
                         "not through compile_network")  # fmt: skip
    for rx in network.reactions:
        if rx.law not in LAWS:
            raise ValueError(f"{rx.label}: law must be one of {', '.join(LAWS)}")
    if check_cycles or any(v is None for v in values.values()):
        report = wegscheider(network, values)
    else:  # a resolved spec: nothing to derive and nothing to refuse
        report = CycleReport(np.zeros((0, 0), dtype=int))
    problems = list(report.problems)
    if report.underivable:
        problems.append(
            "these empty constants are not fixed by any thermodynamic cycle (or the cycles "
            f"leave them coupled): {', '.join(report.underivable)}; give them"
        )
    if problems and check_cycles:
        raise ValueError("; ".join(problems))
    full = dict(values)
    full.update(report.derived)
    index = {n: i for i, n in enumerate(names)}
    N = network.matrix().astype(float)
    volume = np.array([network.is_volume(r) for r in range(len(network.reactions))], bool)
    kfs, kbs, lnks, lhs, rhs = [], [], [], [], []
    for r in np.flatnonzero(volume):
        rx = network.reactions[r]
        kf, kb = _rate_constants(network, rx, full)
        kfs.append(kf)
        kbs.append(kb if rx.reversible else 0.0)
        lnks.append(_ln_K_at_pH(network, int(r), full, kf, kb))
        lhs.append(tuple((index[n], nu) for n, nu in rx.lhs))
        rhs.append(tuple((index[n], nu) for n, nu in rx.rhs))
    pairs: list[tuple[int, int]] = []
    for r, col in enumerate(np.flatnonzero(volume)):
        deps = [s for s, _ in lhs[r]] + ([s for s, _ in rhs[r]] if kbs[r] else [])
        for i in np.flatnonzero(N[:, col]):
            for s in deps:
                if (int(i), s) not in pairs:
                    pairs.append((int(i), s))
    first_order = all(
        sum(nu for _, nu in lhs[r]) == 1 and (not kbs[r] or sum(nu for _, nu in rhs[r]) == 1)
        for r in range(len(kfs))
    )
    K_lin = None
    if first_order:
        # Filled reaction by reaction, in the order of the volume columns: the order of the
        # additions fixes each entry's rounding.
        K_lin = np.zeros((len(names), len(names)))
        for r, col in enumerate(np.flatnonzero(volume)):
            a = lhs[r][0][0]
            K_lin[a, a] -= kfs[r]
            for p, _ in rhs[r]:
                K_lin[p, a] += kfs[r]
            if kbs[r]:
                b = rhs[r][0][0]
                K_lin[b, b] -= kbs[r]
                K_lin[a, b] += kbs[r]
    compiled = Compiled(
        network=network,
        names=names,
        N=N,
        volume=volume,
        kf=np.array(kfs, float),
        kb=np.array(kbs, float),
        lnK=np.array(lnks, float),
        lhs=lhs,
        rhs=rhs,
        report=report,
        jac_rows=np.array([p[0] for p in pairs], int),
        jac_cols=np.array([p[1] for p in pairs], int),
        K_lin=K_lin,
        values=full,
    )
    loops = reversible_loops(network) if check_cycles else []
    if loops:
        raise ValueError("; ".join(loops))
    return compiled


@dataclass(frozen=True)
class EquilibriumRows:
    """Volume equilibria held as algebraic rows: per node a multiplier ρ_k, dc/dt gains N_f·ρ, and
    0 = g_k(c) (DAE index 2: g holds no ρ). The alternative to lumping.py's reduction for
    what it refuses.

    First-order a ⇌ b: g_k = w_b·c_b − w_a·c_a with the bounded weights
    w_a = K/(1 + K), w_b = 1/(1 + K), K = k_f/k_b = c_b/c_a at equilibrium, linear in c.
    Mass action of any order (a second-order equilibrium such as A + C ⇌ 2 B):
    g_k = c_ref·(w̃_b·Π(c/c_ref)^ν_rhs − w̃_a·Π(c/c_ref)^ν_lhs), the same bounded weights of
    the dimensionless K̃ = K·c_ref^(−Δ), Δ = Σν_rhs − Σν_lhs, so that g = 0 is exactly
    Π c^ν_rhs = K·Π c^ν_lhs and g keeps the units and scale of a concentration."""

    labels: tuple[str, ...]
    a: np.ndarray  # (n_f,) species index of the reactant (first-order rows; −1 otherwise)
    b: np.ndarray  # (n_f,) species index of the product (first-order rows; −1 otherwise)
    lnK: np.ndarray  # (n_f,) ln K at equilibrium, concentrations in mol/m³
    N: np.ndarray  # (n_s, n_f): stoichiometry (−1 at a, +1 at b for a first-order row)
    lhs: tuple = ()  # per row ((species, ν), ...)
    rhs: tuple = ()
    c_ref: float = 1.0  # mol/m³: the scale of the nonlinear rows (the largest bulk)

    @property
    def linear(self) -> bool:
        """Every row first order a ⇌ b (the linear, constant-Jacobian form)."""
        return bool(np.all(self.a >= 0))

    @property
    def pairs(self) -> list[tuple[int, int]]:
        """Species pairs each row joins (for grouping: every species of a row with its first)."""
        out = []
        for k in range(len(self.labels)):
            sp = np.flatnonzero(self.N[:, k])
            out += [(int(sp[0]), int(s)) for s in sp[1:]]
        return out

    @property
    def lnK_scaled(self) -> np.ndarray:
        """ln K̃ = ln K − Δ ln c_ref per row (0-order change for a first-order row)."""
        delta = np.array([sum(nu for _, nu in rs) - sum(nu for _, nu in ls)
                          for ls, rs in zip(self.lhs, self.rhs)], float)  # fmt: skip
        return self.lnK - delta * math.log(self.c_ref)

    @property
    def w_a(self) -> np.ndarray:
        """K/(1 + K), the logistic of ln K (no overflow at any K)."""
        return expit(self.lnK)

    @property
    def w_b(self) -> np.ndarray:
        """1/(1 + K)."""
        return expit(-self.lnK)

    def residual(self, c: np.ndarray) -> np.ndarray:
        """g (..., n_f) at c (..., n_s), mol/m³."""
        if self.linear:
            return self.w_b * c[..., self.b] - self.w_a * c[..., self.a]
        lnk = self.lnK_scaled
        u = c / self.c_ref
        out = np.empty(c.shape[:-1] + (len(self.labels),))
        for k in range(len(self.labels)):
            out[..., k] = self.c_ref * (expit(-lnk[k]) * _power(u, self.rhs[k])
                                        - expit(lnk[k]) * _power(u, self.lhs[k]))  # fmt: skip
        return out

    def _species_of(self, k: int) -> list[int]:
        """Species on either side of row k (a catalyst on both sides included: its net
        stoichiometry is 0 but g depends on it)."""
        return sorted({s for s, _ in self.lhs[k]} | {s for s, _ in self.rhs[k]})

    @property
    def jac_pattern(self) -> tuple[np.ndarray, np.ndarray]:
        """(row k, species s) pairs of ∂g_k/∂c_s, in jac_values' order."""
        ks, ss = [], []
        for k in range(len(self.labels)):
            for s in self._species_of(k):
                ks.append(k)
                ss.append(int(s))
        return np.array(ks, int), np.array(ss, int)

    def degenerate(self, c: np.ndarray) -> list[str]:
        """Labels of the rows whose constraint is degenerate at the state c (n_s,): the
        index-2 system needs (∂g/∂c)·N_f nonsingular, and both sides of a row of order ≥ 2
        vanish to second order at zero concentrations (2 B ⇌ P + Q from an empty bulk:
        ∂g/∂c = 0, a singular Newton matrix)."""
        if not len(self.labels):
            return []
        k_idx, s_idx = self.jac_pattern
        G = np.zeros((len(self.labels), len(c)))
        np.add.at(G, (k_idx, s_idx), self.jac_values(np.asarray(c, float)[None, :])[0])
        M = G @ self.N
        # each row on its own scale: a large K leaves a row's weights ~1e-13 yet the row is
        # well posed; exactly zero rows are the degenerate ones
        norms = np.max(np.abs(M), axis=1)
        flat = [lab for lab, n in zip(self.labels, norms) if not n > 0.0]
        if flat:
            return flat
        sv = np.linalg.svd(M / norms[:, None], compute_uv=False)
        return [] if sv[-1] > 1e-12 else list(self.labels)

    def jac_values(self, c: np.ndarray) -> np.ndarray:
        """∂g_k/∂c_s (..., n_pairs) on jac_pattern, closed form (mass action)."""
        lnk = self.lnK_scaled
        u = c / self.c_ref
        cols = []
        for k in range(len(self.labels)):
            sides = ((expit(-lnk[k]), self.rhs[k]), (-expit(lnk[k]), self.lhs[k]))
            for s in self._species_of(k):
                d = np.zeros(c.shape[:-1])
                for w, side in sides:
                    for sp, nu in side:
                        if sp == s:
                            # c_ref·w·ν·u_s^(ν−1)/c_ref·Π_{others} u^ν: c_ref cancels
                            d = d + w * nu * u[..., s] ** (nu - 1) * _power(u, side, skip=s)
                cols.append(d)
        return np.stack(cols, axis=-1) if cols else np.zeros(c.shape[:-1] + (0,))


def equilibrium_rows(compiled: Compiled, labels, c_ref: float = 1.0) -> EquilibriumRows:
    """The volume reactions labelled `labels` as EquilibriumRows (any mass-action
    order). Each must be reversible with k_f, k_b > 0 (a finite K), and the
    rows must be independent (a loop's constraints are dependent: Wegscheider closes it,
    and the multipliers' Jacobian is singular). `c_ref` (mol/m³) scales the nonlinear rows.
    Raises ValueError naming the reaction."""
    labels = tuple(labels)
    cols = np.flatnonzero(compiled.volume)
    by_label = {compiled.network.reactions[c].label: r for r, c in enumerate(cols)}
    a, b, lnk, lhs_all, rhs_all = [], [], [], [], []
    parent = list(range(len(compiled.names)))

    def root(i):
        """Union-find root of species i (loop check)."""
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for label in labels:
        r = by_label.get(label)
        if r is None:
            raise ValueError(f"{label}: not a volume reaction of this network")
        lhs, rhs = compiled.lhs[r], compiled.rhs[r]
        if not lhs or not rhs:
            raise ValueError(f"{label}: an equilibrium needs species on both sides")
        kf, kb = float(compiled.kf[r]), float(compiled.kb[r])
        if not (kf > 0 and kb > 0 and math.isfinite(kf) and math.isfinite(kb)):
            raise ValueError(f"{label}: an equilibrium needs k_f > 0 and k_b > 0")
        first = len(lhs) == 1 and len(rhs) == 1 and lhs[0][1] == 1 and rhs[0][1] == 1
        if first:
            ia, ib = lhs[0][0], rhs[0][0]
            if root(ia) == root(ib):
                raise ValueError(f"{label}: the fast steps form a closed loop; leave one of "
                                 "them kinetic")  # fmt: skip
            parent[root(ia)] = root(ib)
        else:
            ia = ib = -1
        a.append(ia)
        b.append(ib)
        lhs_all.append(lhs)
        rhs_all.append(rhs)
        lnk.append(math.log(kf) - math.log(kb))  # in logs, never kf/kb (as ln_K)
    N = np.zeros((len(compiled.names), len(labels)))
    for k, (lhs, rhs) in enumerate(zip(lhs_all, rhs_all)):
        for s, nu in lhs:
            N[s, k] -= nu
        for s, nu in rhs:
            N[s, k] += nu
    if labels and min(a) < 0 and np.linalg.matrix_rank(N) < len(labels):
        raise ValueError(f"{', '.join(labels)}: the fast steps are not independent (a closed "
                         "loop); leave one of them kinetic")  # fmt: skip
    return EquilibriumRows(labels, np.array(a, int), np.array(b, int), np.array(lnk, float), N,
                           tuple(lhs_all), tuple(rhs_all), float(c_ref))  # fmt: skip


def equilibrium_refusal(spec) -> str | None:
    """Why the steps a pH-resolved MechanismSpec marks fast cannot run as equilibrium rows
    (solution.simulate(equilibrium="algebraic")), or None if they can (or none is
    fast): what equilibrium_rows refuses, and a transfer between two forms of one fast
    group (its ratio fixed twice at node 0, by E and by K; the core refuses it alike).
    MechanismSpec.problems asks this on the algebraic path in lumping's place."""
    fast = [f"C{i}" for i, c in enumerate(spec.chemistry, 1) if c.fast]
    if not fast:
        return None
    try:
        compiled = compile_network(*from_mechanism(spec), check_cycles=False)
        eq = equilibrium_rows(compiled, fast)
    except ValueError as exc:
        return str(exc)
    group = list(range(len(compiled.names)))
    for a, b in eq.pairs:  # species joined by the fast steps share one label
        ga, gb = group[a], group[b]
        group = [ga if g == gb else g for g in group]
    where = {name: i for i, name in enumerate(compiled.names)}
    inside = [f"ET{j}" for j, t in enumerate(spec.transfers, 1)
              if group[where[t.ox]] == group[where[t.red]]]  # fmt: skip
    if inside:
        return (f"{', '.join(inside)}: a transfer between two forms of one fast "
                "equilibrium (equilibrium rows) is not modelled")  # fmt: skip
    nernst = [f"ET{j}" for j, t in enumerate(spec.transfers, 1) if t.k0_cm_s is None]
    if nernst and not _electron_weights_close(spec, where, eq):
        # the core reads the current through weights w with Iᵀw = −n and N_fᵀw = 0; without
        # one its Nernst rows are refused (solution.simulate). Judged here as for a
        # run at prescribed E: on the Kirchhoff root (BV stand-in) the core would run it
        return (f"{', '.join(nernst)}: the transfers' electron counts do not close over the "
                "fast steps, so a transfer at Nernst (k0 None) cannot sit beside the "
                "equilibrium rows; give it a k0")  # fmt: skip
    return None


def _electron_weights_close(spec, where: dict[str, int], eq: EquilibriumRows) -> bool:
    """Whether electron weights w with Iᵀw = −n over every transfer and N_fᵀw = 0 over the
    fast steps exist exactly (solution._equilibrium_weights' test)."""
    ns, nt = len(where), len(spec.transfers)
    incidence = np.zeros((ns, nt))
    for j, t in enumerate(spec.transfers):
        incidence[where[t.ox], j] -= 1.0
        incidence[where[t.red], j] += 1.0
    q = np.concatenate([[-float(t.n) for t in spec.transfers], np.zeros(eq.N.shape[1])])
    A = np.vstack([incidence.T, eq.N.T])
    w = np.linalg.lstsq(A, q, rcond=None)[0]
    resid = float(np.max(np.abs(A @ w - q), initial=0.0))
    return resid <= 1e-12 * max(1.0, float(np.max(np.abs(q), initial=0.0)))


def without(network: Network, labels) -> Network:
    """The network with the reactions labelled `labels` left out (their rows hold them)."""
    drop = set(labels)
    return replace(network, reactions=tuple(r for r in network.reactions if r.label not in drop))


def reversible_loops(network: Network) -> list[str]:
    """Loops of protonation steps whose forms close but whose H⁺ do not: each turn takes
    up H⁺ from the buffer, so no equilibrium bulk exists.
    A loop through a transfer or a 'reversible' step is a cycle only when its e⁻ and H⁺
    balance (then `wegscheider` judges it); otherwise it carries no constraint."""
    # Only reactions that state their H⁺: transfers and protonations. A 'reversible'
    # mass-action step may take up H⁺ implicitly (its K is typed at the run's pH), so a
    # loop through one is not judged here.
    rev = [r for r, rx in enumerate(network.reactions)
           if rx.law in ("bv", "marcus") or rx.constant == "pKa"]  # fmt: skip
    if not rev:
        return []
    out = []
    full = network.matrix(reservoirs=True)[:, rev]
    for omega in nullspace(network.matrix()[:, rev]):
        if (full[-1] @ omega) != 0 and all(  # H⁺ unbalanced, and protonations only
            network.reactions[r].constant == "pKa" for r, w in zip(rev, omega) if w
        ):
            tag = "/".join(network.reactions[r].label or f"R{r + 1}"
                           for r, w in zip(rev, omega) if w)  # fmt: skip
            out.append(f"{tag}: these reversible steps form a closed loop of forms that "
                       "takes up H⁺ at every turn (no equilibrium bulk exists)")  # fmt: skip
    return out


def _one_way(rx: Reaction, values: Mapping[str, float | None] | None) -> int | None:
    """How reaction rx enters a loop by the values it was given: 0 a finite ln K, +1 one-way
    as written (ln K = +∞), −1 one-way reversed (ln K = −∞), None not judged (a value still
    to fill in, or both directions at zero: no step at all). Without values, by structure:
    a step with no kb, K or pKa is one-way, the rest finite."""
    if rx.law in ("bv", "marcus"):
        return 0  # a numeric E⁰: ln K = n f E⁰, finite (Bieniasz 1996a eq. 24)
    keys = rx.keys

    def val(par):
        """The value of a law parameter; None when empty, absent or no values given."""
        v = values.get(keys[par]) if values is not None and par in keys else None
        return None if v is None else float(v)

    kf = val("kf")
    if not any(p in keys for p in ("kb", "K", "pKa")):
        return None if kf == 0.0 else 1  # one-way as written, whatever k_f still is
    if kf is not None and math.isnan(kf):
        return None  # k_f = 0 would turn it round: judged once it is in
    for par, zero in (("K", 0.0), ("pKa", -math.inf)):  # the value at which K = 0
        if par in keys:
            c = val(par)
            if kf == 0.0 or (c is not None and math.isnan(c)):
                return None  # k = 0 freezes both directions; NaN: to fill in
            if c == zero:
                return -1
            return 1 if c == math.inf else 0
    kb = val("kb")
    if kb is not None and math.isnan(kb):
        return None
    if kf == 0.0:
        return None if kb == 0.0 else -1  # only the reverse direction runs
    return 1 if kb == 0.0 else 0  # k_b = 0 makes it one-way (mechanism DISP notes)


def illegal_loops(network: Network, values: Mapping[str, float | None] | None = None) -> list[str]:
    """Loops whose one-way steps cannot close thermodynamically (Bieniasz 1996a §3.1,
    p. 38; a warning, never a refusal).

    The rule as printed: write a dependent reaction's ln K_d = Σ ω_i ln K_i over its cycle,
    a one-way step as written having ln K = +∞; if ln K_d is finite, a +∞ contribution
    needs a −∞ one, and if ln K_d is ±∞, it needs a contribution of the same sign. For one
    cycle ω (N·ω = 0) this holds for every choice of d exactly when the one-way members do
    not all run the same way round it (all ω_i of one sign), so a loop is illegal when some
    cycle has every one-way member with ω_i ≥ 0 (each taken in the direction it runs) and
    at least one > 0. Every cycle is searched (a linear programme per one-way step), not
    only those of one basis, so the answer does not depend on which reactions are taken as
    independent. Legal: A ⇌ B, B → C, A → C (B → C and A → C run opposite ways). Illegal:
    A₁ → A₂ → A₃ → A₁ and A₁ ⇌ A₂ → A₃ ⇌ A₁ (the paper's eqs. 27–28).

    One-way is judged on the values (`_one_way`): a step without a reverse constant, or
    with k_b = 0 (the DISP template's "k_b 0 makes it one-way"), runs as written; k_f = 0
    with k_b > 0 runs reversed; a constant still to fill in (NaN) on a step that has a
    reverse one, or both constants zero, leaves the step out (a step with no reverse
    constant stays one-way whatever its k_f). Without `values`, by structure only. The
    Wegscheider check skips a cycle with a zero constant as still to fill in (`_given`
    gives NaN), so such a loop is judged here only.

    Cycles are taken as in `cycles`, with e⁻ and H⁺ counted, so EC′ (A + e⁻ ⇌ B, B → A) is
    not a loop. A transfer (bv, marcus) is a finite member: echem-lab gives every transfer
    a numeric E⁰, so its ln K = n f E⁰ is finite (eq. 24). The paper's E⁰-vs-E_rest groups
    (pp. 38, 40–41; 1996c's fpn/fpc/fpa), in which a transfer's K counts as zero or
    infinite, have no counterpart and are not applied: a loop that the groups would make
    legal (a disproportionation B + C → A + D written one-way beside two couples whose E⁰
    are far apart) is warned here. The exchanges of a surface phase (BOUNDARY_LAWS) are not
    compiled, so they are not judged; were they, the manual's Med mixed model (a one-way
    dissolution closing a loop with a Langmuir exchange and two couples) would be illegal."""
    cand, sign, one = [], [], []
    for r, rx in enumerate(network.reactions):
        way = _one_way(rx, values) if rx.law in LAWS else None
        if way is None:
            continue
        if way:
            one.append(len(cand))
        cand.append(r)
        sign.append(-1 if way < 0 else 1)  # a reversed one-way step enters as it runs
    if not one:
        return []
    N = network.matrix(reservoirs=True)[:, cand] * np.array(sign, int)
    basis = nullspace(N)
    if not basis.size or not basis[:, one].any():  # no cycle through a one-way step
        return []
    from scipy.optimize import linprog

    n = len(cand)
    rev = [j for j in range(n) if j not in one]
    # ω = p − q with p, q ≥ 0 and q = 0 on the one-way steps; minimising Σ(p + q) gives a
    # vertex, i.e. a loop of few steps, which is the one named
    A_eq = np.hstack([N, -N[:, rev]]).astype(float)
    labels = [network.reactions[r].label or f"R{r + 1}" for r in cand]
    out, seen, unchecked = [], set(), []
    for j in one:
        bounds = [(1.0, None) if i == j else (0.0, None) for i in range(n)]
        bounds += [(0.0, None)] * len(rev)
        res = linprog(np.ones(n + len(rev)), A_eq=A_eq, b_eq=np.zeros(N.shape[0]),
                      bounds=bounds, method="highs")  # fmt: skip
        if res.status == 2:  # infeasible: no illegal loop through this step
            continue
        if res.status != 0:  # iteration limit or numerical trouble: say so, never "none"
            unchecked.append(labels[j])
            continue
        omega = res.x[:n].copy()
        omega[rev] -= res.x[n:]
        cut = 1e-6 * np.abs(omega).max()  # above HiGHS's feasibility noise (~1e-7)
        support = tuple(i for i in range(n) if abs(omega[i]) > cut)
        if support in seen:
            continue
        seen.add(support)
        loop = "/".join(labels[i] for i in support)
        steps = ", ".join(labels[i] for i in support if i in one)
        out.append(f"{loop}: illegal loop (Bieniasz 1996a §3.1): the one-way step(s) "
                   f"{steps} all run the same way round a loop whose other steps have "
                   "finite equilibrium constants, which breaks detailed balance; if a "
                   "one-way step is meant as a kinetic approximation (e.g. a step between "
                   "couples whose E⁰ are far apart), the warning can be ignored; "
                   "allowed")  # fmt: skip
    if unchecked:
        out.append(f"{', '.join(unchecked)}: the loops through these one-way steps could "
                   "not be checked (linear programme did not finish)")  # fmt: skip
    return out


def _warnings(network: Network, compiled: Compiled) -> list[str]:
    """Compiler warnings (never refusals): mass balance, duplicates, a non-stationary bulk,
    illegal loops (`illegal_loops`)."""
    out = []
    N = network.matrix()
    if N.size and not _positive_conservation(N):
        out.append("no positive conservation law: the network creates or destroys mass "
                   "(e.g. a step to an inactive product); allowed")  # fmt: skip
    out += illegal_loops(network, compiled.values)
    seen: dict = {}
    for r, rx in enumerate(network.reactions):
        sig = (tuple(sorted(rx.lhs)), tuple(sorted(rx.rhs)), rx.electrons, rx.protons)
        rev = (sig[1], sig[0], -rx.electrons, -rx.protons)
        hit = seen.get(sig, seen.get(rev) if rx.reversible else None)
        if hit is not None:
            out.append(f"{rx.label or r + 1} duplicates {hit}")
        seen[sig] = rx.label or str(r + 1)
    amount = {s.name: s.amount for s in network.species}
    for r in np.flatnonzero(compiled.volume):
        rx = network.reactions[r]
        if not rx.reversible and rx.lhs and all(amount[n] > 0 for n, _ in rx.lhs):
            out.append(f"{rx.label}: irreversible with every reactant in the bulk, so the "
                       "bulk is not stationary")  # fmt: skip
    return out


def _positive_conservation(N: np.ndarray) -> bool:
    """True when some m ≥ 1 has mᵀN = 0 (a positive conservation law; Bieniasz 1996a
    eqs. 31–32, p. 38, solved as an LP as the paper does; the check is listed in 1996c,
    p. 411).

    N is `network.matrix()`, without the e⁻ and H⁺ rows, by design: the
    electrode is an electron reservoir, as the buffer is for H⁺, so neither has a mass to
    conserve. Bieniasz's N includes the electron (1996a p. 35), so this test is more
    lenient than his: A + e⁻ ⇌ B with B ⇌ A passes here and fails eq. 31 with the e⁻ row.
    """
    from scipy.optimize import linprog

    n_s = N.shape[0]
    res = linprog(np.zeros(n_s), A_eq=N.T.astype(float), b_eq=np.zeros(N.shape[1]),
                  bounds=[(1.0, None)] * n_s, method="highs")  # fmt: skip
    return res.status == 0


# ---------------------------------------------------------------------- initial conditions
def equilibrium_bulk(compiled: Compiled, c0: np.ndarray) -> np.ndarray:
    """Every reversible volume reaction at positive equilibrium, conserved totals of c0
    kept (equilibrium rows: Bieniasz 1996a eq. 38, p. 40; totals kept and the Newton:
    echem-lab's own). Species forced to zero by a conserved group with zero
    total are set to zero and left out of the Newton in ln c."""
    unknown = [r for r in range(len(compiled.kf)) if np.isnan(compiled.lnK[r])]
    if unknown:  # a constant to fill in: the species it splits have no bulk yet
        cols = np.flatnonzero(compiled.volume)[unknown]
        out = c0.copy()
        out[np.abs(compiled.N[:, cols]).sum(axis=1) > 0] = math.nan
        rest = np.isfinite(out)
        rev = [r for r in range(len(compiled.kf)) if np.isfinite(compiled.lnK[r])]
        if not rev:
            return out
        sub = _restricted(compiled, rev, rest)
        out[rest] = equilibrium_bulk(sub, c0[rest]) if sub is not None else c0[rest]
        return out
    rev = [r for r in range(len(compiled.kf)) if np.isfinite(compiled.lnK[r])]
    if not rev:
        return c0
    cols = np.flatnonzero(compiled.volume)[rev]
    Nr = compiled.N[:, cols].astype(int)
    S = np.flatnonzero(np.abs(Nr).sum(axis=1))  # species that take part
    Nr = Nr[S]
    lnk = compiled.lnK[rev]
    if np.linalg.matrix_rank(Nr) < Nr.shape[1]:  # a loop of reversible steps must close
        loops = nullspace(Nr).astype(float)
        for omega in loops:
            if abs(omega @ lnk) > CYCLE_TOL_V * compiled.network.f * max(
                1, np.abs(omega).sum() / 2
            ):
                raise ValueError("reversible steps close a loop whose rate constants "
                                 "disagree: no equilibrium bulk exists")  # fmt: skip
        # Accepted loops close only to CYCLE_TOL_V; the Newton target is far stricter, so
        # project ln K onto the consistent set (orthogonal to every loop) first: the
        # nearest constants for which an exact equilibrium exists.
        lnk = lnk - loops.T @ np.linalg.solve(loops @ loops.T, loops @ lnk)
    cS = c0[S].copy()
    unimolecular = bool(np.all(np.abs(Nr).sum(axis=0) == 2))  # every step one form ⇌ one
    zero = np.zeros(len(S), bool)
    if np.any(cS <= 0):
        zero = _zero_groups(Nr, cS) if unimolecular else None
    if zero is not None and _at_equilibrium(Nr, lnk, cS, zero):
        return c0
    L = nullspace(Nr.T)  # conservation laws of the reversible steps alone
    if zero is None:
        zero = _forced_zeros(L.astype(float), cS)
    out = c0.copy()
    out[S[zero]] = 0.0
    keep = ~zero
    live = [j for j in range(Nr.shape[1]) if not np.any(Nr[zero, j])]
    if not live:
        return out
    A = Nr[np.ix_(keep, live)].T.astype(float)  # (n_live, n_keep): A·ln c = ln K
    Lk = _graded(nullspace(Nr[np.ix_(keep, live)].T), cS[keep])
    target = Lk @ cS[keep]
    scale = np.abs(Lk) @ np.abs(cS[keep])
    scale[scale == 0] = 1.0
    c = _newton(A, lnk[live], Lk, target, scale, cS[keep])
    out[S[keep]] = c
    return out


def equilibrium_with_electrode(
    compiled: Compiled, c0: np.ndarray, ln_k_bnd: Mapping[int, float]
) -> np.ndarray:
    """c0 with every reversible volume reaction and the boundary reactions of `ln_k_bnd`
    (network column → ln K of the electrode at rest, e.g. ln(c_R/c_O) = −n f (E − E⁰) for
    a transfer) at equilibrium, conserved totals of c0 kept (behind R_u the cell
    starts at rest at E_start). The boundary reactions enter `equilibrium_bulk` as if they
    were reversible volume steps; its loop check refuses a cycle whose constants disagree,
    as for volume steps alone."""
    bcols = np.array(sorted(ln_k_bnd), int)
    if not bcols.size:
        return equilibrium_bulk(compiled, np.asarray(c0, float))
    if np.any(compiled.volume[bcols]):
        raise ValueError("ln_k_bnd names a volume reaction")
    vol = np.flatnonzero(compiled.volume)
    aug = Compiled.__new__(Compiled)
    aug.network = compiled.network  # equilibrium_bulk reads its f = F/RT
    aug.N = np.hstack([compiled.N[:, vol], compiled.N[:, bcols]])
    aug.volume = np.ones(aug.N.shape[1], bool)
    ones = np.ones(len(bcols))
    aug.kf = np.concatenate([compiled.kf, ones])  # equilibrium_bulk reads only their count
    aug.kb = np.concatenate([compiled.kb, ones])
    aug.lnK = np.concatenate([compiled.lnK, [float(ln_k_bnd[c]) for c in bcols]])
    return equilibrium_bulk(aug, np.asarray(c0, float))


def _graded(L: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Conservation rows in reduced echelon form over the species sorted by decreasing
    amount: each row holds its pivot and smaller species only, so its scale |L_i|·|c| is
    its own total's, never a large species' (a small total stays exact)."""
    if L.size == 0:
        return L.astype(float)
    order = np.argsort(-c, kind="stable")
    red, _ = _rref([[Fraction(int(v)) for v in row[order]] for row in L])
    out = np.zeros(L.shape)
    out[:, order] = np.array([[float(v) for v in row] for row in red])
    return out


def _restricted(compiled: Compiled, rev: list[int], keep: np.ndarray) -> Compiled | None:
    """The compiled volume reactions `rev` whose species all lie in `keep`, on those
    species only (for the part of the bulk that is known)."""
    cols = np.flatnonzero(compiled.volume)[rev]
    ok = [j for j, col in enumerate(cols) if not np.any(compiled.N[~keep, col])]
    if not ok:
        return None
    pick = [rev[j] for j in ok]
    N = compiled.N[np.ix_(keep, cols[ok])]
    sub = Compiled.__new__(Compiled)
    sub.N, sub.volume = N, np.ones(len(ok), bool)
    sub.kf, sub.kb, sub.lnK = compiled.kf[pick], compiled.kb[pick], compiled.lnK[pick]
    sub.network = compiled.network  # equilibrium_bulk reads its f = F/RT
    return sub


def _at_equilibrium(Nr: np.ndarray, lnk: np.ndarray, c: np.ndarray, zero: np.ndarray) -> bool:
    """True when c is already the equilibrium: the forced zeros at zero and every step
    among the other species satisfied to IC_TOL (ln units)."""
    if np.any(c[zero] != 0) or np.any(c[~zero] <= 0):
        return False
    live = ~np.any(Nr[zero] != 0, axis=0)
    resid = Nr[np.ix_(~zero, live)].T @ np.log(c[~zero]) - lnk[live]
    return bool(np.all(np.abs(resid) <= IC_TOL * np.maximum(1, np.abs(lnk[live]))))


def _zero_groups(Nr: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Forced zeros when every step is one form ⇌ one form: the conserved groups are the
    connected forms, and a group with zero total is all zero."""
    parent = list(range(len(c)))

    def root(i):
        """Representative of i's group (union–find)."""
        while parent[i] != i:
            i = parent[i]
        return i

    for col in Nr.T:
        a, b = np.flatnonzero(col)
        parent[root(a)] = root(b)
    roots = np.array([root(i) for i in range(len(c))])
    totals = {r: c[roots == r].sum() for r in set(roots)}
    return np.array([totals[r] <= 0 for r in roots])


def _forced_zeros(L: np.ndarray, c: np.ndarray) -> np.ndarray:
    """Species that every non-negative c' with L·c' = L·c holds at zero (an LP each).

    c itself is feasible, so only its zero entries can be forced. A zero species s can
    become positive iff some direction d with L·d = 0 has d_s = 1 and d ≥ 0 wherever c is
    zero: a feasibility LP on the integer conservation matrix, free of the totals'
    magnitudes (a global cutoff zeroes small nonzero totals).
    """
    from scipy.optimize import linprog

    n = L.shape[1]
    out = np.zeros(n, bool)
    pos = c > 0
    for s in np.flatnonzero(~pos):
        # feasibility of d_s = 1 (scale-free: no bound on the other components)
        bounds = [(None, None) if p else (0.0, None) for p in pos]
        bounds[s] = (1.0, 1.0)
        res = linprog(np.zeros(n), A_eq=L, b_eq=np.zeros(L.shape[0]), bounds=bounds,
                      method="highs")  # fmt: skip
        out[s] = res.status != 0
    return out


def _newton(A, lnk, L, target, scale, c0) -> np.ndarray:
    """Solve A·u = ln K, L·exp(u) = target in u = ln c (Gauss–Newton, damped)."""
    total = max(float(np.abs(c0).sum()), 1e-300)
    u = np.log(np.where(c0 > 0, c0, 1e-3 * total))

    def resid(u):
        """Equilibrium (ln units) and scaled conservation residuals."""
        return np.concatenate([A @ u - lnk, (L @ np.exp(u) - target) / scale])

    r = resid(u)
    for _ in range(IC_MAX_ITER):
        if np.max(np.abs(r), initial=0.0) <= IC_TOL * max(1.0, np.abs(lnk).max(initial=0.0)):
            break
        J = np.vstack([A, L * np.exp(u)[None, :] / scale[:, None]])
        step = np.linalg.lstsq(J, -r, rcond=None)[0]
        step = np.clip(step, -20.0, 20.0)  # ln units: at most e^20 per iteration
        lam, norm = 1.0, np.linalg.norm(r)
        while lam > 1e-6:
            trial = resid(u + lam * step)
            if np.linalg.norm(trial) < norm or lam <= 1e-6:
                break
            lam /= 2
        u = u + lam * step
        r = resid(u)
    else:
        raise ValueError("the equilibrated bulk did not converge")
    return np.exp(u)


# ---------------------------------------------------------------------- adapters
def from_mechanism(spec) -> tuple[Network, dict[str, float | None]]:
    """The network and values of a MechanismSpec (pH-resolved or not).

    Values: as typed; an empty protonation pKa and a draft's None are None (empty,
    derived by a cycle if one fixes it); NaN stays NaN (to be filled in). A step whose
    structure is not valid (unknown kind or species) is left out: problems() reports it.
    """
    known = {s.name for s in spec.species}
    species = [Species(s.name, "sol", s.D_cm2_s, s.c_mM) for s in spec.species]
    reactions: list[Reaction] = []
    values: dict[str, float | None] = {}
    for i, t in enumerate(spec.transfers, 1):
        if t.ox not in known or t.red not in known or t.ox == t.red:
            continue
        key = f"ET{i}"
        params = [("E0", f"{key}.E0")]
        values[f"{key}.E0"] = t.E0
        if t.k0_cm_s is not None:
            params.append(("k0", f"{key}.k0"))
            values[f"{key}.k0"] = t.k0_cm_s
            if t.lambda_eV is not None:
                params.append(("lambda", f"{key}.lambda_eV"))
                values[f"{key}.lambda_eV"] = t.lambda_eV
            else:
                params.append(("alpha", f"{key}.alpha"))
                values[f"{key}.alpha"] = t.alpha
        law = "marcus" if t.lambda_eV is not None else "bv"
        reactions.append(Reaction(((t.ox, 1),), ((t.red, 1),), int(t.n), int(t.protons), law,
                                  tuple(params), key))  # fmt: skip
    for i, c in enumerate(spec.chemistry, 1):
        rx = _chemical_reaction(i, c, known)
        if rx is None:
            continue
        reactions.append(rx)
        values[f"C{i}.k"] = c.k
        if "kb" in rx.keys:
            values[f"C{i}.kb"] = math.nan if c.kb is None else c.kb
        if "pKa" in rx.keys or rx.gate is not None:
            values[f"C{i}.pKa"] = c.pKa
    net = Network(tuple(species), tuple(reactions), spec.pH, spec.pH_ref,
                  T_K=getattr(spec, "T_K", T_25C_K))  # fmt: skip
    return net, values


def _side(names) -> tuple[tuple[str, int], ...]:
    """Stoichiometry of a list of names (a repeated name counts twice)."""
    out: dict[str, int] = {}
    for n in names:
        out[n] = out.get(n, 0) + 1
    return tuple(out.items())


def _chemical_reaction(i: int, c, known: set[str]) -> Reaction | None:
    """One ChemicalStep as a Reaction (mechanism.CHEMICAL_KINDS), None if malformed."""
    if not all(n in known for n in (*c.reactants, *c.products)):
        return None
    key = f"C{i}"
    kind = c.kind
    if kind in ("first_order", "reversible", "protonation") and (
        len(c.reactants) != 1 or len(c.products) > 1
    ):
        return None
    if kind in ("reversible", "protonation") and len(c.products) != 1:
        return None
    if kind == "second_order" and len(c.reactants) != 2:
        return None
    if kind == "dimerization" and len(c.reactants) != 1:
        return None
    if kind == "disproportionation" and (len(c.reactants) != 1 or len(c.products) != 2):
        return None
    if kind not in ("first_order", "reversible", "protonation", "second_order",
                    "dimerization", "disproportionation"):  # fmt: skip
        return None
    lhs = _side(c.reactants * (2 if kind in ("dimerization", "disproportionation") else 1))
    rhs = _side(c.products)
    params = [("kf", f"{key}.k")]
    protons = 0
    gate = None
    if kind == "reversible" or (kind in SECOND_ORDER and c.kb is not None and c.products):
        # a second-order step with a k_b is reversible (comproportionation A + C ⇌
        # 2 B, 2 A ⇌ A2, ...), k_b in M^(1−order of its products) s⁻¹
        params.append(("kb", f"{key}.kb"))
    elif kind == "protonation":
        if c.products == c.reactants:
            return None
        params.append(("pKa", f"{key}.pKa"))
        protons = 1
    if c.pKa is not None and kind != "protonation":
        gate = c.active_form if c.active_form in ("base", "acid") else "base"
        params.append(("gate_pKa", f"{key}.pKa"))
    return Reaction(lhs, rhs, 0, protons, "mass_action", tuple(params), key, gate)


__all__ = [
    "Compiled",
    "CycleReport",
    "EquilibriumRows",
    "Network",
    "Reaction",
    "Species",
    "compile_network",
    "cycles",
    "equilibrium_bulk",
    "equilibrium_refusal",
    "equilibrium_rows",
    "from_mechanism",
    "nullspace",
    "reversible_loops",
    "wegscheider",
    "without",
]
