"""
lumping.py — fast first-order equilibria lumped into one species.

A reversible (or protonation) step marked `fast` is taken at equilibrium everywhere: the
forms it joins become one lumped species with c_T = Σ c_i, each form a fixed share f_i of
it (f_B/f_A = K = k_f/k_b). Exact in the limit k → ∞ at fixed K, also with unequal D:
the split does not vary in space, so the lumped species diffuses with
D_eff = Σ f_i·D_i. Done as a preprocessing of a pH-resolved MechanismSpec, the reduced
spec runs on either engine with no reaction layer √(D/k) to resolve.

What the reduction does to each piece (f_X: share of form X in its group, 1 if unlumped):
- an electron transfer X + n e⁻ ⇌ Y between groups runs on c_X = f_X·c_GX and
  c_Y = f_Y·c_GY, i.e. k_f·f_X and k_b·f_Y: a Butler–Volmer couple between the groups
  with E0' = E0 + (RT/nF)·ln(f_X/f_Y) and k0' = k0·f_X^(1-α)·f_Y^α (exact, any E);
- parallel transfers between the same two groups (the two couples of a square scheme)
  must share that E0' (their free-energy cycle closes, as Laviron 1980 eq. 30 requires),
  and are merged into one: reversible if any is, else one Butler–Volmer with the summed
  k0' (exact when they share n and α; anything else is refused);
- a slow step acting on a lumped form runs on its share: k·f for a first-order reactant,
  k·f_A·f_B for a second-order one; a slow step whose reactant and product fall in the
  same group is refused (it would fight the equilibrium).
Marcus kinetics is refused on a lumped form: its rate is not a function of E - E0' alone.

Whether a step may be lumped is not decided by k alone (Rudolph, J. Electroanal. Chem.
314 (1991) 13–22, Table 2): a CE case held at K·√((k_f + k_b)/a) = 0.1 stays kinetic,
at ~18 % of the reversible peak, up to (k_f + k_b)/a = 2.5e9. `lumping_numbers` gives,
for each fast step, Λ = K_s·√((k_f + k_b)·τ) with K_s the equilibrium ratio of the side of
the step that holds an electroactive form to the other side (the Nicholson–Shain CE
parameter K√(l/a) for a pair; the minimum of both sides when both hold one; in a chain
k_f + k_b is capped by the group's slowest relaxation rate), and τ the
time scale of the experiment (RT/nFv for a sweep, the duration for a step). Λ < LUMP_MIN
is outside the screened regime: `screen` warns (engine.run records it), `check` refuses.

The alternative: solution.simulate(..., equilibrium="algebraic") holds the same
fast steps as algebraic rows, a multiplier per node (network.EquilibriumRows), each form
keeping its own state; it runs what is refused here (Marcus on a form, unequal α, a slow
step inside a group) and agrees with this reduction to ≤ 1e-6 of i_p where both run on
one mesh (equal D; with unequal D the meshes differ and the gap falls with them).
This module's path is unchanged and stays the default.

Inputs:  a validated MechanismSpec resolved at its pH (engine.as_spec), a Waveform.
Outputs: Lumped (the reduced spec and its groups); profile expansion back to the forms.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .mechanism import (
    CYCLE_TOL_V,
    ChemicalStep,
    ElectronTransfer,
    MechanismSpec,
    SpeciesSpec,
)

# Smallest Λ accepted for a lumped step. In the Nicholson–Shain CE case the peak of the
# kinetic model falls short of the lumped (diffusion-controlled) one by about 0.47/Λ
# (Nicholson & Shain 1964, eq. 73, p. 715, i/i_d = 1/(1.02 + 0.471/Λ)); 50 keeps that below
# ~1 % (measured against both engines in tests/test_lumping.py).
LUMP_MIN = 50.0


class LumpingError(ValueError):
    """A fast step that cannot be lumped at the time scale of this experiment."""


@dataclass(frozen=True)
class Group:
    """Forms joined by fast steps, lumped as one species; log_f[i] = ln(share of member i)."""

    name: str
    members: tuple[str, ...]
    log_f: tuple[float, ...]

    @property
    def fractions(self) -> dict[str, float]:
        """Share of each form in the lumped species (sums to 1)."""
        return {m: math.exp(lf) for m, lf in zip(self.members, self.log_f)}


@dataclass(frozen=True)
class Lumped:
    """A reduced MechanismSpec and the groups it lumped (empty: nothing was fast)."""

    spec: MechanismSpec
    groups: tuple[Group, ...] = ()

    def expand(self, profiles: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
        """Profiles of the forms (c_i = f_i·c_T) in place of each lumped species."""
        if not self.groups:
            return profiles
        out = {}
        by_name = {g.name: g for g in self.groups}
        for name, c in profiles.items():
            g = by_name.get(name)
            if g is None:
                out[name] = c
                continue
            for member, f in g.fractions.items():
                out[member] = f * np.asarray(c)
        return out

    def describe(self) -> list[str]:
        """One line per lumped group, for model cards and manifests."""
        return [
            f"{g.name}: fast equilibrium lumped, shares "
            + ", ".join(f"{m} {f:.4g}" for m, f in g.fractions.items())
            for g in self.groups
        ]


# What a lumped run takes for granted, for the model card of fits and manifests.
ASSUMPTIONS = [
    "steps marked fast are at equilibrium everywhere (k → ∞ at fixed K): their forms "
    "diffuse as one species with D_eff = Σ f_i D_i, split by K; the bulk total is the sum "
    "of the forms given, redistributed at equilibrium",
    f"screened by Λ = K_s·√(λ·τ) ≥ {LUMP_MIN:g} (Rudolph 1991 Table 2: K, not k alone, "
    "decides; λ the slowest relaxation rate of the group): a run below it is not refused "
    "but warned, and its record says so (lumping_screen)",
]
# The same for a run with the fast steps as algebraic rows (Numerics.equilibrium "algebraic";
# solution.simulate(equilibrium="algebraic"))
ROWS_ASSUMPTIONS = [
    "steps marked fast are at equilibrium everywhere (k → ∞ at fixed K), held as algebraic "
    "rows c_b = K·c_a at every node by a multiplier each (native core): every form keeps "
    "its own state and D; the bulk starts at equilibrium, totals kept",
    ASSUMPTIONS[1],
]


# ---------------------------------------------------------------------- groups
def _fast_steps(spec: MechanismSpec) -> list[tuple[int, ChemicalStep]]:
    """(1-based index, step) of every step marked fast."""
    return [(i, c) for i, c in enumerate(spec.chemistry, 1) if c.fast]


def _log_K(i: int, c: ChemicalStep) -> float:
    """ln K = ln(k_f/k_b) of a fast step resolved at pH (a 'reversible' step)."""
    if c.kind != "reversible":
        raise ValueError(f"C{i}: a fast step must be resolved at pH before lumping")
    kf, kb = c.k, c.kb
    if not (
        kf is not None
        and kb is not None
        and math.isfinite(kf)
        and math.isfinite(kb)
        and kf > 0
        and kb > 0
    ):
        raise ValueError(f"C{i}: a fast step needs finite k_f > 0 and k_b > 0 (K = k_f/k_b)")
    return math.log(kf) - math.log(kb)


def groups(spec: MechanismSpec) -> list[Group]:
    """Groups of forms joined by fast steps, with their equilibrium shares."""
    fast = _fast_steps(spec)
    if not fast:
        return []
    order = [s.name for s in spec.species]
    edges = [(c.reactants[0], c.products[0], _log_K(i, c), i) for i, c in fast]
    parent = {n: n for n in order}

    def root(x: str) -> str:
        while parent[x] != x:
            x = parent[x]
        return x

    for a, b, _, i in edges:
        ra, rb = root(a), root(b)
        if ra == rb:
            # Two paths between the same forms would give two ratios (or one twice).
            raise ValueError(f"C{i}: fast steps form a closed loop; un-mark one of them")
        parent[ra] = rb
    out = []
    taken = set(order)
    for r in dict.fromkeys(root(n) for n in order):
        members = tuple(n for n in order if root(n) == r)
        if len(members) < 2:
            continue
        log_rel = {members[0]: 0.0}  # ln of each form relative to the first (a tree walk)
        frontier = [members[0]]
        while frontier:
            cur = frontier.pop()
            for a, b, lk, _ in edges:
                if a == cur and b not in log_rel:
                    log_rel[b] = log_rel[a] + lk  # [b]/[a] = K
                    frontier.append(b)
                elif b == cur and a not in log_rel:
                    log_rel[a] = log_rel[b] - lk
                    frontier.append(a)
        top = max(log_rel.values())  # log-sum-exp: K can span tens of decades
        norm = top + math.log(sum(math.exp(v - top) for v in log_rel.values()))
        name = "|".join(members)
        while name in taken:  # never collide with a species of the mechanism
            name += "'"
        taken.add(name)
        out.append(Group(name, members, tuple(log_rel[m] - norm for m in members)))
    return out


# Trial moves for merged_locked_keys: 1 mV, 0.01 in α (inside its (0, 1)), 0.01 pKa unit.
_TRIAL = {"E0": 1e-3, "alpha": 0.01, "pKa": 0.01}


def merged_locked_keys(spec: MechanismSpec) -> set[str]:
    """Fit keys a lumping makes unmovable one at a time.

    Parallel transfers between the same two lumped groups merge only with equal E0' and α,
    so moving one E0, α or pKa alone can open the cycle or the merge, and the fit aborts
    on its first step. Each candidate key (α of merged
    transfers, every E0, every given pKa) is moved alone by a small trial and locked if
    the mechanism then fails to validate; a key compensated by a derived pKa stays free.
    With values still to fill in, the merged couples' E0 and α are locked by structure.
    """
    fast = [c for c in spec.chemistry if c.fast and len(c.reactants) == 1 and c.products]
    if not fast:
        return set()
    parent = {s.name: s.name for s in spec.species}

    def root(x: str) -> str:
        while parent.get(x, x) != x:
            x = parent[x]
        return x

    for c in fast:
        ra, rb = root(c.reactants[0]), root(c.products[0])
        if ra != rb:
            parent[ra] = rb
    lumped = {root(c.reactants[0]) for c in fast}  # roots of multi-member groups
    pairs: dict[tuple[str, str], list[int]] = {}
    for j, t in enumerate(spec.transfers, 1):
        pairs.setdefault((root(t.ox), root(t.red)), []).append(j)
    merged: set[str] = set()
    for (o, r), js in pairs.items():
        if len(js) < 2 or not {o, r} & lumped:  # untouched duplicates are not merged
            continue
        merged |= {f"ET{j}.{a}" for j in js for a in ("E0", "alpha")}
    if not merged:
        return set()
    # Any E0 or pKa can reach a merge indirectly (an E0 outside it moves a derived pKa that
    # sets a merged share), so every one is tried.
    candidates = merged | {f"ET{j}.E0" for j in range(1, len(spec.transfers) + 1)}
    candidates |= {f"C{i}.pKa" for i, c in enumerate(spec.chemistry, 1) if c.pKa is not None}
    try:
        spec.validate()
    except ValueError:  # values to fill in, or already open: lock by structure
        return merged
    locked = set()
    for key in candidates:
        value = spec.get(key)
        step = _TRIAL[key.partition(".")[2]]
        moved = value - step if key.endswith("alpha") and value + step >= 1 else value + step
        try:
            spec.with_value(key, moved).validate()
        except ValueError:
            locked.add(key)
    return locked


# ---------------------------------------------------------------------- reduction
def reduce(spec: MechanismSpec) -> Lumped:
    """The MechanismSpec with its fast steps lumped (module doc); spec resolved at pH."""
    grps = groups(spec)
    if not grps:
        return Lumped(spec)
    of = {m: g for g in grps for m in g.members}
    log_f = {m: lf for g in grps for m, lf in zip(g.members, g.log_f)}

    def gname(x: str) -> str:
        return of[x].name if x in of else x

    def lf(x: str) -> float:
        return log_f.get(x, 0.0)

    species, seen = [], set()
    for s in spec.species:
        g = of.get(s.name)
        if g is None:
            species.append(s)
        elif g.name not in seen:
            seen.add(g.name)
            members = {sp.name: sp for sp in spec.species if sp.name in g.members}
            fr = g.fractions
            D = sum(fr[m] * members[m].D_cm2_s for m in g.members)  # split uniform in x
            c = sum(members[m].c_mM for m in g.members)  # the total, re-split by K
            species.append(SpeciesSpec(g.name, D, c))

    transfers = _lumped_transfers(spec, gname, lf, of)
    chemistry = []
    for i, c in enumerate(spec.chemistry, 1):
        if c.fast:
            continue
        chemistry.append(_lumped_step(i, c, gname, lf, of))
    reduced = replace(
        spec, species=tuple(species), transfers=tuple(transfers), chemistry=tuple(chemistry)
    )
    return Lumped(reduced, tuple(grps))


def _lumped_transfers(spec, gname, lf, of) -> list[ElectronTransfer]:
    """Transfers between groups (E0', k0' from the shares), parallel ones merged."""
    pairs: dict[tuple[str, str], list[tuple[int, ElectronTransfer, bool]]] = {}
    for i, t in enumerate(spec.transfers, 1):
        o, r = gname(t.ox), gname(t.red)
        if o == r:
            raise ValueError(f"ET{i}: {t.ox} and {t.red} are forms of one fast equilibrium")
        touched = t.ox in of or t.red in of
        if touched and t.marcus:
            raise ValueError(
                f"ET{i}: Marcus kinetics on a lumped form is not built (its "
                "rate is not a function of E - E0' alone); un-mark the fast "
                "step or use Butler–Volmer"
            )
        lo, lr = lf(t.ox), lf(t.red)
        E0 = t.E0 + (lo - lr) / (t.n * spec.f)  # c_X/c_Y = (f_X/f_Y)·c_GX/c_GY
        k0 = t.k0_cm_s
        if k0 is not None and touched:
            k0 = k0 * math.exp((1 - t.alpha) * lo + t.alpha * lr)  # k_f·f_X, k_b·f_Y exactly
        if touched and (r, o) in pairs:
            raise ValueError(f"ET{i}: two transfers join {o} and {r} in opposite directions")
        new = replace(t, ox=o, red=r, E0=E0, k0_cm_s=k0) if touched else t
        pairs.setdefault((o, r), []).append((i, new, touched))
    out = []
    for (o, r), items in pairs.items():
        if len(items) == 1 or not any(touched for *_, touched in items):
            out += [t for _, t, _ in items]  # untouched duplicates stay as they were
            continue
        out.append(_merge(o, r, [(i, t) for i, t, _ in items]))
    return out


def _merge(o: str, r: str, items: list[tuple[int, ElectronTransfer]]) -> ElectronTransfer:
    """One transfer for parallel couples between two groups (a square's two couples)."""
    tags = "/".join(f"ET{i}" for i, _ in items)
    ts = [t for _, t in items]
    if len({t.n for t in ts}) > 1:
        raise ValueError(f"{tags}: parallel couples between {o} and {r} need the same n")
    spread = max(t.E0 for t in ts) - min(t.E0 for t in ts)
    if spread > CYCLE_TOL_V:
        raise ValueError(
            f"{tags}: once lumped their E0' differ by {spread * 1e3:.3g} mV, so the cycle "
            "through the fast steps does not close (it would drive a current at "
            "equilibrium); make the constants consistent"
        )
    rev = [t for t in ts if t.k0_cm_s is None]
    if rev:  # a reversible path keeps the groups at Nernst equilibrium whatever the others
        return rev[0]
    if len({t.alpha for t in ts}) > 1:
        raise ValueError(
            f"{tags}: parallel Butler–Volmer couples between {o} and {r} merge only with the same α"
        )
    # Same n, α and E0': k_f = Σ k0'_j·exp(-αnf(E - E0')), one Butler–Volmer, k0' summed.
    return replace(ts[0], k0_cm_s=sum(t.k0_cm_s for t in ts))


def _lumped_step(i: int, c: ChemicalStep, gname, lf, of) -> ChemicalStep:
    """A slow step on lumped forms: renamed, its rate scaled by the reacting shares."""
    if not any(x in of for x in (*c.reactants, *c.products)):
        return c
    rg = [gname(x) for x in c.reactants]
    pg = [gname(x) for x in c.products]
    if set(rg) & set(pg) or len(set(pg)) < len(pg) or len(set(rg)) < len(rg):
        raise ValueError(
            f"C{i}: its reactant and product (or two reactants or products) "
            "are forms of one fast equilibrium; such a step cannot be lumped"
        )
    share = sum(lf(x) for x in c.reactants)
    if c.kind in ("dimerization", "disproportionation"):
        share = 2 * lf(c.reactants[0])  # rate ∝ c², so f²
    k = c.k * math.exp(share)
    kb = None if c.kb is None else c.kb * math.exp(sum(lf(x) for x in c.products))
    return replace(c, reactants=tuple(rg), products=tuple(pg), k=k, kb=kb)


# ---------------------------------------------------------------------- criterion
def time_scale_s(spec: MechanismSpec, wave) -> float:
    """τ of the experiment: RT/(n F v) for a sweep (1/a of Nicholson–Shain), else the
    duration of the step."""
    if wave.technique == "CA":
        return float(wave.duration_s)
    n = max(t.n for t in spec.transfers)
    return 1.0 / (n * spec.f * abs(wave.scan_rate_V_s))


def _slowest_relaxation(steps, g: Group) -> float:
    """Slowest nonzero relaxation rate λ (s⁻¹) of the group's fast chemistry: k_f + k_b for
    a pair; in a chain it can be far below every step's own k_f + k_b (A ⇌ B ⇌ C through
    an intermediate B of negligible share).

    With x_i = c_i/(f_i c_T), the group relaxes as M·dx/dt = -L·x: M = diag(f), L the
    tree's Laplacian weighted by each step's equilibrium flux J = k_f·f_reactant. 1/λ is
    the largest eigenvalue of M^½·G·M^½, G the Neumann pseudo-inverse of L, built edge by
    edge below. Its entries carry no cancellation, and the largest eigenvalue is accurate
    to round-off of itself, so rates spanning 1e16 keep the slow mode (a direct eigensolve
    of the rate matrix lost it).
    """
    idx = {m: n for n, m in enumerate(g.members)}
    f = np.exp(np.asarray(g.log_f))
    adj: dict[int, list[tuple[int, float]]] = {n: [] for n in range(len(idx))}
    for _, c in steps:
        a, b = idx[c.reactants[0]], idx[c.products[0]]
        resistance = math.exp(-(math.log(c.k) + g.log_f[a]))  # 1/J, J = k_f·f_a
        adj[a].append((b, resistance))
        adj[b].append((a, resistance))
    n = len(idx)
    # G = Σ_e r_e·v_e·v_eᵀ, v_e = (share beyond e) on one side of edge e and -(share of that
    # side) on the other: Π·R·Πᵀ summed edge by edge, with no large term to cancel and no
    # dependence on a root or on the species order (a rooted R cancelled 3e6 against
    # 1e-10 and gave 7.0e9 s⁻¹ or 1.0e10 by order).
    G = np.zeros((n, n))
    for a in range(n):
        for b, res in adj[a]:
            if b < a:
                continue
            side = _reach(a, b, adj)  # forms on a's side once edge a-b is cut
            near = float(sum(f[m] for m in side))
            far = float(sum(f[m] for m in range(n) if m not in side))
            v = np.array([far if m in side else -near for m in range(n)])
            G += res * np.outer(v, v)
    root_f = np.sqrt(f)
    K = root_f[:, None] * G * root_f[None, :]
    return float(1.0 / np.linalg.eigvalsh(0.5 * (K + K.T))[-1])


def _reach(start: int, cut: int, adj) -> set[int]:
    """Nodes reached from start in the tree without stepping onto `cut` from start."""
    seen, frontier = {start}, [start]
    while frontier:
        cur = frontier.pop()
        for nxt, _ in adj[cur]:
            if nxt not in seen and not (cur == start and nxt == cut):
                seen.add(nxt)
                frontier.append(nxt)
    return seen


def _crossings(spec: MechanismSpec, form: str, grps: list[Group]) -> list[tuple[int, float]]:
    """(i, K_s·√λ) for each fast step i of form's group: K_s = share of the side of step i
    that holds `form` over the share of the other side (what must cross it); λ the smaller
    of the step's k_f + k_b and the group's slowest relaxation rate."""
    g = next((g for g in grps if form in g.members), None)
    if g is None:
        return []
    fr = g.fractions
    steps = [(i, c) for i, c in _fast_steps(spec) if c.reactants[0] in g.members]
    slowest = _slowest_relaxation(steps, g)
    out = []
    for i, c in steps:
        others = [(x.reactants[0], x.products[0]) for j, x in steps if j != i]
        near = _side(form, others)  # forms reached from `form` without crossing step i
        far = set(g.members) - near
        ratio = sum(fr[m] for m in near) / sum(fr[m] for m in far)
        out.append((i, ratio * math.sqrt(min(c.k + c.kb, slowest))))
    return out


def lumping_numbers(spec: MechanismSpec, wave) -> dict[str, tuple[float, int]]:
    """Λ of each group pair joined by transfers, with its bottleneck fast step (module
    doc); spec resolved at pH. Keyed by the transfers, e.g. 'ET1/ET2'."""
    grps = groups(spec)
    if not grps:
        return {}
    root_tau = math.sqrt(time_scale_s(spec, wave))
    name = {m: g.name for g in grps for m in g.members}
    pairs: dict[tuple[str, str], list[tuple[int, ElectronTransfer]]] = {}
    for j, t in enumerate(spec.transfers, 1):
        if t.ox in name or t.red in name:
            key = (name.get(t.ox, t.ox), name.get(t.red, t.red))
            pairs.setdefault(key, []).append((j, t))
    out = {}
    for items in pairs.values():
        # Each transfer is a path for the current; its Λ is that of the worst fast step
        # it needs to cross (in the ox and in the red group). The current takes the best
        # path among those that carry it: reversible ones if any (any one keeps Nernst
        # at the electrode), else Butler–Volmer ones within 100× of the largest k0' (a
        # heuristic: a path far slower carries a negligible share of the current).
        k0 = {}
        for j, t in items:
            lo = sum(lf for g in grps for m, lf in zip(g.members, g.log_f) if m == t.ox)
            lr = sum(lf for g in grps for m, lf in zip(g.members, g.log_f) if m == t.red)
            k0[j] = (
                math.inf
                if t.k0_cm_s is None
                else (t.k0_cm_s * math.exp((1 - t.alpha) * lo + t.alpha * lr))
            )
        best = max(k0.values())
        best_path = (-math.inf, 0)
        for j, t in items:
            if k0[j] < best / 100 or (math.isinf(best) and not math.isinf(k0[j])):
                continue
            cross = _crossings(spec, t.ox, grps) + _crossings(spec, t.red, grps)
            lam, step = min(((v * root_tau, i) for i, v in cross), default=(math.inf, 0))
            best_path = max(best_path, (lam, step))
        out["/".join(f"ET{j}" for j, _ in items)] = best_path
    return out


def _side(start: str, edges: list[tuple[str, str]]) -> set[str]:
    """Forms connected to start by the given fast edges."""
    seen, frontier = {start}, [start]
    while frontier:
        cur = frontier.pop()
        for a, b in edges:
            for x, y in ((a, b), (b, a)):
                if x == cur and y not in seen:
                    seen.add(y)
                    frontier.append(y)
    return seen


def screen(spec: MechanismSpec, wave) -> dict:
    """Λ of every lumped transfer pair against LUMP_MIN, JSON-ready, with a warning when
    one falls below it (outside the screened regime; the run is not refused)."""
    numbers = lumping_numbers(spec, wave)
    low = [(key, lam, i) for key, (lam, i) in numbers.items() if lam < LUMP_MIN]
    out = {
        "threshold": LUMP_MIN,
        "Lambda": {
            key: (lam if math.isfinite(lam) else "inf") for key, (lam, _) in numbers.items()
        },
        "limited_by": {key: f"C{i}" for key, (_, i) in numbers.items() if i},
        "screened": not low,
    }
    if low:
        detail = ", ".join(f"{key}: Λ = {lam:.3g}, limited by C{i}" for key, lam, i in low)
        out["warning"] = (
            f"lumped equilibria outside the screened regime ({detail}; Λ = "
            f"K·√((k_f + k_b)·τ) < {LUMP_MIN:g}): the equilibrium may not keep up with "
            "the electrode, and the kinetic current can be lower (CE: by ~0.47/Λ, Nicholson "
            "& Shain 1964; K, not k alone, decides: Rudolph 1991, Table 2); compare with "
            "the step un-marked"
        )
    return out


def check(spec: MechanismSpec, wave) -> None:
    """Strict gate: raise LumpingError when screen() finds a Λ below LUMP_MIN."""
    found = screen(spec, wave)
    if "warning" in found:
        raise LumpingError(found["warning"])


__all__ = [
    "ASSUMPTIONS",
    "ROWS_ASSUMPTIONS",
    "LUMP_MIN",
    "Group",
    "Lumped",
    "LumpingError",
    "check",
    "groups",
    "lumping_numbers",
    "merged_locked_keys",
    "reduce",
    "screen",
    "time_scale_s",
]
