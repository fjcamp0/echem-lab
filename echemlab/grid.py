"""
grid.py — the native core's spatial grid: one interface, two policies (echem-lab 2.0).

`build` is the only place a run of solution.simulate gets its nodes and box weights. It
takes the network, the run's length scales and numerics (which may carry a plan made from
a first run, `plan`), and returns a `Grid` (nodes x, volumes vol, face factors gf). Two
policies sit behind it (params.Numerics.grid):

- "fixed" (the default, unchanged): solution._mesh's geometric mesh, its first step set
  a priori by mesh_lengths and the step/sweep cap, with solution._metric's box1Y weights
  (Rudolph 2004 eqs. 22, 45–46).
- "adaptive" (opt-in: a static patch from a first run). The run is made twice. The
  first run is coarse (`first_run_mesh`: the fixed policy's first step, every a-priori
  length kept, with the diffusion mesh's expansion 1.05 instead of 1.02, Amatore 2010's
  "classical exponentially expanding grid ... using a relatively small number of
  nodes"). `plan` reads its profiles and returns a `GridPlan`, a refined static patch,
  frozen. The second run, the one reported, is on it; the grid stays fixed during that
  run, so the compiled sparsity pattern and the block contract are untouched. Regridding
  during a run (Amatore 2010's own scheme, which re-places its patches every time step) is
  not done here.

Grids are smooth maps x = Φ(Y) of equally spaced Y (one node per unit of Y), so box1Y's
weights apply to a patched grid as to the fixed one: vol_j = w(x_j)·Φ'(Y_j), face j at
Y = j + ½ with gf_j = w(x_f)/Φ'(Y_f), half a box at node 0 (w the radial weight).
Φ' is the local spacing h(x); the geometric mesh's is h_b(x) = (x + 1/a)·ln γ, linear in
x. The fixed grid is the floor: a patched grid is nowhere coarser than it (the first run's
coarse mesh is only a probe), and with no patch the plan is the fixed grid itself, nodes
exact and weights _metric's to round-off: where nothing asks, adaptive = fixed.

The patch (`plan`) is Compton 2014 (1st ed.) eq. 4.8 with X_s found from the first run
(eqs. 4.8–4.9 checked on the rendered PDF, pp. 76–77): from the electrode to X_s the first
run's map is compressed m-fold, h = h_b/m, then h grows back at the first run's own ratio.
- How fine (m): the scheme is second order in ΔY, and the second difference of a profile
  along the node index, |c_{j+1} − 2c_j + c_{j−1}|, is ΔY²·d²c/dY², the curvature, which in
  the pure-kinetic limit is the reaction rate (Amatore 2010 eq. 5, p. 1171) whose own
  curvature sets the truncation error (eq. 7, Δx²/(12D)·∂²R/∂x²). Its largest value over
  species and output times, relative to the largest concentration, sets
  m = √(indicator·refine²/PATCH_TARGET) at each node (at most PATCH_MAX_DIVIDE, patched only
  from PATCH_MIN_DIVIDE); m is the largest any node asks. refine² keeps mesh_refine's
  meaning: the refine-2 patched grid is the refine-1 one made twice as fine.
- How far (X_s): one first-run interval past the farther of the last node that asks and the
  last node where a chemical step's net rate passes Amatore 2010's eq. 9 at any output time,
  δ_max²·|R|/(D_min·c_ref) > 1 (`reaction_extent`; p. 1173 of the rendered PDF). Applying
  eq. 9 to each step's net rate r, as the paper's Fig. 1b plots it (p. 1171), rather than
  to its species term R_i = Σ_r ν_ir r_r (eq. 1), is echem-lab's reading; so is the
  modulus |R|, from p. 1171's "absolute reaction terms", not printed in eq. 9.
- Why from the electrode, not a patch around the front alone (the variant measured below;
  Amatore 2010's per-front patches, p. 1173, and Compton 2014 §6.2's static
  electrode-plus-front patch, pp. 133–134, are its published relatives; eq. 4.9 refines
  towards a zero-flux wall): measured on the EE case with comproportionation (D_B = 4D,
  k_f 1e9), a patch around the front at 13–32 µm on the fixed grid raised the error from
  2.7e-6 to 1.8e-5–3.3e-5 of i_p with more nodes: the fixed grid's small error is a sum of
  opposite-signed parts (electrode region, front), and refining one part alone uncovers the
  other. Compressing everything from the electrode to X_s refines all parts together
  (5.2e-6 with this policy).

Fits (fit.py): a patched grid depends on the run's parameters, so a finite-difference
column on a different grid picks up grid noise. A fit with the adaptive grid makes each
base point's plans once and runs every perturbed point of that Jacobian on them
(Numerics.grid_plan, which travels to the pool with the numerics; `frozen`).

Inputs: a MechanismSpec, Electrode, the run's duration and first-step time, Numerics, and
        for the plan a SimResult of the first run (and the spec, for eq. 9's rates).
Outputs: Grid (x, vol, gf, plan) and GridPlan (the frozen patched grid).
"""

from __future__ import annotations

import math
from dataclasses import dataclass, replace

import numpy as np

from .params import GRID_FIRST_RUN as FIRST_RUN
from .params import Numerics

GRIDS = ("fixed", "adaptive")
# Indicator target: the largest normalised second difference along the node index on the
# fixed grid's Cottrell run (1 s step, output every ms; 2.15e-3 at refine 1, 2.21e-3
# and 2.24e-3 times refine² at 2 and 4; the reversible CV 2.08e-3).
PATCH_TARGET = 2.2e-3
# A node is patched only where its spacing would be divided by at least this much: below
# it the indicator is at the target within its own spread over the resolved cases above,
# and a patch there would only move a resolved run off the fixed grid.
PATCH_MIN_DIVIDE = 1.25
# The most a patch divides the first run's spacing. Second order: 64 lowers the indicator
# 4096-fold, past any front the first run can see; it bounds the node count if the first
# run is far from resolved.
PATCH_MAX_DIVIDE = 64.0
# Samples of h per first-run interval: the map is the piecewise-linear h through them (it
# is the map, exactly; this only sets how closely it follows the envelope's corners).
SAMPLES_PER_INTERVAL = 8


@dataclass(frozen=True, eq=False)
class GridPlan:
    """A frozen grid: nodes x (m), the map's Φ' at them, the faces and Φ' there.

    Built by `plan` from a first run; a run handed one (Numerics.grid_plan) uses exactly
    these nodes and weights, whatever its parameters. `patched` is the number of first-run
    nodes whose spacing was divided (0: the plan is the fixed grid), `first_nodes` the
    first run's node count.
    """

    x: np.ndarray
    dphi: np.ndarray
    x_face: np.ndarray
    dphi_face: np.ndarray
    patched: int = 0
    first_nodes: int = 0
    x_s: float = 0.0  # m, the patch's far edge (0: no patch)
    divide: float = 1.0  # the patch's spacing divisor m

    def record(self) -> dict:
        """What a run's metadata says about the plan: node counts and the patch."""
        return {"nodes": int(self.x.size), "first_run_nodes": int(self.first_nodes),
                "patched_first_run_nodes": int(self.patched),
                "patch_edge_m": float(self.x_s), "patch_divide": float(self.divide)}  # fmt: skip


@dataclass(frozen=True, eq=False)
class Grid:
    """Nodes (m), box volumes (m) and face factors (1/m) of a run; `plan` when patched."""

    x: np.ndarray
    vol: np.ndarray
    gf: np.ndarray
    policy: str = "fixed"
    plan: GridPlan | None = None


def first_run_mesh(spec, electrode, t_max: float, numerics: Numerics, t_first=None):
    """Nodes (m) of an adaptive run's first run: the fixed policy's first step (every
    a-priori length: radius, reaction layers, the step/sweep cap) with the diffusion
    mesh's expansion SP_MESH_GAMMA (1.05) in place of MESH_GAMMA (1.02).

    Amatore 2010's start, "a classical exponentially expanding grid ... using a relatively
    small number of nodes": a coarse run that only has to show where the solution needs
    nodes. The first step keeps the lengths: a layer at the electrode thinner than the
    first step is invisible to the indicator (measured: the substrate-depletion front
    B + Y → A at k·c_Y = 1e6 with the second-order length left out read 2.8e-2 of i_p
    after the patch).
    """
    from . import solution

    refine = numerics.mesh_refine
    d_max = max(sp.D_cm2_s for sp in spec.species) * solution.CM2_S_TO_M2_S
    length = solution.DOMAIN_FACTOR * math.sqrt(d_max * t_max)
    dx0 = solution.capped_first_step(spec, electrode, t_max, refine)
    if dx0 is None:
        dx0 = solution.diffusion_first_step(spec, t_max, refine)
    if t_first is not None:
        d_min = min(sp.D_cm2_s for sp in spec.species) * solution.CM2_S_TO_M2_S
        dx0 = min(dx0, math.sqrt(d_min * t_first) / (solution.MESH_RESOLUTION * refine))
    gamma = 1 + (solution.SP_MESH_GAMMA - 1) / refine
    k = max(2, math.ceil(math.log1p(length * (gamma - 1) / dx0) / math.log(gamma) - 1e-9))
    return dx0 * (gamma ** np.arange(k + 1) - 1) / (gamma - 1)


def reaction_extent(spec, first) -> float:
    """Farthest distance (m) where a chemical step's net rate passes Amatore 2010's eq. 9
    at any output time: δ_max²·|R|/(D_min·c_ref) > 1 (δ_max the first run's domain, c_ref
    the smallest non-zero bulk; checked on the rendered PDF, p. 1173). 0 if none does.
    R of each step from the first run's profiles (mol m⁻³ s⁻¹; a species the profiles lack,
    e.g. a buffered proton, counts as 1). Per step, not per species: eq. 9 as printed
    takes the species term R_i = Σ_r ν_ir r_r (eq. 1); the step's net rate is the form
    of the paper's Fig. 1b (p. 1171), and the modulus is p. 1171's "absolute reaction
    terms" (both echem-lab's reading)."""
    from . import solution
    from .mechanism import M_TO_MOL_M3, SECOND_ORDER_KINDS

    x = np.asarray(first.x, float)
    bulks = [sp.c_mM for sp in spec.species if sp.c_mM > 0]
    if not spec.chemistry or not bulks or x.size < 2:
        return 0.0
    d_min = min(sp.D_cm2_s for sp in spec.species) * solution.CM2_S_TO_M2_S
    scale = x[-1] ** 2 / (d_min * min(bulks))
    prof = first.profiles

    def product(names, order: int):
        """Π c over the named species present in the profiles (mol/m³), to total `order`:
        a shorthand second-order step names one species once (2 B → P: c_B²)."""
        out = np.ones_like(next(iter(prof.values())))
        names = tuple(names)
        if len(names) == 1 and order == 2:
            names = names * 2
        for n in names:
            if n in prof:
                out = out * np.maximum(prof[n], 0.0)
        return out

    far = 0.0
    for c in spec.chemistry:
        # the forward order as mesh_lengths reads it: every second-order kind is order 2
        n_f = 2 if c.kind in SECOND_ORDER_KINDS else 1
        rate = c.k / M_TO_MOL_M3 ** (n_f - 1) * product(c.reactants, n_f)
        n_b = solution.reverse_order(c)
        if n_b and c.kb:
            rate = rate - c.kb / M_TO_MOL_M3 ** (n_b - 1) * product(c.products, n_b)
        hit = np.flatnonzero(np.any(scale * np.abs(rate) > 1.0, axis=0))
        if hit.size:
            far = max(far, float(x[hit[-1]]))
    return far


def _weight(x: np.ndarray, geometry: str, r0: float | None) -> np.ndarray:
    """Radial weight (r/r₀)^P at distance x (solution._metric's w; 1 when planar)."""
    from . import solution

    p = solution.RADIAL_EXPONENT[geometry]
    if p and not (r0 is not None and r0 > 0 and math.isfinite(r0)):
        raise ValueError(f"a {geometry} metric needs a positive radius r0")
    return (1.0 + x / r0) ** p if p else np.ones_like(x)


def plan_weights(plan: GridPlan, geometry: str = "planar", r0: float | None = None):
    """(vol, gf) of a plan's map: box1Y on Φ (module docstring); node 0 a planar half box."""
    vol = _weight(plan.x, geometry, r0) * plan.dphi
    vol[0] = 0.5 * plan.dphi[0]
    vol[-1] *= 0.5  # the held last node's half box, as _metric (unused)
    gf = _weight(plan.x_face, geometry, r0) / plan.dphi_face
    return vol, gf


def build(
    spec,
    electrode,
    t_max: float,
    numerics: Numerics,
    t_first: float | None = None,
    scheme: str = "box1Y",
    r0: float | None = None,
) -> Grid:
    """The run's grid: the plan's if numerics carries one, else the fixed policy's.

    An adaptive run without a plan is its own first run (simulate makes the second), so it
    gets the fixed grid here. `scheme` "box1" (tests only) always takes the fixed grid.
    """
    from . import solution

    plan = getattr(numerics, "grid_plan", None)
    if plan == FIRST_RUN and scheme == "box1Y":  # an adaptive run's coarse first run
        x = first_run_mesh(spec, electrode, t_max, numerics, t_first)
        vol, gf = solution._metric(x, scheme, electrode.geometry, r0)
        # the fixed grid rides along as the floor `plan` refines (SimResult.grid_plan)
        floor = solution._mesh(spec, electrode, t_max, numerics, t_first)
        return Grid(x, vol, gf, "first run", geometric_plan(floor))
    if plan is not None and scheme == "box1Y":
        vol, gf = plan_weights(plan, electrode.geometry, r0)
        return Grid(plan.x, vol, gf, "adaptive", plan)
    x = solution._mesh(spec, electrode, t_max, numerics, t_first)
    vol, gf = solution._metric(x, scheme, electrode.geometry, r0)
    return Grid(x, vol, gf, "fixed")


def jump_times(wave) -> list[float]:
    """Times (s) where the programme's potential jumps (a CA's start, a pulse's edges):
    solution.step_first_time's steps. A profile sampled there is the step's discontinuity
    itself, which no grid resolves, so `indicator` leaves those samples out."""
    from . import solution

    segs = solution._programme(wave)
    out = [0.0] if segs[0][3] == 0 else []
    for (t0, t1, e0, slope), nxt in zip(segs[:-1], segs[1:]):
        if abs(nxt[2] - (e0 + slope * (t1 - t0))) > 1e-9:  # V, as step_first_time
            out.append(float(nxt[0]))
    return out


def indicator(
    x: np.ndarray,
    profiles: dict[str, np.ndarray],
    time: np.ndarray | None = None,
    jumps: list[float] = (),
) -> np.ndarray:
    """Per node, the largest |c_{j+1} − 2c_j + c_{j−1}| over species and output times,
    relative to the largest concentration anywhere: ΔY²·d²c/dY² on the run's map. Node 0
    takes node 1's value (its half box has no second difference); the held node gets 0.
    Output times at a potential jump (`jumps`, within 1e6 ulps) are left out."""
    out = np.zeros(x.size)
    scale = max((float(np.max(np.abs(p))) for p in profiles.values()), default=0.0)
    if x.size < 3 or not scale > 0:
        return out
    keep = slice(None)
    if time is not None and len(jumps):
        t = np.asarray(time, float)
        at = np.zeros(t.size, bool)
        for tj in jumps:
            # within 1e6 ulps of the sample itself (solution._at_breakpoint's rule), not of
            # the run's last time: a long final hold must not mask an early sample
            at |= np.abs(t - tj) <= 1e6 * np.spacing(np.maximum(np.abs(t), abs(tj)))
        keep = ~at
    for p in profiles.values():
        p = np.asarray(p)[keep]
        if not p.shape[0]:
            continue
        d2 = np.abs(p[:, 2:] - 2 * p[:, 1:-1] + p[:, :-2])  # (n_t, n_x − 2)
        out[1:-1] = np.maximum(out[1:-1], d2.max(axis=0) / scale)
    out[0] = out[1]
    return out


def _fixed_spacing(x: np.ndarray) -> np.ndarray:
    """Φ' at the nodes of a geometric mesh x_i = h₀(γ^i − 1)/(γ − 1): (x + 1/a)·ln γ."""
    h = np.diff(x)
    gamma = h[1] / h[0]
    if gamma <= 1.0 + 1e-12:
        return np.full(x.size, h[0])
    return (x + h[0] / (gamma - 1)) * math.log(gamma)


def geometric_plan(x: np.ndarray) -> GridPlan:
    """The plan of a geometric mesh itself (no patch): its own nodes, faces at
    x_f = (x + 1/a)·√γ − 1/a and Φ' = (x + 1/a)·ln γ there, _metric's box1Y in closed
    form (midpoints and h on a uniform mesh)."""
    h = np.diff(x)
    gamma = h[1] / h[0]
    if gamma <= 1.0 + 1e-9:
        xf = 0.5 * (x[:-1] + x[1:])
        return GridPlan(x.copy(), np.full(x.size, h[0]), xf, np.full(xf.size, h[0]), 0, x.size)
    inv_a = h[0] / (gamma - 1)
    xf = (x[:-1] + inv_a) * math.sqrt(gamma) - inv_a
    d_y = math.log(gamma)
    return GridPlan(x.copy(), (x + inv_a) * d_y, xf, (xf + inv_a) * d_y, 0, x.size)


def plan(first, numerics: Numerics, jumps: list[float] = (), spec=None) -> GridPlan:
    """The patched grid from a first run (module docstring).

    `first` is that run's SimResult (its x, time and profiles), on the first-run grid
    (`first_run_spec`); `jumps` the programme's jump times (jump_times), whose samples the
    indicator skips. The patch is Compton 2014's eq. 4.8 with X_s found by the first run:
    the first run's map compressed m-fold (m the largest divisor any node asks for) from
    the electrode to one first-run interval past the farthest node that asks, then
    growing back at the first run's own ratio. The domain is the first run's; nodes sit at
    integer Y of the map, the last one at or past the domain's end. Nowhere coarser than
    the fixed grid the first run carries (its grid_plan, the floor); no node asks: that
    fixed grid itself.
    """
    x_b = np.asarray(first.x, float)
    h_b = _fixed_spacing(x_b)
    refine = float(numerics.mesh_refine)
    ind = indicator(x_b, first.profiles, first.time, jumps)
    divide = np.clip(np.sqrt(ind * refine**2 / PATCH_TARGET), 1.0, PATCH_MAX_DIVIDE)
    divide[divide < PATCH_MIN_DIVIDE] = 1.0
    asks = np.flatnonzero(divide > 1.0)
    # X_s: past the farthest node that asks and the farthest significant reaction (Amatore
    # 2010 eq. 9), so a front is inside the patch wherever the first run saw it travel
    extent = reaction_extent(spec, first) if spec is not None else 0.0
    # the map on a sampled x: h_b exact there (linear on the geometric mesh), h_b/m up to
    # X_s, then h grows at the first run's slope ln γ; nowhere above the fixed grid's
    floor = getattr(first, "grid_plan", None)
    if floor is not None and floor.patched == 0 and floor.x.size > 2:
        x_f = floor.x  # the fixed grid: no patched grid is coarser anywhere (floor_spacing)
    else:
        x_f = x_b
    if not asks.size:
        return replace(geometric_plan(x_f), first_nodes=x_b.size)
    sub = np.linspace(0.0, 1.0, SAMPLES_PER_INTERVAL + 1)[:-1]
    xs = np.concatenate([(x_b[:-1, None] + np.diff(x_b)[:, None] * sub).ravel(), x_b[-1:]])
    base = np.interp(xs, x_b, h_b)
    h_fix = _floor_spacing(x_f, xs)
    m = float(divide.max())
    far = max(int(asks[-1]), int(np.searchsorted(x_b, extent)))
    x_s = float(x_b[min(far + 1, x_b.size - 1)])
    h = np.where(xs <= x_s, base / m, np.inf)
    slope = float(np.max(np.diff(h_b) / np.diff(x_b)))  # ln γ of the first run's mesh
    gaps = np.diff(xs)
    for i in range(1, h.size):  # spacing grows back from X_s at the first run's ratio
        h[i] = min(h[i], h[i - 1] + slope * gaps[i - 1])
    return _place(xs, np.minimum(h, h_fix), int(asks.size), x_b.size, x_s, m)


def _floor_spacing(x_f: np.ndarray, xs: np.ndarray) -> np.ndarray:
    """The fixed grid's Φ' at xs: (x + 1/a)·ln γ of its geometric mesh x_f, linear in x,
    so exact anywhere, past its last node too."""
    h = np.diff(x_f)
    gamma = h[1] / h[0]
    if gamma <= 1.0 + 1e-12:
        return np.full(xs.size, h[0])
    return (xs + h[0] / (gamma - 1)) * math.log(gamma)


def _place(
    xs: np.ndarray, h: np.ndarray, patched: int, first_nodes: int, x_s: float, m: float
) -> GridPlan:
    """Nodes at integer Y and faces at half-integer Y of the map with Φ' = h, h linear
    between the samples xs: Y(x) = ∫dx/h, exact per piece (a log); inverted per piece."""
    dx = np.diff(xs)
    dh = np.diff(h)
    sigma = dh / dx  # slope of h on each piece
    flat = np.abs(dh) <= 1e-12 * h[:-1]
    with np.errstate(divide="ignore", invalid="ignore"):
        dy = np.where(flat, dx / h[:-1], np.log(h[1:] / h[:-1]) / np.where(flat, 1.0, sigma))
    y = np.concatenate([[0.0], np.cumsum(dy)])
    n_last = max(2, math.ceil(y[-1] - 1e-9))  # last node at or past the domain's end

    def invert(targets: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(x, Φ') at the given Y; past the last sample the last piece is extended."""
        k = np.clip(np.searchsorted(y, targets, side="right") - 1, 0, xs.size - 2)
        s, x0, h0 = sigma[k], xs[k], h[k]
        u = targets - y[k]
        lin = np.abs(s * u) < 1e-12
        with np.errstate(over="ignore", invalid="ignore"):
            xx = np.where(lin, x0 + h0 * u, x0 + h0 / np.where(lin, 1.0, s) * np.expm1(s * u))
        return xx, h0 + s * (xx - x0)

    x, dphi = invert(np.arange(n_last + 1, dtype=float))
    x[0] = 0.0
    xf, dphif = invert(np.arange(n_last, dtype=float) + 0.5)
    return GridPlan(x, dphi, xf, dphif, patched, first_nodes, x_s, m)


def frozen(numerics: Numerics, grid_plan: GridPlan | None) -> Numerics:
    """`numerics` holding `grid_plan` (a fit's Jacobian columns: the base run's grid)."""
    return replace(numerics, grid_plan=grid_plan)
