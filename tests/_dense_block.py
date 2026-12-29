"""Test-only adapter: a small BoundaryBlock written with dense terms over every species.

The test blocks of test_native_solver.py (an exchange, a sink, Butler–Volmer re-built as a
block, an empty block) predate the frozen interface (echem-lab 2.0, M0a). They keep their
dense `dense(t, E, c0, z) -> solution.DenseTerms`; this base gives them the frozen methods:
a full dense pattern (one flux channel per species), `evaluate` gathering onto it,
`current` and `electrons` from per-state and per-species electron weights.
"""

import numpy as np

from echemlab import solution


class DenseBlock(solution.BlockBase):
    """A block over `ns` species with dense terms; subclasses define `dense`, and set
    `e_weights` (m,) (electrons removed per unit state) and `w` (ns,) (flux_electrons)."""

    ns: int
    size: int

    def _pattern(self) -> solution.BlockPattern:
        """Every position of every block, once (cached)."""
        if getattr(self, "_pat", None) is None:
            m, ns = self.size, self.ns

            def full(a, b):
                """All (row, col) of an a × b block."""
                r, c = np.meshgrid(np.arange(a), np.arange(b), indexing="ij")
                return r.ravel(), c.ravel()

            self._pat = solution.BlockPattern.build(
                np.arange(ns), self.w, full(m, m), full(m, ns), full(ns, m), full(ns, ns)
            )
        return self._pat

    @property
    def pattern(self) -> solution.BlockPattern:
        """Full dense pattern."""
        return self._pattern()

    def electrons(self, z):
        """e_weights·z, for z (m,) or (m, n)."""
        return np.asarray(self.e_weights, float) @ np.asarray(z)

    def evaluate(self, t, E, c0, z, out, jac):
        """The dense terms gathered onto the full pattern (row-major, as `full`)."""
        d = self.dense(t, E, c0, z)
        out.dz[:], out.flux[:], out.current = d.dz, d.flux, d.current
        if jac:
            out.zz[:] = np.ravel(d.dz_dz)
            out.zc[:] = np.ravel(d.dz_dc)
            out.fz[:] = np.ravel(d.dflux_dz)
            out.fc[:] = np.ravel(d.dflux_dc)
            out.dz_dE[:], out.dflux_dE[:] = d.dz_dE, d.dflux_dE
            out.dcur_dz[:], out.dcur_dc[:], out.dcur_dE = d.dcur_dz, d.dcur_dc, d.dcur_dE

    def current(self, t, E, c0, z):
        """(current, ∂current/∂E_eff) from the dense terms."""
        d = self.dense(t, E, c0, z)
        return d.current, d.dcur_dE
