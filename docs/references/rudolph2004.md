---
type: reference
key: rudolph2004
title: "Digital simulations on unequally spaced grids. Part 3. Attaining exponential convergence for the discretisation error of the flux as a new strategy in digital simulations of electrochemical experiments"
authors: ["M. Rudolph"]
container: "Journal of Electroanalytical Chemistry"
volume: "571"
year: 2004
pages: "289–307"
doi: "10.1016/j.jelechem.2004.05.017"
tags: [digital-simulation, finite-volume, unequal-grid, radial-diffusion, flux-error]
used_in: [echemlab/solution.py, echemlab/grid.py]
validated_by: [tests/test_core_weights.py::test_box1y_boundary_flux_of_a_linear_profile, tests/test_core_weights.py::test_box1y_tends_to_box1_and_integrates_its_metric, tests/test_core_weights.py::test_a1_cottrell_at_the_default, tests/test_core_radial.py::test_radial_metric_reduces_to_planar_and_integrates_the_shell, tests/test_adaptive_grid.py::test_an_empty_patch_is_the_geometric_mesh_and_its_weights]
---

# Rudolph 2004

The third paper of a series on grids with unequal spacing. Its point is that the electrode flux is
an integral of the concentration over the whole domain, and a midpoint sum of that integral
converges exponentially fast in the step when the integrand dies out at both ends. On a grid that
is the image of equal steps ΔY under x = (e^Y − 1)/a, a box (finite-volume) scheme then has a flux
error that is exponentially small in ΔY, plus a term that vanishes as the grid parameter a grows.
The paper tests planar CV and chronoamperometry, a sphere and a cylinder, and uses the same
bookkeeping for planar diffusion to predict the flux error of other schemes.

## What echem-lab takes from it

- Eq. 22 (p. 292): the map x = Φ(Y) = (e^Y − 1)/a. A geometric mesh with ratio γ is its image at
  Y_i = i·ΔY, with e^ΔY = γ. The paper itself says the map is not new.
- Eqs. 11 and 16 (p. 291): the box balance over r^P dr, with P = 2 for a sphere, 1 for a cylinder
  and 0 for planar diffusion.
- Eqs. 45 and 46 (p. 294): the box volumes and face conductances on that map, with the radial
  weight (R/R₀)^P. These are the "box1Y" weights.
- Eq. 47 (p. 294): the electrode flux equals the sum of the rates of all boxes. echem-lab reads
  its current from the first half-box balance, which by telescoping is that sum.
- Eq. 86 (p. 305): the ratio of the exact length of a Y-cell to its midpoint estimate,
  1 + ΔY²/24 + …. echem-lab reads it as the factor by which, in a planar run, the boundary flux
  of a linear profile comes out high, sinh(ΔY/2)/(ΔY/2). That reading is echem-lab's, not the
  paper's.
- Eq. 95 (p. 306): in planar diffusion the scheme with faces at arithmetic midpoints (the
  paper's "point 1" method, identical to the "box 1" of its Part 2) gives a flux ΔY²/16 above
  the paper's box method, whatever the profile.

## Where in echem-lab

- `echemlab/solution.py` (`_mesh`, `_metric`, `node_volumes`, `_linear_operator`): the geometric
  mesh, the box1Y volumes and face factors, and the operator built from them.
  `RADIAL_EXPONENT` holds P (a hemisphere takes 2, as a sphere; this is echem-lab's reading).
- `echemlab/grid.py` (`plan_weights`, `geometric_plan`): the same construction applied to any map
  of equally spaced Y, used by the adaptive grid.
- `docs/manual/11_methods_references.md`: the box method, Rudolph weights and sphere/cylinder
  rows cite eqs. 11, 16, 22, 45–46, 86 and 95.

## How it is checked

- `tests/test_core_weights.py::test_box1y_boundary_flux_of_a_linear_profile`: the boundary flux of
  c = x reads as the eq. 86 factor at γ = 1.05, 1.02 and 1.005.
- `tests/test_core_weights.py::test_box1y_tends_to_box1_and_integrates_its_metric`: box1Y and the
  older weights differ by O(ΔY²) and the volumes sum to the trapezoid of Φ′.
- `tests/test_core_weights.py::test_a1_cottrell_at_the_default`: the default weights meet the
  Cottrell current to 5×10⁻⁵, and the older weights miss it by more than 10⁻⁴ (the module and
  test docstrings record 1.5×10⁻⁴ at γ = 1.05, against eq. 95's ΔY²/16 = 1.49×10⁻⁴ with
  ΔY = ln γ).
- `tests/test_core_radial.py::test_radial_metric_reduces_to_planar_and_integrates_the_shell`: P = 0
  gives the planar arrays and the radial weights integrate the shell volume.
- `tests/test_adaptive_grid.py::test_an_empty_patch_is_the_geometric_mesh_and_its_weights`: the
  adaptive construction with no patch is the geometric mesh with the same weights.

## Notes

- The paper puts the concentration points at the box centres and has no box at the electrode.
  echem-lab puts a node at x = 0 with half a box, so that the surface concentration is a state of
  the system. The node-centred form and the half box are echem-lab's own.
- echem-lab runs at ΔY = ln γ of about 0.02 to 0.05, far finer than the ΔY of 0.5 to 1 of the
  paper's test simulations. Its accuracy follows the first step and shows second-order refinement;
  it does not rely on the exponential convergence of the paper.
- The first-step rule (first step not larger than a fraction of the shortest length) is echem-lab's
  own policy, not from the paper. So is the time integration: the method of lines, where the
  paper uses a backward formula.
- Misprints in the original, none touching what is used: eq. 40 (p. 294) prints the subscript
  Y_k − 1 for Y_(k−1), and eq. 41 (p. 294) prints Φ′_i for Φ′_k; in eq. 83 (p. 304) the sign of
  the right side disagrees with eq. 47.
