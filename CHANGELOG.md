# Changelog — echem-lab

What changed in each version, newest first. Format:
[Keep a Changelog](https://keepachangelog.com/en/1.1.0/); versions follow
[Semantic Versioning](https://semver.org/). The version is written into every manifest, so
a result can be traced to the code that produced it.

## [2.0.0] — 2026-12-25

First public release. DOI [10.5281/zenodo.25595830](https://doi.org/10.5281/zenodo.25595830), the same for every
version. echem-lab is an electrochemical simulator designed by F. Javier del
Campo (BCMaterials). Code developed with Claude Code (Anthropic) and Codex (OpenAI).
echem-lab started on Soft Potato (Rodríguez, 2022); versions 1.x were private.

Licensed under the GPL-3.0-only. Copyright Fundación BCMaterials. Code contributions are
not accepted for now ([CONTRIBUTING.md](CONTRIBUTING.md)).

### What 2.0 does

- **Simulates** CV, LSV, staircase voltammetry, chronoamperometry and chronocoulometry,
  NPV, DPV, SWV and cyclic SWV on planar, spherical, hemispherical and cylindrical
  electrodes, with its own solvers.
- **Models** species in solution (any mechanism built from electron transfers and chemical
  steps, with an optional pH layer), surface-confined layers and films (Laviron, Frumkin,
  E⁰′ dispersion, Butler–Volmer or Marcus–Hush–Chidsey kinetics), and mixed
  surface–solution systems, behind an uncompensated resistance and a capacitive
  background (C_dl or a constant phase element) where the model takes them, at a
  temperature you set. The temperature enters F/RT only (Nernst, Butler–Volmer,
  Marcus–Hush–Chidsey, the pH slope); D, k⁰, E⁰′ and the other parameters are your values
  at that temperature (manual chapter 12).
- **Fits** one file or a whole series globally (scan rate or pH), in the app or
  in batch from a `fit.yaml`; reads text exports, PalmSens sessions and DropView SPELEC
  files. ±1σ from the fit is not a full uncertainty, and the manual says why.
- **Estimates** k⁰ or k_s from ΔE_p (Nicholson, Matsuda–Ayabe, Laviron) without a fit, and,
  through the Python API, builds calibration lines with LOD and LOQ (ICH Q2(R1)).
- **Records** every run in a manifest: inputs, version, numerics and what to cite.
- **Checks itself** against closed-form results and against literature cases that
  reproduce printed values, each tied to its paper, page and table
  ([docs/references/](docs/references/index.md)).

The user manual is in [docs/manual/](docs/manual/index.md); known limits are in its
chapter 12.

### Responsible use of AI

echem-lab's code was written with AI coding assistants (Claude Code and Codex), under
the direction of its author, who designed the app, chose its models and numerical
methods, and reviewed the changes. Each model is checked against closed-form results or
against values published in the papers cited in the manual (chapter 11), and the full
test suite runs before every release. The author is responsible for the content.

The app itself uses no AI: simulation and fitting are deterministic, and the files you
load are read on your computer and sent nowhere.
