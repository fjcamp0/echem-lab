# How to cite

echem-lab is an electrochemical simulator designed by F. Javier del Campo (BCMaterials). Code developed with Claude Code (Anthropic) and Codex (OpenAI).

## echem-lab

Cite echem-lab in any paper, thesis, poster, talk, proposal or teaching material that uses
a simulation or fit made with it:

> del Campo, F. J. (2026). echem-lab (version 2.0.0) [Computer software]. BCMaterials.
> https://doi.org/10.5281/zenodo.25595830

```bibtex
@software{delcampo_echemlab,
  author       = {del Campo, F. Javier},
  title        = {echem-lab},
  version      = {2.0.0},
  year         = {2026},
  organization = {BCMaterials},
  doi          = {10.5281/zenodo.25595830},
  url          = {https://github.com/fjcamp0/echem-lab}
}
```

The same data is in [CITATION.cff](CITATION.cff) (Citation File Format), in the app's About
tab, and in every exported JSON manifest under `cite.echem-lab`. Cite the echem-lab version
that you used; every manifest records it under `software.echem-lab`.

In a methods section, also state the solver that computed the result (the manifest's
`solver` and `numerics.engine`).

## Soft Potato, only if your results used it

echem-lab was built on and validated against Soft Potato, by Oliver Rodríguez. Since 2.0
Soft Potato is an optional cross-check (the `crosscheck` extra), not a runtime dependency,
and echem-lab's own code computes every result of the app. **If your results used Soft
Potato, cite it too**, as its author asks:

> If you use Soft Potato in your research or teaching, please cite the ChemRxiv preprint:
>
> Rodríguez, O. (2022). Soft Potato: an open source electrochemical simulator and
> toolkit. ChemRxiv. https://doi.org/10.26434/chemrxiv-2022-4bs3w

Source of this request: https://softpotato.xyz/stable/#citation (same text in the
[GitHub README](https://github.com/oliverrdz/softpotato) and on
[PyPI](https://pypi.org/project/softpotato/)). Checked 2026-11-28 for softpotato 3.4.2.

```bibtex
@article{rodriguez2022softpotato,
  author    = {Rodr{\'i}guez, Oliver},
  title     = {Soft Potato: an open source electrochemical simulator and toolkit},
  journal   = {ChemRxiv},
  year      = {2022},
  doi       = {10.26434/chemrxiv-2022-4bs3w},
  url       = {https://chemrxiv.org/doi/full/10.26434/chemrxiv-2022-4bs3w}
}
```

**Did my result use Soft Potato?** Look at its manifest: `cite` carries a `softpotato`
entry, with the request above word for word, only when Soft Potato computed the result.
`numerics.engine` is `softpotato` when Soft Potato ran a simulation (an `engine_note` says
when echem-lab's native core ran a cell element Soft Potato cannot); a Cottrell fit records
no numerics. In the app, a result Soft Potato computed shows the request under it, with a
**BibTeX (Soft Potato)** button; other results do not. A manifest written before echem-lab
2.0 carries Soft Potato's request directly under `cite`: Soft Potato computed those runs.

For a result Soft Potato computed, the methods section should also state the Soft Potato
version (`software.softpotato`), its solver (`scipy_ivp`, method of lines on a 1D mesh)
and, for Nernstian runs other than an E mechanism on a planar electrode, the k⁰ = 100 cm/s
Butler–Volmer workaround described in `README.md`.

**When the Soft Potato pin in `pyproject.toml` moves**, re-read the citation section at
the URL above. If the author has added a journal version or a software DOI, update this
file and the constants in `echemlab/__init__.py` together.

## Surface and mixed models

echem-lab's own code computes them. Also cite the papers whose equations it implements:
you will find them at the foot of the page in the app, and they are also listed in the
manifest's `model` card under `references`.

## Funding

Grant PID2023-148218OB-C21 (HERMES), funded by MICIU/AEI/10.13039/501100011033 and by
ERDF/EU.

## History

echem-lab started on Soft Potato (Rodríguez, 2022).
