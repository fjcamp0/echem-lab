# echem-lab user manual

Welcome to the echem-lab manual. It will show you how to use the app, what it can do and
where its main limits lie, what it needs from you and what its messages mean. echem-lab
was designed to help electrochemistry students and researchers seeking a better
understanding of the subject and of their data. Wherever possible, it points you to the
original works that named a mechanism or phenomenon, and to the methods papers behind each
modelling strategy or calculation, and so on.

You do not need to read the code, but if you do and spot any mistakes or bugs, please open
an issue on the GitHub repository.

This manual describes the app as it is on the `main` branch. One file per chapter:

1. [Getting started](01_getting_started.md): get a copy, first start on macOS, Windows
   and Linux (with the update check), what stays on your computer, the three model kinds,
   the sidebar and each tab in one paragraph.
2. [Conventions](02_conventions.md): the units you type and SI, temperature, the IUPAC
   current sign and the plot setting, the reference electrode label, pH and pH_ref, how
   numbers are shown and exported.
3. [Simulate](03_simulate.md): solution, surface and mixed models (what each represents,
   what the app asks, which solver runs it), techniques, what the Simulate tab shows,
   Numerics presets and the convergence check.
4. [Mechanism files](04_mechanism_files.md): an ECE built step by step, every field of
   the file, the app's messages, worked examples (EC, square scheme, dopamine, EC₂,
   DISP), loading, saving and sharing.
5. [Fit data](05_fit_data.md): files and potentiostat readers, the five Fit steps, the
   working plot, peaks of the measured data (waves, cycles, pH, Nicholson), setting peak
   baselines (reverse sweep first), suggested fit start values, segments and fit
   windows, the background baseline, what can be fitted, reading ±1σ and
   identifiability, pulse data (NPV, DPV, SWV), the peak charge and electroactive amount
   (Γ_Q), Cottrell for CA, and the synthetic series as a walk-through.
6. [Series, and k⁰ from ΔE_p](06_series.md): parameter series in CV, LSV, CA,
   chronocoulometry (Anson), DPV and SWV, how peaks, Cottrell and Anson lines are read,
   Randles–Ševčík and Nicholson checks, k⁰ and k_s from ΔE_p and their validity limits.
7. [Traceability](07_traceability.md): what each tab exports, manifests, figures, the
   session file (what it saves and what it does not), and what to cite.
8. [Literature cases](08_literature_cases.md): published results echem-lab reproduces,
   each a cited model with the paper's conditions and printed targets in one file;
   loading one in Simulate or from Python, the case file, and each case (what it is, what
   it teaches, what its test checks, the source with page and table).
9. [Troubleshooting](09_troubleshooting.md): the messages you are most likely to meet
   (starting, refused models, Simulate and Series, unreadable files, refused and stalled
   fits, Diagnose, sessions), each with its cause and what to do, and the known gaps by
   symptom.
10. [Choosing and defining a surface model](10_surface_models.md): the assumptions of each
    surface model (monolayer or film, pure solid or mixed phase, kinetics or equilibrium),
    what it does to a CV (the gallery's figures and signature table), how to define and
    start each, what is refused, deciding between candidates by fitting both, and the
    caveats. *Which model?* beside **Model** opens it.
11. [Methods and references](11_methods_references.md): the method, equation and
    reference behind each number the app computes, the simulation engines, and the
    methods whose source is not yet checked.
12. [Known limitations](12_known_limitations.md): first, what temperature does and does
    not change (F/RT only); then what the app refuses by name across tabs (repulsive Frumkin layers in mixed models, early-sampled film steps behind
    R_u, instrument pulse files not read as pulse data, long pulse scans), accuracy not
    yet verified or bounded more loosely, runs slower on purpose, and what would lift
    each. It grows with every change.
13. [Mixed models: layer laws, exchanges and geometry](13_mixed_models.md): every surface
    law in a mixed model (Frumkin with g_eff, dispersion, the square scheme with its φ_H
    mapping, Marcus), how uptake, release and dissolution act under each, the electrode
    shapes and Γ per unit area, what is still refused, accuracy against the reference
    solvers, and the two examples.
14. [Python API](14_python_api.md): `echemlab.api`, the stable interface for scripts and
    tools: `load_model`, `simulate`, `run_series`, `fit` (one file, or a global fit with
    shared and per-file parameters), `calibrate`, `predict_lod` and `write_manifest`,
    their arguments, results and exceptions, manifests (the whitelist, `include`,
    untrusted text, atomic writes), what SemVer covers, and a worked global fit that runs
    as a test.
15. [Security](15_security.md): the trust boundary (what echem-lab trusts and what it does
    not), resource budgets (`api.Limits`, `LimitError`) and their calibrated defaults, the
    cooperative `timeout_s`, bounded reading of data files (one descriptor, symbolic links,
    decoding) and of YAML (aliases, merges, duplicate keys), validation by field with
    the fuzzing that checks it, no network or outside code (and what the worker processes
    receive), what a manifest records about your files, untrusted text and LLMs, atomic
    writes, and the tested dependency ranges.
16. [Calibration from measured data](16_calibration.md): a calibration line from a folder
    of DPV, SWV or CV files named with their concentration (`api.calibrate`,
    `calibrate_folder.py`): how names are read, the peak, the line and its weights, LOD
    and LOQ from blanks or s_y/x (ICH Q2(R1)), linear range and residuals, lack of fit,
    standard addition, the manifest, a worked example and the sources; and a predicted
    LOD from a simulation (`api.predict_lod`, 16.8): the LOD, LOQ and linear range a model,
    technique and potentiostat noise would give before measuring, and its spread with N.

## For contributors

- One Markdown file per chapter, named `NN_<topic>.md` (`04_mechanism_files.md`), in
  English, linked from the list above; replace its *To be written* line with the link and
  a one-line summary. `tests/test_manual.py` checks that every chapter file is linked
  here and that every link resolves.
- Every ```` ```yaml ```` block is read by `tests/test_manual.py` with the app's own reader.
  Its first line is a marker comment:
  - `# manual: mechanism`: the block must load and validate;
  - `# manual: mechanism error: <message>`: it must fail, with an error containing
    `<message>` (quote the app's message there and in the text).

  Readers: `mechanism` (mechanism file or the `mechanism:` of a fit.yaml), `mixed`
  (mixed-model file), `fit` (fit.yaml), `session` (session file, as *Load a session*
  reads it). A yaml block without a marker fails the test. Output that is not a file
  (scheme lines, messages, file headers) goes in ```` ```text ```` blocks, which are not
  read.
- Every claim is checked against the code on `main`; when the code and the plan differ,
  the code wins.
