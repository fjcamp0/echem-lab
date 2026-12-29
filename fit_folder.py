"""
fit_folder.py — fit every file in a folder with a config exported from the app.

Thin launcher for echemlab.batch. It sits next to the echemlab package so it runs
without relying on an installed entry point (on macOS, a .venv under a synced
Documents folder can carry the "hidden" flag, and Python then skips the .pth file an
editable install depends on).

Run, from this folder:
    uv run python fit_folder.py --data-dir <folder with curves> --config fit.yaml
Outputs go to <data-dir>/echem-lab_fits/<UTC time>/ unless --out is given.
"""

import sys

from echemlab.batch import main

if __name__ == "__main__":
    sys.exit(main())
