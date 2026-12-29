"""
calibrate_folder.py — a calibration line, or a standard addition, from a folder of DPV,
SWV or CV exports.

Thin launcher for echemlab.calibrate.main, beside the package like fit_folder.py. Each
file's concentration is read from its name ('DA_10uM_r1.txt', 'c=0.5mM.txt'; 'blank_1.txt'
or 0 is a blank); the peak by the library's readers; the line, LOD, LOQ, linear range,
lack of fit (and c_x for a standard addition) by echemlab.calibrate. Reading is bounded
(manual 14.11): a budget passed is refused with LimitError and nothing is written.

Run, from this folder:
    uv run python calibrate_folder.py --data-dir <folder> --technique DPV [--area-cm2 0.0707]
Outputs go to <data-dir>/echem-lab_calibration/<UTC time>/ unless --out is given:
    results.csv        one row per file (concentration, role, E_p, i_p, residual, status)
    calibration.json   the manifest (atomic; base names and SHA-256 of every file)
"""

import sys

from echemlab.calibrate import main

if __name__ == "__main__":
    sys.exit(main())
