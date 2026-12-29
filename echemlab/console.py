"""Console output for the command-line tools that never fails on a narrow code page.

On Windows a redirected stdout or stderr (`> log.txt`, a pipe, `Tee-Object`) is encoded with
the ANSI code page (cp1252 on a Spanish or English system), which has no σ, ⁻, ≥, μ (U+03BC)
or Δ. A progress line naming such a file, or a report with σ, raised UnicodeEncodeError and
stopped fit_folder.py after its fits, and made calibrate_folder.py exit 1 after writing its
results.

utf8_stdio() re-encodes both streams as UTF-8, what macOS and Linux already use: a log
written by cmd.exe holds the same text on every system. Windows PowerShell re-encodes
redirected output with the console code page, so there σ can still show garbled (manual
9.8), but nothing stops. An interactive Windows console is left alone: Python writes it
through the wide-character API and already reports UTF-8 (not with
PYTHONLEGACYWINDOWSSTDIO set, where it would be re-encoded too).
"""

from __future__ import annotations

import sys


def utf8_stdio() -> None:
    """Switch sys.stdout and sys.stderr to UTF-8 if they use another encoding."""
    for stream in (sys.stdout, sys.stderr):
        encoding = (getattr(stream, "encoding", None) or "").lower().replace("-", "")
        if encoding != "utf8" and hasattr(stream, "reconfigure"):
            # errors="replace": a lone surrogate (an undecodable file name) prints as "?"
            # instead of stopping the run; UTF-8 encodes every other character
            stream.reconfigure(encoding="utf-8", errors="replace")
