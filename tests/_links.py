"""Links for the tests of the link policy, made only where the OS lets this account make them.

Windows refuses a symbolic link to an account without Developer Mode or administrator
rights (WinError 1314, ERROR_PRIVILEGE_NOT_HELD). A test that needs one skips there,
by asking the OS, not by the platform's name: on a Windows machine that allows links the
tests run as on macOS and Linux, where nothing here changes. A directory junction needs no
privilege, so Windows' own kind of folder link is tested there instead
(test_api_limits.py, the junction test).
"""

from __future__ import annotations

from pathlib import Path

import pytest

ERROR_PRIVILEGE_NOT_HELD = 1314


def try_symlink(link: Path, target: Path, target_is_directory: bool = False) -> bool:
    """Make `link` a symbolic link to `target`; False if the OS refuses this account the
    privilege. Any other failure is raised."""
    try:
        link.symlink_to(target, target_is_directory)
    except OSError as exc:
        if getattr(exc, "winerror", None) == ERROR_PRIVILEGE_NOT_HELD:
            return False
        raise
    return True


def symlink_or_skip(link: Path, target: Path, target_is_directory: bool = False) -> None:
    """Make `link` a symbolic link to `target`, or skip the test where try_symlink can't."""
    if not try_symlink(link, target, target_is_directory):
        pytest.skip("this account may not make symbolic links (WinError 1314)")
