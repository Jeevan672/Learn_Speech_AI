"""Offline verification of documentation citations and diagram external links."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_offline_reference_audit_passes() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "verify_references.py"), "--offline"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"verify_references failed:\n{proc.stdout}\n{proc.stderr}"
