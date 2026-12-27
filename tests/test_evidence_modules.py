"""Every Python module kept in evidence/ imports against this package.

The two historical scripts there end in `.py.txt`, so they are not modules and are not imported."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytestmark = pytest.mark.unit

EVIDENCE = Path(__file__).resolve().parents[1] / "evidence"


def test_every_evidence_module_imports(monkeypatch):
    paths = sorted(EVIDENCE.rglob("*.py"))
    assert EVIDENCE / "replay_recorded.py" in paths
    for path in paths:
        # Loaded by path, as replay_recorded.py loads its harness.
        spec = importlib.util.spec_from_file_location("evidence_module", path)
        module = importlib.util.module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
