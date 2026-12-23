"""Shared paths for mxx lwemodel cross-checks against SigabaNeoStd."""
from __future__ import annotations

import sys
from pathlib import Path

MXX_ROOT = Path(__file__).resolve().parents[2]
STD_DIR = MXX_ROOT / "std"
REPO = STD_DIR
sys.path.insert(0, str(MXX_ROOT / "lwemodel"))
