#!/usr/bin/env python3
"""Backward-compatible wrapper around scripts/compshare_ctl.py (defaults to 'stop')."""

from __future__ import annotations

from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compshare_ctl import main

if __name__ == "__main__":
    raise SystemExit(main(default_action = "stop"))
