#!/usr/bin/env python3
"""Build or watch-refresh the static JSON + HTML monitoring site for Nginx.

Usage:
    # One-shot build from runs/drive_stage -> runs/monitor_site
    PYTHONPATH=. .venv/bin/python scripts/build_monitor_site.py

    # Build directly into an Nginx web root (e.g. /var/www/doudizhu-monitor)
    PYTHONPATH=. .venv/bin/python scripts/build_monitor_site.py \
        --runs-dir runs/drive_stage \
        --output-dir /var/www/doudizhu-monitor

    # Continuous watch mode (re-scans local runs every 15s)
    PYTHONPATH=. .venv/bin/python scripts/build_monitor_site.py --watch 15
"""

from __future__ import annotations

import argparse
from pathlib import Path
import time

from marvel.runtime.monitor import (
    DEFAULT_MONITOR_DIR,
    DEFAULT_RUNS_DIR,
    DEFAULT_STATIC_DIR,
    build_monitor_site,
)


def main() -> None:
    parser = argparse.ArgumentParser(description = "Build static JSON + HTML monitor snapshots for Nginx.")
    parser.add_argument("--runs-dir", type = Path, default = DEFAULT_RUNS_DIR, help = "Directory containing experiment folders.")
    parser.add_argument("--output-dir", type = Path, default = DEFAULT_MONITOR_DIR, help = "Static web root output directory.")
    parser.add_argument("--static-dir", type = Path, default = DEFAULT_STATIC_DIR, help = "Source directory holding index.html.")
    parser.add_argument("--max-points", type = int, default = 1500, help = "Max points per chart series after downsampling.")
    parser.add_argument("--watch", type = float, default = 0.0, help = "If > 0, refresh continuously every N seconds.")
    args = parser.parse_args()

    def _run_once() -> None:
        idx = build_monitor_site(
            runs_dir = args.runs_dir,
            output_dir = args.output_dir,
            static_dir = args.static_dir,
            max_points = args.max_points,
        )
        print(
            f"[Monitor] Built static site in {args.output_dir} "
            f"({idx['experiment_count']} experiment(s), active={idx['active_experiment_id']})",
            flush = True,
        )

    _run_once()
    if args.watch and args.watch > 0:
        interval = max(2.0, float(args.watch))
        try:
            while True:
                time.sleep(interval)
                _run_once()
        except KeyboardInterrupt:
            print("[Monitor] Watch stopped.")


if __name__ == "__main__":
    main()
