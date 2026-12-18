#!/usr/bin/env python3
"""Step 1: Collect and process Max Verstappen's 2023 telemetry (22 circuits x 5 laps = 110 laps)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from f1_racing_rl.data.collector import TelemetryCollector
from f1_racing_rl.data.telemetry import process_all_circuits


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Collect & process Max Verstappen 2023 F1 telemetry (110 valid fastest race laps)."
    )
    parser.add_argument("--force-refresh", action="store_true", help="Re-download raw OpenF1 telemetry")
    args = parser.parse_args()

    print("=== Phase 1: Collecting 2023 Season Raw Telemetry (22 Completed Circuits, 110 Laps) ===")
    collector = TelemetryCollector()
    collector.collect_all_2023(force_refresh=args.force_refresh, verbose=True)

    print("\n=== Phase 2: Building Splines, Asymmetric FIA Track Boundaries & Expert Profiles ===")
    manifest = process_all_circuits(verbose=True)
    print(f"\nDone! Processed {len(manifest)} circuits ({len(manifest) * 5} expert laps).")


if __name__ == "__main__":
    main()
