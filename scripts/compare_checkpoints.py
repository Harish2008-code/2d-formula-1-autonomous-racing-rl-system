#!/usr/bin/env python3
"""Compare checkpoints on the held-out Yas Marina circuit (read-only: writes no output files)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from f1_racing_rl.config import CHECKPOINTS_DIR, RLConfig
from f1_racing_rl.data.dataset import load_test_track
from f1_racing_rl.rl.evaluator import evaluate_policy_on_track
from f1_racing_rl.rl.networks import AsymmetricActorCritic


def _fmt(v) -> str:
    return f"{v:8.3f}" if v is not None else "     DNF"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "checkpoints",
        nargs="*",
        type=Path,
        default=[
            CHECKPOINTS_DIR / "expert_guided_ppo_best.pt",
            CHECKPOINTS_DIR / "reward_v2_ppo_best.pt",
        ],
    )
    args = parser.parse_args()

    cfg = RLConfig()
    yas = load_test_track()
    m = yas.metadata
    print(f"Yas Marina | Verstappen best {m['best_lap_s']:.3f}s | mean5 {m['mean_top5_lap_s']:.3f}s\n")
    print(
        f"{'checkpoint':38s} {'lap':>8s} {'S1':>8s} {'S2':>8s} {'S3':>8s} {'pace%':>7s} {'prog%':>6s}"
        f" | {'train21 comp':>12s} {'train21 pace':>12s}"
    )

    paths = []
    for p in args.checkpoints:
        # A folder (e.g. checkpoints/<run>_snapshots) expands to every checkpoint inside it
        paths.extend(sorted(p.glob("*.pt")) if p.is_dir() else [p])

    for path in paths:
        if not path.exists():
            print(f"{path.name:38s} (not found)")
            continue
        model = AsymmetricActorCritic(cfg)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()
        r = evaluate_policy_on_track(model, yas, record_trajectory=False)
        tm = ckpt.get("train_21_metrics") or {}
        train_txt = (
            f" | {tm['completion_rate']*100:11.1f}% {tm['mean_pace_pct']:11.2f}%" if tm else " |"
        )
        name = f"{path.parent.name}/{path.name}" if path.parent.name.endswith("_snapshots") else path.name
        print(
            f"{name:38s} {_fmt(r['agent_lap_time_s'])} {_fmt(r['agent_sector_1_s'])} "
            f"{_fmt(r['agent_sector_2_s'])} {_fmt(r['agent_sector_3_s'])} "
            f"{r['pace_vs_verstappen_pct']:7.2f} {r['progress_ratio']*100:6.1f}{train_txt}"
        )


if __name__ == "__main__":
    main()
