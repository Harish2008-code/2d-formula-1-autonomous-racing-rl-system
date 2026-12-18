#!/usr/bin/env python3
"""Step 3: Zero-shot evaluation on unseen Yas Marina Circuit (Abu Dhabi) & 22-circuit benchmark."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path
from typing import Any, Dict

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from f1_racing_rl.config import CHECKPOINTS_DIR, OUTPUTS_DIR, RLConfig
from f1_racing_rl.data.dataset import load_all_tracks_readonly, load_test_track
from f1_racing_rl.rl.evaluator import (
    evaluate_multi_spawn_generalization,
    evaluate_policy_on_track,
)
from f1_racing_rl.rl.networks import AsymmetricActorCritic


def _load_model(ckpt_path: Path, cfg: RLConfig) -> AsymmetricActorCritic:
    model = AsymmetricActorCritic(cfg)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model


FLAGSHIP_LABEL = "Reward-v3 Fine-tuned PPO (RL Agent)"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINTS_DIR / "reward_v3_finetune_best.pt",
        help="Flagship checkpoint evaluated on Yas Marina + all 22 circuits",
    )
    args = parser.parse_args()
    OUTPUTS_DIR.mkdir(parents=True, exist_ok=True)
    cfg = RLConfig()

    yas_track = load_test_track()
    print("=" * 82)
    print(f"ZERO-SHOT HELD-OUT EVALUATION: {yas_track.circuit_name} ({yas_track.gp_name})")
    print(
        f"Max Verstappen 2023 Reference (5 Fastest Valid Race Laps): "
        f"Best = {yas_track.metadata['best_lap_s']:.3f}s | "
        f"Mean5 = {yas_track.metadata['mean_top5_lap_s']:.3f}s ± {yas_track.metadata['std_top5_lap_s']:.3f}s"
    )
    print("=" * 82)

    # Compare model progression on unseen Yas Marina
    torch.manual_seed(0)  # fixed random weights so the untrained baseline is reproducible
    models: Dict[str, AsymmetricActorCritic] = {
        "Untrained Policy": AsymmetricActorCritic(cfg),
    }
    if (CHECKPOINTS_DIR / "pure_ppo_best.pt").exists():
        models["Pure PPO (Scratch)"] = _load_model(CHECKPOINTS_DIR / "pure_ppo_best.pt", cfg)
    if (CHECKPOINTS_DIR / "expert_guided_ppo_bc_init.pt").exists():
        models["Warm-Start Only (No RL)"] = _load_model(
            CHECKPOINTS_DIR / "expert_guided_ppo_bc_init.pt", cfg
        )
    if (CHECKPOINTS_DIR / "expert_guided_ppo_best.pt").exists():
        models["Expert-Guided PPO (Before Reward v2-v3)"] = _load_model(
            CHECKPOINTS_DIR / "expert_guided_ppo_best.pt", cfg
        )
    print(f"Flagship checkpoint: {args.checkpoint}")
    flagship = _load_model(args.checkpoint, cfg)
    models[FLAGSHIP_LABEL] = flagship

    ablation_results: Dict[str, Any] = {}
    flagship_traj_eval: Dict[str, Any] = {}

    for label, model in models.items():
        is_flagship = label == FLAGSHIP_LABEL
        res = evaluate_policy_on_track(
            model, yas_track, record_trajectory=is_flagship, max_steps=3400
        )
        if is_flagship:
            flagship_traj_eval = res
        ablation_results[label] = {k: v for k, v in res.items() if k != "trajectory"}

        lt_str = f"{res['agent_lap_time_s']:.3f}s" if res["agent_lap_time_s"] else "DNF"
        delta_str = (
            f"{res['delta_to_mean5_s']:+.3f}s" if res["delta_to_mean5_s"] is not None else "N/A"
        )
        print(
            f"{label:30s} | Completed={str(res['lap_completed']):5s} | "
            f"Prog={res['progress_ratio']*100:5.1f}% | Lap={lt_str:8s} "
            f"(vs VER5: {delta_str:7s}, Pace={res['pace_vs_verstappen_pct']:5.1f}%) | "
            f"SpdCorr={res['speed_correlation']:.3f}"
        )

    # Multi-spawn robustness on unseen Yas Marina (10 starting positions around the circuit)
    multi_spawn = evaluate_multi_spawn_generalization(flagship, yas_track, num_spawns=10)
    print("-" * 82)
    print(
        f"Unseen Yas Marina 10-Spawn Generalization: "
        f"Completion Rate = {multi_spawn['completion_rate']*100:.1f}% ({sum(1 for r in multi_spawn['runs'] if r['lap_completed'])}/10) | "
        f"Mean Lap Time = {multi_spawn['mean_lap_time_s']:.3f}s ± {multi_spawn['std_lap_time_s']:.3f}s"
        if multi_spawn["mean_lap_time_s"]
        else f"Unseen Yas Marina 10-Spawn Generalization: Completion Rate = {multi_spawn['completion_rate']*100:.1f}%"
    )
    if flagship_traj_eval.get("lap_completed"):
        print(
            f"Sector Splits (RL Agent vs Verstappen 5-Lap Mean):\n"
            f"  Sector 1: {flagship_traj_eval['agent_sector_1_s']:.3f}s vs {flagship_traj_eval['verstappen_sector_1_s']:.3f}s\n"
            f"  Sector 2: {flagship_traj_eval['agent_sector_2_s']:.3f}s vs {flagship_traj_eval['verstappen_sector_2_s']:.3f}s\n"
            f"  Sector 3: {flagship_traj_eval['agent_sector_3_s']:.3f}s vs {flagship_traj_eval['verstappen_sector_3_s']:.3f}s\n"
            f"  Full Lap: {flagship_traj_eval['agent_lap_time_s']:.3f}s vs {flagship_traj_eval['verstappen_mean5_lap_s']:.3f}s "
            f"(Verstappen Fastest: {flagship_traj_eval['verstappen_best_lap_s']:.3f}s)"
        )
    print("=" * 82)

    # Save Yas Marina high-rate trajectory for plotting & replay viewers
    if "trajectory" in flagship_traj_eval:
        np.savez_compressed(
            OUTPUTS_DIR / "yas_marina_rl_trajectory.npz",
            **flagship_traj_eval["trajectory"],
        )

    # Full 22-circuit season benchmark
    print("\n=== Full 2023 Season Benchmark (21 Training Circuits + 1 Unseen Test Circuit) ===")
    all_tracks = load_all_tracks_readonly()
    season_rows = []
    for cid, tr in all_tracks.items():
        r = evaluate_policy_on_track(flagship, tr, record_trajectory=False, max_steps=3400)
        season_rows.append(r)
        split = "TEST*" if tr.is_test else "TRAIN"
        lt_s = f"{r['agent_lap_time_s']:.3f}s" if r["agent_lap_time_s"] else "DNF"
        print(
            f"[R{tr.metadata['round_number']:02d}] {split:5s} | {tr.gp_name:25s} | "
            f"RL={lt_s:8s} | VER_Best={r['verstappen_best_lap_s']:7.3f}s | "
            f"VER_Mean5={r['verstappen_mean5_lap_s']:7.3f}s | "
            f"Pace={r['pace_vs_verstappen_pct']:5.1f}% | SpdCorr={r['speed_correlation']:.3f}"
        )

    # Export CSV benchmark table
    csv_path = OUTPUTS_DIR / "all_22_circuits_benchmark.csv"
    fieldnames = [
        "circuit_id",
        "gp_name",
        "is_test",
        "lap_completed",
        "agent_lap_time_s",
        "verstappen_best_lap_s",
        "verstappen_mean5_lap_s",
        "delta_to_mean5_s",
        "pace_vs_verstappen_pct",
        "speed_rmse_kmh",
        "speed_correlation",
        "emergent_raceline_mae_m",
        "min_wall_clearance_m",
        "top_speed_kmh",
        "peak_lat_g",
        "peak_brake_g",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for row in season_rows:
            writer.writerow({k: row.get(k) for k in fieldnames})

    train_rows = [r for r in season_rows if not r["is_test"]]
    summary = {
        "flagship_checkpoint": args.checkpoint.name,
        "yas_marina_zero_shot": {k: v for k, v in flagship_traj_eval.items() if k != "trajectory"},
        "yas_marina_ablation": ablation_results,
        "yas_marina_10_spawn_robustness": {
            k: v for k, v in multi_spawn.items() if k != "runs"
        },
        "train_21_summary": {
            "completion_rate": float(np.mean([1.0 if r["lap_completed"] else 0.0 for r in train_rows])),
            "mean_pace_vs_verstappen_pct": float(
                np.mean([r["pace_vs_verstappen_pct"] for r in train_rows if r["lap_completed"]])
            ),
            "mean_speed_correlation": float(np.mean([r["speed_correlation"] for r in train_rows])),
            "mean_emergent_raceline_mae_m": float(
                np.mean([r["emergent_raceline_mae_m"] for r in train_rows])
            ),
        },
        "season_22_circuits": season_rows,
    }
    with open(OUTPUTS_DIR / "evaluation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print(f"\nSaved evaluation summary to {OUTPUTS_DIR / 'evaluation_summary.json'}")
    print(f"Saved 22-circuit CSV table to {csv_path}")


if __name__ == "__main__":
    main()
