#!/usr/bin/env python3
"""Step 2: Train sensor-only F1 RL agent on 21 circuits (Yas Marina strictly held out for test)."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from f1_racing_rl.config import CHECKPOINTS_DIR, RLConfig, TEST_CIRCUIT_ID
from f1_racing_rl.data.dataset import load_training_tracks
from f1_racing_rl.rl.ppo import PPOTrainer


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Train 2D Formula 1 RL agent on 21 circuits (excluding Yas Marina)."
    )
    parser.add_argument("--timesteps", type=int, default=614_400, help="PPO timesteps for flagship agent")
    parser.add_argument("--baseline-timesteps", type=int, default=204_800, help="PPO timesteps for pure-RL baseline")
    parser.add_argument("--bc-epochs", type=int, default=32, help="Warm-start epochs on 105 training laps")
    parser.add_argument("--skip-baseline", action="store_true", help="Skip pure-PPO from-scratch baseline run")
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help="Fine-tune from an existing checkpoint (skips the supervised warm-start phase)",
    )
    parser.add_argument(
        "--log-std",
        type=float,
        default=None,
        help="Override PPO exploration log-std (e.g. -1.9 for fine-tuning near the grip limit)",
    )
    parser.add_argument(
        "--run-name",
        type=str,
        default="expert_guided_ppo",
        help="Checkpoint/log name prefix (use a new name to avoid overwriting existing models)",
    )
    parser.add_argument("--eval-every", type=int, default=None, help="Evaluate on 21 circuits every N updates")
    parser.add_argument(
        "--save-snapshots",
        action="store_true",
        help="Save a checkpoint at every evaluation into checkpoints/<run-name>_snapshots/",
    )
    parser.add_argument("--actor-lr", type=float, default=None, help="Override actor learning rate")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.set_num_threads(2)

    train_tracks = load_training_tracks()
    print(
        f"Loaded {len(train_tracks)} training circuits ({len(train_tracks) * 5} Verstappen laps). "
        f"Held-out test circuit '{TEST_CIRCUIT_ID}' is strictly isolated."
    )

    cfg = RLConfig()
    trainer = PPOTrainer(train_tracks=train_tracks, rl_cfg=cfg, device="cpu", seed=args.seed)

    if not args.skip_baseline:
        print("\n=== Training Baseline: Pure PPO (From Scratch, Sensor-Only) ===")
        trainer.train_ppo(
            total_timesteps=args.baseline_timesteps,
            use_expert_warmstart=False,
            save_dir=CHECKPOINTS_DIR,
            run_name="pure_ppo",
            verbose=True,
        )

    if args.init_checkpoint is not None:
        print("\n=== Fine-Tuning Flagship Agent: continued PPO from existing checkpoint ===")
        trainer.train_ppo(
            total_timesteps=args.timesteps,
            use_expert_warmstart=False,
            save_dir=CHECKPOINTS_DIR,
            run_name=args.run_name,
            verbose=True,
            init_checkpoint=args.init_checkpoint,
            init_log_std=args.log_std,
            eval_every=args.eval_every,
            save_snapshots=args.save_snapshots,
            actor_lr_override=args.actor_lr,
        )
    else:
        print("\n=== Training Flagship Agent: Expert-Guided PPO (105 Training Laps + PPO RL) ===")
        trainer.train_ppo(
            total_timesteps=args.timesteps,
            use_expert_warmstart=True,
            bc_epochs=args.bc_epochs,
            save_dir=CHECKPOINTS_DIR,
            run_name=args.run_name,
            verbose=True,
        )
    print(f"\nAll checkpoints and training logs saved to: {CHECKPOINTS_DIR}")


if __name__ == "__main__":
    main()
