#!/usr/bin/env python3
"""Step 4: Run live 2D Pygame Formula 1 simulation or export replay GIF, HTML viewer, and figures."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from f1_racing_rl.config import (
    CHECKPOINTS_DIR,
    CIRCUIT_BY_ID,
    PROCESSED_DATA_DIR,
    RLConfig,
)
from f1_racing_rl.data.dataset import _load_track_by_spec, load_test_track
from f1_racing_rl.rl.networks import AsymmetricActorCritic
from f1_racing_rl.viz.html_viewer import export_interactive_html_viewer
from f1_racing_rl.viz.plots import generate_all_figures
from f1_racing_rl.viz.pygame_sim import PygameF1Simulator


def main() -> None:
    parser = argparse.ArgumentParser(
        description="2D Formula 1 Autonomous RL Simulator & Visualization Exporter"
    )
    parser.add_argument(
        "--circuit",
        type=str,
        default="yas_marina",
        help="Circuit ID to simulate (default: unseen test circuit 'yas_marina')",
    )
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=CHECKPOINTS_DIR / "reward_v3_finetune_best.pt",
        help="Trained RL checkpoint path",
    )
    parser.add_argument(
        "--full-track",
        action="store_true",
        help="Start in full-circuit overview camera mode instead of follow-cam",
    )
    parser.add_argument(
        "--export-gif",
        type=Path,
        default=None,
        help="Headless mode: export full lap replay to animated GIF path",
    )
    parser.add_argument(
        "--export-html",
        action="store_true",
        help="Export standalone interactive HTML5 2D simulation viewer",
    )
    parser.add_argument(
        "--generate-plots",
        action="store_true",
        help="Regenerate all 5 publication telemetry & benchmark figures",
    )
    args = parser.parse_args()

    if args.circuit not in CIRCUIT_BY_ID:
        raise ValueError(
            f"Unknown circuit '{args.circuit}'. Valid IDs: {list(CIRCUIT_BY_ID.keys())}"
        )

    track = _load_track_by_spec(CIRCUIT_BY_ID[args.circuit])
    model = AsymmetricActorCritic(RLConfig())
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    if args.generate_plots:
        paths = generate_all_figures()
        for p in paths:
            print(f"Saved figure: {p}")

    if args.export_html:
        html_path = export_interactive_html_viewer(load_test_track())
        print(f"Saved interactive HTML5 simulator: {html_path}")

    if args.export_gif is not None:
        sim = PygameF1Simulator(track=track, policy=model, headless=True)
        sim.follow_cam = not args.full_track
        out = sim.export_gif(args.export_gif, frame_stride=8, fps=15)
        print(f"Saved animated 2D simulation GIF: {out}")
        return

    if not args.export_html and not args.generate_plots:
        print(
            "Controls: [SPACE] Pause  [L] LiDAR Rays  [G] Verstappen Ghost  "
            "[R] Toggle Hidden Raceline  [C] Follow/Full Cam  [Q/ESC] Quit"
        )
        sim = PygameF1Simulator(track=track, policy=model, headless=False)
        sim.follow_cam = not args.full_track
        sim.run_interactive()


if __name__ == "__main__":
    main()
