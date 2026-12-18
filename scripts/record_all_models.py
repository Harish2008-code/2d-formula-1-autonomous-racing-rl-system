#!/usr/bin/env python3
"""Record a real-time MP4 (20 fps = sim control rate, every step rendered) for every checkpoint.

Requires ffmpeg on PATH.

Usage:
    python scripts/record_all_models.py                      # 8 main checkpoints -> outputs/model_recordings/
    python scripts/record_all_models.py --include-snapshots  # also every upd*.pt snapshot
    python scripts/record_all_models.py --checkpoints checkpoints/reward_v3_finetune_best.pt
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from f1_racing_rl.config import CHECKPOINTS_DIR, CIRCUIT_BY_ID, RLConfig
from f1_racing_rl.data.dataset import _load_track_by_spec
from f1_racing_rl.env.f1_env import F1RacingEnv
from f1_racing_rl.rl.networks import AsymmetricActorCritic
from f1_racing_rl.viz.pygame_sim import PygameF1Simulator

MAIN_CHECKPOINTS = [
    "pure_ppo_best.pt",
    "expert_guided_ppo_bc_init.pt",
    "expert_guided_ppo_best.pt",
    "reward_v2_ppo_bc_init.pt",
    "reward_v2_ppo_best.pt",
    "reward_v2_finetune_best.pt",
    "reward_v3_finetune_best.pt",
]


def record_mp4(sim: PygameF1Simulator, track, out: Path, title: str, fps: int = 20) -> dict:
    """Run one lap with the policy, render EVERY control step (dt=0.05s) and pipe frames to ffmpeg."""
    env = F1RacingEnv(track, random_start=False, max_laps=1, max_episode_steps=3400)
    obs, info = env.reset(options={"eval_start": True})
    trail = [(env.x, env.y)]
    font = ImageFont.load_default(size=22)
    proc = None
    steps, done = 0, False
    while not done:
        act = sim.policy.act_deterministic(obs)
        obs, _, term, trunc, info = env.step(act)
        trail.append((env.x, env.y))
        rgb = np.ascontiguousarray(sim.render_frame(env, info, trail))
        h, w = rgb.shape[:2]
        h2, w2 = h - h % 2, w - w % 2
        rgb = rgb[:h2, :w2]
        img = Image.fromarray(rgb)
        ImageDraw.Draw(img).text((12, h2 - 34), title, fill=(255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0))
        if proc is None:
            proc = subprocess.Popen(
                ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{w2}x{h2}",
                 "-r", str(fps), "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "20",
                 "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out)],
                stdin=subprocess.PIPE,
            )
        proc.stdin.write(np.asarray(img).tobytes())
        steps += 1
        done = term or trunc
    proc.stdin.close()
    proc.wait()
    sim.pygame.quit()
    return {"steps": steps, "seconds": steps * 0.05}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--circuit", default="yas_marina")
    parser.add_argument("--checkpoints", nargs="*", type=Path, default=None, help="Specific .pt files (default: main set)")
    parser.add_argument("--include-snapshots", action="store_true", help="Also record every *_snapshots/upd*.pt")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "outputs" / "model_recordings")
    parser.add_argument("--full-track", action="store_true", help="Overview camera instead of follow-cam")
    args = parser.parse_args()
    if shutil.which("ffmpeg") is None:
        sys.exit("ffmpeg not found on PATH")

    if args.checkpoints:
        paths = list(args.checkpoints)
    else:
        paths = [CHECKPOINTS_DIR / n for n in MAIN_CHECKPOINTS]
        if args.include_snapshots:
            for d in sorted(CHECKPOINTS_DIR.glob("*_snapshots")):
                paths.extend(sorted(d.glob("*.pt")))

    track = _load_track_by_spec(CIRCUIT_BY_ID[args.circuit])
    cfg = RLConfig()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    for path in paths:
        if not path.exists():
            print(f"[skip] not found: {path}")
            continue
        rel = path.relative_to(CHECKPOINTS_DIR) if path.is_relative_to(CHECKPOINTS_DIR) else Path(path.name)
        name = "__".join(rel.with_suffix("").parts)
        out = args.out_dir / f"{name}__{args.circuit}.mp4"

        model = AsymmetricActorCritic(cfg)
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        t0 = time.time()
        sim = PygameF1Simulator(track=track, policy=model, headless=True)
        sim.follow_cam = not args.full_track
        r = record_mp4(sim, track, out, f"{name}  |  {args.circuit}")
        print(f"[done] {name:45s} video {r['seconds']:6.1f}s  (render {time.time() - t0:5.1f}s) -> {out.name}", flush=True)


if __name__ == "__main__":
    main()
