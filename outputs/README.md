# Outputs — Sensor-Only RL Agent on Yas Marina (held-out test circuit)

**Main model: `reward_v3_finetune_best.pt`** — the best checkpoint, trained with reward v3 fine-tuning.

▶ **Main result video (real time, 85.7 s):** [`model_recordings/reward_v3_finetune_best__yas_marina.mp4`](model_recordings/reward_v3_finetune_best__yas_marina.mp4)

| Metric (Yas Marina, never seen in training) | `reward_v3_finetune_best` |
|---|---|
| Lap time | **85.614 s** |
| Sector 1 / 2 / 3 | 18.029 s / 35.867 s / 31.718 s |
| Pace vs. Verstappen 5-lap mean (87.553 s) | **102.27 %** |
| Track progress | 100 % (lap completed); 10/10 random-spawn laps completed (86.050 s ± 0.400 s) |
| Verstappen best race lap (86.993 s) | beaten by 1.4 s |

## All recorded models

Each video is one deterministic lap on Yas Marina, rendered at 20 fps (one frame per 0.05 s control step, so it plays in real time) with the 21-beam LiDAR, throttle/brake and HUD visible.

| Video (`model_recordings/`) | Lap (s) | S1 | S2 | S3 | Pace % | Progress % |
|---|---:|---:|---:|---:|---:|---:|
| **`reward_v3_finetune_best`** (main) | **85.614** | 18.029 | 35.867 | 31.718 | **102.27** | 100.0 |
| `expert_guided_ppo_best` | 87.811 | 18.231 | 36.638 | 32.942 | 99.71 | 100.0 |
| `reward_v2_finetune_best` | 87.811 | 18.231 | 36.638 | 32.942 | 99.71 | 100.0 |
| `reward_v2_ppo_best` | 90.519 | 19.035 | 37.631 | 33.853 | 96.72 | 100.0 |
| `pure_ppo_best` (no expert) | 100.909 | 22.289 | 40.613 | 38.008 | 86.76 | 100.0 |
| `expert_guided_ppo_bc_init` | DNF | 20.660 | — | — | — | 26.6 |
| `reward_v2_ppo_bc_init` | DNF | 20.660 | — | — | — | 26.6 |

Notes:
- `*_bc_init` = behaviour-cloning start point before any PPO training; it does not finish the lap (DNF at ~26.6 %).
- `expert_guided_ppo_best` and `reward_v2_finetune_best` produce identical laps.
- Pace % = Verstappen 5-lap mean / agent lap time; above 100 % means faster than his mean.

## Other files (all generated from `reward_v3_finetune_best`)

| Path | Description |
|---|---|
| `all_22_circuits_benchmark.csv` | Per-circuit benchmark: 22/22 laps completed, mean pace 104.6 % of Verstappen on the 21 training circuits |
| `evaluation_summary.json` | Yas Marina zero-shot result, model ablation, 10-spawn robustness (10/10 completed, 86.050 s ± 0.400 s), full season table |
| `figures/01_2023_season_22_circuits_atlas.png` | All 22 circuits coloured by Verstappen speed telemetry (data only, no model) |
| `figures/02_lidar_and_sensor_architecture.png` | 21-beam LiDAR geometry and sensor-only architecture |
| `figures/03_rl_training_progression.png` | Reward-v3 fine-tune training curves, critic value loss, Yas Marina ablation |
| `figures/04_yas_marina_zero_shot_telemetry.png` | Yas Marina lap vs. Verstappen: trajectory, speed, throttle/brake, sectors, racing line, G-G |
| `figures/05_season_22_circuits_benchmark.png` | 22-circuit lap time and pace benchmark |
| `interactive_yas_marina_sim.html` | Standalone interactive HTML5 replay of the reward v3 lap |
| `yas_marina_rl_trajectory.npz` | Recorded reward v3 trajectory on Yas Marina |

## Reproduce

```bash
python scripts/evaluate_yas_marina.py                                          # CSV + JSON (default: reward_v3_finetune_best)
python scripts/simulate_2d.py --generate-plots --export-html                     # figures + HTML viewer
python scripts/compare_checkpoints.py checkpoints/reward_v3_finetune_best.pt   # quick metrics
python scripts/record_all_models.py                                            # videos (needs ffmpeg)
python scripts/simulate_2d.py --circuit yas_marina --checkpoint checkpoints/reward_v3_finetune_best.pt  # live window
```
