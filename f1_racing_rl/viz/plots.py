"""Publication-quality F1 telemetry, LiDAR geometry, RL training, and Yas Marina generalization plots."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Dict, List

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.gridspec import GridSpec
import numpy as np

from f1_racing_rl.config import (
    CHECKPOINTS_DIR,
    CIRCUITS_2023,
    FIGURES_DIR,
    LidarConfig,
    OUTPUTS_DIR,
)
from f1_racing_rl.data.dataset import load_all_tracks_readonly, load_test_track
from f1_racing_rl.env.lidar import LidarSensor2D
from f1_racing_rl.env.track import Track2D

BG_DARK = "#0b0f19"
PANEL_BG = "#131a2a"
GRID_COL = "#26324d"
TEXT_COL = "#e8edf7"
MUTED_COL = "#94a3b8"
VER_BLUE = "#38bdf8"
RL_RED = "#f43f5e"
ACCENT_GOLD = "#fbbf24"
ACCENT_GREEN = "#22c55e"


def _apply_f1_theme() -> None:
    plt.rcParams.update(
        {
            "figure.facecolor": BG_DARK,
            "axes.facecolor": PANEL_BG,
            "axes.edgecolor": GRID_COL,
            "axes.labelcolor": TEXT_COL,
            "text.color": TEXT_COL,
            "xtick.color": MUTED_COL,
            "ytick.color": MUTED_COL,
            "grid.color": GRID_COL,
            "grid.alpha": 0.45,
            "font.size": 10,
            "axes.titlesize": 11,
            "axes.titleweight": "bold",
        }
    )


def plot_22_circuits_atlas(
    tracks: Dict[str, Track2D], out_path: Path = FIGURES_DIR / "01_2023_season_22_circuits_atlas.png"
) -> Path:
    """Render all 22 completed 2023 F1 circuits with boundaries & Verstappen speed-colored racing line."""
    _apply_f1_theme()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(4, 6, figsize=(22, 14.5), dpi=180)
    fig.subplots_adjust(hspace=0.34, wspace=0.18, top=0.90, bottom=0.05, left=0.03, right=0.97)
    fig.suptitle(
        "2023 Formula 1 Season — All 22 Completed Circuits & Max Verstappen Top-5 Race Lap Telemetry (110 Laps)",
        fontsize=16,
        fontweight="bold",
        color=TEXT_COL,
        y=0.965,
    )
    fig.text(
        0.5,
        0.932,
        "21 Circuits Used for Sensor-Only RL Training (105 Expert Laps)  |  R22 Yas Marina Reserved Strictly for Unseen Generalization Testing (5 Expert Laps)",
        ha="center",
        fontsize=11,
        color=ACCENT_GOLD,
    )

    flat_axes = axes.flatten()
    norm = plt.Normalize(60.0, 340.0)

    for idx, spec in enumerate(CIRCUITS_2023):
        ax = flat_axes[idx]
        tr = tracks[spec.circuit_id]

        # Plot track boundaries
        lx = np.append(tr.left_x, tr.left_x[0])
        ly = np.append(tr.left_y, tr.left_y[0])
        rx = np.append(tr.right_x, tr.right_x[0])
        ry = np.append(tr.right_y, tr.right_y[0])
        ax.plot(lx, ly, color="#64748b", lw=0.9, alpha=0.85)
        ax.plot(rx, ry, color="#64748b", lw=0.9, alpha=0.85)

        # Speed-colored racing line
        pts = np.column_stack([np.append(tr.race_x, tr.race_x[0]), np.append(tr.race_y, tr.race_y[0])]).reshape(-1, 1, 2)
        segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
        spd_kmh = tr.expert_v_best * 3.6
        lc = LineCollection(segs, cmap="plasma", norm=norm, linewidths=2.0)
        lc.set_array(spd_kmh)
        ax.add_collection(lc)

        # Start/finish dot
        ax.scatter([tr.race_x[0]], [tr.race_y[0]], color="#ffffff", s=18, zorder=5)

        ax.set_aspect("equal", adjustable="datalim")
        ax.set_xticks([])
        ax.set_yticks([])

        if spec.is_test:
            for spine in ax.spines.values():
                spine.set_edgecolor(ACCENT_GOLD)
                spine.set_linewidth(2.4)
            tag = f"R{spec.round_number:02d} • {spec.gp_name.replace(' Grand Prix', ' GP')} [TEST]"
            t_col = ACCENT_GOLD
        else:
            tag = f"R{spec.round_number:02d} • {spec.gp_name.replace(' Grand Prix', ' GP')}"
            t_col = TEXT_COL

        ax.set_title(tag, fontsize=9.5, color=t_col, pad=5)
        ax.text(
            0.5,
            -0.09,
            f"Best: {tr.metadata['best_lap_s']:.3f}s | {tr.metadata['official_length_m']/1000:.2f} km",
            transform=ax.transAxes,
            ha="center",
            fontsize=8.0,
            color=MUTED_COL,
        )

    # Use last two grid cells for colorbar & dataset summary card
    for extra_ax in flat_axes[22:]:
        extra_ax.set_facecolor(PANEL_BG)
        extra_ax.set_xticks([])
        extra_ax.set_yticks([])

    cax = flat_axes[22]
    cax.axis("off")
    cbar_ax = fig.add_axes([0.69, 0.13, 0.12, 0.022])
    sm = plt.cm.ScalarMappable(cmap="plasma", norm=norm)
    sm.set_array([])
    cbar = fig.colorbar(sm, cax=cbar_ax, orientation="horizontal")
    cbar.set_label("Verstappen Lap Speed (km/h)", color=TEXT_COL, fontsize=9)
    cbar.ax.xaxis.set_tick_params(color=MUTED_COL, labelcolor=MUTED_COL, labelsize=8)

    info_ax = flat_axes[23]
    info_ax.axis("off")
    summary_txt = (
        "DATASET SUMMARY\n"
        "─────────────────────\n"
        "• Season: 2023 FIA F1\n"
        "• Driver: Max Verstappen (#1)\n"
        "• Completed Circuits: 22\n"
        "  (Imola cancelled)\n"
        "• Valid Race Laps: 110\n"
        "  (5 fastest/circuit)\n"
        "• Train Split: 21 circuits\n"
        "  (105 laps)\n"
        "• Unseen Test: Yas Marina\n"
        "  (5 laps, strictly isolated)"
    )
    info_ax.text(
        0.05,
        0.95,
        summary_txt,
        transform=info_ax.transAxes,
        va="top",
        ha="left",
        fontsize=8.8,
        family="monospace",
        color=TEXT_COL,
        bbox=dict(boxstyle="round,pad=0.5", facecolor="#172036", edgecolor=ACCENT_GOLD, lw=1.2),
    )

    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_lidar_and_sensor_demo(
    yas_track: Track2D,
    traj_npz_path: Path = OUTPUTS_DIR / "yas_marina_rl_trajectory.npz",
    out_path: Path = FIGURES_DIR / "02_lidar_and_sensor_architecture.png",
) -> Path:
    """Visualize the 21-beam 2D LiDAR raycasting and strictly ego-centric 53-D sensor vector."""
    _apply_f1_theme()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    traj = np.load(traj_npz_path)
    lidar = LidarSensor2D(LidarConfig())

    # Pick an exciting corner approach frame on Yas Marina (Turn 6/7 chicane entry -> long straight)
    step_idx = min(375, len(traj["x"]) - 1)
    cx = float(traj["x"][step_idx])
    cy = float(traj["y"][step_idx])
    cpsi = float(traj["psi"][step_idx])
    c_station, _, _, _, _, _ = yas_track.project(cx, cy, -1)
    ranges, hits = lidar.scan(yas_track, cx, cy, cpsi, c_station)

    fig = plt.figure(figsize=(18, 7.8), dpi=180)
    gs = GridSpec(1, 2, width_ratios=[1.25, 1.0], wspace=0.22, left=0.05, right=0.97, top=0.88, bottom=0.10)
    fig.suptitle(
        "2D Formula 1 Car Equipped with 21-Beam LiDAR & Strictly Ego-Centric Sensor Observation (Zero Racing-Line Exposure)",
        fontsize=14,
        fontweight="bold",
        y=0.96,
    )

    # Left panel: Zoomed 2D LiDAR geometry view
    ax0 = fig.add_subplot(gs[0])
    # Fill asphalt ribbon locally
    poly_x = np.concatenate([yas_track.left_x, yas_track.right_x[::-1]])
    poly_y = np.concatenate([yas_track.left_y, yas_track.right_y[::-1]])
    ax0.plot(np.append(yas_track.left_x, yas_track.left_x[0]), np.append(yas_track.left_y, yas_track.left_y[0]), color="#e2e8f0", lw=2.2, label="Track Boundaries (Walls)")
    ax0.plot(np.append(yas_track.right_x, yas_track.right_y[0] * 0 + yas_track.right_x[0]), np.append(yas_track.right_y, yas_track.right_y[0]), color="#e2e8f0", lw=2.2)
    ax0.plot(yas_track.center_x, yas_track.center_y, color="#475569", lw=1.0, ls=":", label="Geometric Track Centerline")
    ax0.plot(yas_track.race_x, yas_track.race_y, color=VER_BLUE, lw=1.6, ls="--", alpha=0.85, label="Verstappen Racing Line (HIDDEN from Agent)")
    ax0.plot(traj["x"][: step_idx + 1], traj["y"][: step_idx + 1], color=RL_RED, lw=2.4, label="RL Agent Driven Path")

    # Draw all 21 LiDAR beams colored by range
    cmap = plt.cm.turbo_r
    for r_idx in range(len(ranges)):
        d = ranges[r_idx]
        col = cmap(np.clip(d / lidar.max_range, 0.0, 1.0))
        ax0.plot([cx, hits[r_idx, 0]], [cy, hits[r_idx, 1]], color=col, lw=1.5, alpha=0.88, zorder=4)
        ax0.scatter([hits[r_idx, 0]], [hits[r_idx, 1]], color=col, s=22, zorder=5)

    # Draw oriented F1 car body rectangle (5.6m x 2.0m)
    L_car, W_car = 5.6, 2.0
    corners_body = np.array([[-L_car/2, -W_car/2], [L_car/2, -W_car/2], [L_car/2, W_car/2], [-L_car/2, W_car/2], [-L_car/2, -W_car/2]])
    rot = np.array([[np.cos(cpsi), -np.sin(cpsi)], [np.sin(cpsi), np.cos(cpsi)]])
    corners_world = corners_body @ rot.T + np.array([cx, cy])
    ax0.fill(corners_world[:, 0], corners_world[:, 1], color=RL_RED, edgecolor="#ffffff", lw=1.5, zorder=6)

    span = 195.0
    ax0.set_xlim(cx - span, cx + span)
    ax0.set_ylim(cy - span * 0.78, cy + span * 0.78)
    ax0.set_aspect("equal")
    ax0.grid(True)
    ax0.set_xlabel("Local Circuit X (m)")
    ax0.set_ylabel("Local Circuit Y (m)")
    ax0.set_title("Onboard 21-Beam LiDAR Raycasting (250 m Lookahead Horizon)")
    ax0.legend(loc="upper right", facecolor="#0f172a", edgecolor=GRID_COL, fontsize=8.5)

    # Right panel: Polar / bar profile of the 21 LiDAR beams + Ego State Telemetry Card
    gs_right = gs[1].subgridspec(2, 1, height_ratios=[1.25, 1.0], hspace=0.32)
    ax_bar = fig.add_subplot(gs_right[0])
    angles = lidar.ray_angles_deg
    bars = ax_bar.bar(
        np.arange(len(angles)),
        ranges,
        color=[cmap(np.clip(d / lidar.max_range, 0.0, 1.0)) for d in ranges],
        edgecolor="#ffffff",
        linewidth=0.5,
    )
    ax_bar.set_xticks(np.arange(len(angles))[::2])
    ax_bar.set_xticklabels([f"{a:+.0f}°" for a in angles[::2]], fontsize=8.5)
    ax_bar.set_ylim(0, lidar.max_range * 1.08)
    ax_bar.set_ylabel("Measured Distance (m)")
    ax_bar.set_xlabel("Body-Relative LiDAR Beam Angle (Right < 0° < Left)")
    ax_bar.set_title("Instantaneous LiDAR Distance Profile Observed by Policy")
    ax_bar.grid(True, axis="y")

    ax_card = fig.add_subplot(gs_right[1])
    ax_card.axis("off")
    spd = float(traj["speed_kmh"][step_idx])
    thr = float(traj["throttle"][step_idx]) * 100.0
    brk = float(traj["brake"][step_idx]) * 100.0
    ax_g = float(traj["ax_g"][step_idx])
    ay_g = float(traj["ay_g"][step_idx])
    gear = int(traj["gear"][step_idx])
    card_text = (
        "53-D SENSOR-ONLY POLICY INPUT (NO COORDINATE LEAKAGE)\n"
        "──────────────────────────────────────────────────────────────\n"
        "• [00..20] LiDAR Distances (21 beams, [-115°, +115°], d / 250m)\n"
        "• [21..41] LiDAR Range-Rates (21 beams, closing speed Δd / Δt)\n"
        "• [42..44] LiDAR Free-Space Angle, Side Balance & Hazard Cone\n"
        f"• [45..52] Onboard IMU & Vehicle State at Frame t={float(traj['t_s'][step_idx]):.2f}s:\n"
        f"    Speed = {spd:6.1f} km/h | Gear = {gear} | Throttle = {thr:5.1f}% | Brake = {brk:5.1f}%\n"
        f"    Longitudinal Accel = {ax_g:+5.2f} g | Lateral Accel = {ay_g:+5.2f} g\n"
        "• EXCLUDED FROM AGENT: (x, y), world heading ψ, s, race_x, race_y"
    )
    ax_card.text(
        0.02,
        0.96,
        card_text,
        transform=ax_card.transAxes,
        va="top",
        ha="left",
        family="monospace",
        fontsize=9.0,
        color=TEXT_COL,
        bbox=dict(boxstyle="round,pad=0.6", facecolor="#172036", edgecolor=VER_BLUE, lw=1.3),
    )

    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_rl_training_curves(
    eval_summary_path: Path = OUTPUTS_DIR / "evaluation_summary.json",
    out_path: Path = FIGURES_DIR / "03_rl_training_progression.png",
) -> Path:
    """Plot 21-circuit RL training curves and unseen Yas Marina ablation comparison."""
    _apply_f1_theme()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(CHECKPOINTS_DIR / "reward_v3_finetune_training_log.json", "r", encoding="utf-8") as f:
        eg_log = json.load(f)
    pure_log = None
    if (CHECKPOINTS_DIR / "pure_ppo_training_log.json").exists():
        with open(CHECKPOINTS_DIR / "pure_ppo_training_log.json", "r", encoding="utf-8") as f:
            pure_log = json.load(f)
    with open(eval_summary_path, "r", encoding="utf-8") as f:
        eval_sum = json.load(f)

    fig, axes = plt.subplots(2, 2, figsize=(16.5, 10.2), dpi=180)
    fig.subplots_adjust(hspace=0.34, wspace=0.42, top=0.90, bottom=0.08, left=0.06, right=0.97)
    fig.suptitle(
        "Reinforcement Learning Training Dynamics (21 Training Circuits) & Unseen Track Ablation",
        fontsize=15,
        fontweight="bold",
        y=0.96,
    )

    eg_hist = eg_log["history"]
    eg_steps = np.array([h["timesteps"] for h in eg_hist]) / 1000.0
    eg_comp = np.array([h["eval_completion_rate"] * 100.0 for h in eg_hist])
    eg_prog = np.array([h["eval_mean_progress"] * 100.0 for h in eg_hist])
    eg_pace = np.array([h["eval_pace_pct"] for h in eg_hist])

    # Panel A: Completion rate across 21 training circuits
    ax = axes[0, 0]
    ax.plot(eg_steps, eg_comp, color=RL_RED, lw=2.5, marker="o", ms=3.5, label="Reward-v3 Fine-tuned PPO (Flagship)")
    if pure_log:
        p_hist = pure_log["history"]
        p_steps = np.array([h["timesteps"] for h in p_hist]) / 1000.0
        p_comp = np.array([h["eval_completion_rate"] * 100.0 for h in p_hist])
        ax.plot(p_steps, p_comp, color=VER_BLUE, lw=2.0, ls="--", label="Pure PPO (From Scratch)")
    ax.axhline(100.0, color=ACCENT_GREEN, lw=1.1, ls=":", label="100% (All 21 Circuits Completed)")
    ax.set_xlabel("Interactive RL Environment Timesteps (×1,000)")
    ax.set_ylabel("21-Circuit Completion Rate (%)")
    ax.set_ylim(-3, 106)
    ax.set_title("A. Multi-Circuit Full-Lap Completion Rate During RL")
    ax.grid(True)
    ax.legend(loc="lower right", facecolor="#0f172a", edgecolor=GRID_COL, fontsize=8.5)

    # Panel B: Mean progress & race pace (% of Verstappen)
    ax = axes[0, 1]
    ax.plot(eg_steps, eg_prog, color=ACCENT_GOLD, lw=2.3, label="Reward-v3 Fine-tune: Mean Track Progress (%)")
    ax.plot(eg_steps, eg_pace, color=ACCENT_GREEN, lw=2.1, ls="-.", label="Reward-v3 Fine-tune: Race Pace (% of VER)")
    if pure_log:
        p_prog = np.array([h["eval_mean_progress"] * 100.0 for h in pure_log["history"]])
        ax.plot(p_steps, p_prog, color=VER_BLUE, lw=1.8, ls="--", label="Pure PPO: Mean Track Progress (%)")
    ax.set_xlabel("Interactive RL Environment Timesteps (×1,000)")
    ax.set_ylabel("Percentage (%)")
    ax.set_ylim(0, 106)
    ax.set_title("B. Circuit Progress & Lap Pace Relative to Verstappen")
    ax.grid(True)
    ax.legend(loc="lower right", facecolor="#0f172a", edgecolor=GRID_COL, fontsize=8.5)

    # Panel C: 105-Lap Sensor Warm-Start Loss
    ax = axes[1, 0]
    if eg_log.get("bc_warmstart"):
        bc_losses = eg_log["bc_warmstart"]["epoch_losses"]
        ax.plot(np.arange(1, len(bc_losses) + 1), bc_losses, color=VER_BLUE, lw=2.4, marker="s", ms=4)
        ax.set_xlabel("Supervised Sensor Warm-Start Epoch (105 Training Laps)")
        ax.set_ylabel("Smooth-L1 Action Loss")
        ax.set_title("C. Phase 1 Sensor-Only Warm-Start Convergence (292k Transitions)")
        ax.grid(True)
    else:
        # Fine-tune runs have no warm-start phase: show the PPO value loss instead
        v_loss = np.array([h["value_loss"] for h in eg_hist])
        k = 10
        v_smooth = np.convolve(v_loss, np.ones(k) / k, mode="valid")
        ax.plot(eg_steps, v_loss, color=VER_BLUE, lw=1.0, alpha=0.35, label="Value Loss (per update)")
        ax.plot(eg_steps[k - 1:], v_smooth, color=VER_BLUE, lw=2.6, label=f"Value Loss ({k}-update moving avg)")
        ax.set_ylabel("Critic Value Loss")
        ax.set_xlabel("Interactive RL Environment Timesteps (×1,000)")
        ax.legend(loc="upper left", facecolor="#0f172a", edgecolor=GRID_COL, fontsize=8.5)
        ax.set_title("C. Reward-v3 Fine-tune Critic Value Loss")
        ax.grid(True)

    # Panel D: Zero-Shot Ablation on Held-Out Yas Marina
    ax = axes[1, 1]
    ablation = eval_sum["yas_marina_ablation"]
    labels = list(ablation.keys())
    progs = [min(100.0, ablation[k]["progress_ratio"] * 100.0) for k in labels]
    colors = ["#64748b", VER_BLUE, ACCENT_GOLD, ACCENT_GREEN, RL_RED][: len(labels)]
    bars = ax.barh(labels, progs, color=colors, edgecolor="#ffffff", height=0.55)
    for bar, k in zip(bars, labels):
        r = ablation[k]
        txt = (
            f"100% COMPLETE ({r['agent_lap_time_s']:.2f}s | {r['pace_vs_verstappen_pct']:.1f}% VER)"
            if r["lap_completed"]
            else f"DNF @ {r['progress_ratio']*100:.1f}%"
        )
        ax.text(min(bar.get_width() + 2.0, 52.0), bar.get_y() + bar.get_height() / 2, txt, va="center", fontsize=8.8, fontweight="bold", color=TEXT_COL)
    ax.set_xlim(0, 118)
    ax.set_xlabel("Zero-Shot Lap Progress on Unseen Yas Marina Circuit (%)")
    ax.set_title("D. Held-Out Test Generalization Ablation (Yas Marina)")
    ax.grid(True, axis="x")

    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def plot_yas_marina_telemetry_comparison(
    yas_track: Track2D,
    traj_npz_path: Path = OUTPUTS_DIR / "yas_marina_rl_trajectory.npz",
    eval_summary_path: Path = OUTPUTS_DIR / "evaluation_summary.json",
    out_path: Path = FIGURES_DIR / "04_yas_marina_zero_shot_telemetry.png",
) -> Path:
    """Comprehensive 5-panel telemetry comparison on unseen Yas Marina Circuit vs Max Verstappen."""
    _apply_f1_theme()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    traj = np.load(traj_npz_path)
    with open(eval_summary_path, "r", encoding="utf-8") as f:
        eval_sum = json.load(f)
    ym_res = eval_sum["yas_marina_zero_shot"]

    fig = plt.figure(figsize=(19, 12.5), dpi=185)
    gs = GridSpec(3, 3, height_ratios=[1.25, 0.95, 0.95], hspace=0.36, wspace=0.24, left=0.05, right=0.97, top=0.90, bottom=0.06)
    fig.suptitle(
        "Unseen Circuit Generalization: Yas Marina Circuit (2023 Abu Dhabi GP) — RL Agent vs. Max Verstappen Telemetry",
        fontsize=15.5,
        fontweight="bold",
        y=0.965,
    )
    fig.text(
        0.5,
        0.933,
        f"Zero-Shot Sensor-Only RL Lap: {ym_res['agent_lap_time_s']:.3f}s  |  Verstappen 5-Lap Mean: {ym_res['verstappen_mean5_lap_s']:.3f}s (Best: {ym_res['verstappen_best_lap_s']:.3f}s)  |  "
        f"Pace: {ym_res['pace_vs_verstappen_pct']:.1f}%  |  Speed Correlation: r = {ym_res['speed_correlation']:.3f}",
        ha="center",
        fontsize=11,
        color=ACCENT_GOLD,
    )

    # Panel A (Top-Left): 2D Circuit Trajectory Overlay
    ax_map = fig.add_subplot(gs[0, 0])
    ax_map.plot(np.append(yas_track.left_x, yas_track.left_x[0]), np.append(yas_track.left_y, yas_track.left_y[0]), color="#64748b", lw=1.2)
    ax_map.plot(np.append(yas_track.right_x, yas_track.right_x[0]), np.append(yas_track.right_y, yas_track.right_y[0]), color="#64748b", lw=1.2)
    for k in range(5):
        ax_map.plot(yas_track.laps_x[k], yas_track.laps_y[k], color=VER_BLUE, lw=0.9, alpha=0.35, label="Verstappen 5 Fastest Laps" if k == 0 else None)
    ax_map.plot(traj["x"], traj["y"], color=RL_RED, lw=2.0, label="RL Agent (Zero-Shot)")
    ax_map.scatter([yas_track.race_x[0]], [yas_track.race_y[0]], color="#ffffff", s=40, zorder=6, label="Start / Finish")
    for c in yas_track.metadata.get("corners", [])[::2]:
        ax_map.text(c["x"], c["y"], f"T{c['number']}", fontsize=7.5, color=ACCENT_GOLD, fontweight="bold")
    ax_map.set_aspect("equal")
    ax_map.set_xticks([])
    ax_map.set_yticks([])
    ax_map.set_title("A. 2D Trajectory Overlay (Yas Marina, 5.28 km)")
    ax_map.legend(loc="lower left", facecolor="#0f172a", edgecolor=GRID_COL, fontsize=8)

    # Sort agent trajectory by progress along lap [0, L]
    prog_m = np.clip(traj["total_progress_m"], 0.0, yas_track.length_m)
    s_ref = yas_track.s_m

    # Panel B (Top-Center & Top-Right): Speed Trace vs Distance
    ax_spd = fig.add_subplot(gs[0, 1:])
    ax_spd.fill_between(
        s_ref,
        yas_track.expert_v_min * 3.6,
        yas_track.expert_v_max * 3.6,
        color=VER_BLUE,
        alpha=0.25,
        label="Verstappen 5-Lap Min–Max Band",
    )
    ax_spd.plot(s_ref, yas_track.expert_v_best * 3.6, color=VER_BLUE, lw=2.0, label=f"Verstappen Fastest Lap (L45: {yas_track.metadata['best_lap_s']:.3f}s)")
    ax_spd.plot(prog_m, traj["speed_kmh"], color=RL_RED, lw=2.0, label=f"RL Agent Zero-Shot ({ym_res['agent_lap_time_s']:.3f}s, r={ym_res['speed_correlation']:.3f})")
    s1_m = float(yas_track.metadata["sector_1_end_s"])
    s2_m = float(yas_track.metadata["sector_2_end_s"])
    ax_spd.axvline(s1_m, color=ACCENT_GOLD, ls=":", lw=1.2)
    ax_spd.axvline(s2_m, color=ACCENT_GOLD, ls=":", lw=1.2)
    spd_top = max(345.0, float(np.nanmax(traj["speed_kmh"])) + 30.0, float(np.nanmax(yas_track.expert_v_max)) * 3.6 + 30.0)
    lbl_y = spd_top - 14.0
    ax_spd.text(s1_m * 0.5, lbl_y, "SECTOR 1", ha="center", color=ACCENT_GOLD, fontsize=8.5, fontweight="bold")
    ax_spd.text(0.5 * (s1_m + s2_m), lbl_y, "SECTOR 2 (Long Back Straights)", ha="center", color=ACCENT_GOLD, fontsize=8.5, fontweight="bold")
    ax_spd.text(0.5 * (s2_m + yas_track.length_m), lbl_y, "SECTOR 3 (Hotel Complex)", ha="center", color=ACCENT_GOLD, fontsize=8.5, fontweight="bold")
    ax_spd.set_xlim(0, yas_track.length_m)
    ax_spd.set_ylim(45, spd_top)
    ax_spd.set_ylabel("Speed (km/h)")
    ax_spd.set_xlabel("Track Distance s (m)")
    ax_spd.set_title("B. Speed Telemetry Trace Along Lap Distance")
    ax_spd.grid(True)
    ax_spd.legend(loc="lower right", facecolor="#0f172a", edgecolor=GRID_COL, fontsize=8.5)

    # Panel C (Middle-Left & Middle-Center): Pedal Telemetry (Throttle & Brake)
    ax_ped = fig.add_subplot(gs[1, :2])
    ax_ped.plot(s_ref, yas_track.expert_throttle * 100.0, color=VER_BLUE, lw=1.5, alpha=0.85, label="Verstappen Mean Throttle (%)")
    ax_ped.plot(prog_m, traj["throttle"] * 100.0, color=ACCENT_GREEN, lw=1.6, label="RL Agent Throttle (%)")
    ax_ped.plot(s_ref, -yas_track.expert_brake * 100.0, color="#38bdf8", lw=1.3, ls="--", alpha=0.75, label="Verstappen Brake (-%)")
    ax_ped.plot(prog_m, -traj["brake"] * 100.0, color=RL_RED, lw=1.5, ls="--", label="RL Agent Brake (-%)")
    ax_ped.axhline(0.0, color=MUTED_COL, lw=0.8)
    ax_ped.set_xlim(0, yas_track.length_m)
    ax_ped.set_ylim(-108, 108)
    ax_ped.set_ylabel("Throttle (+) / Brake (-) [%]")
    ax_ped.set_xlabel("Track Distance s (m)")
    ax_ped.set_title("C. Longitudinal Control Inputs (Braking Zones & Throttle Application)")
    ax_ped.grid(True)
    ax_ped.legend(loc="lower right", ncol=2, facecolor="#0f172a", edgecolor=GRID_COL, fontsize=8)

    # Panel D (Middle-Right): Sector Split Comparison Bar Chart
    ax_sec = fig.add_subplot(gs[1, 2])
    sec_labels = ["Sector 1", "Sector 2", "Sector 3"]
    ver_secs = [ym_res["verstappen_sector_1_s"], ym_res["verstappen_sector_2_s"], ym_res["verstappen_sector_3_s"]]
    agt_secs = [ym_res["agent_sector_1_s"], ym_res["agent_sector_2_s"], ym_res["agent_sector_3_s"]]
    x_pos = np.arange(3)
    w = 0.34
    b1 = ax_sec.bar(x_pos - w/2, ver_secs, width=w, color=VER_BLUE, label="Verstappen Mean5")
    b2 = ax_sec.bar(x_pos + w/2, agt_secs, width=w, color=RL_RED, label="RL Agent (Unseen)")
    for b in list(b1) + list(b2):
        ax_sec.text(b.get_x() + b.get_width()/2, b.get_height() + 0.6, f"{b.get_height():.2f}s", ha="center", fontsize=8, color=TEXT_COL)
    ax_sec.set_xticks(x_pos)
    ax_sec.set_xticklabels(sec_labels)
    ax_sec.set_ylim(0, max(agt_secs) * 1.18)
    ax_sec.set_ylabel("Time (s)")
    ax_sec.set_title("D. FIA Sector Split Timing")
    ax_sec.grid(True, axis="y")
    ax_sec.legend(loc="upper left", facecolor="#0f172a", edgecolor=GRID_COL, fontsize=8.5)

    # Panel E (Bottom-Left & Bottom-Center): Lateral Track Positioning & Emergent Apex Cutting
    ax_lat = fig.add_subplot(gs[2, :2])
    ax_lat.fill_between(s_ref, -yas_track.w_right, yas_track.w_left, color="#1e293b", alpha=0.7, label="Drivable Track Boundaries")
    ax_lat.axhline(0.0, color=MUTED_COL, lw=0.9, ls=":", label="Geometric Centerline")
    ax_lat.plot(s_ref, yas_track.raceline_lat, color=VER_BLUE, lw=1.8, ls="--", label="Verstappen Racing Line Offset (Hidden)")
    ax_lat.plot(prog_m, traj["ey_center_m"], color=RL_RED, lw=1.8, label=f"RL Agent Lateral Path (MAE={ym_res['emergent_raceline_mae_m']:.2f}m)")
    ax_lat.set_xlim(0, yas_track.length_m)
    ax_lat.set_ylabel("Lateral Offset from Centerline (m)")
    ax_lat.set_xlabel("Track Distance s (m)")
    ax_lat.set_title("E. Emergent Racing Line Positioning Within Track Boundaries")
    ax_lat.grid(True)
    ax_lat.legend(loc="upper right", ncol=2, facecolor="#0f172a", edgecolor=GRID_COL, fontsize=8)

    # Panel F (Bottom-Right): Tire Friction Circle G-G Diagram
    ax_gg = fig.add_subplot(gs[2, 2])
    exp_ay_g = yas_track.expert_ay / 9.81
    exp_ax_g = yas_track.expert_ax / 9.81
    ax_gg.scatter(exp_ay_g[::3], exp_ax_g[::3], s=10, color=VER_BLUE, alpha=0.40, label="Verstappen Telemetry")
    ax_gg.scatter(traj["ay_g"][::2], traj["ax_g"][::2], s=10, color=RL_RED, alpha=0.55, label="RL Agent Simulated RB19")
    theta = np.linspace(0, 2 * np.pi, 120)
    for g_ring in (2.0, 4.0):
        ax_gg.plot(g_ring * np.cos(theta), g_ring * np.sin(theta), color=MUTED_COL, lw=0.8, ls=":")
    # Axis limits from the data so no points are clipped
    all_ay = np.concatenate([exp_ay_g, np.asarray(traj["ay_g"])])
    all_ax = np.concatenate([exp_ax_g, np.asarray(traj["ax_g"])])
    lat_lim = float(np.ceil(np.nanmax(np.abs(all_ay)) + 0.5))
    ax_gg.set_xlim(-lat_lim, lat_lim)
    ax_gg.set_ylim(float(np.floor(np.nanmin(all_ax) - 0.5)), max(4.5, float(np.ceil(np.nanmax(all_ax) + 0.5))))
    ax_gg.set_aspect("equal", adjustable="box")
    ax_gg.set_xlabel("Lateral Acceleration a_y (g)")
    ax_gg.set_ylabel("Longitudinal Accel a_x (g)")
    ax_gg.set_title("F. G–G Vehicle Dynamics Envelope")
    ax_gg.grid(True)
    ax_gg.legend(loc="upper center", ncol=2, facecolor="#0f172a", edgecolor=GRID_COL, fontsize=7.5, markerscale=1.6)

    fig.savefig(out_path, dpi=185)
    plt.close(fig)
    return out_path


def plot_22_circuits_benchmark(
    eval_summary_path: Path = OUTPUTS_DIR / "evaluation_summary.json",
    out_path: Path = FIGURES_DIR / "05_season_22_circuits_benchmark.png",
) -> Path:
    """Plot lap time comparison & speed correlation across all 22 2023 F1 circuits."""
    _apply_f1_theme()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with open(eval_summary_path, "r", encoding="utf-8") as f:
        eval_sum = json.load(f)
    rows: List[Dict[str, Any]] = eval_sum["season_22_circuits"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(18, 9.5), dpi=180, gridspec_kw={"width_ratios": [1.35, 1.0]})
    fig.subplots_adjust(wspace=0.18, top=0.90, bottom=0.13, left=0.16, right=0.97)
    n_done = sum(1 for r in rows if r["lap_completed"])
    fig.suptitle(
        f"Complete 2023 Formula 1 Season Benchmark: Autonomous RL Agent vs. Max Verstappen "
        f"({n_done}/{len(rows)} Circuits Completed, {100.0 * n_done / len(rows):.0f}% Completion)",
        fontsize=14.5,
        fontweight="bold",
        y=0.96,
    )

    names = [
        f"R{idx+1:02d} {r['gp_name'].replace(' Grand Prix', '')}" + (" [UNSEEN TEST]" if r["is_test"] else "")
        for idx, r in enumerate(rows)
    ]
    y = np.arange(len(rows))[::-1]
    ver_times = [r["verstappen_mean5_lap_s"] for r in rows]
    agt_times = [r["agent_lap_time_s"] or 0.0 for r in rows]
    corrs = [r["speed_correlation"] for r in rows]

    h = 0.36
    ax1.barh(y + h/2, ver_times, height=h, color=VER_BLUE, label="Max Verstappen 2023 (5-Lap Mean)")
    bar_cols = [ACCENT_GOLD if r["is_test"] else RL_RED for r in rows]
    ax1.barh(y - h/2, agt_times, height=h, color=bar_cols, label="Sensor-Only RL Agent (Gold = Unseen Test)")
    ax1.set_yticks(y)
    ax1.set_yticklabels(names, fontsize=9)
    for tick_lbl, r in zip(ax1.get_yticklabels(), rows):
        if r["is_test"]:
            tick_lbl.set_color(ACCENT_GOLD)
            tick_lbl.set_fontweight("bold")
    ax1.set_xlabel("Race Lap Time (seconds — lower is faster)")
    ax1.set_title("A. Simulated RL Lap Time vs. Real 2023 Verstappen Telemetry")
    ax1.grid(True, axis="x")
    ax1.legend(loc="upper center", bbox_to_anchor=(0.5, -0.075), ncol=2, facecolor="#0f172a", edgecolor=GRID_COL, fontsize=8.8)

    pace_pcts = [r["pace_vs_verstappen_pct"] for r in rows]
    c_cols = [ACCENT_GOLD if r["is_test"] else ACCENT_GREEN for r in rows]
    ax2.barh(y, pace_pcts, height=0.56, color=c_cols, alpha=0.88)
    ax2.axvline(100.0, color="#ffffff", ls="--", lw=1.2, label="100% Verstappen Pace Parity")
    for yi, p_val, corr in zip(y, pace_pcts, corrs):
        ax2.text(p_val + 0.6, yi, f"{p_val:.1f}% (r={corr:.2f})", va="center", fontsize=8.2, color=TEXT_COL, zorder=5,
                 bbox=dict(facecolor=ax2.get_facecolor(), edgecolor="none", pad=1.2))
    ax2.set_yticks(y)
    ax2.set_yticklabels(["" for _ in rows])
    ax2.set_xlim(75, max(114.0, max(pace_pcts) + 9.0))
    ax2.set_xlabel("Pace Relative to Verstappen 5-Lap Mean (%) & Speed Profile Correlation (r)")
    ax2.set_title("B. Relative Race Pace & Telemetry Speed Correlation")
    ax2.grid(True, axis="x")
    ax2.legend(loc="upper center", bbox_to_anchor=(0.5, -0.075), facecolor="#0f172a", edgecolor=GRID_COL, fontsize=8.8)

    fig.savefig(out_path, dpi=180)
    plt.close(fig)
    return out_path


def generate_all_figures() -> List[Path]:
    tracks = load_all_tracks_readonly()
    yas = load_test_track()
    paths = [
        plot_22_circuits_atlas(tracks),
        plot_lidar_and_sensor_demo(yas),
        plot_rl_training_curves(),
        plot_yas_marina_telemetry_comparison(yas),
        plot_22_circuits_benchmark(),
    ]
    return paths
