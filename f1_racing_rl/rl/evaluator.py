"""Telemetry-grounded performance evaluation against Max Verstappen's 2023 expert race laps."""

from __future__ import annotations

from typing import Any, Dict, List

import numpy as np

from f1_racing_rl.env.f1_env import F1RacingEnv
from f1_racing_rl.env.track import Track2D
from f1_racing_rl.rl.networks import AsymmetricActorCritic


def evaluate_policy_on_track(
    policy: AsymmetricActorCritic,
    track: Track2D,
    record_trajectory: bool = False,
    start_idx: int = 0,
    max_steps: int = 3400,
) -> Dict[str, Any]:
    """
    Evaluate sensor-only policy deterministically on a single Track2D.
    Guaranteed zero privileged or racing-line inputs to policy.act_deterministic(obs).
    """
    policy.eval()
    env = F1RacingEnv(track, random_start=False, domain_noise=False, max_episode_steps=max_steps)
    obs, info = env.reset(options={"eval_start": True, "start_idx": start_idx})

    traj: Dict[str, List[Any]] = {
        "t_s": [],
        "s_m": [],
        "total_progress_m": [],
        "x": [],
        "y": [],
        "psi": [],
        "speed_kmh": [],
        "expert_speed_kmh": [],
        "throttle": [],
        "brake": [],
        "steer_rad": [],
        "gear": [],
        "ax_g": [],
        "ay_g": [],
        "d_left_m": [],
        "d_right_m": [],
        "ey_center_m": [],
        "ey_raceline_err_m": [],
        "lidar_ranges_m": [],
    }

    ep_reward = 0.0
    done = False
    while not done:
        # STRICT SENSOR-ONLY ACTION: obs has shape (53,)
        action = policy.act_deterministic(obs)
        obs, rew, term, trunc, info = env.step(action)
        ep_reward += rew
        done = term or trunc

        if record_trajectory:
            traj["t_s"].append(env.elapsed_time_s)
            traj["s_m"].append(info["s_m"])
            traj["total_progress_m"].append(info["total_progress_m"])
            traj["x"].append(info["x"])
            traj["y"].append(info["y"])
            traj["psi"].append(info["psi"])
            traj["speed_kmh"].append(info["speed_kmh"])
            traj["expert_speed_kmh"].append(info["expert_v_mean_mps"] * 3.6)
            traj["throttle"].append(info["throttle"])
            traj["brake"].append(info["brake"])
            traj["steer_rad"].append(info["steer_rad"])
            traj["gear"].append(info["gear"])
            traj["ax_g"].append(info["ax"] / 9.81)
            traj["ay_g"].append(info["ay"] / 9.81)
            traj["d_left_m"].append(info["d_left_m"])
            traj["d_right_m"].append(info["d_right_m"])
            traj["ey_center_m"].append(info["ey_center_m"])
            traj["ey_raceline_err_m"].append(info["ey_raceline_err_m"])
            traj["lidar_ranges_m"].append(env.cur_ranges.copy())
        else:
            traj["s_m"].append(info["s_m"])
            traj["speed_kmh"].append(info["speed_kmh"])
            traj["expert_speed_kmh"].append(info["expert_v_mean_mps"] * 3.6)
            traj["ey_raceline_err_m"].append(info["ey_raceline_err_m"])
            traj["d_left_m"].append(info["d_left_m"])
            traj["d_right_m"].append(info["d_right_m"])
            traj["ax_g"].append(info["ax"] / 9.81)
            traj["ay_g"].append(info["ay"] / 9.81)

    spd_arr = np.asarray(traj["speed_kmh"], dtype=np.float64)
    exp_spd_arr = np.asarray(traj["expert_speed_kmh"], dtype=np.float64)
    err_rl_arr = np.asarray(traj["ey_raceline_err_m"], dtype=np.float64)
    min_clear = float(
        np.min(
            np.minimum(
                np.asarray(traj["d_left_m"], dtype=np.float64),
                np.asarray(traj["d_right_m"], dtype=np.float64),
            )
        )
    )

    speed_rmse_kmh = float(np.sqrt(np.mean((spd_arr - exp_spd_arr) ** 2)))
    if len(spd_arr) > 5 and np.std(spd_arr) > 1e-4 and np.std(exp_spd_arr) > 1e-4:
        speed_corr = float(np.corrcoef(spd_arr, exp_spd_arr)[0, 1])
    else:
        speed_corr = 0.0

    ver_best = float(track.metadata["best_lap_s"])
    ver_mean5 = float(track.metadata["mean_top5_lap_s"])
    ver_laps = track.metadata["fastest_5_laps"]
    ver_s1 = float(np.mean([l["sector_1_s"] for l in ver_laps]))
    ver_s2 = float(np.mean([l["sector_2_s"] for l in ver_laps]))
    ver_s3 = float(np.mean([l["sector_3_s"] for l in ver_laps]))

    lap_t = info["lap_time_s"]
    result: Dict[str, Any] = {
        "circuit_id": track.circuit_id,
        "gp_name": track.gp_name,
        "circuit_name": track.circuit_name,
        "is_test": track.is_test,
        "lap_completed": bool(info["lap_completed"]),
        "crashed": bool(info["crashed"]),
        "progress_ratio": float(info["progress_ratio"]),
        "episode_reward": float(ep_reward),
        "agent_lap_time_s": float(lap_t) if lap_t is not None else None,
        "verstappen_best_lap_s": ver_best,
        "verstappen_mean5_lap_s": ver_mean5,
        "delta_to_best_s": (float(lap_t) - ver_best) if lap_t is not None else None,
        "delta_to_mean5_s": (float(lap_t) - ver_mean5) if lap_t is not None else None,
        "pace_vs_verstappen_pct": (ver_mean5 / float(lap_t) * 100.0) if lap_t is not None else 0.0,
        "agent_sector_1_s": info["sector_1_s"],
        "agent_sector_2_s": info["sector_2_s"],
        "agent_sector_3_s": info["sector_3_s"],
        "verstappen_sector_1_s": ver_s1,
        "verstappen_sector_2_s": ver_s2,
        "verstappen_sector_3_s": ver_s3,
        "speed_rmse_kmh": speed_rmse_kmh,
        "speed_correlation": speed_corr,
        "emergent_raceline_mae_m": float(np.mean(np.abs(err_rl_arr))),
        "min_wall_clearance_m": min_clear,
        "top_speed_kmh": float(np.max(spd_arr)),
        "mean_speed_kmh": float(np.mean(spd_arr)),
        "peak_lat_g": float(np.max(np.abs(traj["ay_g"]))),
        "peak_brake_g": float(np.max(-np.minimum(traj["ax_g"], 0.0))),
    }
    if record_trajectory:
        result["trajectory"] = {k: np.asarray(v) for k, v in traj.items()}
    return result


def evaluate_multi_spawn_generalization(
    policy: AsymmetricActorCritic,
    track: Track2D,
    num_spawns: int = 10,
) -> Dict[str, Any]:
    """Test zero-shot generalization starting from N evenly spaced track locations."""
    spawns = np.linspace(0, track.num_stations, num_spawns, endpoint=False, dtype=int)
    runs = [
        evaluate_policy_on_track(policy, track, record_trajectory=False, start_idx=int(s_idx))
        for s_idx in spawns
    ]
    comp_rate = float(np.mean([1.0 if r["lap_completed"] else 0.0 for r in runs]))
    lap_times = [r["agent_lap_time_s"] for r in runs if r["agent_lap_time_s"] is not None]
    return {
        "num_spawns": num_spawns,
        "completion_rate": comp_rate,
        "mean_lap_time_s": float(np.mean(lap_times)) if lap_times else None,
        "std_lap_time_s": float(np.std(lap_times)) if lap_times else None,
        "mean_progress_ratio": float(np.mean([r["progress_ratio"] for r in runs])),
        "runs": runs,
    }
