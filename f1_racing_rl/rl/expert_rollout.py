"""Generate sensor-only reference transitions from Max Verstappen's 105 training laps (21 circuits x 5 laps)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple

import numpy as np
from scipy.ndimage import gaussian_filter1d

from f1_racing_rl.config import TEST_CIRCUIT_ID
from f1_racing_rl.env.f1_env import F1RacingEnv
from f1_racing_rl.env.track import Track2D


@dataclass(frozen=True)
class ExpertControllerConfig:
    """Tuning of the closed-loop expert label generator (training-only, 21 circuits)."""

    ay_utilization: float = 0.64        # fraction of available lateral grip used for the braking envelope
    brake_decel_base_mps2: float = 14.2  # low-speed braking capability
    brake_aero_coef: float = 0.0018      # extra deceleration from aero drag with speed^2
    line_gain: float = 3.0               # lateral tracking gain (m -> rad)
    yaw_rate_gain: float = 0.08          # yaw-rate feedback damping


def compute_physics_expert_action(
    env: F1RacingEnv,
    tr: Track2D,
    target_lat_profile: np.ndarray,
    target_v_profile: np.ndarray,
    ctrl: ExpertControllerConfig = ExpertControllerConfig(),
) -> np.ndarray:
    """
    Closed-loop dynamic RB19 tracking controller used ONLY on the 21 training circuits
    to translate Max Verstappen's real lap telemetry into physically consistent [steer, long] actions.
    """
    idx = env.cur_idx
    p = env.p_cfg
    l_wb = p.lf_m + p.lr_m
    v = max(env.vx, 5.0)

    err_lat = env.ey - float(target_lat_profile[idx])
    psi_ref = float(tr.race_psi[idx])
    dpsi = (psi_ref - env.psi + np.pi) % (2.0 * np.pi) - np.pi
    ahead_idx = (idx + 3) % tr.num_stations
    kappa_ref = 0.5 * float(tr.race_kappa[idx] + tr.race_kappa[ahead_idx])

    q_dyn = 0.5 * p.air_density * v * v
    fz_tot = p.mass_kg * 9.81 + q_dyn * p.cl_a
    mz_damp = (220.0 + 0.40 * q_dyn) * (v * kappa_ref)
    fy_f_req = (p.mass_kg * (p.lr_m / l_wb) * (v ** 2) * kappa_ref) + mz_damp / l_wb
    fy_r_req = (p.mass_kg * (p.lf_m / l_wb) * (v ** 2) * kappa_ref) - mz_damp / l_wb
    alpha_f_ff = fy_f_req / p.cornering_stiffness_f
    alpha_r_ff = fy_r_req / (1.22 * p.cornering_stiffness_r)
    r_err = env.yaw_rate - v * kappa_ref

    delta_des = (
        np.arctan(l_wb * kappa_ref)
        + 1.22 * (alpha_f_ff - alpha_r_ff)
        + 1.20 * dpsi
        - np.arctan2(ctrl.line_gain * err_lat, v + 4.5)
        - ctrl.yaw_rate_gain * r_err
    )

    # Extra wall-avoidance safety barrier margin
    if env.d_left < 2.2:
        delta_des -= 0.14 * (2.2 - env.d_left)
    if env.d_right < 2.2:
        delta_des += 0.14 * (2.2 - env.d_right)

    ay_cap = p.mu_lat_base * fz_tot / p.mass_kg
    steer_lim = min(p.max_steer_rad, (l_wb * ay_cap) / max(v ** 2, 64.0) + 0.18)
    cmd_steer = float(np.clip(delta_des / steer_lim, -1.0, 1.0))

    # Backward-reachable braking envelope over upcoming 300 m
    v_target = float(target_v_profile[idx])
    for k_step in range(0, 150, 3):
        k_idx = (idx + k_step) % tr.num_stations
        d_ahead = k_step * tr.ds_m
        kap_k = abs(float(tr.race_kappa[k_idx]))
        v_k = float(target_v_profile[k_idx])
        if kap_k > 1e-4:
            ay_est = ctrl.ay_utilization * p.mu_lat_base * (
                9.81 + 0.5 * p.air_density * (v_k ** 2) * p.cl_a / p.mass_kg
            )
            v_k = min(v_k, float(np.sqrt(ay_est / kap_k)))
        a_brk = ctrl.brake_decel_base_mps2 + ctrl.brake_aero_coef * (0.5 * (v + v_k)) ** 2
        v_allow = float(np.sqrt(v_k ** 2 + 2.0 * a_brk * d_ahead))
        if v_allow < v_target:
            v_target = v_allow

    if abs(err_lat) > 1.7:
        v_target *= max(0.75, 1.0 - 0.08 * (abs(err_lat) - 1.7))

    v_err = v_target - v
    cmd_long = float(np.clip(0.28 * v_err + (0.18 if v_err > 0.5 else 0.0), -1.0, 1.0))
    return np.array([cmd_steer, cmd_long], dtype=np.float32)


def collect_expert_demonstrations_105_laps(
    train_tracks: List[Track2D],
    include_dagger_perturbations: bool = True,
    seed: int = 2023,
    ctrl: ExpertControllerConfig = ExpertControllerConfig(),
) -> Dict[str, np.ndarray]:
    """
    Roll out all 105 training laps (21 circuits x 5 Verstappen laps) + DART recovery passes.
    Strictly verifies Yas Marina (test circuit) is NEVER included.
    Returns dictionary with 'obs' (N, 53), 'priv' (N, 5), 'actions' (N, 2).
    """
    assert len(train_tracks) == 21, f"Expected 21 training tracks, got {len(train_tracks)}"
    rng = np.random.default_rng(seed)

    obs_list: List[np.ndarray] = []
    priv_list: List[np.ndarray] = []
    act_list: List[np.ndarray] = []
    laps_rolled = 0

    for tr in train_tracks:
        if tr.is_test or tr.circuit_id == TEST_CIRCUIT_ID:
            raise ValueError(f"CRITICAL LEAKAGE GUARD: {tr.circuit_id} forbidden in expert rollouts!")

        env = F1RacingEnv(tr, random_start=False, max_episode_steps=3200)
        nx = -tr.center_ty
        ny = tr.center_tx

        # Roll out each of Max Verstappen's 5 fastest valid race laps on this training circuit
        for lap_k in range(5):
            laps_rolled += 1
            raw_lat_k = (tr.laps_x[lap_k] - tr.center_x) * nx + (tr.laps_y[lap_k] - tr.center_y) * ny
            lat_k = gaussian_filter1d(raw_lat_k, sigma=4.0, mode="wrap")
            v_k = gaussian_filter1d(tr.laps_v[lap_k], sigma=1.5, mode="wrap")

            # Pass 1: Clean expert lap k trajectory
            obs, info = env.reset(options={"eval_start": True})
            done = False
            ep_obs, ep_priv, ep_act = [], [], []
            while not done:
                expert_act = compute_physics_expert_action(env, tr, lat_k, v_k, ctrl)
                ep_obs.append(obs)
                ep_priv.append(info["privileged_critic"])
                ep_act.append(expert_act)
                obs, _, term, trunc, info = env.step(expert_act)
                done = term or trunc

            if info["lap_completed"]:
                obs_list.extend(ep_obs)
                priv_list.extend(ep_priv)
                act_list.extend(ep_act)

            # Pass 2: DART/DAgger recovery pass (inject actuator perturbations, label clean corrective action)
            if include_dagger_perturbations and lap_k < 3:
                start_idx = int(rng.integers(0, tr.num_stations))
                obs, info = env.reset(options={"eval_start": True, "start_idx": start_idx})
                # Perturb initial lateral offset & speed slightly
                done = False
                ep_obs2, ep_priv2, ep_act2 = [], [], []
                ou_noise = np.zeros(2, dtype=np.float32)
                while not done:
                    expert_act = compute_physics_expert_action(env, tr, lat_k, v_k, ctrl)
                    ep_obs2.append(obs)
                    ep_priv2.append(info["privileged_critic"])
                    ep_act2.append(expert_act)

                    # Correlated Ornstein-Uhlenbeck exploration noise pushes car off-line so policy learns recovery!
                    ou_noise = 0.82 * ou_noise + rng.normal(0.0, [0.11, 0.16]).astype(np.float32)
                    noisy_exec = np.clip(expert_act + ou_noise, -1.0, 1.0)
                    obs, _, term, trunc, info = env.step(noisy_exec)
                    done = term or trunc

                if not info["crashed"] and len(ep_obs2) > 200:
                    obs_list.extend(ep_obs2)
                    priv_list.extend(ep_priv2)
                    act_list.extend(ep_act2)

    assert laps_rolled == 105, f"Expected 105 training laps (21x5), rolled {laps_rolled}"

    return {
        "obs": np.asarray(obs_list, dtype=np.float32),
        "priv": np.asarray(priv_list, dtype=np.float32),
        "actions": np.asarray(act_list, dtype=np.float32),
    }
