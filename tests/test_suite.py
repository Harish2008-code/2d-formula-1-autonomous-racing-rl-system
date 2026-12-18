"""Comprehensive test suite verifying data integrity, sensor-only RL, train/test split, LiDAR, physics, and zero-shot Yas Marina performance."""

from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from f1_racing_rl.config import (
    CHECKPOINTS_DIR,
    CIRCUITS_2023,
    LAPS_PER_CIRCUIT,
    TEST_CIRCUIT_ID,
    TOTAL_CIRCUITS,
    TOTAL_EXPERT_LAPS,
    LidarConfig,
    RLConfig,
)
from f1_racing_rl.data.dataset import (
    load_all_tracks_readonly,
    load_test_track,
    load_training_tracks,
)
from f1_racing_rl.env.f1_env import (
    OBS_FEATURE_NAMES,
    F1RacingEnv,
    build_sensor_obs_numba,
)
from f1_racing_rl.env.lidar import LidarSensor2D, cast_lidar_rays_numba
from f1_racing_rl.env.vec_env import VectorizedF1Env
from f1_racing_rl.rl.evaluator import evaluate_policy_on_track
from f1_racing_rl.rl.networks import AsymmetricActorCritic


class TestF1AutonomousRLSystem(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.train_tracks = load_training_tracks()
        cls.test_track = load_test_track()
        cls.all_tracks = load_all_tracks_readonly()

    def test_01_2023_season_22_circuits_and_110_verstappen_laps(self) -> None:
        """Verify 22 completed 2023 circuits (Imola excluded) and 5 valid Verstappen laps each (110 total)."""
        self.assertEqual(len(CIRCUITS_2023), TOTAL_CIRCUITS)
        self.assertEqual(TOTAL_CIRCUITS, 22)
        self.assertEqual(TOTAL_EXPERT_LAPS, 110)

        circuit_ids = [c.circuit_id for c in CIRCUITS_2023]
        self.assertNotIn("imola", circuit_ids, "Cancelled 2023 Imola GP must be excluded")
        self.assertEqual(len(set(circuit_ids)), 22)

        total_laps = 0
        for cid, track in self.all_tracks.items():
            laps_meta = track.metadata["fastest_5_laps"]
            self.assertEqual(
                len(laps_meta),
                LAPS_PER_CIRCUIT,
                f"Expected 5 laps for {cid}",
            )
            self.assertEqual(track.laps_v.shape[0], 5)
            lap_times = [float(lp["lap_duration_s"]) for lp in laps_meta]
            self.assertTrue(np.all(np.array(lap_times) > 60.0))
            total_laps += len(laps_meta)
        self.assertEqual(total_laps, 110)

    def test_02_strict_yas_marina_train_test_isolation(self) -> None:
        """Verify Yas Marina is strictly excluded from training loaders and rejected by VectorizedF1Env."""
        self.assertEqual(len(self.train_tracks), 21)
        train_ids = {t.circuit_id for t in self.train_tracks}
        self.assertNotIn(TEST_CIRCUIT_ID, train_ids)
        self.assertTrue(all(not t.is_test for t in self.train_tracks))

        self.assertEqual(self.test_track.circuit_id, "yas_marina")
        self.assertTrue(self.test_track.is_test)

        # VectorizedF1Env must raise ValueError/AssertionError if held-out test track is supplied
        with self.assertRaises((ValueError, AssertionError)):
            VectorizedF1Env([self.train_tracks[0], self.test_track], num_envs=2)

    def test_03_sensor_only_no_raceline_exposure_and_rigid_invariance(self) -> None:
        """Mathematically prove observations & policy actions depend ONLY on sensors, never on raceline or global XY."""
        rl_cfg = RLConfig()
        self.assertEqual(len(OBS_FEATURE_NAMES), rl_cfg.obs_dim)
        forbidden_substrings = ("race", "center", "global", "station", "world_x", "world_y", "spline")
        for feat_name in OBS_FEATURE_NAMES:
            for bad in forbidden_substrings:
                self.assertNotIn(bad, feat_name.lower())

        model = AsymmetricActorCritic(rl_cfg)
        ckpt = torch.load(
            CHECKPOINTS_DIR / "expert_guided_ppo_best.pt",
            map_location="cpu",
            weights_only=False,
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        # Original Yas Marina environment
        env_orig = F1RacingEnv(self.test_track, random_start=False)
        obs_orig, _ = env_orig.reset(options={"eval_start": True})
        act_orig = model.act_deterministic(obs_orig)

        # Create a corrupted & rigid-transformed copy of the track:
        # 1) Completely corrupt ALL racing-line coordinates, headings, curvatures, and speed references!
        # 2) Rigidly rotate by theta = +0.73 rad and translate by (+5000 m, -3500 m)!
        corrupted = copy.deepcopy(self.test_track)
        corrupted.race_x = np.full_like(corrupted.race_x, 999999.0)
        corrupted.race_y = np.full_like(corrupted.race_y, -888888.0)
        corrupted.race_psi = np.full_like(corrupted.race_psi, 2.71828)
        corrupted.race_kappa = np.full_like(corrupted.race_kappa, -0.5)
        corrupted.expert_v_mean = np.full_like(corrupted.expert_v_mean, 1.0)
        corrupted.raceline_lat = np.full_like(corrupted.raceline_lat, 99.0)

        theta = 0.73
        c, s = np.cos(theta), np.sin(theta)
        tx, ty = 5000.0, -3500.0

        def _rot_xy(xs: np.ndarray, ys: np.ndarray):
            return c * xs - s * ys + tx, s * xs + c * ys + ty

        corrupted.center_x, corrupted.center_y = _rot_xy(corrupted.center_x, corrupted.center_y)
        corrupted.left_x, corrupted.left_y = _rot_xy(corrupted.left_x, corrupted.left_y)
        corrupted.right_x, corrupted.right_y = _rot_xy(corrupted.right_x, corrupted.right_y)
        corrupted.left_seg_x0, corrupted.left_seg_y0 = _rot_xy(corrupted.left_seg_x0, corrupted.left_seg_y0)
        corrupted.left_seg_x1, corrupted.left_seg_y1 = _rot_xy(corrupted.left_seg_x1, corrupted.left_seg_y1)
        corrupted.right_seg_x0, corrupted.right_seg_y0 = _rot_xy(corrupted.right_seg_x0, corrupted.right_seg_y0)
        corrupted.right_seg_x1, corrupted.right_seg_y1 = _rot_xy(corrupted.right_seg_x1, corrupted.right_seg_y1)

        # Place vehicle at exact transformed pose & identical body-frame kinematics
        x_mod = float(c * env_orig.x - s * env_orig.y + tx)
        y_mod = float(s * env_orig.x + c * env_orig.y + ty)
        psi_mod = float(((env_orig.psi + theta + np.pi) % (2 * np.pi)) - np.pi)

        ranges_mod = cast_lidar_rays_numba(
            x_mod,
            y_mod,
            psi_mod,
            env_orig.cur_idx,
            env_orig.lidar.ray_angles_rad,
            env_orig.lidar.max_range,
            corrupted.left_seg_x0,
            corrupted.left_seg_y0,
            corrupted.left_seg_x1,
            corrupted.left_seg_y1,
            corrupted.right_seg_x0,
            corrupted.right_seg_y0,
            corrupted.right_seg_x1,
            corrupted.right_seg_y1,
        )
        obs_mod = build_sensor_obs_numba(
            ranges_mod,
            ranges_mod.copy(),
            env_orig.lidar.ray_angles_rad,
            env_orig.lidar.max_range,
            env_orig.p_cfg.dt,
            env_orig.vx,
            env_orig.vy,
            env_orig.yaw_rate,
            env_orig.ax,
            env_orig.ay,
            env_orig.steer_angle,
            env_orig.p_cfg.max_steer_rad,
            env_orig.long_act,
        )
        act_mod = model.act_deterministic(obs_mod)

        np.testing.assert_allclose(obs_orig, obs_mod, atol=1e-5, rtol=1e-5)
        np.testing.assert_allclose(act_orig, act_mod, atol=1e-5, rtol=1e-5)

    def test_04_lidar_raycasting_and_rb19_physics(self) -> None:
        """Verify 21-beam LiDAR exact geometry in a 14m straight corridor and RB19 acceleration/braking."""
        # Build synthetic 14m-wide straight corridor along +X from x=-200 to x=+400
        xs = np.linspace(-200.0, 400.0, 301)
        lx0, lx1 = xs[:-1], xs[1:]
        ly0, ly1 = np.full_like(lx0, 7.0), np.full_like(lx1, 7.0)
        rx0, rx1 = xs[:-1], xs[1:]
        ry0, ry1 = np.full_like(rx0, -7.0), np.full_like(rx1, -7.0)

        lidar = LidarSensor2D(LidarConfig())
        dists = cast_lidar_rays_numba(
            0.0, 0.0, 0.0, 100, lidar.ray_angles_rad, lidar.max_range,
            lx0, ly0, lx1, ly1, rx0, ry0, rx1, ry1,
        )

        self.assertEqual(dists.shape, (21,))
        # Beam 0 (-115 deg) & Beam 20 (+115 deg): distance = 7.0 / sin(115 deg)
        self.assertAlmostEqual(float(dists[0]), 7.0 / np.sin(np.deg2rad(115.0)), places=3)
        # Beam 10 (0 deg straight ahead): open corridor -> max_range (160.0 m)
        self.assertAlmostEqual(float(dists[10]), lidar.max_range, places=3)
        # Symmetric left/right beams must match
        np.testing.assert_allclose(dists[:10], dists[20:10:-1], atol=1e-4)

        # Physics check inside F1RacingEnv: full throttle accelerates, full brake decelerates
        env = F1RacingEnv(self.test_track, random_start=False)
        env.reset(options={"eval_start": True})
        v0 = env.vx
        for _ in range(5):
            env.step(np.array([0.0, 1.0], dtype=np.float32))
        self.assertGreater(env.vx, v0)
        self.assertGreater(env.ax, 1.5)

        v1 = env.vx
        for _ in range(5):
            env.step(np.array([0.0, -1.0], dtype=np.float32))
        self.assertLess(env.vx, v1)
        self.assertLess(env.ax, -15.0)

    def test_05_yas_marina_zero_shot_lap_completion(self) -> None:
        """Verify the trained sensor-only RL agent completes an entire unseen lap on Yas Marina."""
        model = AsymmetricActorCritic(RLConfig())
        ckpt = torch.load(
            CHECKPOINTS_DIR / "expert_guided_ppo_best.pt",
            map_location="cpu",
            weights_only=False,
        )
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

        res = evaluate_policy_on_track(model, self.test_track, record_trajectory=False)
        self.assertTrue(res["lap_completed"], "RL agent must complete full lap zero-shot on Yas Marina")
        self.assertFalse(res["crashed"], "RL agent must not crash on unseen Yas Marina")
        self.assertLess(res["agent_lap_time_s"], 96.0)
        self.assertGreater(res["speed_correlation"], 0.90)
        self.assertLess(res["emergent_raceline_mae_m"], 1.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
