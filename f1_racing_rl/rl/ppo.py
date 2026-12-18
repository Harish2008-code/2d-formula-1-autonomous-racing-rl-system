"""Modular Asymmetric Actor-Critic PPO + GAE trainer for 21-circuit Formula 1 RL."""

from __future__ import annotations

import copy
import json
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

from f1_racing_rl.config import CHECKPOINTS_DIR, RLConfig, TEST_CIRCUIT_ID
from f1_racing_rl.env.track import Track2D
from f1_racing_rl.env.vec_env import VectorizedF1Env
from f1_racing_rl.rl.evaluator import evaluate_policy_on_track
from f1_racing_rl.rl.expert_rollout import collect_expert_demonstrations_105_laps
from f1_racing_rl.rl.networks import AsymmetricActorCritic


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    next_values: np.ndarray,
    gamma: float,
    gae_lambda: float,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute Generalized Advantage Estimation (GAE-Lambda) over (T, N_envs) rollout buffer."""
    t_steps, n_envs = rewards.shape
    advantages = np.zeros((t_steps, n_envs), dtype=np.float32)
    last_gae = np.zeros(n_envs, dtype=np.float32)

    for t in reversed(range(t_steps)):
        next_non_terminal = 1.0 - dones[t]
        next_val = next_values if t == t_steps - 1 else values[t + 1]
        delta = rewards[t] + gamma * next_val * next_non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
        advantages[t] = last_gae

    returns = advantages + values
    return advantages, returns


class PPOTrainer:
    """Trains the sensor-only F1 RL agent across the 21 training circuits (Yas Marina strictly excluded)."""

    def __init__(
        self,
        train_tracks: List[Track2D],
        rl_cfg: RLConfig = RLConfig(),
        device: str = "cpu",
        seed: int = 42,
    ) -> None:
        for tr in train_tracks:
            if tr.is_test or tr.circuit_id == TEST_CIRCUIT_ID:
                raise ValueError(
                    f"STRICT ISOLATION VIOLATION: Test circuit '{tr.circuit_id}' passed to PPOTrainer!"
                )
        assert len(train_tracks) == 21, f"PPOTrainer requires the 21 training circuits, got {len(train_tracks)}"

        self.train_tracks = train_tracks
        self.cfg = rl_cfg
        self.device = torch.device(device)
        self.seed = seed

        torch.manual_seed(seed)
        np.random.seed(seed)

    def pretrain_from_105_expert_laps(
        self,
        model: AsymmetricActorCritic,
        epochs: int = 28,
        batch_size: int = 512,
        lr: float = 1e-3,
        verbose: bool = True,
    ) -> Dict[str, Any]:
        """
        Supervised sensor-to-action warm-start using ONLY the 105 Verstappen training laps
        (21 training circuits x 5 fastest valid laps). Input is strictly 53-D sensor obs.
        """
        t0 = time.time()
        demo = collect_expert_demonstrations_105_laps(
            self.train_tracks, include_dagger_perturbations=True, seed=self.seed
        )
        obs_arr = demo["obs"]
        act_arr = demo["actions"]
        n_samples = len(obs_arr)

        if verbose:
            print(
                f"[Expert Reference Warm-Start] Collected {n_samples:,} sensor-action transitions "
                f"from 105 Verstappen training laps in {time.time() - t0:.1f}s",
                flush=True,
            )

        ds = TensorDataset(
            torch.from_numpy(obs_arr),
            torch.from_numpy(act_arr),
        )
        loader = DataLoader(ds, batch_size=batch_size, shuffle=True, drop_last=False)
        optimizer = optim.AdamW(model.actor.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-4)
        loss_fn = nn.SmoothL1Loss(beta=0.10)

        epoch_losses: List[float] = []
        model.train()
        for ep in range(1, epochs + 1):
            running = 0.0
            count = 0
            for b_obs, b_act in loader:
                b_obs = b_obs.to(self.device)
                b_act = b_act.to(self.device)
                pred = model.actor.forward(b_obs)
                # Weight steering accuracy slightly higher for crisp apex tracking
                loss = 1.4 * loss_fn(pred[:, 0], b_act[:, 0]) + 1.0 * loss_fn(pred[:, 1], b_act[:, 1])
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.actor.parameters(), 1.0)
                optimizer.step()
                running += float(loss.item()) * len(b_obs)
                count += len(b_obs)
            scheduler.step()
            ep_loss = running / max(count, 1)
            epoch_losses.append(ep_loss)
            if verbose and (ep == 1 or ep % 7 == 0 or ep == epochs):
                print(f"  [Warm-Start Epoch {ep:02d}/{epochs:02d}] SmoothL1 Loss = {ep_loss:.5f}", flush=True)

        # Calibrate exploration std for subsequent PPO fine-tuning
        with torch.no_grad():
            model.actor.log_std.fill_(-1.65)

        return {
            "num_transitions": n_samples,
            "epoch_losses": epoch_losses,
            "demo_obs_sample": obs_arr[::8].copy(),
            "demo_act_sample": act_arr[::8].copy(),
        }

    def evaluate_on_training_subset(
        self, model: AsymmetricActorCritic, subset_indices: Optional[List[int]] = None
    ) -> Dict[str, float]:
        """Evaluate deterministic policy across training circuits (NEVER touches Yas Marina)."""
        indices = subset_indices if subset_indices is not None else list(range(len(self.train_tracks)))
        completed = 0
        progress_list = []
        pace_ratios = []
        rewards = []

        for idx in indices:
            tr = self.train_tracks[idx]
            res = evaluate_policy_on_track(model, tr, record_trajectory=False, max_steps=2800)
            completed += int(res["lap_completed"])
            progress_list.append(res["progress_ratio"])
            rewards.append(res["episode_reward"])
            if res["lap_completed"] and res["pace_vs_verstappen_pct"] > 0:
                pace_ratios.append(res["pace_vs_verstappen_pct"])

        comp_rate = completed / len(indices)
        mean_pace = float(np.mean(pace_ratios)) if pace_ratios else 0.0
        # Composite score prioritizes 100% completion across diverse circuits, then lap speed.
        # Pace is weighted equally with completion so a clean-but-slow checkpoint does not beat a
        # slightly less consistent but substantially faster one.
        score = 100.0 * comp_rate + 1.0 * mean_pace + 0.01 * float(np.mean(rewards))
        return {
            "completion_rate": float(comp_rate),
            "mean_progress": float(np.mean(progress_list)),
            "mean_pace_pct": mean_pace,
            "mean_eval_reward": float(np.mean(rewards)),
            "selection_score": float(score),
        }

    def train_ppo(
        self,
        total_timesteps: int = 327_680,
        use_expert_warmstart: bool = True,
        bc_epochs: int = 28,
        save_dir: Path = CHECKPOINTS_DIR,
        run_name: str = "expert_guided_ppo",
        verbose: bool = True,
        init_checkpoint: Optional[Path] = None,
        init_log_std: Optional[float] = None,
        eval_every: Optional[int] = None,
        save_snapshots: bool = False,
        actor_lr_override: Optional[float] = None,
    ) -> Dict[str, Any]:
        """
        Full RL training pipeline on the 21 training circuits:
          - Optional Phase 1: Sensor-only warm-start on 105 Verstappen training laps
          - Critic value warm-up (when actor is warm-started)
          - Phase 2: Clipped PPO + GAE optimization across 16 parallel multi-circuit envs
        """
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)

        init_std = -1.65 if use_expert_warmstart else -0.65
        model = AsymmetricActorCritic(self.cfg, init_log_std=init_std).to(self.device)

        anchor_obs_t: Optional[torch.Tensor] = None
        anchor_act_t: Optional[torch.Tensor] = None
        bc_stats: Optional[Dict[str, Any]] = None

        if init_checkpoint is not None:
            init_path = Path(init_checkpoint)
            if not init_path.exists():
                raise FileNotFoundError(f"Init checkpoint not found: {init_path}")
            ckpt = torch.load(init_path, map_location="cpu", weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"])
            if verbose:
                print(
                    f"[Fine-Tune] Initialised actor+critic from {init_path.name} "
                    f"(trained for {ckpt.get('timesteps', '?')} steps)",
                    flush=True,
                )

        if use_expert_warmstart:
            bc_stats = self.pretrain_from_105_expert_laps(
                model, epochs=bc_epochs, verbose=verbose
            )
            torch.save(
                {"model_state_dict": model.state_dict(), "config": self.cfg.__dict__},
                save_dir / f"{run_name}_bc_init.pt",
            )
            anchor_obs_t = torch.from_numpy(bc_stats["demo_obs_sample"]).to(self.device)
            anchor_act_t = torch.from_numpy(bc_stats["demo_act_sample"]).to(self.device)

        if init_log_std is not None:
            # Lower exploration noise for fine-tuning near the grip limit
            with torch.no_grad():
                model.actor.log_std.fill_(float(init_log_std))
            if verbose:
                print(f"[Fine-Tune] Exploration log_std set to {init_log_std:.2f}", flush=True)

        vec_env = VectorizedF1Env(
            tracks=self.train_tracks,
            num_envs=self.cfg.num_envs,
            rl_cfg=self.cfg,
            seed=self.seed,
        )

        actor_lr = 1.2e-4 if (use_expert_warmstart or init_checkpoint is not None) else self.cfg.actor_lr
        if actor_lr_override is not None:
            actor_lr = float(actor_lr_override)
        snapshot_dir = save_dir / f"{run_name}_snapshots"
        if save_snapshots:
            snapshot_dir.mkdir(parents=True, exist_ok=True)
        actor_opt = optim.Adam(model.actor.parameters(), lr=actor_lr, eps=1e-5)
        critic_opt = optim.Adam(model.critic.parameters(), lr=self.cfg.critic_lr, eps=1e-5)

        steps_per_update = self.cfg.num_envs * self.cfg.rollout_steps
        num_updates = max(1, total_timesteps // steps_per_update)
        critic_warmup_updates = 5 if use_expert_warmstart else 0

        obs_buf = np.zeros((self.cfg.rollout_steps, self.cfg.num_envs, self.cfg.obs_dim), dtype=np.float32)
        priv_buf = np.zeros((self.cfg.rollout_steps, self.cfg.num_envs, self.cfg.priv_dim), dtype=np.float32)
        act_buf = np.zeros((self.cfg.rollout_steps, self.cfg.num_envs, self.cfg.action_dim), dtype=np.float32)
        logp_buf = np.zeros((self.cfg.rollout_steps, self.cfg.num_envs), dtype=np.float32)
        rew_buf = np.zeros((self.cfg.rollout_steps, self.cfg.num_envs), dtype=np.float32)
        done_buf = np.zeros((self.cfg.rollout_steps, self.cfg.num_envs), dtype=np.float32)
        val_buf = np.zeros((self.cfg.rollout_steps, self.cfg.num_envs), dtype=np.float32)

        cur_obs, cur_priv = vec_env.reset()
        history: List[Dict[str, Any]] = []
        recent_episodes: List[Dict[str, Any]] = []

        # Evaluate initial checkpoint across all 21 training circuits
        init_eval = self.evaluate_on_training_subset(model)
        best_score = init_eval["selection_score"]
        best_state = copy.deepcopy(model.state_dict())
        history.append(
            {
                "update": 0,
                "timesteps": 0,
                "rollout_ep_completion": init_eval["completion_rate"],
                "rollout_ep_progress": init_eval["mean_progress"],
                "eval_completion_rate": init_eval["completion_rate"],
                "eval_mean_progress": init_eval["mean_progress"],
                "eval_pace_pct": init_eval["mean_pace_pct"],
                "eval_reward": init_eval["mean_eval_reward"],
                "policy_loss": 0.0,
                "value_loss": 0.0,
                "entropy": 0.0,
            }
        )
        if verbose:
            print(
                f"[{run_name} Init Eval (21 Train Circuits)] "
                f"Comp={init_eval['completion_rate']*100:5.1f}% | "
                f"Prog={init_eval['mean_progress']*100:5.1f}% | "
                f"Pace={init_eval['mean_pace_pct']:5.1f}% of VER | "
                f"Reward={init_eval['mean_eval_reward']:7.1f}",
                flush=True,
            )

        t_start = time.time()
        for upd in range(1, num_updates + 1):
            model.eval()
            for t in range(self.cfg.rollout_steps):
                obs_buf[t] = cur_obs
                priv_buf[t] = cur_priv
                actions, log_probs, values = model.step_rollout(cur_obs, cur_priv)
                act_buf[t] = actions
                logp_buf[t] = log_probs
                val_buf[t] = values

                cur_obs, cur_priv, rewards, dones, ep_infos = vec_env.step(actions)
                rew_buf[t] = rewards
                done_buf[t] = dones
                if ep_infos:
                    recent_episodes.extend(ep_infos)
                    if len(recent_episodes) > 120:
                        recent_episodes = recent_episodes[-120:]

            with torch.no_grad():
                next_val = (
                    model.critic.forward(
                        torch.from_numpy(cur_obs).to(self.device),
                        torch.from_numpy(cur_priv).to(self.device),
                    )
                    .cpu()
                    .numpy()
                )

            adv_buf, ret_buf = compute_gae(
                rew_buf,
                val_buf,
                done_buf,
                next_val,
                self.cfg.gamma,
                self.cfg.gae_lambda,
            )

            # Flatten rollout batch (T * N_envs)
            b_obs = torch.from_numpy(obs_buf.reshape(-1, self.cfg.obs_dim)).to(self.device)
            b_priv = torch.from_numpy(priv_buf.reshape(-1, self.cfg.priv_dim)).to(self.device)
            b_act = torch.from_numpy(act_buf.reshape(-1, self.cfg.action_dim)).to(self.device)
            b_logp = torch.from_numpy(logp_buf.reshape(-1)).to(self.device)
            b_adv = torch.from_numpy(adv_buf.reshape(-1)).to(self.device)
            b_ret = torch.from_numpy(ret_buf.reshape(-1)).to(self.device)

            batch_total = b_obs.shape[0]
            inds = np.arange(batch_total)

            model.train()
            pg_losses, v_losses, ent_losses = [], [], []
            frac_done = upd / num_updates
            # Cosine LR schedule
            cur_actor_lr = actor_lr * max(0.15, 1.0 - 0.85 * frac_done)
            for pg in actor_opt.param_groups:
                pg["lr"] = cur_actor_lr

            for _ in range(self.cfg.ppo_epochs):
                np.random.shuffle(inds)
                for start in range(0, batch_total, self.cfg.minibatch_size):
                    mb = inds[start : start + self.cfg.minibatch_size]
                    new_logp, entropy, new_val = model.evaluate_actions(
                        b_obs[mb], b_priv[mb], b_act[mb]
                    )

                    # Critic MSE loss
                    v_loss = 0.5 * ((new_val - b_ret[mb]) ** 2).mean()
                    critic_opt.zero_grad()
                    v_loss.backward()
                    nn.utils.clip_grad_norm_(model.critic.parameters(), self.cfg.max_grad_norm)
                    critic_opt.step()
                    v_losses.append(float(v_loss.item()))

                    # Actor Clipped PPO update (skipped during brief initial critic calibration)
                    if upd > critic_warmup_updates:
                        mb_adv = b_adv[mb]
                        mb_adv = (mb_adv - mb_adv.mean()) / (mb_adv.std() + 1e-8)

                        # Recompute actor distribution after critic step
                        dist = model.actor.get_dist(b_obs[mb])
                        new_logp_a = dist.log_prob(b_act[mb]).sum(dim=-1)
                        ent_a = dist.entropy().sum(dim=-1).mean()

                        ratio = torch.exp(new_logp_a - b_logp[mb])
                        surr1 = ratio * mb_adv
                        surr2 = torch.clamp(ratio, 1.0 - self.cfg.clip_eps, 1.0 + self.cfg.clip_eps) * mb_adv
                        pg_loss = -torch.min(surr1, surr2).mean() - self.cfg.entropy_coef * ent_a

                        # Expert-anchor regularization prevents catastrophic drift on complex hairpins.
                        # The anchor is deliberately weaker and anneals further than the initial
                        # configuration: the closed-loop label generator tops out around 95-96% of
                        # Verstappen's race pace, so a strong anchor permanently caps lap time.
                        if anchor_obs_t is not None and anchor_act_t is not None:
                            anc_idx = torch.randint(0, anchor_obs_t.shape[0], (256,), device=self.device)
                            anc_pred = model.actor.forward(anchor_obs_t[anc_idx])
                            anc_loss = nn.functional.smooth_l1_loss(anc_pred, anchor_act_t[anc_idx], beta=0.10)
                            anchor_coef = 0.10 * max(0.05, 1.0 - 0.90 * frac_done)
                            actor_total_loss = pg_loss + anchor_coef * anc_loss
                        else:
                            actor_total_loss = pg_loss

                        actor_opt.zero_grad()
                        actor_total_loss.backward()
                        nn.utils.clip_grad_norm_(model.actor.parameters(), self.cfg.max_grad_norm)
                        actor_opt.step()

                        pg_losses.append(float(pg_loss.item()))
                        ent_losses.append(float(ent_a.item()))

            timesteps_done = upd * steps_per_update
            roll_comp = (
                float(np.mean([1.0 if e["lap_completed"] else 0.0 for e in recent_episodes]))
                if recent_episodes
                else 0.0
            )
            roll_prog = (
                float(np.mean([e["progress_ratio"] for e in recent_episodes]))
                if recent_episodes
                else 0.0
            )

            # Periodic full 21-circuit training-set evaluation & checkpoint selection.
            # Sparse early (rollouts matter more) then denser in the final stretch.
            if eval_every is not None:
                do_eval = (upd % eval_every == 0) or (upd == num_updates)
            else:
                do_eval = (
                    (upd % 20 == 0)
                    or (upd > 0.80 * num_updates and upd % 10 == 0)
                    or (upd == num_updates)
                )
            if do_eval:
                ev = self.evaluate_on_training_subset(model)
                if save_snapshots:
                    # Keep every evaluated policy, not only the "best", so faster versions that
                    # crash on one training circuit can still be inspected later.
                    torch.save(
                        {
                            "model_state_dict": copy.deepcopy(model.state_dict()),
                            "config": self.cfg.__dict__,
                            "timesteps": timesteps_done,
                            "train_21_metrics": ev,
                        },
                        snapshot_dir / f"upd{upd:03d}.pt",
                    )
                if ev["selection_score"] >= best_score:
                    best_score = ev["selection_score"]
                    best_state = copy.deepcopy(model.state_dict())
                    torch.save(
                        {
                            "model_state_dict": best_state,
                            "config": self.cfg.__dict__,
                            "timesteps": timesteps_done,
                            "train_21_metrics": ev,
                        },
                        save_dir / f"{run_name}_best.pt",
                    )
            else:
                ev = {
                    "completion_rate": history[-1]["eval_completion_rate"],
                    "mean_progress": history[-1]["eval_mean_progress"],
                    "mean_pace_pct": history[-1]["eval_pace_pct"],
                    "mean_eval_reward": history[-1]["eval_reward"],
                }

            rec = {
                "update": upd,
                "timesteps": timesteps_done,
                "rollout_ep_completion": roll_comp,
                "rollout_ep_progress": roll_prog,
                "eval_completion_rate": ev["completion_rate"],
                "eval_mean_progress": ev["mean_progress"],
                "eval_pace_pct": ev["mean_pace_pct"],
                "eval_reward": ev["mean_eval_reward"],
                "policy_loss": float(np.mean(pg_losses)) if pg_losses else 0.0,
                "value_loss": float(np.mean(v_losses)) if v_losses else 0.0,
                "entropy": float(np.mean(ent_losses)) if ent_losses else 0.0,
            }
            history.append(rec)

            if verbose and (upd % 10 == 0 or upd == num_updates):
                fps = timesteps_done / max(time.time() - t_start, 1e-3)
                print(
                    f"[{run_name} Upd {upd:03d}/{num_updates:03d} | {timesteps_done:7,d} steps | {fps:5.0f} sps] "
                    f"Eval21 Comp={ev['completion_rate']*100:5.1f}% | "
                    f"Prog={ev['mean_progress']*100:5.1f}% | "
                    f"Pace={ev['mean_pace_pct']:5.1f}% | "
                    f"VLoss={rec['value_loss']:.2f}",
                    flush=True,
                )

        # Restore best checkpoint selected strictly on the 21 training circuits
        model.load_state_dict(best_state)
        torch.save(
            {
                "model_state_dict": best_state,
                "config": self.cfg.__dict__,
                "timesteps": num_updates * steps_per_update,
            },
            save_dir / f"{run_name}_best.pt",
        )

        log_payload = {
            "run_name": run_name,
            "use_expert_warmstart": use_expert_warmstart,
            "total_timesteps": num_updates * steps_per_update,
            "training_circuits_count": len(self.train_tracks),
            "held_out_test_circuit": TEST_CIRCUIT_ID,
            "bc_warmstart": {
                "num_transitions": bc_stats["num_transitions"],
                "epoch_losses": bc_stats["epoch_losses"],
            }
            if bc_stats
            else None,
            "history": history,
        }
        with open(save_dir / f"{run_name}_training_log.json", "w", encoding="utf-8") as f:
            json.dump(log_payload, f, indent=2)

        return {"model": model, "log": log_payload}
