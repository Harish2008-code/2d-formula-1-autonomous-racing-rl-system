"""Real-time 2D Pygame Formula 1 Racing Simulator (Interactive Window & Headless GIF Export)."""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Optional, Tuple

import imageio.v2 as imageio
import numpy as np

from f1_racing_rl.config import LidarConfig
from f1_racing_rl.env.f1_env import F1RacingEnv
from f1_racing_rl.env.lidar import LidarSensor2D
from f1_racing_rl.env.track import Track2D
from f1_racing_rl.rl.networks import AsymmetricActorCritic


def _lidar_rgb(norm_d: float) -> Tuple[int, int, int]:
    """Map normalized LiDAR range [0, 1] from close-wall crimson to open-straight cyan."""
    t = float(np.clip(norm_d, 0.0, 1.0))
    if t < 0.35:
        u = t / 0.35
        return (245, int(60 + 145 * u), 65)
    u = (t - 0.35) / 0.65
    return (int(245 * (1.0 - 0.85 * u)), int(205 + 40 * u), int(65 + 185 * u))


class PygameF1Simulator:
    """2D top-down Formula 1 Pygame visualizer with live 21-beam LiDAR, ghost car, and F1 HUD."""

    def __init__(
        self,
        track: Track2D,
        policy: AsymmetricActorCritic,
        width: int = 1120,
        height: int = 680,
        headless: bool = False,
    ) -> None:
        if headless:
            os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
        import pygame

        self.pygame = pygame
        pygame.init()
        pygame.font.init()

        self.track = track
        self.policy = policy
        self.width = width
        self.height = height
        self.headless = headless

        flags = 0 if not headless else pygame.HIDDEN
        self.screen = pygame.display.set_mode((width, height), flags)
        pygame.display.set_caption(
            f"F1 2023 Autonomous RL Simulation — {track.circuit_name} ({track.gp_name})"
        )
        self.clock = pygame.time.Clock()
        self.font_lg = pygame.font.SysFont("DejaVu Sans Mono", 24, bold=True)
        self.font_md = pygame.font.SysFont("DejaVu Sans Mono", 15, bold=True)
        self.font_sm = pygame.font.SysFont("DejaVu Sans Mono", 12)

        self.lidar = LidarSensor2D(LidarConfig())
        self.show_lidar = True
        self.show_raceline = False  # Hidden by default just like agent's perception
        self.show_ghost = True
        self.follow_cam = True

        # Precompute Verstappen fastest lap time-to-station lookup for live ghost car
        ds = track.ds_m
        dt_seg = ds / np.maximum(track.expert_v_best, 5.0)
        cum_t = np.cumsum(dt_seg)
        cum_t *= float(track.metadata["best_lap_s"]) / float(cum_t[-1])
        self.ghost_t = np.concatenate([[0.0], cum_t[:-1]])

    def _world_to_screen(
        self, wx: np.ndarray | float, wy: np.ndarray | float, cam_x: float, cam_y: float, scale: float
    ):
        sx = (wx - cam_x) * scale + self.width * 0.44
        sy = self.height * 0.52 - (wy - cam_y) * scale
        return sx, sy

    def _draw_car(
        self,
        surf,
        wx: float,
        wy: float,
        psi: float,
        cam_x: float,
        cam_y: float,
        scale: float,
        body_col: Tuple[int, int, int],
        outline_col: Tuple[int, int, int] = (255, 255, 255),
    ) -> None:
        L = max(5.6 * scale, 9.0)
        W = max(2.1 * scale, 4.5)
        cx, cy = self._world_to_screen(wx, wy, cam_x, cam_y, scale)
        # Screen y is inverted relative to world y, so screen angle is -psi
        ang = -psi
        ca, sa = np.cos(ang), np.sin(ang)
        pts_local = [
            (-0.5 * L, -0.45 * W),
            (0.32 * L, -0.45 * W),
            (0.55 * L, 0.0),
            (0.32 * L, 0.45 * W),
            (-0.5 * L, 0.45 * W),
        ]
        poly = [(int(cx + px * ca - py * sa), int(cy + px * sa + py * ca)) for px, py in pts_local]
        self.pygame.draw.polygon(surf, body_col, poly)
        self.pygame.draw.polygon(surf, outline_col, poly, 2)

    def render_frame(
        self,
        env: F1RacingEnv,
        info: dict,
        trail_xy: List[Tuple[float, float]],
    ) -> np.ndarray:
        pg = self.pygame
        tr = self.track
        self.screen.fill((11, 15, 25))

        if self.follow_cam:
            cam_x, cam_y = env.x, env.y
            scale = 2.45
        else:
            cam_x = float(0.5 * (np.min(tr.left_x) + np.max(tr.left_x)))
            cam_y = float(0.5 * (np.min(tr.left_y) + np.max(tr.left_y)))
            span_x = float(np.max(tr.left_x) - np.min(tr.left_x)) + 120.0
            span_y = float(np.max(tr.left_y) - np.min(tr.left_y)) + 120.0
            scale = min((self.width * 0.72) / span_x, (self.height * 0.86) / span_y)

        # Draw asphalt ribbon polygon
        lx_s, ly_s = self._world_to_screen(tr.left_x, tr.left_y, cam_x, cam_y, scale)
        rx_s, ry_s = self._world_to_screen(tr.right_x, tr.right_y, cam_x, cam_y, scale)
        n = tr.num_stations
        step_stride = 2 if self.follow_cam else 4
        for i in range(0, n, step_stride):
            j = (i + step_stride) % n
            quad = [
                (int(lx_s[i]), int(ly_s[i])),
                (int(lx_s[j]), int(ly_s[j])),
                (int(rx_s[j]), int(ry_s[j])),
                (int(rx_s[i]), int(ry_s[i])),
            ]
            pg.draw.polygon(self.screen, (28, 36, 52), quad)

        left_pts = [(int(lx_s[i]), int(ly_s[i])) for i in range(0, n, 2)]
        right_pts = [(int(rx_s[i]), int(ry_s[i])) for i in range(0, n, 2)]
        pg.draw.lines(self.screen, (218, 226, 238), True, left_pts, 2)
        pg.draw.lines(self.screen, (218, 226, 238), True, right_pts, 2)

        # Start/finish line
        sf_l = (int(lx_s[0]), int(ly_s[0]))
        sf_r = (int(rx_s[0]), int(ry_s[0]))
        pg.draw.line(self.screen, (251, 191, 36), sf_l, sf_r, 4)

        if self.show_raceline:
            rcx_s, rcy_s = self._world_to_screen(tr.race_x, tr.race_y, cam_x, cam_y, scale)
            rc_pts = [(int(rcx_s[i]), int(rcy_s[i])) for i in range(0, n, 3)]
            pg.draw.lines(self.screen, (56, 189, 248), True, rc_pts, 1)

        # Driven trail
        if len(trail_xy) >= 2:
            tx_arr = np.array([p[0] for p in trail_xy[-450:]])
            ty_arr = np.array([p[1] for p in trail_xy[-450:]])
            tsx, tsy = self._world_to_screen(tx_arr, ty_arr, cam_x, cam_y, scale)
            t_pts = [(int(tsx[k]), int(tsy[k])) for k in range(len(tsx))]
            pg.draw.lines(self.screen, (244, 63, 94), False, t_pts, 2)

        # Live 21-beam LiDAR rays
        if self.show_lidar:
            ranges, hits = self.lidar.scan(tr, env.x, env.y, env.psi, env.cur_idx)
            ox, oy = self._world_to_screen(env.x, env.y, cam_x, cam_y, scale)
            hx, hy = self._world_to_screen(hits[:, 0], hits[:, 1], cam_x, cam_y, scale)
            for r_i in range(len(ranges)):
                col = _lidar_rgb(ranges[r_i] / self.lidar.max_range)
                pg.draw.line(self.screen, col, (int(ox), int(oy)), (int(hx[r_i]), int(hy[r_i])), 1)
                pg.draw.circle(self.screen, col, (int(hx[r_i]), int(hy[r_i])), 3)

        # Max Verstappen real 2023 telemetry ghost car
        t_mod = env.elapsed_time_s % float(tr.metadata["best_lap_s"])
        g_idx = int(np.searchsorted(self.ghost_t, t_mod)) % n
        gx, gy, gpsi = float(tr.race_x[g_idx]), float(tr.race_y[g_idx]), float(tr.race_psi[g_idx])
        if self.show_ghost:
            self._draw_car(self.screen, gx, gy, gpsi, cam_x, cam_y, scale, (56, 189, 248), (186, 230, 253))

        # RL Agent car
        self._draw_car(self.screen, env.x, env.y, env.psi, cam_x, cam_y, scale, (244, 63, 94), (255, 255, 255))

        # Right-side F1 Telemetry HUD Sidebar
        hud_x = self.width - 285
        pg.draw.rect(self.screen, (17, 24, 39), (hud_x, 14, 271, self.height - 28), border_radius=10)
        pg.draw.rect(self.screen, (51, 65, 85), (hud_x, 14, 271, self.height - 28), 2, border_radius=10)

        tag = "UNSEEN TEST TRACK" if tr.is_test else "TRAINING CIRCUIT"
        tag_col = (251, 191, 36) if tr.is_test else (56, 189, 248)
        self.screen.blit(self.font_sm.render(tag, True, tag_col), (hud_x + 16, 26))
        self.screen.blit(self.font_md.render(tr.circuit_name[:26], True, (241, 245, 249)), (hud_x + 16, 44))

        spd = info.get("speed_kmh", env.vx * 3.6)
        gear = int(info.get("gear", env.gear))
        thr = float(info.get("throttle", max(0.0, env.long_act)))
        brk = float(info.get("brake", max(0.0, -env.long_act)))

        self.screen.blit(self.font_lg.render(f"{spd:5.1f} km/h", True, (255, 255, 255)), (hud_x + 16, 78))
        self.screen.blit(self.font_lg.render(f"G{gear}", True, (251, 191, 36)), (hud_x + 205, 78))

        # Throttle & Brake bars
        self.screen.blit(self.font_sm.render("THROTTLE", True, (148, 163, 184)), (hud_x + 16, 118))
        pg.draw.rect(self.screen, (30, 41, 59), (hud_x + 95, 118, 155, 13), border_radius=4)
        pg.draw.rect(self.screen, (34, 197, 94), (hud_x + 95, 118, int(155 * thr), 13), border_radius=4)

        self.screen.blit(self.font_sm.render("BRAKE", True, (148, 163, 184)), (hud_x + 16, 139))
        pg.draw.rect(self.screen, (30, 41, 59), (hud_x + 95, 139, 155, 13), border_radius=4)
        pg.draw.rect(self.screen, (244, 63, 94), (hud_x + 95, 139, int(155 * brk), 13), border_radius=4)

        # Timing & Sensor Readout
        prog_pct = min(100.0, info.get("progress_ratio", 0.0) * 100.0)
        lines = [
            f"Lap Time : {env.elapsed_time_s:6.2f} s",
            f"VER Best : {tr.metadata['best_lap_s']:6.3f} s",
            f"Progress : {prog_pct:5.1f} %",
            f"Clear L/R: {env.d_left:4.1f}m / {env.d_right:4.1f}m",
            f"Accel X/Y: {env.ax/9.81:+4.1f}g / {env.ay/9.81:+4.1f}g",
            "Obs Mode : 21-LiDAR + IMU",
            "Raceline : HIDDEN",
        ]
        for idx_l, text in enumerate(lines):
            self.screen.blit(self.font_sm.render(text, True, (226, 232, 240)), (hud_x + 16, 170 + idx_l * 21))

        # Full-circuit Minimap inside bottom of HUD panel
        mm_x, mm_y, mm_w, mm_h = hud_x + 16, 340, 239, 235
        pg.draw.rect(self.screen, (11, 15, 25), (mm_x, mm_y, mm_w, mm_h), border_radius=8)
        pg.draw.rect(self.screen, (51, 65, 85), (mm_x, mm_y, mm_w, mm_h), 1, border_radius=8)

        min_x, max_x = float(np.min(tr.center_x)), float(np.max(tr.center_x))
        min_y, max_y = float(np.min(tr.center_y)), float(np.max(tr.center_y))
        mm_scale = min((mm_w - 28) / max(max_x - min_x, 1.0), (mm_h - 28) / max(max_y - min_y, 1.0))
        mcx, mcy = 0.5 * (min_x + max_x), 0.5 * (min_y + max_y)

        def _mm(wx_v, wy_v):
            return (
                int(mm_x + mm_w * 0.5 + (wx_v - mcx) * mm_scale),
                int(mm_y + mm_h * 0.5 - (wy_v - mcy) * mm_scale),
            )

        mm_pts = [_mm(tr.center_x[i], tr.center_y[i]) for i in range(0, n, 8)]
        pg.draw.lines(self.screen, (100, 116, 139), True, mm_pts, 2)
        if self.show_ghost:
            pg.draw.circle(self.screen, (56, 189, 248), _mm(gx, gy), 5)
        pg.draw.circle(self.screen, (244, 63, 94), _mm(env.x, env.y), 5)

        self.screen.blit(self.font_sm.render("Red: RL Agent | Cyan: VER #1", True, (148, 163, 184)), (mm_x + 10, mm_y + mm_h + 8))

        pg.display.flip()
        frame = pg.surfarray.array3d(self.screen)
        return np.transpose(frame, (1, 0, 2))

    def run_interactive(self, max_laps: int = 3) -> None:
        pg = self.pygame
        env = F1RacingEnv(self.track, random_start=False, max_laps=max_laps, max_episode_steps=10000)
        obs, info = env.reset(options={"eval_start": True})
        trail = [(env.x, env.y)]
        paused = False
        running = True

        while running:
            for event in pg.event.get():
                if event.type == pg.QUIT:
                    running = False
                elif event.type == pg.KEYDOWN:
                    if event.key in (pg.K_ESCAPE, pg.K_q):
                        running = False
                    elif event.key == pg.K_SPACE:
                        paused = not paused
                    elif event.key == pg.K_l:
                        self.show_lidar = not self.show_lidar
                    elif event.key == pg.K_r:
                        self.show_raceline = not self.show_raceline
                    elif event.key == pg.K_g:
                        self.show_ghost = not self.show_ghost
                    elif event.key == pg.K_c:
                        self.follow_cam = not self.follow_cam

            if not paused:
                act = self.policy.act_deterministic(obs)
                obs, _, term, trunc, info = env.step(act)
                trail.append((env.x, env.y))
                if term or trunc:
                    obs, info = env.reset(options={"eval_start": True})
                    trail = [(env.x, env.y)]

            self.render_frame(env, info, trail)
            self.clock.tick(20)
        pg.quit()

    def export_gif(self, out_gif: Path, frame_stride: int = 8, fps: int = 15) -> Path:
        """Render a complete flying lap into a memory-efficient animated GIF."""
        from PIL import Image

        out_gif = Path(out_gif)
        out_gif.parent.mkdir(parents=True, exist_ok=True)

        env = F1RacingEnv(self.track, random_start=False, max_laps=1, max_episode_steps=3400)
        obs, info = env.reset(options={"eval_start": True})
        trail = [(env.x, env.y)]
        pil_frames = []
        base_palette_img = None

        step = 0
        done = False
        while not done:
            act = self.policy.act_deterministic(obs)
            obs, _, term, trunc, info = env.step(act)
            trail.append((env.x, env.y))
            if step % frame_stride == 0 or term:
                rgb = self.render_frame(env, info, trail)
                im = Image.fromarray(rgb).resize(
                    (880, 520), Image.Resampling.BILINEAR
                )
                if base_palette_img is None:
                    base_palette_img = im.quantize(colors=128)
                    pil_frames.append(base_palette_img)
                else:
                    pil_frames.append(im.quantize(palette=base_palette_img, dither=0))
            step += 1
            done = term or trunc

        if pil_frames:
            pil_frames[0].save(
                out_gif,
                save_all=True,
                append_images=pil_frames[1:],
                duration=int(1000 / fps),
                loop=0,
                optimize=False,
            )
        self.pygame.quit()
        return out_gif
