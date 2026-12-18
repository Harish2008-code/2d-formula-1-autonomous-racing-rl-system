"""Standalone offline HTML5 Canvas 2D F1 Simulation & Telemetry Viewer (zero external dependencies)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict

import numpy as np

from f1_racing_rl.config import LidarConfig, OUTPUTS_DIR
from f1_racing_rl.env.track import Track2D


def export_interactive_html_viewer(
    track: Track2D,
    traj_npz_path: Path = OUTPUTS_DIR / "yas_marina_rl_trajectory.npz",
    eval_summary_path: Path = OUTPUTS_DIR / "evaluation_summary.json",
    out_html: Path = OUTPUTS_DIR / "interactive_yas_marina_sim.html",
) -> Path:
    """Export an offline self-contained interactive 2D simulation replay & telemetry dashboard."""
    out_html = Path(out_html)
    out_html.parent.mkdir(parents=True, exist_ok=True)

    traj = np.load(traj_npz_path)
    with open(eval_summary_path, "r", encoding="utf-8") as f:
        eval_sum = json.load(f)
    ym = eval_sum["yas_marina_zero_shot"]

    # Subsample track geometry cleanly (every 2nd station = 4m spacing) for compact fast HTML
    st = 2
    track_payload: Dict[str, object] = {
        "name": track.circuit_name,
        "gp": track.gp_name,
        "length_m": round(track.length_m, 1),
        "best_lap_s": round(float(track.metadata["best_lap_s"]), 3),
        "mean5_lap_s": round(float(track.metadata["mean_top5_lap_s"]), 3),
        "agent_lap_s": round(float(ym["agent_lap_time_s"]), 3),
        "pace_pct": round(float(ym["pace_vs_verstappen_pct"]), 1),
        "spd_corr": round(float(ym["speed_correlation"]), 3),
        "lx": np.round(track.left_x[::st], 2).tolist(),
        "ly": np.round(track.left_y[::st], 2).tolist(),
        "rx": np.round(track.right_x[::st], 2).tolist(),
        "ry": np.round(track.right_y[::st], 2).tolist(),
        "cx": np.round(track.center_x[::st], 2).tolist(),
        "cy": np.round(track.center_y[::st], 2).tolist(),
        "rcx": np.round(track.race_x[::st], 2).tolist(),
        "rcy": np.round(track.race_y[::st], 2).tolist(),
        "rcpsi": np.round(track.race_psi[::st], 3).tolist(),
        "ver_v": np.round(track.expert_v_best[::st] * 3.6, 1).tolist(),
        "s_m": np.round(track.s_m[::st], 1).tolist(),
        "corners": track.metadata.get("corners", []),
    }

    # Precompute Verstappen fastest lap timestamps along subsampled stations
    ds_sub = track.ds_m * st
    dt_sub = ds_sub / np.maximum(track.expert_v_best[::st], 5.0)
    cum_t = np.cumsum(dt_sub)
    cum_t *= float(track.metadata["best_lap_s"]) / float(cum_t[-1])
    track_payload["ver_t"] = np.round(np.concatenate([[0.0], cum_t[:-1]]), 3).tolist()

    # Subsample agent trajectory to 10 Hz (every 2nd step = ~930 frames)
    ts = 2
    lidar_cfg = LidarConfig()
    traj_payload = {
        "ray_angles_rad": np.round(np.deg2rad(lidar_cfg.ray_angles_deg), 4).tolist(),
        "max_range": lidar_cfg.max_range_m,
        "t": np.round(traj["t_s"][::ts], 2).tolist(),
        "prog": np.round(traj["total_progress_m"][::ts], 1).tolist(),
        "x": np.round(traj["x"][::ts], 2).tolist(),
        "y": np.round(traj["y"][::ts], 2).tolist(),
        "psi": np.round(traj["psi"][::ts], 3).tolist(),
        "spd": np.round(traj["speed_kmh"][::ts], 1).tolist(),
        "exp_spd": np.round(traj["expert_speed_kmh"][::ts], 1).tolist(),
        "thr": np.round(traj["throttle"][::ts] * 100.0, 1).tolist(),
        "brk": np.round(traj["brake"][::ts] * 100.0, 1).tolist(),
        "gear": np.round(traj["gear"][::ts], 0).astype(int).tolist(),
        "ax_g": np.round(traj["ax_g"][::ts], 2).tolist(),
        "ay_g": np.round(traj["ay_g"][::ts], 2).tolist(),
        "d_l": np.round(traj["d_left_m"][::ts], 2).tolist(),
        "d_r": np.round(traj["d_right_m"][::ts], 2).tolist(),
        "lidar": np.round(traj["lidar_ranges_m"][::ts], 1).tolist(),
    }

    data_json = json.dumps({"track": track_payload, "traj": traj_payload}, separators=(",", ":"))

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8" />
<meta name="viewport" content="width=device-width, initial-scale=1.0" />
<title>2D Formula 1 Autonomous RL Simulator — Yas Marina Unseen Test</title>
<style>
  * {{ box-sizing: border-box; margin: 0; padding: 0; }}
  body {{
    background: #0b0f19;
    color: #e8edf7;
    font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, monospace;
    display: flex;
    flex-direction: column;
    min-height: 100vh;
    padding: 12px 16px;
    gap: 10px;
  }}
  header {{
    display: flex;
    justify-content: space-between;
    align-items: center;
    background: #131a2a;
    border: 1px solid #26324d;
    border-radius: 10px;
    padding: 10px 16px;
  }}
  .title-block h1 {{ font-size: 16px; font-weight: 700; color: #f8fafc; }}
  .title-block p {{ font-size: 12px; color: #fbbf24; margin-top: 2px; }}
  .badge {{
    background: rgba(251, 191, 36, 0.15);
    border: 1px solid #fbbf24;
    color: #fbbf24;
    padding: 5px 10px;
    border-radius: 6px;
    font-size: 11.5px;
    font-weight: 700;
  }}
  .main-grid {{
    display: grid;
    grid-template-columns: 1fr 310px;
    gap: 12px;
    flex: 1;
  }}
  .canvas-card {{
    background: #131a2a;
    border: 1px solid #26324d;
    border-radius: 10px;
    display: flex;
    flex-direction: column;
    overflow: hidden;
  }}
  #simCanvas {{ width: 100%; height: 440px; display: block; background: #090d16; }}
  #telCanvas {{ width: 100%; height: 145px; display: block; background: #0e1422; border-top: 1px solid #26324d; }}
  .controls {{
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 9px 12px;
    background: #111827;
    border-top: 1px solid #26324d;
    flex-wrap: wrap;
  }}
  button {{
    background: #1e293b;
    color: #e2e8f0;
    border: 1px solid #334155;
    border-radius: 6px;
    padding: 5px 10px;
    font-size: 12px;
    cursor: pointer;
    font-weight: 600;
  }}
  button.active {{ background: #f43f5e; border-color: #fb7185; color: #fff; }}
  button:hover {{ border-color: #64748b; }}
  input[type=range] {{ flex: 1; min-width: 140px; accent-color: #f43f5e; }}
  .hud-card {{
    background: #131a2a;
    border: 1px solid #26324d;
    border-radius: 10px;
    padding: 14px;
    display: flex;
    flex-direction: column;
    gap: 11px;
  }}
  .speed-row {{ display: flex; justify-content: space-between; align-items: baseline; }}
  .spd-val {{ font-size: 30px; font-weight: 800; color: #fff; font-variant-numeric: tabular-nums; }}
  .gear-val {{ font-size: 26px; font-weight: 800; color: #fbbf24; }}
  .bar-group {{ display: flex; flex-direction: column; gap: 6px; }}
  .bar-row {{ display: flex; align-items: center; gap: 8px; font-size: 11px; color: #94a3b8; }}
  .bar-row span {{ width: 62px; }}
  .bar-track {{ flex: 1; height: 11px; background: #1e293b; border-radius: 5px; overflow: hidden; }}
  .bar-fill-thr {{ height: 100%; background: #22c55e; width: 0%; }}
  .bar-fill-brk {{ height: 100%; background: #f43f5e; width: 0%; }}
  .kv-table {{ font-size: 12px; display: grid; grid-template-columns: 1fr auto; gap: 5px 8px; border-top: 1px solid #26324d; padding-top: 9px; }}
  .kv-label {{ color: #94a3b8; }}
  .kv-val {{ color: #f1f5f9; font-weight: 600; font-variant-numeric: tabular-nums; }}
  #miniCanvas {{ width: 100%; height: 195px; background: #090d16; border: 1px solid #26324d; border-radius: 8px; }}
  .legend-note {{ font-size: 11px; color: #94a3b8; line-height: 1.4; }}
</style>
</head>
<body>
<header>
  <div class="title-block">
    <h1>2D Formula 1 Autonomous Racing — Unseen Yas Marina Circuit (Abu Dhabi GP)</h1>
    <p>Trained on 21 Circuits (105 Max Verstappen 2023 Laps) • Zero-Shot Test Evaluation • Strictly Sensor-Only (21-Beam LiDAR + IMU)</p>
  </div>
  <div class="badge">RL Lap: {track_payload['agent_lap_s']}s vs VER5: {track_payload['mean5_lap_s']}s ({track_payload['pace_pct']}% Pace | r={track_payload['spd_corr']})</div>
</header>

<div class="main-grid">
  <div class="canvas-card">
    <canvas id="simCanvas" width="900" height="440"></canvas>
    <canvas id="telCanvas" width="900" height="145"></canvas>
    <div class="controls">
      <button id="btnPlay" class="active">Pause</button>
      <button id="btnCam" class="active">Follow Cam</button>
      <button id="btnLidar" class="active">21-LiDAR Rays</button>
      <button id="btnGhost" class="active">VER #1 Ghost</button>
      <button id="btnLine">Show Hidden Raceline</button>
      <button id="btnSpeed">1.0x</button>
      <input type="range" id="scrubber" min="0" max="100" value="0" />
      <span id="timeLabel" style="font-size:12px;width:95px;text-align:right;font-variant-numeric:tabular-nums;">0.00s</span>
    </div>
  </div>

  <div class="hud-card">
    <div class="speed-row">
      <div><span class="spd-val" id="hudSpd">0.0</span> <span style="font-size:12px;color:#94a3b8;">km/h</span></div>
      <div class="gear-val" id="hudGear">G1</div>
    </div>
    <div class="bar-group">
      <div class="bar-row"><span>THROTTLE</span><div class="bar-track"><div class="bar-fill-thr" id="barThr"></div></div></div>
      <div class="bar-row"><span>BRAKE</span><div class="bar-track"><div class="bar-fill-brk" id="barBrk"></div></div></div>
    </div>
    <div class="kv-table">
      <div class="kv-label">Progress</div><div class="kv-val" id="hudProg">0.0%</div>
      <div class="kv-label">VER Ref Speed</div><div class="kv-val" id="hudVerSpd">0.0 km/h</div>
      <div class="kv-label">Wall Clear L / R</div><div class="kv-val" id="hudWall">0.0m / 0.0m</div>
      <div class="kv-label">Long / Lat G</div><div class="kv-val" id="hudG">0.0g / 0.0g</div>
      <div class="kv-label">Policy Inputs</div><div class="kv-val" style="color:#22c55e;">53-D LiDAR+IMU</div>
      <div class="kv-label">Raceline Coords</div><div class="kv-val" style="color:#fbbf24;">HIDDEN</div>
    </div>
    <canvas id="miniCanvas" width="280" height="195"></canvas>
    <div class="legend-note">
      <strong style="color:#f43f5e;">Red Car:</strong> Sensor-Only RL Agent (Zero-Shot)<br/>
      <strong style="color:#38bdf8;">Cyan Car:</strong> Max Verstappen 2023 Lap 45 (86.993s)
    </div>
  </div>
</div>

<script>
const DATA = {data_json};
const TR = DATA.track;
const TJ = DATA.traj;
const N_FRAMES = TJ.t.length;

const simC = document.getElementById('simCanvas');
const simCtx = simC.getContext('2d');
const telC = document.getElementById('telCanvas');
const telCtx = telC.getContext('2d');
const miniC = document.getElementById('miniCanvas');
const miniCtx = miniC.getContext('2d');

const scrubber = document.getElementById('scrubber');
scrubber.max = N_FRAMES - 1;

let frameIdx = 0;
let playing = true;
let followCam = true;
let showLidar = true;
let showGhost = true;
let showRaceline = false;
let speedMult = 1.0;
const speeds = [0.5, 1.0, 2.0, 4.0];
let speedIdx = 1;

document.getElementById('btnPlay').onclick = (e) => {{
  playing = !playing;
  e.target.textContent = playing ? 'Pause' : 'Play';
  e.target.classList.toggle('active', playing);
}};
document.getElementById('btnCam').onclick = (e) => {{
  followCam = !followCam;
  e.target.textContent = followCam ? 'Follow Cam' : 'Full Circuit';
  e.target.classList.toggle('active', followCam);
}};
document.getElementById('btnLidar').onclick = (e) => {{
  showLidar = !showLidar;
  e.target.classList.toggle('active', showLidar);
}};
document.getElementById('btnGhost').onclick = (e) => {{
  showGhost = !showGhost;
  e.target.classList.toggle('active', showGhost);
}};
document.getElementById('btnLine').onclick = (e) => {{
  showRaceline = !showRaceline;
  e.target.classList.toggle('active', showRaceline);
}};
document.getElementById('btnSpeed').onclick = (e) => {{
  speedIdx = (speedIdx + 1) % speeds.length;
  speedMult = speeds[speedIdx];
  e.target.textContent = speedMult.toFixed(1) + 'x';
}};
scrubber.oninput = (e) => {{ frameIdx = parseFloat(e.target.value); }};

// Bounds for full-track / minimap
const minX = Math.min(...TR.lx), maxX = Math.max(...TR.lx);
const minY = Math.min(...TR.ly), maxY = Math.max(...TR.ly);
const midX = 0.5 * (minX + maxX), midY = 0.5 * (minY + maxY);

function lidarColor(norm) {{
  const t = Math.max(0, Math.min(1, norm));
  if (t < 0.35) {{
    const u = t / 0.35;
    return `rgb(245,${{Math.round(60 + 145*u)}},65)`;
  }}
  const u = (t - 0.35) / 0.65;
  return `rgb(${{Math.round(245*(1 - 0.85*u))}},${{Math.round(205 + 40*u)}},${{Math.round(65 + 185*u)}})`;
}}

function findGhostIdx(tSec) {{
  const tMod = tSec % TR.best_lap_s;
  let lo = 0, hi = TR.ver_t.length - 1;
  while (lo < hi) {{
    const mid = (lo + hi) >> 1;
    if (TR.ver_t[mid] < tMod) lo = mid + 1;
    else hi = mid;
  }}
  return lo % TR.rcx.length;
}}

function drawCar(ctx, sx, sy, psi, scale, fillCol) {{
  const L = Math.max(5.6 * scale, 10);
  const W = Math.max(2.1 * scale, 5);
  ctx.save();
  ctx.translate(sx, sy);
  ctx.rotate(-psi);
  ctx.beginPath();
  ctx.moveTo(-0.5*L, -0.45*W);
  ctx.lineTo(0.32*L, -0.45*W);
  ctx.lineTo(0.55*L, 0);
  ctx.lineTo(0.32*L, 0.45*W);
  ctx.lineTo(-0.5*L, 0.45*W);
  ctx.closePath();
  ctx.fillStyle = fillCol;
  ctx.fill();
  ctx.lineWidth = 1.6;
  ctx.strokeStyle = '#ffffff';
  ctx.stroke();
  ctx.restore();
}}

function render() {{
  const idx = Math.min(N_FRAMES - 1, Math.floor(frameIdx));
  const cx = TJ.x[idx], cy = TJ.y[idx], psi = TJ.psi[idx];
  const W = simC.width, H = simC.height;

  simCtx.fillStyle = '#090d16';
  simCtx.fillRect(0, 0, W, H);

  let camX = cx, camY = cy, scale = 2.55;
  if (!followCam) {{
    camX = midX; camY = midY;
    scale = Math.min((W - 80) / (maxX - minX), (H - 60) / (maxY - minY));
  }}
  const toSX = (wx) => (wx - camX) * scale + W * 0.5;
  const toSY = (wy) => H * 0.5 - (wy - camY) * scale;

  // Asphalt ribbon
  const nPts = TR.lx.length;
  simCtx.fillStyle = '#1c2536';
  for (let i = 0; i < nPts; i++) {{
    const j = (i + 1) % nPts;
    simCtx.beginPath();
    simCtx.moveTo(toSX(TR.lx[i]), toSY(TR.ly[i]));
    simCtx.lineTo(toSX(TR.lx[j]), toSY(TR.ly[j]));
    simCtx.lineTo(toSX(TR.rx[j]), toSY(TR.ry[j]));
    simCtx.lineTo(toSX(TR.rx[i]), toSY(TR.ry[i]));
    simCtx.closePath();
    simCtx.fill();
  }}

  // Left & Right walls
  for (const [arrX, arrY] of [[TR.lx, TR.ly], [TR.rx, TR.ry]]) {{
    simCtx.beginPath();
    for (let i = 0; i < nPts; i++) {{
      const sx = toSX(arrX[i]), sy = toSY(arrY[i]);
      if (i === 0) simCtx.moveTo(sx, sy); else simCtx.lineTo(sx, sy);
    }}
    simCtx.closePath();
    simCtx.strokeStyle = '#dbe4f0';
    simCtx.lineWidth = 2.0;
    simCtx.stroke();
  }}

  // Start/finish line
  simCtx.beginPath();
  simCtx.moveTo(toSX(TR.lx[0]), toSY(TR.ly[0]));
  simCtx.lineTo(toSX(TR.rx[0]), toSY(TR.ry[0]));
  simCtx.strokeStyle = '#fbbf24';
  simCtx.lineWidth = 4;
  simCtx.stroke();

  if (showRaceline) {{
    simCtx.beginPath();
    for (let i = 0; i < nPts; i++) {{
      const sx = toSX(TR.rcx[i]), sy = toSY(TR.rcy[i]);
      if (i === 0) simCtx.moveTo(sx, sy); else simCtx.lineTo(sx, sy);
    }}
    simCtx.closePath();
    simCtx.setLineDash([6, 5]);
    simCtx.strokeStyle = '#38bdf8';
    simCtx.lineWidth = 1.5;
    simCtx.stroke();
    simCtx.setLineDash([]);
  }}

  // Corner labels
  simCtx.fillStyle = '#fbbf24';
  simCtx.font = 'bold 11px sans-serif';
  for (const c of TR.corners) {{
    simCtx.fillText('T' + c.number, toSX(c.x) + 6, toSY(c.y) - 6);
  }}

  // Agent trail
  simCtx.beginPath();
  const startT = Math.max(0, idx - 260);
  for (let k = startT; k <= idx; k++) {{
    const sx = toSX(TJ.x[k]), sy = toSY(TJ.y[k]);
    if (k === startT) simCtx.moveTo(sx, sy); else simCtx.lineTo(sx, sy);
  }}
  simCtx.strokeStyle = 'rgba(244, 63, 94, 0.85)';
  simCtx.lineWidth = 2.4;
  simCtx.stroke();

  // 21-Beam LiDAR rays
  if (showLidar) {{
    const ox = toSX(cx), oy = toSY(cy);
    const ranges = TJ.lidar[idx];
    for (let r = 0; r < ranges.length; r++) {{
      const d = ranges[r];
      const ang = psi + TJ.ray_angles_rad[r];
      const hx = toSX(cx + d * Math.cos(ang));
      const hy = toSY(cy + d * Math.sin(ang));
      const col = lidarColor(d / TJ.max_range);
      simCtx.beginPath();
      simCtx.moveTo(ox, oy);
      simCtx.lineTo(hx, hy);
      simCtx.strokeStyle = col;
      simCtx.lineWidth = 1.3;
      simCtx.stroke();
      simCtx.beginPath();
      simCtx.arc(hx, hy, 2.8, 0, Math.PI * 2);
      simCtx.fillStyle = col;
      simCtx.fill();
    }}
  }}

  // Ghost car (Max Verstappen #1)
  const gIdx = findGhostIdx(TJ.t[idx]);
  if (showGhost) {{
    drawCar(simCtx, toSX(TR.rcx[gIdx]), toSY(TR.rcy[gIdx]), TR.rcpsi[gIdx], scale, '#38bdf8');
  }}

  // RL Agent car
  drawCar(simCtx, toSX(cx), toSY(cy), psi, scale, '#f43f5e');

  // Synchronized Speed Trace Chart
  const tw = telC.width, th = telC.height;
  telCtx.fillStyle = '#0e1422';
  telCtx.fillRect(0, 0, tw, th);
  const padL = 44, padR = 16, padT = 16, padB = 22;
  const plotW = tw - padL - padR, plotH = th - padT - padB;

  telCtx.strokeStyle = '#1e293b';
  telCtx.lineWidth = 1;
  for (const vTick of [100, 200, 300]) {{
    const py = padT + plotH * (1 - (vTick - 40) / 300);
    telCtx.beginPath(); telCtx.moveTo(padL, py); telCtx.lineTo(tw - padR, py); telCtx.stroke();
    telCtx.fillStyle = '#64748b'; telCtx.font = '10px monospace';
    telCtx.fillText(vTick + '', 8, py + 3);
  }}

  // Verstappen speed profile
  telCtx.beginPath();
  for (let i = 0; i < TR.s_m.length; i++) {{
    const px = padL + (TR.s_m[i] / TR.length_m) * plotW;
    const py = padT + plotH * (1 - (TR.ver_v[i] - 40) / 300);
    if (i === 0) telCtx.moveTo(px, py); else telCtx.lineTo(px, py);
  }}
  telCtx.strokeStyle = '#38bdf8'; telCtx.lineWidth = 1.6; telCtx.stroke();

  // Agent speed trace up to current frame
  telCtx.beginPath();
  for (let k = 0; k <= idx; k++) {{
    const px = padL + Math.min(1, TJ.prog[k] / TR.length_m) * plotW;
    const py = padT + plotH * (1 - (TJ.spd[k] - 40) / 300);
    if (k === 0) telCtx.moveTo(px, py); else telCtx.lineTo(px, py);
  }}
  telCtx.strokeStyle = '#f43f5e'; telCtx.lineWidth = 2.0; telCtx.stroke();

  // Cursor line
  const curPX = padL + Math.min(1, TJ.prog[idx] / TR.length_m) * plotW;
  telCtx.beginPath(); telCtx.moveTo(curPX, padT); telCtx.lineTo(curPX, padT + plotH);
  telCtx.strokeStyle = '#fbbf24'; telCtx.lineWidth = 1.4; telCtx.stroke();
  telCtx.fillStyle = '#94a3b8'; telCtx.font = '11px sans-serif';
  telCtx.fillText('Speed (km/h) vs Lap Distance — Cyan: Verstappen Fastest | Red: RL Agent (Zero-Shot)', padL + 6, 13);

  // Minimap
  const mw = miniC.width, mh = miniC.height;
  miniCtx.fillStyle = '#090d16';
  miniCtx.fillRect(0, 0, mw, mh);
  const mScale = Math.min((mw - 24) / (maxX - minX), (mh - 24) / (maxY - minY));
  const mSX = (wx) => mw * 0.5 + (wx - midX) * mScale;
  const mSY = (wy) => mh * 0.5 - (wy - midY) * mScale;

  miniCtx.beginPath();
  for (let i = 0; i < TR.cx.length; i++) {{
    const sx = mSX(TR.cx[i]), sy = mSY(TR.cy[i]);
    if (i === 0) miniCtx.moveTo(sx, sy); else miniCtx.lineTo(sx, sy);
  }}
  miniCtx.closePath();
  miniCtx.strokeStyle = '#475569'; miniCtx.lineWidth = 2.5; miniCtx.stroke();

  if (showGhost) {{
    miniCtx.beginPath();
    miniCtx.arc(mSX(TR.rcx[gIdx]), mSY(TR.rcy[gIdx]), 4.5, 0, Math.PI * 2);
    miniCtx.fillStyle = '#38bdf8'; miniCtx.fill();
  }}
  miniCtx.beginPath();
  miniCtx.arc(mSX(cx), mSY(cy), 5, 0, Math.PI * 2);
  miniCtx.fillStyle = '#f43f5e'; miniCtx.fill();

  // HUD text updates
  document.getElementById('hudSpd').textContent = TJ.spd[idx].toFixed(1);
  document.getElementById('hudGear').textContent = 'G' + TJ.gear[idx];
  document.getElementById('barThr').style.width = TJ.thr[idx] + '%';
  document.getElementById('barBrk').style.width = TJ.brk[idx] + '%';
  document.getElementById('hudProg').textContent = Math.min(100, (TJ.prog[idx] / TR.length_m) * 100).toFixed(1) + '%';
  document.getElementById('hudVerSpd').textContent = TJ.exp_spd[idx].toFixed(1) + ' km/h';
  document.getElementById('hudWall').textContent = TJ.d_l[idx].toFixed(1) + 'm / ' + TJ.d_r[idx].toFixed(1) + 'm';
  document.getElementById('hudG').textContent = (TJ.ax_g[idx]>=0?'+':'') + TJ.ax_g[idx].toFixed(1) + 'g / ' + (TJ.ay_g[idx]>=0?'+':'') + TJ.ay_g[idx].toFixed(1) + 'g';
  document.getElementById('timeLabel').textContent = TJ.t[idx].toFixed(2) + 's';
  scrubber.value = idx;
}}

let lastTS = performance.now();
function loop(now) {{
  const dt = (now - lastTS) / 1000.0;
  lastTS = now;
  if (playing) {{
    frameIdx += dt * 10.0 * speedMult;
    if (frameIdx >= N_FRAMES) frameIdx = 0;
  }}
  render();
  requestAnimationFrame(loop);
}}
requestAnimationFrame(loop);
</script>
</body>
</html>
"""
    with open(out_html, "w", encoding="utf-8") as f:
        f.write(html)
    return out_html
