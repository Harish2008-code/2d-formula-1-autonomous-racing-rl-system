"""Collect real 2023 F1 telemetry for Max Verstappen across all 22 completed circuits (110 laps)."""

from __future__ import annotations

from collections import deque
import bisect
import gc
import json
import re
import time
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any, Deque, Dict, List, Optional, Set, Tuple

import numpy as np
import requests

from f1_racing_rl.config import (
    CIRCUITS_2023,
    DRIVER_CODE,
    DRIVER_NUMBER,
    LAPS_PER_CIRCUIT,
    RAW_DATA_DIR,
    SEASON_YEAR,
    CircuitSpec,
)

OPENF1_BASE = "https://api.openf1.org/v1"
MULTIVIEWER_BASE = "https://api.multiviewer.app/api/v1/circuits"


def _parse_iso(ts: str) -> datetime:
    """Parse ISO-8601 timestamp from OpenF1 into timezone-aware datetime."""
    return datetime.fromisoformat(ts.replace("Z", "+00:00"))


def _format_iso(dt: datetime) -> str:
    """Format datetime for OpenF1 query parameter."""
    return dt.strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "+00:00"


def _parse_laptime_str(mm_ss: str) -> Optional[float]:
    """Convert 'M:SS.mmm' string from Race Control message into seconds."""
    m = re.match(r"^(\d+):(\d{2}\.\d{3})$", mm_ss.strip())
    if not m:
        return None
    return int(m.group(1)) * 60.0 + float(m.group(2))


class TelemetryCollector:
    """Fetches and caches Max Verstappen's 5 fastest valid race laps for each 2023 circuit."""

    def __init__(
        self,
        raw_dir: Path = RAW_DATA_DIR,
        max_openf1_per_min: int = 27,
    ) -> None:
        self.raw_dir = Path(raw_dir)
        self.raw_dir.mkdir(parents=True, exist_ok=True)
        self.max_openf1_per_min = max_openf1_per_min
        self._openf1_timestamps: Deque[float] = deque()
        self.http = requests.Session()
        self.http.headers.update({"User-Agent": "FastF1/3.9.2 F1RacingRL/1.0"})

    def _throttle_openf1(self) -> None:
        """Respect OpenF1's 30 requests/minute and 3 requests/second limits."""
        now = time.time()
        while self._openf1_timestamps and (now - self._openf1_timestamps[0]) > 61.0:
            self._openf1_timestamps.popleft()

        if len(self._openf1_timestamps) >= self.max_openf1_per_min:
            sleep_for = 61.2 - (now - self._openf1_timestamps[0])
            if sleep_for > 0:
                time.sleep(sleep_for)
            now = time.time()
            while self._openf1_timestamps and (now - self._openf1_timestamps[0]) > 61.0:
                self._openf1_timestamps.popleft()

        if self._openf1_timestamps and (now - self._openf1_timestamps[-1]) < 0.38:
            time.sleep(0.38 - (now - self._openf1_timestamps[-1]))

        self._openf1_timestamps.append(time.time())

    def _get_json(self, url: str, params: Optional[Dict[str, Any]] = None, retries: int = 6) -> Any:
        """Rate-limited GET with sliding-window pacing and 429/5xx backoff."""
        is_openf1 = "api.openf1.org" in url
        for attempt in range(retries):
            if is_openf1:
                self._throttle_openf1()
            else:
                time.sleep(0.12)
            try:
                resp = self.http.get(url, params=params, timeout=45)
                if resp.status_code == 200:
                    return resp.json()
                if resp.status_code == 429:
                    time.sleep(16.0 + 5.0 * attempt)
                    continue
                if resp.status_code in (500, 502, 503, 504):
                    time.sleep(2.0 * (attempt + 1))
                    continue
                resp.raise_for_status()
            except requests.RequestException:
                if attempt == retries - 1:
                    raise
                time.sleep(2.5 * (attempt + 1))
        raise RuntimeError(f"Failed GET after {retries} retries: {url}")

    @staticmethod
    def _extract_deleted_laps_and_times(race_control: List[Dict[str, Any]]) -> Tuple[Set[int], List[float]]:
        """Parse FIA Race Control messages to identify any deleted laps for Car 1 (VER)."""
        deleted_lap_nums: Set[int] = set()
        deleted_durations: List[float] = []
        if not isinstance(race_control, list):
            return deleted_lap_nums, deleted_durations

        for msg_obj in race_control:
            text = (msg_obj.get("message") or "").upper()
            if "DELETED" not in text:
                continue
            if "CAR 1 " not in text and "CAR 1(" not in text and msg_obj.get("driver_number") != DRIVER_NUMBER:
                continue

            lap_match = re.search(r"LAP\s+(\d+)", text)
            if lap_match:
                deleted_lap_nums.add(int(lap_match.group(1)))

            time_match = re.search(r"TIME\s+(\d+:\d{2}\.\d{3})\s+DELETED", text)
            if time_match:
                sec = _parse_laptime_str(time_match.group(1))
                if sec is not None:
                    deleted_durations.append(sec)

        return deleted_lap_nums, deleted_durations

    @staticmethod
    def _extract_pit_in_laps(stints: Any, max_race_lap: int) -> Set[int]:
        """Identify pit-in laps from tyre stint transitions."""
        pit_in: Set[int] = set()
        if not isinstance(stints, list):
            return pit_in
        sorted_stints = sorted(stints, key=lambda s: s.get("stint_number") or 0)
        for st in sorted_stints[:-1]:
            lap_end = st.get("lap_end")
            if lap_end is not None and int(lap_end) < max_race_lap:
                pit_in.add(int(lap_end))
        return pit_in

    @staticmethod
    def _has_pit_segment(lap: Dict[str, Any]) -> bool:
        """Check F1 mini-sector segment codes for pitlane status (2064)."""
        for key in ("segments_sector_1", "segments_sector_2", "segments_sector_3"):
            segs = lap.get(key)
            if isinstance(segs, list) and 2064 in segs:
                return True
        return False

    @staticmethod
    def _validate_telemetry_completeness(
        loc: List[Dict[str, Any]],
        car: List[Dict[str, Any]],
        start_dt: datetime,
        duration_s: float,
        official_length_m: float,
    ) -> bool:
        """Verify continuous telemetry coverage and closed-loop physical path length."""
        if len(loc) < 120 or len(car) < 120:
            return False

        ts = np.array([(_parse_iso(r["date"]) - start_dt).total_seconds() for r in loc])
        in_lap = (ts >= -0.3) & (ts <= duration_s + 0.3)
        if np.sum(in_lap) < 100:
            return False

        diffs = np.diff(ts[in_lap])
        if len(diffs) == 0 or np.max(diffs) > 2.5:
            return False

        xs = np.array([r["x"] for r in loc], dtype=float)[in_lap] / 10.0
        ys = np.array([r["y"] for r in loc], dtype=float)[in_lap] / 10.0
        path_len = float(np.sum(np.hypot(np.diff(xs), np.diff(ys))))

        if not (0.84 * official_length_m <= path_len <= 1.16 * official_length_m):
            return False
        return True

    @staticmethod
    def _slice_records(
        sorted_records: List[Dict[str, Any]],
        epoch_times: List[float],
        t_start_epoch: float,
        t_end_epoch: float,
    ) -> List[Dict[str, Any]]:
        i0 = bisect.bisect_left(epoch_times, t_start_epoch)
        i1 = bisect.bisect_right(epoch_times, t_end_epoch)
        return sorted_records[i0:i1]

    def collect_circuit(self, spec: CircuitSpec, force_refresh: bool = False) -> Dict[str, Any]:
        """Collect circuit geometry and Max Verstappen's 5 fastest valid race laps for one GP."""
        cache_path = self.raw_dir / f"{spec.round_number:02d}_{spec.circuit_id}.json"
        if cache_path.exists() and not force_refresh:
            with open(cache_path, "r", encoding="utf-8") as f:
                return json.load(f)

        # 1. Official 2023 circuit geometry from MultiViewer
        mv_data = self._get_json(f"{MULTIVIEWER_BASE}/{spec.circuit_key}/{SEASON_YEAR}")

        # 2. Race laps, stints, and Race Control messages from OpenF1
        laps_raw = self._get_json(
            f"{OPENF1_BASE}/laps",
            params={"session_key": spec.session_key, "driver_number": DRIVER_NUMBER},
        )
        stints_raw = self._get_json(
            f"{OPENF1_BASE}/stints",
            params={"session_key": spec.session_key, "driver_number": DRIVER_NUMBER},
        )
        rc_raw = self._get_json(
            f"{OPENF1_BASE}/race_control",
            params={"session_key": spec.session_key},
        )

        if not isinstance(laps_raw, list) or len(laps_raw) == 0:
            raise RuntimeError(f"No race laps returned for {spec.gp_name} (session_key={spec.session_key})")

        max_lap_num = max(int(l.get("lap_number") or 0) for l in laps_raw)
        pit_in_laps = self._extract_pit_in_laps(stints_raw, max_lap_num)
        deleted_nums, deleted_times = self._extract_deleted_laps_and_times(rc_raw)

        # 3. Filter strictly valid race laps
        candidates: List[Dict[str, Any]] = []
        for lap in laps_raw:
            lap_num = int(lap.get("lap_number") or 0)
            dur = lap.get("lap_duration")
            dt_start = lap.get("date_start")
            s1, s2, s3 = (
                lap.get("duration_sector_1"),
                lap.get("duration_sector_2"),
                lap.get("duration_sector_3"),
            )
            if lap_num <= 1 or dur is None or dur <= 0 or not dt_start:
                continue
            if s1 is None or s2 is None or s3 is None:
                continue
            if lap.get("is_pit_out_lap"):
                continue
            if lap_num in pit_in_laps or self._has_pit_segment(lap):
                continue
            if lap_num in deleted_nums:
                continue
            if any(abs(float(dur) - dt_del) <= 0.004 for dt_del in deleted_times):
                continue
            candidates.append(lap)

        candidates.sort(key=lambda l: float(l["lap_duration"]))
        if len(candidates) < LAPS_PER_CIRCUIT:
            raise RuntimeError(f"Insufficient valid laps ({len(candidates)}) for {spec.gp_name}")

        best_dur = float(candidates[0]["lap_duration"])
        candidates = [l for l in candidates if float(l["lap_duration"]) <= 1.12 * best_dur]

        # Batch fetch telemetry covering top-10 candidate laps in 2 requests total
        top_pool = candidates[: min(10, len(candidates))]
        pool_starts = [_parse_iso(l["date_start"]) for l in top_pool]
        pool_ends = [
            _parse_iso(l["date_start"]) + timedelta(seconds=float(l["lap_duration"]))
            for l in top_pool
        ]
        min_t0 = _format_iso(min(pool_starts) - timedelta(seconds=1.0))
        max_t1 = _format_iso(max(pool_ends) + timedelta(seconds=1.0))

        loc_all = self._get_json(
            f"{OPENF1_BASE}/location?session_key={spec.session_key}&driver_number={DRIVER_NUMBER}"
            f"&date>={min_t0}&date<={max_t1}"
        )
        car_all = self._get_json(
            f"{OPENF1_BASE}/car_data?session_key={spec.session_key}&driver_number={DRIVER_NUMBER}"
            f"&date>={min_t0}&date<={max_t1}"
        )
        if not isinstance(loc_all, list):
            loc_all = []
        if not isinstance(car_all, list):
            car_all = []

        loc_all.sort(key=lambda r: r["date"])
        car_all.sort(key=lambda r: r["date"])
        loc_epochs = [_parse_iso(r["date"]).timestamp() for r in loc_all]
        car_epochs = [_parse_iso(r["date"]).timestamp() for r in car_all]

        selected_laps: List[Dict[str, Any]] = []
        for lap in top_pool:
            if len(selected_laps) >= LAPS_PER_CIRCUIT:
                break
            start_dt = _parse_iso(lap["date_start"])
            dur_s = float(lap["lap_duration"])
            t0_ep = start_dt.timestamp() - 0.6
            t1_ep = start_dt.timestamp() + dur_s + 0.6
            loc = self._slice_records(loc_all, loc_epochs, t0_ep, t1_ep)
            car = self._slice_records(car_all, car_epochs, t0_ep, t1_ep)

            if not self._validate_telemetry_completeness(
                loc, car, start_dt, dur_s, spec.official_length_m
            ):
                continue

            selected_laps.append(
                {
                    "lap_number": int(lap["lap_number"]),
                    "lap_duration_s": dur_s,
                    "sector_1_s": float(lap["duration_sector_1"]),
                    "sector_2_s": float(lap["duration_sector_2"]),
                    "sector_3_s": float(lap["duration_sector_3"]),
                    "st_speed_kmh": lap.get("st_speed"),
                    "i1_speed_kmh": lap.get("i1_speed"),
                    "i2_speed_kmh": lap.get("i2_speed"),
                    "date_start": lap["date_start"],
                    "location": loc,
                    "car_data": car,
                }
            )

        del loc_all, car_all, loc_epochs, car_epochs
        gc.collect()

        if len(selected_laps) != LAPS_PER_CIRCUIT:
            raise RuntimeError(
                f"Expected {LAPS_PER_CIRCUIT} complete valid laps for {spec.gp_name}, got {len(selected_laps)}"
            )

        payload = {
            "season": SEASON_YEAR,
            "driver_number": DRIVER_NUMBER,
            "driver_code": DRIVER_CODE,
            "round_number": spec.round_number,
            "circuit_id": spec.circuit_id,
            "gp_name": spec.gp_name,
            "circuit_name": spec.circuit_name,
            "country": spec.country,
            "session_key": spec.session_key,
            "circuit_key": spec.circuit_key,
            "official_length_m": spec.official_length_m,
            "track_width_m": spec.track_width_m,
            "is_test": spec.is_test,
            "total_race_laps_completed": len(laps_raw),
            "valid_candidate_laps_count": len(candidates),
            "circuit_map": {
                "x_dm": mv_data.get("x", []),
                "y_dm": mv_data.get("y", []),
                "rotation_deg": float(mv_data.get("rotation") or 0.0),
                "corners": mv_data.get("corners", []),
            },
            "fastest_5_laps": selected_laps,
        }

        with open(cache_path, "w", encoding="utf-8") as f:
            json.dump(payload, f)

        return payload

    def collect_all_2023(self, force_refresh: bool = False, verbose: bool = True) -> List[Dict[str, Any]]:
        """Collect all 22 completed circuits (110 expert laps total)."""
        results: List[Dict[str, Any]] = []
        for spec in CIRCUITS_2023:
            t0 = time.time()
            data = self.collect_circuit(spec, force_refresh=force_refresh)
            dt = time.time() - t0
            laps_info = [
                f"L{l['lap_number']}:{l['lap_duration_s']:.3f}s"
                for l in data["fastest_5_laps"]
            ]
            split_tag = "TEST [HELD-OUT]" if spec.is_test else "TRAIN"
            if verbose:
                print(
                    f"[R{spec.round_number:02d}] {split_tag:15s} | {spec.gp_name:26s} | "
                    f"{', '.join(laps_info)} ({dt:.1f}s)",
                    flush=True,
                )
            results.append(data)
        return results
