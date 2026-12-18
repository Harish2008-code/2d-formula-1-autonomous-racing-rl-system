"""Strict train (21 circuits, 105 laps) vs. held-out test (Yas Marina, 5 laps) dataset loader."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

from f1_racing_rl.config import (
    CIRCUITS_2023,
    PROCESSED_DATA_DIR,
    TEST_CIRCUIT_ID,
    CircuitSpec,
)
from f1_racing_rl.env.track import Track2D


def _load_track_by_spec(spec: CircuitSpec, processed_dir: Path = PROCESSED_DATA_DIR) -> Track2D:
    npz_path = Path(processed_dir) / f"{spec.round_number:02d}_{spec.circuit_id}.npz"
    meta_path = Path(processed_dir) / f"{spec.round_number:02d}_{spec.circuit_id}_meta.json"
    if not npz_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Processed data not found for {spec.gp_name} ({npz_path}). Run scripts/collect_data.py first."
        )
    return Track2D.from_processed_files(npz_path, meta_path)


def load_training_tracks(processed_dir: Path = PROCESSED_DATA_DIR) -> List[Track2D]:
    """Load strictly the 21 training circuits (105 expert laps). Never includes Yas Marina."""
    tracks: List[Track2D] = []
    for spec in CIRCUITS_2023:
        if spec.is_test or spec.circuit_id == TEST_CIRCUIT_ID:
            continue
        track = _load_track_by_spec(spec, processed_dir)
        assert not track.is_test and track.circuit_id != TEST_CIRCUIT_ID, (
            "CRITICAL DATA LEAKAGE GUARD: Held-out test circuit appeared in training split!"
        )
        tracks.append(track)
    assert len(tracks) == 21, f"Expected exactly 21 training circuits, got {len(tracks)}"
    return tracks


def load_test_track(processed_dir: Path = PROCESSED_DATA_DIR) -> Track2D:
    """Load the held-out test circuit: Yas Marina Circuit (Abu Dhabi Grand Prix)."""
    test_specs = [s for s in CIRCUITS_2023 if s.is_test and s.circuit_id == TEST_CIRCUIT_ID]
    assert len(test_specs) == 1, "Expected exactly 1 held-out test circuit (yas_marina)"
    track = _load_track_by_spec(test_specs[0], processed_dir)
    assert track.is_test and track.circuit_id == TEST_CIRCUIT_ID
    return track


def load_all_tracks_readonly(processed_dir: Path = PROCESSED_DATA_DIR) -> Dict[str, Track2D]:
    """Load all 22 circuits keyed by circuit_id (strictly for post-training evaluation/visualization)."""
    return {spec.circuit_id: _load_track_by_spec(spec, processed_dir) for spec in CIRCUITS_2023}
