"""Time-aware movement-sequence builder for sampled Roboflow detections.

The detector may run below source-video FPS (for example 15 inference FPS on a
29.97/30 FPS video). This module keeps original source frame IDs, interpolates
only short gaps on the sampled observation lattice, and resamples accepted
2-second windows to the existing 60 x 11 sequence-model interface.

Interpolated values are estimates, not extra detections.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd


COURT_WIDTH_M = 5.18
COURT_LENGTH_M = 13.40
POSITION_COLUMNS = ["near_x_m", "near_y_m", "far_x_m", "far_y_m"]
FEATURE_NAMES = [
    "near_x_norm",
    "near_y_norm",
    "far_x_norm",
    "far_y_norm",
    "near_vx_mps",
    "near_vy_mps",
    "far_vx_mps",
    "far_vy_mps",
    "near_speed_mps",
    "far_speed_mps",
    "player_distance_m",
]
MODEL_SEQUENCE_LENGTH = 60
WINDOW_SECONDS = 2.0
WINDOW_STRIDE_SECONDS = 0.5
MAX_MISSING_SAMPLES_PER_GAP = 1
MAX_IMPUTED_SAMPLES_PER_WINDOW = 2


def _json_safe(value: Any) -> Any:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, (np.bool_,)):
        return bool(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def build_sampling_aware_sequences(
    movement_csv: Path,
    results_dir: Path,
    source_fps: float,
    sampling_fps: float,
) -> dict[str, Any]:
    """Build 60x11 sequences from lower-FPS observations.

    The frame column must contain original one-based source-video frame IDs.
    A single missing sampled observation between two observed points may be
    interpolated. Longer gaps split the trajectory and are never bridged.
    """
    movement_csv = Path(movement_csv)
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)

    if not movement_csv.is_file():
        raise FileNotFoundError(f"Movement feature CSV not found: {movement_csv}")
    if not (math.isfinite(source_fps) and source_fps > 0):
        raise ValueError(f"Invalid source video FPS: {source_fps}")
    if not (math.isfinite(sampling_fps) and sampling_fps > 0):
        raise ValueError(f"Invalid sampling FPS: {sampling_fps}")
    if sampling_fps >= source_fps:
        raise ValueError("Sampling-aware sequence builder requires sampling_fps < source_fps")

    frame_step = max(1, int(round(source_fps / sampling_fps)))
    effective_sampling_fps = source_fps / frame_step
    window_samples = max(2, int(round(effective_sampling_fps * WINDOW_SECONDS)))
    stride_samples = max(1, int(round(effective_sampling_fps * WINDOW_STRIDE_SECONDS)))

    df = pd.read_csv(movement_csv)
    required = {"segment_id", "frame", *POSITION_COLUMNS}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Movement CSV missing columns: {sorted(missing)}")

    if "time_seconds" not in df.columns:
        df["time_seconds"] = pd.to_numeric(df["frame"], errors="coerce") / source_fps

    df["frame"] = pd.to_numeric(df["frame"], errors="coerce")
    df["time_seconds"] = pd.to_numeric(df["time_seconds"], errors="coerce")
    for column in POSITION_COLUMNS:
        df[column] = pd.to_numeric(df[column], errors="coerce")

    df = df.dropna(subset=["segment_id", "frame", "time_seconds"]).copy()
    df["frame"] = df["frame"].round().astype(int)
    df = df.sort_values(["segment_id", "frame"]).drop_duplicates(
        ["segment_id", "frame"], keep="last"
    )

    sequences: list[np.ndarray] = []
    metadata: list[dict[str, Any]] = []
    diagnostic: dict[str, Any] = {
        "status": "started",
        "source_video_fps": float(source_fps),
        "requested_sampling_fps": float(sampling_fps),
        "effective_sampling_fps": round(float(effective_sampling_fps), 5),
        "source_frame_step": int(frame_step),
        "source_sample_interval_seconds": round(frame_step / source_fps, 6),
        "source_window_samples": int(window_samples),
        "source_window_duration_seconds": float(WINDOW_SECONDS),
        "source_window_stride_samples": int(stride_samples),
        "max_missing_samples_per_gap": int(MAX_MISSING_SAMPLES_PER_GAP),
        "max_imputed_samples_per_window": int(MAX_IMPUTED_SAMPLES_PER_WINDOW),
        "model_output_frames": int(MODEL_SEQUENCE_LENGTH),
        "model_output_features": int(len(FEATURE_NAMES)),
        "complete_observation_rows": 0,
        "windows_examined": 0,
        "windows_rejected_missing_positions": 0,
        "windows_rejected_interpolation_limit": 0,
        "windows_created": 0,
    }

    sequence_id = 0
    split_threshold = frame_step * (MAX_MISSING_SAMPLES_PER_GAP + 1)

    for segment_id, group in df.groupby("segment_id", sort=True):
        observed = group.dropna(subset=POSITION_COLUMNS).copy()
        observed = observed.sort_values("frame").drop_duplicates("frame")
        if observed.empty:
            continue

        diagnostic["complete_observation_rows"] += int(len(observed))
        observed_frames = observed["frame"].to_numpy(dtype=int)
        cuts = np.where(np.diff(observed_frames) > split_threshold)[0] + 1

        for run in np.split(observed, cuts):
            run = run.sort_values("frame").drop_duplicates("frame")
            if len(run) < window_samples:
                continue

            first_frame = int(run["frame"].iloc[0])
            last_frame = int(run["frame"].iloc[-1])
            grid_frames = np.arange(first_frame, last_frame + 1, frame_step, dtype=int)
            if len(grid_frames) < window_samples:
                continue

            aligned = run.set_index("frame").reindex(grid_frames)
            aligned.index.name = "frame"
            observed_mask = aligned[POSITION_COLUMNS].notna().all(axis=1)
            # Require that the samples actually lie on the source-frame lattice.
            if int(observed_mask.sum()) < window_samples:
                continue

            original_positions = aligned[POSITION_COLUMNS].copy()
            imputed_any = pd.Series(False, index=aligned.index)
            for column in POSITION_COLUMNS:
                before = aligned[column].isna()
                aligned[column] = aligned[column].interpolate(
                    method="linear",
                    limit=MAX_MISSING_SAMPLES_PER_GAP,
                    limit_area="inside",
                )
                imputed_any |= before & aligned[column].notna()

            complete = aligned[POSITION_COLUMNS].notna().all(axis=1).to_numpy(bool)
            sample_times = grid_frames.astype(float) / float(source_fps)
            # Split on any residual long missing position run.
            transitions = np.where(np.diff(complete.astype(int)) != 0)[0] + 1
            sub_starts = np.r_[0, transitions]
            sub_ends = np.r_[transitions, len(grid_frames)]

            for sub_start, sub_end in zip(sub_starts, sub_ends):
                if not complete[sub_start:sub_end].all():
                    continue
                if sub_end - sub_start < window_samples:
                    continue

                sub_positions = aligned.iloc[sub_start:sub_end][POSITION_COLUMNS].to_numpy(float)
                sub_frames = grid_frames[sub_start:sub_end]
                sub_times = sample_times[sub_start:sub_end]
                sub_imputed = imputed_any.iloc[sub_start:sub_end].to_numpy(bool)

                for window_start in range(0, len(sub_positions) - window_samples + 1, stride_samples):
                    diagnostic["windows_examined"] += 1
                    window_end = window_start + window_samples
                    source_window = sub_positions[window_start:window_end]
                    time_window = sub_times[window_start:window_end]
                    frame_window = sub_frames[window_start:window_end]
                    imputed_count = int(sub_imputed[window_start:window_end].sum())

                    if not np.isfinite(source_window).all() or not np.isfinite(time_window).all():
                        diagnostic["windows_rejected_missing_positions"] += 1
                        continue
                    if np.any(np.diff(time_window) <= 0):
                        diagnostic["windows_rejected_missing_positions"] += 1
                        continue
                    if imputed_count > MAX_IMPUTED_SAMPLES_PER_WINDOW:
                        diagnostic["windows_rejected_interpolation_limit"] += 1
                        continue

                    output_times = np.linspace(float(time_window[0]), float(time_window[-1]), MODEL_SEQUENCE_LENGTH)
                    expanded = np.column_stack([
                        np.interp(output_times, time_window, source_window[:, column])
                        for column in range(4)
                    ])

                    near_x = np.clip(expanded[:, 0], 0.0, COURT_WIDTH_M)
                    near_y = np.clip(expanded[:, 1], 0.0, COURT_LENGTH_M)
                    far_x = np.clip(expanded[:, 2], 0.0, COURT_WIDTH_M)
                    far_y = np.clip(expanded[:, 3], 0.0, COURT_LENGTH_M)

                    near_vx = np.gradient(near_x, output_times)
                    near_vy = np.gradient(near_y, output_times)
                    far_vx = np.gradient(far_x, output_times)
                    far_vy = np.gradient(far_y, output_times)
                    near_speed = np.hypot(near_vx, near_vy)
                    far_speed = np.hypot(far_vx, far_vy)
                    player_distance = np.hypot(near_x - far_x, near_y - far_y)

                    feature_matrix = np.column_stack([
                        near_x / COURT_WIDTH_M,
                        near_y / COURT_LENGTH_M,
                        far_x / COURT_WIDTH_M,
                        far_y / COURT_LENGTH_M,
                        near_vx,
                        near_vy,
                        far_vx,
                        far_vy,
                        near_speed,
                        far_speed,
                        player_distance,
                    ])
                    feature_matrix = np.nan_to_num(
                        feature_matrix, nan=0.0, posinf=0.0, neginf=0.0
                    ).astype(np.float32)
                    sequences.append(feature_matrix)
                    metadata.append({
                        "sequence_id": sequence_id,
                        "segment_id": _json_safe(segment_id),
                        "start_frame": int(frame_window[0]),
                        "end_frame": int(frame_window[-1]),
                        "observed_time_span_seconds": round(float(time_window[-1] - time_window[0]), 6),
                        "source_sampling_fps": round(float(effective_sampling_fps), 5),
                        "source_samples_in_window": int(window_samples),
                        "actual_source_samples": int(window_samples - imputed_count),
                        "interpolated_source_samples": int(imputed_count),
                        "model_output_frames": int(MODEL_SEQUENCE_LENGTH),
                        "model_output_features": int(len(FEATURE_NAMES)),
                    })
                    sequence_id += 1

    X = (
        np.stack(sequences).astype(np.float32)
        if sequences
        else np.empty((0, MODEL_SEQUENCE_LENGTH, len(FEATURE_NAMES)), dtype=np.float32)
    )

    npz_path = results_dir / "movement_sequences_v4_interpolated.npz"
    metadata_path = results_dir / "movement_sequences_v4_interpolated_metadata.csv"
    diagnostics_path = results_dir / "sampling_sequence_diagnostics.json"

    np.savez_compressed(npz_path, X=X)
    pd.DataFrame(metadata).to_csv(metadata_path, index=False)

    # Keep the diagnostic counter consistent with the NPZ tensor and metadata.
    diagnostic["windows_created"] = int(len(sequences))
    diagnostic.update({
        "status": "completed" if len(sequences) else "no_valid_sequences",
        "sequence_count": int(len(sequences)),
        "tensor_shape": list(X.shape),
        "sequence_file": npz_path.name,
        "sequence_metadata_file": metadata_path.name,
        "important_note": (
            "60-step outputs are time-resampled from observed sampled detections. "
            "Interpolated values are estimates and do not add detector observations."
        ),
    })
    diagnostics_path.write_text(
        json.dumps(_json_safe(diagnostic), indent=2), encoding="utf-8"
    )

    if len(sequences) == 0:
        raise RuntimeError(
            "Sampling-aware sequence generation produced zero valid windows. "
            f"Diagnostics: {diagnostics_path}"
        )

    return diagnostic
