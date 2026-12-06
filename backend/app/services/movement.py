import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from .sampling_sequences import build_sampling_aware_sequences


PROJECT_ROOT = Path(__file__).resolve().parents[3]

MOVEMENT_SCRIPT = PROJECT_ROOT / "build_clean_movement_v4.py"
SEQUENCE_SCRIPT = PROJECT_ROOT / "build_sequences_v4_interpolated.py"


def read_detection_timing(results_dir: Path) -> dict:
    """Read persisted Roboflow source/sampling FPS information."""
    summary_path = Path(results_dir) / "roboflow_summary.json"
    if not summary_path.is_file():
        return {"source_video_fps": 30.0, "sampling_fps_requested": None}
    try:
        data = json.loads(summary_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError(f"Could not read Roboflow timing summary: {exc}") from exc
    source_fps = float(data.get("source_video_fps") or 30.0)
    sampling_fps = data.get("sampling_fps_requested")
    sampling_fps = float(sampling_fps) if sampling_fps is not None else None
    if source_fps <= 0 or (sampling_fps is not None and sampling_fps <= 0):
        raise ValueError("Invalid FPS values in roboflow_summary.json")
    return {"source_video_fps": source_fps, "sampling_fps_requested": sampling_fps}


def run_script(command, script_name, results_dir):

    print(f"Starting {script_name}...")

    result = subprocess.run(
        command,
        cwd=str(results_dir.parent),
        capture_output=True,
        text=True,
        timeout=3600,
        check=False,
    )

    log_path = results_dir / f"{Path(script_name).stem}_backend.log"

    log_path.write_text(
        result.stdout
        + "\n\n===== STDERR =====\n"
        + result.stderr,
        encoding="utf-8",
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"{script_name} failed.\n"
            f"Check log: {log_path}\n\n"
            f"{result.stderr[-3000:]}"
        )

    print(f"{script_name} completed successfully.")

    return result.stdout


def run_movement_pipeline(job_dir: Path):

    job_dir = Path(job_dir).resolve()
    results_dir = job_dir / "results"

    results_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    coordinate_csv = (
        results_dir / "badminton_coordinates_v4.csv"
    )

    if not coordinate_csv.exists():
        raise FileNotFoundError(
            f"Roboflow coordinate CSV is missing: {coordinate_csv}"
        )

    if not MOVEMENT_SCRIPT.exists():
        raise FileNotFoundError(
            f"Movement script not found: {MOVEMENT_SCRIPT}"
        )

    if not SEQUENCE_SCRIPT.exists():
        raise FileNotFoundError(
            f"Sequence script not found: {SEQUENCE_SCRIPT}"
        )

    # ------------------------------------------------
    # STEP 1: MOVEMENT FEATURE GENERATION
    # ------------------------------------------------

    clean_csv = (
        results_dir /
        "badminton_movement_features_v4_clean.csv"
    )

    timing = read_detection_timing(results_dir)
    source_fps = float(timing["source_video_fps"])
    sampling_fps = timing["sampling_fps_requested"]
    sample_stride = (
        max(1, int(round(source_fps / sampling_fps)))
        if sampling_fps is not None and sampling_fps < source_fps
        else 1
    )

    movement_command = [
        sys.executable,
        str(MOVEMENT_SCRIPT),
        "--input",
        str(coordinate_csv),
        "--output",
        str(clean_csv),
        "--fps",
        str(source_fps),
        "--sample-stride",
        str(sample_stride),
    ]

    run_script(
        movement_command,
        MOVEMENT_SCRIPT.name,
        results_dir,
    )

    if not clean_csv.exists():
        raise FileNotFoundError(
            "Movement feature CSV was not generated."
        )

    # ------------------------------------------------
    # STEP 2: MOVEMENT SEQUENCE GENERATION
    # ------------------------------------------------

    sequence_npz = (
        results_dir /
        "movement_sequences_v4_interpolated.npz"
    )

    sequence_metadata = (
        results_dir /
        "movement_sequences_v4_interpolated_metadata.csv"
    )

    if sampling_fps is not None and sampling_fps < source_fps * 0.95:
        # Sampled detections have sparse source frame IDs. Use the validated
        # time-aware builder rather than the legacy full-frame-only builder.
        sequence_summary = build_sampling_aware_sequences(
            movement_csv=clean_csv,
            results_dir=results_dir,
            source_fps=source_fps,
            sampling_fps=sampling_fps,
        )
        sequence_mode = "sampling_aware_interpolated"
    else:
        sequence_command = [
            sys.executable,
            str(SEQUENCE_SCRIPT),
        ]
        run_script(
            sequence_command,
            SEQUENCE_SCRIPT.name,
            results_dir,
        )
        sequence_summary = {"status": "completed", "sequence_mode": "full_frame"}
        sequence_mode = "full_frame"

    # ------------------------------------------------
    # STEP 3: VERIFY OUTPUT FILES
    # ------------------------------------------------

    required_outputs = [
        clean_csv,
        sequence_npz,
        sequence_metadata,
    ]

    for output in required_outputs:

        if not output.exists():
            raise FileNotFoundError(
                f"Expected output missing: {output}"
            )

        if output.stat().st_size == 0:
            raise ValueError(
                f"Output file is empty: {output.name}"
            )

    # ------------------------------------------------
    # STEP 4: VERIFY DATA
    # ------------------------------------------------

    movement_data = pd.read_csv(clean_csv)
    sequence_data = pd.read_csv(sequence_metadata)

    with np.load(sequence_npz, allow_pickle=False) as data:

        if "X" not in data:
            raise ValueError(
                "Sequence NPZ does not contain the X array."
            )

        X = data["X"]

        if X.ndim != 3:
            raise ValueError(
                f"Unexpected sequence array shape: {X.shape}"
            )

        sequence_count = int(X.shape[0])
        frames_per_sequence = int(X.shape[1])
        features_per_frame = int(X.shape[2])

    if sequence_count != len(sequence_data):
        raise ValueError(
            "Sequence NPZ count does not match metadata CSV."
        )

    # ------------------------------------------------
    # STEP 5: RETURN SUMMARY
    # ------------------------------------------------

    summary = {
        "job_id": job_dir.name,
        "status": "completed",

        "movement_rows": int(len(movement_data)),

        "sequence_count": sequence_count,
        "frames_per_sequence": frames_per_sequence,
        "features_per_frame": features_per_frame,
        "sequence_mode": sequence_mode,
        "source_video_fps": source_fps,
        "inference_sampling_fps": sampling_fps,
        "sampling_sequence_summary": sequence_summary,

        "clean_movement_file": clean_csv.name,
        "sequence_file": sequence_npz.name,
        "sequence_metadata_file": sequence_metadata.name,

        "movement_summary_file":
            "badminton_movement_features_v4_clean_summary.json",
    }

    print("=" * 55)
    print("MOVEMENT PIPELINE COMPLETED")
    print("=" * 55)
    print(summary)

    return summary