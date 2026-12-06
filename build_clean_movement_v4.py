import argparse
import json
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd


# ============================================================
# CONFIGURATION
# ============================================================

COURT_WIDTH_M = 5.18
COURT_LENGTH_M = 13.40
COURT_MID_Y = COURT_LENGTH_M / 2

DEFAULT_FPS = 30.0

MAX_SEGMENT_GAP = 5
MAX_STEP_M_PER_FRAME = 0.50

EXPECTED_NEAR_Y = COURT_LENGTH_M * 0.25
EXPECTED_FAR_Y = COURT_LENGTH_M * 0.75

REQUIRED_COLUMNS = [
    "frame",
    "tracker_id",
    "class_name",
    "court_x_m",
    "court_y_m",
]


# ============================================================
# LOGGING
# ============================================================

def setup_logging(output_path):
    log_path = output_path.with_name(
        output_path.stem + "_debug.log"
    )

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(message)s",
        handlers=[
            logging.FileHandler(log_path, encoding="utf-8"),
            logging.StreamHandler(),
        ],
        force=True,
    )

    return log_path


# ============================================================
# JSON SERIALIZATION
# ============================================================

def json_safe(value):
    """
    Convert NumPy values into normal Python values.
    Prevents: Object of type int64 is not JSON serializable
    """

    if isinstance(value, np.generic):
        return value.item()

    if isinstance(value, np.ndarray):
        return value.tolist()

    if isinstance(value, Path):
        return str(value)

    raise TypeError(
        f"Object of type {type(value).__name__} is not JSON serializable"
    )


# ============================================================
# LOAD AND VALIDATE INPUT
# ============================================================

def load_coordinates(input_path):

    logging.info("Reading coordinate CSV: %s", input_path)

    if not input_path.exists():
        raise FileNotFoundError(
            f"Input CSV not found: {input_path}"
        )

    df = pd.read_csv(input_path)

    missing = [
        column
        for column in REQUIRED_COLUMNS
        if column not in df.columns
    ]

    if missing:
        raise ValueError(
            f"Missing required CSV columns: {missing}\n"
            f"Available columns: {list(df.columns)}"
        )

    for column in [
        "frame",
        "tracker_id",
        "court_x_m",
        "court_y_m",
    ]:
        df[column] = pd.to_numeric(
            df[column],
            errors="coerce"
        )

    df = df.dropna(
        subset=[
            "frame",
            "tracker_id",
            "court_x_m",
            "court_y_m",
        ]
    ).copy()

    df["frame"] = df["frame"].astype(int)

    # Remove invalid court coordinates.
    df = df[
        df["court_x_m"].between(0, COURT_WIDTH_M)
        & df["court_y_m"].between(0, COURT_LENGTH_M)
    ].copy()

    # Keep one record per player per frame.
    df = df.drop_duplicates(
        subset=["frame", "tracker_id"],
        keep="first"
    )

    df = df.sort_values(
        ["frame", "tracker_id"]
    ).reset_index(drop=True)

    if df.empty:
        raise ValueError(
            "No valid player coordinates found in the input CSV."
        )

    logging.info("Valid coordinate rows: %d", len(df))
    logging.info(
        "Unique frames: %d",
        df["frame"].nunique()
    )

    return df


# ============================================================
# AUTOMATIC VIDEO SEGMENTATION
# ============================================================

def detect_segments(df, max_gap=MAX_SEGMENT_GAP):

    frames = sorted(
        df["frame"].dropna().astype(int).unique().tolist()
    )

    if not frames:
        raise ValueError("No valid frames available for segmentation.")

    segments = []

    segment_start = frames[0]
    previous_frame = frames[0]
    segment_id = 1

    for frame in frames[1:]:

        if frame - previous_frame > max_gap:

            segments.append({
                "segment_id": int(segment_id),
                "start_frame": int(segment_start),
                "end_frame": int(previous_frame),
            })

            segment_id += 1
            segment_start = frame

        previous_frame = frame

    segments.append({
        "segment_id": int(segment_id),
        "start_frame": int(segment_start),
        "end_frame": int(previous_frame),
    })

    logging.info(
        "Automatically detected %d segments.",
        len(segments)
    )

    for segment in segments:
        logging.info(
            "Segment %d: frames %d-%d",
            segment["segment_id"],
            segment["start_frame"],
            segment["end_frame"],
        )

    return segments


# ============================================================
# SELECT NEAR AND FAR PLAYERS
# ============================================================

def select_player(candidates, expected_y):

    if candidates.empty:
        return None

    candidates = candidates.copy()

    candidates["distance_from_expected"] = (
        candidates["court_y_m"] - expected_y
    ).abs()

    selected = candidates.sort_values(
        "distance_from_expected"
    ).iloc[0]

    return selected


def build_frame_data(df, segments):

    rows = []

    for segment in segments:

        segment_id = int(segment["segment_id"])
        start_frame = int(segment["start_frame"])
        end_frame = int(segment["end_frame"])

        segment_df = df[
            df["frame"].between(
                start_frame,
                end_frame
            )
        ]

        grouped = {
            int(frame): group
            for frame, group in segment_df.groupby("frame")
        }

        for frame in range(start_frame, end_frame + 1):

            current = grouped.get(
                frame,
                pd.DataFrame(columns=df.columns)
            )

            near_candidates = current[
                current["court_y_m"] <= COURT_MID_Y
            ]

            far_candidates = current[
                current["court_y_m"] > COURT_MID_Y
            ]

            near = select_player(
                near_candidates,
                EXPECTED_NEAR_Y
            )

            far = select_player(
                far_candidates,
                EXPECTED_FAR_Y
            )

            row = {
                "segment_id": segment_id,
                "frame": int(frame),
                "time_seconds": float(frame / DEFAULT_FPS),

                "near_x_m": np.nan,
                "near_y_m": np.nan,
                "far_x_m": np.nan,
                "far_y_m": np.nan,

                "near_tracker_id": np.nan,
                "far_tracker_id": np.nan,
            }

            if near is not None:
                row.update({
                    "near_x_m": float(near["court_x_m"]),
                    "near_y_m": float(near["court_y_m"]),
                    "near_tracker_id": int(near["tracker_id"]),
                })

            if far is not None:
                row.update({
                    "far_x_m": float(far["court_x_m"]),
                    "far_y_m": float(far["court_y_m"]),
                    "far_tracker_id": int(far["tracker_id"]),
                })

            rows.append(row)

    result = pd.DataFrame(rows)

    if result.empty:
        raise ValueError(
            "Could not build frame-level movement data."
        )

    return result


# ============================================================
# REMOVE UNREALISTIC POSITION JUMPS
# ============================================================

def clean_position_jumps(
    df,
    max_step=MAX_STEP_M_PER_FRAME
):

    df = df.copy()

    for side in ["near", "far"]:

        x_col = f"{side}_x_m"
        y_col = f"{side}_y_m"

        for segment_id in df["segment_id"].unique():

            indices = df.index[
                df["segment_id"] == segment_id
            ].tolist()

            previous_position = None
            previous_frame = None

            for idx in indices:

                x = df.at[idx, x_col]
                y = df.at[idx, y_col]
                frame = int(df.at[idx, "frame"])

                if pd.isna(x) or pd.isna(y):
                    continue

                current_position = np.array(
                    [float(x), float(y)]
                )

                if previous_position is not None:

                    frame_gap = max(
                        1,
                        frame - previous_frame
                    )

                    distance = np.linalg.norm(
                        current_position - previous_position
                    )

                    allowed_distance = (
                        max_step * frame_gap
                    )

                    if distance > allowed_distance:

                        df.at[idx, x_col] = np.nan
                        df.at[idx, y_col] = np.nan

                        continue

                previous_position = current_position
                previous_frame = frame

    return df


# ============================================================
# CALCULATE SPEED, VELOCITY AND ACCELERATION
# ============================================================

def calculate_motion(df, fps, sample_stride=1):

    df = df.copy()

    for side in ["near", "far"]:

        x_col = f"{side}_x_m"
        y_col = f"{side}_y_m"

        df[f"{side}_vx_mps"] = np.nan
        df[f"{side}_vy_mps"] = np.nan
        df[f"{side}_speed_mps"] = np.nan
        df[f"{side}_acceleration_mps2"] = np.nan

        for segment_id in df["segment_id"].unique():

            mask = df["segment_id"] == segment_id

            segment = df.loc[mask].sort_values(
                "frame"
            )

            previous = None
            previous_speed = None
            previous_frame = None

            for idx, row in segment.iterrows():

                x = row[x_col]
                y = row[y_col]
                frame = int(row["frame"])

                # In sampled mode, intervening source-frame rows are expected
                # to have NaN coordinates. Do not reset the previous observed
                # position on these unsampled frames. Reset only after a gap
                # larger than the allowed sampled-observation interval.
                if pd.isna(x) or pd.isna(y):
                    if (
                        previous_frame is not None
                        and frame - previous_frame > max(1, int(sample_stride)) * 2
                    ):
                        previous = None
                        previous_speed = None
                        previous_frame = None
                    continue

                position = np.array(
                    [float(x), float(y)]
                )

                if previous is None:

                    previous = position
                    previous_frame = frame
                    continue

                frame_gap = frame - previous_frame

                if frame_gap <= 0:
                    previous = position
                    previous_frame = frame
                    previous_speed = None
                    continue

                # Allow adjacent sampled detections (e.g. every 2 source
                # frames at 15 FPS on a 30-FPS video), including one missed
                # sampled observation. Larger gaps start a new motion run.
                max_observation_gap = max(1, int(sample_stride)) * 2
                if frame_gap > max_observation_gap:
                    previous = position
                    previous_frame = frame
                    previous_speed = None
                    continue

                dt = frame_gap / fps

                displacement = position - previous

                vx = displacement[0] / dt
                vy = displacement[1] / dt

                speed = float(
                    np.linalg.norm(displacement) / dt
                )

                acceleration = np.nan

                if previous_speed is not None:
                    acceleration = (
                        speed - previous_speed
                    ) / dt

                df.at[idx, f"{side}_vx_mps"] = vx
                df.at[idx, f"{side}_vy_mps"] = vy
                df.at[idx, f"{side}_speed_mps"] = speed
                df.at[
                    idx,
                    f"{side}_acceleration_mps2"
                ] = acceleration

                previous = position
                previous_frame = frame
                previous_speed = speed

    # Distance between players.
    df["player_distance_m"] = np.nan

    valid = (
        df["near_x_m"].notna()
        & df["near_y_m"].notna()
        & df["far_x_m"].notna()
        & df["far_y_m"].notna()
    )

    df.loc[valid, "player_distance_m"] = np.sqrt(
        (
            df.loc[valid, "near_x_m"]
            - df.loc[valid, "far_x_m"]
        ) ** 2
        +
        (
            df.loc[valid, "near_y_m"]
            - df.loc[valid, "far_y_m"]
        ) ** 2
    )

    return df


# ============================================================
# SEGMENT SUMMARY
# ============================================================

def create_segment_summary(df, segments, fps):

    segment_summary = []

    for segment in segments:

        segment_id = int(segment["segment_id"])

        current = df[
            df["segment_id"] == segment_id
        ]

        near_valid = current["near_x_m"].notna().sum()
        far_valid = current["far_x_m"].notna().sum()

        segment_summary.append({

            # Explicit int conversion fixes NumPy int64 errors.
            "segment_id": int(segment_id),

            "start_frame": int(segment["start_frame"]),
            "end_frame": int(segment["end_frame"]),

            "total_frames": int(len(current)),

            "duration_seconds": float(
                len(current) / fps
            ),

            "near_player_valid_frames": int(near_valid),
            "far_player_valid_frames": int(far_valid),

            "near_average_speed_mps": float(
                current["near_speed_mps"].mean()
            ) if current["near_speed_mps"].notna().any() else None,

            "far_average_speed_mps": float(
                current["far_speed_mps"].mean()
            ) if current["far_speed_mps"].notna().any() else None,

            "near_max_speed_mps": float(
                current["near_speed_mps"].max()
            ) if current["near_speed_mps"].notna().any() else None,

            "far_max_speed_mps": float(
                current["far_speed_mps"].max()
            ) if current["far_speed_mps"].notna().any() else None,
        })

    return segment_summary


# ============================================================
# MAIN PIPELINE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="Build clean badminton movement features."
    )

    parser.add_argument(
        "--input",
        required=True,
        help="Input badminton coordinates CSV"
    )

    parser.add_argument(
        "--output",
        required=True,
        help="Output clean movement CSV"
    )

    parser.add_argument(
        "--fps",
        type=float,
        default=DEFAULT_FPS,
        help="Original source video FPS"
    )

    parser.add_argument(
        "--sample-stride",
        type=int,
        default=1,
        help="Source-frame interval between inference observations (1 for full-frame, 2 for 15 FPS on 30 FPS video)"
    )

    parser.add_argument(
        "--max-gap",
        type=int,
        default=MAX_SEGMENT_GAP,
        help="Maximum frame gap allowed inside a segment"
    )

    parser.add_argument(
        "--max-step",
        type=float,
        default=MAX_STEP_M_PER_FRAME,
        help="Maximum allowed movement in metres per frame"
    )

    args = parser.parse_args()

    if args.fps <= 0:
        raise ValueError("FPS must be greater than zero.")
    if args.sample_stride < 1:
        raise ValueError("Sample stride must be at least 1.")

    input_path = Path(args.input)
    output_path = Path(args.output)

    output_path.parent.mkdir(
        parents=True,
        exist_ok=True
    )

    log_path = setup_logging(output_path)

    start_time = time.time()

    logging.info("=" * 60)
    logging.info("BADMINTON MOVEMENT FEATURE PIPELINE")
    logging.info("=" * 60)

    # 1. Load coordinates.
    coordinates = load_coordinates(input_path)

    # 2. Detect segments automatically.
    segments = detect_segments(
        coordinates,
        max_gap=args.max_gap
    )

    # 3. Build frame-level player positions.
    movement = build_frame_data(
        coordinates,
        segments
    )

    # 4. Remove unrealistic jumps.
    movement = clean_position_jumps(
        movement,
        max_step=args.max_step
    )

    # 5. Calculate movement features.
    movement = calculate_motion(
        movement,
        fps=args.fps,
        sample_stride=args.sample_stride,
    )

    # Use actual FPS for timestamps.
    movement["time_seconds"] = (
        movement["frame"] / args.fps
    )

    # 6. Save movement CSV.
    movement = movement.sort_values(
        ["segment_id", "frame"]
    ).reset_index(drop=True)

    movement.to_csv(
        output_path,
        index=False
    )

    logging.info(
        "Movement CSV saved: %s",
        output_path
    )

    # 7. Create summary.
    segment_summary = create_segment_summary(
        movement,
        segments,
        args.fps
    )

    elapsed = time.time() - start_time

    summary = {
        "input_file": str(input_path),
        "output_file": str(output_path),

        "fps": float(args.fps),

        "court_width_m": COURT_WIDTH_M,
        "court_length_m": COURT_LENGTH_M,

        "input_coordinate_rows": int(len(coordinates)),
        "unique_input_frames": int(
            coordinates["frame"].nunique()
        ),

        "movement_rows": int(len(movement)),
        "segment_count": int(len(segments)),

        "processing_time_seconds": float(elapsed),

        "segments": segment_summary,

        "notes": [
            "Segments are detected automatically from coordinate frame gaps.",
            "Near and far players are selected using court Y coordinates.",
            "Unrealistic position jumps are removed.",
            "Missing detections are kept as NaN; this script does not interpolate across gaps.",
            "This script calculates movement features, not a trained six-class footwork prediction."
        ],
    }

    # 8. Save JSON summary.
    summary_path = output_path.with_name(
        output_path.stem + "_summary.json"
    )

    summary_path.write_text(
        json.dumps(
            summary,
            indent=2,
            default=json_safe
        ),
        encoding="utf-8"
    )

    logging.info(
        "Summary JSON saved: %s",
        summary_path
    )

    logging.info(
        "Debug log saved: %s",
        log_path
    )

    logging.info("=" * 60)
    logging.info("PIPELINE COMPLETED SUCCESSFULLY")
    logging.info("Segments: %d", len(segments))
    logging.info("Movement rows: %d", len(movement))
    logging.info("Processing time: %.2f seconds", elapsed)
    logging.info("=" * 60)


if __name__ == "__main__":

    try:
        main()

    except Exception:

        logging.exception(
            "MOVEMENT PIPELINE FAILED"
        )

        raise