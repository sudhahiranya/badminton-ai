import json
import math
import os
import subprocess
from collections import Counter
from pathlib import Path
from uuid import uuid4

import cv2
import numpy as np
import pandas as pd


COURT_WIDTH = 5.18
COURT_LENGTH = 13.40
NET_Y = 6.70

REST_WINDOW_SECONDS = 3.0
REST_MEDIAN_SPEED = 0.10
REST_P75_SPEED = 0.18
REST_MAX_DISPLACEMENT = 0.18

HANDEDNESS = {"Near": "right", "Far": "right"}

CLASSES = {
    0: "Forehand front corner",
    1: "Backhand front corner",
    2: "Forehand side",
    3: "Backhand side",
    4: "Forehand back-court corner",
    5: "Backhand back-court corner",
    6: "Other in-court position (non-corner)",
}

COLORS = {
    "Near": (0, 210, 255),
    "Far": (255, 170, 50),
    "Uncertain": (0, 165, 255),
}


def classify_position(x, y):
    if not (0 <= x <= COURT_WIDTH and 0 <= y <= COURT_LENGTH):
        return None, None

    player = "Near" if y < NET_Y else "Far"

    progress = (
        y / NET_Y
        if player == "Near"
        else (COURT_LENGTH - y) / NET_Y
    )

    if x < COURT_WIDTH / 3:
        lateral = "left"
    elif x > COURT_WIDTH * 2 / 3:
        lateral = "right"
    else:
        lateral = "center"

    if lateral == "center":
        return player, 6

    forehand = (
        (lateral == "right" and player == "Near")
        or (lateral == "left" and player == "Far")
    )

    if HANDEDNESS[player] == "left":
        forehand = not forehand

    if progress >= 2 / 3:
        depth = "front"
    elif progress >= 1 / 3:
        depth = "side"
    else:
        depth = "back"

    if forehand:
        class_id = {"front": 0, "side": 2, "back": 4}[depth]
    else:
        class_id = {"front": 1, "side": 3, "back": 5}[depth]

    return player, class_id


def calculate_motion_flags(coordinates, fps):
    rest_frames = {"Near": set(), "Far": set()}
    entry_frames = {"Near": set(), "Far": set()}

    data = coordinates.copy()
    data["frame"] = pd.to_numeric(data["frame"], errors="coerce")
    data["court_x_m"] = pd.to_numeric(data["court_x_m"], errors="coerce")
    data["court_y_m"] = pd.to_numeric(data["court_y_m"], errors="coerce")

    data = data.dropna(subset=["frame", "court_x_m", "court_y_m"])
    data["frame"] = data["frame"].astype(int)

    data = data[
        data["court_x_m"].between(0, COURT_WIDTH)
        & data["court_y_m"].between(0, COURT_LENGTH)
    ].copy()

    data["player"] = np.where(
        data["court_y_m"] < NET_Y, "Near", "Far"
    )

    positions = (
        data.groupby(["frame", "player"], as_index=False)
        .agg(
            x=("court_x_m", "median"),
            y=("court_y_m", "median"),
        )
    )

    window_frames = max(30, int(round(fps * REST_WINDOW_SECONDS)))
    minimum_points = int(window_frames * 0.85)

    for player, group in positions.groupby("player"):
        group = group.sort_values("frame").reset_index(drop=True)

        frame_values = group["frame"].to_numpy(dtype=int)
        xy = group[["x", "y"]].to_numpy(dtype=float)

        # A possible entry is only flagged after an observed long gap.
        for i in range(1, len(group)):
            gap = frame_values[i] - frame_values[i - 1]
            y = xy[i, 1]

            near_baseline = player == "Near" and y <= 0.60
            far_baseline = player == "Far" and y >= 12.80

            if gap > fps and (near_baseline or far_baseline):
                entry_duration = max(1, int(fps * 0.75))
                start = frame_values[i]
                entry_frames[player].update(
                    range(start, start + entry_duration)
                )

        # Rest is flagged only for a continuous, sustained low-motion window.
        for i in range(len(group)):
            end_frame = frame_values[i]
            start_frame = end_frame - window_frames + 1

            start_idx = np.searchsorted(
                frame_values, start_frame, side="left"
            )
            window = group.iloc[start_idx:i + 1]

            if len(window) < minimum_points:
                continue

            window_frames_seen = window["frame"].to_numpy(dtype=int)
            gaps = np.diff(window_frames_seen)

            # Do not infer rest across long gaps or scene changes.
            if len(gaps) == 0 or np.any(gaps > 3):
                continue

            points = window[["x", "y"]].to_numpy(dtype=float)
            distances = np.linalg.norm(np.diff(points, axis=0), axis=1)
            speeds = distances * fps / gaps

            if len(speeds) < 10:
                continue

            median_speed = float(np.median(speeds))
            p75_speed = float(np.percentile(speeds, 75))
            displacement = float(np.linalg.norm(points[-1] - points[0]))

            if (
                median_speed <= REST_MEDIAN_SPEED
                and p75_speed <= REST_P75_SPEED
                and displacement <= REST_MAX_DISPLACEMENT
            ):
                rest_frames[player].update(window_frames_seen.tolist())

    return rest_frames, entry_frames


def box_iou(a, b):
    ix1 = max(a[0], b[0])
    iy1 = max(a[1], b[1])
    ix2 = min(a[2], b[2])
    iy2 = min(a[3], b[3])
    iw = max(0.0, ix2 - ix1)
    ih = max(0.0, iy2 - iy1)
    intersection = iw * ih

    area_a = max(0.0, a[2] - a[0]) * max(0.0, a[3] - a[1])
    area_b = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
    union = area_a + area_b - intersection

    return intersection / union if union > 0 else 0.0


def draw_box(frame, box, title, subtitle, color):
    height, width = frame.shape[:2]

    x1 = max(0, min(width - 1, int(round(box[0]))))
    y1 = max(0, min(height - 1, int(round(box[1]))))
    x2 = max(0, min(width - 1, int(round(box[2]))))
    y2 = max(0, min(height - 1, int(round(box[3]))))

    if x2 <= x1 or y2 <= y1:
        return False

    cv2.rectangle(frame, (x1, y1), (x2, y2), color, 3, cv2.LINE_AA)

    font = cv2.FONT_HERSHEY_SIMPLEX
    scale1, scale2 = 0.48, 0.37

    size1 = cv2.getTextSize(title, font, scale1, 1)[0]
    size2 = cv2.getTextSize(subtitle, font, scale2, 1)[0]

    banner_w = min(width, max(size1[0], size2[0]) + 18)
    banner_h = 48
    banner_x = max(0, min(x1, width - banner_w))
    banner_y = y1 - banner_h - 3

    if banner_y < 0:
        banner_y = min(height - banner_h, y1 + 3)

    cv2.rectangle(
        frame,
        (banner_x, banner_y),
        (banner_x + banner_w, banner_y + banner_h),
        color,
        -1,
    )

    cv2.putText(
        frame, title, (banner_x + 8, banner_y + 20),
        font, scale1, (15, 15, 15), 1, cv2.LINE_AA,
    )

    cv2.putText(
        frame, subtitle, (banner_x + 8, banner_y + 40),
        font, scale2, (15, 15, 15), 1, cv2.LINE_AA,
    )

    return True


def _box_from_record(row):
    return [
        float(row["x1"]),
        float(row["y1"]),
        float(row["x2"]),
        float(row["y2"]),
    ]


def _interpolate_sparse_tracked_rows(data, sample_stride):
    """Fill only the source-frame gaps between adjacent sampled detections.

    Estimates are explicitly marked. Gaps spanning a missed sampled callback
    are not filled, preventing long-range invented trajectories.
    """
    data = data.copy()
    data["is_interpolated"] = False
    if sample_stride <= 1 or data.empty or "tracker_id" not in data.columns:
        return data

    numeric_columns = [
        "x1", "y1", "x2", "y2", "court_x_m", "court_y_m", "confidence"
    ]
    generated = []

    for tracker_id, group in data.dropna(subset=["tracker_id"]).groupby("tracker_id", sort=False):
        group = group.sort_values("frame").drop_duplicates("frame")
        records = group.to_dict("records")
        for left, right in zip(records, records[1:]):
            left_frame = int(left["frame"])
            right_frame = int(right["frame"])
            gap = right_frame - left_frame
            # Only interpolate a normal sampling interval, never across a
            # skipped sampled observation or a tracker-ID gap.
            if gap != int(sample_stride):
                continue
            for frame in range(left_frame + 1, right_frame):
                ratio = (frame - left_frame) / float(gap)
                row = dict(left)
                row["frame"] = int(frame)
                row["tracker_id"] = tracker_id
                row["is_interpolated"] = True
                for column in numeric_columns:
                    a = left.get(column)
                    b = right.get(column)
                    try:
                        a = float(a)
                        b = float(b)
                        row[column] = a + (b - a) * ratio
                    except (TypeError, ValueError):
                        row[column] = np.nan
                generated.append(row)

    if not generated:
        return data

    expanded = pd.concat([data, pd.DataFrame(generated)], ignore_index=True)
    expanded["frame"] = pd.to_numeric(expanded["frame"], errors="coerce").astype(int)
    expanded = expanded.sort_values(["frame", "tracker_id", "is_interpolated"]).drop_duplicates(
        ["frame", "tracker_id"], keep="first"
    )
    return expanded.reset_index(drop=True)


def _extend_verified_view_flags(view_valid, view_reason, sampled_data, sample_stride):
    """Mark an intermediate frame usable only when both sample endpoints are valid."""
    if sample_stride <= 1 or sampled_data.empty:
        return view_valid, view_reason
    for _, group in sampled_data.dropna(subset=["tracker_id"]).groupby("tracker_id", sort=False):
        frames = sorted(set(pd.to_numeric(group["frame"], errors="coerce").dropna().astype(int)))
        for left, right in zip(frames, frames[1:]):
            if right - left != int(sample_stride):
                continue
            if view_valid.get(left, False) and view_valid.get(right, False):
                for frame in range(left + 1, right):
                    view_valid[frame] = True
                    view_reason[frame] = "interpolated_between_verified_sampled_views"
    return view_valid, view_reason


def _summarize_annotations(rows):
    class_counts = {"Near": Counter(), "Far": Counter()}
    visit_counts = {"Near": Counter(), "Far": Counter()}
    uncertain_by_reason = Counter()
    player_boxes = Counter()
    player_interpolated = Counter()
    player_uncertain = Counter()

    for row in rows:
        player = row.get("player")
        label = row.get("label")

        if player not in ("Near", "Far"):
            if label == "UNCERTAIN":
                uncertain_by_reason[row.get("reason", "Unknown")] += 1
            continue

        if row.get("source") == "tracked_interpolated":
            player_interpolated[player] += 1
        else:
            player_boxes[player] += 1

        if label == "UNCERTAIN":
            player_uncertain[player] += 1
            uncertain_by_reason[row.get("reason", "Unknown")] += 1
        else:
            class_counts[player][label] += 1

    # Count consecutive class runs as zone visits, not physical footsteps.
    for player in ("Near", "Far"):
        player_rows = sorted(
            [
                row for row in rows
                if row.get("player") == player
                and row.get("source") in ("tracked", "tracked_interpolated")
            ],
            key=lambda row: int(row["frame"]),
        )

        previous_label = None
        previous_frame = None

        for row in player_rows:
            frame = int(row["frame"])
            label = row["label"]

            continues = (
                previous_label == label
                and previous_frame is not None
                and frame - previous_frame <= 3
            )

            if label != "UNCERTAIN" and not continues:
                visit_counts[player][label] += 1

            previous_label = label
            previous_frame = frame

    return {
        "class_frame_counts": {
            player: dict(class_counts[player])
            for player in ("Near", "Far")
        },
        "zone_visits": {
            player: dict(visit_counts[player])
            for player in ("Near", "Far")
        },
        "player_summaries": {
            player: {
                "annotated_boxes": int(player_boxes[player]),
                "interpolated_boxes": int(player_interpolated[player]),
                "uncertain_boxes": int(player_uncertain[player]),
                "classified_frames": int(
                    sum(class_counts[player].values())
                ),
                "zone_visits": int(sum(visit_counts[player].values())),
            }
            for player in ("Near", "Far")
        },
        "uncertain_by_reason": dict(uncertain_by_reason),
    }


def _create_h264_encoder(output_path: Path, fps: float, width: int, height: int):
    """Start FFmpeg to encode raw OpenCV BGR frames as browser-friendly H.264."""
    try:
        import imageio_ffmpeg
    except ImportError as exc:
        raise RuntimeError(
            "H.264 video output requires imageio-ffmpeg. "
            "Install it in the backend environment with: "
            "python -m pip install imageio-ffmpeg"
        ) from exc

    ffmpeg_exe = imageio_ffmpeg.get_ffmpeg_exe()

    command = [
        ffmpeg_exe,
        "-hide_banner",
        "-loglevel", "error",
        "-y",
        "-f", "rawvideo",
        "-pix_fmt", "bgr24",
        "-video_size", f"{width}x{height}",
        "-framerate", f"{fps:.8f}",
        "-i", "pipe:0",
        "-an",
        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2",
        "-c:v", "libx264",
        "-preset", "veryfast",
        "-crf", "23",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-f", "mp4",
        str(output_path),
    ]

    return subprocess.Popen(
        command,
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        bufsize=1024 * 1024,
    )


def _finish_h264_encoder(process, temporary_video: Path):
    """Close FFmpeg input, check its exit status, and validate the MP4 file."""
    if process.stdin and not process.stdin.closed:
        process.stdin.close()

    return_code = process.wait()
    error_text = b""
    if process.stderr:
        error_text = process.stderr.read()
        process.stderr.close()

    if return_code != 0:
        temporary_video.unlink(missing_ok=True)
        detail = error_text.decode("utf-8", errors="replace").strip()
        raise RuntimeError(
            f"FFmpeg H.264 encoding failed (exit code {return_code}). "
            f"Details: {detail or 'No FFmpeg error details were returned.'}"
        )

    if not temporary_video.exists() or temporary_video.stat().st_size <= 0:
        temporary_video.unlink(missing_ok=True)
        raise RuntimeError("FFmpeg did not create a valid H.264 video file.")


def run_footwork_pipeline(job_dir: Path):
    job_dir = Path(job_dir).resolve()
    results_dir = job_dir / "results"

    required = {
        "tracked": results_dir / "badminton_bounding_boxes.csv",
        "raw": results_dir / "badminton_raw_model_bounding_boxes.csv",
        "coordinates": results_dir / "badminton_coordinates_v4.csv",
        "metadata": results_dir / "badminton_coordinates_v4.json",
    }

    missing = [str(path) for path in required.values() if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Footwork inputs are missing: " + ", ".join(missing)
        )

    video_candidates = list(job_dir.glob("input.*"))
    if not video_candidates:
        raise FileNotFoundError("Uploaded input video is missing.")

    video_path = video_candidates[0]

    tracked = pd.read_csv(required["tracked"])
    raw = pd.read_csv(required["raw"])
    coordinates = pd.read_csv(required["coordinates"])

    with required["metadata"].open("r", encoding="utf-8") as file:
        frame_metadata = json.load(file)

    # Validate exact per-frame tracker/coordinate association.
    data = tracked.merge(
        coordinates,
        on=["frame", "tracker_id"],
        how="left",
        validate="one_to_one",
        indicator=True,
    )

    unmatched = int((data["_merge"] != "both").sum())
    if unmatched:
        raise ValueError(
            f"{unmatched} tracked boxes have no matching court coordinate."
        )

    data.drop(columns=["_merge"], inplace=True)
    sampled_data = data.copy()

    # The Roboflow sampler preserves original video frame IDs. Reconstruct only
    # frames between adjacent sampled detections for smooth 30-FPS output and
    # time-based movement analysis. Estimated rows remain explicitly marked.
    timing_path = results_dir / "roboflow_summary.json"
    sampling_fps = None
    if timing_path.is_file():
        try:
            timing = json.loads(timing_path.read_text(encoding="utf-8"))
            sampling_fps = timing.get("sampling_fps_requested")
            sampling_fps = float(sampling_fps) if sampling_fps is not None else None
        except (OSError, ValueError, json.JSONDecodeError):
            sampling_fps = None

    view_valid = {
        int(record["frame"]): record.get("court_view_valid") is True
        for record in frame_metadata
    }
    view_reason = {
        int(record["frame"]): str(record.get("view_reason") or "")
        for record in frame_metadata
    }

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open uploaded video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    if not math.isfinite(fps) or fps <= 0:
        fps = 30.0

    sample_stride = (
        max(1, int(round(fps / sampling_fps)))
        if sampling_fps is not None and sampling_fps < fps
        else 1
    )
    view_valid, view_reason = _extend_verified_view_flags(
        view_valid, view_reason, sampled_data, sample_stride
    )
    if sample_stride > 1:
        data = _interpolate_sparse_tracked_rows(sampled_data, sample_stride)
        coordinates_for_motion = data[["frame", "tracker_id", "class_name", "court_x_m", "court_y_m"]].copy()
    else:
        data["is_interpolated"] = False
        coordinates_for_motion = coordinates.copy()

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    if width <= 0 or height <= 0:
        cap.release()
        raise RuntimeError("Uploaded video has invalid frame dimensions.")

    rest_frames, entry_frames = calculate_motion_flags(coordinates_for_motion, fps)

    tracked_by_frame = {
        int(frame): group.to_dict("records")
        for frame, group in data.groupby("frame")
    }
    raw_by_frame = {
        int(frame): group.to_dict("records")
        for frame, group in raw.groupby("frame")
    }

    video_name = "badminton_footwork_annotated.mp4"
    csv_name = "badminton_footwork_annotations.csv"

    output_video = results_dir / video_name
    temporary_video = results_dir / (
        f".badminton_footwork_annotated_{uuid4().hex}.tmp.mp4"
    )
    output_csv = results_dir / csv_name

    encoder = None
    annotation_rows = []
    frames_without_boxes = 0
    tracked_drawn = 0
    interpolated_tracked_drawn = 0
    raw_uncertain_drawn = 0
    frame_number = 0

    try:
        encoder = _create_h264_encoder(
            temporary_video, fps, width, height
        )

        while True:
            ok, frame = cap.read()
            if not ok:
                break

            frame_number += 1
            valid_view = view_valid.get(frame_number, False)

            frame_raw = raw_by_frame.get(frame_number, [])
            frame_tracked = tracked_by_frame.get(frame_number, [])
            drawn_this_frame = 0

            if not valid_view:
                # In unverified views use real raw detector boxes,
                # but never assign a six-corner label.
                reason = view_reason.get(
                    frame_number, "unverified_court_view"
                )
                subtitle_reason = (
                    "COURT VIEW NOT VERIFIED"
                    if reason else "INVALID COURT VIEW"
                )

                for row in frame_raw:
                    box = _box_from_record(row)
                    confidence = row.get("confidence")
                    confidence = (
                        float(confidence)
                        if pd.notna(confidence) else None
                    )

                    det_text = (
                        f"DET {confidence:.2f}"
                        if confidence is not None else "RAW DETECTION"
                    )

                    if draw_box(
                        frame,
                        box,
                        "PLAYER | UNCERTAIN",
                        f"{subtitle_reason} | {det_text}",
                        COLORS["Uncertain"],
                    ):
                        raw_uncertain_drawn += 1
                        drawn_this_frame += 1

                        annotation_rows.append({
                            "frame": frame_number,
                            "source": "raw_model",
                            "tracker_id": None,
                            "player": "Unknown",
                            "label": "UNCERTAIN",
                            "reason": subtitle_reason,
                            "confidence": confidence,
                            "x1": box[0], "y1": box[1],
                            "x2": box[2], "y2": box[3],
                        })

            else:
                matched_raw = set()

                # Accepted boxes have exact matching court coordinates.
                for row in frame_tracked:
                    box = _box_from_record(row)

                    player, class_id = classify_position(
                        float(row["court_x_m"]),
                        float(row["court_y_m"]),
                    )

                    reason = None

                    if player is None or class_id is None:
                        reason = "OUTSIDE / UNKNOWN COURT POSITION"
                    elif frame_number in entry_frames[player]:
                        reason = "POSSIBLE COURT ENTRY"
                    elif frame_number in rest_frames[player]:
                        reason = "SUSTAINED LOW MOVEMENT / POSSIBLE REST"

                    confidence = row.get("confidence")
                    confidence = (
                        float(confidence)
                        if pd.notna(confidence) else None
                    )
                    tracker_id = row.get("tracker_id")
                    is_interpolated = bool(row.get("is_interpolated", False))

                    # Match accepted box to raw box for de-duplication.
                    best_index = None
                    best_overlap = 0.0

                    for index, raw_row in enumerate(frame_raw):
                        if index in matched_raw:
                            continue

                        overlap = box_iou(
                            box, _box_from_record(raw_row)
                        )
                        if overlap > best_overlap:
                            best_overlap = overlap
                            best_index = index

                    if best_index is not None and best_overlap >= 0.30:
                        matched_raw.add(best_index)

                    if reason:
                        label = "UNCERTAIN"
                        title = (
                            f"{player.upper()} | UNCERTAIN"
                            if player else "PLAYER | UNCERTAIN"
                        )
                        subtitle = (
                            f"{reason} | DET {confidence:.2f}"
                            if confidence is not None else reason
                        )
                        color = COLORS["Uncertain"]
                    else:
                        label = CLASSES[class_id]
                        title = f"{player.upper()} | {label}"
                        subtitle = (
                            f"ID {tracker_id} | ESTIMATED"
                            if is_interpolated
                            else (f"ID {tracker_id} | DET {confidence:.2f}" if confidence is not None else f"ID {tracker_id}")
                        )
                        color = COLORS[player]

                    if draw_box(frame, box, title, subtitle, color):
                        if is_interpolated:
                            interpolated_tracked_drawn += 1
                        else:
                            tracked_drawn += 1
                        drawn_this_frame += 1

                        annotation_rows.append({
                            "frame": frame_number,
                            "source": "tracked_interpolated" if is_interpolated else "tracked",
                            "tracker_id": tracker_id,
                            "player": player or "Unknown",
                            "label": label,
                            "reason": reason or "VALID COURT VIEW",
                            "confidence": confidence,
                            "x1": box[0], "y1": box[1],
                            "x2": box[2], "y2": box[3],
                            "court_x_m": float(row["court_x_m"]),
                            "court_y_m": float(row["court_y_m"]),
                        })

                # Raw boxes not matched to accepted detections are
                # still drawn, but marked uncertain.
                for index, row in enumerate(frame_raw):
                    if index in matched_raw:
                        continue

                    box = _box_from_record(row)
                    confidence = row.get("confidence")
                    confidence = (
                        float(confidence)
                        if pd.notna(confidence) else None
                    )

                    det_text = (
                        f"DET {confidence:.2f}"
                        if confidence is not None else "RAW DETECTION"
                    )

                    if draw_box(
                        frame,
                        box,
                        "PLAYER | UNCERTAIN",
                        f"NO COURT COORDINATE | {det_text}",
                        COLORS["Uncertain"],
                    ):
                        raw_uncertain_drawn += 1
                        drawn_this_frame += 1

                        annotation_rows.append({
                            "frame": frame_number,
                            "source": "unmatched_raw",
                            "tracker_id": None,
                            "player": "Unknown",
                            "label": "UNCERTAIN",
                            "reason": "NO COURT COORDINATE",
                            "confidence": confidence,
                            "x1": box[0], "y1": box[1],
                            "x2": box[2], "y2": box[3],
                        })

            if drawn_this_frame == 0:
                frames_without_boxes += 1

            # Stream each annotated BGR frame directly into FFmpeg.
            # FFmpeg writes browser-compatible H.264 MP4 to a temp file.
            try:
                encoder.stdin.write(np.ascontiguousarray(frame).tobytes())
            except (BrokenPipeError, OSError) as exc:
                raise RuntimeError(
                    "FFmpeg stopped accepting video frames before encoding finished."
                ) from exc

            if frame_number % 300 == 0:
                print(
                    f"Footwork video: {frame_number}/{total_frames} frames"
                )

        if frame_number == 0:
            raise RuntimeError("No frames were read from the uploaded video.")

        # Finish FFmpeg and validate the temporary encoded file.
        _finish_h264_encoder(encoder, temporary_video)
        encoder = None

        # Publish the completed video atomically only after encoding succeeds.
        os.replace(temporary_video, output_video)

    except Exception:
        if encoder is not None:
            try:
                if encoder.stdin and not encoder.stdin.closed:
                    encoder.stdin.close()
            except Exception:
                pass
            try:
                encoder.kill()
                encoder.wait(timeout=10)
            except Exception:
                pass
        temporary_video.unlink(missing_ok=True)
        cap.release()
        raise

    finally:
        cap.release()

    pd.DataFrame(annotation_rows).to_csv(
        output_csv, index=False
    )

    summary = _summarize_annotations(annotation_rows)

    summary.update({
        "status": "completed",
        "frames_processed": int(frame_number),
        "frames_with_no_detected_box": int(frames_without_boxes),
        "tracked_boxes_annotated": int(tracked_drawn),
        "interpolated_boxes_estimated": int(interpolated_tracked_drawn),
        "inference_sampling_fps": sampling_fps,
        "source_video_fps": round(float(fps), 3),
        "raw_uncertain_boxes_annotated": int(raw_uncertain_drawn),
        "total_annotated_boxes": int(len(annotation_rows)),
        "video_file": video_name,
        "video_codec": "H.264 (libx264)",
        "video_pixel_format": "yuv420p",
        "video_fps": round(float(fps), 3),
        "video_width": int(width),
        "video_height": int(height),
        "annotation_file": csv_name,
        "video_url": None,
        "rest_window_seconds": REST_WINDOW_SECONDS,
        "rest_rule": (
            "Heuristic: 3 seconds of continuous detections, "
            "median speed <= 0.10 m/s, 75th percentile <= 0.18 m/s, "
            "and displacement <= 0.18 m."
        ),
        "handedness_assumption": HANDEDNESS,
        "footwork_classification_type": "rule_based_spatial_baseline",
    })

    print("\nFOOTWORK PIPELINE COMPLETED")
    print(summary)

    return summary
