import csv
import json
import logging
import math
import os
import time
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2

# The Inference SDK reads this flag while its modules are imported. It must be
# set before importing InferencePipeline for max_fps video-frame dropping to work.
os.environ.setdefault("ENABLE_FRAME_DROP_ON_VIDEO_FILE_RATE_LIMITING", "True")
from inference import InferencePipeline


# ============================================================
# ROBOFLOW CONFIGURATION
# ============================================================

WORKSPACE = "venu-sudha"
WORKFLOW_ID = (
    "badminton-singles-players-"
    "vbadminton-singles-players-2-yolo26n-t1-logic-2"
)

CSV_FILENAME = "badminton_coordinates_v4.csv"
JSON_FILENAME = "badminton_coordinates_v4.json"
LOG_FILENAME = "roboflow_debug.log"

CSV_COLUMNS = [
    "frame",
    "tracker_id",
    "class_name",
    "court_x_m",
    "court_y_m",
]

COURT_WIDTH_M = 5.18
COURT_LENGTH_M = 13.40
DEBUG_FIRST_FRAMES = 5
DEBUG_INTERVAL = 30


# ============================================================
# LOGGING
# ============================================================

def configure_logger(log_path: Path):
    logger_name = (
        "badminton.roboflow."
        + str(log_path.resolve()).replace("\\", ".").replace("/", ".")
    )
    logger = logging.getLogger(logger_name)
    logger.setLevel(logging.INFO)
    logger.propagate = False

    if not logger.handlers:
        formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
        console_handler = logging.StreamHandler()
        console_handler.setFormatter(formatter)
        file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
        file_handler.setFormatter(formatter)
        logger.addHandler(console_handler)
        logger.addHandler(file_handler)

    return logger


# ============================================================
# DATA CLEANING HELPERS
# ============================================================

def safe_float(value: Any):
    if value is None:
        return None
    try:
        number = float(value)
        return number if math.isfinite(number) else None
    except (TypeError, ValueError):
        return None


def safe_tracker_id(value: Any):
    if value is None:
        return None
    try:
        number = float(value)
        if number.is_integer():
            return int(number)
        return str(value)
    except (TypeError, ValueError):
        return str(value)


def clean_player_coordinates(player: dict):
    return {
        "tracker_id": safe_tracker_id(player.get("tracker_id")),
        "class_name": (
            str(player.get("class_name", "player"))
            if player.get("class_name") is not None
            else "player"
        ),
        "court_x_m": safe_float(player.get("court_x_m")),
        "court_y_m": safe_float(player.get("court_y_m")),
    }


def _get_array_value(array, index):
    if array is None:
        return None
    try:
        if len(array) > index:
            return array[index]
    except (TypeError, IndexError):
        return None
    return None


def _frame_id_from_video_frame(video_frame, fallback: int) -> int:
    """Return original one-based source frame ID, not callback sequence number."""
    value = getattr(video_frame, "frame_id", None)
    try:
        frame_id = int(value)
        if frame_id >= 1:
            return frame_id
    except (TypeError, ValueError, OverflowError):
        pass
    return fallback


def _timestamp_to_text(video_frame):
    value = getattr(video_frame, "frame_timestamp", None)
    if value is None:
        return None
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat()
        except Exception:
            pass
    return str(value)


def _extract_raw_box_records(raw_object, source_frame_id, logger):
    """Normalize raw pre-filter detections from common workflow output shapes."""
    records = []
    raw_container = raw_object

    if isinstance(raw_object, dict):
        for nested_key in ("predictions", "detections"):
            if nested_key in raw_object:
                raw_container = raw_object[nested_key]
                break

    raw_box_array = getattr(raw_container, "xyxy", None)
    raw_conf_array = getattr(raw_container, "confidence", None)
    raw_class_array = getattr(raw_container, "class_id", None)

    if isinstance(raw_container, dict):
        raw_box_array = raw_box_array if raw_box_array is not None else raw_container.get("xyxy")
        raw_conf_array = raw_conf_array if raw_conf_array is not None else raw_container.get("confidence")
        raw_class_array = raw_class_array if raw_class_array is not None else raw_container.get("class_id")

    if raw_box_array is not None:
        for raw_index, raw_box in enumerate(raw_box_array):
            try:
                if len(raw_box) < 4:
                    continue
                coords = [safe_float(value) for value in raw_box[:4]]
                if any(value is None for value in coords):
                    continue
                raw_class = _get_array_value(raw_class_array, raw_index)
                try:
                    raw_class = int(raw_class) if raw_class is not None else None
                except (TypeError, ValueError):
                    raw_class = str(raw_class)
                records.append({
                    "frame": source_frame_id,
                    "raw_detection_index": raw_index,
                    "class_id": raw_class,
                    "confidence": safe_float(_get_array_value(raw_conf_array, raw_index)),
                    "x1": coords[0], "y1": coords[1],
                    "x2": coords[2], "y2": coords[3],
                })
            except Exception:
                logger.exception(
                    "Raw bounding-box export failed on source frame %d, detection %d",
                    source_frame_id, raw_index,
                )

    elif isinstance(raw_container, (list, tuple)):
        for raw_index, item in enumerate(raw_container):
            try:
                if not isinstance(item, dict):
                    continue
                raw_box = item.get("xyxy")
                if raw_box is None and all(k in item for k in ("x1", "y1", "x2", "y2")):
                    raw_box = [item["x1"], item["y1"], item["x2"], item["y2"]]
                if raw_box is None or len(raw_box) < 4:
                    continue
                coords = [safe_float(value) for value in raw_box[:4]]
                if any(value is None for value in coords):
                    continue
                records.append({
                    "frame": source_frame_id,
                    "raw_detection_index": raw_index,
                    "class_id": item.get("class_id"),
                    "confidence": safe_float(item.get("confidence", item.get("conf"))),
                    "x1": coords[0], "y1": coords[1],
                    "x2": coords[2], "y2": coords[3],
                })
            except Exception:
                logger.exception(
                    "Raw dictionary box export failed on source frame %d, detection %d",
                    source_frame_id,
                )

    return records


# ============================================================
# MAIN ROBOFLOW WORKFLOW
# ============================================================

def run_roboflow_workflow(
    video_path: Path,
    output_dir: Path,
    api_key: str,
    sampling_fps: float | None = None,
):
    """Run the configured workflow.

    sampling_fps=None preserves the existing full-frame behavior.
    sampling_fps=10 uses the SDK's video-file frame dropping, provided
    ENABLE_FRAME_DROP_ON_VIDEO_FILE_RATE_LIMITING=True was set before
    importing inference. Experimental outputs must use a separate directory.

    Every exported `frame` is the original one-based VideoFrame.frame_id.
    `frames_processed` counts sampled inference callbacks, not all source frames.
    """
    video_path = Path(video_path).resolve()
    output_dir = Path(output_dir).resolve()

    if not video_path.exists():
        raise FileNotFoundError(f"Input video not found: {video_path}")
    if video_path.stat().st_size == 0:
        raise ValueError("Input video is empty.")
    if not api_key or not api_key.strip():
        raise ValueError("Roboflow API key is missing.")
    if sampling_fps is not None and sampling_fps <= 0:
        raise ValueError("sampling_fps must be greater than zero.")

    if sampling_fps is not None:
        from inference.core.env import ENABLE_FRAME_DROP_ON_VIDEO_FILE_RATE_LIMITING
        if not ENABLE_FRAME_DROP_ON_VIDEO_FILE_RATE_LIMITING:
            raise RuntimeError(
                "Frame sampling was requested, but the SDK frame-drop flag is disabled. "
                "Run the standalone experiment script, which enables it before importing inference."
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / CSV_FILENAME
    json_path = output_dir / JSON_FILENAME
    bbox_csv_path = output_dir / "badminton_bounding_boxes.csv"
    raw_bbox_csv_path = output_dir / "badminton_raw_model_bounding_boxes.csv"
    log_path = output_dir / LOG_FILENAME
    logger = configure_logger(log_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot read source video metadata: {video_path}")
    source_fps = safe_float(cap.get(cv2.CAP_PROP_FPS)) or 0.0
    total_source_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
    cap.release()
    if source_fps <= 0:
        raise RuntimeError("Could not determine source video FPS.")
    if sampling_fps is not None and sampling_fps > source_fps:
        logger.info(
            "Requested sampling FPS %.3f exceeds source FPS %.3f; using source FPS.",
            sampling_fps,
            source_fps,
        )
        sampling_fps = source_fps

    callback_count = 0
    all_frames = []
    csv_rows = []
    bbox_rows = []
    raw_bbox_rows = []
    source_frame_ids = []
    start_time = time.perf_counter()

    logger.info("=" * 60)
    logger.info("BADMINTON AI - ROBOFLOW ANALYSIS")
    logger.info("=" * 60)
    logger.info("Input video: %s", video_path)
    logger.info("Video size: %.2f MB", video_path.stat().st_size / (1024 * 1024))
    logger.info("Source video: %.3f FPS | %d frames | %.2f seconds",
                source_fps, total_source_frames,
                total_source_frames / source_fps if source_fps else 0)
    logger.info("Workspace: %s", WORKSPACE)
    logger.info("Workflow ID: %s", WORKFLOW_ID)
    logger.info("Model role: YOLO26 Nano player detection (configured Roboflow workflow)")
    logger.info("Sampling mode: %s",
                f"{sampling_fps:g} FPS (experimental)" if sampling_fps else "full-frame baseline")
    logger.info("Output directory: %s", output_dir)

    def on_prediction(prediction, video_frame):
        nonlocal callback_count
        callback_start = time.perf_counter()
        callback_count += 1
        source_frame_id = _frame_id_from_video_frame(video_frame, callback_count)
        frame_timestamp = _timestamp_to_text(video_frame)
        source_frame_ids.append(source_frame_id)

        try:
            if not isinstance(prediction, dict):
                logger.error("Unexpected prediction type on source frame %d: %s",
                             source_frame_id, type(prediction).__name__)
                return

            if callback_count <= DEBUG_FIRST_FRAMES:
                logger.info("CALLBACK %d | SOURCE FRAME %d | output keys: %s",
                            callback_count, source_frame_id, list(prediction.keys()))

            detections_obj = prediction.get("predictions")
            box_array = getattr(detections_obj, "xyxy", None)
            confidence_array = getattr(detections_obj, "confidence", None)
            class_array = getattr(detections_obj, "class_id", None)
            tracker_array = getattr(detections_obj, "tracker_id", None)

            frame_bbox_count = 0
            if box_array is not None:
                for det_index, box in enumerate(box_array):
                    try:
                        if len(box) < 4:
                            continue
                        coords = [safe_float(value) for value in box[:4]]
                        if any(value is None for value in coords):
                            continue
                        confidence = safe_float(_get_array_value(confidence_array, det_index))
                        class_value = _get_array_value(class_array, det_index)
                        tracker_value = _get_array_value(tracker_array, det_index)
                        try:
                            class_value = int(class_value) if class_value is not None else None
                        except (TypeError, ValueError):
                            class_value = str(class_value)
                        bbox_rows.append({
                            "frame": source_frame_id,
                            "detection_index": det_index,
                            "tracker_id": safe_tracker_id(tracker_value),
                            "class_id": class_value,
                            "confidence": confidence,
                            "x1": coords[0], "y1": coords[1],
                            "x2": coords[2], "y2": coords[3],
                        })
                        frame_bbox_count += 1
                    except Exception:
                        logger.exception(
                            "Could not export bounding box on source frame %d, detection %d",
                            source_frame_id, det_index,
                        )

            if callback_count <= DEBUG_FIRST_FRAMES:
                logger.info("SOURCE FRAME %d | boxes: %d | tracker IDs available: %s",
                            source_frame_id, frame_bbox_count, tracker_array is not None)

            raw_bbox_rows.extend(_extract_raw_box_records(
                prediction.get("raw_model_predictions"), source_frame_id, logger
            ))

            court_view_value = prediction.get("court_view_valid")
            if court_view_value is not None:
                court_view_value = bool(court_view_value)
            view_reason_value = prediction.get("view_reason")
            if view_reason_value is not None:
                view_reason_value = str(view_reason_value)

            coordinates = prediction.get("court_coordinates") or []
            if isinstance(coordinates, dict):
                coordinates = [coordinates]
            if not isinstance(coordinates, (list, tuple)):
                logger.warning("SOURCE FRAME %d | unexpected court_coordinates type: %s",
                               source_frame_id, type(coordinates).__name__)
                coordinates = []

            frame_coordinates = []
            for player in coordinates:
                if not isinstance(player, dict):
                    logger.warning("SOURCE FRAME %d | invalid player record skipped", source_frame_id)
                    continue
                clean_player = clean_player_coordinates(player)
                frame_coordinates.append(clean_player)
                csv_rows.append({"frame": source_frame_id, **clean_player})

            all_frames.append({
                "frame": source_frame_id,
                "frame_timestamp": frame_timestamp,
                "court_coordinates": frame_coordinates,
                "court_view_valid": court_view_value,
                "view_reason": view_reason_value,
                "raw_detection_count": prediction.get("raw_detection_count"),
                "after_nms_count": prediction.get("after_nms_count"),
                "accepted_detection_count": prediction.get("accepted_detection_count"),
            })

            if callback_count <= DEBUG_FIRST_FRAMES:
                logger.info("SOURCE FRAME %d | coordinates: %s",
                            source_frame_id,
                            json.dumps(frame_coordinates, ensure_ascii=False))

            if callback_count % DEBUG_INTERVAL == 0:
                elapsed = time.perf_counter() - start_time
                effective_fps = callback_count / elapsed if elapsed > 0 else 0
                logger.info(
                    "PROGRESS | sampled callbacks: %d | source frame: %d/%d | "
                    "coordinate rows: %d | elapsed: %.2fs | callback throughput: %.2f FPS",
                    callback_count, source_frame_id, total_source_frames,
                    len(csv_rows), elapsed, effective_fps,
                )

        except Exception:
            logger.exception("ERROR inside callback on source frame %d", source_frame_id)
            raise
        finally:
            callback_elapsed = time.perf_counter() - callback_start
            if callback_count <= DEBUG_FIRST_FRAMES and callback_elapsed > 1:
                logger.warning("SOURCE FRAME %d | callback took %.2f seconds",
                               source_frame_id, callback_elapsed)

    try:
        logger.info("Initializing Roboflow InferencePipeline...")
        pipeline_kwargs = {
            "api_key": api_key.strip(),
            "workspace_name": WORKSPACE,
            "workflow_id": WORKFLOW_ID,
            "video_reference": str(video_path),
            "on_prediction": on_prediction,
        }
        if sampling_fps is not None:
            pipeline_kwargs["max_fps"] = float(sampling_fps)
        pipeline = InferencePipeline.init_with_workflow(**pipeline_kwargs)
        logger.info("Pipeline initialized. Starting video processing...")
        pipeline.start()
        pipeline.join()
        logger.info("Pipeline processing finished.")
    except Exception:
        logger.exception("ROBOFLOW PIPELINE FAILED.")
        raise

    elapsed_seconds = time.perf_counter() - start_time
    processing_fps = callback_count / elapsed_seconds if elapsed_seconds > 0 else 0
    if callback_count == 0:
        raise RuntimeError("Roboflow processed zero frames. Check video and workflow configuration.")

    if len(source_frame_ids) != len(set(source_frame_ids)):
        raise RuntimeError("Duplicate source frame IDs were returned by the inference pipeline.")
    if source_frame_ids != sorted(source_frame_ids):
        raise RuntimeError("Source frame IDs are not monotonically increasing.")

    frames_with_coordinates = sum(bool(frame["court_coordinates"]) for frame in all_frames)
    frames_with_one_player = sum(len(frame["court_coordinates"]) == 1 for frame in all_frames)
    frames_with_two_or_more_players = sum(len(frame["court_coordinates"]) >= 2 for frame in all_frames)
    unique_tracker_ids = sorted({
        str(row["tracker_id"]) for row in csv_rows if row["tracker_id"] is not None
    })

    out_of_bounds_rows = 0
    for row in csv_rows:
        x, y = row["court_x_m"], row["court_y_m"]
        if x is not None and y is not None and (
            x < 0 or x > COURT_WIDTH_M or y < 0 or y > COURT_LENGTH_M
        ):
            out_of_bounds_rows += 1

    with json_path.open("w", encoding="utf-8") as file:
        json.dump(all_frames, file, indent=2, ensure_ascii=False)

    with csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=CSV_COLUMNS)
        writer.writeheader()
        writer.writerows(csv_rows)

    bbox_columns = [
        "frame", "detection_index", "tracker_id", "class_id", "confidence",
        "x1", "y1", "x2", "y2",
    ]
    with bbox_csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=bbox_columns)
        writer.writeheader()
        writer.writerows(bbox_rows)

    raw_bbox_columns = [
        "frame", "raw_detection_index", "class_id", "confidence",
        "x1", "y1", "x2", "y2",
    ]
    with raw_bbox_csv_path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=raw_bbox_columns)
        writer.writeheader()
        writer.writerows(raw_bbox_rows)

    summary = {
        "status": "coordinates_ready" if csv_rows else "no_detections",
        "message": (
            "Roboflow analysis completed successfully. Player court coordinates were extracted."
            if csv_rows else
            "Frames were processed, but no court coordinates were returned."
        ),
        "workflow_id": WORKFLOW_ID,
        "model": "YOLO26 Nano player detection",
        "frames_processed": int(callback_count),
        "inference_frames_processed": int(callback_count),
        "source_video_frames": int(total_source_frames),
        "source_video_fps": round(float(source_fps), 5),
        "source_video_duration_seconds": round(total_source_frames / source_fps, 3),
        "sampling_fps_requested": float(sampling_fps) if sampling_fps is not None else None,
        "sampling_enabled": (
            sampling_fps is not None and sampling_fps < source_fps * 0.995
        ),
        "first_source_frame_id": int(source_frame_ids[0]) if source_frame_ids else None,
        "last_source_frame_id": int(source_frame_ids[-1]) if source_frame_ids else None,
        "average_source_frame_stride": (
            round(sum(b - a for a, b in zip(source_frame_ids, source_frame_ids[1:])) / (len(source_frame_ids) - 1), 3)
            if len(source_frame_ids) > 1 else None
        ),
        "frames_with_coordinates": int(frames_with_coordinates),
        "frames_with_one_player": int(frames_with_one_player),
        "frames_with_two_or_more_players": int(frames_with_two_or_more_players),
        "coordinate_rows": int(len(csv_rows)),
        "unique_tracker_ids": unique_tracker_ids,
        "unique_tracker_id_count": int(len(unique_tracker_ids)),
        "out_of_bounds_coordinate_rows": int(out_of_bounds_rows),
        "elapsed_seconds": round(elapsed_seconds, 2),
        "processing_fps": round(processing_fps, 2),
        "csv_file": csv_path.name,
        "json_file": json_path.name,
        "bounding_boxes_file": bbox_csv_path.name,
        "bounding_box_rows": int(len(bbox_rows)),
        "raw_bounding_box_rows": int(len(raw_bbox_rows)),
        "log_file": log_path.name,
    }

    logger.info("=" * 60)
    logger.info("ROBOFLOW ANALYSIS SUMMARY")
    logger.info("=" * 60)
    logger.info(json.dumps(summary, indent=2))
    logger.info("Debug log saved at: %s", log_path)
    logger.info("=" * 60)
    return summary
