import json
import os
import re
import shutil
import time
import threading
from concurrent.futures import ThreadPoolExecutor

from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

import pandas as pd

from dotenv import load_dotenv
from fastapi import (
    FastAPI,
    File,
    HTTPException,
    UploadFile,
    BackgroundTasks,
    status,
)
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse


# ============================================================
# CONFIGURATION
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

load_dotenv(PROJECT_ROOT / ".env")

UPLOAD_DIR = PROJECT_ROOT / "backend" / "uploads"
UPLOAD_DIR.mkdir(parents=True, exist_ok=True)

MAX_UPLOAD_SIZE = 500 * 1024 * 1024
CHUNK_SIZE = 4 * 1024 * 1024  # 4 MiB chunks reduce per-read overhead for larger uploads.


def _configured_sampling_fps():
    """Return the Roboflow inference FPS cap; set to 'full' to disable sampling."""
    raw = os.getenv("ROBOFLOW_SAMPLING_FPS", "15").strip().lower()
    if raw in {"", "none", "full", "off", "0"}:
        return None
    try:
        value = float(raw)
    except ValueError as exc:
        raise RuntimeError(
            "ROBOFLOW_SAMPLING_FPS must be a positive number or 'full'."
        ) from exc
    if value <= 0:
        raise RuntimeError("ROBOFLOW_SAMPLING_FPS must be greater than zero.")
    return value


# 15 FPS is the initial compromise: half-rate inference on a 30 FPS source.
# The 10 FPS experiment was faster but missed one short near-side zone visit.
ROBOFLOW_SAMPLING_FPS = _configured_sampling_fps()

ALLOWED_EXTENSIONS = {
    ".mp4",
    ".mov",
    ".avi",
    ".mkv",
    ".webm",
}


# ============================================================
# FASTAPI APPLICATION
# ============================================================

app = FastAPI(
    title="Badminton AI Performance Analysis",
    description="Badminton video processing and analysis API.",
    version="1.0.0",
)

# Local development origins plus explicitly configured deployed frontend.
configured_frontend_origins = [
    origin.strip().rstrip("/")
    for origin in os.getenv(
        "RALLYAI_FRONTEND_ORIGINS", ""
    ).split(",")
    if origin.strip()
]

allowed_frontend_origins = list(dict.fromkeys([
    "http://localhost:5173",
    "http://127.0.0.1:5173",
    *configured_frontend_origins,
]))

app.add_middleware(
    CORSMiddleware,
    allow_origins=allowed_frontend_origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


# ============================================================
# HELPER FUNCTIONS
# ============================================================

def current_time():
    return datetime.now(timezone.utc).isoformat()


# Serialize metadata writes inside this backend process. This prevents two
# background tasks from trying to replace the same job metadata simultaneously.
_METADATA_WRITE_LOCK = threading.RLock()


def save_metadata(job_dir: Path, metadata: dict):
    """Atomically save job metadata with Windows/OneDrive lock retries.

    A unique temporary filename avoids collisions between concurrent writes.
    os.replace() is retried briefly because Windows sync/antivirus software can
    temporarily hold metadata.json while scanning or synchronizing it.
    """
    job_dir = Path(job_dir)
    job_dir.mkdir(parents=True, exist_ok=True)

    path = job_dir / "metadata.json"
    temporary = job_dir / f".metadata.{uuid4().hex}.tmp"
    serialized = json.dumps(metadata, indent=2, ensure_ascii=False)

    with _METADATA_WRITE_LOCK:
        try:
            with temporary.open("w", encoding="utf-8", newline="\n") as handle:
                handle.write(serialized)
                handle.flush()
                os.fsync(handle.fileno())

            last_error = None
            for attempt in range(8):
                try:
                    os.replace(temporary, path)
                    last_error = None
                    break
                except PermissionError as exc:
                    last_error = exc
                    if attempt == 7:
                        raise
                    time.sleep(0.15 * (attempt + 1))

            if last_error is not None:
                raise last_error

        finally:
            try:
                if temporary.exists():
                    temporary.unlink()
            except OSError:
                pass


def read_metadata(job_dir: Path):
    metadata_path = job_dir / "metadata.json"

    if not metadata_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Upload not found.",
        )

    return json.loads(
        metadata_path.read_text(encoding="utf-8")
    )


def get_job_dir(job_id: str):
    if not re.fullmatch(r"[0-9a-f]{32}", job_id):
        raise HTTPException(
            status_code=400,
            detail="Invalid job ID.",
        )

    job_dir = UPLOAD_DIR / job_id

    if not (job_dir / "metadata.json").exists():
        raise HTTPException(
            status_code=404,
            detail="Upload not found.",
        )

    return job_dir


def get_coordinate_csv(job_dir: Path):
    coordinate_csv = (
        job_dir
        / "results"
        / "badminton_coordinates_v4.csv"
    )

    if not coordinate_csv.exists():
        raise HTTPException(
            status_code=409,
            detail="Roboflow coordinate CSV is missing.",
        )

    try:
        coordinates = pd.read_csv(coordinate_csv)

    except Exception as exc:
        raise HTTPException(
            status_code=422,
            detail=f"Could not read coordinate CSV: {exc}",
        ) from exc

    if coordinates.empty:
        raise HTTPException(
            status_code=422,
            detail="No player coordinates were detected.",
        )

    return coordinates


# ============================================================
# BASIC ROUTES
# ============================================================

@app.get("/")
def root():
    return {
        "application": "Badminton AI",
        "message": "Backend is running successfully.",
        "documentation": "/docs",
        "health": "/health",
    }


@app.get("/health")
def health_check():
    return {
        "status": "healthy",
        "application": "Badminton AI",
        "upload_service": "ready",
        "roboflow_configured": bool(
            os.getenv("ROBOFLOW_API_KEY")
        ),
    }


# ============================================================
# VIDEO UPLOAD
# ============================================================

@app.post(
    "/upload",
    status_code=status.HTTP_201_CREATED,
)
async def upload_video(file: UploadFile = File(...)):
    if not file.filename:
        raise HTTPException(
            400,
            "No filename supplied.",
        )

    original_filename = (
        file.filename
        .replace("\\", "/")
        .rsplit("/", 1)[-1]
    )

    extension = Path(original_filename).suffix.lower()

    if extension not in ALLOWED_EXTENSIONS:
        raise HTTPException(
            400,
            "Unsupported video format.",
        )

    job_id = uuid4().hex

    job_dir = UPLOAD_DIR / job_id
    job_dir.mkdir(parents=True, exist_ok=False)

    video_path = job_dir / f"input{extension}"
    temporary_path = job_dir / f"input{extension}.part"

    bytes_written = 0

    try:
        with temporary_path.open("wb") as output:
            while True:
                chunk = await file.read(CHUNK_SIZE)

                if not chunk:
                    break

                bytes_written += len(chunk)

                if bytes_written > MAX_UPLOAD_SIZE:
                    raise HTTPException(
                        413,
                        "Video exceeds the 500 MB upload limit.",
                    )

                output.write(chunk)

        if bytes_written == 0:
            raise HTTPException(
                400,
                "Uploaded video is empty.",
            )

        temporary_path.replace(video_path)

        metadata = {
            "job_id": job_id,
            "original_filename": original_filename,
            "saved_filename": video_path.name,
            "size_bytes": bytes_written,
            "upload_status": "uploaded",
            "analysis_status": "not_started",
            "movement_status": "not_started",
            "footwork_status": "not_started",
            "created_at": current_time(),
        }

        save_metadata(job_dir, metadata)

        return {
            "message": "Video uploaded successfully.",
            **metadata,
        }

    except HTTPException:
        shutil.rmtree(job_dir, ignore_errors=True)
        raise

    except Exception as exc:
        shutil.rmtree(job_dir, ignore_errors=True)

        raise HTTPException(
            500,
            "Failed to save uploaded video.",
        ) from exc

    finally:
        await file.close()


# ============================================================
# ROBOFLOW ANALYSIS
# ============================================================

def run_analysis_job(job_id: str):
    job_dir = UPLOAD_DIR / job_id

    metadata_path = job_dir / "metadata.json"

    if not metadata_path.exists():
        return

    metadata = json.loads(
        metadata_path.read_text(encoding="utf-8")
    )

    start_time = time.perf_counter()

    try:
        api_key = os.getenv("ROBOFLOW_API_KEY")

        if not api_key:
            raise RuntimeError(
                "ROBOFLOW_API_KEY is missing from backend environment."
            )

        metadata["analysis_status"] = "processing"
        metadata["analysis_started_at"] = current_time()

        save_metadata(job_dir, metadata)

        from .services.roboflow import run_roboflow_workflow

        video_path = job_dir / metadata["saved_filename"]

        results_dir = job_dir / "results"
        results_dir.mkdir(parents=True, exist_ok=True)

        summary = run_roboflow_workflow(
            video_path=video_path,
            output_dir=results_dir,
            api_key=api_key,
            sampling_fps=ROBOFLOW_SAMPLING_FPS,
        )

        # Persist the detector timing/sampling metadata for the downstream
        # movement and footwork jobs. Original source frame IDs are retained.
        (results_dir / "roboflow_summary.json").write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

        elapsed_seconds = round(
            time.perf_counter() - start_time,
            2,
        )

        metadata["roboflow_results"] = summary
        metadata["analysis_completed_at"] = current_time()
        metadata["analysis_elapsed_seconds"] = elapsed_seconds
        metadata["results_location"] = "results/"

        metadata.pop("analysis_error", None)

        # Do not mark an empty detection result as successful.
        if summary.get("status") == "no_detections":
            metadata["analysis_status"] = "no_detections"

            metadata["analysis_message"] = summary.get(
                "message",
                "No player coordinates were detected.",
            )

        elif int(summary.get("coordinate_rows", 0)) > 0:
            metadata["analysis_status"] = "coordinates_ready"

            metadata["analysis_message"] = summary.get(
                "message",
                "Player coordinates generated successfully.",
            )

        else:
            raise RuntimeError(
                "Roboflow finished without producing valid coordinates."
            )

        save_metadata(job_dir, metadata)

        print(
            f"Roboflow analysis finished for {job_id}: "
            f"{metadata['analysis_status']} "
            f"({elapsed_seconds} seconds)"
        )

    except Exception as exc:
        metadata["analysis_status"] = "failed"

        metadata["analysis_error"] = (
            f"{type(exc).__name__}: {str(exc)[:1000]}"
        )

        metadata["analysis_failed_at"] = current_time()

        metadata["analysis_elapsed_seconds"] = round(
            time.perf_counter() - start_time,
            2,
        )

        save_metadata(job_dir, metadata)

        print(
            f"Roboflow analysis failed for {job_id}: {exc}"
        )


@app.post(
    "/analyze/{job_id}",
    status_code=status.HTTP_202_ACCEPTED,
)
def analyze_video(
    job_id: str,
    background_tasks: BackgroundTasks,
):
    job_dir = get_job_dir(job_id)

    if not os.getenv("ROBOFLOW_API_KEY"):
        raise HTTPException(
            503,
            "Roboflow API key is not configured.",
        )

    metadata = read_metadata(job_dir)

    if metadata.get("analysis_status") in [
        "queued",
        "processing",
    ]:
        raise HTTPException(
            409,
            "Analysis is already running for this video.",
        )

    metadata["analysis_status"] = "queued"

    metadata["movement_status"] = "not_started"
    metadata["footwork_status"] = "not_started"
    metadata.pop("footwork_results", None)

    metadata.pop("analysis_error", None)
    metadata.pop("analysis_message", None)
    metadata.pop("movement_error", None)

    save_metadata(job_dir, metadata)

    background_tasks.add_task(
        run_analysis_job,
        job_id,
    )

    return {
        "message": "Roboflow video analysis started.",
        "job_id": job_id,
        "analysis_status": "queued",
        "status_endpoint": f"/uploads/{job_id}",
    }


# ============================================================
# UPLOAD STATUS
# ============================================================

@app.get("/uploads/{job_id}")
def get_upload(job_id: str):
    job_dir = get_job_dir(job_id)

    return read_metadata(job_dir)


# ============================================================
# MOVEMENT ANALYSIS
# ============================================================

def run_movement_job(job_id: str):
    job_dir = UPLOAD_DIR / job_id
    metadata_path = job_dir / "metadata.json"

    if not metadata_path.exists():
        return

    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    start_time = time.perf_counter()

    try:
        # The movement-feature and footwork-overlay jobs consume the same
        # immutable Roboflow outputs and write different output files, so they
        # can run concurrently after detection has completed.
        metadata["movement_status"] = "processing"
        metadata["footwork_status"] = "processing"
        metadata["movement_started_at"] = current_time()
        metadata["footwork_started_at"] = current_time()
        save_metadata(job_dir, metadata)

        from .services.movement import run_movement_pipeline
        from .services.footwork import run_footwork_pipeline

        with ThreadPoolExecutor(max_workers=2, thread_name_prefix="rallyai-post") as executor:
            movement_future = executor.submit(run_movement_pipeline, job_dir)
            footwork_future = executor.submit(run_footwork_pipeline, job_dir)

            # result() propagates an exception from either job; the executor
            # waits for both jobs to exit before metadata is marked failed.
            summary = movement_future.result()
            footwork_summary = footwork_future.result()

        elapsed_seconds = round(time.perf_counter() - start_time, 2)

        metadata["movement_status"] = "completed"
        metadata["movement_results"] = summary
        metadata["footwork_status"] = "completed"
        metadata["footwork_results"] = footwork_summary
        metadata["movement_completed_at"] = current_time()
        metadata["movement_elapsed_seconds"] = elapsed_seconds
        metadata.pop("movement_error", None)

        save_metadata(job_dir, metadata)

        print(
            f"Movement and footwork post-processing completed for {job_id} "
            f"in {elapsed_seconds} seconds (parallel)."
        )

    except Exception as exc:
        metadata["movement_status"] = "failed"
        metadata["footwork_status"] = "failed"
        metadata["movement_error"] = f"{type(exc).__name__}: {str(exc)[:1000]}"
        metadata["movement_failed_at"] = current_time()
        metadata["movement_elapsed_seconds"] = round(
            time.perf_counter() - start_time, 2
        )
        save_metadata(job_dir, metadata)

        print(f"Movement/footwork analysis failed for {job_id}: {exc}")


@app.post(
    "/movement/{job_id}",
    status_code=status.HTTP_202_ACCEPTED,
)
def start_movement_analysis(
    job_id: str,
    background_tasks: BackgroundTasks,
):
    job_dir = get_job_dir(job_id)

    metadata = read_metadata(job_dir)

    # First verify that Roboflow completed successfully.
    if metadata.get("analysis_status") != "coordinates_ready":
        raise HTTPException(
            409,
            "Valid coordinates are not available. "
            "Complete video detection successfully first.",
        )

    # Then verify that the CSV contains actual detections.
    get_coordinate_csv(job_dir)

    if metadata.get("movement_status") in [
        "queued",
        "processing",
    ]:
        raise HTTPException(
            409,
            "Movement analysis is already running.",
        )

    if metadata.get("movement_status") == "completed":
        raise HTTPException(
            409,
            "Movement analysis has already completed.",
        )

    metadata["movement_status"] = "queued"

    metadata.pop("movement_error", None)

    save_metadata(job_dir, metadata)

    background_tasks.add_task(
        run_movement_job,
        job_id,
    )

    return {
        "message": "Movement analysis started.",
        "job_id": job_id,
        "movement_status": "queued",
    }


# ============================================================
# ANALYSIS RESULTS API
# ============================================================

@app.get("/results/{job_id}")
def get_analysis_results(job_id: str):
    job_dir = get_job_dir(job_id)

    metadata = read_metadata(job_dir)

    if metadata.get("movement_status") != "completed":
        raise HTTPException(
            409,
            "Movement analysis is not completed yet.",
        )

    results_dir = job_dir / "results"

    movement_csv = (
        results_dir
        / "badminton_movement_features_v4_clean.csv"
    )

    sequence_csv = (
        results_dir
        / "movement_sequences_v4_interpolated_metadata.csv"
    )

    if not movement_csv.exists():
        raise HTTPException(
            404,
            "Movement result file is missing.",
        )

    if not sequence_csv.exists():
        raise HTTPException(
            404,
            "Sequence metadata file is missing.",
        )

    try:
        df = pd.read_csv(movement_csv)
        sequences = pd.read_csv(sequence_csv)

    except Exception as exc:
        raise HTTPException(
            422,
            f"Could not read analysis result files: {exc}",
        ) from exc

    if df.empty:
        raise HTTPException(
            422,
            "Movement analysis produced no valid movement records.",
        )

    required_columns = [
        "segment_id",
        "frame",
        "near_x_m",
        "near_y_m",
        "far_x_m",
        "far_y_m",
        "near_speed_mps",
        "far_speed_mps",
        "near_acceleration_mps2",
        "far_acceleration_mps2",
    ]

    missing_columns = [
        column
        for column in required_columns
        if column not in df.columns
    ]

    if missing_columns:
        raise HTTPException(
            422,
            f"Movement CSV is missing columns: {missing_columns}",
        )

    # Derive detection status from valid player coordinates.
    df["near_detected"] = (
        df["near_x_m"].notna()
        & df["near_y_m"].notna()
    )

    df["far_detected"] = (
        df["far_x_m"].notna()
        & df["far_y_m"].notna()
    )

    df["both_detected"] = (
        df["near_detected"]
        & df["far_detected"]
    )

    def player_summary(side):
        detected = df[f"{side}_detected"]

        speed = pd.to_numeric(
            df[f"{side}_speed_mps"],
            errors="coerce",
        ).dropna()

        acceleration = pd.to_numeric(
            df[f"{side}_acceleration_mps2"],
            errors="coerce",
        ).dropna()

        return {
            "detected_frames": int(detected.sum()),

            "valid_coordinate_frames": int(detected.sum()),

            "average_speed_mps": (
                round(float(speed.mean()), 3)
                if not speed.empty else None
            ),

            "maximum_speed_mps": (
                round(float(speed.max()), 3)
                if not speed.empty else None
            ),

            "average_acceleration_mps2": (
                round(float(acceleration.mean()), 3)
                if not acceleration.empty else None
            ),

            "maximum_acceleration_mps2": (
                round(float(acceleration.max()), 3)
                if not acceleration.empty else None
            ),

            "speed_observations": int(len(speed)),
        }

    # Calculate statistics for each detected segment.
    segment_results = []

    for segment_id, group in df.groupby("segment_id"):
        near_detected = (
            group["near_x_m"].notna()
            & group["near_y_m"].notna()
        )

        far_detected = (
            group["far_x_m"].notna()
            & group["far_y_m"].notna()
        )

        segment_results.append({
            "segment_id": int(segment_id),
            "movement_rows": int(len(group)),
            "near_detected_frames": int(near_detected.sum()),
            "far_detected_frames": int(far_detected.sum()),
            "both_detected_frames": int(
                (near_detected & far_detected).sum()
            ),
        })

    # Count sequences in each segment.
    if "segment_id" in sequences.columns:
        sequence_counts = (
            sequences["segment_id"]
            .value_counts()
            .sort_index()
        )

        sequences_by_segment = {
            str(int(segment)): int(count)
            for segment, count in sequence_counts.items()
        }
    else:
        sequences_by_segment = {}

    frames_per_sequence = 0

    if (
        not sequences.empty
        and "start_frame" in sequences.columns
        and "end_frame" in sequences.columns
    ):
        frames_per_sequence = int(
            sequences["end_frame"].iloc[0]
            - sequences["start_frame"].iloc[0]
            + 1
        )

    # Convert missing sequence values to JSON-safe None values.
    sequence_records = (
        sequences.astype(object)
        .where(pd.notna(sequences), None)
        .to_dict(orient="records")
    )

    return {
        "job_id": job_id,

        "analysis_status": metadata.get("analysis_status"),

        "movement_status": metadata.get("movement_status"),

        "roboflow": metadata.get("roboflow_results", {}),

        "timing": {
            "roboflow_seconds": metadata.get(
                "analysis_elapsed_seconds"
            ),
            "movement_seconds": metadata.get(
                "movement_elapsed_seconds"
            ),
        },

        "footwork": metadata.get("footwork_results", {}),
        "annotated_video_url": f"/video/{job_id}",

        "movement": {
            "total_rows": int(len(df)),
            "segments": segment_results,
            "near_player": player_summary("near"),
            "far_player": player_summary("far"),
        },

        "sequences": {
            "total": int(len(sequences)),
            "frames_per_sequence": frames_per_sequence,
            "by_segment": sequences_by_segment,
            "records": sequence_records,
        },
    }


# ============================================================
# ANNOTATED FOOTWORK VIDEO
# ============================================================

@app.get("/video/{job_id}")
def get_annotated_video(job_id: str):
    job_dir = get_job_dir(job_id)
    metadata = read_metadata(job_dir)

    if metadata.get("footwork_status") != "completed":
        raise HTTPException(
            status_code=409,
            detail="Annotated footwork video is not ready.",
        )

    video_path = (
        job_dir
        / "results"
        / "badminton_footwork_annotated.mp4"
    )

    if not video_path.exists():
        raise HTTPException(
            status_code=404,
            detail="Annotated video file is missing.",
        )

    if video_path.stat().st_size == 0:
        raise HTTPException(
            status_code=500,
            detail="Annotated video file is empty.",
        )

    return FileResponse(
        path=str(video_path),
        media_type="video/mp4",
        filename="badminton_footwork_annotated.mp4",
        content_disposition_type="inline",
    )
