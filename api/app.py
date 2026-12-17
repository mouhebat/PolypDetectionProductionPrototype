# -*- coding: utf-8 -*-


# ============================================================
# api/app.py
# FastAPI - YOLO26n Polyp Detection and Tracking
# ============================================================

import os
import sys
import shutil
import zipfile
import uuid

from pathlib import Path

from fastapi import (
    FastAPI,
    UploadFile,
    File,
    HTTPException,
)

from fastapi.responses import FileResponse


# ============================================================
# 1 - Project paths
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = BASE_DIR.parent

SRC_DIR = PROJECT_ROOT / "src"
CONFIG_DIR = PROJECT_ROOT / "config"

TRACKER_CONFIG_PATH = (
    CONFIG_DIR / "botsort.yaml"
)

# Model path can be configured through an environment variable.
# Do not upload the model weights to GitHub.

DEFAULT_MODEL_PATH = (
    PROJECT_ROOT / "models" / "best.pt"
)

MODEL_PATH = Path(
    os.environ.get(
        "POLYP_MODEL_PATH",
        str(DEFAULT_MODEL_PATH)
    )
)

JOBS_DIR = (
    PROJECT_ROOT / "outputs" / "api_jobs"
)

JOBS_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# 2 - Import shared processing pipeline
# ============================================================

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from polyp_pipeline import process_video


# ============================================================
# 3 - FastAPI application
# ============================================================

app = FastAPI(
    title="Polyp Detection and Tracking API",

    description=(
        "Research prototype for polyp detection "
        "and video tracking using YOLO26n and BoT-SORT."
    ),

    version="1.0.0",
)


# ============================================================
# 4 - Health check
# ============================================================

@app.get("/")
def root():

    return {
        "status": "running",
        "project": "Polyp Detection and Tracking",
        "model": "YOLO26n",
        "tracker": "BoT-SORT",
    }


# ============================================================
# 5 - Video processing endpoint
# ============================================================

@app.post("/process-video")
def process_uploaded_video(
    file: UploadFile = File(...)
):
    """
    Upload a video and receive a ZIP package containing:

    - Annotated video
    - Captured annotated frames
    - Cropped detections
    - detections.csv
    - tracks_summary.csv
    - run_metadata.json
    """

    # --------------------------------------------------------
    # Validate model and tracker configuration
    # --------------------------------------------------------

    if not MODEL_PATH.is_file():

        raise HTTPException(
            status_code=500,
            detail=(
                "Model file not found. "
                "Set POLYP_MODEL_PATH to the location of best.pt."
            ),
        )

    if not TRACKER_CONFIG_PATH.is_file():

        raise HTTPException(
            status_code=500,
            detail=(
                f"Tracker configuration not found: "
                f"{TRACKER_CONFIG_PATH}"
            ),
        )

    # --------------------------------------------------------
    # Validate uploaded filename and extension
    # --------------------------------------------------------

    if not file.filename:

        raise HTTPException(
            status_code=400,
            detail="No filename provided.",
        )

    allowed_extensions = {
        ".mp4",
        ".avi",
        ".mov",
        ".mkv",
    }

    extension = Path(
        file.filename
    ).suffix.lower()

    if extension not in allowed_extensions:

        raise HTTPException(
            status_code=400,
            detail=(
                "Unsupported video format. "
                "Allowed formats: mp4, avi, mov, mkv."
            ),
        )

    # --------------------------------------------------------
    # Create unique job directory
    # --------------------------------------------------------

    job_id = uuid.uuid4().hex

    job_dir = JOBS_DIR / job_id

    input_dir = job_dir / "input"
    output_dir = job_dir / "output"

    input_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    output_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    input_video_path = (
        input_dir / f"input_video{extension}"
    )

    zip_path = (
        job_dir / "polyp_analysis_results.zip"
    )

    try:

        # ----------------------------------------------------
        # Save uploaded video
        # ----------------------------------------------------

        with open(
            input_video_path,
            "wb"
        ) as destination:

            shutil.copyfileobj(
                file.file,
                destination
            )

        # ----------------------------------------------------
        # Run shared processing pipeline
        # ----------------------------------------------------

        result = process_video(
            video_path=input_video_path,
            model_path=MODEL_PATH,
            output_dir=output_dir,
            tracker_config_path=TRACKER_CONFIG_PATH,
        )

        # ----------------------------------------------------
        # Create ZIP package
        # ----------------------------------------------------

        with zipfile.ZipFile(
            zip_path,
            mode="w",
            compression=zipfile.ZIP_DEFLATED,
        ) as zip_file:

            for path in output_dir.rglob("*"):

                if path.is_file():

                    relative_path = path.relative_to(
                        output_dir
                    )

                    zip_file.write(
                        path,
                        arcname=str(relative_path)
                    )

        if not zip_path.is_file():

            raise RuntimeError(
                "Could not create result ZIP file."
            )

        # ----------------------------------------------------
        # Return ZIP file
        # ----------------------------------------------------

        return FileResponse(
            path=str(zip_path),
            media_type="application/zip",
            filename="polyp_analysis_results.zip",
        )

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Video processing failed: {str(error)}",
        )

    finally:
        file.file.close()


# ============================================================
# 6 - Run API
# ============================================================

# From the project root:
#
# uvicorn api.app:app --host 0.0.0.0 --port 8000
#
# API documentation:
# http://127.0.0.1:8000/docs
