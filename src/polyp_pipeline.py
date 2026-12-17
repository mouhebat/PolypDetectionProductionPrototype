# -*- coding: utf-8 -*-


# ============================================================
# polyp_pipeline.py
# Shared video detection and tracking pipeline
# ============================================================

import json
import time
import cv2
import torch
import numpy as np
import pandas as pd

from pathlib import Path
from datetime import datetime, timezone
from ultralytics import YOLO


# ============================================================
# Default pipeline parameters
# ============================================================

TRACK_CONF = 0.10
CAPTURE_CONF = 0.65

MIN_TRACK_OBSERVATIONS = 5
MIN_CAPTURE_GAP_SEC = 1.0
MAX_CAPTURES_PER_TRACK = 3

IOU_THRESHOLD = 0.70
JPEG_QUALITY = 95


# ============================================================
# Helper: select candidate frames
# ============================================================

def select_candidates(
    candidates,
    fps,
    min_gap_sec=MIN_CAPTURE_GAP_SEC,
    max_captures=MAX_CAPTURES_PER_TRACK,
):
    """
    Select high-confidence frames with a minimum time gap.

    candidates:
        List of dictionaries containing frame_index and confidence.

    Returns:
        Selected candidates ordered by frame time.
    """

    if not candidates:
        return []

    min_gap_frames = max(
        1,
        int(round(fps * min_gap_sec))
    )

    sorted_candidates = sorted(
        candidates,
        key=lambda item: item["confidence"],
        reverse=True
    )

    selected = []

    for candidate in sorted_candidates:

        frame_index = candidate["frame_index"]

        if all(
            abs(frame_index - item["frame_index"])
            >= min_gap_frames
            for item in selected
        ):
            selected.append(candidate)

        if len(selected) >= max_captures:
            break

    return sorted(
        selected,
        key=lambda item: item["frame_index"]
    )


# ============================================================
# Main processing function
# ============================================================

def process_video(
    video_path,
    model_path,
    output_dir,
    tracker_config_path,
    track_conf=TRACK_CONF,
    capture_conf=CAPTURE_CONF,
    min_track_observations=MIN_TRACK_OBSERVATIONS,
    min_capture_gap_sec=MIN_CAPTURE_GAP_SEC,
    max_captures_per_track=MAX_CAPTURES_PER_TRACK,
    iou_threshold=IOU_THRESHOLD,
    jpeg_quality=JPEG_QUALITY,
    model=None,
):
    """
    Detect and track polyps in a video.

    Outputs:
        annotated_video/tracked_video.mp4
        captured_frames/
        crops/
        reports/detections.csv
        reports/tracks_summary.csv
        reports/run_metadata.json
    """

    video_path = Path(video_path)
    model_path = Path(model_path)
    output_dir = Path(output_dir)
    tracker_config_path = Path(tracker_config_path)

    if not video_path.is_file():
        raise FileNotFoundError(
            f"Video not found: {video_path}"
        )

    if not tracker_config_path.is_file():
        raise FileNotFoundError(
            f"Tracker config not found: {tracker_config_path}"
        )

    if model is None:
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Model not found: {model_path}"
            )

        # A fresh model instance is created for each video.
        # This prevents tracker state from leaking between videos.
        model = YOLO(str(model_path))

    # --------------------------------------------------------
    # Output directories
    # --------------------------------------------------------

    annotated_dir = output_dir / "annotated_video"
    captured_dir = output_dir / "captured_frames"
    crops_dir = output_dir / "crops"
    reports_dir = output_dir / "reports"

    for directory in [
        annotated_dir,
        captured_dir,
        crops_dir,
        reports_dir,
    ]:
        directory.mkdir(parents=True, exist_ok=True)

    annotated_video_path = (
        annotated_dir / "tracked_video.mp4"
    )

    detections_csv_path = (
        reports_dir / "detections.csv"
    )

    tracks_summary_path = (
        reports_dir / "tracks_summary.csv"
    )

    metadata_json_path = (
        reports_dir / "run_metadata.json"
    )

    # --------------------------------------------------------
    # Open input video
    # --------------------------------------------------------

    cap = cv2.VideoCapture(str(video_path))

    if not cap.isOpened():
        raise RuntimeError(
            f"Could not open video: {video_path}"
        )

    fps = cap.get(cv2.CAP_PROP_FPS)
    total_frames = int(
        cap.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    width = int(
        cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    if fps <= 0:
        cap.release()
        raise ValueError("Invalid video FPS.")

    # --------------------------------------------------------
    # Video writer
    # --------------------------------------------------------

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")

    writer = cv2.VideoWriter(
        str(annotated_video_path),
        fourcc,
        fps,
        (width, height),
    )

    if not writer.isOpened():
        cap.release()
        raise RuntimeError(
            "Could not create annotated video."
        )

    # --------------------------------------------------------
    # Tracking state
    # --------------------------------------------------------

    detection_rows = []

    # Each track stores its observations and high-confidence
    # candidate frames.
    track_data = {}

    frame_index = 0
    start_time = time.perf_counter()

    device_name = (
        torch.cuda.get_device_name(0)
        if torch.cuda.is_available()
        else "CPU"
    )

    # --------------------------------------------------------
    # Frame-by-frame detection and tracking
    # --------------------------------------------------------

    try:

        while True:

            ret, frame = cap.read()

            if not ret:
                break

            frame_index += 1

            annotated_frame = frame.copy()

            results = model.track(
                frame,
                persist=True,
                tracker=str(tracker_config_path),
                conf=track_conf,
                iou=iou_threshold,
                verbose=False,
            )

            result = results[0]
            boxes = result.boxes

            if boxes is not None and len(boxes) > 0:

                xyxy = boxes.xyxy.cpu().numpy()
                confidences = boxes.conf.cpu().numpy()
                classes = boxes.cls.cpu().numpy()

                if boxes.id is not None:
                    track_ids = (
                        boxes.id.cpu().numpy().astype(int)
                    )
                else:
                    track_ids = np.full(
                        len(xyxy),
                        -1,
                        dtype=int
                    )

                for bbox, confidence, class_id, track_id in zip(
                    xyxy,
                    confidences,
                    classes,
                    track_ids,
                ):

                    x1, y1, x2, y2 = map(
                        int,
                        bbox
                    )

                    # Clip coordinates to image boundaries.
                    x1 = max(0, min(x1, width - 1))
                    x2 = max(0, min(x2, width - 1))
                    y1 = max(0, min(y1, height - 1))
                    y2 = max(0, min(y2, height - 1))

                    box_width = max(0, x2 - x1)
                    box_height = max(0, y2 - y1)
                    box_area = box_width * box_height

                    timestamp_sec = (
                        frame_index - 1
                    ) / fps

                    displayed = (
                        confidence >= capture_conf
                    )

                    detection_rows.append({
                        "frame_index": frame_index,
                        "timestamp_sec": timestamp_sec,
                        "track_id": int(track_id),
                        "class_id": int(class_id),
                        "confidence": float(confidence),
                        "x1": x1,
                        "y1": y1,
                        "x2": x2,
                        "y2": y2,
                        "width": box_width,
                        "height": box_height,
                        "area": box_area,
                        "displayed": bool(displayed),
                    })

                    # Track observations are counted only
                    # when the tracker assigned a valid ID.
                    if track_id >= 0:

                        if track_id not in track_data:
                            track_data[track_id] = {
                                "observations": [],
                                "candidates": [],
                            }

                        track_data[track_id][
                            "observations"
                        ].append({
                            "frame_index": frame_index,
                            "timestamp_sec": timestamp_sec,
                            "confidence": float(confidence),
                        })

                    # Draw only high-confidence detections.
                    if displayed:

                        cv2.rectangle(
                            annotated_frame,
                            (x1, y1),
                            (x2, y2),
                            (0, 255, 0),
                            2,
                        )

                        label = (
                            f"Polyp "
                            f"{confidence:.2f} "
                            f"ID:{track_id}"
                        )

                        cv2.putText(
                            annotated_frame,
                            label,
                            (x1, max(20, y1 - 10)),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.6,
                            (0, 255, 0),
                            2,
                        )

                        # Keep candidates only for valid tracks.
                        if (
                            track_id >= 0
                            and confidence >= capture_conf
                        ):

                            # Store original crop and annotated
                            # frame as JPEG bytes.
                            crop = frame[
                                y1:y2,
                                x1:x2
                            ].copy()

                            if crop.size > 0:

                                encode_params = [
                                    cv2.IMWRITE_JPEG_QUALITY,
                                    jpeg_quality,
                                ]

                                crop_ok, crop_buffer = (
                                    cv2.imencode(
                                        ".jpg",
                                        crop,
                                        encode_params,
                                    )
                                )

                                frame_ok, frame_buffer = (
                                    cv2.imencode(
                                        ".jpg",
                                        annotated_frame,
                                        encode_params,
                                    )
                                )

                                if crop_ok and frame_ok:

                                    track_data[track_id][
                                        "candidates"
                                    ].append({
                                        "frame_index": frame_index,
                                        "timestamp_sec": timestamp_sec,
                                        "confidence": float(confidence),
                                        "crop_bytes": crop_buffer.tobytes(),
                                        "frame_bytes": frame_buffer.tobytes(),
                                    })

            writer.write(annotated_frame)

    finally:
        cap.release()
        writer.release()

    # --------------------------------------------------------
    # Select and save captured frames and crops
    # --------------------------------------------------------

    capture_counts = {}

    for track_id, data in track_data.items():

        high_conf_observations = [
            item
            for item in data["observations"]
            if item["confidence"] >= capture_conf
        ]

        if len(high_conf_observations) < min_track_observations:
            capture_counts[track_id] = 0
            continue

        selected = select_candidates(
            data["candidates"],
            fps=fps,
            min_gap_sec=min_capture_gap_sec,
            max_captures=max_captures_per_track,
        )

        track_capture_dir = (
            captured_dir / f"track_{track_id:03d}"
        )

        track_crop_dir = (
            crops_dir / f"track_{track_id:03d}"
        )

        track_capture_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        track_crop_dir.mkdir(
            parents=True,
            exist_ok=True
        )

        for capture_number, candidate in enumerate(
            selected,
            start=1
        ):

            filename = (
                f"track_{track_id:03d}_"
                f"capture_{capture_number:02d}_"
                f"frame_{candidate['frame_index']:06d}.jpg"
            )

            frame_path = track_capture_dir / filename
            crop_path = track_crop_dir / filename

            frame_path.write_bytes(
                candidate["frame_bytes"]
            )

            crop_path.write_bytes(
                candidate["crop_bytes"]
            )

            # Mark the corresponding detection as captured.
            for row in detection_rows:
                if (
                    row["track_id"] == track_id
                    and row["frame_index"] == candidate["frame_index"]
                ):
                    row["captured"] = True
                    row["capture_number"] = capture_number

        capture_counts[track_id] = len(selected)

    # --------------------------------------------------------
    # Save detections CSV
    # --------------------------------------------------------

    detections_columns = [
        "frame_index",
        "timestamp_sec",
        "track_id",
        "class_id",
        "confidence",
        "x1",
        "y1",
        "x2",
        "y2",
        "width",
        "height",
        "area",
        "displayed",
        "captured",
        "capture_number",
    ]

    detections_df = pd.DataFrame(
        detection_rows
    )

    if not detections_df.empty:

        if "captured" not in detections_df.columns:
            detections_df["captured"] = False

        if "capture_number" not in detections_df.columns:
            detections_df["capture_number"] = np.nan

    detections_df = detections_df.reindex(
        columns=detections_columns
    )

    detections_df.to_csv(
        detections_csv_path,
        index=False
    )

    # --------------------------------------------------------
    # Build tracks summary
    # --------------------------------------------------------

    summary_rows = []

    for track_id, data in track_data.items():

        observations = data["observations"]

        if not observations:
            continue

        confidences = [
            item["confidence"]
            for item in observations
        ]

        timestamps = [
            item["timestamp_sec"]
            for item in observations
        ]

        frame_indices = [
            item["frame_index"]
            for item in observations
        ]

        high_conf_count = sum(
            confidence >= capture_conf
            for confidence in confidences
        )

        summary_rows.append({
            "track_id": int(track_id),
            "total_observations": len(observations),
            "max_confidence": float(max(confidences)),
            "mean_confidence": float(np.mean(confidences)),
            "min_confidence": float(min(confidences)),
            "first_frame": int(min(frame_indices)),
            "last_frame": int(max(frame_indices)),
            "start_time_sec": float(min(timestamps)),
            "end_time_sec": float(max(timestamps)),
            "duration_sec": float(
                max(timestamps) - min(timestamps)
            ),
            "high_conf_observations": int(high_conf_count),
            "captured_images": int(
                capture_counts.get(track_id, 0)
            ),
        })

    summary_columns = [
        "track_id",
        "total_observations",
        "max_confidence",
        "mean_confidence",
        "min_confidence",
        "first_frame",
        "last_frame",
        "start_time_sec",
        "end_time_sec",
        "duration_sec",
        "high_conf_observations",
        "captured_images",
    ]

    summary_df = pd.DataFrame(
        summary_rows,
        columns=summary_columns,
    )

    summary_df.to_csv(
        tracks_summary_path,
        index=False
    )

    # --------------------------------------------------------
    # Run metadata
    # --------------------------------------------------------

    processing_time = (
        time.perf_counter() - start_time
    )

    metadata = {
        "purpose": "Research and portfolio prototype",
        "clinical_validation": False,

        "model_path": str(model_path),
        "video_path": str(video_path),
        "tracker_config_path": str(tracker_config_path),

        "video": {
            "fps": float(fps),
            "total_frames": int(total_frames),
            "processed_frames": int(frame_index),
            "width": int(width),
            "height": int(height),
            "duration_sec": float(
                total_frames / fps
            ),
        },

        "pipeline_parameters": {
            "track_conf": float(track_conf),
            "capture_conf": float(capture_conf),
            "min_track_observations": int(
                min_track_observations
            ),
            "min_capture_gap_sec": float(
                min_capture_gap_sec
            ),
            "max_captures_per_track": int(
                max_captures_per_track
            ),
            "iou_threshold": float(iou_threshold),
            "jpeg_quality": int(jpeg_quality),
        },

        "summary": {
            "total_detections": int(len(detection_rows)),
            "total_tracks": int(len(track_data)),
            "tracks_with_captures": int(
                sum(count > 0 for count in capture_counts.values())
            ),
            "total_captured_images": int(
                sum(capture_counts.values())
            ),
        },

        "processing": {
            "processing_time_sec": float(processing_time),
            "execution_time_utc": datetime.now(
                timezone.utc
            ).isoformat(),
            "device": device_name,
        },
    }

    with open(
        metadata_json_path,
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            metadata,
            file,
            indent=4,
            ensure_ascii=False,
        )

    return {
        "output_dir": output_dir,
        "annotated_video": annotated_video_path,
        "detections_csv": detections_csv_path,
        "tracks_summary_csv": tracks_summary_path,
        "metadata_json": metadata_json_path,
        "captured_frames_dir": captured_dir,
        "crops_dir": crops_dir,
        "metadata": metadata,
    }
