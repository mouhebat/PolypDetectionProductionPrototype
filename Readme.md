# YOLO26n Polyp Detection and Tracking

A computer vision project for **colorectal polyp detection and video tracking** using YOLO26n, BoT-SORT, and FastAPI.

The project covers model training, video-based detection and tracking, automated frame and crop extraction, structured reporting, and REST API-based video processing.

## Project Overview

The project consists of three main components:

### 1. Polyp Detection Model Training

- Training a YOLO26n object detection model on a custom polyp dataset.
- Applying data augmentation and training optimization.
- Evaluating model performance using Precision, Recall, and mAP metrics.
- Saving the trained model weights for inference.

### 2. Video Detection and Tracking

- Detecting polyps in video frames using YOLO26n.
- Tracking detected objects across consecutive frames using BoT-SORT.
- Selecting high-confidence detection frames.
- Extracting and saving selected annotated frames and corresponding image crops.
- Generating structured CSV and JSON reports.

### 3. FastAPI Application

- Accepting video uploads through a REST API.
- Processing videos using the shared detection and tracking pipeline.
- Packaging generated outputs into a ZIP archive.
- Returning the ZIP file as the API response.

## Model Architecture and Training

| Configuration | Value |
|---|---|
| Model | YOLO26n |
| Pretrained weights | yolo26n.pt |
| Training epochs | 30 |
| Batch size | 32 |
| Image size | 640 × 640 |
| Number of classes | 1 (Polyp) |
| Parameters | 2,389,735 |
| GFLOPs | 5.4 |
| Framework | Ultralytics |

## Model Evaluation

### YOLO26n Validation Results

The following results were obtained during the initial validation of the trained YOLO26n model (`best.pt`).

| Metric | YOLO26n |
|---|---:|
| Precision | 0.878 |
| Recall | 0.781 |
| mAP@0.5 | 0.895 |
| mAP@0.5:0.95 | 0.697 |

Validation dataset:
- Images: 545
- Instances: 545

### Comparative Evaluation

YOLO11n and YOLO26n were also evaluated on the same validation split using identical evaluation settings.

| Metric | YOLO11n | YOLO26n |
|---|---:|---:|
| Precision | 0.8822 | **0.8951** |
| Recall | 0.8791 | **0.8925** |
| mAP@0.5 | 0.9331 | **0.9480** |
| mAP@0.5:0.95 | 0.7316 | **0.7618** |

Evaluation settings:
- Image size: 640
- Confidence threshold: 0.001
- IoU threshold: 0.7
- Dataset split: Validation

YOLO26n achieved higher Precision, Recall, and mAP values in this comparative evaluation.

*Note: The two evaluation tables represent different evaluation configurations. Their results should not be directly mixed. No independent test-set results are reported.*

## Tracking Configuration

Object tracking is performed using BoT-SORT.

The tracker configuration is maintained separately in:

`config/botsort.yaml`

Key configuration parameters include:

- High detection threshold: 0.65
- Low detection threshold: 0.10
- New track threshold: 0.65
- Track buffer: 60
- Matching threshold: 0.80
- Global motion compensation: sparse optical flow
- Re-identification: enabled

## Shared Video Processing Pipeline

The core processing logic is implemented in:

`src/polyp_pipeline.py`

The same `process_video()` function is used by both:
- The video detection and tracking notebook.
- The FastAPI application.

This shared architecture avoids duplicating the video-processing logic and keeps both execution paths consistent.

## Output Files

The video processing pipeline generates the following outputs:

| Output | Description |
|---|---|
| `tracked_video.mp4` | Annotated video with detection boxes and tracking IDs |
| `frames/` | Selected annotated video frames |
| `crops/` | Cropped detection regions |
| `detections.csv` | Detection-level information |
| `tracks_summary.csv` | Track-level summary |
| `run_metadata.json` | Processing configuration and execution metadata |

## Project Structure

```text
PolypDetectionProductionPrototype/
│
├── notebooks/
│   ├── 01_model_training.ipynb
│   └── 02_video_detection_tracking.ipynb
│
├── src/
│   └── polyp_pipeline.py
│
├── api/
│   └── app.py
│
├── config/
│   └── botsort.yaml
│
├── outputs/
│   └── tracking_run/
│       ├── annotated_video/
│       │   └── tracked_video.mp4
│       ├── frames/
│       ├── crops/
│       ├── detections.csv
│       ├── tracks_summary.csv
│       └── run_metadata.json
│
├── requirements.txt
├── .gitignore
└── README.md
```

## Technologies

- Python
- YOLO26n
- Ultralytics
- BoT-SORT
- OpenCV
- NumPy
- Pandas
- FastAPI
- Uvicorn
- Google Colab

## Installation

Clone the repository:

```bash
git clone <YOUR_REPOSITORY_URL>
cd PolypDetectionProductionPrototype
```

Install dependencies:

```bash
pip install -r requirements.txt
```

The dataset and trained model weights are not included in this repository.

## Running the Notebooks

The notebooks are designed to run in Google Colab.

1. Open the notebook in Google Colab.
2. Mount Google Drive.
3. Configure the dataset, model, and video paths.
4. Run the notebook cells.

| Notebook | Description |
|---|---|
| `01_model_training.ipynb` | YOLO26n model training |
| `02_video_detection_tracking.ipynb` | Video detection and tracking |

## Running the FastAPI Application

Configure the trained model path using the `POLYP_MODEL_PATH` environment variable.

Linux / macOS:

```bash
export POLYP_MODEL_PATH="/path/to/best.pt"
```

Windows PowerShell:

```powershell
$env:POLYP_MODEL_PATH = "C:\path\to\best.pt"
```

Start the API from the project root:

```bash
uvicorn api.app:app --host 0.0.0.0 --port 8000
```

### API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| GET | `/` | API health check |
| POST | `/process-video` | Upload and process a video |

Supported video formats:
- MP4
- AVI
- MOV
- MKV

The `POST /process-video` endpoint returns a ZIP archive named:

`polyp_analysis_results.zip`

The archive contains the generated video, selected frames, crops, CSV reports, and JSON metadata.

### API Documentation

After starting the application, open:

`http://127.0.0.1:8000/docs`

Interactive API documentation is provided by Swagger UI.

## Limitations and Disclaimer

- The dataset and trained model weights are not included in this repository.
- Model evaluation results are based on the validation dataset.
- No independent test-set performance is reported.
- Tracking performance has not been independently evaluated using metrics such as IDF1 or MOTA.
- This project is a technical and research prototype.
- It is not intended for clinical diagnosis or direct medical decision-making.

