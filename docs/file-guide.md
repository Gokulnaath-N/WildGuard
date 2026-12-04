# WildGuard File Guide

This guide explains the purpose and workflow of the repository's code files. Empty files are identified explicitly rather than assumed to contain implementation.

## Entry Points

### `app.py`

**Purpose:** Expected Streamlit dashboard entry point.

**Current state:** Empty at the documented commit.

**Intended responsibilities:**

- Start the Streamlit server.
- Load dashboard components and trained weights.
- Accept a video, camera, or uploaded-media source.
- Run the inference pipeline.
- Display detections, tracks, behaviors, alerts, FPS, and frame history.

**Run command:**

```bash
streamlit run app.py
```

### `scripts/03_build_dataset.py`

**Purpose:** Builds the filtered dataset.

**Workflow:**

1. Adds the repository root to `sys.path`.
2. Creates required directories.
3. Instantiates `DatasetBuilder`.
4. Calls `build_all()`.
5. Loads and prints the train, validation, and test summaries.

**Run command:**

```bash
python scripts/03_build_dataset.py
```

### `scripts/12_train_detector.py`

**Purpose:** Trains the YOLOv8 animal detector.

**Workflow:**

1. Creates the detector-weight output directory.
2. Verifies `data/final_detection/dataset.yaml` exists.
3. Generates a timestamped run name.
4. Loads `yolov8m.pt`.
5. Trains for 50 epochs at 640×640 resolution.
6. Applies color, rotation, translation, scale, flip, mosaic, and mixup augmentation.
7. Copies `best.pt` into `models/weights/detector/best.pt`.
8. Logs mAP50 and mAP50-95.

**Run command:**

```bash
python scripts/12_train_detector.py
```

## Configuration

### `src/config/settings.py`

Central configuration module.

**Defines:**

- Animal Kingdom and project paths.
- Target species and class indices.
- Detection confidence and IoU thresholds.
- Tracking thresholds and buffer size.
- Behavior window and frame size.
- Alert cooldown and inactivity settings.
- Dashboard refresh interval.
- 23 animal keypoint names.
- Skeleton connections for pose visualization.
- `create_dirs()` directory initialization.

**Design:** environment variables override selected values through `python-dotenv`.

## Data Pipeline

### `src/data/ak_parser.py`

Loads and parses the raw Animal Kingdom metadata and frame annotations.

**`MetadataLoader`**

- Reads the `Action` sheet in `AR_metadata.xlsx`.
- Converts numeric action labels into action names.
- Reads animal names from the `AR` sheet.
- Maps elephant, deer, and tiger names to species names.
- Marks unmatched clips as `unknown`.

**`ActionRecognitionParser`**

- Reads frame-level `train.csv` and `val.csv` files using a space separator.
- Parses comma-separated labels such as `2,40`.
- Adds absolute image paths and species information.
- Aggregates frame rows into clip rows.
- Builds action-name lists and first-frame/video paths.
- Filters clips to the target species.
- Prints per-species and per-action statistics.

### `src/data/dataset_builder.py`

Main clip dataset builder.

**Defines 25 project behavior classes** and maps raw Animal Kingdom label indices to them.

**Main workflow:**

1. Load train and validation metadata.
2. Collapse the frame data into clips.
3. Filter to elephant, deer, and tiger.
4. Remove duplicate clip IDs.
5. Map action labels to project behavior names.
6. Generate behavior indices and a multi-hot behavior vector.
7. Assign species indices.
8. Shuffle each species and split it 70/15/15.
9. Save filtered CSV files and clip-ID lists.
10. Save `action_labels.json`.

**Output columns include:**

- `original_vido_id`
- `video_id`
- `frame_count`
- `species`
- `all_labels`
- `action_names`
- `our_behaviors`
- `our_behavior_idxs`
- `multihot`
- `species_idx`

### `src/data/behavior_dataset.py`

**Purpose:** Dataset or DataLoader implementation for temporal behavior clips.

**Current state:** Empty at the documented commit.

**Expected workflow:**

- Read the filtered behavior CSV files.
- Load sampled frame sequences.
- Resize and normalize frames.
- Return video tensors and multi-hot target vectors.

### `src/data/detection_dataset.py`

**Purpose:** Dataset abstraction for detection images and YOLO labels.

**Current state:** Empty at the documented commit.

**Expected workflow:**

- Enumerate detection images and labels.
- Validate image-label pairs.
- Apply transforms and batching.
- Supply train and validation samples.

### `src/data/__init__.py`

Empty package marker. It allows `src.data` modules to be imported as a Python package.

## Detection and Inference

### `src/models/detector.py`

**Purpose:** Object-detection model wrapper.

**Current state:** Empty at the documented commit.

**Expected responsibilities:**

- Load a YOLOv8 weight file.
- Run batched or single-frame inference.
- Filter boxes by confidence and IoU.
- Convert Ultralytics results into project detection objects.

### `src/models/behavior_classifier.py`

**Purpose:** Temporal behavior model wrapper.

**Current state:** Empty at the documented commit.

**Expected responsibilities:**

- Load behavior-model weights.
- Accept a temporal frame tensor.
- Produce a multi-label behavior vector.
- Apply a confidence threshold.

### `src/inference/pipeline.py`

**Purpose:** End-to-end runtime pipeline.

**Current state:** Empty at the documented commit.

**Expected workflow:**

```text
frame → detector → tracker → temporal buffer → behavior model → alert engine → dashboard
```

It should coordinate timing and pass the detections and track state through each stage.

### `scripts/04_prepare_detection_data.py`

Converts Animal Kingdom clips into YOLO detection training data.

**Workflow:**

1. Load all filtered split CSV files.
2. For each clip, read every Nth JPEG frame.
3. Run pretrained YOLOv8n on elephant frames.
4. Keep COCO elephant detections.
5. Create a 90%-of-image fallback box for deer and tiger.
6. Save images and normalized YOLO labels.
7. Create `dataset.yaml`.
8. Verify image-label pair consistency.

The fallback labels are placeholders and must be manually corrected.

### `scripts/11_merge_and_prepare.py`

Combines independently downloaded Roboflow/YOLO datasets.

**Workflow:**

1. Extract all ZIP exports.
2. Match each ZIP with a remap table.
3. Remap source class indices to elephant/deer/tiger indices.
4. Reject unknown classes and invalid coordinates.
5. Reject the fallback whole-image boxes used in the earlier pseudo-label stage.
6. Deduplicate image filenames.
7. Shuffle and split into 70/15/15 sets.
8. Copy the final images and labels to `data/final_detection/`.
9. Create `dataset.yaml` and verify the split.

### `scripts/08_run_inference.py`

**Purpose:** Intended real-time inference launcher.

**Current state:** Empty at the documented commit.

**Expected workflow:**

- Load detector and behavior weights.
- Open a source stream.
- Execute the pipeline.
- Render detections and alerts.
- Optionally save the result video or JSON logs.

## Tracking

### `src/tracking/tracker.py`

**Purpose:** Associates detection boxes across frames.

**Current state:** Empty at the documented commit.

**Expected workflow:**

- Receive detector boxes and frame information.
- Assign or update track IDs.
- Preserve tracks through occlusion using a frame buffer.
- Remove tracks that exceed the loss threshold.
- Provide track history to behavior and alert modules.

The README identifies ByteTrack/DeepSORT as the intended tracking approach, with supervision dependencies available.

### `src/tracking/__init__.py`

Empty package marker.

## Behavior and Temporal Processing

### `src/behavior/temporal_buffer.py`

**Purpose:** Collects recent frames and detections for each tracked animal.

**Current state:** Empty at the documented commit.

**Expected workflow:**

- Add cropped or full frames to per-track buffers.
- Retain exactly the configured temporal window.
- Use the configured stride to start overlapping windows.
- Produce a model-ready `(C, T, H, W)` tensor.

### `src/behavior/classifier.py`

**Purpose:** Converts temporal clips into behavior predictions.

**Current state:** Empty at the documented commit.

**Expected workflow:**

- Load the behavior model.
- Run temporal inference.
- Apply thresholds to obtain active behaviors.
- Map indices back to names.
- Return confidence values.

### `src/behavior/__init__.py`

Empty package marker.

## Pose Estimation

### `src/pose/pose_estimator.py`

**Purpose:** Optional pose-estimation support.

**Current state:** Empty at the documented commit.

**Expected workflow:**

- Detect animal keypoints.
- Convert keypoints into normalized coordinates.
- Draw skeleton connections.
- Provide pose features to future behavior models.

The skeleton and keypoint names are already defined in `src/config/settings.py`.

### `src/pose/__init__.py`

Empty package marker.

## Alerts

### `src/alerts/rules.py`

**Purpose:** Defines human-readable alert conditions.

**Current state:** Empty at the documented commit.

**Expected rules:**

- Critical: fighting or attacking.
- Critical: being-eaten/predation state.
- High: chasing or fleeing.
- High: keeping still longer than an inactivity threshold.
- Medium: running or flapping ears.
- Low: other catch-all activity.

### `src/alerts/alert_engine.py`

**Purpose:** Evaluates rules and emits alerts.

**Current state:** Empty at the documented commit.

**Expected workflow:**

- Accept tracked behavior and track state.
- Evaluate the configured rules.
- Assign severity and human-readable messages.
- Apply cooldown to avoid duplicate notifications.
- Append JSONL records to `logs/alert_log.jsonl`.

### `src/alerts/__init__.py`

Empty package marker.

## Dashboard and Utilities

### `src/dashboard/components.py`

**Purpose:** Reusable Streamlit UI components.

**Current state:** Empty at the documented commit.

**Expected components:**

- Video frame with detection overlays.
- Species counts.
- Behavior history chart.
- Alert panel.
- FPS and confidence metrics.

### `src/dashboard/__init__.py`

Empty package marker.

### `src/utils/logger.py`

**Purpose:** Central logging setup and JSONL log helpers.

**Current state:** Empty at the documented commit.

**Expected responsibilities:**

- Configure loguru or Python logging.
- Write inference events.
- Write alert events.
- Prevent runtime code from implementing duplicate log setup.

### `src/utils/metrics.py`

**Purpose:** Evaluation metrics.

**Current state:** Empty at the documented commit.

**Expected responsibilities:**

- Detection mAP and precision/recall calculations.
- Tracking identity metrics.
- Behavior accuracy or per-class metrics.
- FPS and latency reporting.

### `src/utils/visualization.py`

**Purpose:** Bounding-box and behavior overlay utilities.

**Current state:** Empty at the documented commit.

**Expected responsibilities:**

- Draw detection boxes and species names.
- Draw track IDs.
- Draw behavior labels.
- Draw keypoints or skeletons.
- Overlay FPS and alert state.

### Utility package markers

`src/utils/__init__.py`, `src/models/__init__.py`, and `src/inference/__init__.py` are currently empty package markers.

## Scripts

### `scripts/00_inspect_raw_data.py`

**Purpose:** Inspect raw Animal Kingdom dataset structure and file counts.

**Run command:**

```bash
python scripts/00_inspect_raw_data.py
```

### `scripts/01_verify_metadata.py`

**Purpose:** Verify that required Animal Kingdom CSV, Excel, image, and video files exist and are readable.

**Run command:**

```bash
python scripts/01_verify_metadata.py
```

### `scripts/02_dump_action_labels.py`

**Purpose:** Read the action metadata sheet and print/export a label-to-name table for behavior mapping.

**Run command:**

```bash
python scripts/02_dump_action_labels.py
```

### `scripts/05_select_annotation_subset.py`

**Purpose:** Select a smaller or target-specific annotation subset for development and testing.

**Run command:**

```bash
python scripts/05_select_annotation_subset.py
```

### `scripts/10_inspect_zips.py`

**Purpose:** Inspect the contents and class structure of exported Roboflow ZIP archives.

**Run command:**

```bash
python scripts/10_inspect_zips.py
```

### `scripts/11b_debug.py`

**Purpose:** Debug the extraction and merged-dataset preparation process.

### `scripts/11c_fix_missing_labels.py`

**Purpose:** Investigate and recover missing label files in exported detection datasets.

### `scripts/11d_final_fix.py`

**Purpose:** Apply a final correction pass before YOLO detector training.

## Notebooks

All notebook files are empty blobs at the documented commit.

- `notebooks/01_dataset_eda.ipynb` — intended dataset exploratory analysis.
- `notebooks/02_annotation_analysis.ipynb` — intended action and species annotation analysis.
- `notebooks/03_detection_baseline.ipynb` — intended YOLO baseline experiments.
- `notebooks/04_behavior_analysis.ipynb` — intended temporal behavior analysis.

## Tests

Tests are currently empty blobs at the documented commit.

- `tests/test_parser.py` — expected tests for metadata and frame parsing.
- `tests/test_detector.py` — expected detector-loading and inference tests.
- `tests/test_tracker.py` — expected tracking identity and loss tests.
- `tests/test_alerts.py` — expected alert rule and cooldown tests.
- `tests/test_excel.py` — expected Excel metadata loading tests.

## Data and Reports

### `data/annotations/`

- `filtered_train.csv`, `filtered_val.csv`, `filtered_test.csv`: clip-level project splits.
- `action_labels.json`: behavior and species label metadata.

### `data/splits/`

Contains one text file per split with original clip IDs:

- `train_ids.txt`
- `val_ids.txt`
- `test_ids.txt`

### `reports/`

Contains empty placeholder HTML report files at the documented commit:

- `eda_report.html`
- `evaluation_report.html`

### Weight files

- `yolov8n.pt`: small pretrained YOLO weight file.
- `yolov8m.pt`: medium pretrained YOLO weight file.
- `yolo26n.pt`: additional weight file.

Generated or fine-tuned weights should be stored under `models/weights/`.

## Dependency Groups

`requirements.txt` includes:

- Deep learning: PyTorch and torchvision.
- Computer vision: OpenCV, Pillow, Ultralytics.
- Data: pandas, NumPy, OpenPyXL, scikit-learn.
- Tracking: supervision.
- Dashboard: Streamlit and Plotly.
- Utilities: tqdm, YAML, loguru, rich, dotenv.
- Evaluation: pycocotools.
