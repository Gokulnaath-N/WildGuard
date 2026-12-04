# WildGuard Workflow Guide

## 1. Environment Setup

```bash
pip install -r requirements.txt
```

Create or configure an `.env` file if the Animal Kingdom dataset is outside the default location:

```dotenv
AK_ROOT=data/raw/Animal_Kingdom
PROJECT_ROOT=.
CONFIDENCE_THRESHOLD=0.5
ALERT_COOLDOWN_SECONDS=30
INACTIVITY_ALERT_SECONDS=120
DETECTOR_WEIGHTS=models/weights/detector/best.pt
BEHAVIOR_WEIGHTS=models/weights/behavior/best.pt
```

## 2. Build Behavior Dataset Splits

```bash
python scripts/03_build_dataset.py
```

This reads the Animal Kingdom frame-level data, creates clip-level records, filters species, maps behavior labels, and writes:

```text
data/annotations/filtered_train.csv
data/annotations/filtered_val.csv
data/annotations/filtered_test.csv
data/annotations/action_labels.json
data/splits/train_ids.txt
data/splits/val_ids.txt
data/splits/test_ids.txt
```

## 3. Prepare Detection Frames

```bash
python scripts/04_prepare_detection_data.py --sample-rate 4 --conf 0.3
```

This extracts sampled frames and creates pseudo-labels. Elephant frames use pretrained YOLO detections when available. Deer and tiger frames receive placeholder whole-image boxes.

## 4. Review and Export Labels

Review the generated fallback boxes with a labeling tool such as Label Studio or Roboflow. Export each source dataset as YOLO-format images and label text files.

Place ZIP exports under:

```text
data/roboflow_exports/
```

## 5. Merge Detection Datasets

```bash
python scripts/11_merge_and_prepare.py
```

This extracts exports, remaps class IDs to:

- `0` elephant
- `1` deer
- `2` tiger

and creates:

```text
data/final_detection/images/train/
data/final_detection/images/val/
data/final_detection/images/test/
data/final_detection/labels/train/
data/final_detection/labels/val/
data/final_detection/labels/test/
data/final_detection/dataset.yaml
```

## 6. Train YOLOv8

```bash
python scripts/12_train_detector.py
```

The script starts from `yolov8m.pt` and saves the best detector to:

```text
models/weights/detector/best.pt
```

Review:

- mAP50
- mAP50-95
- training plots
- per-class detections

## 7. Train or Configure Behavior Recognition

Before runtime behavior recognition is complete, the behavior workflow needs:

1. Frame or crop sequences for each clip.
2. Frame resizing to `112×112`.
3. 16-frame temporal windows.
4. An 8-frame overlap stride.
5. A multi-label classifier with 25 outputs.
6. Saved weights at `models/weights/behavior/best.pt`.

## 8. Run Runtime Monitoring

Once `app.py` and `src/inference/pipeline.py` are implemented:

```bash
python scripts/08_run_inference.py
streamlit run app.py
```

Expected runtime sequence:

```text
Input frame
  → YOLO detection
  → species and box filtering
  → multi-object tracking
  → per-track temporal buffer
  → behavior prediction
  → alert rule evaluation
  → dashboard/log output
```

## 9. Rebuild Order After Data Changes

Use this order when source labels or datasets change:

1. Rebuild filtered annotations.
2. Recreate detection frames.
3. Correct labels manually or in Roboflow.
4. Merge exports.
5. Retrain YOLO.
6. Retrain the behavior model.
7. Run inference and verify alerts.

## 10. Verification Checklist

- Confirm the target species are elephant, deer, and tiger.
- Confirm all final YOLO labels use indices `0`, `1`, and `2`.
- Confirm each image has exactly one matching label file.
- Remove very large fallback boxes before training.
- Confirm train, validation, and test counts are non-empty.
- Confirm behavior indices match `action_labels.json`.
- Confirm detector and behavior weight paths exist.
- Confirm alert cooldown and inactivity values are appropriate for the deployment environment.
