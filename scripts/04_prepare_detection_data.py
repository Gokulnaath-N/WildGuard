# scripts/04_prepare_detection_data.py
"""
Detection Data Preparation
===========================
Extracts frames from the 288 target clips and creates
YOLO-format bounding box labels using pretrained YOLOv8.

IMPORTANT — Two-stage labeling strategy:
  Stage A (this script):
    Elephant → COCO class 22 → pretrained YOLO detects well ✅
    Deer     → COCO has no deer → we mark whole image, flag for review ⚠️
    Tiger    → COCO has no tiger → we mark whole image, flag for review ⚠️

  Stage B (manual, after this script):
    Open data/processed/detection/ in Label Studio or Roboflow
    Fix/draw bounding boxes for deer and tiger frames
    Elephant boxes: spot-check ~20 images, fix bad detections

HOW TO INSTALL LABEL STUDIO (free, runs locally):
  pip install label-studio
  label-studio start

After labeling: re-run this script with --use-manual-labels flag
to merge your manual labels with auto-labels.

Usage:
  python scripts/04_prepare_detection_data.py
  python scripts/04_prepare_detection_data.py --sample-rate 4 --conf 0.3
"""

import argparse
import shutil
import sys
from pathlib import Path

import cv2
import numpy as np
import yaml
from loguru import logger
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import (
    DETECTION_DIR,
    DETECTION_IMG_SIZE,
    TARGET_SPECIES,
    create_dirs,
)
from src.data.dataset_builder import DatasetBuilder


# ─── COCO class index for animals in pretrained YOLOv8 ───────────────────────
# Pretrained on COCO dataset which has 80 classes.
# Only elephant is present. Deer and tiger are NOT in COCO.
COCO_TO_OUR_CLASS = {
    22: 0,   # COCO 'elephant' → our class 0 (elephant)
    # 17: cat  — not using, too different from tiger
    # 19: horse — not using
}

# For species without COCO match, we use a fallback whole-image box
# These need manual review in Label Studio
NEEDS_MANUAL_LABEL = {"deer", "tiger"}


def extract_frames(
    clip_folder: Path,
    clip_id: str,
    sample_rate: int = 4,
) -> list:
    """
    Load every Nth frame from a clip's image folder.

    Args:
        clip_folder : path to folder like .../image/AAOYRUDX/
        clip_id     : clip ID string like 'AAOYRUDX'
        sample_rate : take 1 frame every N frames (4 = 25% of frames)

    Returns:
        List of (frame_index, numpy_array) tuples, sorted by frame_index
    """
    if not clip_folder.exists():
        logger.warning(f"Clip folder missing: {clip_folder}")
        return []

    # Frame files follow pattern: CLIPID_t000001.jpg, CLIPID_t000002.jpg ...
    frame_files = sorted(clip_folder.glob("*.jpg"))
    if not frame_files:
        frame_files = sorted(clip_folder.glob("*.png"))

    if not frame_files:
        logger.warning(f"No frame images found in: {clip_folder}")
        return []

    # Sample every Nth frame
    sampled = frame_files[::sample_rate]

    frames = []
    for f in sampled:
        img = cv2.imread(str(f))
        if img is not None:
            # Extract frame number from filename
            # AAOYRUDX_t000001.jpg → 1
            try:
                frame_num = int(f.stem.split("_t")[-1])
            except (ValueError, IndexError):
                frame_num = len(frames)
            frames.append((frame_num, img))

    return frames


def save_yolo_label(
    detections: list,
    label_path: Path,
    img_w: int,
    img_h: int,
):
    """
    Save detections in YOLO format.

    YOLO format (one line per detection):
      class_idx  cx  cy  w  h
      All values normalized to [0, 1].
      cx, cy = center of box. w, h = width and height.

    Example:
      0  0.512  0.483  0.342  0.671
      ↑  ↑      ↑      ↑      ↑
      class  cx   cy    w      h
    """
    lines = []
    for det in detections:
        cls_idx, x1, y1, x2, y2 = det

        # Convert pixel coords → normalized center+size
        cx = ((x1 + x2) / 2) / img_w
        cy = ((y1 + y2) / 2) / img_h
        w  = (x2 - x1) / img_w
        h  = (y2 - y1) / img_h

        # Clamp all values to [0, 1] (occasional float precision issues)
        cx = float(np.clip(cx, 0.0, 1.0))
        cy = float(np.clip(cy, 0.0, 1.0))
        w  = float(np.clip(w,  0.0, 1.0))
        h  = float(np.clip(h,  0.0, 1.0))

        # Skip degenerate boxes (too small)
        if w < 0.01 or h < 0.01:
            continue

        lines.append(f"{cls_idx} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")

    with open(label_path, "w") as f:
        f.write("\n".join(lines))


def make_fallback_box(
    class_idx: int,
    img_w: int,
    img_h: int,
    margin: float = 0.05,
) -> list:
    """
    Create a whole-image bounding box with a small margin.
    Used when pretrained YOLO can't detect the species (deer, tiger).
    These MUST be reviewed manually — they are placeholders only.

    Returns list with one detection tuple.
    """
    x1 = img_w * margin
    y1 = img_h * margin
    x2 = img_w * (1 - margin)
    y2 = img_h * (1 - margin)
    return [(class_idx, x1, y1, x2, y2)]


def prepare_detection_data(
    sample_rate: int = 4,
    conf_threshold: float = 0.3,
):
    """
    Main pipeline:
    1. Load filtered splits (200 train, 42 val, 46 test clips)
    2. For each clip, extract sampled frames
    3. Run pretrained YOLO for elephant detection
    4. Create fallback boxes for deer/tiger
    5. Save images + YOLO labels
    """
    create_dirs()

    # Load filtered splits
    builder = DatasetBuilder()

    # Load from disk (already built by script 03)
    import pandas as pd
    from src.config.settings import ANNOTATIONS_DIR
    splits = {}
    for split in ("train", "val", "test"):
        path = ANNOTATIONS_DIR / f"filtered_{split}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Filtered split not found: {path}\n"
                f"Run scripts/03_build_dataset.py first."
            )
        df = pd.read_csv(path)
        splits[split] = df
        logger.info(f"Loaded {split}: {len(df)} clips")

    # Load pretrained YOLOv8 for elephant detection
    logger.info("\nLoading pretrained YOLOv8n for elephant pseudo-labeling...")
    try:
        from ultralytics import YOLO
        yolo = YOLO("yolov8n.pt")   # smallest and fastest for pseudo-labeling
        yolo_available = True
        logger.info("  YOLOv8n loaded ✅")
    except Exception as e:
        logger.warning(f"  YOLO not available: {e}")
        logger.warning("  Will use fallback boxes for ALL species.")
        yolo_available = False
        yolo = None

    # Counters for summary
    total_frames   = 0
    auto_labeled   = 0
    fallback_boxes = 0
    missing_clips  = 0

    # Process each split
    for split_name, split_df in splits.items():
        logger.info(f"\n{'='*50}")
        logger.info(f"Processing {split_name} split ({len(split_df)} clips)...")
        logger.info(f"{'='*50}")

        img_out_dir = DETECTION_DIR / "images" / split_name
        lbl_out_dir = DETECTION_DIR / "labels" / split_name
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)

        for _, clip_row in tqdm(
            split_df.iterrows(),
            total=len(split_df),
            desc=f"  {split_name}",
        ):
            clip_id     = str(clip_row["original_vido_id"])
            species     = str(clip_row["species"])
            class_idx   = int(clip_row["species_idx"])   # 0=elephant,1=deer,2=tiger
            clip_folder = Path(str(clip_row["clip_folder"]))

            # Extract sampled frames
            frames = extract_frames(clip_folder, clip_id, sample_rate=sample_rate)

            if not frames:
                missing_clips += 1
                continue

            for frame_num, img in frames:
                total_frames += 1
                img_h, img_w = img.shape[:2]

                # Unique filename: speciesname_clipid_framenum
                stem     = f"{species}_{clip_id}_{frame_num:06d}"
                img_path = img_out_dir / f"{stem}.jpg"
                lbl_path = lbl_out_dir / f"{stem}.txt"

                # Save frame image
                cv2.imwrite(str(img_path), img)

                # Get bounding box labels
                detections = []

                if species == "elephant" and yolo_available:
                    # ── Elephant: use pretrained YOLO (COCO class 22) ────────
                    results = yolo.predict(
                        img,
                        conf=conf_threshold,
                        verbose=False,
                        imgsz=DETECTION_IMG_SIZE,
                    )
                    for r in results:
                        for box in r.boxes:
                            coco_cls = int(box.cls.item())
                            if coco_cls in COCO_TO_OUR_CLASS:
                                our_cls = COCO_TO_OUR_CLASS[coco_cls]
                                x1, y1, x2, y2 = box.xyxy[0].tolist()
                                detections.append((our_cls, x1, y1, x2, y2))
                                auto_labeled += 1

                    # If YOLO found nothing, use fallback
                    if not detections:
                        detections = make_fallback_box(class_idx, img_w, img_h)
                        fallback_boxes += 1

                else:
                    # ── Deer / Tiger: pretrained YOLO won't help ─────────────
                    # Use whole-image fallback box — MUST be manually corrected
                    detections = make_fallback_box(class_idx, img_w, img_h)
                    fallback_boxes += 1

                # Save YOLO label file
                save_yolo_label(detections, lbl_path, img_w, img_h)

    # Summary
    logger.info(f"\n{'='*50}")
    logger.info(f"✅ Detection data preparation complete")
    logger.info(f"{'='*50}")
    logger.info(f"Total frames extracted  : {total_frames:,}")
    logger.info(f"Auto-labeled (YOLO)     : {auto_labeled:,}  ← elephant only")
    logger.info(f"Fallback boxes          : {fallback_boxes:,} ← deer+tiger (need review)")
    logger.info(f"Missing clip folders    : {missing_clips}")
    logger.info(f"\nImages saved to : {DETECTION_DIR / 'images'}")
    logger.info(f"Labels saved to : {DETECTION_DIR / 'labels'}")

    # Print per-split frame counts
    for split_name in ("train", "val", "test"):
        n_imgs = len(list((DETECTION_DIR / "images" / split_name).glob("*.jpg")))
        logger.info(f"  {split_name:<6}: {n_imgs:,} images")


def create_dataset_yaml():
    """
    Create the dataset.yaml file that YOLOv8 training requires.
    This tells YOLO where the images/labels are and what the classes are.
    """
    yaml_data = {
        "path": str(DETECTION_DIR.absolute()),
        "train": "images/train",
        "val":   "images/val",
        "test":  "images/test",
        "nc":    len(TARGET_SPECIES),
        "names": list(TARGET_SPECIES.keys()),   # ['elephant', 'deer', 'tiger']
    }

    yaml_path = DETECTION_DIR / "dataset.yaml"
    with open(yaml_path, "w") as f:
        yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)

    logger.info(f"\n✅ dataset.yaml saved → {yaml_path}")
    logger.info(f"   Classes: {yaml_data['names']}")

    # Print the file content so you can verify
    with open(yaml_path) as f:
        logger.info(f"\n--- dataset.yaml content ---\n{f.read()}")


def verify_output():
    """
    Quick sanity check after preparation:
    - Counts images and labels per split
    - Checks that every image has a corresponding label
    - Spots images with empty label files (no detection found)
    """
    logger.info("\n=== Output Verification ===")

    issues = 0
    empty_labels = 0

    for split in ("train", "val", "test"):
        img_dir = DETECTION_DIR / "images" / split
        lbl_dir = DETECTION_DIR / "labels" / split

        imgs   = set(p.stem for p in img_dir.glob("*.jpg"))
        labels = set(p.stem for p in lbl_dir.glob("*.txt"))

        missing_labels = imgs - labels
        orphan_labels  = labels - imgs

        # Count empty label files
        for lbl_file in lbl_dir.glob("*.txt"):
            if lbl_file.stat().st_size == 0:
                empty_labels += 1

        logger.info(
            f"  {split:<6}: {len(imgs):>5} images | "
            f"{len(labels):>5} labels | "
            f"missing labels: {len(missing_labels)} | "
            f"orphan labels: {len(orphan_labels)}"
        )

        if missing_labels:
            issues += len(missing_labels)
            logger.warning(f"  ⚠️  {len(missing_labels)} images have no label file")

    if empty_labels:
        logger.warning(f"  ⚠️  {empty_labels} label files are empty (no detection)")

    if issues == 0 and empty_labels == 0:
        logger.info("  ✅ All images have label files, no issues found")

    # Per-species frame count
    logger.info("\nFrames per species (train only):")
    train_img_dir = DETECTION_DIR / "images" / "train"
    for sp in TARGET_SPECIES:
        count = len(list(train_img_dir.glob(f"{sp}_*.jpg")))
        logger.info(f"  {sp:<12}: {count:,} frames")

    # Remind about manual labeling
    logger.info(
        "\n⚠️  NEXT REQUIRED STEP — Manual label review:"
        "\n  1. Deer and tiger frames have whole-image fallback boxes."
        "\n  2. You MUST draw proper bounding boxes before training YOLO."
        "\n  3. Recommended tool: Label Studio (free, local)"
        "\n     Install: pip install label-studio"
        "\n     Start  : label-studio start"
        "\n     Import : data/processed/detection/images/train/"
        "\n     Export : YOLO format → data/processed/detection/labels/train/"
    )


# ─── Entry point ─────────────────────────────────────────────────────────────

if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Prepare detection data for YOLO training"
    )
    parser.add_argument(
        "--sample-rate",
        type=int,
        default=4,
        help="Take 1 frame every N frames (default: 4 = 25%% of frames)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.3,
        help="YOLO confidence threshold for elephant auto-labeling (default: 0.3)",
    )
    args = parser.parse_args()

    logger.info(f"Sample rate : every {args.sample_rate}th frame")
    logger.info(f"YOLO conf   : {args.conf}")

    prepare_detection_data(
        sample_rate=args.sample_rate,
        conf_threshold=args.conf,
    )
    create_dataset_yaml()
    verify_output()

    