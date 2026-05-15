# scripts/11_merge_and_prepare.py
# Run: python scripts/11_merge_and_prepare.py
"""
Merges all Roboflow zips into one clean final detection dataset.

Handles:
  - Extracting zips
  - Remapping class indices to our standard (0=elephant,1=deer,2=tiger)
  - Dropping unknown/irrelevant classes
  - Filtering bad label files
  - Re-splitting into 70/15/15 train/val/test
  - Saving to data/final_detection/

Our class standard:
  0 = elephant
  1 = deer
  2 = tiger
"""

import random
import shutil
import sys
import zipfile
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import yaml
from loguru import logger
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).parent.parent))

RANDOM_SEED   = 42
EXPORTS_DIR   = Path("data/roboflow_exports")
EXTRACT_DIR   = Path("data/roboflow_extracted")
FINAL_DIR     = Path("data/final_detection")
VAL_RATIO     = 0.15
TEST_RATIO    = 0.15

# ─── PER-ZIP REMAP TABLE ──────────────────────────────────────────────────────
# Format: zip_stem → {original_class_idx: our_class_idx}
# If original_class_idx is NOT in the dict → that class is DROPPED
# Our standard: 0=elephant, 1=deer, 2=tiger

REMAP_TABLE: Dict[str, Dict[int, int]] = {

    "animal-monitor-detection.yolov8": {
        # Classes: [' tiger'(0), 'deer'(1), 'elephant'(2)]
        0: 2,   # tiger   → 2
        1: 1,   # deer    → 1
        2: 0,   # elephant→ 0
    },

    "Elephant_1.yolov8": {
        # Classes: ['elephant'(0)]
        0: 0,   # elephant→ 0 ✅
    },

    "Elephant_2.yolov8": {
        # Classes: ['Elephant'(0), 'object'(1)]
        0: 0,   # Elephant → 0
        # 1 = 'object' → DROPPED (not in dict)
    },

    "Elephant_3.yolov8": {
        # Classes: ['elephant'(0)]
        0: 0,   # elephant → 0 ✅
    },

    "deer1.yolov8": {
        # Classes: ['0'(0), 'Deer'(1), 'Roe deer'(2), 'deers'(3),
        #           'doe'(4), 'elk'(5), 'roedeer'(6), 'waterdeer'(7)]
        # Only 'Deer'(1) is useful. All others dropped.
        # Roe deer, doe, elk etc are different species — not our deer
        1: 1,   # Deer → 1
    },

    "Deer_2.yolov8": {
        # Classes: ['Deer'(0), 'y'(1)]
        0: 1,   # Deer → 1
        # 1 = 'y' → DROPPED (annotation artifact)
    },

    "deer_3.yolov8": {
        # Classes: ['0'] — completely unknown label name
        # SKIPPING this entire zip — cannot verify what it contains
    },

    "Tiger1.yolov8": {
        # Classes: ['Tiger'(0)]
        0: 2,   # Tiger → 2
    },

    "Tiger2.yolov8": {
        # Classes: ['tiger'(0)]
        0: 2,   # tiger → 2
    },

    "Tiger3.yolov8": {
        # Classes: ['Tiger'(0)]
        0: 2,   # Tiger → 2
    },
}


# ─── STEP 1: Extract all zips ─────────────────────────────────────────────────

def extract_all_zips() -> List[Path]:
    """Extract every zip in EXPORTS_DIR to EXTRACT_DIR."""
    EXTRACT_DIR.mkdir(parents=True, exist_ok=True)
    extracted = []

    zips = sorted(EXPORTS_DIR.glob("*.zip"))
    logger.info(f"Found {len(zips)} zip files")

    for zip_path in zips:
        out_dir = EXTRACT_DIR / zip_path.stem
        if out_dir.exists():
            logger.info(f"  Already extracted: {zip_path.name}")
        else:
            logger.info(f"  Extracting: {zip_path.name} ...")
            with zipfile.ZipFile(zip_path, "r") as z:
                z.extractall(out_dir)
            logger.info(f"    → {out_dir}")
        extracted.append(out_dir)

    return extracted


# ─── STEP 2: Collect image-label pairs with remapping ─────────────────────────

def remap_label_file(
    src_label: Path,
    remap: Dict[int, int],
) -> Optional[List[str]]:
    """
    Read a YOLO label file, remap class indices, return new lines.

    Returns None if file has no valid detections after remapping.
    Returns list of line strings if valid.

    YOLO label format per line:
      class_idx  cx  cy  w  h
      All floats, coords normalized 0-1
    """
    if not src_label.exists() or src_label.stat().st_size == 0:
        return None

    new_lines = []
    try:
        with open(src_label, "r") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                parts = line.split()
                if len(parts) != 5:
                    continue

                orig_cls = int(parts[0])
                coords   = parts[1:]

                # Check if this class is in our remap table
                if orig_cls not in remap:
                    continue  # Drop this detection

                new_cls = remap[orig_cls]

                # Validate coordinates are in [0, 1]
                try:
                    cx, cy, w, h = [float(c) for c in coords]
                except ValueError:
                    continue

                if not all(0.0 <= v <= 1.0 for v in [cx, cy, w, h]):
                    continue

                # Filter out whole-image fallback boxes
                if w > 0.88 and h > 0.88:
                    continue

                # Filter degenerate boxes
                if w < 0.01 or h < 0.01:
                    continue

                new_lines.append(
                    f"{new_cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"
                )

    except Exception as e:
        logger.debug(f"Error reading {src_label}: {e}")
        return None

    return new_lines if new_lines else None


def collect_pairs_from_extract(
    extract_dir: Path,
    remap: Dict[int, int],
) -> List[Tuple[Path, List[str]]]:
    """
    Finds all image+label pairs inside an extracted zip.
    Works with ANY folder structure:
      - flat: images and labels in same folder
      - split: train/images/ + train/labels/
      - nested: extra zip name folder wrapping everything
    """
    if not remap:
        logger.warning(f"  SKIPPING {extract_dir.name} — empty remap")
        return []

    pairs = []

    # Find ALL image files anywhere inside this extracted folder
    all_images = (
        list(extract_dir.rglob("*.jpg")) +
        list(extract_dir.rglob("*.jpeg")) +
        list(extract_dir.rglob("*.png"))
    )

    logger.info(f"  Found {len(all_images)} images via rglob")

    for img_path in all_images:
        # Strategy 1: label in same folder as image
        lbl_same = img_path.parent / (img_path.stem + ".txt")

        # Strategy 2: label in sibling 'labels' folder
        # e.g. train/images/x.jpg → train/labels/x.txt
        lbl_sibling = None
        if "images" in img_path.parts:
            img_idx = list(img_path.parts).index("images")
            lbl_parts = list(img_path.parts)
            lbl_parts[img_idx] = "labels"
            lbl_sibling = Path(*lbl_parts).with_suffix(".txt")

        # Pick whichever label file exists
        lbl_path = None
        if lbl_same.exists():
            lbl_path = lbl_same
        elif lbl_sibling and lbl_sibling.exists():
            lbl_path = lbl_sibling

        if lbl_path is None:
            continue

        new_lines = remap_label_file(lbl_path, remap)
        if new_lines is not None:
            pairs.append((img_path, new_lines))

    logger.info(f"  Valid pairs after remap+filter: {len(pairs)}")
    return pairs

# ─── STEP 3: Merge + split ────────────────────────────────────────────────────

def merge_and_split(
    all_pairs: List[Tuple[Path, List[str]]],
):
    """
    Deduplicate, shuffle, split 70/15/15, copy to FINAL_DIR.
    """
    # Deduplicate by filename
    seen     = set()
    unique   = []
    for img_path, lines in all_pairs:
        if img_path.name not in seen:
            seen.add(img_path.name)
            unique.append((img_path, lines))

    logger.info(f"\nTotal unique valid pairs: {len(unique):,}")

    # Shuffle
    random.seed(RANDOM_SEED)
    random.shuffle(unique)

    # Split
    n       = len(unique)
    n_val   = int(n * VAL_RATIO)
    n_test  = int(n * TEST_RATIO)
    n_train = n - n_val - n_test

    splits = {
        "train": unique[:n_train],
        "val":   unique[n_train : n_train + n_val],
        "test":  unique[n_train + n_val:],
    }

    logger.info(f"Split: train={n_train}, val={n_val}, test={n_test}")

    # Copy to FINAL_DIR
    for split_name, pairs in splits.items():
        img_out = FINAL_DIR / "images" / split_name
        lbl_out = FINAL_DIR / "labels" / split_name
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)

        logger.info(f"Copying {split_name}: {len(pairs)} images...")

        for img_src, label_lines in tqdm(pairs, desc=f"  {split_name}", leave=False):

            # Handle filename collisions
            img_dst = img_out / img_src.name
            lbl_dst = lbl_out / (img_src.stem + ".txt")

            if img_dst.exists():
                uid = random.randint(10000, 99999)
                img_dst = img_out / f"{img_src.stem}_{uid}{img_src.suffix}"
                lbl_dst = lbl_out / f"{img_src.stem}_{uid}.txt"

            # Copy image
            shutil.copy2(img_src, img_dst)

            # Write remapped label
            with open(lbl_dst, "w") as f:
                f.write("\n".join(label_lines))

    return {k: len(v) for k, v in splits.items()}


# ─── STEP 4: Create dataset.yaml ─────────────────────────────────────────────

def create_yaml():
    yaml_data = {
        "path"  : str(FINAL_DIR.absolute()),
        "train" : "images/train",
        "val"   : "images/val",
        "test"  : "images/test",
        "nc"    : 3,
        "names" : ["elephant", "deer", "tiger"],
    }
    out = FINAL_DIR / "dataset.yaml"
    with open(out, "w") as f:
        yaml.dump(yaml_data, f, default_flow_style=False, sort_keys=False)
    logger.info(f"Saved dataset.yaml → {out}")
    return out


# ─── STEP 5: Final verification ───────────────────────────────────────────────

def verify(split_counts: Dict[str, int]):
    from rich.console import Console
    from rich.table import Table

    console = Console()
    console.print("\n[bold green]✅ Final Detection Dataset Ready[/bold green]\n")

    t = Table("Split", "Images", "Labels", "Match?")
    for split in ("train", "val", "test"):
        img_dir = FINAL_DIR / "images" / split
        lbl_dir = FINAL_DIR / "labels" / split
        n_img   = len(list(img_dir.glob("*.jpg")) + list(img_dir.glob("*.png")))
        n_lbl   = len(list(lbl_dir.glob("*.txt")))
        match   = "✅" if n_img == n_lbl else "❌"
        t.add_row(split, str(n_img), str(n_lbl), match)
    console.print(t)

    # Per-class count in train labels
    console.print("\n[bold]Per-class box count in train split:[/bold]")
    class_counts = {0: 0, 1: 0, 2: 0}
    names        = {0: "elephant", 1: "deer", 2: "tiger"}
    lbl_dir      = FINAL_DIR / "labels" / "train"

    for lbl_file in lbl_dir.glob("*.txt"):
        with open(lbl_file) as f:
            for line in f:
                parts = line.strip().split()
                if parts:
                    cls = int(parts[0])
                    if cls in class_counts:
                        class_counts[cls] += 1

    t2 = Table("Class", "Index", "Bounding Boxes")
    for idx, name in names.items():
        t2.add_row(name, str(idx), str(class_counts[idx]))
    console.print(t2)

    console.print(f"\n[bold]dataset.yaml[/bold]: {FINAL_DIR / 'dataset.yaml'}")
    console.print(f"\nNEXT: python scripts/12_train_detector.py")


# ─── MAIN ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    logger.info("=" * 60)
    logger.info("MERGING ALL ROBOFLOW ZIPS")
    logger.info("=" * 60)

    # Step 1: Extract
    extracted_dirs = extract_all_zips()

    # Step 2: Collect pairs with remapping
    all_pairs = []
    for ext_dir in extracted_dirs:
        zip_stem = ext_dir.name
        remap    = REMAP_TABLE.get(zip_stem, {})

        logger.info(f"\nProcessing: {zip_stem}")
        if not remap:
            logger.warning(f"  SKIPPED — no remap defined (unknown classes)")
            continue

        pairs = collect_pairs_from_extract(ext_dir, remap)
        logger.info(f"  Valid pairs: {len(pairs)}")
        all_pairs.extend(pairs)

    if not all_pairs:
        logger.error("No valid pairs found. Check zip structure.")
        sys.exit(1)

    # Step 3: Merge and split
    split_counts = merge_and_split(all_pairs)

    # Step 4: YAML
    create_yaml()

    # Step 5: Verify
    verify(split_counts)