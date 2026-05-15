# scripts/05_select_annotation_subset.py
# Run: python scripts/05_select_annotation_subset.py
"""
Selects 200 frames per species from the train split for manual annotation.
Copies them to: data/to_annotate/
Upload THIS folder to Roboflow — not the full 8,000 images.
"""
import sys
import shutil
import random
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.config.settings import DETECTION_DIR, TARGET_SPECIES

ANNOTATE_DIR = Path("data/to_annotate")
ANNOTATE_DIR.mkdir(parents=True, exist_ok=True)

FRAMES_PER_SPECIES = 500
random.seed(42)

summary = {}
for species in TARGET_SPECIES:
    # Get all train frames for this species
    train_dir = DETECTION_DIR / "images" / "train"
    species_frames = sorted(train_dir.glob(f"{species}_*.jpg"))

    if len(species_frames) == 0:
        print(f"❌ No frames found for {species}")
        continue

    # Sample evenly across the clips (not just first 200)
    # This ensures variety across different clips
    if len(species_frames) <= FRAMES_PER_SPECIES:
        selected = species_frames
    else:
        # Pick evenly spaced to get variety across clips
        step = len(species_frames) // FRAMES_PER_SPECIES
        selected = species_frames[::step][:FRAMES_PER_SPECIES]

    # Copy to annotate dir
    sp_out = ANNOTATE_DIR / species
    sp_out.mkdir(exist_ok=True)

    for f in selected:
        shutil.copy2(f, sp_out / f.name)

    summary[species] = len(selected)
    print(f"✅ {species}: {len(selected)} frames copied → {sp_out}")

print(f"\nTotal to annotate: {sum(summary.values())} images")
print(f"Upload folder    : {ANNOTATE_DIR.absolute()}")
print(f"\nAnnotate in Roboflow, then export as YOLO format.")