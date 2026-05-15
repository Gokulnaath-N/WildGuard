# scripts/11c_fix_orphans.py
# Run: python scripts/11c_fix_orphans.py
"""Removes orphan label files that have no matching image."""
from pathlib import Path

FINAL_DIR = Path("data/final_detection")

total_removed = 0
for split in ("train", "val", "test"):
    img_dir = FINAL_DIR / "images" / split
    lbl_dir = FINAL_DIR / "labels" / split

    img_stems = {p.stem for p in img_dir.glob("*.jpg")}
    img_stems |= {p.stem for p in img_dir.glob("*.png")}

    removed = 0
    for lbl_file in lbl_dir.glob("*.txt"):
        if lbl_file.stem not in img_stems:
            lbl_file.unlink()
            removed += 1

    print(f"{split}: removed {removed} orphan labels")
    total_removed += removed

print(f"\nTotal removed: {total_removed}")
print("Re-checking counts:")
for split in ("train", "val", "test"):
    n_img = len(list((FINAL_DIR/"images"/split).glob("*.jpg")))
    n_lbl = len(list((FINAL_DIR/"labels"/split).glob("*.txt")))
    match = "✅" if n_img == n_lbl else "❌"
    print(f"  {split}: {n_img} images, {n_lbl} labels {match}")