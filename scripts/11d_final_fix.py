# scripts/11d_final_fix.py
# Run: python scripts/11d_final_fix.py
"""Final cleanup — handles all image extensions and reverse orphans."""
from pathlib import Path

FINAL_DIR = Path("data/final_detection")

for split in ("train", "val", "test"):
    img_dir = FINAL_DIR / "images" / split
    lbl_dir = FINAL_DIR / "labels" / split

    # Collect ALL image stems regardless of extension
    img_stems = {
        p.stem for p in img_dir.iterdir()
        if p.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp")
    }

    # Remove labels with no matching image
    removed_lbl = 0
    for lbl in lbl_dir.glob("*.txt"):
        if lbl.stem not in img_stems:
            lbl.unlink()
            removed_lbl += 1

    # Collect label stems after cleanup
    lbl_stems = {p.stem for p in lbl_dir.glob("*.txt")}

    # Remove images with no matching label
    removed_img = 0
    for img in img_dir.iterdir():
        if img.suffix.lower() in (".jpg", ".jpeg", ".png", ".bmp", ".webp"):
            if img.stem not in lbl_stems:
                img.unlink()
                removed_img += 1

    # Final count
    n_img = len([p for p in img_dir.iterdir()
                 if p.suffix.lower() in (".jpg",".jpeg",".png")])
    n_lbl = len(list(lbl_dir.glob("*.txt")))
    match = "✅" if n_img == n_lbl else "❌"
    print(f"{split}: -{removed_lbl} orphan labels, -{removed_img} orphan images → {n_img} images, {n_lbl} labels {match}")