# scripts/03_build_dataset.py
# Run: python scripts/03_build_dataset.py
"""
Builds the filtered train/val/test splits.
Takes ~3 minutes (reads 4.4M rows from train.csv + val.csv).
Run once. Subsequent runs load from disk unless force=True.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.dataset_builder import DatasetBuilder
from src.config.settings import create_dirs

create_dirs()
builder = DatasetBuilder()
builder.build_all()

# Quick verify
for split in ("train", "val", "test"):
    df = builder.load(split)
    print(f"{split}: {len(df)} clips, columns: {df.columns.tolist()}")
    