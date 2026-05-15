# scripts/11b_debug_structure.py
# Run: python scripts/11b_debug_structure.py
"""Shows exact folder structure inside each extracted zip."""
import sys
from pathlib import Path

EXTRACT_DIR = Path("data/roboflow_extracted")

for extract_dir in sorted(EXTRACT_DIR.iterdir()):
    if not extract_dir.is_dir():
        continue
    print(f"\n{'='*50}")
    print(f"ZIP: {extract_dir.name}")
    print(f"{'='*50}")
    # Print every file and folder up to 3 levels deep
    for item in sorted(extract_dir.rglob("*")):
        depth = len(item.relative_to(extract_dir).parts)
        if depth > 4:
            continue
        indent = "  " * (depth - 1)
        if item.is_dir():
            print(f"{indent}📁 {item.name}/")
        else:
            size = item.stat().st_size
            print(f"{indent}📄 {item.name}  ({size:,} bytes)")