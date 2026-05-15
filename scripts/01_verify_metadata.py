# scripts/01_verify_metadata.py
# Run: python scripts/01_verify_metadata.py
"""
Verifies metadata loads correctly and shows species counts.
Run this BEFORE dataset_builder or any training step.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.table import Table
from src.data.ak_parser import MetadataLoader, ActionRecognitionParser
from src.config.settings import TARGET_SPECIES

console = Console()

# ── Step 1: Load metadata ─────────────────────────────────────────────────────
console.rule("[bold green]Step 1 — Load AR_metadata.xlsx")
meta = MetadataLoader().load()

if not meta.is_loaded:
    console.print("[red]❌ Metadata failed to load. Download AR_metadata.xlsx first.")
    sys.exit(1)

# ── Step 2: Show action label samples ─────────────────────────────────────────
console.rule("[bold green]Step 2 — Action Label Samples")
t = Table("Index", "Action Name")
for idx, name in list(meta.action_label_map.items())[:20]:
    t.add_row(str(idx), name)
console.print(t)

# ── Step 3: Show species breakdown ────────────────────────────────────────────
console.rule("[bold green]Step 3 — Species Distribution in AR Sheet")
from collections import Counter
species_counts = Counter(meta.video_species_map.values())
t2 = Table("Species", "Clip Count", "Target?")
for sp, count in species_counts.most_common(20):
    is_target = "🎯 YES" if sp in TARGET_SPECIES else "no"
    t2.add_row(sp, str(count), is_target)
console.print(t2)

# ── Step 4: Load train split for target species only ─────────────────────────
console.rule("[bold green]Step 4 — Load train.csv and Filter Species")
parser = ActionRecognitionParser(meta)

console.print("Loading train.csv (this reads 3.5M rows, takes ~30 seconds)...")
train_frames = parser.load_split("train")
train_clips  = parser.get_clip_level(train_frames)
target_clips = parser.filter_species(train_clips)

parser.print_stats(target_clips)

# ── Step 5: Verify file existence for 3 sample clips per species ─────────────
console.rule("[bold green]Step 5 — Verify Image Files Exist on Disk")
for sp in TARGET_SPECIES:
    sp_clips = target_clips[target_clips["species"] == sp].head(3)
    console.print(f"\n[bold]{sp}[/bold] sample clips:")
    for _, row in sp_clips.iterrows():
        folder = Path(row["clip_folder"])
        exists = "✅" if folder.exists() else "❌ MISSING"
        console.print(f"  {exists} {row['original_vido_id']} "
                      f"({row['frame_count']} frames, "
                      f"actions: {row['action_names'][:3]})")

console.rule("[bold green]Done — review output before proceeding")