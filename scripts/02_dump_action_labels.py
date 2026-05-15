# scripts/02_dump_action_labels.py
# Run: python scripts/02_dump_action_labels.py
"""
Dumps the complete action label index → name table.
We use this to build BEHAVIOR_LABEL_MAP in dataset_builder.py.
"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from rich.console import Console
from rich.table import Table
from src.data.ak_parser import MetadataLoader

console = Console()
meta = MetadataLoader().load()

# ── Full action label table ───────────────────────────────────────────────────
console.rule("[bold green]Complete Action Label Index → Name Map")
t = Table("Index", "Action Name", "Monitoring Relevant?")
MONITORING_KEYWORDS = [
    "walk", "run", "eat", "drink", "fight", "chase", "flee",
    "still", "stand", "sit", "lie", "swim", "jump", "fall",
    "groom", "play", "sleep", "attack", "mov", "lick", "sens"
]
for idx, name in sorted(meta.action_label_map.items()):
    name_lower = name.lower()
    relevant = any(kw in name_lower for kw in MONITORING_KEYWORDS)
    flag = "✅ YES" if relevant else ""
    t.add_row(str(idx), name, flag)
console.print(t)

# ── Cross-reference with what we actually see in our 3 species ───────────────
console.rule("[bold green]Actions That Appear in Elephant/Deer/Tiger Clips")

import pandas as pd
from src.data.ak_parser import ActionRecognitionParser
from src.config.settings import AK_AR_ANNOTATION_DIR

# Load both splits quickly (clip level only)
parser = ActionRecognitionParser(meta)
all_clips = []
for split in ("train", "val"):
    frames = parser.load_split(split)
    clips  = parser.get_clip_level(frames)
    target = parser.filter_species(clips)
    all_clips.append(target)

combined = pd.concat(all_clips, ignore_index=True)

from collections import Counter
# Get every action label index that appears in our target clips
all_label_indices = Counter()
for labels in combined["all_labels"]:
    for idx in labels:
        all_label_indices[idx] += 1

t2 = Table("Index", "Action Name", "Clips Count", "Species")
for idx, count in all_label_indices.most_common():
    name = meta.get_action_name(idx)
    # Which species have this action?
    species_with = []
    for sp in ["elephant", "deer", "tiger"]:
        sp_df = combined[combined["species"] == sp]
        sp_count = sum(1 for lbls in sp_df["all_labels"] if idx in lbls)
        if sp_count > 0:
            species_with.append(f"{sp}({sp_count})")
    t2.add_row(str(idx), name, str(count), " | ".join(species_with))
console.print(t2)

console.rule("[bold green]Done — use these indices to fill BEHAVIOR_LABEL_MAP")