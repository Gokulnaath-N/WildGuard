# src/data/dataset_builder.py
"""
Dataset Builder
================
Builds clean train/val/test splits from the 288 target clips
(82 elephant + 119 deer + 87 tiger) across AK train+val splits.

CONFIRMED from scripts/02_dump_action_labels.py output:
  - Total target clips: 288 (train=244, val=44)
  - We POOL both AK splits then re-split ourselves into 70/15/15
  - Because 44 val clips is too few to use as-is for val+test

CONFIRMED BEHAVIOR_LABEL_MAP (real indices from actual data):
  Built from the second table in 02_dump_action_labels.py output.
  Only includes actions that actually appear in elephant/deer/tiger.

OUTPUT FILES:
  data/annotations/filtered_train.csv   — clip-level, 70% of 288
  data/annotations/filtered_val.csv     — clip-level, 15% of 288
  data/annotations/filtered_test.csv    — clip-level, 15% of 288
  data/annotations/action_labels.json   — behavior label definitions
  data/splits/train_ids.txt             — clip ID lists
  data/splits/val_ids.txt
  data/splits/test_ids.txt
"""

import json
import random
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import pandas as pd
from loguru import logger

from src.config.settings import (
    ANNOTATIONS_DIR,
    RANDOM_SEED,
    SPLITS_DIR,
    TARGET_SPECIES,
)
from src.data.ak_parser import ActionRecognitionParser, MetadataLoader


# ─────────────────────────────────────────────────────────────────────────────
# BEHAVIOR LABEL MAP  — built from actual data (02_dump_action_labels.py)
# ─────────────────────────────────────────────────────────────────────────────
# Format: {ak_label_index: "our_behavior_name"}
# Only indices that actually appear in elephant/deer/tiger clips are included.
# Grouped by monitoring priority:

BEHAVIOR_LABEL_MAP: Dict[int, str] = {

    # ── Movement (most common, foundation for tracking) ──────────────────────
    133: "walking",          # 87 clips: elephant(51) deer(14) tiger(22)
    100: "running",          # 15 clips: elephant(12) tiger(3)
    78:  "moving",           # 11 clips: tiger(11) — generic motion
    116: "standing",         # 17 clips: deer(16) tiger(1)
    68:  "keeping_still",    # 56 clips: elephant(3) deer(37) tiger(16) ← INACTIVITY ALERT

    # ── Feeding ──────────────────────────────────────────────────────────────
    40:  "eating",           # 46 clips: elephant(4) deer(32) tiger(10)
    38:  "drinking",         # 1 clip:   elephant(1) — rare but important
    73:  "licking",          # 17 clips: deer(17) — grooming/feeding behavior

    # ── Alert / Awareness ────────────────────────────────────────────────────
    2:   "attending",        # 38 clips: elephant(5) deer(29) tiger(4) — alert state
    102: "sensing",          # 25 clips: elephant(1) deer(11) tiger(13) — sniffing/looking
    117: "standing_alert",   # maps to standing in alert posture

    # ── Aggression / Danger  ← CRITICAL ALERT TRIGGERS ──────────────────────
    47:  "fighting",         # 12 clips: tiger(12) ← CRITICAL
    1:   "attacking",        # 10 clips: elephant(2) tiger(8) ← CRITICAL
    14:  "chasing",          # 6 clips:  elephant(5) tiger(1) ← HIGH
    51:  "fleeing",          # 6 clips:  elephant(5) tiger(1) ← HIGH (prey response)
    7:   "being_eaten",      # 13 clips: tiger(13) ← CRITICAL (predation event)
    27:  "disturbing",       # 3 clips:  tiger(3)

    # ── Social / Grooming ────────────────────────────────────────────────────
    58:  "grooming",         # 7 clips: deer(5) tiger(2)
    87:  "playing",          # 1 clip:  deer(1)

    # ── Species-specific behaviors ───────────────────────────────────────────
    50:  "flapping_ears",    # 4 clips: elephant(4) only — stress/communication signal
    104: "shaking_head",     # 29 clips: deer(29) — common deer behavior
    123: "swimming",         # 7 clips: tiger(7) — tigers swim frequently
    45:  "exploring",        # 16 clips: elephant(2) deer(14)
    67:  "jumping",          # 3 clips: deer(3)
}

# Our final behavior class list — ORDER MATTERS (index = class index for model)
OUR_BEHAVIORS: List[str] = [
    "walking",           # 0  — most common, baseline movement
    "running",           # 1  — fast movement, potential panic
    "moving",            # 2  — generic motion (tiger)
    "standing",          # 3  — stationary upright
    "keeping_still",     # 4  — prolonged stillness → inactivity alert
    "eating",            # 5  — normal feeding
    "drinking",          # 6  — normal feeding
    "licking",           # 7  — grooming/feeding
    "attending",         # 8  — alert/aware state
    "sensing",           # 9  — sniffing/scanning
    "standing_alert",    # 10 — heightened awareness
    "fighting",          # 11 — CRITICAL aggression
    "attacking",         # 12 — CRITICAL aggression
    "chasing",           # 13 — HIGH aggression
    "fleeing",           # 14 — HIGH danger response
    "being_eaten",       # 15 — CRITICAL predation
    "disturbing",        # 16 — inter-animal conflict
    "grooming",          # 17 — self-care
    "playing",           # 18 — social play
    "flapping_ears",     # 19 — elephant-specific signal
    "shaking_head",      # 20 — deer-specific
    "swimming",          # 21 — tiger-specific
    "exploring",         # 22 — investigative behavior
    "jumping",           # 23 — deer-specific
    "other_activity",    # 24 — catch-all for unmapped labels
]

BEHAVIOR_TO_IDX: Dict[str, int] = {b: i for i, b in enumerate(OUR_BEHAVIORS)}
NUM_BEHAVIORS = len(OUR_BEHAVIORS)

# Alert severity per behavior (used by alert engine)
BEHAVIOR_SEVERITY: Dict[str, str] = {
    "fighting":      "CRITICAL",
    "attacking":     "CRITICAL",
    "being_eaten":   "CRITICAL",
    "chasing":       "HIGH",
    "fleeing":       "HIGH",
    "keeping_still": "HIGH",      # triggers inactivity alert when prolonged
    "disturbing":    "MEDIUM",
    "running":       "MEDIUM",    # sudden running may indicate panic
    "flapping_ears": "MEDIUM",    # elephant stress signal
    "other_activity":"LOW",
}


# ─────────────────────────────────────────────────────────────────────────────
# DATASET BUILDER
# ─────────────────────────────────────────────────────────────────────────────

class DatasetBuilder:
    """
    Builds filtered, split, ready-to-train datasets.

    Workflow:
        builder = DatasetBuilder()
        builder.build_all()        # run once — takes ~3 minutes
        train = builder.load("train")
        val   = builder.load("val")
        test  = builder.load("test")

    What build_all() does:
        1. Loads metadata (AR_metadata.xlsx)
        2. Loads train.csv + val.csv (3.5M + 0.9M rows)
        3. Collapses to clip level
        4. Filters to elephant/deer/tiger (288 clips)
        5. Pools both AK splits together
        6. Re-splits: 70% train / 15% val / 15% test (stratified by species)
        7. Maps AK action labels → our 25 behavior classes
        8. Saves filtered CSVs + metadata JSON to data/annotations/
    """

    def __init__(self):
        self.meta   = MetadataLoader().load()
        self.parser = ActionRecognitionParser(self.meta)
        self._splits: Dict[str, pd.DataFrame] = {}

    # ── Public API ────────────────────────────────────────────────────────────

    def build_all(self, force: bool = False):
        """
        Full pipeline. Runs in ~3 minutes on first call.
        Set force=True to rebuild even if files already exist.
        """
        out_train = ANNOTATIONS_DIR / "filtered_train.csv"
        if out_train.exists() and not force:
            logger.info(
                "Filtered splits already exist. Loading from disk.\n"
                "Use build_all(force=True) to rebuild."
            )
            self._load_from_disk()
            return

        logger.info("=" * 60)
        logger.info("Building filtered dataset — elephant / deer / tiger")
        logger.info("=" * 60)

        # Step 1: Load both AK splits and pool target clips
        all_clips = self._load_and_pool()
        logger.info(f"\nPooled target clips: {len(all_clips)}")
        for sp, grp in all_clips.groupby("species"):
            logger.info(f"  {sp:<12}: {len(grp)} clips")

        # Step 2: Map AK labels → our behavior classes
        all_clips = self._add_behavior_labels(all_clips)

        # Step 3: Stratified train/val/test split
        train_df, val_df, test_df = self._stratified_split(
            all_clips, ratios=(0.70, 0.15, 0.15)
        )

        # Step 4: Save
        self._save_split(train_df, "train")
        self._save_split(val_df,   "val")
        self._save_split(test_df,  "test")
        self._save_behavior_metadata()

        self._splits = {"train": train_df, "val": val_df, "test": test_df}

        # Step 5: Print final summary
        self._print_summary()
        logger.info("✅ Dataset build complete.")

    def load(self, split: str) -> pd.DataFrame:
        """Load a previously built split from disk."""
        if split in self._splits:
            return self._splits[split]

        path = ANNOTATIONS_DIR / f"filtered_{split}.csv"
        if not path.exists():
            raise FileNotFoundError(
                f"Split not found: {path}\n"
                f"Run DatasetBuilder().build_all() first."
            )
        df = pd.read_csv(path)
        # Restore list columns from string representation
        df["all_labels"]        = df["all_labels"].apply(self._safe_eval_list)
        df["action_names"]      = df["action_names"].apply(self._safe_eval_list)
        df["our_behaviors"]     = df["our_behaviors"].apply(self._safe_eval_list)
        df["our_behavior_idxs"] = df["our_behavior_idxs"].apply(self._safe_eval_list)
        df["multihot"]          = df["multihot"].apply(self._safe_eval_list)
        return df

    # ── Internal steps ────────────────────────────────────────────────────────

    def _load_and_pool(self) -> pd.DataFrame:
        """
        Load both AK splits, collapse to clip level, filter species, combine.
        Returns one DataFrame of all 288 target clips.
        """
        parts = []
        for ak_split in ("train", "val"):
            logger.info(f"\nLoading AK {ak_split} split...")
            frames = self.parser.load_split(ak_split)
            clips  = self.parser.get_clip_level(frames)
            target = self.parser.filter_species(clips)
            target = target.copy()
            target["ak_split"] = ak_split    # remember which AK split it came from
            parts.append(target)

        combined = pd.concat(parts, ignore_index=True)

        # Drop any duplicate clip IDs (shouldn't happen but safety check)
        before = len(combined)
        combined = combined.drop_duplicates(subset="original_vido_id")
        if len(combined) < before:
            logger.warning(f"Dropped {before - len(combined)} duplicate clips.")

        return combined

    def _add_behavior_labels(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Map each clip's AK action label indices → our behavior class names.
        Adds columns:
          our_behaviors     : list of matched behavior names
          our_behavior_idxs : list of matched behavior indices
          multihot          : binary vector length NUM_BEHAVIORS
        """
        logger.info("Mapping action labels → behavior classes...")

        our_behaviors_col     = []
        our_behavior_idxs_col = []
        multihot_col          = []

        for _, row in df.iterrows():
            ak_labels = row["all_labels"]   # list of ints e.g. [133, 68]

            # Map each AK label to our behavior name
            matched = set()
            for ak_idx in ak_labels:
                behavior = BEHAVIOR_LABEL_MAP.get(ak_idx)
                if behavior:
                    matched.add(behavior)

            # If nothing matched, use catch-all
            if not matched:
                matched = {"other_activity"}

            names   = sorted(matched)
            indices = [BEHAVIOR_TO_IDX[n] for n in names]

            # Multi-hot vector: 1.0 where behavior is present
            multihot = [0.0] * NUM_BEHAVIORS
            for i in indices:
                multihot[i] = 1.0

            our_behaviors_col.append(names)
            our_behavior_idxs_col.append(indices)
            multihot_col.append(multihot)

        df = df.copy()
        df["our_behaviors"]     = our_behaviors_col
        df["our_behavior_idxs"] = our_behavior_idxs_col
        df["multihot"]          = multihot_col

        # Add species class index (0=elephant, 1=deer, 2=tiger) for YOLO
        df["species_idx"] = df["species"].map(TARGET_SPECIES)

        return df

    def _stratified_split(
        self,
        df: pd.DataFrame,
        ratios: Tuple[float, float, float] = (0.70, 0.15, 0.15),
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split clips into train/val/test with stratification by species.
        This ensures each split has proportional elephant/deer/tiger counts.

        With 288 clips and 70/15/15:
          train ~202 clips
          val    ~43 clips
          test   ~43 clips
        """
        assert abs(sum(ratios) - 1.0) < 1e-6, "Ratios must sum to 1.0"

        random.seed(RANDOM_SEED)
        train_parts, val_parts, test_parts = [], [], []

        for species in TARGET_SPECIES:
            sp_clips = df[df["species"] == species].copy()
            sp_clips = sp_clips.sample(frac=1, random_state=RANDOM_SEED)  # shuffle

            n       = len(sp_clips)
            n_train = int(n * ratios[0])
            n_val   = int(n * ratios[1])
            # test gets the remainder (avoids rounding losses)

            train_parts.append(sp_clips.iloc[:n_train])
            val_parts.append(  sp_clips.iloc[n_train : n_train + n_val])
            test_parts.append( sp_clips.iloc[n_train + n_val:])

            logger.info(
                f"  {species:<12}: {n} clips → "
                f"train={n_train}, val={n_val}, test={n - n_train - n_val}"
            )

        train_df = pd.concat(train_parts, ignore_index=True).sample(
            frac=1, random_state=RANDOM_SEED
        )
        val_df = pd.concat(val_parts, ignore_index=True).sample(
            frac=1, random_state=RANDOM_SEED
        )
        test_df = pd.concat(test_parts, ignore_index=True).sample(
            frac=1, random_state=RANDOM_SEED
        )

        return train_df, val_df, test_df

    def _save_split(self, df: pd.DataFrame, split: str):
        """Save clip-level split to CSV."""
        ANNOTATIONS_DIR.mkdir(parents=True, exist_ok=True)
        SPLITS_DIR.mkdir(parents=True, exist_ok=True)

        # Convert list columns to strings for CSV storage
        save_df = df.copy()
        for col in ["all_labels", "action_names", "our_behaviors",
                    "our_behavior_idxs", "multihot"]:
            if col in save_df.columns:
                save_df[col] = save_df[col].apply(str)

        csv_path = ANNOTATIONS_DIR / f"filtered_{split}.csv"
        save_df.to_csv(csv_path, index=False)
        logger.info(f"  Saved {split}: {len(df)} clips → {csv_path}")

        # Save clip ID list
        ids_path = SPLITS_DIR / f"{split}_ids.txt"
        with open(ids_path, "w") as f:
            f.write("\n".join(df["original_vido_id"].tolist()))

    def _save_behavior_metadata(self):
        """Save behavior label definitions to JSON for reference by other modules."""
        meta = {
            "behaviors":         OUR_BEHAVIORS,
            "behavior_to_idx":   BEHAVIOR_TO_IDX,
            "num_behaviors":     NUM_BEHAVIORS,
            "ak_label_map":      {str(k): v for k, v in BEHAVIOR_LABEL_MAP.items()},
            "behavior_severity": BEHAVIOR_SEVERITY,
            "species":           list(TARGET_SPECIES.keys()),
            "species_to_idx":    TARGET_SPECIES,
        }
        out = ANNOTATIONS_DIR / "action_labels.json"
        with open(out, "w") as f:
            json.dump(meta, f, indent=2)
        logger.info(f"  Saved behavior metadata → {out}")

    def _print_summary(self):
        """Print a clear summary of all three splits."""
        from rich.console import Console
        from rich.table import Table

        console = Console()
        console.print("\n[bold green]✅ Final Dataset Summary[/bold green]\n")

        t = Table("Split", "Total Clips", "Elephant", "Deer", "Tiger", "Frames")
        for split_name, split_df in [
            ("train", self._splits["train"]),
            ("val",   self._splits["val"]),
            ("test",  self._splits["test"]),
        ]:
            counts = split_df["species"].value_counts()
            total_frames = split_df["frame_count"].sum()
            t.add_row(
                split_name,
                str(len(split_df)),
                str(counts.get("elephant", 0)),
                str(counts.get("deer", 0)),
                str(counts.get("tiger", 0)),
                f"{total_frames:,}",
            )
        console.print(t)

        console.print("\n[bold]Behavior class distribution (train split):[/bold]")
        from collections import Counter
        train_df = self._splits["train"]
        all_behaviors = [b for behaviors in train_df["our_behaviors"] for b in behaviors]
        behavior_counts = Counter(all_behaviors).most_common(15)
        t2 = Table("Behavior", "Clips", "Severity")
        for behavior, count in behavior_counts:
            severity = BEHAVIOR_SEVERITY.get(behavior, "LOW")
            t2.add_row(behavior, str(count), severity)
        console.print(t2)

    def _load_from_disk(self):
        """Load all three splits from previously saved CSVs."""
        for split in ("train", "val", "test"):
            self._splits[split] = self.load(split)
        logger.info(
            f"Loaded from disk: "
            f"train={len(self._splits['train'])}, "
            f"val={len(self._splits['val'])}, "
            f"test={len(self._splits['test'])} clips"
        )

    @staticmethod
    def _safe_eval_list(val) -> list:
        """Safely parse a stringified list back to Python list."""
        if isinstance(val, list):
            return val
        try:
            import ast
            result = ast.literal_eval(str(val))
            return result if isinstance(result, list) else []
        except Exception:
            return []