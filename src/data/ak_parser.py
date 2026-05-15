# src/data/ak_parser.py  ── FINAL FIXED VERSION
"""
Animal Kingdom Annotation Parser
=================================
Confirmed format from file inspection:

train.csv / val.csv:
  Separator : space ' '
  Level     : one row per FRAME (3.5M rows)
  Columns   : original_vido_id | video_id | frame_id | path | labels | type
  labels    : comma-separated ints  e.g. "2,40"
  path      : "CLIPID/CLIPID_t000001.jpg"

AR_metadata.xlsx:
  Sheet 'AR'     (30100, 7) : S/N | video_id | type | labels |
                               list_animal_action | list_animal |
                               list_animal_parent_class
  Sheet 'Action' (140,  4) : Label (float) | Category | Action | Description
  Sheet 'Animal' (958,  6) : Animal | Parent Class | Class | Sub-Class | ...
  Sheet 'CARe'             : few-shot split — NOT used here
  Sheet 'video_url'        : YouTube URLs — NOT used here

Species counts (confirmed):
  elephant : 82 clips total
  deer     : 119 clips total
  tiger    : 87 clips total
  Total    : 288 clips across train + val
"""

import ast
from pathlib import Path
from typing import Dict, List, Optional, Set

import pandas as pd
from loguru import logger

from src.config.settings import (
    AK_AR_ANNOTATION_DIR,
    AK_AR_IMAGE_DIR,
    AK_AR_METADATA,
    AK_AR_VIDEO_DIR,
    TARGET_SPECIES,
)


# ─────────────────────────────────────────────────────────────────────────────
# METADATA LOADER
# ─────────────────────────────────────────────────────────────────────────────

class MetadataLoader:
    """
    Loads exactly two things from AR_metadata.xlsx:

    1. action_label_map  {int → str}
       Source: Sheet 'Action', column 'Label' (float) → column 'Action' (str)
       Example: {1: 'Attacking', 2: 'Attending', 14: 'Chasing', ...}

    2. video_species_map {str → str}
       Source: Sheet 'AR', columns 'video_id' + 'list_animal'
       list_animal is a string like "['Asian Elephant', 'Asian Elephant']"
       We parse it, check for 'elephant'/'deer'/'tiger', store the keyword.
       Non-target clips → 'unknown'
       Example: {'AAACXZTV': 'unknown', 'SOMEELEP': 'elephant', ...}

    IMPORTANT: Only reads sheets 'Action' and 'AR'. CARe/Animal/video_url
    are intentionally ignored to avoid polluting the species map.
    """

    SPECIES_KEYWORDS = ["elephant", "deer", "tiger"]

    def __init__(self):
        self.action_label_map:  Dict[int, str] = {}
        self.video_species_map: Dict[str, str] = {}
        self._loaded = False

    def load(self) -> "MetadataLoader":
        if not AK_AR_METADATA.exists():
            logger.error(
                f"\nAR_metadata.xlsx NOT FOUND at:\n  {AK_AR_METADATA}\n"
                f"Download from: https://forms.gle/NipvmReDKaD5zUEw6"
            )
            return self

        logger.info(f"Loading {AK_AR_METADATA.name} ...")
        self._load_action_labels()
        self._load_video_species()
        self._loaded = True

        logger.info("✅ Metadata loaded:")
        logger.info(f"   Action labels  : {len(self.action_label_map)}")
        logger.info(f"   Total clips    : {len(self.video_species_map)}")
        for sp in TARGET_SPECIES:
            n = sum(1 for v in self.video_species_map.values() if v == sp)
            logger.info(f"   {sp:<12} : {n} clips")
        unknown = sum(1 for v in self.video_species_map.values() if v == "unknown")
        logger.info(f"   {'other/unknown':<12} : {unknown} clips")

        return self

    # ── Sheet 'Action' ────────────────────────────────────────────────────────

    def _load_action_labels(self):
        """
        Sheet 'Action' has these exact columns:
          Label (float like 63.0) | Category | Action | Description

        Builds: {63: 'Holding hands', 1: 'Attacking', ...}
        """
        try:
            df = pd.read_excel(AK_AR_METADATA, sheet_name="Action")
            # Columns confirmed: Label, Category, Action, Description
            for _, row in df.iterrows():
                try:
                    idx  = int(float(row["Label"]))      # 63.0 → 63
                    name = str(row["Action"]).strip()
                    self.action_label_map[idx] = name
                except (ValueError, TypeError):
                    continue
            logger.info(f"  Action labels : {len(self.action_label_map)} loaded")
            # Show first 5 as sanity check
            sample = [(k, v) for k, v in sorted(self.action_label_map.items())[:5]]
            logger.info(f"  Sample        : {sample}")
        except Exception as e:
            logger.error(f"Failed to load Action sheet: {e}")
            raise

    # ── Sheet 'AR' ────────────────────────────────────────────────────────────

    def _load_video_species(self):
        """
        Sheet 'AR' confirmed columns:
          S/N | video_id | type | labels | list_animal_action |
          list_animal | list_animal_parent_class

        'list_animal' looks like: "['Asian Elephant', 'Asian Elephant']"
        We parse this string, check each animal name for our 3 keywords.
        """
        try:
            df = pd.read_excel(AK_AR_METADATA, sheet_name="AR")
            logger.info(f"  AR sheet      : {len(df)} clips")

            for _, row in df.iterrows():
                vid = str(row["video_id"]).strip()

                # Parse list_animal string → Python list of strings
                raw = str(row.get("list_animal", "[]"))
                animal_names = self._parse_list_str(raw)

                # Match against our 3 target keywords
                species = self._match_species(animal_names)
                self.video_species_map[vid] = species

            # Confirm counts
            for sp in TARGET_SPECIES:
                n = sum(1 for v in self.video_species_map.values() if v == sp)
                logger.info(f"  {sp:<12} : {n} clips in AR sheet")

        except Exception as e:
            logger.error(f"Failed to load AR sheet: {e}")
            raise

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _parse_list_str(self, s: str) -> List[str]:
        """
        "['Asian Elephant', 'Common Crane']" → ['Asian Elephant', 'Common Crane']
        Handles malformed strings gracefully.
        """
        s = s.strip()
        if not s or s in ("nan", "NaN", "[]", ""):
            return []
        try:
            result = ast.literal_eval(s)
            if isinstance(result, list):
                return [str(x).strip() for x in result]
            return [str(result).strip()]
        except Exception:
            # Fallback: strip brackets/quotes and split
            cleaned = s.strip("[]").replace("'", "").replace('"', "")
            return [x.strip() for x in cleaned.split(",") if x.strip()]

    def _match_species(self, animal_names: List[str]) -> str:
        """
        Check if any animal name contains a target keyword.
        'Asian Elephant' → 'elephant'
        'Bengal Tiger'   → 'tiger'
        'Red Deer'       → 'deer'
        No match         → 'unknown'
        """
        for name in animal_names:
            name_lower = name.lower()
            for keyword in self.SPECIES_KEYWORDS:
                if keyword in name_lower:
                    return keyword
        return "unknown"

    # ── Public accessors ──────────────────────────────────────────────────────

    def get_action_name(self, idx: int) -> str:
        return self.action_label_map.get(idx, f"action_{idx}")

    def get_species(self, video_id: str) -> str:
        return self.video_species_map.get(video_id, "unknown")

    def get_target_video_ids(self, species: Optional[str] = None) -> Set[str]:
        """Return clip IDs for target species (all 3 if species=None)."""
        if species:
            return {v for v, sp in self.video_species_map.items() if sp == species}
        return {v for v, sp in self.video_species_map.items() if sp in TARGET_SPECIES}

    @property
    def is_loaded(self) -> bool:
        return self._loaded


# ─────────────────────────────────────────────────────────────────────────────
# FRAME-LEVEL CSV PARSER
# ─────────────────────────────────────────────────────────────────────────────

class ActionRecognitionParser:
    """
    Parses train.csv and val.csv (space-separated, frame-level).

    Confirmed columns: original_vido_id | video_id | frame_id | path | labels | type
    Confirmed rows   : 3,500,840 (train) — one row per frame
    Confirmed clips  : 24,004 unique clips in train

    Typical usage:
        meta   = MetadataLoader().load()
        parser = ActionRecognitionParser(meta)

        # Load frames (slow — 3.5M rows)
        frames = parser.load_split("train")

        # Collapse to clip level (~30K rows)
        clips  = parser.get_clip_level(frames)

        # Keep only elephant / deer / tiger (288 clips total)
        target = parser.filter_species(clips)
    """

    def __init__(self, metadata: Optional[MetadataLoader] = None):
        if metadata is None:
            metadata = MetadataLoader().load()
        self.metadata = metadata

    def load_split(self, split: str) -> pd.DataFrame:
        """
        Load one split at frame level.
        split must be 'train' or 'val' — 'test' does not exist in AK,
        we generate it from val inside DatasetBuilder.
        """
        assert split in ("train", "val"), \
            f"'{split}' is invalid. Use 'train' or 'val'."

        csv_path = AK_AR_ANNOTATION_DIR / f"{split}.csv"
        if not csv_path.exists():
            raise FileNotFoundError(f"Not found: {csv_path}")

        logger.info(f"Loading {split}.csv ...")
        df = pd.read_csv(
            csv_path,
            sep=" ",
            engine="python",
            dtype={
                "original_vido_id": str,
                "video_id": int,
                "frame_id": int,
                "path": str,
                "labels": str,
                "type": str,
            },
        )
        logger.info(f"  Rows: {len(df):,}  |  Unique clips: {df['original_vido_id'].nunique():,}")

        # Parse "2,40" → [2, 40]
        df["labels"] = df["labels"].apply(self._parse_labels)

        # Absolute path: image_dir / "CLIPID" / "CLIPID_t000001.jpg"
        df["abs_image_path"] = df["path"].apply(
            lambda p: str(AK_AR_IMAGE_DIR / p)
        )

        # Add species from metadata
        if self.metadata.is_loaded:
            df["species"] = df["original_vido_id"].map(
                self.metadata.video_species_map
            ).fillna("unknown")
        else:
            df["species"] = "unknown"
            logger.warning("Metadata not loaded — all species marked 'unknown'.")

        return df

    def get_clip_level(self, frame_df: pd.DataFrame) -> pd.DataFrame:
        """
        Collapse frame-level rows (3.5M) → clip-level rows (~30K).

        Output columns:
          original_vido_id  : clip ID
          video_id          : integer ID
          frame_count       : frames in this clip
          all_labels        : sorted list of all unique action label ints
          action_names      : human-readable action names
          species           : elephant / deer / tiger / unknown
          clip_folder       : abs path to folder of frame images
          video_path        : abs path to .mp4 file
          first_frame_path  : abs path to first frame image
        """
        logger.info(f"Collapsing {len(frame_df):,} rows → clip level ...")

        agg = frame_df.groupby("original_vido_id").agg(
            video_id     = ("video_id",  "first"),
            frame_count  = ("frame_id",  "count"),
            species      = ("species",   "first"),
            type         = ("type",      "first"),
            _label_lists = ("labels",    list),
        ).reset_index()

        # Union of all per-frame action labels
        agg["all_labels"] = agg["_label_lists"].apply(
            lambda ll: sorted({lbl for sub in ll for lbl in sub})
        )
        agg = agg.drop(columns=["_label_lists"])

        # Human-readable names
        agg["action_names"] = agg["all_labels"].apply(
            lambda idxs: [self.metadata.get_action_name(i) for i in idxs]
        )

        # Paths
        agg["clip_folder"] = agg["original_vido_id"].apply(
            lambda cid: str(AK_AR_IMAGE_DIR / cid)
        )
        agg["video_path"] = agg["original_vido_id"].apply(
            lambda cid: str(AK_AR_VIDEO_DIR / f"{cid}.mp4")
        )
        agg["first_frame_path"] = agg["original_vido_id"].apply(
            lambda cid: str(AK_AR_IMAGE_DIR / cid / f"{cid}_t000001.jpg")
        )

        logger.info(f"  Clip-level rows: {len(agg):,}")
        return agg

    def filter_species(
        self,
        clip_df: pd.DataFrame,
        species: Optional[str] = None,
    ) -> pd.DataFrame:
        """
        Filter to target species only.
        species=None keeps all 3 (elephant + deer + tiger).
        """
        if species is not None:
            assert species in TARGET_SPECIES, f"Unknown species: {species}"
            mask = clip_df["species"] == species
        else:
            mask = clip_df["species"].isin(TARGET_SPECIES.keys())

        result = clip_df[mask].copy()
        logger.info(f"Filtered to {species or 'all targets'}: {len(result):,} clips")
        return result

    def _parse_labels(self, label_str) -> List[int]:
        """'2,40' → [2, 40]   |   NaN/empty → []"""
        if pd.isna(label_str) or str(label_str).strip() == "":
            return []
        try:
            return [
                int(x.strip())
                for x in str(label_str).split(",")
                if x.strip().lstrip("-").isdigit()
            ]
        except Exception:
            return []

    def print_stats(self, clip_df: pd.DataFrame):
        """Print a readable per-species summary table."""
        from rich.console import Console
        from rich.table import Table

        console = Console()
        console.print(f"\n[bold]Clip-level stats[/bold]: {len(clip_df):,} total clips\n")

        t = Table("Species", "Clips", "Avg Frames", "Total Frames", "Target?")
        for sp, grp in sorted(clip_df.groupby("species")):
            is_target = "🎯" if sp in TARGET_SPECIES else ""
            t.add_row(
                sp,
                str(len(grp)),
                f"{grp['frame_count'].mean():.0f}",
                f"{grp['frame_count'].sum():,}",
                is_target,
            )
        console.print(t)

        # Show action labels for target species
        console.print("\n[bold]Top actions per target species:[/bold]")
        from collections import Counter
        target_df = clip_df[clip_df["species"].isin(TARGET_SPECIES)]
        for sp in TARGET_SPECIES:
            sp_df = target_df[target_df["species"] == sp]
            if sp_df.empty:
                continue
            all_actions = [a for names in sp_df["action_names"] for a in names]
            top = Counter(all_actions).most_common(8)
            console.print(f"\n  [bold]{sp}[/bold] ({len(sp_df)} clips):")
            for action, count in top:
                console.print(f"    {action:<30} {count} clips")