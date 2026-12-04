# src/tracking/tracker.py
"""
ByteTrack Wrapper — Animal Tracking
=====================================
Takes YOLO detections per frame and assigns stable animal IDs.

WHY TRACKING MATTERS:
  Without tracking: frame 1 has "elephant", frame 2 has "elephant"
                    — are they the same elephant? Unknown.
  With tracking:    frame 1 has "elephant #1", frame 2 has "elephant #1"
                    — same animal, we can measure its behavior over time.

HOW ByteTrack WORKS (in plain terms):
  1. YOLO gives boxes in frame N
  2. ByteTrack predicts where each known animal SHOULD be in frame N
     (using a Kalman filter — like GPS dead-reckoning)
  3. Matches predictions to actual detections using IoU overlap
  4. High-confidence matches → update track
  5. Low-confidence detections → held as tentative (not yet a track)
  6. Unmatched tracks → kept for 30 frames before being deleted
  7. New detections → create new track with new ID

WHAT YOU GET BACK per frame:
  List of TrackedAnimal objects, each with:
    - track_id   : stable integer ID (1, 2, 3 ...)
    - species    : 'elephant', 'deer', 'tiger'
    - box        : [x1, y1, x2, y2] in pixels
    - confidence : YOLO confidence score
    - age        : how many frames this track has existed
    - is_new     : True if this is the first frame we see this animal
"""

from dataclasses import dataclass, field
from typing import List, Optional
import numpy as np


@dataclass
class TrackedAnimal:
    """
    Represents one tracked animal in one frame.
    This is what the rest of the pipeline works with.
    """
    track_id:   int            # stable ID across frames (1, 2, 3 ...)
    species:    str            # 'elephant', 'deer', 'tiger'
    species_idx: int           # 0, 1, 2
    box:        np.ndarray     # [x1, y1, x2, y2] pixel coords
    confidence: float          # YOLO detection confidence [0-1]
    age:        int = 0        # frames this track has been alive
    is_new:     bool = False   # True on first frame of this track

    @property
    def center(self):
        """Center point of the bounding box."""
        return (
            (self.box[0] + self.box[2]) / 2,
            (self.box[1] + self.box[3]) / 2,
        )

    @property
    def area(self):
        """Box area in pixels."""
        return (self.box[2] - self.box[0]) * (self.box[3] - self.box[1])

    @property
    def tlwh(self):
        """Convert [x1,y1,x2,y2] → [top, left, width, height]."""
        return np.array([
            self.box[0], self.box[1],
            self.box[2] - self.box[0],
            self.box[3] - self.box[1],
        ])


class AnimalTracker:
    """
    Wraps BoxMOT's ByteTrack to track multiple animals across frames.

    Usage:
        tracker = AnimalTracker()
        for frame in video:
            detections = yolo_model.detect(frame)   # List of dicts
            tracked    = tracker.update(frame, detections)
            for animal in tracked:
                print(f"{animal.species} #{animal.track_id} at {animal.box}")
    """

    def __init__(
        self,
        track_high_thresh: float = 0.5,   # High-confidence detection threshold
        track_low_thresh:  float = 0.1,   # Low-confidence (still tracks)
        new_track_thresh:  float = 0.6,   # Threshold to start a new track
        track_buffer:      int   = 30,    # Frames to keep lost track alive
        match_thresh:      float = 0.8,   # IoU threshold for matching
    ):
        self._high  = track_high_thresh
        self._low   = track_low_thresh
        self._new   = new_track_thresh
        self._buf   = track_buffer
        self._match = match_thresh

        self._tracker    = None
        self._prev_ids   = set()
        self._initialized = False

        # Map: track_id → species (persists across frames)
        self._id_species: dict = {}

    def _init_tracker(self):
        """Lazy init so import errors are caught at runtime, not import time."""
        try:
            from boxmot import ByteTrack
            self._tracker = ByteTrack(
                track_high_thresh = self._high,
                track_low_thresh  = self._low,
                new_track_thresh  = self._new,
                track_buffer      = self._buf,
                match_thresh      = self._match,
            )
            self._initialized = True
        except ImportError:
            raise ImportError(
                "boxmot not installed.\n"
                "Run: pip install boxmot"
            )

    def update(
        self,
        frame:      np.ndarray,
        detections: List[dict],
    ) -> List[TrackedAnimal]:
        """
        Update tracker with new detections for this frame.

        Args:
            frame      : BGR frame as numpy array (H, W, 3)
            detections : List of dicts from YOLO, each has:
                           'box'         : [x1, y1, x2, y2]
                           'confidence'  : float
                           'species'     : str
                           'species_idx' : int

        Returns:
            List of TrackedAnimal objects
        """
        if not self._initialized:
            self._init_tracker()

        if not detections:
            # No detections this frame — tracker returns empty or lost tracks
            empty = np.zeros((0, 6), dtype=np.float32)
            self._tracker.update(empty, frame)
            return []

        # Convert detections to ByteTrack format:
        # Each row: [x1, y1, x2, y2, confidence, class_idx]
        det_array = np.array([
            [
                d["box"][0], d["box"][1], d["box"][2], d["box"][3],
                d["confidence"],
                d["species_idx"],
            ]
            for d in detections
        ], dtype=np.float32)

        # Build a lookup: class_idx → species for this frame's detections
        # (needed to assign species to track IDs after matching)
        class_to_species = {
            d["species_idx"]: d["species"] for d in detections
        }

        # Run ByteTrack update
        # Returns array of shape (N, 7):
        #   [x1, y1, x2, y2, track_id, confidence, class_idx]
        tracks = self._tracker.update(det_array, frame)

        if len(tracks) == 0:
            return []

        # Convert to TrackedAnimal objects
        current_ids = set()
        results = []

        for t in tracks:
            x1, y1, x2, y2 = float(t[0]), float(t[1]), float(t[2]), float(t[3])
            track_id  = int(t[4])
            conf      = float(t[5])
            cls_idx   = int(t[6])
            species   = class_to_species.get(cls_idx, "unknown")

            # Remember species for this track ID
            if track_id not in self._id_species:
                self._id_species[track_id] = species

            current_ids.add(track_id)
            is_new = track_id not in self._prev_ids

            results.append(TrackedAnimal(
                track_id    = track_id,
                species     = self._id_species[track_id],
                species_idx = cls_idx,
                box         = np.array([x1, y1, x2, y2]),
                confidence  = conf,
                is_new      = is_new,
            ))

        self._prev_ids = current_ids
        return results

    def reset(self):
        """Reset tracker state (call between videos)."""
        if self._initialized:
            self._tracker.reset()
        self._prev_ids   = set()
        self._id_species = {}