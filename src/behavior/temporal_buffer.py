# src/behavior/temporal_buffer.py
"""
Temporal Frame Buffer — Per-Animal Frame History
=================================================
Each tracked animal needs a sequence of frames to classify behavior.
The behavior model expects exactly 16 consecutive frames per animal.

This buffer does one job:
  - Maintains a sliding window of the last N frames for each animal ID
  - When enough frames are collected, returns them for behavior inference

WHY NEEDED:
  Video runs at 25-30fps. Behavior model runs every 16 frames (0.5 sec).
  Each animal moves independently — one animal may be detected in 20
  frames while another appears for only 8. Buffer handles this cleanly.

SLIDING WINDOW:
  Frame  1: [f1]
  Frame  2: [f1, f2]
  ...
  Frame 16: [f1 ... f16]  ← READY → classify behavior
  Frame 17: [f2 ... f17]  ← READY → classify again (rolling window)
  Frame 18: [f3 ... f18]  ← READY → classify again

  By default we only classify every INFERENCE_STRIDE frames to save GPU.
  With stride=8: classify at frame 16, 24, 32, 40 ...
"""

from collections import deque
from typing import Dict, List, Optional, Tuple
import numpy as np


class TemporalBuffer:
    """
    Maintains per-animal frame windows for behavior classification.

    Usage:
        buf = TemporalBuffer(window_size=16, stride=8)
        for frame_idx, frame, tracked_animals in video_loop:
            for animal in tracked_animals:
                crop = crop_animal(frame, animal.box)   # crop the animal
                ready = buf.add(animal.track_id, frame_idx, crop)
                if ready:
                    frames_16 = buf.get_window(animal.track_id)
                    behavior  = classify(frames_16)
    """

    def __init__(
        self,
        window_size:     int = 16,   # frames needed for one inference
        stride:          int = 8,    # run inference every N new frames
        max_gap:         int = 10,   # frames before track is considered lost
        max_tracks:      int = 50,   # max simultaneous tracked animals
    ):
        """
        Args:
            window_size : number of frames the behavior model expects (16)
            stride      : how often to run behavior inference (every 8 frames)
            max_gap     : if animal disappears for this many frames, clear buffer
            max_tracks  : safety limit on memory usage
        """
        self.window_size = window_size
        self.stride      = stride
        self.max_gap     = max_gap
        self.max_tracks  = max_tracks

        # Per track_id storage
        # frames[id]       : deque of (frame_idx, crop_array) tuples
        # last_frame[id]   : most recent frame_idx seen for this track
        # last_infer[id]   : frame_idx when we last ran inference for this track
        self._frames:      Dict[int, deque]  = {}
        self._last_frame:  Dict[int, int]    = {}
        self._last_infer:  Dict[int, int]    = {}

    def add(
        self,
        track_id:  int,
        frame_idx: int,
        crop:      np.ndarray,
    ) -> bool:
        """
        Add a new frame crop for a tracked animal.

        Args:
            track_id  : stable integer ID from ByteTrack
            frame_idx : current frame number in the video
            crop      : cropped BGR image of just this animal (any size)

        Returns:
            True if this animal now has enough frames for behavior inference
            False if more frames are needed
        """
        # Prune stale tracks to save memory
        self._prune_stale(frame_idx)

        # Initialize buffer for new track
        if track_id not in self._frames:
            if len(self._frames) >= self.max_tracks:
                # At capacity — remove oldest track
                oldest = min(self._last_frame, key=self._last_frame.get)
                self._remove_track(oldest)
            self._frames[track_id]     = deque(maxlen=self.window_size)
            self._last_infer[track_id] = -999

        # Store the crop
        self._frames[track_id].append((frame_idx, crop))
        self._last_frame[track_id] = frame_idx

        # Check if we have enough frames AND it's time to run inference
        has_window = len(self._frames[track_id]) >= self.window_size
        frames_since_infer = frame_idx - self._last_infer.get(track_id, -999)
        time_to_infer = frames_since_infer >= self.stride

        return has_window and time_to_infer

    def get_window(
        self,
        track_id: int,
        size: Optional[Tuple[int, int]] = (224, 224),
    ) -> Optional[np.ndarray]:
        """
        Get the current 16-frame window for a track, resized to model input size.

        Args:
            track_id : the animal's track ID
            size     : (H, W) to resize each frame to (224x224 for VideoMAE)

        Returns:
            numpy array of shape (16, H, W, 3) — 16 RGB frames
            None if not enough frames yet
        """
        if track_id not in self._frames:
            return None
        if len(self._frames[track_id]) < self.window_size:
            return None

        import cv2

        frames = list(self._frames[track_id])  # list of (idx, crop) tuples
        crops  = [item[1] for item in frames]  # just the images

        if size is not None:
            crops = [cv2.resize(c, (size[1], size[0])) for c in crops]

        # Convert BGR → RGB
        crops = [cv2.cvtColor(c, cv2.COLOR_BGR2RGB) for c in crops]

        # Record when we last ran inference for this track
        self._last_infer[track_id] = frames[-1][0]  # last frame index

        return np.stack(crops, axis=0)  # (16, H, W, 3)

    def _prune_stale(self, current_frame: int):
        """Remove tracks that haven't been seen for max_gap frames."""
        stale = [
            tid for tid, last in self._last_frame.items()
            if current_frame - last > self.max_gap
        ]
        for tid in stale:
            self._remove_track(tid)

    def _remove_track(self, track_id: int):
        self._frames.pop(track_id, None)
        self._last_frame.pop(track_id, None)
        self._last_infer.pop(track_id, None)

    def get_active_tracks(self) -> List[int]:
        """Return list of currently buffered track IDs."""
        return list(self._frames.keys())

    def clear(self):
        """Reset all buffers (call between videos)."""
        self._frames.clear()
        self._last_frame.clear()
        self._last_infer.clear()