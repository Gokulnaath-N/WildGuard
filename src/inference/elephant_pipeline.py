"""
Full elephant monitoring pipeline:
  YOLOv8 (elephant detector) -> ByteTrack -> rolling clip buffer per
  individual -> VideoMAE classifier -> confidence-gated alert.

Confidence gating: if the classifier's top probability is below
UNKNOWN_THRESHOLD, the behavior is reported as "Unrecognized behavior -
needs review" instead of forcing a wrong label. This is what lets the
system flag abnormal behaviors it was never trained on, instead of
silently mislabeling them as the nearest known class.

Run: python src/inference/elephant_pipeline.py
"""

import sys
import json
import cv2
import numpy as np
import torch
from pathlib import Path
from collections import defaultdict, deque
from datetime import datetime
from ultralytics import YOLO
from loguru import logger

sys.path.insert(0, str(Path(__file__).parent.parent.parent))
from src.models.videomae_classifier import (
    load_checkpoint_bundle, get_transforms, NUM_FRAMES, DEVICE
)

UNKNOWN_THRESHOLD = 0.45   # below this confidence -> "unrecognized"
SCORE_EVERY_N_FRAMES = 8   # re-classify every N new frames per track (not every frame)
SMOOTH_WINDOW = 5          # majority vote smoothing window

COLOR_NORMAL   = (0, 200, 0)
COLOR_ABNORMAL = (0, 0, 255)
COLOR_UNKNOWN  = (0, 165, 255)


class ElephantBehaviorMonitor:
    def __init__(self, detector_weights: str, classifier_checkpoint: str):
        logger.info(f"Loading elephant detector: {detector_weights}")
        self.detector = YOLO(detector_weights)

        logger.info(f"Loading behavior classifier: {classifier_checkpoint}")
        self.classifier, bundle = load_checkpoint_bundle(classifier_checkpoint)
        self.class_names = bundle['class_names']
        self.class_to_category = bundle['class_to_category']
        self.transform = get_transforms(train=False)

        logger.info(f"✅ Ready. Classes: {self.class_names}")

        # per-track state
        self.frame_buffers = defaultdict(lambda: deque(maxlen=NUM_FRAMES))
        self.frame_counters = defaultdict(int)
        self.label_history = defaultdict(lambda: deque(maxlen=SMOOTH_WINDOW))
        self.last_label = {}
        self.last_conf = {}
        self.last_is_unknown = {}  # Track whether each ID's last prediction was unknown

    def _classify_clip(self, frames: list):
        """Run VideoMAE on a buffered 16-frame clip. Returns (label, confidence, is_unknown)."""
        tensors = []
        for fr in frames:
            rgb = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            t = self.transform(rgb)
            tensors.append(t)

        clip = torch.stack(tensors).unsqueeze(0).to(DEVICE)  # (1, T, C, H, W)

        with torch.no_grad():
            logits = self.classifier(pixel_values=clip).logits
            probs = torch.softmax(logits, dim=1)[0].cpu().numpy()

        top_idx = int(np.argmax(probs))
        top_conf = float(probs[top_idx])

        if top_conf < UNKNOWN_THRESHOLD:
            return "Unrecognized behavior", top_conf, True

        return self.class_names[top_idx], top_conf, False

    def _crop(self, frame, bbox, margin_ratio=0.15):
        h, w = frame.shape[:2]
        x1, y1, x2, y2 = bbox
        bw, bh = x2 - x1, y2 - y1
        mx, my = int(bw * margin_ratio), int(bh * margin_ratio)
        x1, y1 = max(0, x1 - mx), max(0, y1 - my)
        x2, y2 = min(w, x2 + mx), min(h, y2 + my)
        crop = frame[y1:y2, x1:x2]
        if crop.size == 0:
            return None
        return cv2.resize(crop, (224, 224))

    def _severity_and_color(self, label, is_unknown):
        if is_unknown:
            return 'REVIEW', COLOR_UNKNOWN
        category = self.class_to_category.get(label, 'normal')
        if category == 'abnormal':
            return 'CRITICAL', COLOR_ABNORMAL
        if category == 'review':
            return 'REVIEW', COLOR_UNKNOWN
        return 'NORMAL', COLOR_NORMAL


    def _draw(self, frame, bbox, track_id, label, conf, severity, color):
        x1, y1, x2, y2 = bbox
        thickness = 3 if severity == 'CRITICAL' else 2
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, thickness)

        text = f"ID:{track_id} {label} ({conf:.0%})"
        (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        cv2.rectangle(frame, (x1, max(0, y1 - th - 10)), (x1 + tw + 4, y1), color, -1)
        cv2.putText(frame, text, (x1 + 2, max(15, y1 - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)

        if severity == 'CRITICAL':
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w, 40), (0, 0, 200), -1)
            cv2.putText(frame, f"ALERT: ABNORMAL BEHAVIOR - {label} - ID:{track_id}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
        elif severity == 'REVIEW':
            h, w = frame.shape[:2]
            cv2.rectangle(frame, (0, 0), (w, 40), (0, 140, 255), -1)
            cv2.putText(frame, f"REVIEW: Unrecognized behavior - ID:{track_id}",
                        (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

        return frame

    def process_video(self, video_path: str, output_path: str = None, conf_threshold: float = 0.4, progress_callback=None):
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            logger.error(f"Cannot open: {video_path}")
            return None

        fps = int(cap.get(cv2.CAP_PROP_FPS)) or 25
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        logger.info(f"Video: {w}x{h} @ {fps}fps | {total} frames")

        writer = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            writer = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        events = []
        frame_idx = 0

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            results = self.detector.track(
                frame, persist=True, tracker='bytetrack.yaml',
                conf=conf_threshold, verbose=False
            )[0]

            if results.boxes is not None and results.boxes.id is not None:
                boxes = results.boxes.xyxy.cpu().numpy().astype(int)
                ids = results.boxes.id.cpu().numpy().astype(int)

                for bbox, tid in zip(boxes, ids):
                    crop = self._crop(frame, bbox)
                    if crop is None:
                        continue

                    self.frame_buffers[tid].append(crop)
                    self.frame_counters[tid] += 1

                    label = self.last_label.get(tid, "Buffering...")
                    conf = self.last_conf.get(tid, 0.0)
                    severity, color = 'BUFFERING', (150, 150, 150)

                    ready = len(self.frame_buffers[tid]) == NUM_FRAMES
                    due = self.frame_counters[tid] % SCORE_EVERY_N_FRAMES == 0

                    if ready and due:
                        raw_label, raw_conf, is_unknown = self._classify_clip(list(self.frame_buffers[tid]))

                        self.label_history[tid].append(raw_label)
                        # majority vote smoothing
                        smoothed_label = max(set(self.label_history[tid]), key=list(self.label_history[tid]).count)

                        self.last_label[tid] = smoothed_label
                        self.last_conf[tid] = raw_conf

                        label, conf = smoothed_label, raw_conf
                        severity, color = self._severity_and_color(label, is_unknown)

                        event = {
                            'timestamp': datetime.now().isoformat(),
                            'frame': frame_idx,
                            'track_id': int(tid),
                            'label': label,
                            'confidence': conf,
                            'severity': severity,
                        }
                        events.append(event)

                        if severity == 'CRITICAL':
                            logger.warning(f"🚨 CRITICAL | Frame {frame_idx} | ID:{tid} | {label} ({conf:.1%})")
                        elif severity == 'REVIEW':
                            logger.info(f"🟠 REVIEW | Frame {frame_idx} | ID:{tid} | conf={conf:.1%}")
                    elif tid in self.last_label:
                        label = self.last_label[tid]
                        conf = self.last_conf.get(tid, 0.0)
                        is_unknown = label == "Unrecognized behavior"
                        severity, color = self._severity_and_color(label, is_unknown)

                    frame = self._draw(frame, bbox, tid, label, conf, severity, color)

            if writer:
                writer.write(frame)

            frame_idx += 1
            if progress_callback is not None and total > 0:
                progress = round(min(100.0, (frame_idx / total) * 100.0), 1)
                progress_callback(progress, frame_idx, total)
            if frame_idx % 60 == 0:
                logger.info(f"  Progress: {frame_idx}/{total}")

        cap.release()
        if writer:
            writer.release()

        critical = [e for e in events if e['severity'] == 'CRITICAL']
        review = [e for e in events if e['severity'] == 'REVIEW']

        logger.info(f"\n{'='*60}")
        logger.info(f"DONE | frames={frame_idx} | events={len(events)} | "
                     f"CRITICAL={len(critical)} | REVIEW={len(review)}")
        logger.info(f"{'='*60}")

        return {
            'total_frames': frame_idx,
            'events': events,
            'critical_count': len(critical),
            'review_count': len(review),
            'output_video': output_path,
        }


if __name__ == '__main__':
    monitor = ElephantBehaviorMonitor(
        detector_weights='models/weights/elephant_detector/best.pt',
        classifier_checkpoint='models/weights/elephant_behavior_classifier/best_elephant_behavior.pt'
    )

    test_video = 'test_elephant.mp4'
    if Path(test_video).exists():
        results = monitor.process_video(test_video, 'output_elephant_monitored.mp4')
        if results:
            print(json.dumps(results['events'][:10], indent=2))
    else:
        logger.warning(f"No test video at {test_video}. Use monitor.process_video(video_path, output_path).")