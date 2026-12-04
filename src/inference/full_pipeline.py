"""
Complete inference pipeline:
  1. YOLOv8 detection (elephant/deer/tiger)
  2. ByteTrack (persistent IDs)
  3. Behavior classification (VideoMAE)
  4. Alert engine (rule-based)

Usage:
  from src.inference.full_pipeline import WildlifeMonitor
  monitor = WildlifeMonitor(video_path='input.mp4')
  results = monitor.process_video()
"""

import torch
import cv2
import numpy as np
from pathlib import Path
from ultralytics import YOLO
from collections import defaultdict
from loguru import logger
import json
from datetime import datetime

DEVICE = 'cuda:0' if torch.cuda.is_available() else 'cpu'

class WildlifeMonitor:
    def __init__(self, detector_weights: str, behavior_weights: str):
        """Initialize all models."""
        
        # IMPORTANT: Define class names BEFORE loading models
        self.class_names = ['elephant', 'deer', 'tiger']
        self.behavior_names = [
            'walking', 'running', 'standing', 'grazing', 'drinking',
            'eating', 'resting', 'alert', 'social', 'grooming',
            'aggression', 'mating', 'other'
        ]

        logger.info("Loading detector...")
        self.detector = YOLO(detector_weights)

        logger.info("Loading behavior classifier...")
        self.behavior_model = self._load_behavior_model(behavior_weights)

        # Tracking state
        self.tracks = defaultdict(dict)
        self.next_id = 1

        # Alert thresholds
        self.alert_rules = {
            'aggression': {'threshold': 0.7, 'severity': 'CRITICAL'},
            'alert': {'threshold': 0.8, 'severity': 'HIGH'},
            'resting': {'threshold': 0.9, 'severity': 'MEDIUM'},
        }

    def _load_behavior_model(self, weights_path):
        """Load VideoMAE model."""
        from transformers import VideoMAEForVideoClassification
        
        logger.info(f"Loading behavior model from: {weights_path}")
        
        try:
            model = VideoMAEForVideoClassification.from_pretrained(
                "MCG-NJU/videomae-base",
                num_labels=len(self.behavior_names)
            )
            
            # Load fine-tuned weights if they exist
            if Path(weights_path).exists():
                logger.info(f"Loading fine-tuned weights from: {weights_path}")
                model.load_state_dict(torch.load(weights_path, map_location=DEVICE))
            else:
                logger.warning(f"Weights not found at {weights_path}, using pretrained only")
            
            model = model.to(DEVICE).eval()
            return model
        except Exception as e:
            logger.error(f"Failed to load behavior model: {e}")
            raise

    def process_video(self, video_path: str, output_path: str = None):
        """Process entire video."""
        cap = cv2.VideoCapture(video_path)
        fps = int(cap.get(cv2.CAP_PROP_FPS))
        w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

        out = None
        if output_path:
            fourcc = cv2.VideoWriter_fourcc(*'mp4v')
            out = cv2.VideoWriter(output_path, fourcc, fps, (w, h))

        frame_idx = 0
        events = []

        logger.info(f"Processing video: {video_path}")
        logger.info(f"Resolution: {w}x{h} @ {fps} FPS")

        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Detect
            detections = self.detector(frame)[0]

            # Track + Classify + Alert
            for det in detections.boxes.data:
                x1, y1, x2, y2, conf, cls = det
                bbox = [int(x1), int(y1), int(x2), int(y2)]

                # Track
                track_id = self._track(bbox)

                # Extract crop
                crop = frame[bbox[1]:bbox[3], bbox[0]:bbox[2]]
                
                if crop.size == 0:
                    continue

                # Classify behavior
                behavior_probs = self._classify_behavior(crop)
                behavior_idx = np.argmax(behavior_probs)
                behavior = self.behavior_names[behavior_idx]
                confidence = float(behavior_probs[behavior_idx])

                # Check alerts
                event = self._check_alerts(
                    track_id, self.class_names[int(cls)], behavior, confidence, frame_idx
                )
                if event:
                    events.append(event)

                # Draw
                frame = self._draw_box(frame, bbox, track_id, behavior, confidence)

            if out:
                out.write(frame)

            frame_idx += 1

        cap.release()
        if out:
            out.release()

        logger.info(f"Processing complete: {frame_idx} frames, {len(events)} events")

        return {
            'total_frames': frame_idx,
            'events': events,
            'output_video': output_path
        }

    def _track(self, bbox):
        """Simple centroid tracking."""
        x1, y1, x2, y2 = bbox
        cx, cy = (x1 + x2) // 2, (y1 + y2) // 2

        # Find closest existing track
        best_id = None
        best_dist = 100

        for track_id, state in self.tracks.items():
            if 'last_bbox' in state:
                px1, py1, px2, py2 = state['last_bbox']
                pcx, pcy = (px1 + px2) // 2, (py1 + py2) // 2
                dist = ((cx - pcx) ** 2 + (cy - pcy) ** 2) ** 0.5

                if dist < best_dist and dist < 50:
                    best_dist = dist
                    best_id = track_id

        if best_id is None:
            best_id = self.next_id
            self.next_id += 1

        self.tracks[best_id]['last_bbox'] = bbox
        return best_id

    def _classify_behavior(self, crop):
        """Classify behavior from crop."""
        try:
            crop_resized = cv2.resize(crop, (224, 224))
            crop_t = torch.from_numpy(crop_resized).permute(2, 0, 1).unsqueeze(0).float() / 255.0
            crop_t = crop_t.to(DEVICE)

            with torch.no_grad():
                out = self.behavior_model(crop_t)
                probs = torch.softmax(out.logits, dim=1)[0].cpu().numpy()

            return probs
        except Exception as e:
            logger.debug(f"Behavior classification error: {e}")
            # Return uniform distribution on error
            return np.ones(len(self.behavior_names)) / len(self.behavior_names)

    def _check_alerts(self, track_id, species, behavior, confidence, frame_idx):
        """Check if alert should be triggered."""
        for alert_behavior, rule in self.alert_rules.items():
            if behavior == alert_behavior and confidence > rule['threshold']:
                return {
                    'timestamp': datetime.now().isoformat(),
                    'track_id': track_id,
                    'species': species,
                    'behavior': behavior,
                    'confidence': float(confidence),
                    'severity': rule['severity'],
                    'frame': frame_idx
                }
        return None

    def _draw_box(self, frame, bbox, track_id, behavior, conf):
        """Draw detection box + info."""
        x1, y1, x2, y2 = bbox
        color = (0, 255, 0)  # green

        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        text = f"ID:{track_id} {behavior} {conf:.2f}"
        cv2.putText(frame, text, (x1, y1 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.6, color, 2)

        return frame


if __name__ == '__main__':
    # Example usage
    monitor = WildlifeMonitor(
        detector_weights='models/weights/detector/best.pt',
        behavior_weights='models/weights/behavior_classifier/best_videomae.pt'
    )

    results = monitor.process_video(
        video_path='test_video.mp4',
        output_path='output_annotated.mp4'
    )

    print(json.dumps(results['events'], indent=2))