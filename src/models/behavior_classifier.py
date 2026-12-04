# src/models/behavior_classifier.py
"""
Behavior Classifier — VideoMAE backbone, 7 consolidated classes
================================================================
WHY 7 CLASSES INSTEAD OF 25:
  Original 25 classes had as few as 1-9 clips per class.
  No model can learn reliably from that.
  We collapse into 7 alert-oriented groups that still serve
  the monitoring goal completely:

  0  normal_movement  — walking, running, moving, exploring, jumping
  1  feeding          — eating, drinking, licking
  2  alert_state      — attending, sensing, standing_alert, standing
  3  aggression       — fighting, attacking, chasing, disturbing      ← CRITICAL
  4  danger_response  — fleeing, being_eaten                          ← CRITICAL
  5  inactive         — keeping_still                                 ← CRITICAL (inactivity alert)
  6  other            — grooming, playing, flapping_ears, shaking_head, swimming, other_activity

  After collapsing:
    normal_movement : ~100 clips  (was spread across 5 classes)
    feeding         :  ~47 clips
    alert_state     :  ~60 clips
    aggression      :  ~28 clips  (was 9+8+6+3 = 26 across 4 classes)
    danger_response :  ~19 clips
    inactive        :  ~56 clips
    other           :  ~40 clips

  Each class now has 19-100 clips → learnable.

WHY VideoMAE:
  Pretrained on Kinetics-400 (240,000 videos, 400 action types).
  It already understands motion patterns, speed, body posture sequences.
  Fine-tuning on 200 clips works because the base is already powerful.
  A 3D ResNet18 trained from scratch on 200 clips simply cannot learn.
"""

from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch
import torch.nn as nn
from loguru import logger

# ─── Consolidated behavior classes (7 instead of 25) ──────────────────────────

BEHAVIOR_NAMES = [
    "normal_movement",   # 0 — walking, running, moving, exploring, jumping
    "feeding",           # 1 — eating, drinking, licking
    "alert_state",       # 2 — attending, sensing, standing, standing_alert
    "aggression",        # 3 — fighting, attacking, chasing, disturbing  ← CRITICAL
    "danger_response",   # 4 — fleeing, being_eaten                      ← CRITICAL
    "inactive",          # 5 — keeping_still                             ← CRITICAL
    "other",             # 6 — grooming, playing, species-specific, other
]
NUM_BEHAVIORS = len(BEHAVIOR_NAMES)

# Alert severity for the alert engine
BEHAVIOR_SEVERITY: Dict[str, str] = {
    "aggression":      "CRITICAL",
    "danger_response": "CRITICAL",
    "inactive":        "HIGH",       # prolonged stillness
    "alert_state":     "MEDIUM",
    "normal_movement": "LOW",
    "feeding":         "LOW",
    "other":           "LOW",
}

# Mapping from original 25-class AK labels → our 7 consolidated classes
# Keys are the original behavior strings from dataset_builder.py BEHAVIOR_LABEL_MAP
AK_TO_CONSOLIDATED: Dict[str, int] = {
    # normal_movement (0)
    "walking":        0,
    "running":        0,
    "moving":         0,
    "exploring":      0,
    "jumping":        0,

    # feeding (1)
    "eating":         1,
    "drinking":       1,
    "licking":        1,

    # alert_state (2)
    "attending":      2,
    "sensing":        2,
    "standing":       2,
    "standing_alert": 2,

    # aggression (3) ← CRITICAL
    "fighting":       3,
    "attacking":      3,
    "chasing":        3,
    "disturbing":     3,

    # danger_response (4) ← CRITICAL
    "fleeing":        4,
    "being_eaten":    4,

    # inactive (5) ← CRITICAL
    "keeping_still":  5,

    # other (6)
    "grooming":       6,
    "playing":        6,
    "flapping_ears":  6,
    "shaking_head":   6,
    "swimming":       6,
    "other_activity": 6,
}


class BehaviorClassifier(nn.Module):
    """
    VideoMAE (pretrained on Kinetics-400) + classification head.

    Input  : (batch, 16, 3, 224, 224) — 16 RGB frames normalized
    Output : (batch, 7) logits — apply sigmoid for probabilities

    Two training phases:
      Phase 1 (head only, backbone frozen): learns to map VideoMAE
              features to our 7 classes. Fast, no overfitting risk.
      Phase 2 (last 4 transformer blocks unfrozen): fine-tunes
              spatial-temporal features for animal-specific motion.
    """

    def __init__(
        self,
        num_classes:     int   = NUM_BEHAVIORS,
        dropout:         float = 0.4,
        hidden_dim:      int   = 256,
        pretrained_name: str   = "MCG-NJU/videomae-base",
    ):
        super().__init__()
        self.num_classes     = num_classes
        self.pretrained_name = pretrained_name

        logger.info(f"Loading VideoMAE backbone: {pretrained_name}")
        logger.info("  (Downloads ~350MB on first run — cached after that)")

        try:
            from transformers import VideoMAEModel
            self.backbone = VideoMAEModel.from_pretrained(pretrained_name)
            backbone_dim  = self.backbone.config.hidden_size  # 768 for base
            logger.info(f"  ✅ VideoMAE loaded — hidden dim: {backbone_dim}")
        except ImportError:
            raise ImportError(
                "transformers not installed.\n"
                "Run: pip install transformers"
            )
        except Exception as e:
            raise RuntimeError(
                f"Failed to load VideoMAE: {e}\n"
                f"Check internet connection for first download."
            )

        # Classification head: 768 → 256 → num_classes
        self.classifier = nn.Sequential(
            nn.LayerNorm(backbone_dim),
            nn.Dropout(dropout),
            nn.Linear(backbone_dim, hidden_dim),
            nn.GELU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(hidden_dim, num_classes),
        )

        # Xavier initialization for head
        for m in self.classifier.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def freeze_backbone(self):
        """Phase 1: Freeze all backbone parameters, train head only."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        logger.info(f"Backbone FROZEN — head params: {trainable:,}")

    def unfreeze_last_n_blocks(self, n: int = 4):
        """
        Phase 2: Unfreeze last N transformer encoder blocks.
        VideoMAE-base has 12 blocks. Last 4 is the standard for fine-tuning.
        """
        # Start fully frozen
        for param in self.backbone.parameters():
            param.requires_grad = False

        # Unfreeze last N encoder layers
        for layer in self.backbone.encoder.layer[-n:]:
            for param in layer.parameters():
                param.requires_grad = True

        # Always unfreeze final layernorm
        for param in self.backbone.layernorm.parameters():
            param.requires_grad = True

        trainable = sum(p.numel() for p in self.parameters() if p.requires_grad)
        total     = sum(p.numel() for p in self.parameters())
        logger.info(
            f"Unfroze last {n} blocks: "
            f"{trainable:,}/{total:,} params ({100*trainable/total:.1f}%)"
        )

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Args:
            pixel_values: (batch, num_frames, channels, H, W)
                          e.g. (4, 16, 3, 224, 224)
                          Must be ImageNet-normalized

        Returns:
            logits: (batch, num_classes) — raw scores
        """
        outputs    = self.backbone(pixel_values=pixel_values)
        cls_output = outputs.last_hidden_state[:, 0, :]  # CLS token
        return self.classifier(cls_output)

    def predict(
        self,
        frames:    np.ndarray,
        threshold: float = 0.4,
        device:    str   = "cuda",
    ) -> Tuple[List[str], np.ndarray]:
        """
        Inference on a single clip.

        Args:
            frames   : (16, H, W, 3) RGB numpy array uint8
            threshold: sigmoid >= this → behavior detected
            device   : 'cuda' or 'cpu'

        Returns:
            (behavior_names_list, probabilities_array_shape_7)
        """
        self.eval()
        tensor = self._preprocess(frames).unsqueeze(0).to(device)

        with torch.no_grad():
            logits = self.forward(tensor)
            probs  = torch.sigmoid(logits)[0].cpu().numpy()

        detected = [BEHAVIOR_NAMES[i] for i, p in enumerate(probs) if p >= threshold]

        if not detected:
            detected = [BEHAVIOR_NAMES[int(np.argmax(probs))]]

        return detected, probs

    def _preprocess(self, frames: np.ndarray) -> torch.Tensor:
        """
        (16, H, W, 3) uint8 RGB → (16, 3, 224, 224) normalized tensor.
        """
        import cv2
        from torchvision import transforms

        t = transforms.Compose([
            transforms.ToTensor(),
            transforms.Resize((224, 224), antialias=True),
            transforms.Normalize([0.485, 0.456, 0.406],
                                  [0.229, 0.224, 0.225]),
        ])

        tensors = []
        for frame in frames:
            tensors.append(t(frame))

        return torch.stack(tensors, dim=0)  # (16, 3, 224, 224)