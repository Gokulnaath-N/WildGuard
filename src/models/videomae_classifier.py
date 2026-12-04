"""
SINGLE SOURCE OF TRUTH for the VideoMAE behavior classifier architecture.

Both the training script (24_train_videomae_classifier.py) and the
inference pipeline (src/inference/elephant_pipeline.py) import THIS file
to build the model. This guarantees the architecture used to save weights
is byte-identical to the architecture used to load them.

This is the fix for the previous crash: the old code saved a
VideoMAEForPreTraining-shaped checkpoint and then tried to load it into
VideoMAEForVideoClassification, which has different layers (no decoder,
no mask_token, but has a classifier head). That mismatch cannot happen
anymore because there is exactly one function that builds the model.
"""

import torch
import torch.nn as nn
import torchvision.transforms as T
from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor
from loguru import logger

MODEL_NAME = "MCG-NJU/videomae-base"
NUM_FRAMES = 16      # must match clip length extracted in script 22
IMG_SIZE   = 224      # VideoMAE-base default
DEVICE     = 'cuda:0' if torch.cuda.is_available() else 'cpu'


def build_model(num_classes: int, dropout: float = 0.5) -> nn.Module:
    """
    Build a VideoMAEForVideoClassification model with a custom dropout
    head. ALWAYS call this function to construct the model — never
    instantiate VideoMAEForVideoClassification directly elsewhere.
    """
    model = VideoMAEForVideoClassification.from_pretrained(
        MODEL_NAME,
        num_labels=num_classes,
        ignore_mismatched_sizes=True,   # replaces classifier head cleanly
    )

    hidden_size = model.config.hidden_size
    model.classifier = nn.Sequential(
        nn.Dropout(dropout),
        nn.Linear(hidden_size, num_classes)
    )

    return model


def get_image_processor_stats():
    """
    Pull the official mean/std/size from HuggingFace's processor instead
    of guessing — avoids silent normalization bugs.
    """
    processor = VideoMAEImageProcessor.from_pretrained(MODEL_NAME)
    mean = processor.image_mean
    std  = processor.image_std
    size = processor.size.get('shortest_edge', IMG_SIZE) if isinstance(processor.size, dict) else IMG_SIZE
    return mean, std, size


def get_transforms(train: bool):
    """Single source of truth for preprocessing too."""
    mean, std, size = get_image_processor_stats()

    if train:
        return T.Compose([
            T.ToPILImage(),
            T.Resize((size, size)),
            T.RandomHorizontalFlip(p=0.5),
            T.ColorJitter(brightness=0.15, contrast=0.15),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])
    else:
        return T.Compose([
            T.ToPILImage(),
            T.Resize((size, size)),
            T.ToTensor(),
            T.Normalize(mean, std),
        ])


def save_checkpoint_bundle(model, class_names, class_to_category, path):
    """
    Save EVERYTHING needed to reconstruct the model in one file:
    weights + class list + category mapping + architecture params.
    Inference NEVER has to guess num_classes or class order again.
    """
    bundle = {
        'model_state_dict':   model.state_dict(),
        'class_names':        class_names,                 # ordered list, index = label id
        'class_to_category':  class_to_category,            # {"Eating": "normal", ...}
        'num_classes':        len(class_names),
        'num_frames':         NUM_FRAMES,
        'img_size':           IMG_SIZE,
        'model_name':         MODEL_NAME,
    }
    torch.save(bundle, path)
    logger.info(f"✅ Saved self-describing checkpoint bundle: {path}")
    logger.info(f"   Classes ({len(class_names)}): {class_names}")


def load_checkpoint_bundle(path, dropout: float = 0.5):
    """
    Reconstruct model from a bundle saved by save_checkpoint_bundle.
    Auto-detects if the checkpoint uses a flat weight structure or the 
    Sequential wrapper, and adjusts state_dict accordingly.
    """
    bundle = torch.load(path, map_location=DEVICE)
    state_dict = bundle['model_state_dict']

    # Auto-detect format: Old format had 'classifier.weight', new has 'classifier.1.weight'
    is_legacy = 'classifier.weight' in state_dict and 'classifier.1.weight' not in state_dict
    if is_legacy:
        logger.warning("Detected legacy checkpoint format, remapping classifier keys...")
        new_state_dict = {}
        for k, v in state_dict.items():
            if k == 'classifier.weight':
                new_state_dict['classifier.1.weight'] = v
            elif k == 'classifier.bias':
                new_state_dict['classifier.1.bias'] = v
            else:
                new_state_dict[k] = v
        state_dict = new_state_dict

    model = build_model(num_classes=bundle['num_classes'], dropout=dropout)
    # Use strict=False for legacy checkpoints: newer HuggingFace VideoMAE adds
    # q_bias/v_bias/key.bias keys that didn't exist when the old model was trained.
    # All backbone weights and the classifier head load correctly despite this.
    load_strict = not is_legacy
    model.load_state_dict(state_dict, strict=load_strict)
    model = model.to(DEVICE).eval()

    logger.info(f"✅ Loaded checkpoint: {path}")
    logger.info(f"   Classes: {bundle['class_names']}")

    return model, bundle