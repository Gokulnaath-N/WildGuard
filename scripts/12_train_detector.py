# scripts/12_train_detector.py
import sys
import shutil
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

if __name__ == '__main__':
    from ultralytics import YOLO
    from loguru import logger

    FINAL_DIR  = Path("data/final_detection")
    MODEL_DIR  = Path("models/weights/detector")
    MODEL_DIR.mkdir(parents=True, exist_ok=True)

    DATA_YAML  = FINAL_DIR / "dataset.yaml"
    RUN_NAME   = f"detector_{datetime.now().strftime('%Y%m%d_%H%M%S')}"

    if not DATA_YAML.exists():
        raise FileNotFoundError(f"dataset.yaml not found: {DATA_YAML}")

    logger.info("=" * 60)
    logger.info(f"Starting YOLOv8 training: {RUN_NAME}")
    logger.info("=" * 60)

    model = YOLO("yolov8m.pt")

    results = model.train(
        data         = str(DATA_YAML),
        epochs       = 50,
        imgsz        = 640,
        batch        = 16,
        device       = 0,
        project      = "experiments/runs",
        name         = RUN_NAME,
        seed         = 42,
        exist_ok     = False,
        hsv_h        = 0.015,
        hsv_s        = 0.7,
        hsv_v        = 0.4,
        degrees      = 10.0,
        translate    = 0.1,
        scale        = 0.5,
        fliplr       = 0.5,
        mosaic       = 1.0,
        mixup        = 0.1,
        optimizer    = "AdamW",
        lr0          = 0.001,
        lrf          = 0.01,
        warmup_epochs= 3,
        save         = True,
        save_period  = 10,
        plots        = True,
        verbose      = True,
        workers      = 4,        # reduced from 8 for Windows stability
    )

    # Copy best weights
    best = Path("experiments/runs") / RUN_NAME / "weights" / "best.pt"
    dest = MODEL_DIR / "best.pt"
    if best.exists():
        shutil.copy2(best, dest)
        logger.info(f"✅ Best weights → {dest}")

    logger.info(f"mAP50    : {results.results_dict.get('metrics/mAP50(B)', 'N/A')}")
    logger.info(f"mAP50-95 : {results.results_dict.get('metrics/mAP50-95(B)', 'N/A')}")