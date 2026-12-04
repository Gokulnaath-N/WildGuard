# WildGuard Architecture Overview

## Purpose

WildGuard is a real-time wildlife monitoring system that processes a camera or video stream and turns frames into animal detections, persistent tracks, behavior predictions, alerts, and dashboard visualizations.

The repository is currently a modular prototype. Dataset preparation and YOLO detector training are implemented; several runtime modules and notebooks are present as placeholders or early-stage implementations, so the architecture should be read as the intended complete pipeline plus the code that exists today.

## High-Level Architecture

```mermaid
flowchart LR
    A[Camera / Video / Video file] --> B[Frame extraction]
    B --> C[YOLOv8 animal detector]
    C --> D[Bounding boxes + species]
    D --> E[Multi-object tracker]
    E --> F[Tracked animal identities]
    F --> G[Temporal frame clip buffer]
    G --> H[Behavior classifier]
    H --> I[Behavior labels + confidence]
    I --> J[Alert engine]
    J --> K[Streamlit dashboard and logs]
```

## Main Runtime Pipeline

1. **Input** — a camera feed or video source supplies consecutive frames.
2. **Detection** — the YOLOv8 detector finds elephant, deer, and tiger instances.
3. **Tracking** — detection boxes are associated across frames to preserve an identity for each animal.
4. **Clip creation** — tracked frames are grouped into overlapping temporal windows.
5. **Behavior recognition** — a temporal behavior model predicts one or more activities for each clip.
6. **Analysis** — behavior severity, inactivity, movement, and other rules are evaluated.
7. **Alerting** — important events are converted into rate-limited alert records.
8. **Visualization** — the dashboard displays annotated video, behavior, alerts, and metrics.

## Package Structure

```text
WildGuard/
├── app.py                     # Streamlit application entry point
├── scripts/                   # Dataset preparation and training utilities
├── src/
│   ├── config/                # Paths and system parameters
│   ├── data/                  # Annotation parsing and dataset construction
│   ├── models/                # Detector and behavior model wrappers
│   ├── inference/             # End-to-end real-time pipeline
│   ├── tracking/              # Multi-object tracking
│   ├── behavior/              # Temporal buffer and behavior classification
│   ├── pose/                  # Optional pose-estimation layer
│   ├── alerts/                # Alert rules and alert engine
│   ├── dashboard/             # Streamlit UI components
│   └── utils/                 # Logging, metrics, and visualization
├── data/                      # Annotation, split, and detection datasets
├── notebooks/                 # Analysis and experimentation notebooks
├── reports/                   # Generated HTML reports
├── tests/                     # Unit test modules
├── models/weights/            # Saved detector and behavior weights
└── requirements.txt           # Python dependencies
```

## Core Components

### Configuration

[src/config/settings.py](../src/config/settings.py) centralizes paths, target species, model thresholds, tracking parameters, behavior windows, alert thresholds, dashboard settings, keypoints, and directory creation.

Environment variables can override the Animal Kingdom root, project root, model weight locations, confidence threshold, and alert timing.

### Data Preparation

The data layer turns raw Animal Kingdom frame annotations into clip-level records and three project splits:

- Load action and species metadata.
- Parse frame-level records.
- Group frames into clips.
- Filter to elephant, deer, and tiger.
- Map Animal Kingdom labels to project behavior classes.
- Create stratified train, validation, and test splits.
- Export YOLO detection data.

### Detection

The detection stage uses YOLOv8 to locate animals and predict one of three project classes:

- `0`: elephant
- `1`: deer
- `2`: tiger

The repo contains pretrained weight files and a script for training a detector with augmentations, AdamW, 50 epochs, and 640-pixel images.

### Tracking

The tracking stage associates detections over successive frames into persistent track IDs. Track state is expected to include the species, bounding box, confidence, and temporal history for behavior analysis.

### Behavior Recognition

Behavior recognition is temporal rather than frame-only. The project uses 16-frame windows with an 8-frame stride. The intended behavior classifier produces multi-label predictions because an animal can be described by overlapping actions in a clip.

The project defines 25 behavior classes, including walking, running, eating, fighting, fleeing, swimming, and a catch-all `other_activity` class.

### Alerting

The alert engine evaluates behavior and track state. Critical behaviors include fighting, attacking, and being eaten. High-severity behaviors include chasing and fleeing. Keeping still can trigger inactivity warnings after a configured duration.

A cooldown should prevent the same warning from flooding logs or the dashboard.

### Dashboard

The Streamlit application is intended to provide live video, detection overlays, tracking identities, behavior summaries, alert history, and performance metrics.

## Data Flow

### Dataset workflow

```mermaid
flowchart TD
    A[AR_metadata.xlsx] --> C[MetadataLoader]
    B[train.csv and val.csv] --> D[ActionRecognitionParser]
    C --> D
    D --> E[Frame to clip aggregation]
    E --> F[Elephant, deer, and tiger filter]
    F --> G[Behavior label mapping]
    G --> H[Stratified 70/15/15 split]
    H --> I[filtered_train.csv]
    H --> J[filtered_val.csv]
    H --> K[filtered_test.csv]
    H --> L[action_labels.json]
```

### Training and inference workflow

```mermaid
flowchart LR
    A[Filtered clips] --> B[Detection frame preparation]
    B --> C[YOLO label generation]
    C --> D[Roboflow export merge]
    D --> E[YOLOv8 training]
    E --> F[best.pt]
    F --> G[Runtime detector]
    G --> H[Tracking]
    H --> I[Behavior inference]
    I --> J[Alerts]
```

## Important Design Decisions

- **Three-target MVP:** the initial monitoring scope is elephant, deer, and tiger.
- **Stratified project splits:** clips are grouped by species before splitting to preserve class balance.
- **Clip-level behavior labels:** multiple Animal Kingdom action labels can map to multiple project behaviors.
- **Persistent track IDs:** tracking separates one animal instance from a series of independent detections.
- **Modular boundaries:** data, models, tracking, behavior, alerts, and visualization are separated into independent modules.
- **Manual detection correction:** placeholder whole-image boxes for deer and tiger require human review before training.
- **Seeded reproducibility:** the split and training workflows use seed `42` where configured.

## Current Repository Status

Some files are complete utilities, while others contain empty placeholders or scaffold-level code. In particular, several modules and notebooks currently contain no implementation. Documentation therefore distinguishes confirmed behavior from intended architecture.
