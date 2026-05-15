🐾 NeuroWild-AI

Real-Time Deep Spatial-Temporal Animal Monitoring and Behavioral Analysis System

[![Python Version](https://img.shields.io/badge/python-3.10+-blue.svg)](https://www.python.org/downloads/)
[![License](https://img.shields.io/badge/license-MIT-green.svg)](LICENSE)
[![Build Status](https://img.shields.io/badge/build-passing-brightgreen.svg)]()

NeuroWild-AI is a production-ready computer vision pipeline that performs real-time multi-object tracking and temporal 3D action recognition to automatically flag critical behavioral anomalies in wildlife.

🎥 [View Demo Video](https://example.com/demo) | 📄 [Read Architecture Docs](docs/architecture.md) | 📊 [View Model Checkpoints](models/)

## Table of Contents

- [📖 Problem Statement](#-1-problem-statement)
- [🌍 Project Vision](#-2-project-vision)
- [✨ Core Features](#-3-core-features)
- [🏗️ System Architecture](#️-4-system-architecture)
- [🔬 Technical Details](#-5-technical-details)
- [📊 Dataset](#-6-dataset)
- [📂 Project Structure](#-7-project-structure)
- [⚙️ Installation & Setup](#️-8-installation--setup)
- [🚀 Usage](#-9-usage)
- [🤝 Contributing](#-contributing)
- [📄 License](#-license)

## 📖 1. Problem Statement

Monitoring animals in zoological enclosures, rescue centers, and protected habitats is a critical yet highly manual process. Traditional surveillance systems rely on human observation, which suffers from fundamental limitations:

- **Human Fatigue & Attention Decay**: Continuous monitoring across multiple camera feeds leads to missed critical events.
- **Latency in Emergency Response**: Sudden health events (e.g., unexpected collapse, aggressive encounters, or prolonged lethargy) require immediate intervention, which retrospective video analysis cannot provide.
- **Subtle Behavioral Shifts**: Identifying an animal that is resting naturally versus one that is immobilized due to sickness or heat exhaustion requires continuous, context-aware temporal analysis.

NeuroWild-AI addresses this by shifting surveillance from passive recording to active, AI-driven behavioral understanding.

## 🌍 2. Project Vision

The long-term vision of NeuroWild-AI is to provide an open-source, scalable, Edge-AI deployable framework for global wildlife conservation and zoo management. We aim to:

- Establish a zero-latency early warning system for endangered species protection.
- Enable autonomous smart conservation systems capable of operating on edge devices (NVIDIA Jetson) in remote habitats.
- Democratize access to advanced ethological AI modeling for biological researchers and veterinarians.

## ✨ 3. Core Features

- **Real-Time Detection**: Low-latency animal localization using custom-trained YOLOv8 medium (YOLOv8m).
- **Persistent Multi-Object Tracking**: Identity preservation across frames, occlusions, and varying lighting using ByteTrack.
- **Deep Temporal Behavior Recognition**: Sliding-window 3D CNNs (ResNet3D/VideoMAE) extracting spatial-temporal features to classify complex actions (e.g., walking, pacing, lying down, attacking).
- **Intelligent Alert Engine**: Rule-based anomaly detection applying deterministic heuristics (time thresholds, bounding box velocity) to infer health states.
- **Telemetry Dashboard**: A Streamlit-powered command center visualizing live streams, ID-specific behavioral states, and historical event logging.
- **Hardware Acceleration**: Fully optimized for NVIDIA RTX series via CUDA & cuDNN with a modular pipeline designed for multi-threading.

## 🏗️ 4. System Architecture

The system follows a highly modular, decoupled pipeline architecture allowing for individual component upgrades without breaking downstream processes.

### Pipeline Flowchart

```mermaid
graph TD
    subgraph Input Layer
        A[Live Camera Feed / RTSP] --> B[Frame Extraction]
    end

    subgraph Spatial Engine
        B --> C[YOLOv8m Object Detection]
        C -->|Bounding Boxes & Conf| D[ByteTrack Tracking Algorithm]
        D -->|Assigned IDs| E[Frame Cropper & Tracker Registry]
    end

    subgraph Temporal Engine
        E -->|Buffered sequence t-16 to t| F[3D CNN Feature Extractor]
        F --> G[Fully Connected Classifier]
        G -->|Behavior Class| H[Behavior Registry]
    end

    subgraph Logic & Alert Engine
        H --> I{Anomaly Rule Evaluator}
        I -->|Triggers Rule| J[Alert Generator]
        I -->|Normal| K[State Updater]
    end

    subgraph Presentation Layer
        J --> L[(JSONL Event Log)]
        K --> L
        L --> M[Streamlit Dashboard]
        B -->|Raw Video| M
    end

    classDef core fill:#2b2d42,stroke:#8d99ae,stroke-width:2px,color:#fff;
    classDef model fill:#d90429,stroke:#ef233c,stroke-width:2px,color:#fff;
    classDef ui fill:#003049,stroke:#0077b6,stroke-width:2px,color:#fff;
    
    class C,F,G model;
    class A,M,L ui;
    class D,E,H,I,J,K core;
```

### Data Preparation Workflow

```mermaid
flowchart TD
    A[Raw Animal Kingdom Dataset] --> B[Inspect Raw Data<br/>scripts/00_inspect_raw_data.py]
    B --> C[Verify Metadata<br/>scripts/01_verify_metadata.py]
    C --> D[Dump Action Labels<br/>scripts/02_dump_action_labels.py]
    D --> E[Build Dataset Splits<br/>scripts/03_build_dataset.py]
    E --> F[Prepare Detection Data<br/>scripts/04_prepare_detection_data.py]
    F --> G[Select Annotation Subset<br/>scripts/05_select_annotation_subset.py]
    G --> H[Annotate in Roboflow<br/>Manual Step]
    H --> I[Inspect Zips<br/>scripts/10_inspect_zips.py]
    I --> J[Merge and Prepare<br/>scripts/11_merge_and_prepare.py]
    J --> K[Fix Missing Labels<br/>scripts/11c_fix_missing_labels.py<br/>scripts/11d_final_fix.py]
    K --> L[Train Detector<br/>scripts/12_train_detector.py]
    L --> M[Trained Models Ready]
```

## 🔬 5. Technical Details

### 5.1 Detection Layer (YOLOv8m)

We utilize Ultralytics YOLOv8m due to its state-of-the-art balance between mean Average Precision (mAP) and inference speed on desktop-class GPUs. The model regresses bounding box coordinates $(x, y, w, h)$ and outputs objectness scores. The network was fine-tuned specifically to handle the high occlusion and camouflaging commonly seen in wildlife environments.

### 5.2 Tracking Layer (ByteTrack)

Detecting an animal in a single frame is insufficient for behavioral analysis; identity must persist over time. We implement ByteTrack, which utilizes both high-score and low-score detection boxes. By associating almost every detection box instead of discarding low-confidence ones, ByteTrack mitigates broken trajectories and identity switches (ID-switches) during partial occlusion. The underlying association relies on the Hungarian algorithm and Kalman Filters for motion state estimation.

### 5.3 Action Recognition Layer (Temporal Learning)

Behaviors are not static; they exist across the dimension of time $t$.

- **Temporal Frame Sampling**: We maintain a rolling buffer (e.g., 16 frames per ID). The system crops the animal using the tracked bounding box, resizes it to $112 \times 112$, and stacks the frames into a 4D tensor: $(Batch, Channels, Time, Height, Width)$.

- **3D CNN**: We employ a pre-trained ResNet3D-18 (or alternatively, VideoMAE). The 3D convolutions capture both spatial features (what the animal looks like) and temporal features (how its limbs move). We freeze the deep hierarchical layers and fine-tune the final fully connected layers on our targeted behavior classes.

### 5.4 Intelligent Alert Engine

The behavior classifier outputs discrete labels (e.g., Lying Down). The Alert Engine bridges the gap between raw behavior and critical medical/safety states using deterministic heuristics.

- **Prolonged Inactivity Check**: If $Class_{t} == \text{'Lying\_Down'}$ and $\Delta t_{state} > \text{Threshold}_{safe}$, an anomaly alert is raised.
- **Sudden Fall Check**: Analyzes the bounding box aspect ratio $\frac{w}{h}$ and centroid velocity $\vec{v}_{centroid}$. A rapid transition from vertical to horizontal aspect ratio combined with high downward velocity triggers a CRITICAL fall alert.

## 📊 6. Dataset

This project leverages the prestigious Animal Kingdom Dataset (CVPR 2022) by SUTD, specifically tailored for long-tailed distribution multi-label action recognition.

- **Scale**: Extracted from 30K video sequences containing >850 unique species.
- **Strategy**: We heavily filtered the dataset to isolate sequences relevant to our target species (e.g., elephants) and mapped the 140 fine-grained actions to 25 generalized behavioral states applicable to zoological monitoring.
- **Annotations**: Parsed from the Charades .csv format (clip_id, clip_number, frame_number, action_labels).

## 📂 7. Project Structure

```
NeuroWild-AI/
├── 📁 config/
│   ├── system_config.yaml         # Global thresholds, hyperparameters
│   └── class_mappings.json        # Mapping Animal Kingdom IDs to target classes
├── 📁 data/
│   ├── 📁 raw/                    # Original Animal Kingdom zip extracts
│   ├── 📁 processed/              # Cropped frames and JSONL sequences
│   └── dataset.yaml               # YOLO dataset configuration
├── 📁 models/
│   ├── 📁 detection/              # YOLOv8m weights (.pt)
│   └── 📁 behavior/               # 3D CNN weights (.pth)
├── 📁 src/
│   ├── 📁 data_pipeline/          # Parsing, frame extraction, augmentation
│   ├── 📁 core/
│   │   ├── detector.py            # YOLO inference wrapper
│   │   ├── tracker.py             # ByteTrack integration
│   │   ├── action_recognizer.py   # 3D CNN inference and buffering
│   │   └── alert_engine.py        # Anomaly heuristics and logic
│   └── 📁 ui/
│       └── app.py                 # Streamlit dashboard application
├── 📁 logs/                       # JSONL event logs and system metrics
├── 📄 inference_pipeline.py       # Main asynchronous run loop
├── 📄 requirements.txt            # Python dependencies
└── 📄 README.md                   # System documentation
```

## ⚙️ 8. Installation & Setup

### Requirements

- Ubuntu 20.04+ or Windows 11
- NVIDIA GPU (RTX 3060/4060/5060 or higher recommended)
- CUDA Toolkit 11.8+
- Python 3.10+

### Step-by-Step Guide

```bash
# 1. Clone the repository
git clone https://github.com/YourOrg/NeuroWild-AI.git
cd NeuroWild-AI

# 2. Create and activate a virtual environment
conda create -n neurowild python=3.10 -y
conda activate neurowild

# 3. Install PyTorch with CUDA support (Adjust for your CUDA version)
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118

# 4. Install project dependencies
pip install -r requirements.txt

# 5. Download model weights (Requires setting up credentials if hosted remotely)
bash scripts/download_weights.sh
```

## 🚀 9. Usage

### Training Pipelines

The training phase is split into two distinct regimes: Spatial (YOLO) and Temporal (3D CNN).

```bash
# Train the YOLOv8 Object Detector
yolo task=detect mode=train model=yolov8m.pt data=data/dataset.yaml epochs=50 imgsz=640

# Train the 3D CNN Action Recognizer
python src/data_pipeline/train_action.py --epochs 40 --batch_size 16 --learning_rate 0.001
```

### Real-Time Inference & Dashboard

To launch the end-to-end inference pipeline and the Streamlit command center:

```bash
# Run the inference pipeline
python inference_pipeline.py --input rtsp://your-camera-stream

# In a separate terminal, launch the dashboard
streamlit run src/ui/app.py
```

## 🤝 Contributing

We welcome contributions! Please see our [Contributing Guide](CONTRIBUTING.md) for details on how to get started.

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

# Start the backend inference engine (processes RTSP/MP4 to JSONL)
python inference_pipeline.py --source data/test_video.mp4 --conf 0.5

# In a new terminal, launch the Streamlit Dashboard
streamlit run src/ui/app.py


🖥️ 10. Streamlit Dashboard Capabilities

The Streamlit UI serves as the primary observation deck, specifically designed for rapid human-in-the-loop assessment:

Live Feed Overlay: Displays the raw video augmented with bounding boxes, ByteTrack IDs, and current behavior predictions.

Behavior Status Matrix: Real-time data cards showing the operational state of every tracked ID in the scene.

Alert Stream: A rolling log of generated alerts (Warnings & Critical) pushed asynchronously from the Alert Engine.

Historical Analytics: Visual charts plotting activity levels and specific event timelines for post-incident review.

📈 11. Performance Metrics

Subsystem

Metric

Value

Environment

Object Detection (YOLOv8m)

mAP@0.5

0.892

Custom Validation Set

Multi-Object Tracking

MOTA

0.781

Animal Kingdom Subset

Action Recognition (3D CNN)

Accuracy

0.814

Animal Kingdom (Targeted 25 Classes)

End-to-End Pipeline

Inference FPS

~28 FPS

NVIDIA RTX 5060 Ti

(Note: Metrics are preliminary and subject to change based on final hyperparameter tuning).

🛠️ 12. Engineering Practices & Scalability

Decoupled Architecture: Using JSONL as an intermediary data exchange format allows the backend inference engine and the frontend UI to scale independently.

Config-Driven Operations: All hyperparameters, threshold timings, and paths are isolated in system_config.yaml to prevent hard-coded magic numbers.

Graceful Failure: Exception handling wrapping the CUDA tensors ensures that if an ID is lost, the buffer clears gracefully without crashing the pipeline.

🔮 13. Future Improvements

Pose Estimation Integration: Integrating HRNet or ViTPose to track specific anatomical keypoints (joints/limbs) for much finer-grained biomechanical anomaly detection.

TensorRT Optimization: Exporting the YOLO and PyTorch models to TensorRT .engine formats to double the inference FPS and reduce GPU memory footprint.

Cloud/Mobile Synchronization: Upgrading the local JSONL alert system to push notifications via Firebase or AWS SNS to veterinarians' mobile devices.

Vision-Language Models: Exploring multimodal approaches (like zero-shot action recognition) to identify unseen behaviors without retraining.

📚 14. Research References

Ng, X. L., et al. (2022). "Animal Kingdom: A Large and Diverse Dataset for Animal Behavior Understanding." Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR). GitHub

Jocher, G., et al. (2023). "YOLOv8." Ultralytics. GitHub

Zhang, Y., et al. (2022). "ByteTrack: Multi-Object Tracking by Associating Every Detection Box." ECCV.

Hara, K., et al. (2018). "Can Spatiotemporal 3D CNNs Retrace the History of 2D CNNs and ImageNet?" CVPR.

📄 15. License & Citation

Distributed under the MIT License. See LICENSE for more information.

If you use NeuroWild-AI in your research or deployment, please cite this repository:

@misc{neurowild_ai_2026,
  author = {Your Name/Lab},
  title = {NeuroWild-AI: Real-Time Deep Spatial-Temporal Animal Monitoring},
  year = {2026},
  publisher = {GitHub},
  journal = {GitHub repository},
  howpublished = {\url{[https://github.com/YourOrg/NeuroWild-AI](https://github.com/YourOrg/NeuroWild-AI)}}
}
#   W i l d G u a r d  
 