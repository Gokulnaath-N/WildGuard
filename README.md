# 🐘 WildGuard-AI

<div align="center">

### Real-Time AI-Powered Animal Monitoring & Behavioral Intelligence System

Advanced computer vision pipeline for wildlife surveillance, animal behavior understanding, action recognition, and intelligent real-time alert generation.

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=for-the-badge\&logo=python)
![PyTorch](https://img.shields.io/badge/PyTorch-Deep%20Learning-red?style=for-the-badge\&logo=pytorch)
![YOLOv8](https://img.shields.io/badge/YOLOv8-Object%20Detection-green?style=for-the-badge)
![OpenCV](https://img.shields.io/badge/OpenCV-Computer%20Vision-orange?style=for-the-badge\&logo=opencv)
![Streamlit](https://img.shields.io/badge/Streamlit-Dashboard-ff4b4b?style=for-the-badge\&logo=streamlit)
![CUDA](https://img.shields.io/badge/CUDA-GPU%20Acceleration-76B900?style=for-the-badge\&logo=nvidia)

</div>

---

# 📌 Overview

WildGuard-AI is a research-driven real-time animal monitoring and behavioral analysis system designed for intelligent zoo surveillance and wildlife monitoring.

The system combines:

* Real-time animal detection
* Multi-object tracking
* Temporal action recognition
* Behavioral understanding
* Intelligent alert generation
* Live dashboard monitoring

using modern computer vision and deep learning architectures.

The project is inspired by modern video understanding pipelines used in surveillance AI, autonomous monitoring systems, and wildlife conservation research.

---

# 🌍 Problem Statement

Traditional animal monitoring systems rely heavily on:

* manual observation
* CCTV monitoring
* delayed reporting
* human attention
* limited behavioral analytics

These approaches are:

* time consuming
* error prone
* difficult to scale
* ineffective for continuous monitoring

WildGuard-AI aims to solve these challenges using:

* computer vision
* action recognition
* real-time video intelligence
* automated monitoring pipelines

The system continuously analyzes live video feeds and understands animal movement and behaviors in real time.

---

# 🎯 Project Goals

The system is designed to:

✅ Detect animals in real time

✅ Track individual animals across frames

✅ Recognize animal behaviors from video clips

✅ Identify abnormal activity patterns

✅ Generate intelligent alerts

✅ Visualize analytics through a Streamlit dashboard

✅ Support scalable future deployment

---

# 🧠 Core Features

| Feature               | Description                                       |
| --------------------- | ------------------------------------------------- |
| Real-Time Detection   | Detect elephant, tiger, and deer using YOLOv8     |
| Multi-Object Tracking | Track persistent animal identities                |
| Action Recognition    | Understand behaviors using temporal deep learning |
| Intelligent Alerts    | Detect abnormal or risky activities               |
| Streamlit Dashboard   | Real-time monitoring UI                           |
| GPU Acceleration      | NVIDIA CUDA acceleration support                  |
| Modular Architecture  | Production-style scalable codebase                |
| Dataset Analytics     | Deep dataset understanding pipeline               |
| Video Processing      | Temporal frame sampling and clip generation       |
| Logging System        | Monitoring and experiment tracking                |

---

# 🏗️ System Architecture

```mermaid
flowchart TD
    A[Live Camera Feed] --> B[Frame Extraction]
    B --> C[YOLOv8 Detection]
    C --> D[Multi-Object Tracking]
    D --> E[Clip Buffer Generation]
    E --> F[3D CNN Action Recognition]
    F --> G[Behavior Analysis]
    G --> H[Alert Engine]
    H --> I[Streamlit Dashboard]
```

---

# 🔬 AI Pipeline

```mermaid
flowchart LR
    A[Video Stream] --> B[Frame Sampling]
    B --> C[Object Detection]
    C --> D[Tracking]
    D --> E[Temporal Clips]
    E --> F[Behavior Model]
    F --> G[Predicted Actions]
    G --> H[Alert System]
```

---

# 🧠 Detection Layer

WildGuard-AI uses YOLOv8 for real-time animal detection.

The detector is responsible for:

* locating animals
* generating bounding boxes
* identifying species
* enabling tracking

YOLOv8 was selected because of:

* real-time inference speed
* strong accuracy
* PyTorch integration
* scalable architecture
* ease of deployment

---

# 🎥 Action Recognition Layer

Unlike image classification systems, WildGuard-AI understands behavior from video sequences.

The system processes:

```text
(C, T, H, W)
```

Where:

* C = Channels
* T = Temporal Frames
* H = Height
* W = Width

The behavior recognition pipeline:

```text
Video
 ↓
Frames
 ↓
Temporal Clips
 ↓
3D CNN
 ↓
Behavior Prediction
```

Current behaviors:

* Walking
* Running
* Eating
* Standing
* Fighting

---

# 🔄 Multi-Object Tracking

Tracking is performed using ByteTrack / DeepSORT.

Tracking allows the system to:

* maintain consistent IDs
* follow animal movement
* analyze long-term behavior
* avoid duplicate detections

Example:

```text
Elephant #1
Tiger #2
Deer #3
```

---

# 🚨 Alert Engine

The alert system analyzes:

* inactivity duration
* sudden aggressive movement
* unusual behavior patterns
* abnormal trajectories

Example:

```python
if aggressive_behavior:
    trigger_alert()
```

Future upgrades:

* SMS alerts
* Email notifications
* Mobile alerts
* Edge-device warning systems

---

# 📂 Dataset

## Primary Dataset

Animal Kingdom Dataset:

[https://github.com/sutdcv/Animal-Kingdom](https://github.com/sutdcv/Animal-Kingdom)

The dataset contains:

* 850+ species
* 30K+ video clips
* action recognition annotations
* pose estimation labels
* video grounding tasks

---

# 🐘 Selected Species (MVP)

Initial implementation focuses on:

* Elephant
* Tiger
* Deer

The dataset is filtered to create a lightweight and focused MVP training pipeline.

---

# 📊 Dataset Engineering Pipeline

```mermaid
flowchart TD
    A[Animal Kingdom Dataset] --> B[Annotation Parsing]
    B --> C[Species Filtering]
    C --> D[Frame Extraction]
    D --> E[YOLO Dataset Generation]
    E --> F[Training Pipeline]
```

---

# 🗂️ Project Structure

```text
WildGuard-AI/
│
├── configs/
├── data/
│   ├── raw/
│   ├── processed/
│   ├── interim/
│   └── annotations/
│
├── models/
│
├── notebooks/
│
├── research/
│
├── scripts/
│   ├── 01_explore_dataset.py
│   ├── 02_filter_species.py
│   ├── 03_prepare_detection_data.py
│   ├── 04_train_detector.py
│   ├── 05_evaluate_detector.py
│   ├── 06_prepare_behavior_data.py
│   ├── 07_train_behavior_classifier.py
│   └── 08_run_inference.py
│
├── src/
│   ├── data/
│   ├── detection/
│   ├── tracking/
│   ├── behavior/
│   ├── alerts/
│   ├── dashboard/
│   └── visualization/
│
├── tests/
├── logs/
├── requirements.txt
├── README.md
└── .gitignore
```

---

# ⚙️ Installation

## Clone Repository

```bash
git clone https://github.com/Gokulnaath-N/WildGuard.git
cd WildGuard
```

---

## Create Virtual Environment

```bash
python -m venv venv
```

Activate:

```bash
venv\Scripts\activate
```

---

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# 🚀 Training Pipeline

## Step 1 — Explore Dataset

```bash
python scripts/01_explore_dataset.py
```

---

## Step 2 — Filter Species

```bash
python scripts/02_filter_species.py
```

---

## Step 3 — Prepare YOLO Dataset

```bash
python scripts/03_prepare_detection_data.py
```

---

## Step 4 — Train YOLOv8 Detector

```bash
python scripts/04_train_detector.py
```

---

## Step 5 — Train Behavior Model

```bash
python scripts/07_train_behavior_classifier.py
```

---

# 🎮 Real-Time Inference

Run live monitoring:

```bash
python scripts/08_run_inference.py
```

Pipeline:

```text
Camera Feed
 ↓
Detection
 ↓
Tracking
 ↓
Action Recognition
 ↓
Alert Generation
 ↓
Dashboard Visualization
```

---

# 📈 Streamlit Dashboard

Features:

* live video monitoring
* bounding box visualization
* behavior analytics
* alert history
* detection statistics
* real-time FPS monitoring

Launch:

```bash
streamlit run app.py
```

---

# 🧪 Current Research Focus

Current engineering focus areas:

* Temporal learning
* 3D CNN architectures
* Wildlife action recognition
* Efficient real-time inference
* Multi-object tracking stability
* Behavior anomaly detection

---

# 📊 Performance Metrics

| Component          | Metric              |
| ------------------ | ------------------- |
| YOLOv8 Detection   | mAP                 |
| Tracking           | ID Stability        |
| Action Recognition | Accuracy / mAP      |
| Inference          | FPS                 |
| Alerts             | False Positive Rate |

---

# 🔮 Future Improvements

Planned upgrades:

* Pose estimation
* Transformer-based video models
* TensorRT optimization
* Edge AI deployment
* Cloud deployment
* Mobile alerts
* Audio understanding
* Behavior anomaly prediction
* Multi-camera synchronization

---

# 📚 Research References

## Animal Kingdom Dataset

```bibtex
@InProceedings{Ng_2022_CVPR,
    author    = {Ng, Xun Long and Ong, Kian Eng and Zheng, Qichen and Ni, Yun and Yeo, Si Yong and Liu, Jun},
    title     = {Animal Kingdom: A Large and Diverse Dataset for Animal Behavior Understanding},
    booktitle = {Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
    year      = {2022}
}
```

---

# 🖼️ Demo Placeholders

## Detection Demo

<img src="assets/demo_detection.gif" width="800">

---

## Dashboard Demo

<img src="assets/dashboard.png" width="800">

---

# 🤝 Contributing

Contributions are welcome.

Possible contribution areas:

* model optimization
* new datasets
* tracking improvements
* dashboard enhancements
* deployment pipelines
* behavior analytics

---

# 📜 License

This project is licensed under the MIT License.

---

# ✨ Project Vision

WildGuard-AI aims to evolve into a scalable intelligent wildlife surveillance platform capable of supporting:

* smart zoos
* wildlife conservation
* forest monitoring
* endangered species tracking
* AI-assisted ecological research

---

<div align="center">

### 🧠 Understanding Animal Behavior Through Real-Time Video Intelligence

</div>
