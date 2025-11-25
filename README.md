# YOLOv5 + DeepSORT Object Detection and Tracking System

## 📋 Project Overview

This project is an intelligent video analysis system based on deep learning, integrating YOLOv5 object detection algorithm and DeepSORT multi-object tracking algorithm. It provides a complete graphical user interface (GUI) that supports real-time object detection, tracking, and video analysis functions.

### 🎯 Core Features

- **Object Detection**: Based on YOLOv5 algorithm, supporting detection of person, car, truck and other target categories
- **Multi-Object Tracking**: Integrated DeepSORT algorithm for stable target tracking
- **Graphical Interface**: Modern user interface based on PyQt5, simple and intuitive to operate
- **GPU Acceleration**: Supports CUDA acceleration, significantly improving processing speed
- **Parameter Configuration**: Flexible adjustment of detection thresholds, IOU thresholds and other parameters
- **Progress Display**: Real-time display of processing progress and status information
- **Result Preview**: Direct preview of output video after detection is completed

## 🏗️ System Architecture

### Technology Stack

| Component               | Technology | Version     |
| ----------------------- | ---------- | ----------- |
| Object Detection        | YOLOv5     | v5.0+       |
| Object Tracking         | DeepSORT   | Latest      |
| Deep Learning Framework | PyTorch    | 2.5.1+cu121 |
| GUI Framework           | PyQt5      | 5.15.11     |
| Image Processing        | OpenCV     | 4.8+        |
| Development Language    | Python     | 3.7+        |

### System Architecture Diagram

```
┌─────────────────────────────────────────────────────────────┐
│                    User Interface Layer (PyQt5)          │
├─────────────────────────────────────────────────────────────┤
│                    Business Logic Layer                    │
│  ┌─────────────┬─────────────┬─────────────┬─────────────┐ │
│  │  Video Proc │ Model Mgmt  │  Parameter  │  Display    │ │
│  │             │             │  Config     │  Results    │ │
│  └─────────────┴─────────────┴─────────────┴─────────────┘ │
├─────────────────────────────────────────────────────────────┤
│                    Algorithm Core Layer                    │
│  ┌──────────────────────┬────────────────────────────────┐ │
│  │    YOLOv5 Detector    │      DeepSORT Tracker           │ │
│  └──────────────────────┴────────────────────────────────┘ │
├─────────────────────────────────────────────────────────────┤
│                    Foundation Layer                        │
│  ┌─────────────┬─────────────┬─────────────┬─────────────┐ │
│  │   PyTorch   │   OpenCV    │   NumPy     │   Utils     │ │
│  └─────────────┴─────────────┴─────────────┴─────────────┘ │
└─────────────────────────────────────────────────────────────┘
```

## 📁 Project Structure

```
Yolov5-Deepsort-main/
├── 📄 AIDetector_pytorch.py   # Core detector implementation
├── 📄 demo.py                 # Original demo script
├── 📄 main_gui.py             # GUI main interface
├── 📄 launch_gui.py           # GUI launcher
├── 📄 traffic_analyzer.py     # Tracker implementation
├── 📄 requirements.txt        # Project dependencies
├── 📄 README.md               # This file
├── 🎬 video.mp4               # Sample video
├── 🎬 result.mp4              # Detection result example
├── 📊 output.mp4              # Output with tracking results
├── 🗂️  models/                # YOLOv5 model definitions
├── 🗂️  utils/                 # Utility functions
├── 🗂️  deep_sort/             # DeepSORT algorithm
├── 🗂️  weights/               # Model weight files
├── 🗂️  venv/                  # Python virtual environment
└── 🗂️  venv_gpu/              # GPU environment
```

## 🚀 Quick Start

### Environment Requirements

- Python 3.7+
- CUDA 12.1+ (Optional, for GPU acceleration)
- 8GB+ RAM
- 2GB+ Available disk space

### Installation Steps

1. **Clone Project**

```bash
git clone <project_address>
cd Yolov5-Deepsort-main
```

2. **Create Virtual Environment**

```bash
# Create GPU environment
python -m venv venv_gpu

# Activate environment
.\venv_gpu\Scripts\activate  # Windows
```

3. **Install Dependencies**

```bash
# Install PyTorch (GPU version)
pip install torch==2.5.1+cu121 torchvision==0.20.1+cu121 -f https://download.pytorch.org/whl/torch_stable.html

# Install other dependencies
pip install -r requirements.txt
pip install PyQt5
```

4. **Run Program**

```bash
# Start GUI interface
python launch_gui.py

# Or use test script
python main_gui.py
```

## 🎮 Usage Instructions

### GUI Interface Operation

1. **Start Program**

   - Run `launch_gui.py` to start the graphical interface
   - The program will automatically check environment configuration
2. **Select Video**

   - Click "Select Video" button
   - Supports common formats like MP4, AVI, MOV
3. **Select Model**

   - Click "Select Model" button
   - Supports different scale models: yolov5s, yolov5m, yolov5l, yolov5x
4. **Configure Parameters**

   - **Confidence Threshold**: 0.0-1.0, recommended 0.3-0.5
   - **IOU Threshold**: 0.0-1.0, recommended 0.4-0.6
   - **Detection Categories**: Can select person, car, truck, etc.
5. **Start Detection**

   - Click "Start Detection" button
   - View processing progress in real-time
   - Results are automatically saved after detection completes
6. **Preview Results**

   - Click "Preview Results" to view detected video
   - Supports play, pause, progress adjustment

### Command Line Usage

```bash
# Basic detection
python demo.py

# Use test script to verify functions
python test_gui.py
```

## ⚙️ Core Algorithms

### YOLOv5 Object Detection

YOLOv5 is currently one of the most advanced object detection algorithms with the following characteristics:

- **High Precision**: Achieves 50%+ mAP on COCO dataset
- **High Speed**: Real-time processing, 60+ FPS with GPU acceleration
- **Small Object Detection**: Optimized anchor design, improved small object detection capability
- **Multi-scale Detection**: Supports accurate detection of different sized targets

**Supported Detection Categories:**

- person (pedestrian)
- car (automobile)
- truck (truck)
- bicycle (bicycle)
- motorcycle (motorcycle)
- bus (bus)
- And 80 COCO categories

### DeepSORT Multi-Object Tracking

The DeepSORT algorithm adds deep learning features based on SORT, including:

- **Identity Preservation**: Effectively handles target occlusion and crossing
- **Trajectory Smoothing**: Reduces ID switching, maintains tracking continuity
- **Appearance Features**: Combines appearance information to improve tracking stability
- **Real-time Processing**: Efficient algorithm design, supports real-time tracking

## 📊 Performance Metrics

### Detection Performance

| Model   | Precision (mAP) | Speed (FPS) | Model Size |
| ------- | --------------- | ----------- | ---------- |
| yolov5s | 37.4%           | 60+         | 14MB       |
| yolov5m | 45.4%           | 40+         | 42MB       |
| yolov5l | 49.0%           | 25+         | 97MB       |
| yolov5x | 50.7%           | 15+         | 177MB      |

### System Performance

- **Processing Speed**: Depends on hardware configuration and video resolution
- **GPU Acceleration**: Supports NVIDIA CUDA, 3-5x speed improvement
- **Memory Usage**: About 2-4GB (depending on model size)
- **Disk Space**: Model files + temporary files about 1-2GB

## 🔧 Configuration Instructions

### Model Configuration

Model files are stored in the `weights/` directory:

```
weights/
├── yolov5s.pt    # Lightweight model, fast speed
├── yolov5m.pt    # Balanced model
├── yolov5l.pt    # High precision model
└── yolov5x.pt    # Highest precision model
```

### Parameter Tuning

**Detection Parameter Suggestions:**

- **Confidence Threshold**: 0.3-0.5 (balance precision and recall)
- **IOU Threshold**: 0.4-0.6 (control NMS strength)
- **Input Size**: 640 (default, balance speed and precision)

**Tracking Parameters:**

- **Max Age**: 30 frames (maximum retention time for lost targets)
- **Min Hits**: 3 times (minimum detection times for target confirmation)
- **IOU Threshold**: 0.3 (matching threshold)

## 🐛 Common Issues

### Q1: What if CUDA is not available?

**Solution:**

1. Check if NVIDIA driver is properly installed
2. Install CUDA Toolkit 12.1+
3. Reinstall PyTorch GPU version
4. The program will automatically fall back to CPU mode

### Q2: What if detection speed is slow?

**Optimization Suggestions:**

1. Use yolov5s lightweight model
2. Reduce input resolution
3. Increase confidence threshold to reduce detection boxes
4. Ensure GPU acceleration is enabled

### Q3: What if tracking performance is poor?

**Tuning Suggestions:**

1. Adjust detection parameters to improve detection accuracy
2. Optimize tracking parameters (max age, IOU threshold)
3. Ensure good video quality with clear and visible targets
4. Consider using higher precision YOLOv5 models

### Q4: How to handle program crashes?

**Troubleshooting Steps:**

1. Check if system memory is sufficient
2. Confirm video file format is correct
3. Verify model file integrity
4. View error logs to locate the issue

## 📈 Extended Features

### Future Plans

1. **More Algorithm Support**

   - Latest algorithms like YOLOv8, YOLO-NAS
   - Tracking algorithms like ByteTrack, OC-SORT
2. **Feature Enhancements**

   - Real-time camera detection
   - Batch video processing
   - Detection result export
   - Custom category training
3. **Interface Optimization**

   - Multi-language support
   - Theme switching
   - Advanced parameter panel
   - Result statistical analysis
4. **Performance Improvements**

   - TensorRT acceleration
   - Model quantization compression
   - Multi-GPU parallel processing

## 🤝 Contribution Guide

Welcome to submit Issues and Pull Requests to improve the project!

### Development Environment Setup

1. Fork the project to your personal repository
2. Create a feature branch
3. Submit code changes
4. Create a Pull Request

### Code Standards

- Follow PEP 8 Python coding standards
- Add necessary comments and documentation
- Ensure code passes tests
- Update relevant documentation

## 📄 License

This project uses the MIT License, see the [LICENSE](LICENSE) file for details.

---

**⭐ If this project is helpful to you, please Star to support!**
