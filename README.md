# 👤 Biometric Intelligence System
### AI-Driven Face Tracker & Demographic Analytics Dashboard

This project is a sophisticated, real-time face tracking and unique visitor counter designed to turn raw video streams into high-fidelity biometric data.

> [!IMPORTANT]
> This project is a part of a hackathon run by https://katomaran.com

---

## 📽️ Project Demonstration (LOOM)
**[WATCH THE VIDEO HERE](https://www.loom.com/share/140894e60b38419ebfd613d5d8da7241)**  
*(Watch the live walkthrough explaining the architecture and demonstrating the cinematic dashboard!)*

---

## 🏗️ Application Architecture
The system uses a high-performance, asynchronous pipeline combining multiple AI models to ensure total accuracy.

```mermaid
graph TD
    A[Video Stream] --> B[YOLOv8 Detector]
    B --> C{Face Detected?}
    C -- No --> B
    C -- Yes --> D[InsightFace ArcFace Encoder]
    D --> E[512D Biometric Embedding]
    E --> F[Demographic Intelligence Model]
    F --> G[Gender & Age Estimation]
    G --> H[SQLAlchemy Persistence Manager]
    H --> I[(SQLite Database)]
    I --> J[Flask Analytics Dashboard]
    J --> K[Glassmorphism UI / Chart.js]
```

---

## 🚀 Setup & Installation

### 1. **Prerequisites**
*   Python 3.10+
*   Fast Internet (to download the large models on first run)

### 2. **Install Dependencies**
```bash
pip install -r requirements.txt
```

### 3. **AI Models**
The system will automatically download and verify the following models during its first initialization:
*   **Detector**: `yolov8n-face.pt`
*   **Recognition**: `arcface_mobile.onnx` (InsightFace Mobile)
*   **Demographics**: `genderage.onnx` (Hugging Face community)

### 4. **Run the Tracker**
```bash
python main.py
```

### 5. **View Analytics**
```bash
python web/dashboard.py
```
Open your browser to: **`http://localhost:5000`**

---

## ⚙️ Sample `config.json`
The system is highly configurable. You can adjust the detection threshold, tracking type, and video source here:

```json
{
  "detection": {
    "frame_skip": 2,
    "min_confidence": 0.5,
    "model_path": "yolov8n.pt"
  },
  "recognition": {
    "similarity_threshold": 0.6,
    "model_name": "buffalo_l"
  },
  "tracking": {
    "exit_timeout_frames": 30,
    "headless": true
  },
  "source": {
    "video_path": "data/video_sample1.mp4"
  }
}
```

---

## 🧠 AI Planning & Assumptions
*   **Multi-Model Sync**: We assume that a person’s identity remains stable within a 30-frame exit threshold.
*   **Biometric Stability**: The system uses 512-dimensional embeddings to ensure re-identification even with lighting changes.
*   **Resource Management**: We prioritize CPU execution by using ONNX-Quantized models for demographic analysis.

---

## 📈 Sample Output
*   **Logs**: `logs/events.log` contains time-stamped biometric entries.
*   **Images**: `logs/entries/` stores high-quality crops of every unique visitor.
*   **Database**: `database/visitors.db` holds the analytics for the dashboard.

---
**This project is a part of a hackathon run by https://katomaran.com**
