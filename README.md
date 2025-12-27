# MobilityAI 🏥

[![Python](https://img.shields.io/badge/Python-3.10-blue?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-FF4B4B?style=for-the-badge&logo=Streamlit&logoColor=white)](https://streamlit.io/)
[![MediaPipe](https://img.shields.io/badge/MediaPipe-00B0FF?style=for-the-badge&logo=google&logoColor=white)](https://google.github.io/mediapipe/)
[![OpenCV](https://img.shields.io/badge/OpenCV-5C3EE8?style=for-the-badge&logo=opencv&logoColor=white)](https://opencv.org/)

**MobilityAI** is a computer vision-based rehabilitation assistant that democratizes access to physical therapy. It uses real-time pose estimation to track patient movement, measure Range of Motion (ROM), and provide instant feedback against doctor-prescribed goals.

---

## 🧐 The Problem
Physical therapy compliance is low because patients lack feedback at home.
* "Am I bending my knee far enough?"
* "Is my form correct?"
* "How do I track progress over weeks?"

Existing solutions require expensive wearable sensors or in-person visits ($100+/hr).

## 💡 The Solution
MobilityAI turns any laptop webcam into a goniometer (angle measurer).
* **Zero Hardware:** Works on standard webcams.
* **Privacy First:** All processing happens locally on the device; no video is sent to the cloud.
* **Real-Time Feedback:** Visual cues (Green/Red) guide the patient instantly.

---

## ⚙️ Technical Architecture

### 1. Pose Estimation Engine
Built on **Google MediaPipe**, the system detects 33 3D skeletal landmarks at 30+ FPS. It filters for specific keypoints (Hip, Knee, Ankle, Shoulder, Elbow) based on visibility confidence scores (>0.6) to prevent noise.

### 2. Geometric Logic Layer
The core math engine calculates vector angles to determine Range of Motion (ROM):
* **Knee Flexion:** Calculates the inverse angle of the hip-knee-ankle vector to map 0° (straight) to 160° (fully bent).
* **Shoulder Abduction:** Measures the elevation angle of the humerus relative to the torso vertical axis.
* **Smoothing Algorithms:** Implements a `deque` based moving average filter (window size = 5 frames) to eliminate jitter and provide stable medical-grade readings.

### 3. Frontend & State Management
* **Streamlit & WebRTC:** Handles the asynchronous video stream processing in a separate thread to ensure the UI remains responsive.
* **Session Persistence:** Utilizes `st.session_state` to retain medical metrics across UI re-renders and generate post-session reports.

---

## 🚀 How to Run Locally

### Prerequisites
* Python 3.10 or 3.11 (Recommended)
* A webcam

### Installation
1.  **Clone the repo**
    ```bash
    git clone [https://github.com/a1nss/mobility-ai.git](https://github.com/YOUR_USERNAME/mobility-ai.git)
    cd mobility-ai
    ```

2.  **Create a Virtual Environment**
    ```bash
    python -m venv venv
    source venv/bin/activate  # On Windows: venv\Scripts\activate
    ```

3.  **Install Dependencies**
    ```bash
    pip install -r requirements.txt
    ```

4.  **Run the App**
    ```bash
    streamlit run app.py
    ```

---

## 📊 Features

* **Multi-Modal Tracking:** Supports Left/Right side switching and multiple exercises (Knee, Shoulder).
* **Medical Dashboard:** High-contrast HUD overlay designed for visibility in various lighting conditions.
* **Gamified Feedback:** Visual gauges and color-coded skeletons provide dopamine-driven reinforcement for patients.
* **Automated Reporting:** Generates a session summary with Max ROM trends and success metrics.

---

## 🛡️ License
Distributed under the MIT License. See `LICENSE` for more information.

---

