# AEGIS-EYE: Black Balloon Detector

This repository contains the trained model and the testing environment for the **AEGIS-EYE Black Balloon Detector**.

## 🚀 How to Run the Testing Environment

A dedicated Web UI (using Gradio) has been created to easily test the trained AI model. You can upload images or videos and visually check the model's accuracy.

### 1. Install Dependencies
Before running, make sure you have the required packages installed:
```bash
pip install gradio ultralytics opencv-python numpy
```

### 2. Run the App
To start the testing environment, run:
```bash
python app_test_env.py
```
After running this command, a **Local URL** (e.g., `http://127.0.0.1:7860`) will appear in your terminal. Open that link in your browser to access the Web UI.

### Features Included:
- **Test on Image:** Upload an image and see how many black balloons are detected, along with their coordinates and confidence scores.
- **Test on Video:** Upload a video to see real-time detection frame-by-frame.
- **Adjustable Confidence:** Change the threshold slider to make the model more or less strict.

## 📂 Repository Contents

- `app_test_env.py` — The interactive web testing environment code.
- `models/` — Contains the trained YOLO model (`exp_001_best.pt`) optimized for detecting black balloons.
- `README.md` — Instructions on how to use the test environment.

---
**Note:** The training pipeline code (`train_black_balloon.py`) is excluded from this repository for security/privacy.
