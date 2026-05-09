# Privacy-Preserving Fall Detection System (Frames Only)

## 🎯 Overview
Real-time **frame-based** fall detection using MediaPipe pose (33 keypoints + derived physics features) and RandomForest ML. **No videos stored** - only optional raw frames → keypoints CSV → model.

**Privacy**: Live stick figure display, local edge processing.

## 📋 Pipeline (Error-Free)
```
1. pip install -r requirements.txt
2. python src/collect_data.py  # Collect normal/fall FRAMES
3. python src/extract_keypoints.py  # → dataset.csv (1375 feats)
4. python src/data_augmentation.py  # Balance dataset
5. python src/train_model.py  # → fall_detector.joblib
6. python src/evaluate_model.py  # Metrics + plot
7. python src/detect_fall.py  # LIVE ESP32 stream + alerts
```

## 🔧 Features Fixed/Ensured
- **Frames Only**: collect_data.py → raw_frames/{normal,fall}/*.jpg
- **Feature Consistency**: 132kp +5derived/frame ×10 +5temporal =1375 feats everywhere
- **Paths Linked**: config.py central (DATASET_PATH, MODEL_PATH)
- **Error-Free**: Syntax validated, deps fixed (pygame>playsound), Twilio optional
- **Physics Confirmation**: Velocity/accel thresholds in detect_fall.py

## 📊 Expected Performance (w/ balanced data)
F1 >0.90 fall recall. Augmentation handles sitting/sleeping FP.

## 🚀 Quick Start
```
# Collect ~300 each
python src/collect_data.py  # 1→15s x2 normal, 2→10s x3 fall

# Full pipeline
python src/extract_keypoints.py && python src/data_augmentation.py && python src/train_model.py && python src/evaluate_model.py

# Live
python src/detect_fall.py  # ESP32:81/stream
# Or use the standalone executable:
./fall_detector.exe
```

## ⚙️ Config (config.py)
- `FALL_CONFIDENCE_THRESHOLD=0.8`
- `ESP32_STREAM_URL="http://10.93.194.200/stream"`

## 🔔 Alerts
Sound immediate, SMS/call escalation (Twilio env vars optional).

## 📁 Project Structure
```
fall-detection-project/
├── README.md                    # This file
├── main.py                      # Main executable script
├── fall_detector.exe            # Standalone executable (created with PyInstaller)
├── requirements.txt             # Python dependencies
├── config.py                    # Configuration settings
├── =1.4.0                       # Version file
├── data/                        # Data directory
│   ├── keypoints/
│   │   └── dataset.csv          # Extracted keypoints dataset
│   ├── models/
│   │   └── fall_detector.joblib # Trained ML model
│   └── raw_frames/              # Optional raw frame storage
│       ├── fall/                # Fall frames
│       └── normal/              # Normal activity frames
├── esp32_stream/                # ESP32 camera firmware
│   └── esp32_stream.ino         # Arduino sketch for ESP32-CAM
├── src/                         # Source code
│   ├── alert_manager.py         # Alert system management
│   ├── alert_test.py            # Alert testing utilities
│   ├── collect_data.py          # Data collection from camera
│   ├── data_augmentation.py     # Dataset balancing
│   ├── detect_fall.py           # Real-time fall detection
│   ├── evaluate_model.py        # Model evaluation and metrics
│   ├── extract_keypoints.py     # Keypoint extraction from frames
│   ├── imagesort.py             # Image sorting utilities
│   ├── kaggledataset.py         # Kaggle dataset handling
│   ├── rpi_fall_detection.py    # Raspberry Pi optimized detection
│   ├── run_with_venv.sh         # Training pipeline script
│   ├── train_model.py           # Model training
│   ├── utils.py                 # Utility functions
│   └── __pycache__/             # Python cache
├── .venv/                       # Virtual environment
├── .venv-1/                     # Alternative virtual environment
├── venv/                        # Another virtual environment
└── .vscode/                     # VS Code settings
```

## 🛠️ Hardware Requirements
- ESP32-CAM module for video streaming
- Raspberry Pi or computer for processing
- Camera for data collection

## �️ Standalone Executable
A standalone executable `fall_detector.exe` has been created using PyInstaller. This allows you to run the fall detection system without installing Python or dependencies.

### Creating the Executable
```bash
# Activate virtual environment
source .venv/bin/activate

# Install PyInstaller (if not already installed)
pip install pyinstaller

# Create executable
pyinstaller --onefile --name fall_detector src/detect_fall.py

# The executable will be in dist/fall_detector.exe and copied to project root
```

### Running the Executable
```bash
./fall_detector.exe
```

**Note:** The executable is platform-specific. This Linux executable won't work on Windows. For Windows, build on a Windows machine.

## 🔧 Setup Instructions
1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Configure ESP32:**
   - Upload `esp32_stream/esp32_stream.ino` to ESP32-CAM
   - Update WiFi credentials in the sketch
   - Note the IP address for streaming

3. **Update config.py:**
   - Set `ESP32_STREAM_URL` to your ESP32's IP
   - Adjust thresholds as needed

4. **Collect training data:**
   ```bash
   python src/collect_data.py
   ```

5. **Train the model:**
   ```bash
   python src/extract_keypoints.py
   python src/data_augmentation.py
   python src/train_model.py
   python src/evaluate_model.py
   ```

6. **Run detection:**
   ```bash
   python src/detect_fall.py
   # Or use the main executable:
   ./main.py detect
   ```

## 🎯 Usage
- **Standalone Executable:** `./fall_detector.exe` (no Python installation required)
- For Raspberry Pi deployment: Use `rpi_fall_detection.py`
- For development/testing: Use `detect_fall.py`
- For training pipeline: Use `run_with_venv.sh`
- **Main executable:** `./main.py [command]` (train, detect, collect, evaluate, rpi)

## 📊 Model Details
- **Algorithm:** Random Forest Classifier
- **Features:** 1375 (33 keypoints × 10 frames + derived features)
- **Input:** Sequence of 25 frames
- **Output:** Fall probability (0-1)

## 🔒 Privacy Features
- No video storage
- Local processing only
- Optional frame saving for debugging
- Stick figure visualization

**Fully linked, video-free, error-checked!**
├── config.py
├── data/raw_frames/{normal,fall}/*.jpg  # optional
├── data/keypoints/dataset.csv
├── data/models/fall_detector.joblib
└── requirements.txt
```

**Fully linked, video-free, error-checked!**
