#!/bin/bash
cd /home/srinath/Downloads/fall-detection-project
source venv/bin/activate
python src/extract_keypoints.py
python src/train_model.py
echo "✅ Training complete. Test with: python src/detect_fall.py"

