#!/usr/bin/env bash
set -e

# Build a Linux standalone executable for the fall detector.
# Run this on the Raspberry Pi or in a Linux environment with the same architecture.

cd "$(dirname "$0")"

if [ -z "$VIRTUAL_ENV" ]; then
  echo "Activate your virtual environment first, for example: source .venv/bin/activate"
  exit 1
fi

python -m pip install --upgrade pyinstaller
python -m pyinstaller --onefile --name fall_detector src/detect_fall.py
chmod +x dist/fall_detector
cp dist/fall_detector .
echo "✅ Built: $(pwd)/fall_detector"
