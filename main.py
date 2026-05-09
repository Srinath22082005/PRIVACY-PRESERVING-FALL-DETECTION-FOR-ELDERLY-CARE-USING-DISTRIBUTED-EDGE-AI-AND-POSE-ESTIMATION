#!/usr/bin/env python3
"""
Main executable for Fall Detection System
Usage: python main.py [command]

Commands:
    train     - Run the full training pipeline
    detect    - Run real-time fall detection
    collect   - Collect training data
    evaluate  - Evaluate the trained model
    rpi       - Run Raspberry Pi optimized detection
"""

import sys
import os
import subprocess

def run_command(command):
    """Run a Python script from src/ directory"""
    script_path = os.path.join('src', command + '.py')
    if os.path.exists(script_path):
        subprocess.run([sys.executable, script_path])
    else:
        print(f"Script {script_path} not found")

def main():
    if len(sys.argv) < 2:
        print(__doc__)
        return

    command = sys.argv[1].lower()

    if command == 'train':
        # Run training pipeline
        scripts = ['extract_keypoints', 'data_augmentation', 'train_model', 'evaluate_model']
        for script in scripts:
            print(f"Running {script}...")
            run_command(script)
        print("Training complete!")

    elif command == 'detect':
        run_command('detect_fall')

    elif command == 'collect':
        run_command('collect_data')

    elif command == 'evaluate':
        run_command('evaluate_model')

    elif command == 'rpi':
        run_command('rpi_fall_detection')

    else:
        print(f"Unknown command: {command}")
        print(__doc__)

if __name__ == '__main__':
    main()