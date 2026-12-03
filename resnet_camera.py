#!/usr/bin/env python3
"""
ResNet-50 Real-Time Camera Classification Entrypoint.
Delegates to inference/resnet_camera.py for cross-platform execution.
"""
import sys
from pathlib import Path

# Ensure project root is in sys.path
ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from inference.resnet_camera import main

if __name__ == "__main__":
    main()
