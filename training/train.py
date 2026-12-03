#!/usr/bin/env python3
"""
YOLO Training Entrypoint.
Delegates to training/train_model.py.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from training.train_model import main

if __name__ == "__main__":
    main()

