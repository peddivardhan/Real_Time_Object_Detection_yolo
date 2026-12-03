# Model Checkpoint Inventory

This directory contains the trained weights for object detection and image classification models evaluated in this project.

---

## Directory Hierarchy

```text
models/
├── README.md                           # This inventory & model specification document
├── yolo/                               # Trained lightweight YOLO object detection weights
│   ├── yolo11n_best.pt                 # YOLO11 Nano checkpoint (2.58M params, 6.4 GFLOPs)
│   ├── yolo11s_best.pt                 # YOLO11 Small checkpoint (9.42M params, 21.4 GFLOPs)
│   ├── yolo26n_best.pt                 # YOLO26 Nano checkpoint (2.38M params, 5.3 GFLOPs)
│   └── yolo26s_best.pt                 # YOLO26 Small checkpoint (9.47M params, 20.8 GFLOPs)
└── classification/                     # Trained companion classification model checkpoints
    ├── resnet50/
    │   └── best_resnet50.pt            # ResNet-50 classification checkpoint (91.98% test acc)
    └── mobilevit_xxs/
        └── best_mobilevit_xxs.pt       # MobileViT-XXS classification checkpoint (83.99% val F1)
```

---

## 1. Object Detection Models (`models/yolo/`)

All YOLO models were trained under an identical 30-epoch schedule using AdamW (`lr0=0.001`, batch size 4, seed 42) on the 6-class COCO-derived dataset at $640 \times 640$ resolution.

### Classes
- `0`: `person`
- `1`: `bicycle`
- `2`: `car`
- `3`: `mobile` (COCO `cell phone`)
- `4`: `bus`
- `5`: `motorcycle`

### Checkpoint Specifications & Benchmark Metrics

| Checkpoint Path | Architecture | Size | Parameters | GFLOPs | mAP@50 | mAP@50–95 | Latency (Apple M4) | SHA-256 Checksum |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `models/yolo/yolo11n_best.pt` | YOLO11n | 5.20 MB | 2,583,322 | 6.4 | 0.5381 | 0.3365 | 10.6 ms | `44655e59fbb60e6d16343e851b313f7afeaa85d52427ae0c8c5b6b9c048bd411` |
| `models/yolo/yolo11s_best.pt` | YOLO11s | 18.27 MB | 9,415,122 | 21.4 | 0.5840 | 0.3677 | 15.4 ms | `af920a5a0bf865c3485f8e981423b7f70bb6c767467920713409b3d0b9d741c5` |
| `models/yolo/yolo26n_best.pt` | YOLO26n | 5.12 MB | 2,376,006 | 5.3 | 0.5813 | 0.3684 | 10.8 ms | `2d42b762b4864b8b31ed612632d756ce4a0a480a00202729397e7b9466fef9c5` |
| `models/yolo/yolo26s_best.pt` | YOLO26s | 19.36 MB | 9,467,502 | 20.8 | 0.6270 | 0.4070 | 16.8 ms | `c846decc26cdc33deaa26f9ff66afc7e6a26c4237467bf708d3e4846ee067eda` |

### Loading via Ultralytics API

```python
from ultralytics import YOLO

# Load model
model = YOLO("models/yolo/yolo26s_best.pt")

# Perform inference on an image
results = model.predict(source="results/real_world/images/car.jpg", imgsz=640)
```

---

## 2. Classification Models (`models/classification/`)

Trained on 24,247 cropped bounding box images ($224 \times 224$) extracted from the object detection annotations to classify individual object instances into one of the six categories (`['bicycle', 'bus', 'car', 'mobile', 'motorcycle', 'person']`).

### 2.1 ResNet-50
- **Path:** `models/classification/resnet50/best_resnet50.pt`
- **File Size:** 90.02 MB (94,396,963 bytes)
- **SHA-256 Checksum:** `07758cd5aa3be9aab6c129a2af459060f9c8f4cda7bf3ce1e39c5e2c5beec308`
- **Architecture:** Torchvision ResNet-50 with replaced linear classification head (`fc = nn.Linear(2048, 6)`)
- **Performance:**
  - Best Validation Epoch: **7** (Validation Macro F1: **86.53%**)
  - Test Accuracy: **91.98%** (2,054 / 2,233 test crops correct)
  - Test Macro F1: **86.17%**
  - Test Loss: **0.3131**

#### Loading in PyTorch

```python
import torch
from torchvision import models

checkpoint = torch.load("models/classification/resnet50/best_resnet50.pt", map_location="cpu", weights_only=False)
classes = checkpoint["classes"]

model = models.resnet50(weights=None)
model.fc = torch.nn.Linear(model.fc.in_features, len(classes))
model.load_state_dict(checkpoint["model_state_dict"])
model.eval()
```

### 2.2 MobileViT-XXS
- **Path:** `models/classification/mobilevit_xxs/best_mobilevit_xxs.pt`
- **File Size:** 3.77 MB (3,949,232 bytes)
- **SHA-256 Checksum:** `bed7f087c7367fb826009bb665747a0536c3cf917733cb4aa568905b6d477bfb`
- **Architecture:** Lightweight Vision Transformer / MobileNet hybrid
- **Performance:**
  - Best Validation Epoch: **8**
  - Best Validation Macro F1: **83.99%**
  - Image Input Resolution: $224 \times 224$

