# Classifier Experiments: ResNet-50 & MobileViT-XXS

This folder contains the training, benchmarking, and evaluation pipelines for the image classification comparative experiments.

## Directory Layout

```text
classifier_experiments/
├── README.md                          # This documentation file
├── benchmark_classifiers.py           # Benchmark latency, throughput, and parameter efficiency
├── classifier_benchmark.json          # Empirical benchmark results on Apple Silicon MPS
├── dataset_split_counts.json          # Machine-readable per-class image counts across splits
├── dataset_split_counts.csv           # Tabular per-class count summary (train/val/test/total)
├── resnet50/
│   ├── train_resnet50.py              # ResNet-50 training script with AdamW & WeightedRandomSampler
│   ├── training_history.json          # Per-epoch training & validation loss/F1 logs
│   └── test_metrics.json              # Evaluated metrics on held-out test crops (accuracy, F1, report)
├── mobilevit_xxs/
│   ├── model.py                       # Pure PyTorch MobileViT-XXS architecture implementation
│   └── test_metrics.json              # Evaluated test metrics for MobileViT-XXS
└── shared_dataset/
    ├── crops/                         # 24,247 cropped bounding-box images (224x224)
    │   ├── train/                     # 19,572 crops (bicycle, bus, car, mobile, motorcycle, person)
    │   ├── val/                       # 2,442 crops
    │   └── test/                      # 2,233 crops
    └── coco_source/                   # Original full-scene COCO images and annotation JSONs
        ├── images/                    # 3,000 full-scene images (train: 2400, val: 300, test: 300)
        └── annotations/               # COCO instances, keypoints, and captions JSON files
```

## Checkpoint Locations

The trained model weights are organized in the central model directory:
- ResNet-50 Checkpoint: `models/classification/resnet50/best_resnet50.pt` (90.02 MB, 23.52M parameters)
- MobileViT-XXS Checkpoint: `models/classification/mobilevit_xxs/best_mobilevit_xxs.pt` (3.77 MB, 0.95M parameters)

## Quick Commands

### 1. Run Classification Benchmarking
```bash
python classifier_experiments/benchmark_classifiers.py
```

### 2. Verify Dataset Split Counts
```bash
python -c "
import json
with open('classifier_experiments/dataset_split_counts.json') as f:
    print(json.dumps(json.load(f), indent=2))
"
```

### 3. Detailed Documentation & Academic Citations
See [`docs/classification_audit_and_provenance.md`](../docs/classification_audit_and_provenance.md) for full audit reports, class balance analyses, and LaTeX/BibTeX citation entries.

