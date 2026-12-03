from pathlib import Path
import json
import time

import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

ROOT = Path(".")
DEVICE = torch.device("mps" if torch.backends.mps.is_available() else "cpu")
IMAGE_SIZE = 224
WARMUP = 20
ITERATIONS = 100

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    ),
])

def synchronize():
    if DEVICE.type == "mps":
        torch.mps.synchronize()

def benchmark(name, checkpoint_path, architecture):
    print(f"\n--- {name} ---")

    checkpoint = torch.load(
        checkpoint_path, map_location="cpu", weights_only=False
    )
    classes = checkpoint["classes"]
    model = architecture(len(classes))

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval().to(DEVICE)

    params = sum(p.numel() for p in model.parameters())
    checkpoint_mb = Path(checkpoint_path).stat().st_size / (1024 * 1024)

    # Synthetic input measures model latency, not image loading/preprocessing.
    sample = torch.rand(1, 3, IMAGE_SIZE, IMAGE_SIZE)
    sample = transforms.Normalize(
        [0.485, 0.456, 0.406],
        [0.229, 0.224, 0.225]
    )(sample).to(DEVICE)

    with torch.inference_mode():
        for _ in range(WARMUP):
            model(sample)
        synchronize()

        start = time.perf_counter()
        for _ in range(ITERATIONS):
            model(sample)
        synchronize()
        elapsed = time.perf_counter() - start

    ms = elapsed * 1000 / ITERATIONS

    print(f"Device: {DEVICE}")
    print(f"Classes: {classes}")
    print(f"Parameters: {params:,} ({params / 1e6:.3f}M)")
    print(f"Checkpoint size: {checkpoint_mb:.2f} MB")
    print(f"Mean batch-1 model inference: {ms:.2f} ms/image")
    print(f"Approximate model-only throughput: {1000 / ms:.2f} images/sec")

    return {
        "model": name,
        "device": str(DEVICE),
        "parameters": params,
        "checkpoint_mb": round(checkpoint_mb, 2),
        "image_size": IMAGE_SIZE,
        "warmup_iterations": WARMUP,
        "benchmark_iterations": ITERATIONS,
        "batch1_inference_ms": round(ms, 3),
        "model_only_images_per_second": round(1000 / ms, 2),
    }

def make_resnet(num_classes):
    model = models.resnet50(weights=None)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model

def make_mobilevit(num_classes):
    import sys
    sys.path.insert(0, str(ROOT))
    from classifier_experiments.mobilevit_xxs.model import MobileViT_XXS
    return MobileViT_XXS(num_classes=num_classes)

results = []

results.append(benchmark(
    "ResNet-50",
    "models/classification/resnet50/best_resnet50.pt",
    make_resnet,
))

try:
    results.append(benchmark(
        "MobileViT-XXS",
        "models/classification/mobilevit_xxs/best_mobilevit_xxs.pt",
        make_mobilevit,
    ))
except Exception as e:
    print("\nMobileViT benchmark could not complete:", repr(e))
    print("Its saved architecture may differ from torchvision's default.")

output = Path("classifier_experiments/classifier_benchmark.json")
output.write_text(json.dumps(results, indent=2), encoding="utf-8")
print(f"\nResults saved to: {output}")
