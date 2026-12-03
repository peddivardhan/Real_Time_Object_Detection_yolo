from pathlib import Path
import json
import random
import time

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from torchvision import datasets, transforms, models
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score

ROOT = Path("classifier_experiments")
DATA = ROOT / "shared_dataset" / "crops"
OUT = ROOT / "resnet50"
OUT.mkdir(parents=True, exist_ok=True)

SEED = 42
BATCH_SIZE = 16
EPOCHS = 8
PATIENCE = 3
IMAGE_SIZE = 224
NUM_WORKERS = 0

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
device = torch.device("cpu")

train_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.10),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])
eval_tf = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

train_ds = datasets.ImageFolder(DATA / "train", transform=train_tf)
val_ds = datasets.ImageFolder(DATA / "val", transform=eval_tf)
test_ds = datasets.ImageFolder(DATA / "test", transform=eval_tf)

classes = train_ds.classes
if val_ds.classes != classes or test_ds.classes != classes:
    raise RuntimeError("Class folders differ between train, val, and test.")

print("Classes:", classes)
print("Dataset sizes:", len(train_ds), len(val_ds), len(test_ds))
print("Device:", device)

counts = np.bincount(train_ds.targets, minlength=len(classes))
weights = [1.0 / max(counts[label], 1) for label in train_ds.targets]
sampler = WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)

train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, sampler=sampler,
    num_workers=NUM_WORKERS
)
val_loader = DataLoader(
    val_ds, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=NUM_WORKERS
)
test_loader = DataLoader(
    test_ds, batch_size=BATCH_SIZE, shuffle=False,
    num_workers=NUM_WORKERS
)

try:
    model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
    print("Loaded pretrained ResNet-50 weights.")
except Exception as e:
    print("Could not download pretrained weights:", e)
    print("Using randomly initialized ResNet-50.")
    model = models.resnet50(weights=None)

model.fc = nn.Linear(model.fc.in_features, len(classes))
model = model.to(device)

criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.AdamW(model.parameters(), lr=0.0001, weight_decay=0.0001)
scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
    optimizer, mode="max", factor=0.5, patience=1
)

best_f1 = -1.0
best_epoch = 0
wait = 0
history = []
best_path = OUT / "best_resnet50.pt"
start = time.time()

def run_eval(loader, collect=False):
    model.eval()
    y_true, y_pred = [], []
    loss_sum, seen = 0.0, 0

    with torch.no_grad():
        for images, labels in loader:
            images, labels = images.to(device), labels.to(device)
            outputs = model(images)
            loss = criterion(outputs, labels)
            preds = outputs.argmax(dim=1)

            loss_sum += loss.item() * labels.size(0)
            seen += labels.size(0)
            y_true.extend(labels.cpu().tolist())
            y_pred.extend(preds.cpu().tolist())

    return (
        loss_sum / max(seen, 1),
        accuracy_score(y_true, y_pred),
        f1_score(y_true, y_pred, average="macro", zero_division=0),
        y_true, y_pred
    )

for epoch in range(1, EPOCHS + 1):
    model.train()
    running_loss, seen = 0.0, 0
    epoch_start = time.time()

    for step, (images, labels) in enumerate(train_loader, 1):
        images, labels = images.to(device), labels.to(device)
        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        running_loss += loss.item() * labels.size(0)
        seen += labels.size(0)

        if step % 100 == 0:
            print(f"Epoch {epoch}/{EPOCHS} | batch {step}/{len(train_loader)}")

    train_loss = running_loss / max(seen, 1)
    val_loss, val_acc, val_f1, _, _ = run_eval(val_loader)
    scheduler.step(val_f1)

    row = {
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_accuracy": val_acc,
        "val_macro_f1": val_f1,
        "seconds": time.time() - epoch_start,
    }
    history.append(row)
    print(json.dumps(row))

    if val_f1 > best_f1:
        best_f1, best_epoch, wait = val_f1, epoch, 0
        torch.save({
            "model_state_dict": model.state_dict(),
            "classes": classes,
            "image_size": IMAGE_SIZE,
            "epoch": epoch,
            "val_macro_f1": val_f1,
        }, best_path)
    else:
        wait += 1
        if wait >= PATIENCE:
            print("Early stopping.")
            break

(OUT / "training_history.json").write_text(
    json.dumps(history, indent=2), encoding="utf-8"
)

checkpoint = torch.load(best_path, map_location=device)
model.load_state_dict(checkpoint["model_state_dict"])

test_loss, test_acc, test_f1, y_true, y_pred = run_eval(test_loader)

report = classification_report(
    y_true, y_pred, labels=list(range(len(classes))),
    target_names=classes, output_dict=True, zero_division=0
)
result = {
    "model": "ResNet-50",
    "device": str(device),
    "classes": classes,
    "train_images": len(train_ds),
    "validation_images": len(val_ds),
    "test_images": len(test_ds),
    "best_epoch": best_epoch,
    "best_validation_macro_f1": best_f1,
    "test_loss": test_loss,
    "test_accuracy": test_acc,
    "test_macro_f1": test_f1,
    "classification_report": report,
    "confusion_matrix": confusion_matrix(
        y_true, y_pred, labels=list(range(len(classes)))
    ).tolist(),
    "elapsed_seconds": time.time() - start,
}
(OUT / "test_metrics.json").write_text(
    json.dumps(result, indent=2), encoding="utf-8"
)
print("\nFINAL TEST RESULTS")
print(json.dumps({
    k: result[k] for k in [
        "test_accuracy", "test_macro_f1", "test_loss", "best_epoch"
    ]
}, indent=2))
print("Detailed metrics:", OUT / "test_metrics.json")
print("Best checkpoint:", best_path)
