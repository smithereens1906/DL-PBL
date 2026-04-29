"""Train a SimpleUNet on a single MVTec AD category (only the train/good images),
then calibrate threshold = mean + 2*std over the training scores.

Usage:
    python train.py <category>      # train one category
    python train.py --all           # train all 15 categories sequentially
"""
import json
import os
import sys
import time
from glob import glob

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from PIL import Image
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms

from model import (
    SimpleUNet, add_noise, alpha_hat, IMAGE_SIZE, DEVICE,
    CATEGORIES, MODELS_DIR, weights_path, threshold_path,
)

BATCH_SIZE = 16
EPOCHS = 30
LR = 1e-4
DATA_ROOT = "data"

PROGRESS_PATH = ".training_progress.json"


def log(category, msg):
    line = f"[{category}] {msg}"
    print(line, flush=True)
    with open("train_log.txt", "a") as f:
        f.write(line + "\n")


class FlatImageDataset(Dataset):
    def __init__(self, files, transform):
        self.files = files
        self.transform = transform

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        img = Image.open(self.files[i]).convert("RGB")
        return self.transform(img), 0


def write_progress(category, status, **extra):
    state = {}
    if os.path.exists(PROGRESS_PATH):
        try:
            with open(PROGRESS_PATH) as f:
                state = json.load(f)
        except Exception:
            state = {}
    entry = state.get(category, {})
    entry["status"] = status
    entry.update(extra)
    state[category] = entry
    with open(PROGRESS_PATH + ".tmp", "w") as f:
        json.dump(state, f, indent=2)
    os.replace(PROGRESS_PATH + ".tmp", PROGRESS_PATH)


def train_category(category):
    os.makedirs(MODELS_DIR, exist_ok=True)
    folder = os.path.join(DATA_ROOT, category)
    files = sorted(glob(os.path.join(folder, "*.png")) + glob(os.path.join(folder, "*.jpg")))
    if not files:
        log(category, f"No images found in {folder}, skipping.")
        write_progress(category, "skipped", reason="no_images")
        return

    log(category, f"Starting training on {len(files)} images, {EPOCHS} epochs")
    write_progress(category, "training", epoch=0, total_epochs=EPOCHS, n_images=len(files))

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    dataset = FlatImageDataset(files, transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=2)

    model = SimpleUNet().to(DEVICE)
    optimizer = optim.Adam(model.parameters(), lr=LR)
    criterion = nn.MSELoss()

    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        n_batches = 0
        t0 = time.time()
        for images, _ in dataloader:
            images = images.to(DEVICE)
            t = torch.randint(0, 200, (images.size(0),), device=DEVICE)
            noisy, noise = add_noise(images, t)
            pred = model(noisy)
            loss = criterion(pred, noise)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            n_batches += 1
        elapsed = time.time() - t0
        avg_loss = total_loss / max(n_batches, 1)
        log(category, f"Epoch [{epoch+1}/{EPOCHS}]  loss={avg_loss:.4f}  ({elapsed:.0f}s)")

        wp = weights_path(category)
        torch.save(model.state_dict(), wp + ".tmp")
        os.replace(wp + ".tmp", wp)
        write_progress(category, "training", epoch=epoch + 1, total_epochs=EPOCHS,
                       n_images=len(files), loss=round(avg_loss, 4))

    log(category, "Training complete. Calibrating threshold...")
    write_progress(category, "calibrating", epoch=EPOCHS, total_epochs=EPOCHS, n_images=len(files))

    model.eval()
    scores = []
    with torch.no_grad():
        for images, _ in dataloader:
            images = images.to(DEVICE)
            t = torch.randint(0, 200, (images.size(0),), device=DEVICE)
            noisy, _ = add_noise(images, t)
            pred = model(noisy)
            alpha = alpha_hat[t][:, None, None, None]
            recon = (noisy - torch.sqrt(1 - alpha) * pred) / torch.sqrt(alpha)
            err = torch.abs(images - recon)
            batch_scores = err.view(err.size(0), -1).mean(dim=1)
            scores.extend(batch_scores.cpu().numpy().tolist())

    arr = np.asarray(scores, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std())
    raw_threshold = mean + 1 * std
    threshold = max(raw_threshold, 0.2)

    with open(threshold_path(category), "w") as f:
        json.dump({
            "threshold": threshold,
            "raw_threshold": raw_threshold,
            "mean": mean,
            "std": std,
            "n": len(arr),
        }, f, indent=2)

    log(category, f"Threshold: {threshold:.6f}  (mean={mean:.6f}, std={std:.6f}, n={len(arr)})")
    write_progress(category, "done", epoch=EPOCHS, total_epochs=EPOCHS,
                   n_images=len(files), threshold=threshold)


def main():
    open("train_log.txt", "a").close()
    if len(sys.argv) < 2:
        print("Usage: python train.py <category>|--all")
        sys.exit(1)

    arg = sys.argv[1]
    if arg == "--all":
        for c in CATEGORIES:
            try:
                train_category(c)
            except Exception as e:
                log(c, f"FAILED: {e}")
                write_progress(c, "failed", error=str(e))
    else:
        if arg not in CATEGORIES:
            print(f"Unknown category: {arg}. Choose from: {CATEGORIES}")
            sys.exit(1)
        train_category(arg)


if __name__ == "__main__":
    main()
