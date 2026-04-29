"""Recalibrate the per-category threshold using the current formula in train.py
without retraining the network weights.
"""
import json
import os
from glob import glob

import numpy as np
import torch
from PIL import Image
from torch.utils.data import DataLoader
from torchvision import transforms

from model import (
    SimpleUNet, add_noise, alpha_hat, IMAGE_SIZE, DEVICE,
    CATEGORIES, MODELS_DIR, weights_path, threshold_path,
)
from train import FlatImageDataset, BATCH_SIZE, DATA_ROOT


def recalibrate(category):
    wp = weights_path(category)
    if not os.path.exists(wp):
        print(f"[{category}] no weights, skipping")
        return

    folder = os.path.join(DATA_ROOT, category)
    files = sorted(glob(os.path.join(folder, "*.png")) + glob(os.path.join(folder, "*.jpg")))
    if not files:
        print(f"[{category}] no images, skipping")
        return

    transform = transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])
    dataset = FlatImageDataset(files, transform)
    dataloader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False, num_workers=2)

    model = SimpleUNet().to(DEVICE)
    model.load_state_dict(torch.load(wp, map_location=DEVICE))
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
            scores.extend(err.view(err.size(0), -1).mean(dim=1).cpu().numpy().tolist())

    arr = np.asarray(scores, dtype=np.float64)
    mean = float(arr.mean())
    std = float(arr.std())
    raw = mean + 1 * std
    threshold = max(raw, 0.2)

    with open(threshold_path(category), "w") as f:
        json.dump({
            "threshold": threshold,
            "raw_threshold": raw,
            "mean": mean,
            "std": std,
            "n": len(arr),
        }, f, indent=2)
    print(f"[{category}] threshold={threshold:.4f}  (raw={raw:.4f}, mean={mean:.4f}, std={std:.4f}, n={len(arr)})")


if __name__ == "__main__":
    for c in CATEGORIES:
        recalibrate(c)
    print("Done.")
