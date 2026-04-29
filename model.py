import json
import os

import torch
import torch.nn as nn

IMAGE_SIZE = 64
TIMESTEPS = 1000
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

MODELS_DIR = "models"
DEFAULT_THRESHOLD = 0.35

CATEGORIES = [
    "bottle", "cable", "capsule", "carpet", "grid", "hazelnut", "leather",
    "metal_nut", "pill", "screw", "tile", "toothbrush", "transistor",
    "wood", "zipper",
]


class SimpleUNet(nn.Module):
    def __init__(self):
        super(SimpleUNet, self).__init__()

        self.down1 = nn.Sequential(
            nn.Conv2d(3, 64, 3, padding=1),
            nn.ReLU()
        )

        self.down2 = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, padding=1),
            nn.ReLU()
        )

        self.up1 = nn.Sequential(
            nn.ConvTranspose2d(128, 64, 2, stride=2),
            nn.ReLU()
        )

        self.final = nn.Conv2d(64, 3, 1)

    def forward(self, x):
        x1 = self.down1(x)
        x2 = self.down2(x1)
        x3 = self.up1(x2)
        x3 = x3 + x1
        return self.final(x3)


betas = torch.linspace(1e-4, 0.02, TIMESTEPS).to(DEVICE)
alphas = 1. - betas
alpha_hat = torch.cumprod(alphas, dim=0)


def add_noise(x, t):
    noise = torch.randn_like(x)
    sqrt_alpha_hat = torch.sqrt(alpha_hat[t])[:, None, None, None]
    sqrt_one_minus_alpha_hat = torch.sqrt(1 - alpha_hat[t])[:, None, None, None]
    return sqrt_alpha_hat * x + sqrt_one_minus_alpha_hat * noise, noise


def weights_path(category):
    return os.path.join(MODELS_DIR, f"{category}_model.pth")


def threshold_path(category):
    return os.path.join(MODELS_DIR, f"{category}_threshold.json")


_cache = {}


def _load_threshold(category):
    p = threshold_path(category)
    if not os.path.exists(p):
        return DEFAULT_THRESHOLD, None
    try:
        with open(p) as f:
            data = json.load(f)
        return float(data["threshold"]), data
    except Exception:
        return DEFAULT_THRESHOLD, None


def get_model(category):
    """Returns (model, threshold, trained_flag, threshold_meta) for the category.
    Hot-reloads weights from disk when their mtime changes."""
    wp = weights_path(category)
    weights_mtime = os.path.getmtime(wp) if os.path.exists(wp) else 0.0

    entry = _cache.get(category)
    if entry is None or entry["mtime"] != weights_mtime:
        torch.manual_seed(42)
        m = SimpleUNet().to(DEVICE)
        trained = False
        if weights_mtime > 0:
            try:
                state = torch.load(wp, map_location=DEVICE)
                m.load_state_dict(state)
                trained = True
            except Exception as e:
                print(f"Failed to load {category} weights: {e}")
        m.eval()
        entry = {"model": m, "mtime": weights_mtime, "trained": trained}
        _cache[category] = entry

    threshold, meta = _load_threshold(category)
    return entry["model"], threshold, entry["trained"], meta


def category_status():
    """Return per-category trained status and threshold info."""
    out = {}
    for c in CATEGORIES:
        wp = weights_path(c)
        tp = threshold_path(c)
        info = {
            "trained": os.path.exists(wp) and os.path.exists(tp),
            "weights_present": os.path.exists(wp),
        }
        if os.path.exists(tp):
            try:
                with open(tp) as f:
                    meta = json.load(f)
                info["threshold"] = meta.get("threshold")
                info["n"] = meta.get("n")
            except Exception:
                pass
        out[c] = info
    return out
