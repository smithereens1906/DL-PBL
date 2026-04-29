import io
import os
import base64
import json

import torch
from flask import Flask, render_template, request, jsonify
from PIL import Image
from torchvision import transforms

from model import (
    get_model, add_noise, alpha_hat, IMAGE_SIZE, DEVICE,
    CATEGORIES, category_status,
)

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024

PROGRESS_PATH = ".training_progress.json"

transform = transforms.Compose([
    transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
    transforms.ToTensor(),
    transforms.Normalize((0.5,), (0.5,))
])


def tensor_to_data_url(tensor, cmap=None):
    import numpy as np
    arr = tensor.detach().cpu().squeeze()
    if cmap == "hot":
        arr = arr.mean(0).numpy()
        arr = (arr - arr.min()) / (arr.max() - arr.min() + 1e-8)
        rgb = _hot_colormap(arr)
        img = Image.fromarray(rgb, mode="RGB")
    else:
        arr = (arr.permute(1, 2, 0) * 0.5 + 0.5).clamp(0, 1).numpy()
        arr = (arr * 255).astype("uint8")
        img = Image.fromarray(arr, mode="RGB")
    img = img.resize((256, 256), Image.NEAREST if cmap == "hot" else Image.BICUBIC)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def _hot_colormap(x):
    import numpy as np
    x = np.clip(x, 0, 1)
    r = np.clip(x * 3, 0, 1)
    g = np.clip(x * 3 - 1, 0, 1)
    b = np.clip(x * 3 - 2, 0, 1)
    rgb = np.stack([r, g, b], axis=-1)
    return (rgb * 255).astype("uint8")


def _read_progress():
    if not os.path.exists(PROGRESS_PATH):
        return {}
    try:
        with open(PROGRESS_PATH) as f:
            return json.load(f)
    except Exception:
        return {}


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/detect")
def detect_page():
    return render_template("detect.html", categories=CATEGORIES)


@app.route("/api/status")
def api_status():
    progress = _read_progress()
    cats = category_status()
    for c, info in cats.items():
        merged = dict(progress.get(c, {}))
        merged.update(info)
        cats[c] = merged
    trained = sum(1 for c in cats.values() if c.get("trained"))
    return jsonify({
        "categories": cats,
        "category_list": CATEGORIES,
        "trained_count": trained,
        "total_count": len(CATEGORIES),
    })


@app.route("/api/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    category = request.form.get("category", "").strip()
    if category not in CATEGORIES:
        return jsonify({"error": "Please choose a valid category"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "No image selected"}), 400

    try:
        img = Image.open(file.stream).convert("RGB")
    except Exception:
        return jsonify({"error": "Invalid image file"}), 400

    test_img = transform(img).unsqueeze(0).to(DEVICE)

    model, threshold, trained, meta = get_model(category)
    if not trained:
        return jsonify({
            "error": f"The {category} model is not trained yet. Pick a different category or wait for training to finish.",
        }), 503

    # Mirror the user's test_image() function: a single random timestep in [0, 200).
    t = torch.randint(0, 200, (1,), device=DEVICE).long()
    noisy_img, _ = add_noise(test_img, t)

    with torch.no_grad():
        pred_noise = model(noisy_img)

    alpha = alpha_hat[t][:, None, None, None]
    reconstructed = (noisy_img - torch.sqrt(1 - alpha) * pred_noise) / torch.sqrt(alpha)
    error_map = torch.abs(test_img - reconstructed)
    score = float(error_map.mean().item())

    is_anomaly = score > threshold

    return jsonify({
        "category": category,
        "score": round(score, 4),
        "threshold": round(float(threshold), 4),
        "verdict": "anomaly" if is_anomaly else "normal",
        "model_trained": trained,
        "threshold_meta": meta,
        "original": tensor_to_data_url(test_img),
        "noisy": tensor_to_data_url(noisy_img),
        "reconstructed": tensor_to_data_url(reconstructed),
        "error_map": tensor_to_data_url(error_map, cmap="hot"),
    })


if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=False)
