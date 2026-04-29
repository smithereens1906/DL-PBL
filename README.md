# Visual Anomaly Detection (MVTec AD)

A Flask website that detects defects in industrial images using a diffusion-based reconstruction model (SimpleUNet), trained per-category on the MVTec AD dataset.

## Pages

- `/` — Landing page with a Start button
- `/detect` — Pick a category, upload an image, view the verdict, anomaly score, threshold and a 4-image grid (Original / Noisy / Reconstructed / Error Map)

## Stack

- **Backend:** Python 3.11 + Flask
- **Model:** PyTorch SimpleUNet, diffusion-style noise/reconstruction
- **Frontend:** Vanilla HTML / CSS / JavaScript

## Project structure

```
app.py                      # Flask server, /api/analyze, /api/status
model.py                    # SimpleUNet, diffusion utils, per-category loader
prepare_dataset.py          # Downloads MVTec AD train/good images
train.py                    # Per-category training (30 epochs) + threshold calibration
recalibrate.py              # Re-runs threshold calibration on existing weights
templates/index.html        # Landing page
templates/detect.html       # Upload + results page
static/style.css            # Styling
static/app.js               # Upload + results + live status
models/<cat>_model.pth      # Per-category trained weights (15 categories)
models/<cat>_threshold.json # Per-category calibrated threshold
```

## Setup

```bash
pip install -r requirements.txt
```

## Run

```bash
python app.py             # Flask server on port 5000
```

## Train from scratch

```bash
python prepare_dataset.py     # downloads MVTec AD train images (~3.4 GB)
python train.py --all         # trains all 15 categories, ~30 minutes on CPU
# or train a single category:
python train.py capsule
```

The threshold formula is `max(mean + 1*std, 0.2)` over training-set scores.
