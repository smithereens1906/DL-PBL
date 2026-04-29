"""Download the MVTec AD training images (all 'good' samples across all 15 categories)
from the public Voxel51/mvtec-ad mirror on Hugging Face and arrange them into an
ImageFolder-compatible structure under ./data/<category>/<file>.png
"""
import json
import os
import sys
import urllib.request
import urllib.error
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

SAMPLES_URL = "https://huggingface.co/datasets/Voxel51/mvtec-ad/resolve/main/samples.json"
BASE = "https://huggingface.co/datasets/Voxel51/mvtec-ad/resolve/main/"
DATA_DIR = "data"
WORKERS = 12
TIMEOUT = 60
MAX_RETRIES = 3

DONE_FILE = ".dataset_ready"
PROGRESS_FILE = ".dataset_progress"


def fetch(url, dest):
    if os.path.exists(dest) and os.path.getsize(dest) > 1024:
        return True, 0
    tmp = dest + ".part"
    last_err = "unknown"
    for attempt in range(MAX_RETRIES):
        req = urllib.request.Request(url, headers={"User-Agent": "mvtec-prep/1.0"})
        try:
            with urllib.request.urlopen(req, timeout=TIMEOUT) as r:
                data = r.read()
            with open(tmp, "wb") as f:
                f.write(data)
            os.replace(tmp, dest)
            return True, len(data)
        except Exception as e:
            last_err = str(e)
            time.sleep(0.5 * (attempt + 1))
    return False, last_err


def main():
    os.makedirs(DATA_DIR, exist_ok=True)

    print("Fetching samples manifest...", flush=True)
    samples_path = "samples.json"
    if not os.path.exists(samples_path):
        urllib.request.urlretrieve(SAMPLES_URL, samples_path)
    with open(samples_path) as f:
        samples = json.load(f)["samples"]

    train_good = [s for s in samples if s["split"] == "train" and s["defect"]["label"] == "good"]
    print(f"Total train+good images to download: {len(train_good)}", flush=True)

    tasks = []
    for s in train_good:
        cat = s["category"]["label"]
        fp = s["filepath"]
        fname = fp.replace("/", "_")
        out_dir = os.path.join(DATA_DIR, cat)
        os.makedirs(out_dir, exist_ok=True)
        out_path = os.path.join(out_dir, fname)
        url = BASE + fp
        tasks.append((url, out_path))

    total = len(tasks)
    done_count = 0
    fail_count = 0
    bytes_downloaded = 0
    start = time.time()

    def write_progress():
        with open(PROGRESS_FILE, "w") as f:
            f.write(f"{done_count}/{total} ({fail_count} failures, {bytes_downloaded/1e6:.1f} MB)")

    with ThreadPoolExecutor(max_workers=WORKERS) as ex:
        futs = {ex.submit(fetch, url, dest): (url, dest) for url, dest in tasks}
        for fut in as_completed(futs):
            ok, info = fut.result()
            if ok:
                bytes_downloaded += info if isinstance(info, int) else 0
                done_count += 1
            else:
                fail_count += 1
                done_count += 1
            if done_count % 50 == 0 or done_count == total:
                elapsed = time.time() - start
                rate = done_count / max(elapsed, 0.01)
                print(f"  {done_count}/{total}  failures={fail_count}  {bytes_downloaded/1e6:.0f}MB  {rate:.1f} img/s", flush=True)
                write_progress()

    elapsed = time.time() - start
    print(f"\nFinished in {elapsed:.0f}s. Success: {total - fail_count}/{total}. Total: {bytes_downloaded/1e6:.0f} MB", flush=True)

    success = total - fail_count
    if success < 1500:
        print(f"Only {success} successes, not enough for training.", flush=True)
        sys.exit(1)

    with open(DONE_FILE, "w") as f:
        f.write(f"{total - fail_count}\n")
    print("Dataset ready.", flush=True)


if __name__ == "__main__":
    main()
