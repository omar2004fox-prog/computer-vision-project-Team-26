"""
Step 5 - Extract the final handcrafted features ONCE for TRAIN, VAL and TEST and cache them.

Uses the preprocessing chosen on VAL in Step 2b (results/final_preprocessing.json).
Writes to features/:
  handcrafted_{split}_X.npy        float32 matrix (images x features), rows in split-file order
  handcrafted_{split}_y.npy        labels 0..36
  handcrafted_{split}_ids.npy      image ids (to check the row order later)
  feature_dictionary_handcrafted.json
  extraction_handcrafted.json      time per image, memory, hardware

Run:  !python src/extract_handcrafted.py
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocessing as pp
from handcrafted import extract_split, extract_one, combine, family_names, FAMILIES
from feature_dictionary import handcrafted_entries


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="/content/drive/MyDrive/cse480-project")
    ap.add_argument("--img-dir", default=pp.IMG_DIR)
    args = ap.parse_args()
    proj = Path(args.project)
    out = proj / "features"
    out.mkdir(exist_ok=True)

    cfg = json.loads((proj / "results/final_preprocessing.json").read_text())
    print("Preprocessing:", cfg, flush=True)

    # honest cost: single-process time per image on 100 TRAIN images
    train_ids = pd.read_csv(proj / "splits/train.csv").image_id.tolist()
    t = time.perf_counter()
    for i in train_ids[:100]:
        extract_one(i, cfg, args.img_dir)
    ms_per_image = (time.perf_counter() - t) / 100 * 1000

    n_features = None
    for split in ("train", "val", "test"):
        df = pd.read_csv(proj / f"splits/{split}.csv")
        t = time.perf_counter()
        X = combine(extract_split(df.image_id.tolist(), cfg, args.img_dir), FAMILIES)
        np.save(out / f"handcrafted_{split}_X.npy", X.astype(np.float32))
        np.save(out / f"handcrafted_{split}_y.npy", df.label.values.astype(np.int64))
        np.save(out / f"handcrafted_{split}_ids.npy", np.array(df.image_id.tolist(), dtype=str))
        n_features = X.shape[1]
        print(f"{split:5s}: {X.shape}  ({time.perf_counter() - t:.0f}s)", flush=True)

    names = family_names(cfg["size"])
    entries = handcrafted_entries(names, FAMILIES, cfg)
    assert len(entries) == n_features
    (out / "feature_dictionary_handcrafted.json").write_text(json.dumps(entries, indent=1))

    families = {}
    start = 0
    for f in FAMILIES:
        families[f] = {"start": start, "stop": start + len(names[f]), "n": len(names[f])}
        start += len(names[f])
    info = {"method": "handcrafted", "preprocessing": cfg, "n_features": n_features,
            "family_columns": families, "ms_per_image_single_process": round(ms_per_image, 2),
            "bytes_per_image": n_features * 4,
            "hardware": {"cpu": platform.processor() or platform.machine(),
                         "n_cpus": os.cpu_count(), "python": platform.python_version()}}
    (out / "extraction_handcrafted.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
