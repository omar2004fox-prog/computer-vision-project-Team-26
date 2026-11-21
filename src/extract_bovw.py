"""
Step 7 - Method 3: Bag of Visual Words (BoVW) with SIFT.

1. SIFT keypoints + 128-d descriptors on every image (grey, resized to 224 x 224), OpenCV.
2. Visual vocabulary: k-means on a subsample of TRAIN descriptors only
   (at most 200 random descriptors per TRAIN image, fixed seed).
3. Encoding: every descriptor of an image is assigned to its nearest visual word;
   the word counts are L1-normalised (the histogram sums to 1).
4. Vocabulary size chosen on VAL from {100, 200, 500} with 1-NN (TRAIN-standardised).
   TEST is encoded but never used for the choice.

Writes features/bovw_{split}_X/_y/_ids.npy, bovw_vocabulary.npy, feature_dictionary_bovw.json,
extraction_bovw.json, and results/bovw_vocab_size.csv.

Run:  !python src/extract_bovw.py
"""
import argparse
import json
import os
import platform
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.cluster import KMeans

sys.path.insert(0, str(Path(__file__).resolve().parent))
from knn import Standardiser, one_nn, accuracy

IMG_DIR = "/content/data/oxford-iiit-pet/images"
SIZE = 224
MAX_PER_IMAGE = 200
VOCAB_SIZES = (100, 200, 500)
SEED = 0


def sift_descriptors(image_id, img_dir=IMG_DIR):
    """SIFT descriptors of one image as uint8 (n_keypoints x 128).
    OpenCV SIFT values are whole numbers 0..255, so uint8 loses nothing and saves 4x memory."""
    grey = cv2.imread(f"{img_dir}/{image_id}.jpg", cv2.IMREAD_GRAYSCALE)
    grey = cv2.resize(grey, (SIZE, SIZE), interpolation=cv2.INTER_AREA)
    _, desc = cv2.SIFT_create().detectAndCompute(grey, None)
    if desc is None:                                   # no keypoint found
        return np.zeros((0, 128), np.uint8)
    return np.clip(np.rint(desc), 0, 255).astype(np.uint8)


def encode(descs, kmeans, k):
    """Nearest-word assignment + L1-normalised word histogram for every image."""
    H = np.zeros((len(descs), k), np.float32)
    for i, d in enumerate(descs):
        if len(d):
            words = kmeans.predict(d.astype(np.float32))
            h = np.bincount(words, minlength=k).astype(np.float32)
            H[i] = h / h.sum()
    return H


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="/content/drive/MyDrive/cse480-project")
    ap.add_argument("--img-dir", default=IMG_DIR)
    args = ap.parse_args()
    proj = Path(args.project)
    out = proj / "features"; out.mkdir(exist_ok=True)
    res = proj / "results"; res.mkdir(exist_ok=True)

    splits = {s: pd.read_csv(proj / f"splits/{s}.csv") for s in ("train", "val", "test")}

    # ---- 1. SIFT on every image
    t = time.perf_counter()
    for i in splits["train"].image_id[:50]:
        sift_descriptors(i, args.img_dir)
    ms_sift = (time.perf_counter() - t) / 50 * 1000
    descs = {}
    for s, df in splits.items():
        t = time.perf_counter()
        descs[s] = Parallel(n_jobs=-1)(delayed(sift_descriptors)(i, args.img_dir) for i in df.image_id)
        n = np.array([len(d) for d in descs[s]])
        print(f"SIFT {s:5s}: {len(n)} images, keypoints/image mean {n.mean():.0f}, "
              f"min {n.min()}, max {n.max()}, no keypoints: {(n == 0).sum()}  "
              f"({time.perf_counter() - t:.0f}s)", flush=True)

    # ---- 2. subsample TRAIN descriptors for the vocabulary
    rng = np.random.default_rng(SEED)
    sample = []
    for d in descs["train"]:
        if len(d) > MAX_PER_IMAGE:
            d = d[rng.choice(len(d), MAX_PER_IMAGE, replace=False)]
        sample.append(d)
    sample = np.concatenate(sample).astype(np.float32)
    print(f"vocabulary sample: {sample.shape[0]} TRAIN descriptors", flush=True)

    # ---- 3 + 4. one vocabulary per size, choose on VAL
    ytr, yva = splits["train"].label.values, splits["val"].label.values
    rows, models = [], {}
    for k in VOCAB_SIZES:
        t = time.perf_counter()
        km = KMeans(n_clusters=k, n_init=1, max_iter=100, random_state=SEED).fit(sample)
        fit_s = time.perf_counter() - t
        t = time.perf_counter()
        Htr, Hva = encode(descs["train"], km, k), encode(descs["val"], km, k)
        enc_ms = (time.perf_counter() - t) / (len(Htr) + len(Hva)) * 1000
        st = Standardiser().fit(Htr)
        acc = accuracy(yva, one_nn(st.transform(Htr), ytr, st.transform(Hva)))
        rows.append({"vocab_size": k, "val_acc_1nn": acc, "kmeans_fit_s": round(fit_s, 1),
                     "encode_ms_per_image": round(enc_ms, 2)})
        models[k] = km
        print(f"k = {k:3d}: 1-NN VAL acc = {acc:.4f}  (k-means {fit_s:.0f}s)", flush=True)
    table = pd.DataFrame(rows)
    table.to_csv(res / "bovw_vocab_size.csv", index=False)
    best = table.loc[table.val_acc_1nn.idxmax()]           # tie -> smaller vocabulary (listed first)
    k = int(best.vocab_size)
    print(f"chosen vocabulary size on VAL: {k}", flush=True)

    # ---- save the chosen encoding for all splits
    km = models[k]
    np.save(out / "bovw_vocabulary.npy", km.cluster_centers_.astype(np.float32))
    for s, df in splits.items():
        np.save(out / f"bovw_{s}_X.npy", encode(descs[s], km, k))
        np.save(out / f"bovw_{s}_y.npy", df.label.values.astype(np.int64))
        np.save(out / f"bovw_{s}_ids.npy", np.array(df.image_id.tolist(), dtype=str))

    entries = [{"index": j, "name": f"bovw_word_{j:03d}", "method": "bovw", "family": "bovw",
                "computation": f"fraction of the image's SIFT descriptors whose nearest visual word "
                               f"(Euclidean) is word {j} of a {k}-word k-means vocabulary fitted on "
                               f"TRAIN descriptors (max {MAX_PER_IMAGE}/image, seed {SEED}); "
                               f"histogram L1-normalised",
                "preprocessing": f"greyscale (OpenCV), resize to {SIZE}x{SIZE} (INTER_AREA), "
                                 f"OpenCV SIFT default parameters",
                "resolution": f"{SIZE}x{SIZE}"} for j in range(k)]
    (out / "feature_dictionary_bovw.json").write_text(json.dumps(entries, indent=1))

    info = {"method": "bovw", "detector": "OpenCV SIFT (default parameters)",
            "vocab_size": k, "vocab_sizes_tried": list(VOCAB_SIZES),
            "vocab_sample_descriptors": int(sample.shape[0]), "n_features": k,
            "ms_per_image_sift_single_process": round(ms_sift, 2),
            "ms_per_image_encode": float(best.encode_ms_per_image),
            "kmeans_fit_s": float(best.kmeans_fit_s),
            "mean_keypoints_per_image": float(np.mean([len(d) for d in descs["train"]])),
            "bytes_per_image": k * 4,
            "hardware": {"cpu": platform.machine(), "n_cpus": os.cpu_count(),
                         "opencv": cv2.__version__}}
    (out / "extraction_bovw.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
