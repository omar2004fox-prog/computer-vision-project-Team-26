"""
Step 2b - Preprocessing experiment (Table 1.1).

Rule from the project: change ONE step at a time, keep the descriptors and the classifier
(1-NN, Euclidean, standardised with TRAIN statistics) fixed, and judge every change by its
VAL accuracy - never by how the image looks. TEST is not touched.

At the end, the changes that beat the baseline on VAL are combined into one final
configuration, which is evaluated once more on VAL and saved for all later steps.

Run (Colab):  !python src/exp_preprocessing.py
Quick check:  !python src/exp_preprocessing.py --limit 300
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import preprocessing as pp
from handcrafted import extract_split, extract_one, combine, FAMILIES
from knn import Standardiser, one_nn, accuracy

BASE = dict(pp.BASELINE)          # 128 px, no filter, no contrast change, no normalisation
CONFIGS = [
    ("baseline", BASE),
    ("filter: mean 3x3", {**BASE, "filter": "mean"}),
    ("filter: gaussian 5x5", {**BASE, "filter": "gaussian"}),
    ("filter: median 3x3", {**BASE, "filter": "median"}),
    ("contrast: equalise", {**BASE, "contrast": "equalize"}),
    ("contrast: stretch", {**BASE, "contrast": "stretch"}),
    ("normalise intensity", {**BASE, "normalize": True}),
    ("size 96", {**BASE, "size": 96}),
    ("size 64", {**BASE, "size": 64}),
]
GROUPS = {"filter": [1, 2, 3], "contrast": [4, 5], "normalize": [6], "size": [7, 8]}


def time_per_image(ids, cfg, img_dir, n=50):
    """Honest cost: single-process time per image (load + preprocess + all descriptors)."""
    t = time.perf_counter()
    for i in ids[:n]:
        extract_one(i, cfg, img_dir)
    return (time.perf_counter() - t) / min(n, len(ids)) * 1000


def evaluate(name, cfg, train, val, img_dir):
    t0 = time.perf_counter()
    Ftr = extract_split(train.image_id.tolist(), cfg, img_dir)
    Fva = extract_split(val.image_id.tolist(), cfg, img_dir)
    rows = []
    sets = {f: [f] for f in FAMILIES}
    sets["all handcrafted"] = FAMILIES
    for set_name, fams in sets.items():
        Xtr, Xva = combine(Ftr, fams), combine(Fva, fams)
        s = Standardiser().fit(Xtr)                     # fitted on TRAIN only
        pred = one_nn(s.transform(Xtr), train.label.values, s.transform(Xva))
        rows.append({"config": name, "feature_set": set_name, "n_features": Xtr.shape[1],
                     "val_acc_1nn": accuracy(val.label.values, pred)})
    ms = time_per_image(train.image_id.tolist(), cfg, img_dir)
    for r in rows:
        r["ms_per_image"] = ms
    acc_all = rows[-1]["val_acc_1nn"]
    print(f"{name:24s} all-handcrafted VAL acc = {acc_all:.4f}   "
          f"({rows[-1]['n_features']} features, {ms:.1f} ms/img, {time.perf_counter()-t0:.0f}s)",
          flush=True)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="/content/drive/MyDrive/cse480-project")
    ap.add_argument("--img-dir", default=pp.IMG_DIR)
    ap.add_argument("--limit", type=int, default=0, help="use only N train / N//4 val images (quick test)")
    args = ap.parse_args()

    proj = Path(args.project)
    train = pd.read_csv(proj / "splits/train.csv")
    val = pd.read_csv(proj / "splits/val.csv")
    if args.limit:
        train, val = train.sample(args.limit, random_state=0), val.sample(args.limit // 4, random_state=0)
    print(f"TRAIN {len(train)} images, VAL {len(val)} images", flush=True)

    rows = []
    for name, cfg in CONFIGS:
        rows += evaluate(name, cfg, train, val, args.img_dir)
    df = pd.DataFrame(rows)

    # ---- combine the changes that beat the baseline on VAL (one choice per group)
    allh = df[df.feature_set == "all handcrafted"].reset_index(drop=True)
    base_acc = allh.loc[0, "val_acc_1nn"]
    final = dict(BASE)
    for group, idx in GROUPS.items():                  # group name = config key
        best = allh.loc[idx].sort_values("val_acc_1nn", ascending=False).iloc[0]
        if best.val_acc_1nn > base_acc:
            final[group] = CONFIGS[int(best.name)][1][group]

    tried = dict(CONFIGS)
    if final != BASE:
        df = pd.concat([df, pd.DataFrame(evaluate("final (combined)", final, train, val,
                                                   args.img_dir))], ignore_index=True)
        tried["final (combined)"] = final

    # ---- the configuration with the best all-handcrafted VAL accuracy wins.
    # Combining single changes can interact badly, so the combination must also earn its place.
    # On a tie the earlier (simpler) configuration is kept: idxmax returns the first maximum.
    allh = df[df.feature_set == "all handcrafted"].reset_index(drop=True)
    winner = allh.loc[allh.val_acc_1nn.idxmax(), "config"]
    final = tried[winner]
    print(f"\nWinner on VAL: {winner}")

    out = proj / "results"
    out.mkdir(exist_ok=True)
    suffix = "_quick" if args.limit else ""
    df.to_csv(out / f"table_1_1_preprocessing{suffix}.csv", index=False)
    (out / f"final_preprocessing{suffix}.json").write_text(json.dumps(final, indent=2))
    print("\nFinal preprocessing configuration:", final)
    print(df.pivot(index="config", columns="feature_set", values="val_acc_1nn").round(4).to_string())


if __name__ == "__main__":
    main()
