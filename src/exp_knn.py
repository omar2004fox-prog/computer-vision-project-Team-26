"""
Step 9 - 1-NN and K-NN on every feature set (Tables 1.2 and 1.3, figures).

For every feature set:
  * standardise with TRAIN statistics
  * 1-NN (Euclidean) on VAL
  * grid search on VAL: K in {3, 5, 9, 15} x distance in {euclidean, cosine}, uniform weights
    (ties in the grid -> the setting listed first: smaller K, Euclidean first)
  * the chosen K-NN setting and 1-NN are each evaluated ONCE on TEST
TEST never influences a choice: all choices are fixed before TEST is loaded.

Outputs in results/: table_1_2_feature_sets.csv, table_1_3_knn_grid.csv, knn_chosen.json,
confusion matrices (npy) and figures (VAL accuracy vs K, confusion matrices).

Run:  !python src/exp_knn.py
"""
import argparse
import json
import re
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from knn import Standardiser, KNN, accuracy, macro_f1, confusion_matrix

KS = (3, 5, 9, 15)
METRICS = ("euclidean", "cosine")
N_CLASSES = 37


def feature_sets(F):
    """name -> (method file prefix, column slice or None)."""
    fam = json.loads((F / "extraction_handcrafted.json").read_text())["family_columns"]
    sets = {f"handcrafted: {f}": ("handcrafted", slice(c["start"], c["stop"])) for f, c in fam.items()}
    sets["handcrafted: all"] = ("handcrafted", None)
    sets["backbone (ViT-B/16)"] = ("backbone", None)
    sets["bovw"] = ("bovw", None)
    sets["ALL"] = ("all", None)
    return sets


def safe(name):
    """Feature-set name -> safe file name, e.g. 'backbone (ViT-B/16)' -> 'backbone_ViT-B_16'."""
    return re.sub(r"[^A-Za-z0-9-]+", "_", name).strip("_")


def load(F, prefix, split, cols):
    X = np.load(F / f"{prefix}_{split}_X.npy")
    return (X if cols is None else X[:, cols]), np.load(F / f"{prefix}_{split}_y.npy")


def timed_predict(model, Q):
    t = time.perf_counter()
    p = model.predict(Q)
    return p, (time.perf_counter() - t) / len(Q) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="/content/drive/MyDrive/cse480-project")
    args = ap.parse_args()
    proj = Path(args.project)
    F, R = proj / "features", proj / "results"
    (R / "figures").mkdir(parents=True, exist_ok=True)
    (R / "confusion").mkdir(exist_ok=True)

    grid_rows, set_rows, chosen = [], [], {}
    for name, (prefix, cols) in feature_sets(F).items():
        Xtr, ytr = load(F, prefix, "train", cols)
        Xva, yva = load(F, prefix, "val", cols)
        st = Standardiser().fit(Xtr)                       # TRAIN statistics only
        Ztr, Zva = st.transform(Xtr), st.transform(Xva)

        # ---- 1-NN on VAL
        nn1 = KNN(1, "euclidean").fit(Ztr, ytr)
        p1_va, _ = timed_predict(nn1, Zva)

        # ---- grid search on VAL
        best = None
        for k in KS:
            for metric in METRICS:
                p, ms = timed_predict(KNN(k, metric).fit(Ztr, ytr), Zva)
                acc = accuracy(yva, p)
                grid_rows.append({"feature_set": name, "K": k, "distance": metric,
                                  "val_acc": acc, "val_macro_f1": macro_f1(yva, p, N_CLASSES),
                                  "predict_ms_per_image": ms})
                if best is None or acc > best[0]:          # strict '>' keeps the first on ties
                    best = (acc, k, metric)
        _, k, metric = best
        chosen[name] = {"K": k, "distance": metric}

        # ---- choices are fixed; now TEST, once
        Xte, yte = load(F, prefix, "test", cols)
        Zte = st.transform(Xte)
        knn = KNN(k, metric).fit(Ztr, ytr)
        p_va = knn.predict(Zva)
        p_te, ms_te = timed_predict(knn, Zte)
        p1_te, ms1_te = timed_predict(nn1, Zte)
        np.save(R / "confusion" / f"{safe(name)}_knn_test.npy",
                confusion_matrix(yte, p_te, N_CLASSES))

        set_rows.append({
            "feature_set": name, "n_features": Xtr.shape[1],
            "1nn_val_acc": accuracy(yva, p1_va), "1nn_val_f1": macro_f1(yva, p1_va, N_CLASSES),
            "1nn_test_acc": accuracy(yte, p1_te), "1nn_test_f1": macro_f1(yte, p1_te, N_CLASSES),
            "knn_K": k, "knn_distance": metric,
            "knn_val_acc": accuracy(yva, p_va), "knn_val_f1": macro_f1(yva, p_va, N_CLASSES),
            "knn_test_acc": accuracy(yte, p_te), "knn_test_f1": macro_f1(yte, p_te, N_CLASSES),
            "1nn_predict_ms_per_image": ms1_te, "knn_predict_ms_per_image": ms_te,
            "train_matrix_MB": Ztr.nbytes / 2 ** 20})
        r = set_rows[-1]
        print(f"{name:24s} d={r['n_features']:5d} | 1-NN VAL {r['1nn_val_acc']:.3f} TEST {r['1nn_test_acc']:.3f}"
              f" | K-NN K={k:2d} {metric:9s} VAL {r['knn_val_acc']:.3f} TEST {r['knn_test_acc']:.3f}",
              flush=True)

    grid, sets = pd.DataFrame(grid_rows), pd.DataFrame(set_rows)
    grid.to_csv(R / "table_1_3_knn_grid.csv", index=False)
    sets.to_csv(R / "table_1_2_feature_sets.csv", index=False)
    (R / "knn_chosen.json").write_text(json.dumps(chosen, indent=2))

    # ---- figure: VAL accuracy vs K for every feature set
    names = list(chosen)
    ncol = 4
    nrow = int(np.ceil(len(names) / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(4 * ncol, 3 * nrow), squeeze=False)
    for ax, name in zip(axes.flat, names):
        g = grid[grid.feature_set == name]
        for metric, style in zip(METRICS, ("o-", "s--")):
            gm = g[g.distance == metric]
            ax.plot(gm.K, gm.val_acc, style, label=metric)
        one = sets.loc[sets.feature_set == name, "1nn_val_acc"].item()
        ax.axhline(one, color="gray", lw=0.8, ls=":", label="1-NN")
        ax.set_title(name, fontsize=10); ax.set_xticks(KS); ax.set_xlabel("K")
        ax.set_ylabel("VAL accuracy")
    for ax in list(axes.flat)[len(names):]:
        ax.axis("off")
    axes.flat[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(R / "figures" / "knn_val_acc_vs_K.png", dpi=120)
    print("\nsaved tables, confusion matrices and figures to", R)


if __name__ == "__main__":
    main()
