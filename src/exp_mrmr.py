"""
Step 10 - mRMR feature selection on ALL (Table 1.4).

Library: mrmr_selection (PyPI), function mrmr_classif, default settings:
  relevance  = ANOVA F-statistic between the feature and the breed label   (relevance="f")
  redundancy = absolute Pearson correlation with each already-selected feature (redundancy="c")
  combined as a RATIO:  score = relevance / mean(redundancy with the selected features)
  (the first feature is simply the one with the highest F-statistic)
Greedy: at each step the feature with the highest score is added.

Protocol: the selector is fitted on TRAIN only. For k in {20, 50, 100} the ORIGINAL values of the
selected ALL columns are standardised with TRAIN statistics and classified with the K-NN setting
chosen for ALL in Table 1.3. k is chosen on VAL; TEST is reported for completeness, never used to choose.

Run:  !python src/exp_mrmr.py
"""
import argparse
import json
import sys
import time
from importlib.metadata import version
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from mrmr import mrmr_classif

sys.path.insert(0, str(Path(__file__).resolve().parent))
from knn import Standardiser, KNN, accuracy, macro_f1

KS_SELECT = (20, 50, 100)
N_CLASSES = 37


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="/content/drive/MyDrive/cse480-project")
    args = ap.parse_args()
    proj = Path(args.project)
    F, R = proj / "features", proj / "results"

    names = [e["name"] for e in json.loads((F / "feature_dictionary.json").read_text())]
    meta = {e["name"]: (e["method"], e["family"])
            for e in json.loads((F / "feature_dictionary.json").read_text())}
    X = {s: np.load(F / f"all_{s}_X.npy") for s in ("train", "val", "test")}
    y = {s: np.load(F / f"all_{s}_y.npy") for s in ("train", "val", "test")}
    setting = json.loads((R / "knn_chosen.json").read_text())["ALL"]
    K, metric = setting["K"], setting["distance"]
    print(f"mrmr_selection {version('mrmr_selection')}; K-NN setting from Table 1.3 for ALL: "
          f"K={K}, {metric}", flush=True)

    train_df = pd.DataFrame(X["train"], columns=names)
    train_y = pd.Series(y["train"])

    rows, selections = [], {}
    for k in KS_SELECT:
        t = time.perf_counter()
        sel = mrmr_classif(X=train_df, y=train_y, K=k, show_progress=False)   # TRAIN only
        sel_s = time.perf_counter() - t
        selections[k] = sel
        idx = [names.index(n) for n in sel]

        st = Standardiser().fit(X["train"][:, idx])
        knn = KNN(K, metric).fit(st.transform(X["train"][:, idx]), y["train"])
        p_va = knn.predict(st.transform(X["val"][:, idx]))
        t = time.perf_counter()
        p_te = knn.predict(st.transform(X["test"][:, idx]))
        pred_ms = (time.perf_counter() - t) / len(p_te) * 1000

        by_method = pd.Series([meta[n][0] for n in sel]).value_counts().to_dict()
        by_family = pd.Series([meta[n][1] for n in sel]).value_counts().to_dict()
        rows.append({"k": k, "val_acc": accuracy(y["val"], p_va),
                     "val_f1": macro_f1(y["val"], p_va, N_CLASSES),
                     "test_acc": accuracy(y["test"], p_te),
                     "test_f1": macro_f1(y["test"], p_te, N_CLASSES),
                     "selection_s": round(sel_s, 1), "predict_ms_per_image": pred_ms,
                     **{f"n_{m}": by_method.get(m, 0) for m in ("handcrafted", "backbone", "bovw")},
                     "families": json.dumps(by_family)})
        print(f"k={k:3d}: VAL acc {rows[-1]['val_acc']:.4f}  TEST acc {rows[-1]['test_acc']:.4f}  "
              f"selection {sel_s:.0f}s  by method {by_method}", flush=True)

    # greedy selection -> the k=20 list should be the start of the k=50 list, etc.
    prefix = all(selections[a] == selections[b][:a] for a, b in zip(KS_SELECT, KS_SELECT[1:]))
    print("greedy prefix property holds:", prefix)

    table = pd.DataFrame(rows)
    chosen_k = int(table.loc[table.val_acc.idxmax(), "k"])            # tie -> smaller k
    table["chosen_on_val"] = table.k == chosen_k
    table.to_csv(R / "table_1_4_mrmr.csv", index=False)
    (R / "mrmr_selected_features.json").write_text(json.dumps(
        {"package": f"mrmr_selection {version('mrmr_selection')}",
         "relevance": "ANOVA F-statistic", "redundancy": "absolute Pearson correlation",
         "combination": "ratio: relevance / mean redundancy", "fitted_on": "TRAIN",
         "knn_setting": setting, "chosen_k": chosen_k,
         "selected": {str(k): v for k, v in selections.items()}}, indent=1))
    print(f"\nchosen k on VAL: {chosen_k}")

    # figure: VAL accuracy vs k
    ref = pd.read_csv(R / "table_1_2_feature_sets.csv").set_index("feature_set")
    fig, ax = plt.subplots(figsize=(6, 4))
    ax.plot(table.k, table.val_acc, "o-", label=f"mRMR on ALL (K={K}, {metric})")
    ax.axhline(ref.loc["ALL", "knn_val_acc"], ls="--", color="gray",
               label=f"ALL, no selection ({int(ref.loc['ALL', 'n_features'])} features)")
    ax.axhline(ref.loc["backbone (ViT-B/16)", "knn_val_acc"], ls=":", color="k",
               label="backbone only (768 features)")
    ax.set_xticks(KS_SELECT); ax.set_xlabel("number of selected features k")
    ax.set_ylabel("K-NN VAL accuracy"); ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(R / "figures" / "mrmr_val_acc_vs_k.png", dpi=120)
    print(table.drop(columns="families").round(4).to_string(index=False))


if __name__ == "__main__":
    main()
