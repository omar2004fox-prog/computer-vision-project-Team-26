"""
Step 11 - Table 1.5 (cost) and the accuracy-versus-cost figure for Milestone 1.

Collects what the earlier steps measured (nothing is re-run):
  * extraction time per image, bytes per image and hardware for each method
  * mRMR selection time for each k
  * K-NN prediction time per image for each K (and distance), for the main feature sets
Writes results/table_1_5_cost.csv, results/table_1_5_knn_prediction_time.csv and
results/figures/accuracy_vs_cost_m1.png.

Run:  !python src/make_cost_table.py
"""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="/content/drive/MyDrive/cse480-project")
    args = ap.parse_args()
    proj = Path(args.project)
    F, R = proj / "features", proj / "results"

    hc = json.loads((F / "extraction_handcrafted.json").read_text())
    bb = json.loads((F / "extraction_backbone.json").read_text())
    bw = json.loads((F / "extraction_bovw.json").read_text())
    sets = pd.read_csv(R / "table_1_2_feature_sets.csv").set_index("feature_set")
    mr = pd.read_csv(R / "table_1_4_mrmr.csv")
    grid = pd.read_csv(R / "table_1_3_knn_grid.csv")
    n_train = 2944

    def row(name, stage, ms, hw, n_feat, extra=""):
        return {"item": name, "stage": stage, "time_ms_per_image": ms, "hardware": hw,
                "n_features": n_feat, "bytes_per_image": n_feat * 4,
                "train_matrix_MB": round(n_feat * 4 * n_train / 2 ** 20, 2), "notes": extra}

    cpu = f"Colab CPU ({hc['hardware']['n_cpus']} vCPU), single process"
    rows = [
        row("handcrafted", "extraction", hc["ms_per_image_single_process"], cpu, hc["n_features"],
            f"preprocessing {hc['preprocessing']}"),
        row("backbone ViT-B/16", "extraction", bb["ms_per_image_batched"],
            f"{bb['hardware']['device']} GPU, batch {bb['batch_size']}", bb["n_features"],
            f"{bb['n_parameters'] / 1e6:.1f} M parameters, peak GPU memory {bb['peak_gpu_memory_mb']} MB"),
        row("bovw (SIFT)", "extraction", bw["ms_per_image_sift_single_process"] + bw["ms_per_image_encode"],
            cpu, bw["n_features"],
            f"SIFT {bw['ms_per_image_sift_single_process']} ms + encoding {bw['ms_per_image_encode']} ms; "
            f"k-means fit once: {bw['kmeans_fit_s']} s"),
    ]
    for _, r in mr.iterrows():
        rows.append({"item": f"mRMR k={int(r.k)}", "stage": "selection (once, on TRAIN)",
                     "time_ms_per_image": None, "hardware": cpu, "n_features": int(r.k),
                     "bytes_per_image": int(r.k) * 4,
                     "train_matrix_MB": round(int(r.k) * 4 * n_train / 2 ** 20, 2),
                     "notes": f"selection time {r.selection_s} s; K-NN prediction "
                              f"{r.predict_ms_per_image:.3f} ms/image"})
    cpu_file = F / "extraction_backbone_cpu.json"
    if cpu_file.exists():
        c = json.loads(cpu_file.read_text())
        rows.insert(2, row("backbone ViT-B/16", "extraction", c["ms_per_image"],
                           f"Colab CPU ({c['threads']} threads), batch {c['batch_size']}", bb["n_features"],
                           f"timed on {c['n_images_timed']} images incl. loading and preprocessing"))
    cost = pd.DataFrame(rows)
    cost.to_csv(R / "table_1_5_cost.csv", index=False)

    # K-NN prediction time for each K, per feature set and distance
    pt = grid.pivot_table(index=["feature_set", "distance"], columns="K",
                          values="predict_ms_per_image").round(4)
    pt.to_csv(R / "table_1_5_knn_prediction_time.csv")

    # ---- accuracy vs cost (TEST accuracy of the tuned K-NN vs total ms per image)
    # Fair comparison: every method timed on the same Colab CPU. The ViT CPU time comes from
    # features/extraction_backbone_cpu.json (measured separately); the T4 GPU time is shown as an extra point.
    cpu_file = F / "extraction_backbone_cpu.json"
    vit_cpu = json.loads(cpu_file.read_text())["ms_per_image"] if cpu_file.exists() else None
    vit_ms = vit_cpu if vit_cpu is not None else bb["ms_per_image_batched"]
    extract_ms = {"handcrafted": hc["ms_per_image_single_process"], "backbone": vit_ms,
                  "bovw": bw["ms_per_image_sift_single_process"] + bw["ms_per_image_encode"]}
    pts = []                                    # (name, ms, acc, kind)
    for name, r in sets.iterrows():
        if name.startswith("handcrafted"):
            ms, kind = extract_ms["handcrafted"], ("family" if name != "handcrafted: all" else "main")
        elif name.startswith("backbone"):
            ms, kind = extract_ms["backbone"], "main"
        elif name == "bovw":
            ms, kind = extract_ms["bovw"], "main"
        else:
            ms, kind = sum(extract_ms.values()), "main"
        pts.append((name, ms + r.knn_predict_ms_per_image, r.knn_test_acc, kind))
    best = mr[mr.chosen_on_val].iloc[0]
    pts.append((f"mRMR k={int(best.k)} on ALL", sum(extract_ms.values()) + best.predict_ms_per_image,
                best.test_acc, "main"))
    if vit_cpu is not None:
        r = sets.loc["backbone (ViT-B/16)"]
        pts.append(("ViT-B/16 on T4 GPU (batched)", bb["ms_per_image_batched"] + r.knn_predict_ms_per_image,
                    r.knn_test_acc, "gpu"))
    pd.DataFrame(pts, columns=["config", "ms_per_image_total", "test_acc", "kind"]).to_csv(
        R / "accuracy_vs_cost_m1.csv", index=False)

    fig, ax = plt.subplots(figsize=(9, 5.5))
    fam = [p for p in pts if p[3] == "family"]
    ax.scatter([p[1] for p in fam], [p[2] for p in fam], s=25, color="lightgray",
               label="single handcrafted families (colour, LBP, GLCM, HOG, pooled HOG)")
    offsets = {"handcrafted: all": (6, 6), "bovw": (6, 6), "ALL": (6, -12),
               "backbone (ViT-B/16)": (-10, 10)}
    for name, ms, acc, kind in pts:
        if kind == "family":
            continue
        if kind == "gpu":
            ax.scatter(ms, acc, s=60, marker="^", color="tab:purple", label="ViT-B/16 on T4 GPU (batched)")
            continue
        ax.scatter(ms, acc, s=45, color="tab:blue")
        label = "ViT-B/16 (CPU)" if name.startswith("backbone") and vit_cpu is not None else name
        dx, dy = offsets.get(name, (6, 4))
        ax.annotate(label, (ms, acc), textcoords="offset points", xytext=(dx, dy), fontsize=9,
                    ha="right" if dx < 0 else "left")
    ax.set_xscale("log")
    ax.set_xlim(min(p[1] for p in pts) / 1.5, max(p[1] for p in pts) * 3)   # room for the labels
    hw = "all methods on the same Colab CPU (2 vCPU)" if vit_cpu is not None else \
         "handcrafted / BoVW on CPU, ViT on GPU - not the same hardware"
    ax.set_xlabel(f"time per image: feature extraction + K-NN prediction (ms, log scale)\n{hw}")
    ax.set_ylabel("tuned K-NN TEST accuracy")
    ax.set_ylim(0, 1)
    ax.set_title("Milestone 1: accuracy versus cost")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8, loc="center right")
    fig.tight_layout()
    fig.savefig(R / "figures" / "accuracy_vs_cost_m1.png", dpi=120)
    print(cost.drop(columns="notes").to_string(index=False))
    print("\nK-NN prediction time (ms per image) by K:")
    print(pt.loc[["ALL", "backbone (ViT-B/16)", "handcrafted: all"]].to_string())


if __name__ == "__main__":
    main()
