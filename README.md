# CSE480 Machine Vision, Fall 2026: Breed Recognition on Oxford-IIIT Pet

Ain Shams University, Faculty of Engineering, Mechatronics Engineering Department.

Milestone 1 compares three ways of describing an image (handcrafted descriptors written from scratch,
a frozen ImageNet-pretrained ViT-B/16, and a SIFT bag of visual words), selects features with mRMR,
and classifies the 37 breeds with our own NumPy 1-NN and K-NN.

| Feature set | Features | Chosen K-NN | VAL acc. | TEST acc. |
|---|---|---|---|---|
| All handcrafted (64x64) | 748 | K=3, cosine | 16.6% | 9.8% |
| BoVW (100 words) | 100 | K=15, cosine | 12.2% | 9.6% |
| **ViT-B/16 backbone** | 768 | K=5, cosine | **91.0%** | **89.9%** |
| ALL | 1,616 | K=9, cosine | 88.3% | 86.7% |
| mRMR on ALL, k=100 | 100 | K=9, cosine | 88.5% | 88.1% |

The full write-up is in `report/`.

## Repository layout

```
src/        all code (preprocessing, descriptors, extractors, K-NN, experiments)
tests/      unit tests of the from-scratch code (pytest, 22 tests)
features/   cached feature matrices {method}_{split}_X.npy / _y.npy / _ids.npy,
            feature_dictionary.json (one entry per column of ALL) and extraction cost files
results/    tables as CSV (table_1_1 ... table_1_5), chosen settings (JSON), confusion matrices, figures/
notebooks/  demo_table_1_3.ipynb: reproduces Table 1.3 from the cached features in about a minute
report/     milestone reports (PDF)
splits/     train.csv, val.csv, test.csv (image_id, label, breed, species) and split_summary.json
```

## Data and splits

Oxford-IIIT Pet (7,349 images, 37 breeds), downloaded with `torchvision.datasets.OxfordIIITPet`
to `/content/data`. The official trainval list is split 80/20 into TRAIN (2,944) and VAL (736),
stratified by breed with seed 42; the official test list is TEST (3,669). Everything is fitted on
TRAIN, every choice is made on VAL, and TEST is evaluated once.

## How to reproduce (Google Colab)

The code expects the project at `/content/drive/MyDrive/cse480-project` and the images at
`/content/data/oxford-iiit-pet` (most scripts accept `--project` and `--img-dir` to change this).

```python
# setup cell, after every runtime restart
from google.colab import drive; drive.mount('/content/drive')
from torchvision.datasets import OxfordIIITPet
OxfordIIITPet('/content/data', split='trainval', download=True)
OxfordIIITPet('/content/data', split='test', download=True)
```

```bash
cd /content/drive/MyDrive/cse480-project
python src/make_splits.py            # Step 1: index files in splits/
python -m pytest tests -q            # 22 tests of the from-scratch code
python src/exp_preprocessing.py      # Table 1.1, results/final_preprocessing.json   (~16 min, CPU)
python src/extract_handcrafted.py    # Method 1: handcrafted features                (~2 min, CPU)
python src/extract_backbone.py       # Method 2: ViT-B/16 features                   (~1.5 min, T4 GPU)
python src/extract_bovw.py           # Method 3: SIFT + k-means bag of visual words  (~13 min, CPU)
python src/build_all.py              # ALL matrix + features/feature_dictionary.json
python src/exp_knn.py                # Tables 1.2 and 1.3, confusion matrices
pip install mrmr_selection && python src/exp_mrmr.py   # Table 1.4
python src/make_cost_table.py        # Table 1.5 and the accuracy-versus-cost figure
```

Quick check without the full pipeline: open `notebooks/demo_table_1_3.ipynb` and run all cells.
It recomputes Table 1.3 from `features/` and compares every value with `results/table_1_3_knn_grid.csv`.

## Main settings

- Preprocessing (chosen on VAL): resize to 64x64, no filter, no contrast change, no normalisation.
- Handcrafted: colour moments + 16-bin RGB + 18-bin hue histograms (90); uniform LBP P=8, R=1 on the
  full image and a 4x4 grid (170); GLCM, 16 levels, distances 1 and 3, mean and range over 4 angles (20);
  HOG 16-px cells, 2x2 blocks, 9 bins, L2-Hys (324); pooled HOG over a 2x2 grid (144).
- Backbone: torchvision `vit_b_16`, weights `IMAGENET1K_V1`, frozen, [CLS] token after the final
  LayerNorm (768), 224x224 input with ImageNet normalisation.
- BoVW: OpenCV SIFT on 224x224 grey images; k-means on at most 200 TRAIN descriptors per image;
  vocabulary size 100 (chosen on VAL from 100/200/500); L1-normalised word histograms.
- mRMR: `mrmr_selection` 0.2.8 `mrmr_classif` (F-statistic relevance, absolute Pearson redundancy,
  ratio), fitted on TRAIN, k chosen on VAL from 20/50/100.
- K-NN: features standardised with TRAIN statistics, K in {3, 5, 9, 15} x {Euclidean, cosine}
  chosen on VAL, majority vote with ties broken by the nearest neighbour.

## Milestone tags

- `m1-final`: Milestone 1 submission
- `m2-final`: Milestone 2 submission
