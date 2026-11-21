"""
Step 1 - Fixed TRAIN / VAL / TEST index files (run once; every later step reads them).

The official trainval list is split 80/20 into TRAIN and VAL, stratified by breed, seed 42.
The official test list is TEST. Writes splits/{train,val,test}.csv, per_class_counts.csv
and split_summary.json.

Run (after the dataset is downloaded to /content/data):  !python src/make_splits.py
"""
import json
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

SEED = 42
VAL_FRACTION = 0.2
ANN = Path("/content/data/oxford-iiit-pet/annotations")
OUT_DIR = Path("/content/drive/MyDrive/cse480-project/splits")


def read_official_list(txt_path):
    """One row per line 'Abyssinian_100 1 1 1' = image name, class id 1..37, species, breed id."""
    rows = []
    for line in txt_path.read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        name, class_id, species, _ = line.split()
        rows.append({"image_id": name,
                     "label": int(class_id) - 1,              # 0..36
                     "breed": name.rsplit("_", 1)[0],
                     "species": "cat" if species == "1" else "dog"})
    return pd.DataFrame(rows)


trainval = read_official_list(ANN / "trainval.txt")
test = read_official_list(ANN / "test.txt")

train, val = train_test_split(trainval, test_size=VAL_FRACTION,
                              stratify=trainval["label"], random_state=SEED)

# leakage checks: no image may be in two splits, every breed in every split
a, b, c = set(train.image_id), set(val.image_id), set(test.image_id)
assert not (a & b) and not (a & c) and not (b & c), "splits overlap!"
assert train.label.nunique() == val.label.nunique() == test.label.nunique() == 37

OUT_DIR.mkdir(parents=True, exist_ok=True)
for name, df in [("train", train), ("val", val), ("test", test)]:
    df.sort_values("image_id").to_csv(OUT_DIR / f"{name}.csv", index=False)

pd.DataFrame({"train": train.breed.value_counts(),
              "val": val.breed.value_counts(),
              "test": test.breed.value_counts()}).sort_index() \
  .to_csv(OUT_DIR / "per_class_counts.csv")

sizes = {"train": len(train), "val": len(val), "test": len(test),
         "total": len(train) + len(val) + len(test)}
(OUT_DIR / "split_summary.json").write_text(
    json.dumps({"seed": SEED, "val_fraction": VAL_FRACTION, "sizes": sizes}, indent=2))
print(sizes)
