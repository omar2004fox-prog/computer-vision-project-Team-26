"""
Step 8 - ALL = handcrafted | backbone | bovw, concatenated column-wise.

Checks that every method has its rows in the same image order (via the saved ids) before joining,
then writes features/all_{split}_X/_y/_ids.npy and the combined feature_dictionary.json, in which
"index" is the column number in ALL.

Run:  !python src/build_all.py
"""
import argparse
import json
from pathlib import Path

import numpy as np

METHODS = ("handcrafted", "backbone", "bovw")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="/content/drive/MyDrive/cse480-project")
    args = ap.parse_args()
    F = Path(args.project) / "features"

    for split in ("train", "val", "test"):
        ids = [np.load(F / f"{m}_{split}_ids.npy") for m in METHODS]
        ys = [np.load(F / f"{m}_{split}_y.npy") for m in METHODS]
        for m, i, y in zip(METHODS[1:], ids[1:], ys[1:]):
            assert (i == ids[0]).all(), f"{m} {split}: rows are in a different image order!"
            assert (y == ys[0]).all(), f"{m} {split}: labels differ!"
        X = np.concatenate([np.load(F / f"{m}_{split}_X.npy") for m in METHODS], axis=1)
        np.save(F / f"all_{split}_X.npy", X.astype(np.float32))
        np.save(F / f"all_{split}_y.npy", ys[0])
        np.save(F / f"all_{split}_ids.npy", ids[0])
        print(f"ALL {split:5s}: {X.shape}", flush=True)

    combined, offset, blocks = [], 0, {}
    for m in METHODS:
        entries = json.loads((F / f"feature_dictionary_{m}.json").read_text())
        blocks[m] = {"start": offset, "stop": offset + len(entries)}
        for e in entries:
            combined.append({**e, "index": offset + e["index"], "method_index": e["index"]})
        offset += len(entries)
    assert [e["index"] for e in combined] == list(range(len(combined)))
    (F / "feature_dictionary.json").write_text(json.dumps(combined, indent=1))
    (F / "all_columns.json").write_text(json.dumps(blocks, indent=2))
    print("method columns in ALL:", blocks)
    print(f"feature_dictionary.json: {len(combined)} entries")


if __name__ == "__main__":
    main()
