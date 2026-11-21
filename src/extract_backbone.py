"""
Step 6 - Method 2: frozen ImageNet-pretrained Vision Transformer as a feature extractor.

Network : torchvision ViT-B/16, weights ViT_B_16_Weights.IMAGENET1K_V1 (ImageNet-1k top-1 81.1 %)
Input   : RGB image resized directly to 224 x 224 (no crop, so the whole pet stays in view),
          scaled to [0, 1], ImageNet normalisation mean (0.485, 0.456, 0.406), std (0.229, 0.224, 0.225)
Output  : one 768-d vector per image = the [CLS] token after the final LayerNorm
          (the classification head is replaced by Identity). No training, no fine-tuning.

Writes features/backbone_{split}_X.npy / _y.npy / _ids.npy, feature_dictionary_backbone.json,
extraction_backbone.json (time per image, memory, hardware).

Run (GPU runtime):  !python src/extract_backbone.py
"""
import argparse
import json
import platform
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch import nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms

IMG_DIR = "/content/data/oxford-iiit-pet/images"
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
TFM = transforms.Compose([
    transforms.Resize((224, 224), interpolation=transforms.InterpolationMode.BILINEAR, antialias=True),
    transforms.ToTensor(),                      # uint8 0..255 -> float 0..1, HWC -> CHW
    transforms.Normalize(MEAN, STD),
])


class PetImages(Dataset):
    def __init__(self, ids, img_dir):
        self.ids, self.img_dir = list(ids), img_dir

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        return TFM(Image.open(f"{self.img_dir}/{self.ids[i]}.jpg").convert("RGB"))


def build_model(random_weights=False):
    weights = None if random_weights else models.ViT_B_16_Weights.IMAGENET1K_V1
    model = models.vit_b_16(weights=weights)
    model.heads = nn.Identity()                 # drop the 1000-class layer -> output = CLS token
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)                 # frozen
    return model


@torch.inference_mode()
def extract(model, ids, img_dir, device, batch_size=64, workers=2):
    loader = DataLoader(PetImages(ids, img_dir), batch_size=batch_size, shuffle=False,
                        num_workers=workers, pin_memory=device.type == "cuda")
    out = []
    for x in loader:                            # shuffle=False -> rows stay in split-file order
        out.append(model(x.to(device, non_blocking=True)).float().cpu().numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="/content/drive/MyDrive/cse480-project")
    ap.add_argument("--img-dir", default=IMG_DIR)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--random-weights", action="store_true", help="code test only (no download)")
    args = ap.parse_args()
    proj = Path(args.project)
    out = proj / "features"
    out.mkdir(exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print("device:", device, torch.cuda.get_device_name(0) if device.type == "cuda" else "", flush=True)
    model = build_model(args.random_weights).to(device)
    n_params = sum(p.numel() for p in model.parameters())

    times = {}
    dim = None
    for split in ("train", "val", "test"):
        df = pd.read_csv(proj / f"splits/{split}.csv")
        if device.type == "cuda":
            torch.cuda.synchronize()
        t = time.perf_counter()
        X = extract(model, df.image_id, args.img_dir, device, args.batch_size)
        if device.type == "cuda":
            torch.cuda.synchronize()
        times[split] = time.perf_counter() - t
        dim = X.shape[1]
        np.save(out / f"backbone_{split}_X.npy", X.astype(np.float32))
        np.save(out / f"backbone_{split}_y.npy", df.label.values.astype(np.int64))
        np.save(out / f"backbone_{split}_ids.npy", np.array(df.image_id.tolist(), dtype=str))
        print(f"{split:5s}: {X.shape}  ({times[split]:.0f}s, {times[split] / len(df) * 1000:.1f} ms/img)",
              flush=True)

    weights_name = "random (code test)" if args.random_weights else "ViT_B_16_Weights.IMAGENET1K_V1"
    entries = [{"index": k, "name": f"vit_cls_{k:03d}", "method": "backbone", "family": "vit",
                "computation": f"dimension {k} of the [CLS] token after the final LayerNorm of a frozen "
                               f"torchvision ViT-B/16 ({weights_name}); classification head removed",
                "preprocessing": "RGB, resize to 224x224 (bilinear, antialias, no crop), "
                                 "ToTensor (0-1), ImageNet mean/std normalisation",
                "resolution": "224x224"} for k in range(dim)]
    (out / "feature_dictionary_backbone.json").write_text(json.dumps(entries, indent=1))

    n_total = sum(len(pd.read_csv(proj / f"splits/{s}.csv")) for s in ("train", "val", "test"))
    info = {"method": "backbone", "network": "torchvision vit_b_16", "weights": weights_name,
            "vector": "CLS token after final LayerNorm", "n_features": dim,
            "n_parameters": n_params, "batch_size": args.batch_size,
            "ms_per_image_batched": round(sum(times.values()) / n_total * 1000, 2),
            "bytes_per_image": dim * 4,
            "hardware": {"device": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu",
                         "cpu": platform.machine(), "torch": torch.__version__},
            "peak_gpu_memory_mb": (round(torch.cuda.max_memory_allocated() / 2 ** 20)
                                   if device.type == "cuda" else None)}
    (out / "extraction_backbone.json").write_text(json.dumps(info, indent=2))
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
