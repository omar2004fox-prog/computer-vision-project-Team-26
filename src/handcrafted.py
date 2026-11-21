"""
All handcrafted features for one image or one split, organised by family:
  colour (Family A), lbp + glcm (Family B), hog + phog (Family C).
Extraction runs in parallel over images with joblib.
"""
import numpy as np
from joblib import Parallel, delayed

import preprocessing as pp
import features_colour as fc
import features_texture as ft
import features_hog as fh

FAMILIES = ["colour", "lbp", "glcm", "hog", "phog"]


def extract_one(image_id, cfg, img_dir=pp.IMG_DIR):
    img = pp.preprocess(pp.load_rgb(image_id, img_dir), cfg)
    grey = ft.to_grey(img)
    hog_full, hog_pooled = fh.hog_features(img)
    return {
        "colour": fc.colour_features(img),
        "lbp": ft.lbp_features(grey).astype(np.float32),
        "glcm": ft.glcm_features(grey).astype(np.float32),
        "hog": hog_full,
        "phog": hog_pooled,
    }


def extract_split(image_ids, cfg, img_dir=pp.IMG_DIR, n_jobs=-1):
    """Returns {family: matrix (n_images x n_features)}."""
    rows = Parallel(n_jobs=n_jobs)(delayed(extract_one)(i, cfg, img_dir) for i in image_ids)
    return {f: np.stack([r[f] for r in rows]) for f in FAMILIES}


def combine(feats, families=FAMILIES):
    """Concatenate families column-wise, e.g. 'all handcrafted'."""
    return np.concatenate([feats[f] for f in families], axis=1)


def family_names(image_size):
    tex = ft.texture_feature_names()
    n_lbp = len(tex) - 2 * len(ft.GLCM_DIST) * len(ft.GLCM_STATS)
    hog_full, hog_pooled = fh.hog_feature_names(image_size)
    return {"colour": fc.colour_feature_names(), "lbp": tex[:n_lbp], "glcm": tex[n_lbp:],
            "hog": hog_full, "phog": hog_pooled}
