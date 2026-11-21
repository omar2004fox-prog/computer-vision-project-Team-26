"""Tests for Family C. skimage.feature.hog is used ONLY here, as a reference."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from skimage.feature import hog as sk_hog
from features_hog import (hog, gradients, hog_features, hog_feature_names,
                          CELL, BLOCK, BINS)

rng = np.random.default_rng(0)
GREY = rng.integers(0, 256, (128, 128), dtype=np.uint8)


def test_hog_matches_skimage():
    ref = sk_hog(GREY, orientations=BINS, pixels_per_cell=(CELL, CELL),
                 cells_per_block=(BLOCK, BLOCK), block_norm="L2-Hys", feature_vector=True)
    ours = hog(GREY).ravel()
    assert ours.shape == ref.shape
    assert np.allclose(ours, ref, atol=1e-6)


def test_vertical_edge_votes_into_0_degree_bin():
    img = np.zeros((32, 32), np.uint8); img[:, 16:] = 255      # dark | bright
    mag, ori = gradients(img)
    assert np.all(ori[mag > 0] == 0)                            # gradient points along x


def test_every_block_has_unit_length():
    blocks = hog(GREY)
    norms = np.sqrt((blocks ** 2).sum(axis=(2, 3, 4)))
    assert np.allclose(norms, 1, atol=1e-4)          # L2-Hys ends with a renormalisation


def test_lengths_and_names():
    img = rng.integers(0, 256, (128, 128, 3), dtype=np.uint8)
    full, pooled = hog_features(img)
    n_full, n_pooled = hog_feature_names(128)
    assert len(full) == len(n_full) and len(pooled) == len(n_pooled)
    assert len(pooled) < len(full)
    assert np.isfinite(full).all() and np.isfinite(pooled).all()


def test_flat_image_is_safe():
    full, pooled = hog_features(np.full((128, 128, 3), 90, np.uint8))
    assert np.isfinite(full).all() and np.allclose(full, 0)
