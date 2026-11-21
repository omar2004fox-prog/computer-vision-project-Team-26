"""Tests for Family B. skimage is used ONLY here, as a reference to check our own code."""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from skimage.feature import local_binary_pattern, graycomatrix, graycoprops
from features_texture import (lbp_codes, glcm, glcm_stats, texture_features,
                              texture_feature_names, LBP_P, GLCM_LEVELS)

rng = np.random.default_rng(0)
GREY = rng.integers(0, 256, (64, 64), dtype=np.uint8)
IMG = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)


def test_lbp_matches_skimage_interior():
    for P, R in [(8, 1), (16, 2)]:
        ours = lbp_codes(GREY, P, R)
        ref = local_binary_pattern(GREY, P, R, method="uniform")
        b = R + 1                                   # borders are padded differently
        assert (ours[b:-b, b:-b] == ref[b:-b, b:-b]).mean() > 0.999


def test_lbp_matches_skimage_on_real_photo():
    from skimage import data
    import cv2
    g = cv2.resize(data.camera(), (128, 128), interpolation=cv2.INTER_AREA)
    for P, R in [(8, 1), (16, 2)]:
        ours, ref, b = lbp_codes(g, P, R), local_binary_pattern(g, P, R, "uniform"), R + 1
        assert (ours[b:-b, b:-b] == ref[b:-b, b:-b]).mean() > 0.995   # rare float ties differ


def test_lbp_flat_image_is_all_ones_code():
    codes = lbp_codes(np.full((10, 10), 7, np.uint8))
    assert (codes == LBP_P).all()                  # all neighbours >= centre -> P ones


def test_glcm_matches_skimage():
    q = (GREY.astype(int) * GLCM_LEVELS // 256).astype(np.uint8)
    for d in (1, 3):
        for a in (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
            ref = graycomatrix(q, [d], [a], levels=GLCM_LEVELS, symmetric=True, normed=True)
            ours = glcm(GREY, d, a)
            assert np.allclose(ours, ref[:, :, 0, 0])
            s = glcm_stats(ours)
            for k, name in enumerate(["contrast", "homogeneity", "energy", "correlation"]):
                assert np.isclose(s[k], graycoprops(ref, name)[0, 0])


def test_length_and_names():
    f = texture_features(IMG)
    assert len(f) == len(texture_feature_names())
    assert np.isfinite(f).all()


def test_flat_image_is_safe():
    f = texture_features(np.full((32, 32, 3), 100, np.uint8))
    assert np.isfinite(f).all()
