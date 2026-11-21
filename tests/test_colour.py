"""Tests for Family A. Run:  python -m pytest tests/test_colour.py -q   (from the project folder)"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
from scipy import stats
from features_colour import (moments, channel_hist, colour_features,
                             colour_feature_names, RGB_BINS, HUE_BINS)

rng = np.random.default_rng(0)
IMG = rng.integers(0, 256, (64, 64, 3), dtype=np.uint8)


def test_moments_match_scipy():
    x = IMG[..., 0]
    mu, sd, sk, ku = moments(x)
    assert np.isclose(mu, x.mean())
    assert np.isclose(sd, x.std())
    assert np.isclose(sk, stats.skew(x.ravel()))
    assert np.isclose(ku, stats.kurtosis(x.ravel()))      # scipy default = excess kurtosis


def test_constant_channel_is_safe():
    assert np.allclose(moments(np.full((8, 8), 50)), [50, 0, 0, 0])


def test_histogram_sums_to_one_and_matches_numpy():
    h = channel_hist(IMG[..., 1], RGB_BINS)
    ref, _ = np.histogram(IMG[..., 1], bins=RGB_BINS, range=(0, 256))
    assert np.isclose(h.sum(), 1)
    assert np.allclose(h, ref / ref.sum())


def test_vector_length_and_names():
    f = colour_features(IMG)
    assert f.shape == (24 + 3 * RGB_BINS + HUE_BINS,)
    assert len(colour_feature_names()) == len(f)
    assert np.isfinite(f).all()


def test_grey_image_has_empty_hue_histogram():
    grey = np.full((32, 32, 3), 128, dtype=np.uint8)
    f = colour_features(grey)
    assert np.allclose(f[-HUE_BINS:], 0)
