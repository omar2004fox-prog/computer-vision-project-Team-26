"""
Step 2 - Preprocessing, implemented from scratch with NumPy.

Pipeline order (one fixed order, each step can be switched on/off):
    load RGB -> resize -> filter -> contrast -> normalise

Allowed library use: image loading (PIL), resizing (cv2.resize) and colour conversion
(cv2.cvtColor for grey / HSV). Everything else (filters, histograms, equalisation,
stretching, normalisation) is our own code.
"""
import numpy as np
import cv2
from PIL import Image
from numpy.lib.stride_tricks import sliding_window_view

IMG_DIR = "/content/data/oxford-iiit-pet/images"


# ---------------------------------------------------------------- loading / resizing
def load_rgb(image_id, img_dir=IMG_DIR):
    """Load an image as uint8 RGB (some files are greyscale or CMYK)."""
    return np.array(Image.open(f"{img_dir}/{image_id}.jpg").convert("RGB"))


def resize(img, size):
    """Resize to size x size. INTER_AREA averages pixels, the right choice for shrinking."""
    return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA)


# ---------------------------------------------------------------- filters
def _windows(img, k):
    """Every k x k neighbourhood of every pixel. Shape: (H, W, [C], k, k).
    Borders are padded by reflection so the output keeps the input size."""
    r = k // 2
    pad = [(r, r), (r, r)] + [(0, 0)] * (img.ndim - 2)
    padded = np.pad(img.astype(np.float32), pad, mode="reflect")
    return sliding_window_view(padded, (k, k), axis=(0, 1))


def mean_filter(img, k=3):
    """Replace each pixel by the average of its k x k neighbourhood (box blur)."""
    out = _windows(img, k).mean(axis=(-2, -1))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def gaussian_kernel(k, sigma):
    """2-D Gaussian weights: close pixels count more than far ones. Sums to 1."""
    ax = np.arange(k) - k // 2
    g = np.exp(-(ax ** 2) / (2 * sigma ** 2))
    kernel = np.outer(g, g)
    return kernel / kernel.sum()


def gaussian_filter(img, k=5, sigma=1.0):
    out = (_windows(img, k) * gaussian_kernel(k, sigma)).sum(axis=(-2, -1))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def median_filter(img, k=3):
    """Replace each pixel by the median of its neighbourhood. Removes salt-and-pepper
    noise while keeping edges sharper than mean/Gaussian blurring."""
    out = np.median(_windows(img, k), axis=(-2, -1))
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


# ---------------------------------------------------------------- histograms (own code)
def histogram(channel, bins=256):
    """Count how many pixels have each intensity 0..255."""
    hist = np.zeros(bins, dtype=np.int64)
    np.add.at(hist, channel.ravel().astype(np.int64), 1)
    return hist


def _equalize_channel(ch):
    hist = histogram(ch)
    cdf = np.cumsum(hist)
    cdf_min = cdf[np.nonzero(cdf)[0][0]]          # first non-zero value of the CDF
    n = ch.size
    if n == cdf_min:                              # flat image: nothing to equalise
        return ch.copy()
    lut = np.rint((cdf - cdf_min) / (n - cdf_min) * 255)
    return np.clip(lut, 0, 255).astype(np.uint8)[ch]


def _stretch_channel(ch, low_pct=2, high_pct=98):
    """Map the low_pct..high_pct percentile range linearly onto 0..255.
    Percentiles (not min/max) so a few extreme pixels don't decide the stretch."""
    cdf = np.cumsum(histogram(ch)) / ch.size
    lo = int(np.searchsorted(cdf, low_pct / 100))
    hi = int(np.searchsorted(cdf, high_pct / 100))
    if hi <= lo:
        return ch.copy()
    out = (ch.astype(np.float32) - lo) / (hi - lo) * 255
    return np.clip(np.rint(out), 0, 255).astype(np.uint8)


def _on_value_channel(img, fn):
    """Apply a contrast function to the V (brightness) channel of HSV only, so the
    colours (hue, saturation) are not changed - important for our colour features."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    hsv[..., 2] = fn(hsv[..., 2])
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2RGB)


def equalize(img):
    return _on_value_channel(img, _equalize_channel)


def stretch(img, low_pct=2, high_pct=98):
    return _on_value_channel(img, lambda v: _stretch_channel(v, low_pct, high_pct))


# ---------------------------------------------------------------- normalisation
def _zscore_channel(v):
    """z-score one channel, clip to [-3, 3], map back to 0..255."""
    x = v.astype(np.float32)
    z = np.clip((x - x.mean()) / (x.std() + 1e-6), -3, 3)
    return np.rint((z + 3) / 6 * 255).astype(np.uint8)


def normalize(img):
    """Per-image intensity normalisation: z-score the V (brightness) channel only,
    so every image gets the same average brightness and contrast, while hue and
    saturation (the pet's colour) are kept. (A first version normalised R, G and B
    separately; it removed the colour cast of the pet, so it was replaced.)"""
    return _on_value_channel(img, _zscore_channel)


# ---------------------------------------------------------------- full pipeline
FILTERS = {None: lambda im: im, "mean": mean_filter, "gaussian": gaussian_filter,
           "median": median_filter}
CONTRAST = {None: lambda im: im, "equalize": equalize, "stretch": stretch}

BASELINE = {"size": 128, "filter": None, "contrast": None, "normalize": False}


def preprocess(img, cfg=BASELINE):
    """Apply one configuration, e.g. {"size": 96, "filter": "median",
    "contrast": None, "normalize": False}."""
    out = resize(img, cfg["size"])
    out = FILTERS[cfg["filter"]](out)
    out = CONTRAST[cfg["contrast"]](out)
    if cfg["normalize"]:
        out = normalize(out)
    return out
