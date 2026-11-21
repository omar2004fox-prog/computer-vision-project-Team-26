"""
Step 3 - Family A: colour statistics (from scratch with NumPy).

Input : uint8 RGB image (already preprocessed).
Output: 1-D float32 feature vector.

Blocks
  1. moments  : mean, std, skewness, kurtosis for R, G, B, H, S, V   -> 6 x 4 = 24
  2. rgb_hist : RGB_BINS-bin histogram per R, G, B channel           -> 3 x RGB_BINS
  3. hue_hist : HUE_BINS-bin hue histogram (coloured pixels only)    -> HUE_BINS
"""
import numpy as np
import cv2

RGB_BINS = 16      # 256 / 16 = 16 grey levels per bin
HUE_BINS = 18      # OpenCV hue is 0..179 (degrees / 2), so 18 bins = 20 degrees each
SAT_MIN = 30       # hue is meaningless for grey/white/black pixels -> ignore them
VAL_MIN = 30

CHANNELS = ["R", "G", "B", "H", "S", "V"]
MOMENTS = ["mean", "std", "skew", "kurt"]


def moments(channel):
    """Mean, standard deviation, skewness and (excess) kurtosis of one channel.
    skew = E[(x-mu)^3] / sd^3      -> asymmetry of the distribution
    kurt = E[(x-mu)^4] / sd^4 - 3  -> how heavy the tails are (0 for a Gaussian)"""
    x = channel.astype(np.float64).ravel()
    mu = x.mean()
    d = x - mu
    sd = np.sqrt(np.mean(d ** 2))
    if sd < 1e-8:                       # constant channel
        return np.array([mu, 0.0, 0.0, 0.0])
    skew = np.mean(d ** 3) / sd ** 3
    kurt = np.mean(d ** 4) / sd ** 4 - 3
    return np.array([mu, sd, skew, kurt])


def channel_hist(channel, bins, max_value=256):
    """Normalised histogram with `bins` equal-width bins over 0..max_value-1.
    Normalised to sum 1 so images of any size are comparable."""
    idx = (channel.astype(np.int64).ravel() * bins) // max_value
    h = np.bincount(idx, minlength=bins).astype(np.float64)
    return h / max(h.sum(), 1)


def hue_hist(hsv, bins=HUE_BINS):
    """Hue histogram over pixels that actually have a colour (S and V high enough)."""
    mask = (hsv[..., 1] >= SAT_MIN) & (hsv[..., 2] >= VAL_MIN)
    return channel_hist(hsv[..., 0][mask], bins, max_value=180)


def colour_features(img):
    """img: uint8 RGB -> vector of length 24 + 3*RGB_BINS + HUE_BINS."""
    hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV)
    chans = [img[..., 0], img[..., 1], img[..., 2], hsv[..., 0], hsv[..., 1], hsv[..., 2]]
    m = np.concatenate([moments(c) for c in chans])
    rgb = np.concatenate([channel_hist(img[..., c], RGB_BINS) for c in range(3)])
    hue = hue_hist(hsv)
    return np.concatenate([m, rgb, hue]).astype(np.float32)


def colour_feature_names():
    """One name per column, in the same order as colour_features()."""
    names = [f"colour_{c}_{m}" for c in CHANNELS for m in MOMENTS]
    for c in "RGB":
        step = 256 // RGB_BINS
        names += [f"colour_{c}hist_{i*step}-{(i+1)*step-1}" for i in range(RGB_BINS)]
    step = 180 // HUE_BINS
    names += [f"colour_huehist_{i*step*2}-{(i+1)*step*2-1}deg" for i in range(HUE_BINS)]
    return names
