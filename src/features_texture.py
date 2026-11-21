"""
Family B: texture descriptors (from scratch with NumPy).
Input: uint8 RGB image (preprocessed) -> converted to grey. Output: 1-D float32 vector.

  LBP  : uniform, rotation-invariant LBP (P neighbours on a circle of radius R)
         histogram on the full image + one histogram per cell of a GY x GX grid
  GLCM : grey-level co-occurrence matrix for each distance and angle;
         5 statistics, summarised over the 4 angles by their mean and range
"""
import numpy as np
import cv2

# ---- chosen settings
LBP_P, LBP_R = 8, 1           # 8 neighbours on a circle of radius 1 pixel
GRID = (4, 4)                 # 4 x 4 cells
GLCM_LEVELS = 16              # quantise 256 grey levels to 16 -> 16 x 16 matrix
GLCM_DIST = (1, 3)            # pixel distances
GLCM_ANGLES = (0, np.pi / 4, np.pi / 2, 3 * np.pi / 4)
GLCM_STATS = ("contrast", "homogeneity", "energy", "correlation", "entropy")


def to_grey(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img


# ============================================================ LBP
def lbp_codes(grey, P=LBP_P, R=LBP_R):
    """Uniform rotation-invariant LBP code for every pixel (values 0..P+1).
    1. Sample P points on a circle of radius R around each pixel (bilinear interpolation).
    2. Bit = 1 if the neighbour >= centre pixel.
    3. 'Uniform' pattern = at most 2 changes 0->1 / 1->0 around the circle.
       Uniform patterns get code = number of 1-bits (0..P); all others share code P+1."""
    g = grey.astype(np.float64)
    H, W = g.shape
    pad = int(np.ceil(R)) + 1
    gp = np.pad(g, pad, mode="edge")
    rows = np.arange(H)[:, None] + pad
    cols = np.arange(W)[None, :] + pad

    bits = np.empty((P, H, W), dtype=bool)
    for p in range(P):                         # loop over the P neighbours only (vectorised over pixels)
        dy = np.round(-R * np.sin(2 * np.pi * p / P), 5)   # round away float noise (1e-16)
        dx = np.round(R * np.cos(2 * np.pi * p / P), 5)
        y, x = rows + dy, cols + dx
        y0, x0 = np.floor(y).astype(int), np.floor(x).astype(int)
        fy, fx = y - y0, x - x0
        val = (gp[y0, x0] * (1 - fy) * (1 - fx) + gp[y0, x0 + 1] * (1 - fy) * fx
               + gp[y0 + 1, x0] * fy * (1 - fx) + gp[y0 + 1, x0 + 1] * fy * fx)
        bits[p] = val >= g - 1e-9        # tolerance: float rounding must not flip ties

    ones = bits.sum(axis=0)
    transitions = (bits != np.roll(bits, -1, axis=0)).sum(axis=0)
    return np.where(transitions <= 2, ones, P + 1)


def lbp_hist(codes, P=LBP_P):
    h = np.bincount(codes.ravel(), minlength=P + 2).astype(np.float64)
    return h / max(h.sum(), 1)


def lbp_features(grey, P=LBP_P, R=LBP_R, grid=GRID):
    """Full-image histogram + one histogram per grid cell (keeps WHERE texture is)."""
    codes = lbp_codes(grey, P, R)
    feats = [lbp_hist(codes, P)]
    for band in np.array_split(codes, grid[0], axis=0):
        for cell in np.array_split(band, grid[1], axis=1):
            feats.append(lbp_hist(cell, P))
    return np.concatenate(feats)


# ============================================================ GLCM
def glcm(grey, distance, angle, levels=GLCM_LEVELS):
    """Symmetric, normalised co-occurrence matrix: P[i, j] = probability that a pixel
    with level i has a neighbour with level j at the given distance and angle."""
    q = (grey.astype(np.int64) * levels) // 256              # quantise to 0..levels-1
    dr = int(round(np.sin(angle) * distance))
    dc = int(round(np.cos(angle) * distance))
    H, W = q.shape
    a = q[max(0, -dr):H - max(0, dr), max(0, -dc):W - max(0, dc)]   # reference pixels
    b = q[max(0, dr):H - max(0, -dr) or None, max(0, dc):W - max(0, -dc) or None]  # neighbours
    m = np.bincount((a * levels + b).ravel(), minlength=levels * levels)
    m = m.reshape(levels, levels).astype(np.float64)
    m = m + m.T                                                # symmetric: (i,j) and (j,i)
    return m / max(m.sum(), 1)


def glcm_stats(P):
    L = P.shape[0]
    i, j = np.meshgrid(np.arange(L), np.arange(L), indexing="ij")
    contrast = np.sum(P * (i - j) ** 2)                        # local intensity variation
    homogeneity = np.sum(P / (1 + (i - j) ** 2))               # closeness to the diagonal
    energy = np.sqrt(np.sum(P ** 2))                           # uniformity / orderliness
    mu_i, mu_j = np.sum(i * P), np.sum(j * P)
    sd_i = np.sqrt(np.sum(P * (i - mu_i) ** 2))
    sd_j = np.sqrt(np.sum(P * (j - mu_j) ** 2))
    correlation = (np.sum(P * (i - mu_i) * (j - mu_j)) / (sd_i * sd_j)
                   if sd_i > 1e-12 and sd_j > 1e-12 else 1.0)   # linear dependency of neighbours
    nz = P[P > 0]
    entropy = -np.sum(nz * np.log2(nz))                        # randomness
    return np.array([contrast, homogeneity, energy, correlation, entropy])


def glcm_features(grey):
    """For each distance: mean and range (max - min) of every statistic over the 4 angles.
    Mean = rotation-invariant texture strength; range = how directional the texture is."""
    out = []
    for d in GLCM_DIST:
        s = np.stack([glcm_stats(glcm(grey, d, a)) for a in GLCM_ANGLES])   # (4 angles, 5 stats)
        out += [s.mean(axis=0), s.max(axis=0) - s.min(axis=0)]
    return np.concatenate(out)


# ============================================================ public API
def texture_features(img):
    grey = to_grey(img)
    return np.concatenate([lbp_features(grey), glcm_features(grey)]).astype(np.float32)


def texture_feature_names():
    P = LBP_P
    names = [f"lbp_full_code{k}" for k in range(P + 2)]
    for r in range(GRID[0]):
        for c in range(GRID[1]):
            names += [f"lbp_cell{r}{c}_code{k}" for k in range(P + 2)]
    for d in GLCM_DIST:
        for agg in ("mean", "range"):
            names += [f"glcm_d{d}_{s}_{agg}" for s in GLCM_STATS]
    return names
