"""
Family C: gradient descriptors (from scratch with NumPy).
Input: uint8 RGB image (preprocessed) -> grey. Output: 1-D float32 vector.

  HOG        : Histogram of Oriented Gradients with L2-Hys block normalisation
  pooled HOG : the normalised block descriptors averaged over a coarse grid of regions
               (far fewer numbers, more tolerant to the pet's position)
"""
import numpy as np
import cv2

CELL = 16          # pixels per cell side  (128 / 16 = 8 x 8 cells)
BLOCK = 2          # cells per block side  (2 x 2 cells = 32 x 32 pixels)
BINS = 9           # orientation bins over 0..180 degrees (20 degrees each)
POOL_GRID = (2, 2) # pooled HOG: average blocks inside a 2 x 2 grid of regions
EPS = 1e-5


def to_grey(img):
    return cv2.cvtColor(img, cv2.COLOR_RGB2GRAY) if img.ndim == 3 else img


def gradients(grey):
    """Central differences [-1, 0, 1]. Borders get 0 gradient.
    Returns magnitude and UNSIGNED orientation in [0, 180) degrees
    (a dark->bright edge and a bright->dark edge count as the same direction)."""
    g = grey.astype(np.float64)
    gy = np.zeros_like(g); gx = np.zeros_like(g)
    gy[1:-1, :] = g[2:, :] - g[:-2, :]
    gx[:, 1:-1] = g[:, 2:] - g[:, :-2]
    mag = np.hypot(gx, gy)
    ori = np.rad2deg(np.arctan2(gy, gx)) % 180
    return mag, ori


def cell_histograms(mag, ori, cell=CELL, bins=BINS):
    """Each pixel votes its gradient magnitude into the orientation bin it falls in.
    Output shape: (cells_y, cells_x, bins); each histogram is divided by the cell area."""
    H, W = mag.shape
    cy, cx = H // cell, W // cell
    mag, ori = mag[:cy * cell, :cx * cell], ori[:cy * cell, :cx * cell]
    b = np.minimum((ori / (180 / bins)).astype(int), bins - 1)          # bin index per pixel
    onehot = np.zeros((cy * cell, cx * cell, bins))
    np.put_along_axis(onehot, b[..., None], mag[..., None], axis=2)      # magnitude in its bin
    # sum over the pixels of each cell
    hist = onehot.reshape(cy, cell, cx, cell, bins).sum(axis=(1, 3))
    return hist / (cell * cell)


def l2_hys(v):
    """L2 normalise, clip at 0.2 (so one strong edge cannot dominate), renormalise."""
    v = v / np.sqrt(np.sum(v ** 2) + EPS ** 2)
    v = np.minimum(v, 0.2)
    return v / np.sqrt(np.sum(v ** 2) + EPS ** 2)


def block_descriptors(hist, block=BLOCK):
    """Overlapping blocks of block x block cells, stride = 1 cell, each L2-Hys normalised.
    Normalising per block makes the descriptor robust to local lighting/contrast.
    Output shape: (blocks_y, blocks_x, block, block, bins)."""
    cy, cx, bins = hist.shape
    by, bx = cy - block + 1, cx - block + 1
    out = np.empty((by, bx, block, block, bins))
    for r in range(by):
        for c in range(bx):
            out[r, c] = l2_hys(hist[r:r + block, c:c + block])
    return out


def hog(grey):
    mag, ori = gradients(grey)
    return block_descriptors(cell_histograms(mag, ori))


def pooled_hog(blocks, grid=POOL_GRID):
    """Average the block descriptors inside each region of a coarse grid."""
    out = []
    for band in np.array_split(blocks, grid[0], axis=0):
        for region in np.array_split(band, grid[1], axis=1):
            out.append(region.mean(axis=(0, 1)).ravel())
    return np.concatenate(out)


def hog_features(img):
    """Returns (full HOG vector, pooled HOG vector)."""
    blocks = hog(to_grey(img))
    return blocks.ravel().astype(np.float32), pooled_hog(blocks).astype(np.float32)


def hog_feature_names(image_size=128):
    n = image_size // CELL - BLOCK + 1
    full = [f"hog_blk{r}_{c}_cell{i}{j}_bin{k}"
            for r in range(n) for c in range(n)
            for i in range(BLOCK) for j in range(BLOCK) for k in range(BINS)]
    pooled = [f"phog_reg{r}{c}_cell{i}{j}_bin{k}"
              for r in range(POOL_GRID[0]) for c in range(POOL_GRID[1])
              for i in range(BLOCK) for j in range(BLOCK) for k in range(BINS)]
    return full, pooled
