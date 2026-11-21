"""
Feature dictionary: one JSON entry per feature column.
Schema of every entry:
  index         : column number in the method's matrix (0-based)
  name          : unique, readable column name
  method        : "handcrafted" | "backbone" | "bovw"
  family        : sub-group (colour, lbp, glcm, hog, phog, vit, bovw)
  computation   : how the value is computed, in words
  preprocessing : preprocessing applied before extraction
  resolution    : image size the feature was computed at
"""
import re

import features_colour as fc
import features_texture as ft
import features_hog as fh


def describe(name):
    """Plain-language description of a handcrafted feature column, from its name."""
    m = re.fullmatch(r"colour_([RGBHSV])_(mean|std|skew|kurt)", name)
    if m:
        what = {"mean": "mean", "std": "standard deviation", "skew": "skewness E[(x-mu)^3]/sd^3",
                "kurt": "excess kurtosis E[(x-mu)^4]/sd^4 - 3"}[m[2]]
        return f"{what} of the {m[1]} channel over all pixels (RGB 0-255; OpenCV HSV: H 0-179, S/V 0-255)"
    m = re.fullmatch(r"colour_([RGB])hist_(\d+)-(\d+)", name)
    if m:
        return (f"fraction of pixels whose {m[1]} value is in [{m[2]}, {m[3]}] "
                f"({fc.RGB_BINS}-bin histogram, sums to 1)")
    m = re.fullmatch(r"colour_huehist_(\d+)-(\d+)deg", name)
    if m:
        return (f"fraction of coloured pixels (S >= {fc.SAT_MIN}, V >= {fc.VAL_MIN}) with hue in "
                f"[{m[1]}, {m[2]}] degrees ({fc.HUE_BINS}-bin hue histogram, sums to 1)")
    lbp = (f"uniform rotation-invariant LBP, P={ft.LBP_P}, R={ft.LBP_R}; codes 0..{ft.LBP_P} = "
           f"number of neighbours >= centre, {ft.LBP_P + 1} = non-uniform")
    m = re.fullmatch(r"lbp_full_code(\d+)", name)
    if m:
        return f"fraction of all pixels with LBP code {m[1]} ({lbp})"
    m = re.fullmatch(r"lbp_cell(\d)(\d)_code(\d+)", name)
    if m:
        return (f"fraction of pixels in grid cell (row {m[1]}, col {m[2]}) of a "
                f"{ft.GRID[0]}x{ft.GRID[1]} grid with LBP code {m[3]} ({lbp})")
    m = re.fullmatch(r"glcm_d(\d+)_(\w+)_(mean|range)", name)
    if m:
        agg = "mean" if m[3] == "mean" else "max - min"
        return (f"{agg} over angles 0/45/90/135 deg of GLCM {m[2]}, distance {m[1]} px, "
                f"{ft.GLCM_LEVELS} grey levels, symmetric and normalised")
    hog = (f"{fh.CELL}x{fh.CELL}-px cells, {fh.BLOCK}x{fh.BLOCK}-cell blocks (stride 1 cell), "
           f"{fh.BINS} unsigned orientation bins, L2-Hys block normalisation")
    m = re.fullmatch(r"hog_blk(\d+)_(\d+)_cell(\d)(\d)_bin(\d)", name)
    if m:
        lo = int(m[5]) * 180 // fh.BINS
        return (f"HOG value of block (row {m[1]}, col {m[2]}), cell ({m[3]},{m[4]}) inside the block, "
                f"orientation {lo}-{lo + 180 // fh.BINS} deg ({hog})")
    m = re.fullmatch(r"phog_reg(\d)(\d)_cell(\d)(\d)_bin(\d)", name)
    if m:
        lo = int(m[5]) * 180 // fh.BINS
        return (f"pooled HOG: mean over all blocks in region (row {m[1]}, col {m[2]}) of a "
                f"{fh.POOL_GRID[0]}x{fh.POOL_GRID[1]} grid of the block value at cell ({m[3]},{m[4]}), "
                f"orientation {lo}-{lo + 180 // fh.BINS} deg ({hog})")
    raise ValueError(f"no description for {name}")


def handcrafted_entries(family_names, families, cfg, start=0):
    entries, i = [], start
    prep = (f"resize to {cfg['size']}x{cfg['size']} (INTER_AREA); filter={cfg['filter']}; "
            f"contrast={cfg['contrast']}; intensity normalisation={cfg['normalize']}; "
            f"grey = OpenCV RGB2GRAY for LBP/GLCM/HOG")
    for fam in families:
        for name in family_names[fam]:
            entries.append({"index": i, "name": name, "method": "handcrafted", "family": fam,
                            "computation": describe(name), "preprocessing": prep,
                            "resolution": f"{cfg['size']}x{cfg['size']}"})
            i += 1
    return entries
