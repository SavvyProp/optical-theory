"""Estimate GVD from the native-resolution panel 2(c) of arXiv:2203.04885.

Extract the original page-8 raster using pdfimages as described in README.md.
The y-coordinate varies downwards. Wavelengths use micrometers.
"""
import argparse
import itertools
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image


# Midpoints of the black tick marks. The plotted points at the operating
# wavelengths are excluded wherever their circle or cross obscures the curve.
X_08_UM = 618
PIXELS_PER_UM = 1520
Y_NG_25 = 1075
PIXELS_PER_GROUP_INDEX = 5445
C_UM_PER_PS = 299.792458
CURVES = {
    "pump": dict(color=1, x=(498, 725), y=(1245, 1496), center=.771,
                 anchor_x=[.72, .74, .77, .80, .83, .86], anchor_y=[1271, 1310, 1363, 1402, 1434, 1461],
                 widths=[42, 40, 35, 32, 30, 28], windows=[.018, .025, .034, .045]),
    "signal": dict(color=1, x=(1540, 1928), y=(1370, 1535), center=1.542,
                   anchor_x=[1.43, 1.50, 1.55, 1.60, 1.65], anchor_y=[1431, 1421, 1419, 1421, 1428],
                   widths=[25]*5, windows=[.035, .045, .060, .075]),
    "idler": dict(color=0, x=(1540, 1928), y=(2190, 2340), center=1.542,
                  anchor_x=[1.43, 1.50, 1.55, 1.60, 1.65], anchor_y=[2269, 2269, 2268, 2265, 2261],
                  widths=[25]*5, windows=[.035, .045, .060, .075])
}


def trace(image, curve):
    """Use the center of each isolated colored stroke, rejecting merged markers."""
    xy = []
    color = curve["color"]
    other = [i for i in range(3) if i != color]
    xmin, xmax = curve["x"]
    ymin, ymax = curve["y"]
    for px in range(xmin, xmax + 1):
        wavelength = .8 + (px - X_08_UM) / PIXELS_PER_UM
        rgb = image[ymin:ymax, px]
        keep = (rgb[:, color] > 210) & (rgb[:, other].max(axis=1) < 80)
        expected_y = np.interp(wavelength, curve["anchor_x"], curve["anchor_y"])
        expected_width = np.interp(wavelength, curve["anchor_x"], curve["widths"])
        hits = []
        for _, contiguous in itertools.groupby(enumerate(np.flatnonzero(keep) + ymin), lambda entry: entry[1] - entry[0]):
            stroke = [y for _, y in contiguous]
            center_y = .5 * (stroke[0] + stroke[-1])
            if abs(len(stroke) - expected_width) <= 2.5 and abs(center_y - expected_y) < 8:
                hits.append(center_y)
        if len(hits) == 1:
            group_index = 2.5 - (hits[0] - Y_NG_25) / PIXELS_PER_GROUP_INDEX
            xy.append((wavelength, group_index))
    return np.asarray(xy)


def fit(image, curve):
    points = trace(image, curve)
    wavelength = curve["center"]
    results = []
    for window in curve["windows"]:
        selected = points[np.abs(points[:, 0] - wavelength) <= window]
        for degree in (2, 3):
            coefficients = np.polynomial.polynomial.polyfit(selected[:, 0] - wavelength, selected[:, 1], degree)
            index, slope = coefficients[:2]
            # beta_2 = d(ng/c)/d(omega) = -lambda^2 / (2 pi c^2) * dng/dlambda.
            beta2 = -wavelength**2 * slope * 1e9 / (2 * math.pi * C_UM_PER_PS**2)
            results.append(dict(half_window_um=window, fit_degree=degree, columns=len(selected),
                                index_at_center=index, slope_per_um=slope, beta2_ps2_km=beta2))
    return dict(center_um=wavelength, fits=results)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("figure", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    pixels = np.asarray(Image.open(args.figure).convert("RGB"))
    if pixels.shape != (2728, 3596, 3):
        raise ValueError("Expected the native-resolution 3596 × 2728 Fig. 2 raster from the preprint PDF")
    result = {name: fit(pixels, curve) for name, curve in CURVES.items()}
    encoded = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        args.out.write_text(encoded)
    else:
        print(encoded, end="")


if __name__ == "__main__":
    main()
