"""Read the two measured, independent-wavelength SFG maps in Xin et al. Fig. 2."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial import cKDTree


C_NM_THZ = 299792.458
OFFSETS_THZ = (np.arange(132) - 65.5) * 0.024


class MeasuredMap:
    def __init__(self, raster, colors, levels, limits):
        self.img = np.asarray(Image.open(raster).convert("RGB"))
        self.color = cKDTree(colors)
        self.levels = levels
        self.y_low, self.y_high = limits

    def row(self, center_nm, out_nm):
        wavelengths = C_NM_THZ / (C_NM_THZ / center_nm + OFFSETS_THZ)
        if wavelengths.min() < 1480 or wavelengths.max() > 1580:
            raise ValueError("Input teeth lie outside measured figure.")
        if not self.y_low <= out_nm <= self.y_high:
            raise ValueError("Output wavelength lies outside measured figure.")
        h, w, _ = self.img.shape
        x = np.rint((wavelengths - 1480) / 100 * (w - 1)).astype(int)
        y = round((out_nm - self.y_low) / 40 * (h - 1))
        _, color_ix = self.color.query(self.img[y, x].astype(float))
        return self.levels[color_ix]

    def best(self, centers, outputs=None):
        best = None
        for center in centers:
            for dest in [center] if outputs is None else outputs:
                data = self.row(center, dest)
                harmonic = 0 if np.min(data) == 0 else 1 / np.mean(1 / data)
                if best is None or harmonic > best["harmonic_power"]:
                    best = dict(input_center_nm=float(center), output_nm=float(dest),
                        harmonic_power=float(harmonic), minimum_power=float(data.min()),
                        median_power=float(np.median(data)), maximum_power=float(data.max()),
                        teeth_at_least_half_peak=int((data >= 0.5).sum()))
        return best


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("paper", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as work:
        prefix = Path(work) / "fig"
        subprocess.run(["pdfimages", "-f", "2", "-l", "2", "-png",
                        str(args.paper), str(prefix)], check=True)
        source = lambda i: Path(f"{prefix}-{i:03d}.png")
        bar = np.asarray(Image.open(source(15)).convert("RGB"))
        # In the extracted PDF objects both the maps and the colorbar have low
        # coordinate first. Some raster colors cover several neighboring levels.
        # Use the center of the color plateau rather than one arbitrary end.
        scale = np.median(bar[:, 70:170], axis=1)
        colors, inverse = np.unique(scale, axis=0, return_inverse=True)
        levels = np.bincount(inverse, weights=np.linspace(0, 1, len(scale))) / np.bincount(inverse)
        uniform = MeasuredMap(source(11), colors, levels, (1480, 1520))
        apod = MeasuredMap(source(12), colors, levels, (1570, 1610))
        result = dict(source="https://arxiv.org/pdf/2202.12469",
            coordinates="Fig. 2(b), abscissa TM idler, ordinate TE signal; coordinate labels in nm",
            slot_spacing_GHz=24., teeth=132, span_THz=float(np.ptp(OFFSETS_THZ)),
            uniform_same_carrier=uniform.best(np.arange(1493, 1502.02, 0.02)),
            apodized_fixed_1530nm_in=apod.best([1530.], np.arange(1588., 1597., 0.02)),
            uniform_fixed_1530nm_in=uniform.best([1530.], np.arange(1496., 1505., 0.02)))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
