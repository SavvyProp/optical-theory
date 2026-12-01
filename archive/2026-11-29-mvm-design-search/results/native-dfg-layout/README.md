# Four-guide DFG footprint study

[Design report and complete drawing set](../../design/fourier64-direct-dfg/README.md) · [Geometry and bend checks](geometry/README.md) · [Switch and packet tests](topology/README.md) · [Static-input gain and pump-loading tests](topology/static-input.md)

The current packed-array estimate uses the dedicated on-chip component rectangles and moves weight reuse into external fiber. The nominal static-input layout needs 39.21 mm² before eight pump interfaces and exclusive routing, or 46.59 mm² with the four sets of weight-loop controls kept on chip. The original placement sweep reports standalone die rectangles at the same four physical guides and 64 × 64 width. Most cases use a 1.2 ns issue period. [Packed site ledger](placement/fiber-area.json) · [Standalone placement table](placement/comparison.csv) · [Component coordinates](placement/plans.json)

Run `python results/native-dfg-layout/placement/fiber_area.py` to reproduce the bounds from the saved placements. The optional `--interface-area-mm2` argument charges the specified site area at each of the eight fiber endpoints. The full placement command below also regenerates the default packed site ledger.

From the repository root, use a Python environment with NumPy, SciPy and Matplotlib, a C++17 compiler named `c++`, and Poppler for combining the drawing sheets.

```sh
export OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python results/native-dfg-layout/placement/run.py
python results/native-dfg-layout/placement/flight.py
python results/native-dfg-layout/placement/draw.py
```

The driver compiles its rectangle packer into a temporary directory, tries deterministic orderings and die widths, rejects layouts that overrun a native loop's estimated feeder budget, and checks all primitive and reserved sites for overlaps. Coordinates are expressed in millimeters from the lower-left die corner. The floorplan labels combine nearby components into circuit blocks. The primitive-coordinate ledger retains the individual devices. The additional passive die area and lateral projected area are separate fields in each stacked case.

An optically paired data/idler coil is costed at equal passive length. Its data feeder adds 85.17 µm relative to the idler. After extraction any additional difference in feeder lengths must be corrected to preserve the 0.625 ps offset. The area search reserves the maximum remaining coil extent minus any stated straight-line core credit. It retains a 5 mm path-length reserve in each native ring after a separate Manhattan feeder screen. This geometry and the source-to-output routes still require an optical/RF process design kit and a detailed router. The drawing of each pump bank shows its full reserved optical length. Assembled access paths replace the corresponding length during final trimming.

The full-packet tests reuse the three-wave kernel and operating settings in the [parent campaign](../native-dfg-15min/loaded/README.md). Complete reproduction commands appear in each sub-study. The static-input stacked results charge a pair of extra pump transitions on every pump return. The supplied-mask case uses the full incident pulse energy directly, bypassing the resident write coupler.
