# Input splitting on the same two dense matrices

Only the optical input distributor changes in each column. Both devices use the same seven vectors and the same two independent 1,024 × 1,024 matrices (seed 1024883). The matrix guides are 10.25 mm long, the step is 145 ps, and the launch interval is 6.7 ns. The output collector and the 3 mm output switches are identical within each width. The weight return is 1.7 dB, amortized over 96 vectors. Each cell shows modeled fJ/real MAC, total dense on-chip mm² and two-stage field RMS.

| Input arrangement | 64 rows per step, 280 nonlinear guides | 32 rows per step, 152 nonlinear guides |
|---|---:|---:|
| On-chip passive delay tree | [8.09 / 123.0 / 20.5%](../matched/results/m64-tree.json) | [10.42 / 130.0 / 21.8%](../matched/results/m32-tree.json) |
| Programmable extraction, four-copy bursts | [8.41 / 114.0 / 20.5%](../replay/results/119-64-holdout.json) | [11.28 / 95.6 / 22.0%](../matched/results/m32-other-burst.json) |
| Programmable extraction, eight-copy bursts | [8.29 / 126.7 / 20.5%](../matched/results/m64-other-burst.json) | [10.86 / 108.3 / 21.9%](../replay/results/120-32-holdout.json) |
| Fixed tap, four-copy bursts | [10.73 / 114.0 / 20.8%](../matched/results/m64-fixed-four.json) | [14.32 / 95.6 / 28.2%](../matched/results/m32-fixed-four.json) |
| Longest arm per input in fiber | [8.49 / 111.0 / 20.5%](../matched/results/m64-fiber-arm.json) | [10.63 / 105.3 / 21.9%](../matched/results/m32-fiber-arm.json) |
| Complete temporal splitter in fiber | [9.32 / 100.2 / 20.5%](../matched/results/m64-fiber-tree.json) | [11.52 / 81.8 / 22.3%](../matched/results/m32-fiber-tree.json) |

The programmable and fixed taps each use eight on-chip signal loops. The passive input designs use zero on-chip signal loops. The external long-arm option uses 16 additional signal-fiber ports. The full fiber tree uses 24. All designs retain the on-chip connections to external matrix-weight storage. The area figures exclude the external fiber and its phase stabilization. [Input layout and optical tolerances](../input_comparison.md)
