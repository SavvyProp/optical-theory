"""Write the same-matrix, same-clock input replay comparison for both widths."""
from pathlib import Path
import json
from area import HERE, occupied


def main():
    lines=["# Input splitting on the same two dense matrices","",
           "Only the optical input distributor changes in each column. Both devices use the same seven vectors and the same two independent 1,024 × 1,024 matrices (seed 1024883). The matrix guides are 10.25 mm long, the step is 145 ps, and the launch interval is 6.7 ns. The output collector and the 3 mm output switches are identical within each width. The weight return is 1.7 dB, amortized over 96 vectors. Each cell shows modeled fJ/real MAC, total dense on-chip mm² and two-stage field RMS.","",
           "| Input arrangement | 64 rows per step, 280 nonlinear guides | 32 rows per step, 152 nonlinear guides |",
           "|---|---:|---:|"]
    methods=(("On-chip passive delay tree","tree"),("Programmable extraction, four-copy bursts","variable4"),
             ("Programmable extraction, eight-copy bursts","variable8"),("Fixed tap, four-copy bursts","fixed-four"),
             ("Longest arm per input in fiber","fiber-arm"),("Complete temporal splitter in fiber","fiber-tree"))
    for title,method in methods:
        cells=[]
        for m,reference in ((64,"119-64-holdout"),(32,"120-32-holdout")):
            native="variable4" if m==64 else "variable8"
            if method==native:
                path=HERE/"replay/results"/(reference+".json")
            else:
                label="other-burst" if method.startswith("variable") else method
                path=HERE/"matched/results"/f"m{m}-{label}.json"
            if not path.exists():
                cells.append("Pending")
                continue
            r=json.loads(path.read_text())
            assert r["spec"]["seed"]==1024883 and r["spec"]["calls"]==7
            area=occupied(r,"low")
            cells.append(f'[{r["mean_total_fj"]:.2f} / {area["area_mm2"]:.1f} / {r["two_stage_rms"]:.1%}](../{path.relative_to(HERE)})')
        lines.append("| "+" | ".join([title,*cells])+" |")
    lines+=["","The programmable and fixed taps each use eight on-chip signal loops. The passive input designs use zero on-chip signal loops. The external long-arm option uses 16 additional signal-fiber ports. The full fiber tree uses 24. All designs retain the on-chip connections to external matrix-weight storage. The area figures exclude the external fiber and its phase stabilization. [Input layout and optical tolerances](../input_comparison.md)"]
    (HERE/"matched/README.md").write_text("\n".join(lines)+"\n")


if __name__=="__main__":
    main()
