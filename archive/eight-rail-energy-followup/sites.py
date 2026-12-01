"""Occupied optical sites for the selected input-amplified K=1024 replays."""
from dataclasses import replace
import json
from pathlib import Path
import sys

root = Path.cwd()
baseline = root / "archive/2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/eight-rail-split/training-evaluation"
sys.path.insert(0, str(baseline))
import area

deskew = {}
for path in sorted((root / "archive/eight-rail-forward-energy/results").glob("*.json")):
    old = json.loads(path.read_text()).get("result", {})
    options = old.get("options", {})
    if options.get("rf_group") == 2:
        deskew[options["rf_mm"]] = old["rf_drive"]["deskew_area_mm2"]

rows = []
for rf_mm, row_mm, input_mm in [(3, 5, 0), (4, 4.2, .6), (4.5, 4.5, .85), (5, 4.5, .85), (5, 5, 1)]:
    area.FAST_MM = rf_mm
    area.RESTORER = replace(area.RESTORER, length_mm=row_mm)
    geometry, _ = area.prior(8, 200)
    layout = area.area(8, 4, 200., write=True, guide_mm=.75)
    extra = {}
    if input_mm:
        input_opa = replace(area.RESTORER, length_mm=input_mm)
        extra = area.audit(geometry, input_opa, None)["restoration_components_mm2"].copy()
        # This is an added bank; both existing native ports are already costed.
        extra.pop("removed_terminal_gain")
    total = layout["area_mm2"] + deskew[rf_mm] + sum(extra.values())
    rows.append(dict(rf_mm=rf_mm, row_mm=row_mm, input_mm=input_mm,
                     base_trainable_mm2=layout["area_mm2"], rf_deskew_mm2=deskew[rf_mm],
                     extra_input_sites_mm2=extra, total_mm2=total,
                     useful_tops_per_mm2=313.00776/total))
Path(__file__).with_name("sites.json").write_text(json.dumps(rows, indent=2) + "\n")
