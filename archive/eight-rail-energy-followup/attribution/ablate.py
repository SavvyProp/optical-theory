"""Reprice one matrix-guide model parameter at a time at the original 9 mm/43 dB point."""
import argparse
from contextlib import nullcontext
from dataclasses import asdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace
from unittest.mock import patch

parser = argparse.ArgumentParser()
parser.add_argument("model", choices=["scalar", "slope", "bare", "native", "full", "ideal_return", "unity_group"])
parser.add_argument("--calls", type=int, default=2)
parser.add_argument("--out", type=Path)
args = parser.parse_args()
here = Path("archive/2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/eight-rail-split/training-evaluation").resolve()
sys.path.insert(0, str(here))
import type_ii_read as tile
from bus_material import ModalCoupon

opts = json.loads((here.parent/"rf9-selected-heldout-L2.json").read_text())["options"]
opts["calls"] = args.calls
m = args.model
if m == "slope":
    opts["slope"] = tile.strength(tile.Coupon(length_mm=.75), 25.0)
d = tile.Coupon(length_mm=.75, native_db_cm=0 if m in ("bare", "unity_group") else .5,
                high_db_cm=0 if m in ("bare", "unity_group", "native") else 1.)
if m == "unity_group":
    d = ModalCoupon(**asdict(d), ng_signal=2.4, ng_idler=2.4, ng_high=2.4)
records = []
class Core(tile.MaterialBanks):
    def __init__(self, config, weights, seed):
        config = config.copy()
        if m == "ideal_return":
            for k in ("lap_db","idler_db","last_signal_return_db","last_idler_return_db"):
                config[k] -= .25
        super().__init__(config, weights, seed, coupon=d)
        records.append(dict(actual_slope=self.slope, lap_power_loss_db=config["lap_db"],
                            guide_native_db=d.native_db_cm*d.length_mm/10))
class Full(tile.wave.RestoredBank, Core):
    pass
cm = nullcontext() if m in ("scalar", "slope") else patch.object(tile.wave, "RestoredBank", Full)
with cm:
    result = tile.wave.run(SimpleNamespace(**opts))
doc = dict(model=m, base="original rf9-selected-heldout-L2", original_vacuum_model=True,
           coupon=asdict(d) if m not in ("scalar", "slope") else None, compiled=records, result=result)
out = args.out or (Path(__file__).parent / (m + ".json"))
out.write_text(json.dumps(doc, indent=2)+"\n")
