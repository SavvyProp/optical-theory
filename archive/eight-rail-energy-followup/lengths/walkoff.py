"""Full 1024-wide type-II read with a specified fractional group-index mismatch."""
import argparse
from functools import partial
import json
from pathlib import Path
import runpy
import sys
from unittest.mock import patch

parser = argparse.ArgumentParser(allow_abbrev=False)
parser.add_argument("--mismatch-fraction", type=float, required=True)
parser.add_argument("--input-preamp", action="store_true", help="Use the shared input-amplifier replay.")
args, forwarded = parser.parse_known_args()
repo = Path.cwd()
training = repo / "archive/2026-11-29-mvm-design-search/results/tile-scaling-1k-2k/eight-rail-split/training-evaluation"
sys.path.insert(0, str(training))
import type_ii_read as tile
from aperture import NG_P, NG_S, NG_I
from bus_material import ModalCoupon

# Preserve the pump-signal and pump-partial group-delay slopes in the same
# proportion. The comparison fixes normalized efficiency and both loss rates.
indices = dict(ng_signal=NG_S, ng_high=NG_S + args.mismatch_fraction * (NG_P - NG_S),
               ng_idler=NG_S + args.mismatch_fraction * (NG_I - NG_S))
solver = (repo / "archive/eight-rail-energy-followup/input_gain.py" if args.input_preamp
          else repo / "archive/eight-rail-forward-energy/soa_replay.py")
out = Path(forwarded[forwarded.index("--out") + 1])
sys.argv = [str(solver), *forwarded]
with patch.object(tile, "Coupon", partial(ModalCoupon, **indices)):
    runpy.run_path(str(solver), run_name="__main__")
data = json.loads(out.read_text())
data.update(group_indices=indices, mismatch_fraction=args.mismatch_fraction)
out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
