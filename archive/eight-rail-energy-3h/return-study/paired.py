"""Reuse the actual depleted 770 nm pulse successively in the input and row OPAs.

Each pair has a long off-chip input-to-row link and short on-chip row-to-input
link. Two pump packets support the two interleaved native vectors in a 13.4 ns
cycle. Each guide keeps its separate native signal path.
"""
import argparse
from collections import deque
from dataclasses import replace
import json
import math
from pathlib import Path
import sys
import time
from unittest.mock import patch

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import replay
from ledger import Pricing, opa_meter, price_stage


def hot_coupling(desired, delivered, cold_fraction):
    """Optimal fixed feedback field amplitude for matched cold and hot source power."""
    if delivered == 0:
        return 0.
    k = (1 - cold_fraction) * desired * delivered
    b = desired**2 + (1 - cold_fraction) * delivered**2
    return 2*k/(b + math.sqrt(max(0.,b*b - 4*k*k)))


def setup_receiver(cell, source, loss_db, cold_fraction, gdd, max_feedback):
    # Convert the donor's predicted residual into the receiver's dimensionless
    # normalized pump field. Each proportionality was fixed by the OPA design.
    normalized_residual = (source.r-source.feed)/source.loop
    normalized_residual *= math.sqrt(cell.slope_opa/source.slope_opa)
    loss_amplitude = 10**(-loss_db/20)
    delivered = normalized_residual * loss_amplitude
    coupling = min(max_feedback, hot_coupling(cell.r, delivered, cold_fraction))
    feed = cell.r - coupling * delivered
    return dict(coupling=coupling, feed=feed, loop=coupling*loss_amplitude,
                return_db=loss_db, return_gdd_ps2=gdd)


def install_link(array, link):
    front, row = array.front, array.gain_cell
    if front is None:
        raise ValueError("A two-OPA path requires the input amplifier.")
    reads = array.settings.amplifier_reads
    if reads < 2 or reads % 2:
        raise ValueError("The two-packet pump residence requires an even epoch.")
    max_feedback = link.get("max_feedback", .90)
    spec_front = setup_receiver(front,row,link["short_db"],2/reads,
                                link.get("short_gdd_ps2",0.),max_feedback)
    spec_row = setup_receiver(row,front,link["long_db"],0,
                              link.get("long_gdd_ps2",0.),max_feedback)
    for cell,spec in ((front,spec_front),(row,spec_row)):
        cell.o = replace(cell.o,coupling=spec["coupling"],return_db=spec["return_db"],
                         return_gdd_ps2=spec["return_gdd_ps2"],reservoir_reads=reads)
        cell.loop = spec["loop"]
        cell.feed = spec["feed"]
    actual_front, actual_row = front.amplify, row.amplify
    prior_rows = deque(maxlen=2)
    sequence = 0
    def front_pass(pre,state,rng):
        nonlocal sequence
        front.res = (None if sequence % reads < 2 else
                     prior_rows[0]*math.sqrt(front.slope_opa/row.slope_opa))
        front.opacalls = 1  # the explicit two-slot reset above sets the fill
        return actual_front(pre,state,rng)
    def row_pass(pre,state,rng):
        nonlocal sequence
        row.res = front.res * math.sqrt(row.slope_opa/front.slope_opa)
        row.opacalls = 1
        out = actual_row(pre,state,rng)
        prior_rows.append(row.res)
        sequence += 1
        return out
    front.amplify = front_pass
    row.amplify = row_pass
    array.rec["input"] = opa_meter(front)
    array.rec["row"] = opa_meter(row)
    # The row has optical input even on vector zero, supplied by its front pump.
    array.rec["row"]["cold_source_optical_pj"] = array.rec["row"]["hot_source_optical_pj"]
    array.rec["serial_design"] = dict(input=spec_front,row=spec_row,packets_per_global_epoch=2)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config",type=Path,required=True)
    parser.add_argument("--out",type=Path,required=True)
    args=parser.parse_args()
    config=json.loads(args.config.read_text())
    link=config.pop("serial_pump")
    base_class=replay.Array
    class SerialArray(base_class):
        def __init__(self,*pos,**kw):
            super().__init__(*pos,**kw)
            install_link(self,link)
    with patch.object(replay,"Array",SerialArray):
        start=time.monotonic()
        result=replay.run(config)
    for stage in result["stages"]:
        ledger=price_stage(stage["raw_meter"],weights_reads=config.get("reads",96),
                           amplifier_reads=config.get("amplifier_reads",2048)//2,
                           pricing=Pricing.for_config(config))
        stage["fj_mac"]=ledger["total_fj_mac"]
        stage["ledger"]=ledger
    result.update(serial_pump=link,elapsed_seconds=time.monotonic()-start)
    args.out.write_text(json.dumps(result,indent=2,allow_nan=False)+"\n")
    print(args.out,[(round(s["fj_mac"],2),round(s["whole_record_rms"],4),
                     round(s["min_local_gain_db"],3)) for s in result["stages"]])

if __name__=="__main__":
    main()
