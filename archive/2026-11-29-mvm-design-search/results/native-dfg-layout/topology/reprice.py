"""Matched loaded handoff, replacing a native gate by the equal-flight passive line.

Same 96-vector cases, pumps, native amplifier, filter, timing and margins as the
archived scalar finalist. Gate-switch residuals are tested separately by the
exchange schedule. The loaded solver carries no light between different inputs
on the data/idler returns and keeps its archived finite-register/output model.
"""
import argparse
import json
import math
import sys
from pathlib import Path

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'results/native-dfg-15min/compiler'))
from handoff import simulate


def main():
    removed_gate_db=.03-10*math.log10(1-1e-4)
    replacement_db=.03*4/10
    parser=argparse.ArgumentParser()
    parser.add_argument('--positive-gain', action='store_true')
    positive=parser.parse_args().positive_gain
    source='gain_headroom.jsonl' if positive else 'holdout.jsonl'
    name='positive_gain.jsonl' if positive else 'matched_energy.jsonl'
    margins=[.34,.61] if positive else [.26,.29]
    inp=ROOT/'results/native-dfg-15min/compiler'/source
    original=[json.loads(s) for s in inp.read_text().splitlines()]
    with (HERE/name).open('w') as out:
        for base in [r for r in original if r['margin_db']==margins]:
            new=simulate(base['seed'],4.,False,calls=96,margin=tuple(margins),gain_db=base['gain_db'],lap_extra=.2-removed_gate_db+replacement_db)
            record=dict(seed=base['seed'],baseline=base,single_switch_each_ring=new,
                    frequency_mhz=833.333333333,removed_gate_db=removed_gate_db,
                    replacement_propagation_db=replacement_db)
            out.write(json.dumps(record,allow_nan=False)+'\n')
            out.flush()


if __name__=='__main__':
    main()
