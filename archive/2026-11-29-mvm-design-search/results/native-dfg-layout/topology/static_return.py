"""Loaded two-layer transition loss and direct delivery of new masks each use."""
import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

from static_input import StaticInput, simulate


class Variant(StaticInput):
    added_return_db=0.
    supply_fresh=False
    def __init__(self,*args,**kwargs):
        p=list(args)
        p[7]+=self.added_return_db
        if self.supply_fresh:
            p[8]=0. # Each incident pump is supplied directly. No storage coupler.
        super().__init__(*p,**kwargs)


if __name__=='__main__':
    db=.2-(.03-10*math.log10(1-1e-4)-.012)
    parser=argparse.ArgumentParser()
    parser.add_argument('--retuned',action='store_true')
    retune=parser.parse_args().retuned
    out=Path(__file__).with_name('static_return_retuned.jsonl') if retune else Path(__file__).with_suffix('.jsonl')
    points=[(29.,(.42,.60))] if retune else [(29.,(.26,.29)),(28.5,(.34,.61))]
    with out.open('w') as f,patch('handoff.OpticalStage',Variant):
        for g,trim in points:
            for label,ad,fresh in [('stacked_2x0.10',.2,False),('stacked_2x0.20',.4,False),('supplied',0.,True)]:
                Variant.added_return_db=ad
                Variant.supply_fresh=fresh
                for seed in (101,9026):
                    Variant.fits=[]
                    row=simulate(seed,4.,False,calls=96,margin=trim,gain_db=g,lap_extra=db)
                    row.update(variant=label,extra_return_db=ad,supplied=fresh,basis_fit=Variant.fits)
                    f.write(json.dumps(row,allow_nan=False)+'\n');f.flush()

