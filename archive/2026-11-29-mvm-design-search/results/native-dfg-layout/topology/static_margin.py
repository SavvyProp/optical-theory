"""Scalar static-input gain-margin panel at the same native brightness."""
import argparse
import json
import math
from pathlib import Path
from unittest.mock import patch

from static_input import StaticInput,simulate


if __name__=='__main__':
    db=.2-(.03-10*math.log10(1-1e-4)-.012)
    parser=argparse.ArgumentParser()
    parser.add_argument('--holdout',action='store_true')
    new=parser.parse_args().holdout
    out=Path(__file__).with_name('static_holdout.jsonl') if new else Path(__file__).with_suffix('.jsonl')
    conditions=[(29.,(.42,.60))] if new else [(29.,(.42,.60)),(29.,(.39,.56)),(28.5,(.39,.61))]
    seeds=(45017,66229) if new else (9026,36117,101,9283)
    with out.open('w') as f,patch('handoff.OpticalStage',StaticInput):
        for g,trim in conditions:
            for seed in seeds:
                r=simulate(seed,4.,False,calls=96,margin=trim,gain_db=g,lap_extra=db)
                f.write(json.dumps(r,allow_nan=False)+'\n');f.flush()
