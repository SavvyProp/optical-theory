"""Calibrate gain on independent vectors and stress the native guard-band readout."""
import json
from dataclasses import asdict
from itertools import product
from packed import append,getrow
from tagged_dfg import Setting
from area import HERE


def main():
    file=HERE/'guarded-validation.jsonl'
    done={json.dumps(asdict(Setting(**r['config'])),sort_keys=True) for r in map(json.loads,file.read_text().splitlines())} if file.exists() else set()
    # Stronger nonlinear drives reduce the transfer demanded from the final gain die.
    shapes=[(32,2,2,1),(32,2,2,4),(64,2,2,1),(64,2,2,4),(32,4,1,4),(64,4,1,1)]
    settings=[(.6,.42,.5,200000),(.8,.42,.65,180000),(.8,.56,.65,180000),
              (1.0,.6,.65,115000),(.65,.45,.64,320000),(.65,.45,.52,240000),(.56,.36,.55,220000)]
    for margin,seed in product((.25,.45,.10),(83019,61146)):
        for write,tag,tap,bright in settings:
            for n,m,sf,k in shapes:
                s=Setting(width=n,group=k,groups=max(1,8//k),packed_rows=m,stride_factor=sf,
                          write_angle=write,tag_angle=tag,input_tap=tap,brightness=bright,calibrate_stage=True,margin_db=margin,
                          matrix_seed=seed,waveform_seed=13*seed,matter_seed=5*seed,complex_probes=seed%2==1)
                key=json.dumps(asdict(s),sort_keys=True)
                if key not in done: append(file,getrow(s))

if __name__=='__main__':main()
