"""Single-row readout passes all generated light directly to the next optical stage."""
from dataclasses import asdict
from itertools import product
import json
from continuous import measure
from area import HERE
from packed import append
from tagged_dfg import Setting


def main():
    dest=HERE/'bypass-validation.jsonl';done={json.dumps(r['config'],sort_keys=True) for r in map(json.loads,dest.read_text().splitlines())} if dest.exists() else set()
    for seed,margin in product((13739,41980,97703),(.20,.37)):
        for w,t,a,b in ((.65,.4,.55,180000),(.8,.52,.64,120000),(.56,.36,.55,220000)):
            for n,k in ((32,1),(32,4),(64,1),(64,4)):
                s=Setting(width=n,group=k,groups=max(1,8//k),write_angle=w,tag_angle=t,input_tap=a,brightness=b,
                          return_filter='bypass',margin_db=margin,calibrate_stage=True,matrix_seed=seed,
                          waveform_seed=3*seed,matter_seed=11*seed,complex_probes=seed%2==1)
                key=json.dumps(asdict(s),sort_keys=True)
                if key not in done: append(dest,measure(s))

if __name__=='__main__':main()
