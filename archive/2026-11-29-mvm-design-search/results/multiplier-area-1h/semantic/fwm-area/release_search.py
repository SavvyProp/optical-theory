"""Refine the single-row readout by filtering the optical output once after its amplifier."""
from dataclasses import asdict
from itertools import product
import json
from continuous import measure
from area import HERE
from packed import append
from tagged_dfg import Setting


def main():
    dest=HERE/'release-validation.jsonl';done={json.dumps(r['config'],sort_keys=True) for r in map(json.loads,dest.read_text().splitlines())} if dest.exists() else set()
    # Include truly fresh matrices, separately disclosed independent reuse, and
    # two distinct dense complex weight matrices through the same native ports.
    for c,seed in (('real_dense',34311),('complex_dense',16141)):
        for n,k in ((32,1),(32,4),(64,1),(64,4)):
            for w,t,a,b in ((.8,.52,.64,120000),(.80,.60,.6,180000),(.70,.55,.72,220000),(.9,.60,.65,220000),
                            (.75,.58,.7,350000),(.65,.50,.62,360000),(.9,.64,.68,260000)):
                for margin in (.28,.40,.13):
                    s=Setting(width=n,group=k,groups=max(1,8//k),write_angle=w,tag_angle=t,input_tap=a,brightness=b,
                              return_filter='release_only',margin_db=margin,calibrate_stage=True,matrix_seed=seed,
                              waveform_seed=3*seed,matter_seed=11*seed,matrix_class=c,data_extra_loss_db_m=1.)
                    key=json.dumps(asdict(s),sort_keys=True)
                    if key not in done:append(dest,measure(s))

if __name__=='__main__':main()
