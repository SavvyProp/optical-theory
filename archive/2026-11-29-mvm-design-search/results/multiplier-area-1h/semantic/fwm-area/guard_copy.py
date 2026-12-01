"""Price a passive three-arm temporal guard and test the optical field after filtering."""
from dataclasses import asdict
from itertools import product
import json
from continuous import measure
from area import HERE
from packed import append
from tagged_dfg import Setting


def main():
    dest=HERE/'guard-copy-validation.jsonl';done={json.dumps(r['config'],sort_keys=True) for r in map(json.loads,dest.read_text().splitlines())} if dest.exists() else set()
    for seed,c in ((82377,'real_dense'),(75129,'complex_dense'),(98715,'real_dense')):
        for n,k in ((32,1),(64,1),(32,4),(64,4)):
            for b,frac,margin in ((.65,.25,.15),(.48,.25,.15),(.65,.125,.15),(.48,.125,.2),(.8,.125,.18),(.8,.4,.18)):
                for bright,w,t in ((250000,.75,.55),(350000,.82,.58)):
                    s=Setting(width=n,group=k,groups=max(1,8//k),write_angle=w,tag_angle=t,input_tap=.62,brightness=bright,
                              return_filter='release_only',margin_db=margin,calibrate_stage=True,matrix_seed=seed,matrix_class=c,
                              waveform_seed=3*seed,matter_seed=11*seed,amplifier_parallelism=4,
                              data_extra_loss_db_m=1.,output_guard_center=b,native_margin_fraction=frac)
                    key=json.dumps(asdict(s),sort_keys=True)
                    if key not in done:append(dest,measure(s))

if __name__=='__main__':main()
