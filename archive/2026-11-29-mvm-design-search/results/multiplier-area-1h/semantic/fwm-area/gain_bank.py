"""Pay explicit gain-die fanout to reduce input-dependent saturation, then test unretrained x."""
from dataclasses import asdict
from itertools import product
import json
from continuous import measure
from area import HERE
from packed import append
from tagged_dfg import Setting


def main():
    dest=HERE/'gain-bank-validation.jsonl';done={json.dumps(r['config'],sort_keys=True) for r in map(json.loads,dest.read_text().splitlines())} if dest.exists() else set()
    for n,k,seed in ((32,1,82377),(32,4,82377),(64,1,82377),(64,4,82377),(32,1,75129),(32,4,75129),(64,1,75129),(64,4,75129)):
        for b,w,t,a in ((250000,.75,.55,.62),(380000,.8,.60,.63),(550000,.75,.52,.65),(750000,.7,.5,.65)):
            for fan,margin in ((2,.19),(4,.19),(4,.30),(2,.30)):
                s=Setting(width=n,group=k,groups=max(1,8//k),write_angle=w,tag_angle=t,input_tap=a,brightness=b,
                          return_filter='release_only',margin_db=margin,calibrate_stage=True,matrix_seed=seed,
                          waveform_seed=3*seed,matter_seed=11*seed,amplifier_parallelism=fan,
                          matrix_class='complex_dense' if seed!=82377 else 'real_dense',data_extra_loss_db_m=1.)
                key=json.dumps(asdict(s),sort_keys=True)
                if key not in done:append(dest,measure(s))

if __name__=='__main__':main()
