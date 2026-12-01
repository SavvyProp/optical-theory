"""Scheduled variable taps spend a block of stored native light between restorations."""
from dataclasses import asdict
from itertools import product
import json
from continuous import measure
from area import HERE
from packed import append
from tagged_dfg import Setting


def main():
    dest=HERE/'block-input-validation.jsonl';done={json.dumps(r['config'],sort_keys=True) for r in map(json.loads,dest.read_text().splitlines())} if dest.exists() else set()
    for seed,kind in ((99731,'real_dense'),(87661,'complex_dense')):
        for n,k in ((32,1),(64,1),(32,4),(64,4)):
            for L,fan,margin in ((4,4,.14),(4,2,.14),(8,4,.14),(4,4,.24),(2,4,.16),(8,2,.24)):
                for b,r,t,tap in ((245000,.78,.54,.62),(360000,.82,.58,.6),(180000,.9,.65,.64)):
                    s=Setting(width=n,group=k,groups=max(1,8//k),write_angle=r,tag_angle=t,input_tap=tap,brightness=b,
                              return_filter='release_only',margin_db=margin,calibrate_stage=True,matrix_seed=seed,matrix_class=kind,
                              waveform_seed=3*seed,matter_seed=11*seed,amplifier_parallelism=fan,
                              data_extra_loss_db_m=1.,input_refill_block=L)
                    key=json.dumps(asdict(s),sort_keys=True)
                    if key not in done:append(dest,measure(s))

if __name__=='__main__':main()
