"""Stress the complete finite-waveform guard revision on new matrices, brightness and sparse vectors."""
from dataclasses import asdict
from itertools import product
import json
from area import HERE
from packed import append
from tagged_dfg import Setting
from continuous import measure


def main():
    dest=HERE/'holdout-final.jsonl';done={json.dumps(r['config'],sort_keys=True) for r in map(json.loads,dest.read_text().splitlines())} if dest.exists() else set()
    families=(('real_dense','uniform'),('complex_dense','uniform'),('real_dense','equal_power_one_hot'),('real_dense','unit_one_hot'),('rank_one','uniform'),('identity','uniform'))
    # Two seeds held out of both search and the per-W optical scalar gain fit.
    # The expansive calibration set and 25th percentile each have their own rows.
    for seed in (81607,59653):
        for n,k,fan in ((32,1,4),(64,1,4),(32,4,2),(64,4,2)):
            for matrix,x in families:
                for grid,train,pct,margin in ((4,2,50,.20),(4,16,25,.13),(8,16,25,.13)):
                    s=Setting(width=n,group=k,groups=max(1,8//k),write_angle=.75,tag_angle=.55,input_tap=.62,brightness=250000,
                              return_filter='release_only',margin_db=margin,calibrate_stage=True,matrix_seed=seed,matrix_class=matrix,
                              waveform_seed=3*seed,matter_seed=11*seed,amplifier_parallelism=fan,data_extra_loss_db_m=1.,
                              input_class=x,output_guard_center=.48,native_margin_fraction=.125,samples_per_tooth=grid,
                              calibration_samples=train,calibration_percentile=pct)
                    key=json.dumps(asdict(s),sort_keys=True)
                    if key not in done:append(dest,measure(s))

if __name__=='__main__':main()
