"""Loaded DFG plus a finite continuous native filter in each read loop and cascade."""
import json
from dataclasses import asdict,replace
from itertools import product
from area import HERE,row_layout
from packed import append
from tagged_dfg import Setting,run


def measure(s):
    det=run(s); noise=run(s,True)
    return dict(config=asdict(s),area=det['nominal_area_mm2'],
                energy=det['energy_fj_mac_per_stage'],gain=min(det['minimum_stage_projected_gain_db']),
                mean_rms=det['measured_two_stage_relative_error'],noisy_rms=noise['measured_two_stage_relative_error'],
                full_packet_mean_rms=det['two_stage_complete_temporal_relative_error'],
                full_packet_noisy_rms=noise['two_stage_complete_temporal_relative_error'],
                rails=[r['rails_fj_mac'] for r in det['stages']],
                raw_release_leak=max(r['max_raw_outside_native_power_at_handoff'] for r in det['stages']))


def main():
    rows=[json.loads(l) for l in (HERE/'guarded-validation.jsonl').read_text().splitlines()]
    subsets={}
    for r in rows:
        c=r['config'];key=(c['width'],c['packed_rows'],c['group'],c['stride_factor']);subsets.setdefault(key,[]).append(r)
    configs=[]
    for shape,data in subsets.items():
        best=min(data,key=lambda q:max(q['energy'])*(1+max(0,q['noisy_rms']/.09-1)*8+max(0,-q['gain'])*5))
        configs.append(Setting(**best['config']))
    # Test single-row, wide native return and no inter-row crosstalk control.
    for n in (32,64):
        for k in (1,4):
            configs.append(Setting(width=n,group=k,write_angle=.8,tag_angle=.46,input_tap=.62,brightness=145000))
    dest=HERE/'continuous-validation.jsonl';done={json.dumps(r['config'],sort_keys=True) for r in map(json.loads,dest.read_text().splitlines())} if dest.exists() else set()
    for margin,seed in product((.20,.4,.05),(13739,41980)):
        for c in configs:
            s=replace(c,groups=max(1,8//c.group),return_filter='continuous',margin_db=margin,calibrate_stage=True,
                      matrix_seed=seed,waveform_seed=3*seed,matter_seed=11*seed,complex_probes=seed%2==1)
            key=json.dumps(asdict(s),sort_keys=True)
            if key not in done: append(dest,measure(s))

if __name__=='__main__':main()
