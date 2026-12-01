"""Measure finite returned modal fields under changing same-W cohort sizes and two physical schedules."""
from dataclasses import replace
import json
from area import HERE
from tagged_dfg import Setting
from parity_dfg import trial
from packed import append


if __name__=='__main__':
    data=list(map(json.loads,(HERE/'parity-validation.jsonl').read_text().splitlines()))
    row=min((r for r in data if r['config']['group']==4 and r['config']['width']==32 and r['gain']>=0),key=lambda r:r['full_packet_noisy_rms'])
    base=Setting(**{k:v for k,v in row['config'].items() if k in Setting.__dataclass_fields__});out=HERE/'parity-reuse.jsonl'
    done={(r['config']['matrix_seed'],r['config']['group'],r['config']['resident_matrix_train']) for r in map(json.loads,out.read_text().splitlines())} if out.exists() else set()
    for seed in (base.matrix_seed,41337):
        for k in (2,4,8,16,32):
            for train in (False,True):
                s=replace(base,group=k,groups=1,passive_accumulator=True,resident_matrix_train=train,
                          data_extra_loss_db_m=1.,pump_extra_loss_db_m=2.,matrix_seed=seed)
                if (seed,k,train) in done: continue
                try: measured=trial(s,.0001)
                except ValueError as exc:
                    if 'needs active gain' not in str(exc):raise
                    measured=trial(replace(s,passive_accumulator=False),.0001)
                    measured['read_gain_reinstalled_for_long_native_parking']=True
                append(out,measured)
