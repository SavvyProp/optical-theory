"""Compare ordering of independent same-W vectors with a resident matrix pulse train.

The graph of pairwise operations is the same in the two schedules, but train
storage moves the long delay from both native rails to a single weight path.
Compute exact cold-fill, used light, residual mixing and propagation loss.
"""
from dataclasses import replace,asdict
from itertools import product
import json
from area import HERE,row_layout
from continuous import measure
from packed import append
from tagged_dfg import Setting


def layout():
    rows=[]
    for n,m,sf in ((32,2,2),(32,4,1),(64,4,1),(64,2,2),(128,2,1)):
        for k in (1,4,12,32,256):
            for train,merge in ((False,False),(True,False),(True,True)):
                g=row_layout(n,k,packed_rows=m,stride_factor=sf,resident_matrix_train=train,shared_pump_path=merge)
                extra=.299792458/2.2*.320*(n//m-1) if train else 0
                rows.append(g|dict(extra_program_passive_m=extra,nominal_complete_return_db_at_2db_per_m=.30+extra*2+(.06 if train and merge and k>1 else 0),
                                   setup='Each programme/row-address pair remains coherent on the delay at both 860 nm pulse times.'))
    (HERE/'train-geometry.json').write_text(json.dumps(rows,indent=2)+'\n')


def tests():
    dest=HERE/'train-validation.jsonl';done={json.dumps(r['config'],sort_keys=True) for r in map(json.loads,dest.read_text().splitlines())} if dest.exists() else set()
    # Put loss and same-matrix duration in the first-order exploration, then
    # rerun the lowest conditional source settings with a new independent W.
    for seed in (13641,19019):
        for k,atten in ((8,2.),(16,2.),(4,2.),(32,2.),(12,.2),(12,3.),(64,2.)):
            for n,m,sf,pr,ta in ((32,4,1,.55,.37),(64,4,1,.52,.33),(32,2,2,.65,.42),(64,2,2,.6,.4)):
                s=Setting(width=n,packed_rows=m,stride_factor=sf,group=k,groups=1,resident_matrix_train=True,
                          shared_pump_path=True,pump_extra_loss_db_m=atten,data_extra_loss_db_m=2.,
                          calibrate_stage=False,margin_db=.35,return_filter='continuous',
                          write_angle=pr,tag_angle=ta,input_tap=.54,brightness=190000,
                          matrix_seed=seed,waveform_seed=seed*5,matter_seed=seed*19)
                key=json.dumps(asdict(s),sort_keys=True)
                if key not in done:append(dest,measure(s))

if __name__=='__main__': layout();tests()
