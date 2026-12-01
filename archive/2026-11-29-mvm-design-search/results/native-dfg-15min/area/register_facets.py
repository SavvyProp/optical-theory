"""Join finite native time registers to finite internal mode rejection in the same evaluation."""
import json
import itertools
from registers import simulate,HERE
with (HERE/'register_facets.jsonl').open('w') as handle:
    for (period,loss),er,seed in itertools.product([(1088.,.989),(1200.,1.08)],(40.,30.,20.),(101,36117)):
        ans=simulate(period,loss,seed,180000,.2,1.5,True,facet=er,up=8,steps=4)
        handle.write(json.dumps(ans)+'\n');handle.flush()
        print(period,er,seed,max(ans['wall_fj_mac']),ans['pair_rms'],flush=True)
