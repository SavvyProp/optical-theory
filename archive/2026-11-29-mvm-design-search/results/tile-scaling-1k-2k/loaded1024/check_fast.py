"""Compare the accelerated arithmetic to two whole archived solver replays."""
import json
from run import HERE, MODELS, OPA, measure, setup
from fast_native import install, uninstall

f=json.loads((MODELS/'size-refine-96-fixed.json').read_text())
rows=[]
for radix,teeth in [(2,68),(3,72)]:
    c,geo=setup(2,radix,teeth,radix,25,'locked',opts=f['opts'])
    vals=[]
    for use_fast in (False,True):
        (install if use_fast else uninstall)()
        z=measure(c,geo,OPA(**f['o']),None,64,f['edge'],131833,3,fit=0)
        vals.append(z['layers'])
    diffs={k:max(abs(a[k]-b[k]) for a,b in zip(*vals)) for k in vals[0][0]}
    assert diffs['whole_record_rms']<1e-6 and diffs['with_1V_gates_fj']<1e-4, diffs
    rows.append(dict(radix=radix,teeth=teeth,absolute_differences=diffs))
(HERE/'fast-native-check.json').write_text(json.dumps(rows,indent=2)+'\n')
print(rows)
