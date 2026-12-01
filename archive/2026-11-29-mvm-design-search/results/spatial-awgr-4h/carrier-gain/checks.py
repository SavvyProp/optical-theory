"""Verify the complete carrier rail against the original optical law at a matched operating point."""
from dataclasses import replace
import json
import math
import numpy as np
from rail import HERE,Carrier,CarrierRing,Config,Ring,replay,run

def main():
    c=Config(modes=2,teeth=8,parallel=2,noise=True,model_fit='none',samples_per_tooth=6)
    q=Carrier(ase_equiv_thz=0.,group=1,eta=1.,transparency_mw=0.,henry=0.,
              lifetime_ns=-1.2/math.log(.35),rise_ns=.18)
    u=CarrierRing(c,381,carrier=q);H=u.Hset
    theory=q.rise_ns/q.lifetime_ns/(-math.expm1(-q.rise_ns/q.lifetime_ns))*c.sat_pj*H*(-math.expm1(-u.dt/q.lifetime_ns))*c.modes
    assert abs(theory-u.rail_pj)<1e-8
    base=replay(c,491471,9,1);match=run(c,q,491471,9)
    diff=max(abs(x['full_rms']-y['full_rms']) for x,y in zip(base['stages'],match['stages']))
    assert diff<1e-8,diff
    # Charge high-current, finite-ASE and nonzero transparency comparisons on
    # the exact spatial/clock choices previously tested on independent inputs.
    s=next(x for x in map(json.loads,(HERE.parent/'modes/decision-a-96.jsonl').open()) if x.get('name')=='serp128-nsp1.6-96R-180000')
    c=Config(**s['config']);rows=[]
    for family,q in [('perfect injection linear lifetime',q),
                     ('pulsed device assumptions',Carrier()),
                     ('continuous device assumptions',Carrier(cw=True)),
                     ('pulsed lower-saturation energy',Carrier()),
                     ('pulsed lower-saturation energy, two native rails per amplifier',Carrier(group=2))]:
        z=replace(c,sat_pj=4.) if family.startswith('pulsed lower') else c
        rr=run(z,q,527939,96)
        rows.append(dict(label=family,result=rr))
        (HERE/'reference-panel.json').write_text(json.dumps(rows,separators=(',',':'))+'\n')
    (HERE/'invariants.json').write_text(json.dumps(dict(analytic_finite_rise_charge_error_pj=abs(theory-u.rail_pj),
                  original_optical_full_rms_diff=diff),indent=2)+'\n')
if __name__=='__main__':main()
