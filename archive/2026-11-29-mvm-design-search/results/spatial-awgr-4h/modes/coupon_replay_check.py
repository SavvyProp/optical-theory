"""Source-specific single-tone small-signal verification of the split-step DFG aperture."""
from dataclasses import replace
import json,numpy as np
from calibrated_banks import inputs,SectionRing,configured,walks,strength
from aperture import pump_profile
from weak import HERE

def run():
    c,f,d,card,fc,cm=inputs();out=[]
    for ns in (3,6,12):
        q=replace(configured(c,d),steps=ns,slices=ns);r=SectionRing(q,7709,device=d)
        u=(np.arange(3*r.fs)-r.fs)/r.fs
        for i,j in ((0,0),(0,r.k-1),(r.k-1,0),(r.k-1,r.k-1),(r.k//2,r.k//2)):
            low=np.ascontiguousarray(1.e-4*np.exp(2j*np.pi*j*u));pump=np.ascontiguousarray(1.e-4*np.exp(2j*np.pi*(i+j)*u));idler=np.zeros_like(low)
            r.evolve(low,idler,pump)
            actual=np.mean(idler*np.exp(-2j*np.pi*i*u))/1.e-8
            analytic=r.pair_response(i,j)*np.mean(pump_profile(d))
            out.append(dict(i=i,j=j,slices=ns,small_coupling_field=float(actual.real),analytic=float(analytic),relative_amplitude_discrepancy=float(abs(abs(actual)-abs(analytic))/abs(analytic))))
    z=dict(coupon=card['key'],geometry_index=card['geometry_index'],source=card['coupon'],tests=out,
           note='CW Fourier tooth tests isolate the guide. Finite rectangular windows, output filters and dense RMS require their own loading calculations.')
    (HERE/'source-guide-aperture-replay-check.json').write_text(json.dumps(z,indent=1)+'\n')
    return [(n,max(v['relative_amplitude_discrepancy'] for v in out if v['slices']==n)) for n in (3,6,12)]
if __name__=='__main__':print(run())
