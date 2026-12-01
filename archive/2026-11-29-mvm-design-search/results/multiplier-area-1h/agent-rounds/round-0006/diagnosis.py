"""Replay each physical ablation at frozen mask energies and loaded amplifier settings."""
import numpy as np
from loaded_test import r,fb,l,device,fit_bias,proj
def diagnose(seed,B):
    rng=np.random.default_rng(seed)
    ws,x=l.inputs(rng,B)
    x=x.T if B>1 else x.T.real*np.sqrt(2)
    plans=r.fields(ws,x,'rotation',9)
    truth=l.to_time(x@ws[0].T@ws[1].T,l.NS)
    cal=[(rng.normal(size=(8,r.N))+1j*rng.normal(size=(8,r.N)))/np.sqrt(2) for _ in ws]
    rows=[]
    for i,mode in enumerate(['native-only','extended-idler']):
        biases=[]
        for pair,c,w in zip(plans,cal,ws):
            pre=fb.preamp(pair[i],l.to_time(c,l.NS),'depleted',r.BW)
            biases.append(fit_bias(pre,c@w.T))
        outputs={}
        for model,ase in [('rotation',False),('depleted',False),('depleted',True)]:
            y=l.to_time(x,l.NS)
            noise=np.random.default_rng(seed+71)
            for pair,bias in zip(plans,biases):
                pre=fb.preamp(pair[i],y,model,r.BW)
                _,y,_=fb.receiver(pre,device(bias),noise,r.BW,ase)
            outputs[model,ase]=y
        linear,det,noisy=outputs.values()
        rows.append(dict(**r.common(B,seed,mode),model='counterfactual ablations at identical loaded calibration and identical pumps',
            rotation_no_ASE_full_rms=l.rel(linear,truth),depleted_no_ASE_full_rms=l.rel(det,truth),
            depleted_with_ASE_full_rms=l.rel(noisy,truth),depletion_difference_over_target=np.linalg.norm(det-linear)/np.linalg.norm(truth),
            ASE_difference_over_target=np.linalg.norm(noisy-det)/np.linalg.norm(truth),
            incident_weights_optical_pJ=[r.energy(pair[i]) for pair in plans]))
    return rows
if __name__=='__main__':
    rows=[]
    for B in (1,4):
        rows+=diagnose(r.SEED+B,B)
    r.save(rows)
    for row in rows:print(row['B'],row['compiler'],row['rotation_no_ASE_full_rms'],row['depleted_no_ASE_full_rms'],row['depleted_with_ASE_full_rms'],row['ASE_difference_over_target'])
