"""Fit all addressable signal-to-idler paths on a common launched pump-energy sphere."""
from pathlib import Path
import sys
import json
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'round-0005'))
import finite_band as fb
l=fb.l
from probe import GEO, K, OUT
fb.ALIGN=True
N=l.N
PITCH=.025
SEED=660271
BW=2.
DB=26.
l.DB[:]=[.30,.35]
ci=np.arange(N)
raw=np.arange(2*N-1)[:,None]+ci
j=raw-(N-1)
valid=(j>=0)&(j<N)
osc=2*np.pi*(N-1)/N
def target(w):
    return np.where(valid,w[j%N,ci],0.)
def pumps(a):
    padded=np.empty_like(a,dtype=complex)
    padded[np.arange(2*N-1)[:,None],j%N]=a*(-1.)**raw
    coeff=np.fft.fft(padded,axis=1)/N
    scale=2*np.sqrt(2)/(10**(DB/20)*np.sqrt(l.ETA)*l.PASS*l.COUPLING*np.sqrt(l.SLOPE))
    p=[]
    counts=np.bincount(np.r_[np.arange(33),-np.arange(33)]%N,minlength=N)
    for sign in (1,-1):
        s=sign*np.arange(32,-1,-1)
        loss=10**(-(l.DB[0]*(32-abs(s))+l.DB[1]*abs(s))/20)
        masks=coeff[:,s%N].T*(scale*np.exp(-1j*s*osc)/(loss*counts[s%N]))[:,None]
        p.append((s,np.tile(l.to_time(masks,l.NS),(1,2))))
    return p
def energy(p):
    return sum(np.sum(abs(q)**2)/l.NS for _,q in p)*l.PUMP_PHOTON_FJ/1000
def response(p,x,model):
    return fb.band(fb.preamp(p,x,model,BW),(N-1)/2,BW)*10**(DB/20)
def fit(w,extended,model,steps):
    t=target(w)
    eye=l.to_time(np.eye(N),l.NS)
    def fn(a):
        y=np.fft.fft(response(pumps(a),eye,model),axis=1)/l.NS
        return np.where(valid|extended,y[ci,j%l.NS],0.)
    a,h,_=l.iterate(t.astype(complex),t,fn,steps,4)
    return a,h
def fields(ws,x,model,steps):
    plans=[]
    for w in ws:
        a,h=fit(w,False,model,steps)
        b,k=fit(w,True,model,steps)
        budget=energy(pumps(a))
        b*=np.sqrt(budget/energy(pumps(b)))
        plans.append((pumps(a),pumps(b),h,k))
    return plans
def common(B,seed,mode):
    return dict(B=B,seed=seed,compiler=mode,useful_MACs_per_stage=N*N*B,
        area_kind='lower_bound',area_mm2=GEO['area_mm2'],area_ledger='geometry',
        physical_scope=GEO['physical_scope'])
def save(rows):
    path=HERE/'measurements.json'
    d=json.loads(path.read_text()) if path.exists() else dict(seed=SEED,
       settings=dict(width=N,pitch_GHz=25,amp_nominal_db=DB,poles_per_filter=2,corner_THz=BW,
          port_photons_per_tooth=l.BRIGHT,return_loss_db=l.DB,conversion_slope=l.SLOPE,
          seed_policy='two independent row-normalized signed Gaussian matrices per seed; real B=1, complex B=4'),
       geometry=GEO,rows=[])
    d['rows'].extend(rows)
    path.write_text(json.dumps(d,indent=2,allow_nan=False)+'\n')
def experiment(B,seed,model,steps):
    ws,x=l.inputs(np.random.default_rng(seed),B)
    if B==1:x=x.real*np.sqrt(2)
    ref=l.to_time(x.T@ws[0].T@ws[1].T,l.NS)
    plans=fields(ws,x,model,steps)
    rows=[]
    for i,mode in enumerate(['native-only','extended-idler']):
        y=l.to_time(x.T,l.NS)
        for pair in plans:y=response(pair[i],y,model)
        rows.append(dict(**common(B,seed,mode),model=model+' isolated packets, causal filters, noiseless fixed scalar amplifier, undepleted readout',steps=steps,
            two_stage_full_rms=l.rel(y,ref),two_stage_native_rms=l.rel(fb.native(y),fb.native(ref)),
            incoming_weight_optical_pJ_vector=[energy(pair[i]) for pair in plans]))
    save(rows)
    return rows
if __name__=='__main__':
    for B in (1,4):
        print([(r['compiler'],r['two_stage_full_rms']) for r in experiment(B,SEED+B,'weak',4)],flush=True)
