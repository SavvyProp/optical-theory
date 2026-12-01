"""Propagate independent orthogonal matrices and bounded signed inputs through up to 8 stages."""
from dataclasses import asdict
from pathlib import Path
import json
import math
import sys
import numpy as np
from scipy.fft import dct

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'modes'))
from ring import Config,Ring

def unitary(rng,n):
    q,r=np.linalg.qr(rng.normal(size=(n,n)))
    return q*np.sign(np.diag(r))[None,:]

def reflection(x,y):
    v=x-y
    if np.linalg.norm(v)<1e-12:return np.eye(len(x))
    v/=np.linalg.norm(v)
    return np.eye(len(x))-2*np.outer(v,v)

def port_cases(r,c,kind,rng):
    n=r.n
    if kind=='full-basis':
        # A row-permuted real DCT basis, all but the constant column polytone,
        # orthogonal, RMS 1 per vector, elements bounded in magnitude by sqrt(2).
        X=dct(np.eye(n),type=2,norm='ortho',axis=0).T*math.sqrt(n)
        X=X[rng.permutation(n)]*rng.choice([-1.,1.],n)
        return X,None
    if kind=='focused-signs':
        theta=r.code[None,:]*r.phase[:,rng.integers(r.fs,size=r.m)].T
        signs=np.where(np.real(theta*np.exp(1j*rng.uniform(0,2*np.pi,(r.m,1))))>=0,1.,-1.).ravel()
        x=rng.uniform(-math.sqrt(3),math.sqrt(3),n)
        x*=math.sqrt(n)/np.linalg.norm(x)
        w=unitary(rng,n)
        # First output is a chosen admissible ±1 comb. Spectral norm of W is
        # exactly one, as the left correction is another orthogonal matrix.
        w=reflection(w@x,signs)@w
        if not np.allclose(w@x,signs,atol=4e-12):raise ValueError('Incorrect focused orthogonal construction')
        return np.stack([x,-x]),w
    return rng.uniform(-math.sqrt(3),math.sqrt(3),(128,n)),None

def test(c,seed,kind,depth,calls,*,engine=Ring):
    rng=np.random.default_rng(seed)
    probe=engine(c,seed+1103)
    X,fixed=port_cases(probe,c,kind,rng);n=probe.n
    stages=[];wlist=[];reservoir=[];state=[]
    for j in range(depth):
        stage=probe if j==0 else engine(c,seed+1103+103*j)
        w=fixed if j==0 and fixed is not None else unitary(rng,n)
        stage.program(w)
        warm=stage.encode(rng.uniform(-math.sqrt(3),math.sqrt(3),(3,n)))
        _,stage.pmean,_=stage.flow(warm,rng,training=True)
        stages.append(stage);wlist.append(w);reservoir.append(None)
        state.append(np.full((1,stage.m),math.log(10)/10*min(c.cap_db,c.gain_db+c.trim_db)))
    count=n if kind=='full-basis' else calls
    truthden=np.zeros(depth);fullnum=np.zeros(depth);natnum=np.zeros(depth)
    worst=np.zeros(depth);gainmin=np.full(depth,np.inf)
    power=np.zeros((depth,3));min_ray=np.full(depth,np.inf);max_peak=np.zeros(depth)
    estimates=[[] for _ in stages];chain=np.eye(n);maps=[]
    for w in wlist:chain=w@chain;maps.append(chain)
    for i in range(count):
        x=X[i%len(X)][None,:]
        field=stages[0].encode(x);ytruth=x.copy()
        for j,(s,w) in enumerate(zip(stages,wlist)):
            local_in=np.fft.fft(field[...,s.sl],axis=-1)[...,:s.k]/s.fs/s.code
            local=s.encode(local_in.reshape(1,n).conj()@w.T)[...,s.sl]
            ytruth=ytruth@w.T
            ideal=s.encode(ytruth)[...,s.sl]
            if i%max(1,c.reads)==0:reservoir[j]=None
            pre,res,stats=s.flow(field,rng,reservoir[j])
            if c.reads>1:reservoir[j]=res
            out,clean,state[j],amp,ase=s.amplify(pre,state[j],rng)
            if out is None or not np.isfinite(out).all():raise ValueError('nonfinite propagated field')
            packet=out[...,s.sl];field=out
            observed=np.fft.fft(packet,axis=-1)[...,:s.k].reshape(1,n)/s.fs/np.tile(s.code,s.m)
            err=np.sum(abs(packet-ideal)**2)/s.fs
            den=np.sum(abs(ytruth)**2)
            truthden[j]+=den;fullnum[j]+=err;natnum[j]+=np.sum(abs(observed-ytruth)**2)
            worst[j]=max(worst[j],math.sqrt(err/max(den,1e-15)))
            gain=abs(np.vdot(local,clean[...,s.sl]))/max(1e-20,np.vdot(local,local).real)
            gainmin[j]=min(gainmin[j],20*np.log10(max(1e-20,gain)))
            sigma=np.linalg.norm(observed)/math.sqrt(den)
            min_ray[j]=min(min_ray[j],sigma**2)
            max_peak[j]=max(max_peak[j],float(np.max(abs(ideal)**2)/np.mean(abs(ideal)**2)))
            power[j]+=np.array([stats['pump_pj'],amp,ase])
            if kind=='full-basis':estimates[j].append(observed[0].copy())
    stages_out=[]
    for j in range(depth):
        energy=power[j]/count
        row=dict(h=j+1,rms=math.sqrt(fullnum[j]/truthden[j]),native_rms=math.sqrt(natnum[j]/truthden[j]),
                 worst_vector_full_rms=worst[j],minimum_local_gain_db=gainmin[j],
                 minimum_measured_output_input_power_ratio=min_ray[j],max_target_papr=max_peak[j],
                 cold_fill_period=min(c.reads,count),pump_pj=energy[0],amp_pj=energy[1],ase_pj=energy[2],
                 finite_sequence_fj_mac=energy.sum()*1000/n**2)
        if kind=='full-basis':
            fit=np.asarray(estimates[j]).T@X/count
            row['effective_operator_spectral_error']=np.linalg.norm(fit-maps[j],2)
            sv=np.linalg.svd(fit,compute_uv=False)
            row['observed_operator_singular_range']=[sv.min(),sv.max()]
        stages_out.append(row)
    return dict(seed=seed,kind=kind,width=n,calls=count,depth=depth,config=asdict(c),stages=stages_out)

if __name__=='__main__':
    import argparse
    p=argparse.ArgumentParser();p.add_argument('config',type=Path);p.add_argument('key')
    p.add_argument('--kind',choices=['dense','full-basis','focused-signs'],default='dense')
    p.add_argument('--depth',type=int,default=4);p.add_argument('--seed',type=int,default=1049351);p.add_argument('--calls',type=int,default=96)
    a=p.parse_args();cfg=json.loads(a.config.read_text())[a.key]
    print(json.dumps(test(Config(**cfg),a.seed,a.kind,a.depth,a.calls),allow_nan=False))
