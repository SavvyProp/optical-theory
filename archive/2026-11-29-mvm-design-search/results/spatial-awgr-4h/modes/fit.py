"""Model-based per-matrix field calibration; explicitly counted separately from service."""
import json,math
import numpy as np
from dataclasses import replace
from scipy.linalg import hadamard
from weak import HERE,HPJ
from fixed import reference
from ring import replay

def adjust_program(r,w,seed):
    c=r.c;n=r.n;m=r.m;k=r.k
    if c.pack_vectors>1 and c.pack_pattern=='burst':raise ValueError('Packed bursts require slot-specific optical calibration')
    if c.model_fit not in ('scalar','block','full','hybrid'):raise ValueError('Unsupported model_fit')
    rng=np.random.default_rng(seed)
    if c.model_fit in ('full','hybrid'):
        if n.bit_count()==1:
            X=hadamard(n).astype(float)*rng.choice([-1.,1.],n)
            X=X[rng.permutation(n)]
        else:X=np.linalg.qr(rng.normal(size=(n,n)))[0]*math.sqrt(n)
    else:X=rng.uniform(-math.sqrt(3),math.sqrt(3),(c.fit_samples,n))
    target=(X@w.T)*10**(c.fit_target_db/20)
    program=np.array(w,dtype=complex)
    stride=min(8,len(X))
    for epoch in range(c.fit_rounds):
        obs=[]
        for st in range(0,len(X),stride):
            xx=X[st:st+stride]
            out,_,_=r.flow(r.encode(xx),rng,training=True)
            cap=math.log(10)*min(c.cap_db,c.gain_db+c.trim_db)/10
            # Representative pre-pulse inversion after idle recovery. Unit-RMS
            # rows emit approximately K * launch photons per native output.
            rho=.35**(r.issue_ns/1.2)
            deficit=r.k*c.bright*HPJ*rho/((1-rho)*c.sat_pj)
            state=np.full((len(xx),m),cap-deficit)
            _,clean,*_=r.amplify(out,state,rng)
            if clean is None:raise ValueError('calibration saturates the physical output')
            obs.append(r.decode(clean))
        pred=np.concatenate(obs,axis=0)
        if c.model_fit=='full' or (c.model_fit=='hybrid' and epoch>0):
            program+=c.fit_strength*(target-pred).T@X/n
        elif c.model_fit=='block':
            source=X.reshape(len(X),m,k);blocks=w.reshape(m,k,m,k)
            # Real contributions of each source rail to each target channel.
            # The fit has M complex variables per spectral group and uses
            # existing programmable pump coefficients for the corrections.
            feats=np.einsum('xaj,biaj->xbia',source,blocks,optimize=True)
            target3=target.reshape(len(X),m,k);pred3=pred.reshape(len(X),m,k)
            output=program.reshape(m,k,m,k).copy()
            for b in range(m):
                for start in range(0,k,c.fit_group_teeth):
                    sl=slice(start,start+c.fit_group_teeth)
                    A=feats[:,b,sl,:].reshape(-1,m);err=(target3[:,b,sl]-pred3[:,b,sl]).ravel()
                    gram=A.conj().T@A;reg=.08*max(1e-12,np.trace(gram).real/m)
                    dx=np.linalg.solve(gram+reg*np.eye(m),A.conj().T@err)
                    gain=np.linalg.norm(pred3[:,b,sl])/max(1e-12,np.linalg.norm(target3[:,b,sl]))
                    output[b,sl]+=c.fit_strength*blocks[b,sl]*dx[None,:,None]/max(.70,gain)
            program=output.reshape(n,n)
        else:
            tg=target.reshape(len(X),m,k);pr=pred.reshape(len(X),m,k)
            scalar=(tg*pr.conj()).sum(axis=(0,2))/np.maximum(1e-20,(abs(pr)**2).sum(axis=(0,2)))
            program=program.reshape(m,k,n)*(1+c.fit_strength*(scalar-1))[...,None,None]
            program=program.reshape(n,n)
        r.program(program)

if __name__=='__main__':
    with (HERE/'fit-pilot.jsonl').open('w',buffering=1) as fp:
        for dim in [(2,32,4),(2,64,4),(4,64,8)]:
            for mode in ('none','scalar','full'):
                for strength in ((.85,) if mode=='none' else (.7,1.)):
                    c=reference(*dim,walk_ps=0.,slices=1,model_fit=mode,fit_strength=strength)
                    r=replay(c,19483,12,2)
                    fp.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
                    print(dim,mode,strength,[(round(s['full_rms'],3),round(s['min_local_gain_db'],3),round(s['fj_mac'],3)) for s in r.get('stages',[])],flush=True)
