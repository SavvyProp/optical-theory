"""Fit coherent native-field corrections with independent, noiseless calibration patterns.

Per-matrix numerical inverse, with no new inference sites. The preparation cost
and number of probes are reported; these are not free optical inferences.
"""
from dataclasses import asdict,dataclass
from functools import partial
import math
import numpy as np
from scipy.fft import dct
from cascade import Ring, Config, HERE
from ring import replay
from weak import HPJ

@dataclass(frozen=True)
class Correction:
    epochs: int=1
    strength: float=.65
    patterns: int=32
    chunk: int=4
    fit: str='full'
    # Bound coherent correction norm relative to programmed matrix. Changing
    # resolution can otherwise turn an underdetermined calibration into gain.
    norm_cap: float=.18

class Refined(Ring):
    def __init__(self,c,seed,*,policy):
        super().__init__(c,seed)
        self.policy=policy
        self.fitseed=seed+690037
        self.diagnostics=[]

    def program(self,w):
        p=self.policy;c=self.c;n=self.n;cmd=w.astype(complex).copy()
        rng=np.random.default_rng(self.fitseed)
        # Equal-energy, bounded real vectors. Orthogonal subset permits a
        # measured correction only on its sampled subspace.
        basis=dct(np.eye(n),type=2,norm='ortho',axis=0).T*math.sqrt(n)
        basis*=rng.choice([-1.,1.],n)
        order=rng.permutation(n)
        base=math.log(10)/10*min(c.cap_db,c.gain_db+c.trim_db)
        recover=.35**(self.issue_ns/1.2)
        rmean=base-recover/(1-recover)*(self.k*c.bright*HPJ/c.sat_pj)
        for e in range(p.epochs):
            super().program(cmd)
            X=basis[np.roll(order,-e*p.patterns)[:p.patterns]]
            Y=[]
            for j in range(0,len(X),p.chunk):
                block=X[j:j+p.chunk]
                pre,_,_=self.flow(self.encode(block),rng,training=True)
                _,clean,_,_,_=self.amplify(pre,np.full((len(block),c.modes),rmean),rng)
                if clean is None:raise ValueError('calibration amplifier overflow')
                out=np.fft.fft(clean[...,self.sl],axis=-1)[...,:self.k]/self.fs/self.code
                Y.append(out.reshape(len(block),n))
            Y=np.concatenate(Y);target=X@w.T;delta=target-Y
            if p.fit=='scalar':
                scale=np.vdot(Y,target)/max(1e-15,np.vdot(Y,Y).real)
                dc=(scale-1)*cmd
            elif p.fit=='row':
                scale=(Y.conj()*target).sum(axis=0)/np.maximum(1e-15,(abs(Y)**2).sum(axis=0))
                dc=(scale-1)[:,None]*cmd
            elif p.fit=='full':
                dc=delta.T@X/n
            else:raise ValueError('unknown calibration basis')
            scale=min(1.,p.norm_cap*np.linalg.norm(w)/max(1e-20,np.linalg.norm(dc)))
            self.diagnostics.append(dict(training_rms=np.linalg.norm(delta)/np.linalg.norm(target),
                                         change_norm=np.linalg.norm(dc)*scale/np.linalg.norm(w)))
            cmd+=p.strength*scale*dc
        super().program(cmd)

def run(c,policy,seed,kind,calls,streams):
    instances=[]
    def build(config,seed):
        r=Refined(config,seed,policy=policy);instances.append(r);return r
    row=replay(c,seed,calls,streams,kind,engine=build)
    row.update(correction=asdict(policy),calibration=[r.diagnostics for r in instances],
               calibration_patterns_per_matrix=policy.epochs*min(c.modes*c.teeth,policy.patterns))
    return row
