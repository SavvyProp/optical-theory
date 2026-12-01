"""Fold a measured or modeled real-linear broadband egress response into the supplied matrix."""
from dataclasses import dataclass,asdict,replace
import math
import numpy as np

@dataclass(frozen=True)
class Equalizer:
    probes_per_real_direction:float=1.
    ridge:float=.045
    correction_step:float=.9
    frequency_radius:int=-1
    calibration_batch:int=4
    repeat_per_batch:int=3
    seed:int=986611

def calibrate(stage,setting):
    c=stage.base_config;k=c.teeth;m=c.modes;nc=k*m;d=2*k
    rng=np.random.default_rng(setting.seed)
    n_probe=math.ceil(d*setting.probes_per_real_direction/d)*d
    # Every input is dense, at ordinary optical brightness. Orthogonal
    # inputs remove the ill-conditioning of training on a single matrix.
    stimuli=np.stack([np.concatenate([np.linalg.qr(rng.normal(size=(d,d)))[0]*np.sqrt(d)
                         for _ in range(n_probe//d)]) for j in range(m)],axis=1)
    cell=stage.build(replace(c,noise=False,vacuum=False),stage.training_seed)
    G=10**(c.gain_db/20);batch=setting.calibration_batch
    if n_probe%batch:raise ValueError('Calibrate with a whole number of coherent probe batches')
    obs=[];ideal=[]
    for j in range(0,n_probe,batch):
        X=stimuli[j:j+batch];z=(X[...,:k]+1j*X[...,k:]).reshape(batch,nc)
        word=stage.r.encode(z)
        # The matrix compiler already includes the original terminal filter.
        desired=stage.r.advance(word,stage.r.out_filter)
        for t in range(1+setting.repeat_per_batch):
            emitted,clean,_,_,_=cell.amplify(word/G,None,rng)
        obs.append(clean*stage.trans);ideal.append(desired)
    y=np.concatenate(obs);target=np.concatenate(ideal)
    matrix=np.zeros((2*nc,2*nc));reports=[]
    for j in range(m):
        X=stimuli[:,j]
        measured=(X.T@y[:,j])/n_probe;goal=(X.T@target[:,j])/n_probe
        unit=max(1.,np.vdot(goal,goal).real/d)
        gram=(measured@measured.conj().T).real/unit;rhs=(measured@goal.conj().T).real/unit
        # Penalize correction away from an identity device, in native units.
        B=np.linalg.solve(gram+setting.ridge*np.eye(d),rhs+setting.ridge*np.eye(d))
        if setting.frequency_radius>=0:
            ix=np.arange(d)%k;dist=abs(ix[:,None]-ix[None,:])
            mirror=abs(ix[:,None]+ix[None,:]-(k-1))
            B=np.where(np.minimum(dist,mirror)<=setting.frequency_radius,B,0.)
        B=np.eye(d)+setting.correction_step*(B-np.eye(d))
        ix=np.r_[j*k+np.arange(k),nc+j*k+np.arange(k)]
        matrix[np.ix_(ix,ix)]=B
        reports.append(dict(condition=float(np.linalg.cond(gram)),pre_relative=np.linalg.norm(measured-goal)/np.linalg.norm(goal),
               corrected_relative=np.linalg.norm(B.T@measured-goal)/np.linalg.norm(goal),maximum_singular_gain=np.linalg.norm(B,2)))
    return matrix,dict(settings=asdict(setting),calibration_words=n_probe*(setting.repeat_per_batch+1),independent_inputs=n_probe,
                       calibrated_once_per_chip=True,reports=reports)
