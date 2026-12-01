"""Parallel full-width candidate screen: each independently routed output rail uses its own design gain."""
from argparse import ArgumentParser
from copy import copy
from dataclasses import replace
from types import SimpleNamespace
import resource,time
import json
import numpy as np
from full_fields import HERE,MODELS, FastBank, OPA, setup, pair_code, native_basis, make_w

def run(args):
    src=json.loads((MODELS/'size-refine-96-fixed.json').read_text())
    h,F,d,k,pitch=16,132,128,args.lanes,24.
    n=h*d;op=src['opts'].copy()
    op.update(fit_steps=args.fit,gain_db=30.,cap_db=31.,trim_db=0.,bright=args.bright)
    o=replace(OPA(**src['o']),fit_depletion=src['o']['fit_depletion']*d/F,pump_excess_db=0.,length_mm=args.opa_length)
    c,g=setup(h,k,F,k,pitch,'locked',clock=4000/pitch,opts=op)
    C=pair_code(F,o.pair_phase)
    B,_=native_basis(SimpleNamespace(k=F,hermitian=True,T=1000/pitch,logical_to_teeth=C),d,src['edge'],'raised-cosine-4')
    rng=np.random.default_rng(args.seed);W=make_w(rng,n,'dense')
    full=np.empty((h,F,h,F))
    for ii in range(h):
        for jj in range(h):full[ii,:,jj,:]=B@W[ii*d:(ii+1)*d,jj*d:(jj+1)*d]@B.T
    sim=FastBank(c,full.reshape(h*F,h*F),args.seed+93,o=o,ch=None)
    del full
    gains=np.tile(np.array(args.gains),h//len(args.gains))
    if len(gains)!=h:raise ValueError('Unequal screen comparison')
    applied=(10**((30.-gains)/20))
    sim.pumps*=np.repeat(applied,h*k)[None,:,None]
    refpump=sim.gain_cell
    def encode(xs):return sim.encode((xs.reshape(len(xs),h,d)@B.T).reshape(len(xs),-1))
    raw=[];target=[];old=None
    for v in range(args.calls):
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),(1,n))
        data=encode(x);target.append(encode(x@W.T));y,new,stats=sim.flow(data,old,sim.pumps,rng)
        raw.append(y);old=new
        print('raw',v,flush=True)
    del old,new
    curves=[]
    for offset in args.offsets:
        cell=copy(refpump);cell.res=None;cell.opacalls=0;cell.ledger=[]
        cell.rng_opa=np.random.default_rng(args.seed+258)
        og=np.log(10**(30/20)/(cell.at_in*cell.at_out*cell.zloss**(2*o.slices)))
        ratio=(og+np.log(10)/20*(gains[:,None]+offset-30))/og
        cell.r=refpump.r*ratio
        e0=cell.r**2*cell.winenergy/cell.slope_opa
        from frontier import HPJ
        extracted=cell.k*args.bright*HPJ/cell.at_out**2
        residual=cell.coldhigh*np.sqrt(np.maximum(.02,1-o.fit_depletion*extracted/e0))
        cell.feed=cell.r*(1-cell.loop*residual)
        sim.gain_cell=cell
        buckets={z:[] for z in gains}
        for y0,t in zip(raw,target):
            y,clean,*_=sim.amplifier(y0,None,rng)
            for z in buckets:
                useful=gains==z;actual=y[:,useful];ref=t[:,useful];cleanpart=clean[:,useful]
                den=np.vdot(ref,ref).real;err=np.vdot(actual-ref,actual-ref).real
                proj=np.vdot(ref,cleanpart)/den
                buckets[z].append((den,err,float(20*np.log10(abs(proj)))))
        for z,v in buckets.items():
            den,err,gain=np.array(v).T
            curves.append(dict(matrix_gain_db=z,terminal_target_db=z+offset,offset_db=offset,full_rms=np.sqrt(err.sum()/den.sum()),gain_min_db=gain.min(),gain_mean_db=gain.mean()))
    return dict(calls=args.calls,n=n,independent_matrices=1,physical_rows_per_setting=h//len(args.gains),settings=vars(args),screen=curves)

if __name__=='__main__':
    p=ArgumentParser()
    p.add_argument('--name',default='screen');p.add_argument('--lanes',type=int,default=3);p.add_argument('--fit',type=int,default=2);p.add_argument('--bright',type=float,default=75916.)
    p.add_argument('--gains',nargs='+',type=float,default=[30,33,36,39]);p.add_argument('--offsets',nargs='+',type=float,default=[-2,-1,0,1,2])
    p.add_argument('--opa-length',type=float,default=11.3348);p.add_argument('--calls',type=int,default=2);p.add_argument('--seed',type=int,default=316717)
    a=p.parse_args();r=run(a);(HERE/(a.name+'.json')).write_text(json.dumps(r,indent=1,allow_nan=False)+'\n')
    print(sorted(r['screen'],key=lambda x:x['full_rms'])[:3],flush=True)
