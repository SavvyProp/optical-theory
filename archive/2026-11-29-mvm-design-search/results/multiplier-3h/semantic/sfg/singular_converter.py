"""Optical SVD read/write via a single internal idler and two selective converters."""
import json
import argparse
import numpy as np
from pathlib import Path
from inverse_program import PORT_PHOTONS,PUMP_PHOTON_FJ,PHOTON_PJ,SOA,COUPLING,relative,sampled_noise
from resident_pump_energy import PumpRead,MVMCall,ReturnPath,evaluate

def compile_svd(w,k,gain_db,hop=(.4,.5),slope=4.,writer_slope=None):
    n=len(w); u,s,vh=np.linalg.svd(w,full_matrices=False)
    if writer_slope is None:writer_slope=slope
    avail=[]
    for branch, group in enumerate(np.array_split(np.arange(n),k)):
        for m in range(len(group)):
            trans=10**(-(hop[0]*m+hop[1]*(len(group)-1-m))/20.)/k
            avail.append((trans,branch,m))
    avail.sort(reverse=True)
    groups=[[] for _ in range(k)];lim=0.; cost=0.
    for j,(tr,branch,m) in enumerate(avail):
        ampl=s[j]/(10**(gain_db/20)*tr)
        lim=max(lim,float(ampl))
        if ampl>=1:
            continue
        # Equal-slope read and write cost minimized by equal conversion angles.
        angle=np.arcsin(np.sqrt(ampl))
        groups[branch].append((m,vh[j]*angle/(COUPLING*np.sqrt(slope)),
                               -u[:,j].conj()*angle/(COUPLING*np.sqrt(writer_slope))))
        cost+=angle**2/.008*(1/slope+1/writer_slope)
    if lim>=1:return None,dict(feasible=False,required_product=lim,
                              minimum_restoration_db=gain_db+20*np.log10(lim))
    groups=[sorted(group,key=lambda t:t[0]) for group in groups]
    return groups,dict(feasible=True,required_product=lim,minimum_restoration_db=gain_db+20*np.log10(lim),pump_delivered_pj=cost,
                       largest_singular=s[0],rank=len(s))

def threewaves(a,p,c,coef,steps):
    a=a.copy();p=np.broadcast_to(p,a.shape).astype(complex,copy=True);c=c.copy()
    a0=np.sum(abs(a)**2,axis=1)+abs(c[:,0])**2
    p0=np.sum(abs(p)**2,axis=1)+abs(c[:,0])**2
    def deriv(a,p,c):
        return -coef*p.conj()*c, -coef*a.conj()*c, coef*np.sum(a*p,axis=1,keepdims=True)
    dz=1./steps
    for _ in range(steps):
        x=deriv(a,p,c)
        y=deriv(a+dz*x[0]/2,p+dz*x[1]/2,c+dz*x[2]/2)
        z=deriv(a+dz*y[0]/2,p+dz*y[1]/2,c+dz*y[2]/2)
        v=deriv(a+dz*z[0],p+dz*z[1],c+dz*z[2])
        a+=dz*(x[0]+2*y[0]+2*z[0]+v[0])/6
        p+=dz*(x[1]+2*y[1]+2*z[1]+v[1])/6
        c+=dz*(x[2]+2*y[2]+2*z[2]+v[2])/6
    np.testing.assert_allclose(np.sum(abs(a)**2,axis=1)+abs(c[:,0])**2,a0,rtol=3e-7,atol=1e-7)
    np.testing.assert_allclose(np.sum(abs(p)**2,axis=1)+abs(c[:,0])**2,p0,rtol=3e-7,atol=1e-7)
    return a,p,c

def rotate(a,p,c,coef,steps):
    theta=coef*np.linalg.norm(p)
    if theta<1e-15:return a,p,c
    u=p*(coef/theta)
    comp=np.sum(a*u,axis=1,keepdims=True)
    return (a+u.conj()*((np.cos(theta)-1)*comp-np.sin(theta)*c),p,comp*np.sin(theta)+c*np.cos(theta))

def perturb(p,delta,rng):
    if not delta:return p
    u=p/np.linalg.norm(p)
    random=rng.normal(size=len(p))+1j*rng.normal(size=len(p))
    random-=u*np.vdot(u,random)
    return np.linalg.norm(p)*(u*np.sqrt(1-delta**2)+delta*random/np.linalg.norm(random))

def run(x,groups,gdb,slope,hop=(.4,.5),strong=True,leak=0.,seed=0,steps=28):
    mix=threewaves if strong else rotate
    k=len(groups);acc=np.zeros_like(x,dtype=complex);rng=np.random.default_rng(seed)
    for seq in groups:
        d=x.astype(complex)*np.sqrt(PORT_PHOTONS/k)
        o=np.zeros_like(d)
        for m,read,write in seq:
            d,pr,c=mix(d,perturb(read,leak,rng),np.zeros((len(x),1),dtype=complex),COUPLING*np.sqrt(slope),steps)
            o,pw,remaining=mix(o,perturb(write,leak,rng),c,COUPLING*np.sqrt(slope),steps)
            if m+1<len(seq):
                d*=10**(-hop[0]/20);o*=10**(-hop[1]/20)
        acc+=o/np.sqrt(k)
    return acc*10**(gdb/20)/np.sqrt(PORT_PHOTONS)

def evaluate_seed(n,k,db,seed,slope=4.,columns=12,hop=(.4,.5),leak=0.,worst=False):
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]))
    mats=rng.normal(size=(2,n,n)); mats/=np.linalg.norm(mats,axis=2,keepdims=True)
    if worst: mats[0]=np.tile(mats[0,0],(n,1))
    x=rng.uniform(-np.sqrt(3),np.sqrt(3),(columns,n)); desired=x@mats[0].T;target=desired@mats[1].T
    ps,info=zip(*(compile_svd(w,k,db,hop,slope) for w in mats))
    point=dict(width=n,branches=k,gain_db=db,slope=slope,hop_db=hop,seed=seed,columns=columns,
       max_required_product=max(r['required_product'] for r in info),min_gain_db=max(r['minimum_restoration_db'] for r in info),
       requires_worst_repeated_row=worst,feasible=all(r['feasible'] for r in info),program_error_amplitude=leak,
       guide_visits=2*n,mdim=n,compute_guides_per_core=2*k,unique_pump_teeth=n)
    if not point['feasible']:return point
    p,p2=ps;g=10**(db/10)
    y=run(x,p,db,slope,hop,leak=leak,seed=seed+3);z=run(y,p2,db,slope,hop,leak=leak,seed=seed+5)
    nr=np.random.default_rng(np.random.SeedSequence([seed,n,731]))
    yn=y+sampled_noise(nr,y.shape,g)
    zn=run(yn,p2,db,slope,hop,leak=leak,seed=seed+5)+sampled_noise(nr,y.shape,g)
    ideal=run(np.eye(n),p,db,slope,hop,strong=False)
    np.testing.assert_allclose(ideal,mats[0].T,rtol=2e-10,atol=2e-11)
    pump=info[0]['pump_delivered_pj']; amp=n*PORT_PHOTONS*PHOTON_PJ*(1-1/g)/SOA
    ledger=evaluate((MVMCall(i,n*n,amp,(PumpRead('read-write',0,pump,.99),)) for i in range(17)),{'read-write':ReturnPath(.8)})
    point.update(fresh_fj_mac=ledger['fresh_wall_fj_per_mac'],same17_fj_mac=ledger['wall_fj_per_mac'],
        deterministic_single=relative(y,desired),deterministic_pair=relative(z,target),noisy_pair=relative(zn,target),
        expected_single=np.sqrt((np.sum(abs(y-desired)**2)+y.size*(g-1)/PORT_PHOTONS)/np.sum(abs(desired)**2)),
        pump_delivered_pj=pump,ideal_basis_error=relative(ideal,mats[0].T))
    return point

if __name__=='__main__':
    ap=argparse.ArgumentParser()
    ap.add_argument('--widths',type=int,nargs='+',default=[8,16,24,48,64,128]);ap.add_argument('--gains',type=float,nargs='+',default=[20,24,28])
    ap.add_argument('--branches',type=int,nargs='+',default=[1,2,3,4,8]);ap.add_argument('--seed',type=int,default=261126);ap.add_argument('--leak',type=float,default=0)
    ap.add_argument('--worst',action='store_true');ap.add_argument('--columns',type=int,default=12)
    args=ap.parse_args()
    for n in args.widths:
        for k in args.branches:
            for g in args.gains:
                print(json.dumps(evaluate_seed(n,k,g,args.seed,columns=args.columns,leak=args.leak,worst=args.worst),allow_nan=False),flush=True)
