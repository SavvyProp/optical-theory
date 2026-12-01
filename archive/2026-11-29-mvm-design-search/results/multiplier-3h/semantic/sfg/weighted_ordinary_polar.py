"""Put the unused outside-diagonal controls to work in unequal-polarization SFG lanes."""
import argparse,json
from functools import lru_cache
from math import sqrt,pi
import numpy as np
from scipy.linalg import cho_factor,cho_solve
from polarization_lanes import svrotate,pass_full
from packed_lanes import tap_guard
from nonlinear_compiler import iterate
from serial_terminal import design
from inverse_program import relative,PORT_PHOTONS,PHOTON_PJ,PUMP_PHOTON_FJ,SOA,COUPLING,sampled_noise
from grouped_circular_stress import to_time
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

@lru_cache(maxsize=64)
def encoders(n,k,l,gamma,weak_share,weak_collect,weighted):
    weak=round(n*weak_share);nb=k*l;stronglen=[len(z) for z in np.array_split(np.arange(n-weak),nb)];weaklen=[len(z) for z in np.array_split(np.arange(weak),nb)]
    lens=[j for pair in zip(stronglen,weaklen) for j in pair];groups=[];base=0;costs=np.zeros(n)
    for t in lens:groups.append(np.arange(base,base+t));base+=t
    for bank in range(k):
        seg=groups[2*bank*l:2*(bank+1)*l];length=max(map(len,seg))
        for i,m in enumerate(seg):
            if len(m)==0:continue
            pol=i%2;slots=np.arange(length-len(m),length)
            c=(gamma*gamma*weak_collect if pol else 1-weak_collect)
            costs[m]=10**((.4*slots+.5*(length-1-slots))/10)/c
    ix=np.arange(n);four=np.exp(-2j*pi*np.outer(ix,ix)/n);c=1/costs;operators=[]
    for d in range(1-n,n):
        ids=ix[(ix+d>=0)&(ix+d<n)];f=four[ids];fh=f.conj().T
        if weighted:
            hfh=c[:,None]*fh
            gram=f@hfh
            op=hfh@cho_solve(cho_factor(gram),np.eye(len(ids)))
        else:op=fh/n
        np.testing.assert_allclose(f@op,np.eye(len(ids)),rtol=1e-9,atol=1e-9)
        operators.append((ids,op))
    return groups,costs,operators

def layout(w,k,l,g,slope,gam,weak,collect,weighted):
    n=len(w);groups,costs,ops=encoders(n,k,l,gam,weak,collect,weighted);f=np.empty((n,2*n-1),complex)
    for i,(ids,op) in enumerate(ops):f[:,i]=op@w[ids+i-(n-1),ids]
    f*=np.exp(2j*pi*np.outer(np.arange(n),np.arange(2*n-1))/n)
    out=[]
    for b in range(k):
        seg=groups[2*b*l:2*(b+1)*l];length=max(map(len,seg));p=np.zeros((length,2,(3*l-1)*n-1),complex);ends=[]
        for i,ss in enumerate(seg):
            ends.append(int(ss[-1]) if len(ss) else -1)
            if not len(ss):continue
            off=3*n*(i//2);slots=np.arange(length-len(ss),length)
            p[slots,i%2,off:off+2*n-1]=f[ss]*np.sqrt(costs[ss])[:,None]*sqrt(l)*k/(sqrt(g*slope)*COUPLING)
        out.append((p,ends))
    return out
def run(p,x,g,slope,gam,eps,collect,rw,bright,model,guard=True):
    n=x.shape[-1];k=len(p);l=len(rw);up=max(12,7*l);ns=n*up;h=max(len(seq) for seq,_ in p)-1
    raw=to_time(x,ns)*sqrt(bright/k);raw=tap_guard(raw,h,up,1.5,0.,.3) if guard else raw
    ret=np.zeros_like(x,dtype=complex);energy=0.;used=[]
    for seq,ends in p:
        d=np.stack((raw,np.zeros_like(raw)),axis=2);c=np.zeros_like(d)
        for j,pump in enumerate(seq):
            q=to_time(pump,ns).T
            if guard:q=np.r_[q,q[:h*up]]
            energy+=np.sum(abs(q)**2)/ns*PUMP_PHOTON_FJ/1000
            if model=='depleted':d,c=pass_full(d,q,c,COUPLING*sqrt(slope),gam,eps)
            elif model=='rotation':d,c=svrotate(d,q,c,COUPLING*sqrt(slope),gam,eps)
            else:
                c[...,0]+=COUPLING*sqrt(slope)*d[...,0]*q[:,0]
                c[...,1]+=COUPLING*sqrt(slope)*gam*d[...,0]*q[:,1]
            if j+1<len(seq):
                d*=10**(-.4/20);c=(np.pad(c[:,up:],((0,0),(0,up),(0,0))) if guard else np.roll(c,-up,axis=1))*10**(-.5/20)
        spec=np.fft.fft(c[:,:ns],axis=1)/ns;inband=0.
        for ii,end in enumerate(ends):
            pol=ii%2;lane=ii//2;ix=3*lane*n+n-1+np.arange(n)
            z=spec[:,ix,pol];inband+=np.sum(abs(z)**2)
            ret+=z*np.exp(-2j*pi*ix*end/n)*sqrt((collect if pol else 1-collect)/(k*l))*rw[lane]
        used.append(inband/max(np.sum(abs(spec)**2),1e-20))
    return ret*sqrt(g/bright),energy,used
def case(n,k,l,db,bright,seed,gam,eps,slope,weak,collect,weighted,route=.3,cols=12):
    g0=10**(db/10);u,co=design(l,.65,3,.25,.08,.25,.3,groups=l);a=co.sum()/sqrt(l);rw=co*sqrt(l)/a;g=g0*a*a*10**(-route/10)
    fixed=sum(u*u)/.032;rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(cols,n));t=x@ws[0].T;v=t@ws[1].T
    def fit(w):
        mk=lambda b:layout(b,k,l,g,slope,gam,weak,collect,weighted)
        z=run(mk(w),np.eye(n),g,slope,gam,eps,collect,np.ones(l),bright,'weak',False)[0]
        np.testing.assert_allclose(z,w.T,rtol=1e-10,atol=1e-10)
        out,h,_=iterate(w.astype(complex),w,lambda c:run(mk(c),np.eye(n),g,slope,gam,eps,collect,rw,bright,'rotation')[0].T,12,3)
        return mk(out),min(h),relative(z,w.T)
    p,e,wi=fit(ws[0]);q,e2,wi2=fit(ws[1])
    y,wp,kept=run(p,x,g,slope,gam,eps,collect,rw,bright,'depleted');z=run(q,y,g,slope,gam,eps,collect,rw,bright,'depleted')[0]
    nr=np.random.default_rng(np.random.SeedSequence([seed,n,731]));s=sqrt(PORT_PHOTONS/bright)
    zn=run(q,y+sampled_noise(nr,y.shape,g0)*s,g,slope,gam,eps,collect,rw,bright,'depleted')[0]+sampled_noise(nr,y.shape,g0)*s
    signal=n*bright*PHOTON_PJ*(1-1/g0)/SOA
    def quote(ch):
        events=(MVMCall(i,n*n,signal,(PumpRead('W',i if ch else 0,wp,.99),PumpRead('end',0,fixed,1.))) for i in range(17))
        return evaluate(events,{'W':ReturnPath(.8),'end':ReturnPath(1.4)})
    fr=quote(1);r=quote(0)
    return dict(width=n,k=k,spectral_lanes=l,polarizations=2,db=db,brightness=bright,seed=seed,gamma=gam,leakage=eps,slope=slope,
                weak_share=weak,weak_collection_power=collect,weighted_nullspace=weighted,extra_routing_db=route,
                native_weak_basis=[wi,wi2],basis=[e,e2],pair_noisy=relative(zn,v),pair_det=relative(z,v),weight_pj=wp,fixed_pj=fixed,
                same17_fj=r['wall_fj_per_mac'],freshW_fj=fr['wall_fj_per_mac'],expected_single=np.sqrt((np.sum(abs(y-t)**2)+(g0-1)/bright*y.size)/np.sum(abs(t)**2)),
                pulse_teeth=l*(2*n-1),polarization_teeth_pairs=2*l*(2*n-1),pump_span_thz=((3*l-1)*n-2)*.025,kept=kept,
                compute_visits=sum(len(s) for s,_ in p),terminal_visits=3*l,physical_guides=k+1)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--widths',nargs='+',type=int,default=[48,64]);p.add_argument('--gammas',nargs='+',type=float,default=[.65,.35,1.]);p.add_argument('--seeds',nargs='+',type=int,default=[101,261126]);s=p.parse_args()
    for n in s.widths:
        for gam in s.gammas:
            for weak in [.25,.5]:
                col=sqrt(weak)/gam/(sqrt(1-weak)+sqrt(weak)/gam)
                for wt in [False,True]:
                    for seed in s.seeds:
                        print(json.dumps(case(n,2,1,25,100000,seed,gam,.15,4.,weak,col,wt),allow_nan=False),flush=True)
