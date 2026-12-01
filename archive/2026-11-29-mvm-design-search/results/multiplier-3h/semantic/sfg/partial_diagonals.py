"""Spend a selectable N+p pump teeth per spectral lane and optimize a biased native fold."""
import argparse,json
from math import sqrt,pi
import numpy as np
from packed_lanes import tap_guard
from serial_terminal import design
from nonlinear_compiler import iterate
from inverse_program import relative,PORT_PHOTONS,PHOTON_PJ,PUMP_PHOTON_FJ,SOA,COUPLING,sampled_noise
from grouped_circular_stress import to_time,depleted
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

def static_weights(n,p):
    fc=(n+1)/(2*n);fh=(n-p-1)*(n-p)/(2*n*n)
    power=sqrt(fc)/(sqrt(fc)+sqrt(fh))
    return np.sqrt([power,1-power])
def masks(w,k,l,p,g,rw,slope=4.):
    n=len(w);i=np.arange(n);rows,cols=np.indices((n,n));delta=rows-cols;raw=n+p;stride=2*n+p
    table=np.zeros((raw,n),complex);center=delta>=-p;high=delta<0
    eligible=center*rw[0]**2+high*rw[1]**2
    a=rw[0]*w/eligible;b=rw[1]*w/eligible
    table[(delta[center]+p),cols[center]]=a[center]
    if rw[1]>0:table[delta[high]+n+p,cols[high]]=b[high]
    fft=np.fft.ifft(table,axis=1).T
    groups=np.array_split(i,k*l);out=[]
    for h in range(k):
        sets=groups[h*l:(h+1)*l];longest=max(map(len,sets));seq=np.zeros((longest,(l-1)*stride+raw),complex);ends=[]
        for lane,sub in enumerate(sets):
            end=sub[-1];ends.append(end);off=lane*stride;slots=np.arange(longest-len(sub),longest)
            ramp=np.exp(2j*pi*np.outer(sub,off+np.arange(raw))/n)
            seq[slots,off:off+raw]=fft[sub]*ramp*10**((.4*slots+.5*(longest-1-slots))/20)[:,None]*sqrt(l)*k/(sqrt(g*slope)*COUPLING)
        out.append((seq,ends))
    return out
def forward(program,x,p,g,weights,bright,mode,guard=True,slope=4.):
    n=x.shape[1];k=len(program);l=len(program[0][1]);stride=2*n+p;up=max(20,6*l+4);ns=n*up
    inp=to_time(x,ns)*sqrt(bright/k);h=max(len(seq) for seq,_ in program)-1
    if guard:inp=tap_guard(inp,h,up,1.5,0.,.3)
    ret=np.zeros_like(x,dtype=complex);opt=0.
    for seq,ends in program:
        d=inp.copy();c=np.zeros_like(d)
        for j,tones in enumerate(seq):
            pump=to_time(tones,ns)
            if guard:pump=np.r_[pump,pump[:h*up]]
            opt+=np.sum(abs(pump)**2)/ns*PUMP_PHOTON_FJ/1000
            if mode=='depleted':d,c=depleted(d,pump,c,slope,12)
            elif mode=='rotation':
                a=sqrt(slope)*COUPLING*abs(pump);u=sqrt(slope)*COUPLING*pump*np.sinc(a/pi);d,c=np.cos(a)*d-u.conj()*c,d*u+c*np.cos(a)
            else:c+=sqrt(slope)*COUPLING*d*pump
            if j+1<len(seq):
                d*=10**(-.4/20);c=(np.pad(c[:,up:],((0,0),(0,up))) if guard else np.roll(c,-up,axis=1))*10**(-.5/20)
        spec=np.fft.fft(c[:,:ns],axis=1)/ns
        for lane,end in enumerate(ends):
            for part,w in enumerate(weights[lane]):
                if w==0:continue
                ix=lane*stride+p+n*part+np.arange(n)
                if part:ix=ix[:-1]
                ret[:,:len(ix)]+=spec[:,ix]*np.exp(-2j*pi*ix*end/n)*w/sqrt(k)
    return ret*sqrt(g/bright),opt
def trial(n,k,l,p,db,bright,seed,eta=.65,tm=3,method='balanced_cost',cols=16,slope=4.,terminal_slope=4.,iters=14):
    ideal=static_weights(n,p)
    if method=='symmetric' and p<n-1:ideal=np.ones(2)/sqrt(2)
    if method=='biased' and p<n-1:
        q=min(.95,ideal[0]**2+.1);ideal=np.sqrt([q,1-q])
    active=np.flatnonzero(ideal>0)
    vec=np.tile(ideal[active]/sqrt(l),l)
    pu,co=design(1,eta,tm,.25,.08,.25,.3,groups=len(vec),normalized_target=vec)
    alpha=vec@co;g0=10**(db/10);g=g0*alpha*alpha
    wc=np.zeros((l,2));wc[:,active]=(co/alpha).reshape(l,len(active));ww=np.tile(ideal/sqrt(l),(l,1))
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(cols,n));t=x@ws[0].T;v=t@ws[1].T
    def fit(w):
        mk=lambda v:masks(v,k,l,p,g,ideal,slope)
        weak=forward(mk(w),np.eye(n),p,g,ww,bright,'weak',False,slope)[0]
        np.testing.assert_allclose(weak,w.T,atol=1e-10,rtol=1e-10)
        win,h,_=iterate(w.astype(complex),w,lambda c:forward(mk(c),np.eye(n),p,g,wc,bright,'rotation',slope=slope)[0].T,iters,4)
        return mk(win),min(h),relative(weak,w.T)
    a,e,w=fit(ws[0]);b,e2,w2=fit(ws[1]);y,opt=forward(a,x,p,g,wc,bright,'depleted',slope=slope);z=forward(b,y,p,g,wc,bright,'depleted',slope=slope)[0]
    nr=np.random.default_rng(np.random.SeedSequence([seed,n,731]));ns=sqrt(PORT_PHOTONS/bright)
    zn=forward(b,y+sampled_noise(nr,y.shape,g0)*ns,p,g,wc,bright,'depleted',slope=slope)[0]+sampled_noise(nr,y.shape,g0)*ns
    fixed=sum(pu*pu)/(.008*terminal_slope);sig=n*bright*PHOTON_PJ*(1-1/g0)/SOA
    def cost(ch):
        loads=(MVMCall(i,n*n,sig,(PumpRead('W',i if ch else 0,opt,.99),PumpRead('end',0,fixed,1.))) for i in range(17))
        return evaluate(loads,{'W':ReturnPath(.8),'end':ReturnPath(.8+.3*(tm-1))})
    cold=cost(1);res=cost(0);stride=2*n+p
    return dict(width=n,k=k,lanes=l,compute_slope=slope,terminal_slope=terminal_slope,extension=p,method=method,db=db,brightness=bright,seed=seed,
             target_fold_weights=ideal.tolist(),realized_terminal_shape=wc.tolist(),terminal_eta=alpha*alpha,
             terminal_groups=len(vec),terminal_visits=tm*len(vec),compute_visits=sum(len(seq) for seq,_ in a),
             active_weight_teeth=l*(n+p),pump_span_slots=(l-1)*stride+n+p,raw_idler_span_slots=l*stride-1,
             weak_basis=[w,w2],strong_basis=[e,e2],pair_deterministic=relative(z,v),pair_noisy=relative(zn,v),
             single_expected=np.sqrt((np.sum(abs(y-t)**2)+(g0-1)/bright*y.size)/np.sum(abs(t)**2)),
             fresh_W_shared_terminal_fj=cold['wall_fj_per_mac'],same17_fj=res['wall_fj_per_mac'],weight_opt_pj=opt,terminal_opt_pj=fixed)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--widths',nargs='+',type=int,default=[48,64,80]);a.add_argument('--lanes',nargs='+',type=int,default=[1,2,3]);a.add_argument('--seed',type=int,default=261126);v=a.parse_args()
    for n in v.widths:
        for l in v.lanes:
            for frac in [0,.25,.5,.75,1]:
                p=round((n-1)*frac)
                for meth in (['balanced_cost','symmetric'] if 0<p<n-1 else ['balanced_cost']):
                    for db in [24,25]:
                        print(json.dumps(trial(n,2,l,p,db,100000,v.seed,method=meth),allow_nan=False),flush=True)
