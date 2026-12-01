"""Reorder noncommuting SFG reads physically with directional relative-delay loops."""
import json,math
from math import pi,sqrt,gcd
import numpy as np
from packed_lanes import tap_guard
from serial_terminal import design
from nonlinear_compiler import iterate
from inverse_program import PORT_PHOTONS,PHOTON_PJ,PUMP_PHOTON_FJ,COUPLING,SOA,sampled_noise,relative
from grouped_circular_stress import to_time,depleted
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

def program(w,k,l,g,sl,q,offset,orientation,split):
    n=len(w);assert gcd(n,q)==1;rows,cols=np.indices((n,n));tab=np.zeros((2*n-1,n),complex);tab[rows-cols+n-1,cols]=w
    i=np.arange(n);seq=(q*i+offset)%n
    p=np.fft.ifft(tab,axis=1).T*np.exp(2j*pi*np.outer(i,np.arange(2*n-1))/n)
    groups=np.array_split(seq,k*l);out=[]
    for b in range(k):
        sign=-1 if (orientation=='reverse' or orientation=='alternate' and b%2==1) else 1
        subs=groups[b*l:(b+1)*l]
        if sign==-1:subs=[s[::-1] for s in subs]
        h=max(map(len,subs));assert (h-1)*q<=n
        z=np.zeros((h,(3*l-1)*n-1),complex);end=[]
        for a,s in enumerate(subs):
            end.append(s[-1]);j=np.arange(h-len(s),h)
            z[j,3*a*n:3*a*n+2*n-1]=p[s]*10**((.4*j+.5*(h-1-j))/20)[:,None]*sqrt(l)/(sqrt(g*sl)*COUPLING*split[b])
        out.append((z,end,q*sign))
    return out

def wave(program,x,g,sl,rw,br,split,model,guard=True,up=20):
    n=x.shape[-1];l=len(rw);ns=n*max(up,5*l+3);up=ns//n
    ret=np.zeros_like(x,dtype=complex);prices=[]
    for b,(p,end,q) in enumerate(program):
        h=len(p);gg=(h-1)*abs(q);ig=gg*up
        d=to_time(x,ns)*sqrt(br*split[b])
        if guard:
            d=tap_guard(d,gg,up,1.5,0.,.3) if q>0 else tap_guard(d[:,::-1],gg,up,1.5,0.,.3)[:,::-1]
        c=np.zeros_like(d);price=0.
        for j,f in enumerate(p):
            pump=to_time(f,ns)
            if guard and ig:pump=np.r_[pump,pump[:ig]] if q>0 else np.r_[pump[-ig:],pump]
            price+=np.sum(abs(pump)**2)/ns*PUMP_PHOTON_FJ/1000
            if model=='depleted':d,c=depleted(d,pump,c,sl,12)
            elif model=='weak':c+=COUPLING*sqrt(sl)*d*pump
            else:
                a=COUPLING*sqrt(sl)*abs(pump);v=COUPLING*sqrt(sl)*pump*np.sinc(a/pi)
                d,c=np.cos(a)*d-v.conj()*c,v*d+np.cos(a)*c
            if j+1<h:
                d*=10**(-.4/20)
                if not guard:c=np.roll(c,-q*up,axis=1)
                elif q>0:c=np.pad(c[:,q*up:],((0,0),(0,q*up)))
                else:c=np.pad(c[:,:q*up],((0,0),(-q*up,0)))
                c*=10**(-.5/20)
        full=c[:,ig:ig+ns] if guard and q<0 else c[:,:ns]
        spec=np.fft.fft(full,axis=1)/ns
        for lane,m in enumerate(end):
            ix=3*lane*n+n-1+np.arange(n)
            ret+=spec[:,ix]*np.exp(-2j*pi*ix*m/n)*rw[lane]*sqrt(split[b]/l)
        prices.append(price)
    return ret*sqrt(g/br),np.array(prices)
def trial(n,k,l,db,br,seed,profile,q,offset,orientation,allocation,sl=4.,cols=15):
    ga=10**(db/10);u,c=design(l,.65,3,.25,.08,.25,.3,groups=l);al=c.sum()/sqrt(l);rw=c*sqrt(l)/al;g=ga*al*al;fixed=sum(u*u)/(.008*sl)
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    if profile=='correlated':ws=.3*ws+.7*ws[:,:1,:];ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(cols,n));t=x@ws[0].T;desired=t@ws[1].T
    def fit(w):
        share=np.ones(k)/k;mk=lambda a:program(a,k,l,g,sl,q,offset,orientation,share)
        if allocation:
            _,opt=wave(mk(w),np.eye(n)[:1],g,sl,rw,br,share,'weak')
            share=(opt**(1/3))/sum(opt**(1/3))
        weak=wave(mk(w),np.eye(n),g,sl,np.ones(l),br,share,'weak',False)[0]
        np.testing.assert_allclose(weak,w.T,atol=1e-10)
        ps,h,_=iterate(w.astype(complex),w,lambda a:wave(mk(a),np.eye(n),g,sl,rw,br,share,'rotation')[0].T,14,3)
        return mk(ps),min(h),share
    a,e,s=fit(ws[0]);b,e2,s2=fit(ws[1]);y,wp=wave(a,x,g,sl,rw,br,s,'depleted')
    nr=np.random.default_rng(seed+9322);sn=sqrt(PORT_PHOTONS/br)
    z=wave(b,y+sampled_noise(nr,y.shape,ga)*sn,g,sl,rw,br,s2,'depleted')[0]+sampled_noise(nr,y.shape,ga)*sn
    sig=n*br*PHOTON_PJ*(1-1/ga)/SOA
    def cost(ch):
        return evaluate((MVMCall(j,n*n,sig,(PumpRead('W',j if ch else 0,float(sum(wp)),.99),PumpRead('end',0,fixed,1.))) for j in range(17)),{'W':ReturnPath(.8),'end':ReturnPath(1.4)})['wall_fj_per_mac']
    h=max(len(p) for p,_,_ in a)
    return dict(n=n,k=k,l=l,db=db,brightness=br,seed=seed,profile=profile,shear_stride=q,chronological_start=offset,orientation=orientation,allocated=allocation,
                splitter_power=s.tolist(),fit=[e,e2],pair_noisy=relative(z,desired),fresh_W_fj=cost(1),same17_fj=cost(0),physical_compute_visits=sum(len(p) for p,_,_ in a),
                per_guide_weight_optical_pj=wp.tolist(),relative_hop_delay_ps=q*40/n,guarded_frame_ps=40*(1+q*(h-1)/n),
                possible_at_1g_by_temporal_duty=(40*(1+q*(h-1)/n)+12)*h<=1000,terminal_visits=3*l,source_teeth=l*(2*n-1),source_span_thz=((3*l-1)*n-2)*.025)
if __name__=='__main__':
    for n,k,l,qs in [(48,2,2,[1]),(64,4,1,[1,3]),(48,3,2,[1,5]),(56,4,1,[1,3])]:
        for profile in ['correlated','dense']:
            for seed in [101,159]:
                for q in qs:
                    for off in [0,n//7,n//3]:
                        for ori in ['forward','alternate','reverse']:
                            for share in [False,True]:
                                print(json.dumps(trial(n,k,l,25,100000,seed,profile,q,off,ori,share),allow_nan=False),flush=True)
