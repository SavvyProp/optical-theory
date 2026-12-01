"""Householder/isometry compiler with reciprocal rectangular, finite-pump color pairs."""
import json
from datetime import datetime,timezone
import numpy as np
from reflectors import OUT,dense,program,relative,transfer
from multimode_load import SCALE
from subvisits import HNU_DATA,HNU_IDLER

def rhs(state,tone_map,ma,mb):
    d,a,e,b,p=state
    select=p[:,tone_map]
    ka=select*ma;kb=select*mb
    dd=-np.einsum('bim,bi->bm',ka.conj(),a)
    da=np.einsum('bim,bm->bi',ka,d)
    de=-np.einsum('bim,bm->bi',kb.conj(),b)
    db=np.einsum('bim,bi->bm',kb,e)
    cross=a[:,:,None]*d[:,None,:].conj()*ma+e[:,:,None].conj()*b[:,None,:]*mb
    dp=np.zeros_like(p)
    # The accepted idlers are contiguous offsets about the central row.
    r=(len(ma)-1)//2;m=d.shape[1]
    for i in range(len(ma)):
        shift=i-r
        if shift==0:dp-=cross[:,i]
        elif shift>0:dp[:,shift:]-=cross[:,i,:-shift]
        else:dp[:,:shift]-=cross[:,i,-shift:]
    return dd,da,de,db,dp

def evolve(st,tone_map,ma,mb,steps):
    dt=1/steps
    def add(x,dx,dt):return tuple(i+dt*j for i,j in zip(x,dx))
    for _ in range(steps):
        a=rhs(st,tone_map,ma,mb);b=rhs(add(st,a,dt/2),tone_map,ma,mb)
        c=rhs(add(st,b,dt/2),tone_map,ma,mb);d=rhs(add(st,c,dt),tone_map,ma,mb)
        st=tuple(x+dt*(aa+2*bb+2*cc+dd)/6 for x,aa,bb,cc,dd in zip(st,a,b,c,d))
    return st

def stage(w,x,y,k,leak,err,bit,ghz,ncopies=2,cached=None,restoration="ordinary"):
    n=len(w);pre,sgn,vec,s,m=cached if cached is not None else program(w,'dilation'); assert not pre and m==2*n
    scale=SCALE*np.sqrt(ghz/25);slope=.032*ghz/25
    d=np.pad((x+1j*y)/np.sqrt(2)*scale,((0,0),(0,n)))*sgn
    b=np.pad((x-1j*y)/np.sqrt(2)*scale,((0,0),(0,n)))*sgn
    vec=np.array(vec)
    if bit:
        step=np.max(abs(vec))/(2**(bit-1)-1);vec=np.rint(vec/step)*step
    rng=np.random.default_rng(n+772);r=1 if leak else 0
    tone=np.arange(m)[None,:]+np.arange(-r,r+1)[:,None]
    ma=np.where((tone>=0)&(tone<m),np.where(np.arange(-r,r+1)==0,1.,leak)[:,None],0.)
    mb=ma*(1+err*rng.normal(size=ma.shape))
    tone=tone.clip(0,m-1);pump=signal=0.;worst=drop=phsum=inv=0.
    for mask in vec:
        shape=mask*np.pi/k;ideal=np.vdot(shape,shape).real;p=np.broadcast_to(shape,(len(x),m)).astype(complex).copy()
        a=np.zeros((len(x),2*r+1),complex);e=np.zeros_like(a)
        for j in range(k):
            if j==0:pump+=ideal
            else:
                rem=np.sum(abs(p)**2,axis=1);pump+=np.mean(np.maximum(ideal-rem*10**(-.8/10),0.));p*=np.sqrt(ideal/rem)[:,None]
            before=np.sum(abs(d)**2+abs(b)**2,axis=1)+np.sum(abs(a)**2+abs(e)**2,axis=1)
            ps=np.sum(abs(p)**2+abs(b)**2,axis=1)+np.sum(abs(a)**2,axis=1)
            d,a,e,b,p=evolve((d,a,e,b,p),tone,ma,mb,max(3,int(np.ceil(40/k))))
            after=np.sum(abs(d)**2+abs(b)**2,axis=1)+np.sum(abs(a)**2+abs(e)**2,axis=1)
            qs=np.sum(abs(p)**2+abs(b)**2,axis=1)+np.sum(abs(a)**2,axis=1)
            inv=max(inv,float(np.max(abs(after-before)/before)),float(np.max(abs(qs-ps)/ps)))
            worst=max(worst,float(np.max(np.linalg.norm(p-shape,axis=1)/np.sqrt(ideal))))
            def energy():
                return np.mean(np.sum(abs(d)**2*HNU_DATA+abs(b)**2*HNU_IDLER,axis=1)+np.sum(abs(a)**2*HNU_IDLER+abs(e)**2*HNU_DATA,axis=1))/scale**2*60000
            prev_energy=energy();T=10**(-.5/10)
            if callable(restoration):
                d,a,e,b=restoration(d,a,e,b,scale)
            elif restoration=="twin":
                # Net map of equal loss and a phase-sensitive two-mode
                # amplifier with r=−log(T)/2. No ideal projection is imposed.
                c=(1+T)/2;sn=(1-T)/2
                d,b=c*d+sn*b.conj(),c*b+sn*d.conj()
                a,e=c*a-sn*e.conj(),c*e-sn*a.conj()
            signal+=max(0.,energy()-T*prev_energy)/.121
        drop+=float(np.sum(abs(a)**2+abs(e)**2));phsum+=float(np.sum(after))
    d=d[:,:n]*s/scale;b=b[:,:n]*s/scale
    xx=(d+b)/np.sqrt(2);yy=-1j*(d-b)/np.sqrt(2)
    denom=ncopies*n*n
    term=np.mean(np.sum(abs(xx)**2+abs(yy)**2,axis=1))*60000*HNU_DATA*(1-1/s**2)/(.121*denom)
    var=(s*s*(n*k*(10**(.5/10)-1)+1)-1)/60000
    return xx,yy,dict(core_visits=len(vec)*k,core_pump=pump*1000/(slope*.25*denom),inline=signal/denom,terminal=term,
                      core_complex_noise_var=var,peak_pump_vector_distortion=worst,relative_photon_invariant_error=inv,
                      discarded_scalar_modes_fraction=drop/phsum)

def main():
    rows=[]
    for n in (8,16,32,48,64,96,128,256):
        ghz=25. if 2*n<=261 else 12.5
        rng=np.random.default_rng(n+872);x=rng.uniform(-np.sqrt(3),np.sqrt(3),(3,n));y=rng.uniform(-np.sqrt(3),np.sqrt(3),(3,n))
        mats=dense(n,261126);tar=np.concatenate((x,y))@mats[0].T@mats[1].T
        cases=[(4,0.,0.,0),(8,.03,.003,9),(16,.03,.003,9),(24,.03,.003,9)]
        if n<=64:cases+=[(1,0.,0.,0),(16,0.,0.,0),(16,.03,0.,0),(16,.03,.01,8)]
        for k,l,er,bit in cases:
            xx=x;yy=y;led=[]
            for w in mats:
                xx,yy,v=stage(w,xx,yy,k,l,er,bit,ghz);led.append(v)
            diff=relative(np.concatenate((xx,yy)),tar)
            vv=led[1]['core_complex_noise_var']+np.sum(mats[1]**2)/n*led[0]['core_complex_noise_var']
            no=np.sqrt(vv/np.mean(abs(tar)**2))
            rows.append(dict(width=n,k=k,leak=l,coupling_mismatch=er,pump_bits=bit,source_pump_teeth=2*n,spacing_ghz=ghz,
                       source_span_thz=(2*n-1)*ghz/1000,main_visits=n*k,actual_independent_columns=6,
                       useful_real_macs_per_core_transit=2*n/k,systematic=diff,noise=no,rss_pair=np.hypot(diff,no),
                       mean_partial_core_fj_mac=np.mean([a['core_pump']+a['inline']+a['terminal'] for a in led]),stages=led))
        print(n,flush=True)
    d=dict(sequence=32,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='002/010/021/027',
       name="Exact arbitrary-matrix Householder compilation with a transpose-matched many-to-one/one-to-many reciprocal companion",
       construction="Use the constructive 2N×N isometry [W/s; sqrt(I−W†W/s²)] and exact thin QR from 002. Each of N programmed pumps rotates a length-2N bright state into one selected idler and back, implementing a native rank-one Householder reflector after pi integrated angle. Add a second physical mode pair with ONE scalar data mode and 2N idler modes, driven by exactly the TRANSPOSE coupling of the first pair and the SAME pump. Its initialized conjugate takes the reciprocal trajectory and cancels the full pump-vector derivative even for rectangular H. x,y are independently supplied signed-real columns; packed hybrids and fixed single-tone SFG boundary as in 027 create and recover the companion. Carry both pairs across k coherent subvisits of each projector. The complement starts in vacuum, is dropped only at matrix termination, and selected scalar stray idlers are cleared at each factor boundary.",
       hypothesis="The rectangular adjoint partner should restore the cheap weakly driven reflector schedule that failed in the direct finite-pump experiment 010, while retaining analytic fresh-matrix programmability at every width rather than learning factors.",
       falsifier="Integrate all finite pump, both large data/idler vectors and the selected scalar modes in each reciprocal channel. Include two unwanted neighboring scalar modes with 3% field coupling and shifted real pump addresses, 8/9-bit masks, 0.3–1% random reciprocity mismatch, two fresh dense matrices, six independently supplied columns and both photon invariants. Use explicit source span ceiling and reduce spacing to 12.5GHz for N=256, halving the assumed per-pJ area-square coefficient with doubled pulse duration.",
       assumptions="Pump arithmetic and native two-port matrix response tested here. Energy is main core and terminal restoration only. The required packed-transform boundary frequency converter, reverser, gain and hybrid are independently priced/loaded in 027/029, not silently added from a different width. 60k photons/unit, 0.5dB inline each mode, 12.1% wall including visible idler, .032/pJ at 25GHz and 25% wall. Varying W pays each new shape first fill; pump reused only within k identical subvisits at .8dB loss. Engineering one bright output row simultaneously with the transpose bright input column in distinct orthogonal modes sharing this pump at full bandwidth remains a demanding condition. Fixed input sign ramp from the isometry compiler, mode selectors, pumps and real gain/noise/saturation remain unpriced.",rows=rows)
    (OUT/'proposal-032.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
