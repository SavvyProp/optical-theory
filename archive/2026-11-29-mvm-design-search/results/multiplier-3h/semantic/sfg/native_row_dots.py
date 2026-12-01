"""Explicit parallel dot-product SFG benchmark with a charged directly native DFG writer."""
import argparse,json
from math import sqrt,ceil,pi
import numpy as np
from scipy.optimize import least_squares
from inverse_program import PORT_PHOTONS,PUMP_PHOTON_FJ,PHOTON_PJ,COUPLING,SOA,sampled_noise,relative
from grouped_circular_stress import to_time,depleted
from resident_pump_energy import PumpRead,MVMCall,ReturnPath,evaluate
from nonlinear_compiler import iterate

def native_writer(b,eta,mode,passes,hop):
    # A sparse idler at h*S is translated to native row h. The required tones
    # are h*(S-1). A flat guide imposes the same Toeplitz transfer kernel at
    # every translated input, hence each row sees a DIFFERENT harmonic tap.
    r=10**(-hop/20);psum=sum(r**j for j in range(passes));field_survive=r**(passes-1)
    if mode=='serial':
        angle=np.arcsin(sqrt(eta))/psum
        return np.full(b,angle),np.full(b,field_survive*sqrt(eta))
    goal=np.full(b,sqrt(eta))
    def c(q):
        t=np.fft.ifft(q,n=1024)*1024
        kernel=t*psum*np.sinc(abs(t)*psum/pi)
        return (np.fft.fft(kernel)/len(kernel)).real[:b]*field_survive
    def res(q):return np.r_[c(q)-goal,1e-6*q]
    best=None
    for scale in [.4,1.,2.,3.]:
        z=least_squares(res,np.full(b,scale*np.arcsin(sqrt(eta))/psum/sqrt(b)),max_nfev=100)
        if best is None or np.linalg.norm(z.fun)<np.linalg.norm(best.fun):best=z
    return best.x,c(best.x)
def pattern(w,k,b,g,coeff,slope,route_db):
    n=len(w);groups=np.array_split(np.arange(n),k);program=[]
    for indices in groups:
        chunks=[indices[j:j+b] for j in range(0,len(indices),b)];seq=[]
        for j,ls in enumerate(chunks):
            tone=np.zeros((2*b-1)*n,complex)
            for h,ri in enumerate(ls):
                tune=sqrt(k/g)*10**((j*.4+route_db)/20)/(coeff[h]*COUPLING*sqrt(slope))
                tone[2*n*h:2*n*h+n]=w[ri,::-1]*tune
            seq.append((ls,tone))
        program.append(seq)
    return program
def flow(p,x,g,slope,coeff,route,bright,mode,up=20):
    n=len(x[0]);b=len(coeff);k=len(p);S=n*max(up,5*b+4)
    initial=to_time(x,S)*sqrt(bright/k);ret=np.zeros((len(x),n),complex);wp=0.;kept=[];visits=0
    for seq in p:
        d=initial.copy()
        for j,(rows,tones) in enumerate(seq):
            q=to_time(tones,S);c=np.zeros_like(d);wp+=sum(abs(tones)**2)*PUMP_PHOTON_FJ/1000;visits+=1
            if mode=='depleted':d,c=depleted(d,q,c,slope,12)
            elif mode=='rotation':
                a=COUPLING*sqrt(slope)*abs(q);v=COUPLING*sqrt(slope)*q*np.sinc(a/pi)
                d,c=np.cos(a)*d,d*v
            else:c=COUPLING*sqrt(slope)*d*q
            allbins=np.fft.fft(c,axis=1)/S
            ix=n-1+2*n*np.arange(len(rows));chosen=allbins[:,ix]
            ret[:,rows]=chosen*coeff[:len(rows)]*sqrt(g/bright)*10**(-route/20)
            kept.append(np.sum(abs(chosen)**2)/max(np.sum(abs(allbins)**2),1e-20))
            if j+1<len(seq):d*=10**(-.4/20)
    return ret,wp,float(np.mean(kept)),visits
def example(n,k,b,db,bright,seed,eta,writer,passes,slope=4.,route=.5,cols=12,steps=12):
    g=10**(db/10);u,coef=native_writer(b,eta,writer,passes,.25);rng=np.random.default_rng(np.random.SeedSequence([seed,n]));w=rng.normal(size=(2,n,n));w/=np.linalg.norm(w,axis=2,keepdims=True)
    x=rng.uniform(-sqrt(3),sqrt(3),(cols,n));t=x@w[0].T;v=t@w[1].T
    def fit(mx):
        mk=lambda z:pattern(z,k,b,g,coef,slope,route);p=mk(mx)
        weak=flow(p,np.eye(n),g,slope,coef,route,bright,'weak')[0];np.testing.assert_allclose(weak,mx.T,atol=1e-10,rtol=1e-10)
        c,err,_=iterate(mx.astype(complex),mx,lambda z:flow(mk(z),np.eye(n),g,slope,coef,route,bright,'rotation')[0].T,steps,4)
        return mk(c),min(err),relative(weak,mx.T)
    p,e,weak=fit(w[0]);q,e2,weak2=fit(w[1]);y,wp,kept,vis=flow(p,x,g,slope,coef,route,bright,'depleted')
    z=flow(q,y,g,slope,coef,route,bright,'depleted')[0];nr=np.random.default_rng(np.random.SeedSequence([seed,n,731]));sf=sqrt(PORT_PHOTONS/bright)
    zn=flow(q,y+sampled_noise(nr,y.shape,g)*sf,g,slope,coef,route,bright,'depleted')[0]+sampled_noise(nr,y.shape,g)*sf
    # Terminal program addresses a different native-output subset each slot.
    # All fixed masks are resident across vectors, but independent within one.
    fixed=(n*u[0]**2 if writer=='serial' else vis*np.sum(u*u))/.032;signal=n*bright*PHOTON_PJ*(1-1/g)/SOA
    def quote(ch):
        s=(MVMCall(i,n*n,signal,(PumpRead('W',i if ch else 0,wp,.99),PumpRead('end',0,fixed,1.))) for i in range(17))
        return evaluate(s,{'W':ReturnPath(.8),'end':ReturnPath(.8+.25*(passes-1))})
    f=quote(1);r=quote(0);return dict(width=n,k=k,rows_per_guide_visit=b,seed=seed,oriented='severally addressed native row outputs',
            writer=writer,terminal_subpasses=passes,target_writer_eta=eta,per_row_actual_writer_power=(coef**2).tolist(),
            upstream_compute_visits=vis,native_terminal_visits=(n if writer=='serial' else vis)*passes,physical_compute_guides=k,
            single_time_shared_DFG=1,active_weight_teeth=b*n,weight_span_slots=(2*b-1)*n,
            raw_selected_idler_teeth=b,mean_selected_idler_power_fraction=kept,independent_real_macs_per_compute_visit=n*n/vis,
            db=db,brightness=bright,weight_optical_pj=wp,native_writer_fixed_optical_pj=fixed,weak_basis=[weak,weak2],strong_basis=[e,e2],
            pair_det=relative(z,v),pair_noisy=relative(zn,v),single_expected=np.sqrt((np.sum(abs(y-t)**2)+(g-1)/bright*y.size)/np.sum(abs(t)**2)),
            fresh_W_shared_terminal_fj=f['wall_fj_per_mac'],same17_fj=r['wall_fj_per_mac'])
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--widths',type=int,nargs='+',default=[24,48,64]);p.add_argument('--rows',type=int,nargs='+',default=[1,2,3,4]);p.add_argument('--k',type=int,nargs='+',default=[1,2,4]);p.add_argument('--gain',type=int,nargs='+',default=[20,24,25]);s=p.parse_args()
    for n in s.widths:
        for b in s.rows:
            for k in s.k:
                for g in s.gain:
                    for writer in ['serial','simultaneous']:
                        print(json.dumps(example(n,k,b,g,100000,261126,.65,writer,3),allow_nan=False),flush=True)
