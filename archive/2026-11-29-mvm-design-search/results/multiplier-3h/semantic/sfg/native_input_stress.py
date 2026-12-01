"""Legal unit-RMS input ensembles, coherent crest probes, and sign-flip stress."""
import argparse,json
from math import pi,sqrt
import numpy as np
from packed_lanes import work,schedule
from coherent_core_visits import RepeatRead
from serial_terminal import design
from inverse_program import relative,PORT_PHOTONS,sampled_noise
from grouped_circular_stress import to_time

def case(n,k,l,gdb,b,seed,r,d,eta=.55,tm=3,search_steps=5):
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    gain=10**(gdb/10);pu,coeff=design(l,eta,tm,.25,.08,.25,.3);alpha=coeff.sum()/sqrt(2*l)
    rw=coeff*sqrt(2*l)/alpha;trans=10**(-.4*(d>1)/10);eff=gain*alpha**2*trans;slope=4.;up=16
    photons=b*sqrt(trans)/d;dev=RepeatRead(r,[.05,.05,.05])
    def wave(p,x,typ):
        return work(p,x,slope,eff,up,0.,1.5,typ,guard=1.,taploss=.3,
                    device=dev,terminal_weights=rw,port_photons=photons)[0]
    def fit(w):
        c=w.astype(complex).copy();best=np.inf;eye=np.eye(n)
        for _ in range(13):
            z=dev.scale_program(schedule(c,k,l,slope,eff,0.));a=wave(z,eye,'rotation').T
            e=relative(a,w)
            if e<best:win=z;best=e;linear=a
            if e<1e-6 or e>2*best:break
            c=c+.85*(w-a)
        return win,linear
    (p,linear),(q,lin2)=map(fit,ws)
    err=linear-ws[0]
    _,sv,vh=np.linalg.svd(np.vstack((err.real,err.imag)),full_matrices=False)
    j=np.arange(n);sel=np.arange(0,2*n, max(1,n//16))
    peak=np.sign(np.cos(2*pi*np.outer(sel+.23,j)/(2*n)));peak[peak==0]=1
    allgroups=[('iid',rng.uniform(-sqrt(3),sqrt(3),(32,n))),('rademacher',rng.choice([-1.,1.],size=(32,n))),
               ('equal_real',np.ones((1,n))),('real_phase_comb',peak),('complex_phase_comb',np.exp(-2j*pi*np.outer(sel,j)/(2*n))),
               ('align_target_rows',np.sign(ws[0])),('linear_worst_bounded',np.sign(vh[:4]))]
    hist=[];results=[];worst=None;worst_score=0.;nr=np.random.default_rng(seed+281)
    def evaluate(x,label,worst_score,worst):
        t=x@ws[0].T;v=t@ws[1].T;y=wave(p,x,'depleted');z=wave(q,y,'depleted')
        e=np.linalg.norm(y-t,axis=1)/sqrt(n);e2=np.linalg.norm(z-v,axis=1)/sqrt(n)
        s=sqrt(PORT_PHOTONS/b);yn=y+sampled_noise(nr,y.shape,gain)*s;zn=wave(q,yn,'depleted')+sampled_noise(nr,y.shape,gain)*s
        scale=20*np.log10(abs(np.sum(y*t.conj(),axis=1)/np.sum(abs(t)**2,axis=1)))
        peakt=np.max(abs(to_time(x,16*n)),axis=-1)/np.sqrt(np.sum(abs(x)**2,axis=1))
        res=dict(label=label,probes=len(x),native_output_abs_pair_rms=sqrt(np.mean(abs(zn-v)**2)),noisy_pair_rel=relative(zn,v),
                 clean_worst_absolute_single=max(e),clean_worst_absolute_pair=max(e2),clean_mean_absolute_single=np.mean(e),
                 loaded_projection_min_db=min(scale),loaded_projection_median_db=np.median(scale),max_input_temporal_crest=max(peakt))
        rank=int(np.argmax(e))
        if e[rank]>worst_score and np.all(abs(abs(x[rank])-1)<1e-8) and np.all(abs(x[rank].imag)<1e-8):
            worst_score=float(e[rank]);worst=x[rank].real.copy()
        return res,worst_score,worst
    for tag,x in allgroups:
        v,worst_score,worst=evaluate(x,tag,worst_score,worst);results.append(v)
    hist.append(worst_score)
    for step in range(search_steps):
        choices=np.tile(worst,(n,1));choices[np.arange(n),np.arange(n)]*=-1
        y=wave(p,choices,'depleted');e=np.linalg.norm(y-choices@ws[0].T,axis=1)/sqrt(n);j=int(np.argmax(e))
        if e[j]<=worst_score:break
        worst_score=float(e[j]);worst=choices[j];hist.append(worst_score)
    last,_,_=evaluate(worst[None,:],'held_sign_coordinate_search',worst_score,worst);results.append(last)
    return dict(width=n,branches=k,lanes=l,gamp_db=gdb,brightness=b,seed=seed,repeated_reads=r,coherent_copies=d,
                small_signal_complex_relative_frobenius=relative(linear,ws[0]),small_signal_absolute_spectral_norm_real_inputs=sv[0],
                stress_history_absolute_native_rms_single=hist,stress_vector=worst.astype(int).tolist(),profiles=results,
                accepted_inputs='All sign patterns use exactly unit rms and individual tooth magnitude 1. Complex phases are a separate native-IQ diagnostic.')
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--width',type=int,default=48);p.add_argument('--seeds',type=int,nargs='+',default=[101,117,159,261126]);p.add_argument('--steps',type=int,default=5);a=p.parse_args()
    for s in a.seeds:
        for r,d in [(1,1),(2,4),(2,8)]:
            print(json.dumps(case(a.width,2,2,25,100000,s,r,d,search_steps=a.steps),allow_nan=False),flush=True)
