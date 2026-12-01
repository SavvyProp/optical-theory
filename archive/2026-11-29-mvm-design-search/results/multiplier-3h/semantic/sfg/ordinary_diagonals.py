"""Use physical ordinary diagonals instead of cyclic wrap to eliminate the native output fold."""
import argparse,json
from math import sqrt,pi
import numpy as np
from packed_lanes import tap_guard
from serial_terminal import design
from nonlinear_compiler import iterate
from inverse_program import PORT_PHOTONS,PUMP_PHOTON_FJ,PHOTON_PJ,COUPLING,SOA,sampled_noise,relative
from grouped_circular_stress import to_time,depleted
from resident_pump_energy import MVMCall,PumpRead,ReturnPath,evaluate

def layout(w,k,l,g,slope):
    n=len(w);i=np.arange(n);d=np.arange(2*n-1);table=np.zeros((2*n-1,n),complex)
    r,j=np.indices((n,n));table[r-j+n-1,j]=w
    four=np.fft.ifft(table,axis=1).T*np.exp(2j*pi*np.outer(i,d)/n)
    segs=np.array_split(i,k*l);out=[]
    for t in range(k):
        ss=segs[t*l:(t+1)*l];length=max(map(len,ss));seq=np.zeros((length,3*n*(l-1)+2*n-1),complex)
        ends=[]
        for lane,s in enumerate(ss):
            off=3*n*lane;slots=np.arange(length-len(s),length);ends.append(s[-1])
            seq[slots,off:off+2*n-1]=four[s]*10**((.4*slots+.5*(length-1-slots))/20)[:,None]*(sqrt(l)*k/(sqrt(g*slope)*COUPLING))
        out.append((seq,ends))
    return out

def packed_band_window_spectrum(lane, n, transmission, spectrum, band_stride=None):
    """Demultiplex one physical 3N-2-bin band, pass its timed register, and project.

    The finite-window optical calculation assumes the stated periodic 40 ps
    packet and ideal rejection in the two empty bins between raw signal bands.
    """
    first=3*lane*n if band_stride is None else lane*band_stride+n-1
    count=3*n-2 if band_stride is None else n
    separated=np.zeros_like(spectrum)
    separated[:,first:first+count]=spectrum[:,first:first+count]
    return np.fft.fft(np.fft.ifft(separated,axis=-1)*transmission,axis=-1)

def flow(p,x,g,slope,weights,bright,mode,guard=True,up=24,device=None,pitch_ghz=25.,collect_raw=False,
         branch_window_transmission=None,band_stride=None):
    n=x.shape[-1];k=len(p);l=len(p[0][1]);up=max(up,6*l+4);ns=n*up
    h=max(len(seq) for seq,_ in p)-1;base=to_time(x,ns)*sqrt(bright/k)
    if guard:base=tap_guard(base,h,up,1.5*pitch_ghz/25,0.,.3)
    y=np.zeros_like(x,dtype=complex);energy=0.;kept=[]
    bands=np.zeros((len(x),l,n),complex) if collect_raw else None
    for branch,(seq,ends) in enumerate(p):
        d=base.copy();c=np.zeros_like(d)
        for j,tones in enumerate(seq):
            q=to_time(tones,ns)
            if guard:q=np.r_[q,q[:h*up]]
            energy+=np.sum(abs(q)**2)/ns*PUMP_PHOTON_FJ/1000
            if device is not None:d,c=device(d,q,c,slope,mode)
            elif mode=='depleted':d,c=depleted(d,q,c,slope,12)
            elif mode=='rotation':
                a=COUPLING*sqrt(slope)*abs(q);z=COUPLING*sqrt(slope)*q*np.sinc(a/pi)
                d,c=np.cos(a)*d-z.conj()*c,z*d+np.cos(a)*c
            else:c+=COUPLING*sqrt(slope)*d*q
            if j+1<len(seq):
                d*=10**(-.4/20);c=(np.pad(c[:,up:],((0,0),(0,up))) if guard else np.roll(c,-up,axis=1))*10**(-.5/20)
        window=c[:,:ns]
        packed_windows=branch_window_transmission is not None and branch_window_transmission.ndim==3
        if branch_window_transmission is not None and not packed_windows:
            window=window*branch_window_transmission[branch]
        spec=np.fft.fft(window,axis=1)/ns;kept0=0.
        for lane,end in enumerate(ends):
            lane_spec=packed_band_window_spectrum(lane,n,branch_window_transmission[branch,lane],spec,band_stride) if packed_windows else spec
            offset=lane*(3*n if band_stride is None else band_stride)
            ix=offset+n-1+np.arange(n);piece=lane_spec[:,ix]
            registered=piece*np.exp(-2j*pi*ix*end/n)/sqrt(k)
            y+=registered*weights[lane]/sqrt(l);kept0+=np.sum(abs(piece)**2)
            if collect_raw:bands[:,lane]+=registered
        kept.append(kept0/max(np.sum(abs(spec)**2),1e-30))
    if collect_raw:return y*sqrt(g/bright),energy,kept,bands
    return y*sqrt(g/bright),energy,kept
def experiment(n,k,l,db,bright,seed,eta,tm,correct=True,cols=16,phase_slope=4.,terminal_slope=4.,route_db=0.,profile='dense'):
    amp=10**(db/10);u,c=design(l,eta,tm,.25,.08,.25,.3,groups=l);alpha=c.sum()/sqrt(l)
    rw=c*sqrt(l)/alpha;g=amp*alpha**2*10**(-route_db/10);fixed=sum(u*u)/(.008*terminal_slope)
    rng=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rng.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    if profile=='correlated':
        ws=ws*.3+ws[:,:1,:]*.7;ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    elif profile=='complex':
        ws=ws+1j*rng.normal(size=(2,n,n))/sqrt(n);ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    elif profile=='orthogonal':ws=np.array([np.linalg.qr(w)[0] for w in ws])
    x=rng.uniform(-sqrt(3),sqrt(3),(cols,n));t=x@ws[0].T;v=t@ws[1].T
    def fit(w):
        f=lambda b:layout(b,k,l,g,phase_slope)
        pre=f(w)
        weak=flow(pre,np.eye(n),g,phase_slope,np.ones(l),bright,'weak',False)[0]
        np.testing.assert_allclose(weak,w.T,rtol=1e-10,atol=1e-10)
        if correct:
            b,h,_=iterate(w.astype(complex),w,lambda c:flow(f(c),np.eye(n),g,phase_slope,rw,bright,'rotation')[0].T,15,4)
            return f(b),min(h),relative(weak,w.T)
        return pre,None,relative(weak,w.T)
    p,e,weak=fit(ws[0]);q,e2,weak2=fit(ws[1]);y,wp,splits=flow(p,x,g,phase_slope,rw,bright,'depleted')
    z=flow(q,y,g,phase_slope,rw,bright,'depleted')[0];nr=np.random.default_rng(np.random.SeedSequence([seed,n,731]));sf=sqrt(PORT_PHOTONS/bright)
    zn=flow(q,y+sampled_noise(nr,y.shape,amp)*sf,g,phase_slope,rw,bright,'depleted')[0]+sampled_noise(nr,y.shape,amp)*sf
    signal=n*bright*PHOTON_PJ*(1-1/amp)/SOA
    def quote(change):
        calls=(MVMCall(i,n*n,signal,(PumpRead('W',i if change else 0,wp,.99),PumpRead('end',0,fixed,1.))) for i in range(17))
        return evaluate(calls,{'W':ReturnPath(.8),'end':ReturnPath(.8+.3*(tm-1))})
    fr=quote(1);re=quote(0);vis=sum(len(s) for s,_ in p)
    return dict(width=n,k=k,lanes=l,db=db,brightness=bright,seed=seed,compute_slope=phase_slope,
                matrix_profile=profile,terminal_slope=terminal_slope,extra_routing_db=route_db,nonlinear_inverse=correct,terminal_target=eta,terminal_actual=alpha**2,physical_terminal_visits=tm*l,
                terminal_pump_frequency_count=l,weight_pump_frequency_count=l*(2*n-1),pump_span_slots=(3*l-1)*n-1,
                raw_idler_span_slots=3*l*n-2,used_idler_teeth=l*n,selected_idler_power_fractions=splits,
                physical_compute_visits=vis,macs_per_compute_visit=n*n/vis,physical_nonlinear_guides=k+1,
                weak_absolute_basis=[weak,weak2],strong_absolute_basis=[e,e2],weight_pump_pj=wp,terminal_fixed_pump_pj=fixed,
                expected_single=np.sqrt((np.sum(abs(y-t)**2)+(amp-1)/bright*y.size)/np.sum(abs(t)**2)),
                pair_noisy=relative(zn,v),pair_deterministic=relative(z,v),fresh_everything_fj=fr['fresh_wall_fj_per_mac'],
                fresh_W_shared_terminal_fj=fr['wall_fj_per_mac'],same17_all_fj=re['wall_fj_per_mac'])
if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--widths',nargs='+',type=int,default=[32,48,64,80]);ap.add_argument('--ks',nargs='+',type=int,default=[2,3])
    ap.add_argument('--lanes',nargs='+',type=int,default=[1,2,3]);ap.add_argument('--gains',nargs='+',type=int,default=[24,25]);ap.add_argument('--etas',nargs='+',type=float,default=[.65,.85])
    ap.add_argument('--passes',type=int,default=3);ap.add_argument('--seed',type=int,default=261126);z=ap.parse_args()
    for n in z.widths:
        for k in z.ks:
            for l in z.lanes:
                for g in z.gains:
                    for eta in z.etas:
                        print(json.dumps(experiment(n,k,l,g,100000,z.seed,eta,z.passes),allow_nan=False),flush=True)
