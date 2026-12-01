"""Distinguish independently addressed 25 GHz carriers from the lines of a periodic drive."""
import json,math
from math import sqrt,pi
import numpy as np
from scipy.linalg import solve
from scipy.ndimage import map_coordinates
from ordinary_diagonals import layout,flow
from nonlinear_compiler import iterate
from serial_terminal import design
from interleaved_loops import clearance_calendar,calendar
from inverse_program import PORT_PHOTONS,PHOTON_PJ,PUMP_PHOTON_FJ,SOA,relative,sampled_noise
from grouped_circular_stress import depleted

class VisitFields:
    def __init__(self,seq):self.seq=iter(seq)
    def __call__(self,d,p,c,sl,mode):return depleted(d,next(self.seq),c,sl,12)
def make(p,n,cap,ridge,method,ns=32768,up=20,edge=3.,spectrum_sink=None):
    samples=np.arange(ns)*1000/ns;ixfreq=np.rint(np.fft.fftfreq(ns)*ns).astype(int)
    reconstructed=[];stats=[];total_pj=0.;wanted_pj=0.
    for seq,ends in p:
        h=len(seq);guard=40*(1+(h-1)/n);cc=clearance_calendar(h,guard,12)
        phases=np.array(cc['visit_phases_ps']);tt=40*np.arange(n*up+(h-1)*up)/(n*up)
        target=np.zeros(ns,complex);body=np.zeros(ns);carrier=len(seq[0]);span=25*(carrier-1)
        for j,t in enumerate(phases):
            rel=(samples-t+edge)%1000-edge;m=(rel>=-edge)&(rel<guard+edge);vt=rel[m]
            shape=np.ones_like(vt)
            if edge:
                before=vt<0;after=vt>guard
                shape[before]=.5+.5*np.cos(pi*vt[before]/edge)
                shape[after]=.5+.5*np.cos(pi*(vt[after]-guard)/edge)
            # A quasi-CW carrier within every pump burst; exact finite window,
            # including a cosine amplitude taper outside the useful guarded part.
            field=np.polynomial.polynomial.polyval(np.exp(2j*pi*vt/40),seq[j])
            target[m]+=field*shape;body[m]=(vt>=0)&(vt<guard)
        fft=np.fft.fft(target)/ns;ener=abs(fft)**2;eligible=(abs(ixfreq-span/2)<=3250)
        total=ener.sum();order=np.argsort(ener)[::-1];cum=np.cumsum(ener[order])/total
        if spectrum_sink is not None:spectrum_sink.append(dict(time=samples,field=target,frequencies_ghz=ixfreq,power=ener,cumulative=cum,phases=phases,guard=guard))
        cuts={str(f):int(np.searchsorted(cum,f)+1) for f in [.5,.9,.95,.99,.999]}
        er=ener.copy();er[~eligible]=-1
        use=np.argpartition(er,-cap)[-cap:];use=use[np.argsort(ixfreq[use])]
        if method=='truncated':coef=fft[use]
        elif method=='native_windows':
            wf=np.fft.fft(body)/ns;b=np.fft.fft(body*target)/ns
            gram=wf[np.mod(use[:,None]-use[None,:],ns)];gram.flat[::cap+1]+=ridge
            coef=solve(gram,b[use],assume_a='her')
        elif method=='dynamic':coef=None
        else:raise ValueError(method)
        if coef is None:realized=target.copy()
        else:
            spec=np.zeros_like(fft);spec[use]=coef;realized=np.fft.ifft(spec)*ns
        seqs=[]
        for phase in phases:
            pos=np.atleast_2d((phase+tt)%1000*ns/1000)
            # Periodic interpolation is applied to the band-limited realized
            # drive on a 32.768 THz sampling grid.
            z=map_coordinates(realized.real,pos,order=5,mode='grid-wrap')+1j*map_coordinates(realized.imag,pos,order=5,mode='grid-wrap')
            seqs.append(z)
        reconstructed.extend(seqs)
        actual_energy=np.mean(abs(realized)**2)*25*PUMP_PHOTON_FJ/1000
        baseline_energy=total*25*PUMP_PHOTON_FJ/1000;total_pj+=actual_energy;wanted_pj+=baseline_energy
        stats.append(dict(global_1GHz_lines_for_energy=cuts,fraction_power_on_exact_25GHz_grid=float(ener[ixfreq%25==0].sum()/total),
                          ideal_power_in_primary_6p5THz=float(ener[eligible].sum()/total),kept_ideal_spectrum_fraction=float(ener[use].sum()/total),
                          realized_pump_power_vs_unconstrained=actual_energy/baseline_energy,window_field_error=relative(realized[body>0],target[body>0]),
                          ideal_occupied_phase_fraction=body.mean(),bank_active_frequency_channels=int(np.count_nonzero(np.any(abs(seq)>1e-15,axis=0))),
                          cap_wideband_static_lines=cap,footprint_span_of_kept_lines_thz=float(np.ptp(ixfreq[use])/1000)))
    return reconstructed,total_pj,wanted_pj,stats
def case(n,k,l,seed,cap,method,ridge,db=25,br=100000,slope=4.,up=20):
    ga=10**(db/10);u,c=design(l,.65,3,.25,.08,.25,.3,groups=l);a=c.sum()/sqrt(l);rw=c*sqrt(l)/a;g=ga*a*a;fixed=sum(u*u)/(.008*slope)
    rg=np.random.default_rng(np.random.SeedSequence([seed,n]));ws=rg.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True)
    x=rg.uniform(-sqrt(3),sqrt(3),(14,n));target=x@ws[0].T@ws[1].T
    def fit(w):
        mk=lambda b:layout(b,k,l,g,slope);b,_,_=iterate(w.astype(complex),w,lambda b:flow(mk(b),np.eye(n),g,slope,rw,br,'rotation',up=up)[0].T,13,3)
        z=mk(b);waves,ep,ref,ss=make(z,n,cap,ridge,method,up=up)
        return z,waves,ep,ref,ss
    z0,f0,eng,ref,st=fit(ws[0]);z1,f1,_,_,_=fit(ws[1]);nr=np.random.default_rng(seed+749);sn=sqrt(PORT_PHOTONS/br)
    y=flow(z0,x,g,slope,rw,br,'depleted',up=up,device=VisitFields(f0))[0]
    z=flow(z1,y+sampled_noise(nr,y.shape,ga)*sn,g,slope,rw,br,'depleted',up=up,device=VisitFields(f1))[0]+sampled_noise(nr,y.shape,ga)*sn
    sig=n*br*PHOTON_PJ*(1-1/ga)/SOA;term=fixed/.25*(1+16*(1-10**(-1.4/10)))/17
    cold=(sig+eng/.25+term)*1000/n**2;shared=(sig+eng/.25*(1+16*(1-.99*10**(-.8/10)))/17+term)*1000/n**2
    return dict(n=n,k=k,l=l,seed=seed,method=method,ridge=ridge,db=db,brightness=br,slope=slope,selected_teeth_per_bank=cap,carrier_pitch_ghz=25,
                order_mode='1ns weight train Fourier support',fine_frequency_grid_ghz=1,bank_diagnostics=st,
                noisy_pair=relative(z,target),weight_pj_all_time=eng,unconstrained_weight_pj_all_time=ref,fresh_W_fj=cold,same17_fj=shared,
                real_parameters_with_static_complex_coefs=k*2*cap,real_parameters_of_full_real_W=n*n,real_parameters_of_full_complex_W=2*n*n,
                physical_visits=n//l,terminal_visits=3*l,carrier_channels_per_guide=l*(2*n-1),width_thz=((3*l-1)*n-2)*.025)
if __name__=='__main__':
    for n,k,l in [(48,2,2),(32,2,2),(64,8,1)]:
        for seed in [101,159]:
            for cap in [128,256,516]:
                for md,reg in [('dynamic',0.),('truncated',0.),('native_windows',.003),('native_windows',.04)]:
                    print(json.dumps(case(n,k,l,seed,cap,md,reg),allow_nan=False),flush=True)
