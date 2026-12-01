"""Program stationary pump lines directly against the weak native MVM rather than a target burst."""
import json,math
from math import pi,sqrt
import numpy as np
from scipy.linalg import svd
from packed_lanes import tap_guard
from serial_terminal import design
from interleaved_loops import clearance_calendar
from inverse_program import COUPLING,PHOTON_PJ,PUMP_PHOTON_FJ,PORT_PHOTONS,SOA,relative,sampled_noise
from grouped_circular_stress import to_time,depleted

def tones(n,cap,grid):
    nline=2*n-1
    if grid=='native25':return 25*np.arange(min(nline,cap))
    if grid=='detuned25':return np.rint(np.arange(min(nline,cap))*26.3+2.).astype(int)
    # Use independent static 1 GHz narrow lines across the occupied pump band.
    return np.unique(np.rint(np.linspace(-12,(nline-1)*25+12,cap)).astype(int))
def geometry(n,k,cap,grid,coded,db,br,sl,up=20):
    assert n%k==0;h=n//k;ng=(h-1)*up;ns=n*up;g0=10**(db/10);gain=sqrt(g0)
    u,co=design(1,.65,3,.25,.08,.25,.3,groups=1);tr=co[0]
    f=tones(n,cap,grid);rg=np.random.default_rng(741711+n);phasecode=np.ones((k,n),complex)
    if coded:phasecode=np.exp(2j*pi*rg.random((k,n)))
    cs=clearance_calendar(h,40*(1+(h-1)/n),12);ph=np.asarray(cs['visit_phases_ps']);t=np.arange(ns)/ns;all_t=40*np.arange(ns+ng)/ns
    ix=np.arange(n);raw=n-1+ix;diff=raw[:,None]-ix[None,:];mask=tap_guard(np.ones((1,ns)),h-1,up,1.5,0,.3)[0]
    unroll=np.empty((n*n,k*len(f)),complex);base=np.zeros((n,n,len(f)),complex)
    # Omitted splitter and passive EOM insertion are declared; positive phase
    # convention matches to_time and the final native FFT.
    for j in range(h):
        q=h-1-j;env=mask[q*up:q*up+ns]
        kernel=np.fft.fft(env[:,None]*np.exp(2j*pi*np.outer(t,f/25)),axis=0)/ns
        phf=np.exp(2j*pi*f*(ph[j]+q*40/n)/1000)
        phi=np.exp(2j*pi*ix*q/n)
        base+=kernel[diff]*phi[None,:,None]*phf[None,None,:]*10**(-(.4*j+.5*q)/20)
    multiplier=COUPLING*sqrt(sl)*gain*tr/k
    for b in range(k):
        end=(b+1)*h-1;outphase=np.exp(-2j*pi*end*raw/n)
        unroll[:,b*len(f):(b+1)*len(f)]=(base*outphase[:,None,None]*phasecode[b,None,:,None]*multiplier).reshape(n*n,len(f))
    time_matrix=np.exp(2j*pi*np.outer(all_t/1000,f))
    return unroll,(n,k,f,phasecode,ph,t,all_t,time_matrix,u,gain,tr,sl,br,up)
def actual(v,x,m,typ):
    n,k,f,code,ph,t,all_t,tt,u,gain,tr,sl,br,up=m;h=n//k;ener=sum(abs(v)**2)*25*PUMP_PHOTON_FJ/1000
    co=v.reshape(k,len(f));y=np.zeros_like(x,dtype=complex);peak=0.;ns=n*up
    for b in range(k):
        d=tap_guard(to_time(x*code[b],ns)*sqrt(br/k),h-1,up,1.5,0.,.3);c=np.zeros_like(d)
        for j,phase in enumerate(ph):
            pump=tt@(co[b]*np.exp(2j*pi*f*phase/1000));angle=COUPLING*sqrt(sl)*abs(pump);peak=max(peak,angle.max())
            if typ=='weak':c+=COUPLING*sqrt(sl)*d*pump
            elif typ=='rotate':
                w=COUPLING*sqrt(sl)*pump*np.sinc(angle/pi)
                d,c=np.cos(angle)*d-w.conj()*c,w*d+np.cos(angle)*c
            else:d,c=depleted(d,pump,c,sl,14)
            if j+1<h:
                d*=10**(-.4/20);c=np.pad(c[:,up:],((0,0),(0,up)))*10**(-.5/20)
        raw=n-1+np.arange(n);end=(b+1)*h-1
        y+=np.fft.fft(c[:,:ns],axis=-1)[:,raw]/ns*np.exp(-2j*pi*end*raw/n)/sqrt(k)
    return y*gain*tr/sqrt(br),ener,peak
def panel(n,k,cap,grid,coded,seed,db=25,br=100000,sl=4.,reg=(1e-2,.05,.15)):
    a,m=geometry(n,k,cap,grid,coded,db,br,sl);r=np.random.default_rng(np.random.SeedSequence([seed,n]))
    ws=r.normal(size=(2,n,n));ws/=np.linalg.norm(ws,axis=2,keepdims=True);x=r.uniform(-sqrt(3),sqrt(3),(12,n));truth=x@ws[0].T@ws[1].T
    uu,s,vh=svd(a,full_matrices=False,lapack_driver='gesdd');coef=[uu.conj().T@w.ravel() for w in ws]
    sig=n*br*PHOTON_PJ*(1-10**(-db/10))/SOA;fixed=sum(m[8]**2)/(.008*sl)
    end=fixed/.25*(1+16*(1-10**(-1.4/10)))/17
    for lam in reg:
        vs=[vh.conj().T@(s/(s*s+(lam*s[0])**2)*work) for work in coef]
        mw=[(a@v).reshape(n,n) for v in vs]
        j=min(3,n);check=actual(vs[0],np.eye(n)[:j],m,'weak')[0]
        np.testing.assert_allclose(check,mw[0].T[:j],rtol=1e-8,atol=1e-9)
        y,wp,peak=actual(vs[0],x,m,'rotate');yr=actual(vs[1],y,m,'rotate')[0]
        det=None;err=None
        if peak<3.0:
            y,_,_=actual(vs[0],x,m,'depleted');z=actual(vs[1],y,m,'depleted')[0];det=relative(z,truth)
            nar=np.random.default_rng(seed+613);sf=sqrt(PORT_PHOTONS/br);gg=10**(db/10)
            zn=actual(vs[1],y+sampled_noise(nar,y.shape,gg)*sf,m,'depleted')[0]+sampled_noise(nar,y.shape,gg)*sf;err=relative(zn,truth)
        yield dict(n=n,k=k,seed=seed,db=db,brightness=br,source_option=grid,diagonal_phase_codes=coded,cap=cap,actual_independent_static_lines_per_bank=len(m[2]),
                   union_spectral_support_all_banks=len(m[2]),total_complex_weight_amplitudes=k*len(m[2]),smallest_harmonic_spacing_ghz=int(np.diff(m[2]).min()),
                   occupied_span_thz=np.ptp(m[2])/1000,regularizer_over_sigma_max=lam,rank_rtol1e7=int(np.sum(s>s[0]*1e-7)),singles_to_tenth=int(np.sum(s>s[0]*.1)),
                   real_full_W_parameters=n*n,complex_full_W_parameters=2*n*n,weak_basis=[relative(b,w) for b,w in zip(mw,ws)],weak_forward_check=relative(check,mw[0].T[:j]),
                   strong_pair_noiseless_undepleted=relative(yr,truth),peak_rotation=peak,full_depletion_pair_det=det,full_depletion_pair_noisy=err,
                   maybe_overestimated_accuracy_if_high_angle=err is None,weight_optical_pj=wp,fresh_W_fj=(sig+end+wp/.25)*1000/n**2,
                   same17_fj=(sig+end+wp/.25*(1+16*(1-.99*10**(-.8/10)))/17)*1000/n**2,compute_visits=n,terminal_visits=3,installed_nonlinear_guides=k+1,
                   note='Each SFG guide has an independently programmable static CW pump spectrum. Optical energy includes the entire 1ns. Data gating follows the real calendar, while gate electrical/insertion and additional delay loss and output amplifier saturation are unpriced in this representation experiment.')
if __name__=='__main__':
    for n in [24,32,48]:
        for k in [2,4,8,12,16,24]:
            if n%k or n//k>14 or n//k<2:continue
            for grid,cap in [('native25',128),('detuned25',128),('dense1',128),('dense1',256),('dense1',516)]:
                for code in [False,True]:
                    for r in panel(n,k,cap,grid,code,101):print(json.dumps(r,allow_nan=False),flush=True)
