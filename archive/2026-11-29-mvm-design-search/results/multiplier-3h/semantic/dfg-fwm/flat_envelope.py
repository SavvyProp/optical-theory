"""Full travelling-wave BS on a periodic time grid, including all cascaded bins.
Strong stationary reference gives y(t)=phase[p(t)] sin(|p(t)|) x(t).
"""
from math import ceil,pi,sqrt
import numpy as np
from bs_modes import PHOTON_FJ,BRIGHTNESS,relative,record
from bs_maps import grid,nullres
from composite import targets
from parametric import pack,adversaries
from stationary_ref import MEASURED_MATERIAL_EPI2,GUIDE_DB


def timefield(p,l):return np.fft.ifft(p,n=l)*l

def spectrum(t):return np.fft.fft(t)/len(t)


def sine(z):
    mag=abs(z);return z*np.sinc(mag/np.pi)


def arcsine(z):
    mag=abs(z);g=np.ones_like(mag);np.divide(np.arcsin(np.minimum(mag,1)),mag,out=g,where=mag>0)
    return z*g


def tbound(w):
    l=len(w);known=np.linalg.norm(w)
    # Compression of multiplication by bounded temporal transmission to two
    # contiguous frequency windows. Every one of this matrix's entries is a
    # known Fourier coefficient. Largest singular value is a rigorous lower
    # bound even with *unlimited* out-of-band compensation tones.
    for a in sorted(set((l//4,l//3,l//2,max(1,l//2-1),max(1,2*l//3)))):
        if a<1:continue
        b=l+1-a;idx=np.arange(a)[:,None]-np.arange(b)[None,:]+b-1
        known=max(known,np.linalg.norm(w[idx],2))
    return float(known)


def prepare(rows,b,cap):
    r,n=rows.shape;assert cap>=n*b
    w=np.zeros((b,n),complex);w[:r]=rows
    g=grid(n,b,'coarse_output');raw=pack(w,g)
    l=2**int(np.ceil(np.log2(max(128,8*cap))))
    # Permit guard on both sides of the explicitly assigned rectangular image.
    indices=np.arange(-((cap-len(raw))//2),cap-(cap-len(raw))//2)%l
    target=np.arange(len(raw));return g,raw,l,indices,target


def reserve(raw,l,allowed,lam,iters):
    # Alternating projections yield a constructive upper estimate on the crest
    # of a transfer preserving every raw W coefficient before nonlinear warp.
    spec=np.zeros(l,complex);spec[:len(raw)]=raw
    rest=np.setdiff1d(allowed,np.arange(len(raw)))
    for _ in range(iters):
        t=timefield(spec,l);t*=np.minimum(1.,lam/np.maximum(abs(t),1.e-15))
        new=spectrum(t);spec[rest]=new[rest]
    return spec


def compile(rows,b,cap,lam,its,method,return_fields=False):
    g,w,l,ids,take=prepare(rows,b,cap)
    start=np.zeros(l,complex)
    if method=='raw':start[take]=w/lam
    if method=='prewarp':
        r=reserve(w,l,ids,lam,20);start=spectrum(arcsine(timefield(r,l)/lam))
    if method=='finite':
        r=reserve(w,l,ids,lam,20);start=spectrum(arcsine(timefield(r,l)/lam))
    p=np.zeros(l,complex);p[ids]=start[ids];pn=timefield(p,l)
    out=spectrum(sine(pn));err=out[take]-w/lam;score=np.vdot(err,err).real
    if method=='finite':
        for _ in range(its):
            e=np.zeros(l,complex);e[take]=err;u=timefield(e,l)
            m=abs(pn);f=np.sinc(m/pi);gp=np.full_like(m,-1/3)
            np.divide(m*np.cos(m)-np.sin(m),m**3,out=gp,where=m>1.e-6)
            grad=spectrum(f*u+gp*pn*np.real(pn.conj()*u));grad=grad[ids]
            for step in (1.6,.8,.4,.16):
                pp=p.copy();pp[ids]-=step*grad;z=timefield(pp,l);v=spectrum(sine(z));e2=v[take]-w/lam
                new=np.vdot(e2,e2).real
                if new<score*(1-1.e-12):p,pn,out,err,score=pp,z,v,e2,new;break
            else:break
            if score<1.e-14:break
    # Independently check time quadrature refinement; extra zero padding must
    # preserve signed negative guard modes at their actual Fourier addresses.
    huge=np.zeros(2*l,complex);logical=np.where(ids>l//2,ids-l,ids);huge[logical%(2*l)]=p[ids]
    yh=spectrum(sine(timefield(huge,2*l)))
    result=(yh[take][g['idx']]*lam)[:len(rows)],dict(raw_norm=float(np.linalg.norm(w)),moment_bound=tbound(w),
        no_reservation_crest=float(np.max(abs(timefield(w,l)))),program_norm=float(np.linalg.norm(p)),
        error=float(np.sqrt(score)*lam/np.linalg.norm(w)),refine_delta=float(np.linalg.norm(yh[take]-out[take])),
        rms_desired_transmission=float(np.linalg.norm(w)/lam),max_control_rotation=float(max(abs(pn))),
        internal_transfer_rms=float(np.sqrt(np.mean(abs(sine(pn))**2))),raw_spectral_fraction=float(np.linalg.norm(yh[take])**2/np.linalg.norm(yh)**2))
    if return_fields:
        return *result,p,pn,sine(pn)
    return result


def layer(w,b,cap,kappa,its,method,loss):
    m,n=w.shape;answer=[];stats=[]
    for j in range(0,m,b):
        rows=w[j:j+b];lam=kappa*sqrt(len(rows))
        h,s=compile(rows,b,cap,lam,its,method);answer.append(h);stats.append((lam,s))
    h=np.vstack(answer);eta=10**(-(1+loss)/10)
    # Input split chosen in proportion to lambda_i² (depends only on the row
    # cardinals and a common kappa). Exact Frobenius Parseval load is M/eta.
    gain=kappa*kappa*m/eta
    min_gain=sum(s['moment_bound']**2 for _,s in stats)/eta
    p=sum(s['program_norm'] for _,s in stats)/(pi/2)
    e=1000*p/.25/(n*m);a=(1-1/gain)*BRIGHTNESS*PHOTON_FJ/.121/n
    return h,dict(rows=m,cols=n,groups=len(stats),per_group_rows=b,cap=cap,method=method,iterations=its,kappa=kappa,
        actual_native_gain_db=float(10*np.log10(gain)),absolute_parseval_min_db=float(10*np.log10(m/eta)),
        stronger_moment_min_db=float(10*np.log10(min_gain)),max_bound_over_allocated_lambda=max(s['moment_bound']/l for l,s in stats),
        actual_single_relative=relative(h,w),first_fresh_pump_fj_mac_at_epi_1pj=float(e),amp_fj_mac=float(a),
        max_spectral_quadrature_refinement=max(s['refine_delta'] for _,s in stats),physical_pump_span_thz=(cap-1)*.025,
        required_full_signal_idler_BW_for_raw_firstmix_thz=(cap+n-2)*.025,min_captured_power_fraction=min(s['raw_spectral_fraction'] for _,s in stats),
        max_no_reserved_crest_over_rms=max(s['no_reservation_crest']/s['raw_norm'] for _,s in stats),
        input_grid='native',output_grid='coarse bins rN mapped to native with spectral translator')


def screen(n,m,b,cap,kappa,its,method,kind,loss=.3):
    w,v=targets(n,m,kind);h,a=layer(w,b,cap,kappa,its,method,loss);z,d=layer(v,b,cap,kappa,its,method,loss)
    x=adversaries(w,73)
    return dict(kind=kind,first=a,second=d,independent_basis=relative(z@h,v@w),independent_complex_X=relative(x[:17]@h.T@z.T,x[:17]@w.T@v.T),
       phase_cancel_absolute=nullres(z@h,v@w),max_of_two_exact_target_moment_gain_db=max(a['stronger_moment_min_db'],d['stronger_moment_min_db']))


def round14():
    rows=[screen(n,m,b,cap,kappa,its,method,kind) for n,m,b,cap in ((8,13,2,64),(24,24,3,128),(32,16,3,128),(64,64,3,256),(96,96,1,128))
          for kind in ('dense','complex_dense','nearly_constant') for method,kappa,its in (('raw',1.35,0),('prewarp',1.35,0),('finite',1.15,40),('finite',1.35,40),('finite',1.65,40))]
    record(14,parent=12,name='Full temporal-waveform Bragg scattering with finite-comb inverse nonlinearity and reserved pump frequencies',
       hypothesis='A flat travelling-wave guide admits exact time-local conversion y(t)=e^{i arg p}sin(|p|)x(t), automatically including repeated conversion to unlimited spectator frequencies. Prewarp p from the desired transfer, and use additional admissible pump teeth to flatten it while preserving the required BN output coefficients.',
       construction='For rectangular B×N groups choose p[rN−j] to target the desired direct-convolution coefficients. Treat optical time as periodic with 40 ps at 25 GHz and broad phase matching. Normalize by λ, prewarp with arcsin from the bounded transfer, then explicitly enforce finite pump support. An optional complex-gradient refinement adjusts physical pump Fourier coefficients; it uses W only, independent X and an independently programmed second W validate the composed field. Spectral reindexing remains required for a native port and is folded into a provisional 1 dB route.',
       bound='A passive time multiplier satisfies |H(t)|≤1. Parseval forces λ_i²≥Σ_rows||Wrow||²; optimal branch sharing yields G≥||W||F²/η, exactly M/η for unit-norm rows. Additionally every contiguous Toeplitz compression built entirely from the BN prescribed Fourier coefficients has operator norm ≤λ_i, even if arbitrarily many reserve tones are available. Take a sampled family of rectangular compressions for a rigorous lower bound on exact gain. An approximate fit can trade error against this exact-target bound. Bounds are for this flat time-local construction and single shared end amplifier.',
       falsifier='Use all temporal nonlinear products and independently double numerical sampling, sweep address cap and shapes, and report actual revised physical transfer, all native gain, total pump norm and cancellation. Test coherent nearly constant full-rank W in addition to unrelated complex weights. Arbitrarily strong short pulses only saturate the sine map. An interpolated temporal inverse with infinite guard tones is insufficient.',
       constraints='Dispersionless co-propagation, flat gain and stationary undepleted reference are idealizations; opposite Kerr/SPM, depletion and loss along the modal evolution, compiler/weight loading and mapper cost are excluded. 25% wall-to-delivered pump, 12.1% amp added light, guide loss 0.3 dB and 1 dB other signal routing are assumed. Pump presented normalized to hypothetical Eπ/2=1 pJ, multiply by the archived material extrapolation 8.19 for its pump-only cost before also changing guide loss. Restorable raw target at 20 dB and at archived pump span may fail separately. 17-column pump reuse can use previous stationary-reference ledger, but no residual gain credit is implicit in this test.',tested=rows)
if __name__=='__main__':round14()
