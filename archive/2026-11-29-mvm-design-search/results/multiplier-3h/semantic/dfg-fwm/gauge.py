"""Reduce temporal peaks using independently reversible row/column phase codes."""
from math import pi,ceil,sqrt
import numpy as np
from bs_modes import BRIGHTNESS,PHOTON_FJ,relative,record
from bs_maps import grid,nullres
from parametric import pack,adversaries
from flat_envelope import compile,timefield,spectrum
from composite import targets


def gauge_matrix(w,alpha,beta):return w*np.exp(1j*(alpha[:,None]+beta[None,:]))


def objective(w,b,alpha,beta,power=8):
    m,n=w.shape;g=grid(n,b,'coarse_output')
    D=2**int(np.ceil(np.log2(5*n*b)))
    drow=np.zeros(m);dcol=np.zeros(n);total=0.;crest=0
    for j in range(0,m,b):
        rows=w[j:j+b];nr=len(rows)
        wm=np.zeros((b,n),complex);wm[:nr]=gauge_matrix(rows,alpha[j:j+nr],beta)/np.sqrt(nr)
        p=pack(wm,g);z=timefield(p,D);t=abs(z)**2;crest=max(crest,np.sqrt(t.max()))
        val=t**(power-1);total+=float(np.mean(val*t))
        adj=spectrum(val*z)[:len(p)][g['idx']]
        derivative=-2*power*np.imag(np.conj(adj)*wm)
        drow[j:j+nr]=derivative[:nr].sum(axis=1);dcol+=derivative.sum(axis=0)
    return float(np.log(total)/power),np.r_[drow,dcol]/(power*total),float(crest)


def phases(w,b,method,seed=72):
    m,n=w.shape;rg=np.random.default_rng(seed);dec=np.arange(n);o=np.arange(m)
    if method=='none':return np.zeros(m),np.zeros(n)
    if method=='formal':
        return pi*(o%b)**2/b,pi*dec**2/n
    base=(np.zeros(m),np.zeros(n))
    pairs=[base,(pi*(o%b)**2/b,pi*dec**2/n)]
    pairs.extend((rg.uniform(-pi,pi,m),rg.uniform(-pi,pi,n)) for _ in range(12))
    scored=sorted([(objective(w,b,a,z)[0],k) for k,(a,z) in enumerate(pairs)])
    al,be=pairs[scored[0][1]]
    if method=='library':return al,be
    x=np.r_[al,be];first=np.zeros_like(x);second=np.zeros_like(x);top=np.inf;best=x.copy()
    for it in range(80):
        pow=4 if it<25 else 8
        val,grad,crest=objective(w,b,x[:m],x[m:],pow)
        if crest<top:top=crest;best=x.copy()
        first=.9*first+.1*grad;second=.99*second+.01*grad**2
        x-=.08*(first/(1-.9**(it+1)))/(np.sqrt(second/(1-.99**(it+1)))+1e-9)
    return best[:m],best[m:]


def layer(w,b,cap,kappa,its,method,extra=.0,fields=False):
    m,n=w.shape;alpha,beta=phases(w,b,method)
    wc=gauge_matrix(w,alpha,beta);HH=[];stats=[];stored=[]
    for j in range(0,m,b):
        rows=wc[j:j+b];lam=kappa*sqrt(len(rows))
        if fields:
            h,d,p,pn,H=compile(rows,b,cap,lam,its,'finite',True);stored.append((len(rows)/m,d['program_norm'],pn,H))
        else:h,d=compile(rows,b,cap,lam,its,'finite')
        HH.append(h);stats.append(d)
    h=gauge_matrix(np.vstack(HH),-alpha,-beta)
    loss=1.3+extra;eta=10**(-loss/10);gain=m*kappa**2/eta
    r=dict(n=n,m=m,b=b,cap=cap,kappa=kappa,code=method,loss_db=loss,
        max_uncorrected_power_crest=max(z['max_control_rotation']**2 for z in stats),
        gain_db=float(10*np.log10(gain)),toeplitz_min_gain_db=float(10*np.log10(sum(z['moment_bound']**2 for z in stats)/eta)),
        worst_intended_envelope_crest_rms=max(z['no_reservation_crest']/z['raw_norm'] for z in stats),
        spectral_control_pi2_units=sum(z['program_norm'] for z in stats)/(pi/2),relative_basis=relative(h,w),
        extra_phase_channels=0 if method=='none' else m+n,
        dynamic_phase_changes_per_fresh_W=m+n if method in ('optimized','library') else 0,
        groups=len(stats))
    return (h,r,stored,beta) if fields else (h,r)


def test(n,m,b,cap,kappa,kind,method):
    w,v=targets(n,m,kind);h,a=layer(w,b,cap,kappa,30,method,.6 if method!='none' else 0.)
    z,d=layer(v,b,cap,kappa,30,method,.6 if method!='none' else 0.)
    x=adversaries(w,98)
    return dict(first=a,second=d,kind=kind,two_stage=relative(z@h,v@w),
        independent_X=relative(x[:17]@h.T@z.T,x[:17]@w.T@v.T),zero_row=nullres(z@h,v@w),
        gain_limit=max(a['gain_db'],d['gain_db']),stronger_min_gain=max(a['toeplitz_min_gain_db'],d['toeplitz_min_gain_db']))


def r15():
    rows=[test(n,m,b,cap,kappa,kind,method) for n,m,b,cap in ((16,24,2,64),(32,32,3,128),(64,64,3,256))
          for kind in ('dense','complex_dense','nearly_constant','nearly_rank_one') for kappa in (1.30,1.55)
          for method in ('none','formal','library','optimized')]
    record(15,parent=14,name='Bounded-crest flat FWM via compensated native input/output phase codes and finite spectral reserve',
      hypothesis='Reduce the required all-mode gain at a fixed pump-tooth budget by phase-coding rows and columns before finite supported sin prewarping. Program the inverse native data phases on input/output so the optical public matrix remains W exactly.',
      construction='The supplied program for each block is Wprime=D_out W D_in. Native phase filters apply the inverse of D_in before BS-FWM and inverse D_out after native reindexing. Matrix-independent quadratic chirps, selection from a 14-code library and a continuous N+M-phase optimization across all row blocks are compared. One shared column code applies across the entire data fanout. The objective reduces the temporal p-norm over oversampled full combs, then finite-support gradient compensation enforces the actual physical sine response.',
      falsifier='Static chirp is reversible for any signed/complex fields but an adversarial W can cancel it entirely. Compare the same unrelated matrices and coherent full-rank near-constant W with/without dynamic coding. Report Toeplitz lower bounds on exact gain, measured field error and cancellation under 256 or fewer pump lines. Missing phase control, bias, noise and thermal load can reverse any nominal improvement.',
      conditions='The two extra phase filters each cost assumed 0.3 dB. Static codes need no fresh electronic phase writes. Library and optimized W-dependent codes require upstream compile before W use and N+M phase settings or optical switches, retained over 17 independent columns when W held. No runtime fit to X. Relative reference-pump light and guide data inflation paid in separate stationary-reference and distributed-gain ledgers.',tested=rows)
if __name__=='__main__':r15()
