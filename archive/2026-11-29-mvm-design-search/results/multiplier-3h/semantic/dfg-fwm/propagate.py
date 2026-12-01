"""Phase-resolved Bragg scattering with coupled spectator signal and idler bins."""
from math import ceil
import numpy as np
from bs_maps import grid, nullres
from bs_blocks import matrices
from bs_modes import BRIGHTNESS, PHOTON_FJ, relative, record


def geom(n,b,layout,guard,detune,profile="nearest"):
    g=grid(n,b,layout); sig=g['s'];out=g['o']; lo=(out[:,None]-sig).min()
    if guard is None:
        s=sig
        i=g['all_i']
    else:
        # Guard counts on both edges at the same native integer pitch, and
        # every internal unused signal bin is enabled (including dilution gaps).
        s=np.arange(sig.min()-guard,sig.max()+guard+1)
        i=np.arange(g['all_i'][0]-guard,g['all_i'][-1]+guard+1)
    isel=np.searchsorted(i,out); ssel=np.searchsorted(s,sig)
    addr=i[:,None]-s-lo; valid=(addr>=0)&(addr<b*n)
    def delta(freq,center):
        if profile=="nearest":
            nearest=np.argmin(abs(freq[:,None]-center),axis=1)
            return (freq-center[nearest])*detune
        if profile=="linear":
            return (freq-np.mean(center))*detune
        if profile=="quadratic":
            return (freq-np.mean(center))**2*detune
        raise ValueError(profile)
    ds=delta(s,sig);di=delta(i,out)
    # General mismatches δi−δs. Both are in integrated radians (ΔkL).
    on=di[isel,None]-ds[None,ssel]
    born=np.sinc(on/(2*np.pi))*np.exp(-.5j*(di[isel,None]+ds[None,ssel]))
    return dict(n=n,b=b,s=s,i=i,ssel=ssel,isel=isel,addr=np.clip(addr,0,n*b-1),valid=valid,
                idx=g['idx'],ds=ds,di=di,born=born)


def mask(matrix,g):
    p=np.empty(matrix.size,complex);p[g['idx']]=matrix
    return p


def model(p,g):
    k=p[g['addr']]*g['valid']; ns=len(g['s']); ni=len(g['i'])
    H=np.diag(np.r_[g['ds'],g['di']]).astype(complex)
    H[ns:,:ns]=k; H[:ns,ns:]=k.conj().T
    eig,v=np.linalg.eigh(H)
    src=(np.exp(-1j*eig)[:,None]*v[g['ssel']].conj().T)
    idlers=1j*(v[ns:]@src)
    sels=idlers[g['isel']]
    signals=v[:ns]@src
    raw=float(np.linalg.norm(idlers)**2)
    slost=float(np.linalg.norm(signals)**2-np.linalg.norm(signals[g['ssel']])**2)
    assert abs(raw+np.linalg.norm(signals)**2-g['n'])<1.e-8*g['n']
    return sels,raw,slost


def program(target,g,iters):
    u,s,v=np.linalg.svd(target,full_matrices=False)
    # Clamp inverse weak-transfer preconditioning where sinc detuning approaches a zero.
    born=g['born']; inv=born.conj()/np.maximum(abs(born),.25)**2
    p=mask(((u*np.arcsin(np.clip(s,0,1)))@v)*inv,g)
    h,raw,sl=model(p,g);best=np.linalg.norm(h-target);accepted=0
    for _ in range(iters):
        d=mask((target-h)*inv,g)
        for step in (1.,.5,.25,.1):
            new,rr,ss=model(p+step*d,g)
            e=np.linalg.norm(new-target)
            if e<best*(1-1.e-11):
                p+=step*d;h,raw,sl,best=new,rr,ss,e;accepted+=1
                break
        else:break
        if best<1.e-8:break
    return h,dict(pnorm=float(np.linalg.norm(p)),raw=raw,sghost=sl,updates=accepted)


def layer(w,b,layout,guard,detune,c,iters,profile='nearest'):
    m,n=w.shape;g=geom(n,b,layout,guard,detune,profile)
    sigs=np.array([np.linalg.norm(w[i:i+b],2) for i in range(0,m,b)])
    gain=float(np.sum(sigs**2)*10**(.1)/c**2)
    alpha=sigs**2/np.sum(sigs**2)
    H=np.empty_like(w,dtype=complex);pump=power=ghost=sel=0.; updates=[]
    for k,(sig,f) in enumerate(zip(sigs,alpha)):
        rows=w[k*b:(k+1)*b];t=np.zeros((b,n),complex);t[:len(rows)]=rows*c/sig
        h,r=program(t,g,iters);pump+=r['pnorm']/(np.pi/2)
        power+=r['raw'];ghost+=max(0,r['sghost']);sel+=np.linalg.norm(h[:len(rows)])**2;updates.append(r['updates'])
        H[k*b:(k+1)*b]=h[:len(rows)]*np.sqrt(gain*f*10**(-.1))
    q=1000*pump/.25/(m*n);a=(1-1/gain)*BRIGHTNESS*PHOTON_FJ/.121/n
    return H,dict(gain_db=float(10*np.log10(gain)),useful_idler_fraction=float(sel/power),
                  ghost_signal_fraction=ghost/(n*len(sigs)),n_signal_modes=len(g['s']),n_idler_modes=len(g['i']),
                  single_layer_error=relative(H,w),q_fj_mac_at_pi2_1pj=q,amplifier_fj_mac=a,
                  pump_pi2_units=pump,updates_mean=float(np.mean(updates)),branches=len(sigs),
                  pump_teeth=b*n,grid_span_thz=float(max(np.ptp(g['s']),np.ptp(g['i']))*.025))


def full(n,m,b,layout,guard,detune,c,iters,seed=26112603,profile='nearest',complex_w=False):
    w,v=matrices(n,m,seed)
    if complex_w:
        wi,vi=matrices(n,m,seed+1);w=(w+1j*wi)/np.sqrt(2);v=(v+1j*vi)/np.sqrt(2)
    h,a=layer(w,b,layout,guard,detune,c,iters,profile)
    z,d=layer(v,b,layout,guard,detune,c,iters,profile)
    rng=np.random.default_rng(seed+2);x=rng.normal(size=(17,n))+1j*rng.normal(size=(17,n))
    return dict(n=n,m=m,b=b,layout=layout,guard="input_rail_only" if guard is None else guard,
        detune=detune,profile=profile,c=c,iters=iters,complex_weights=complex_w,first=a,second=d,
        basis_pair=relative(z@h,v@w),independent_columns_pair=relative(x@h.T@z.T,x@w.T@v.T),
        worst_row_cancellation_error=max(nullres(h,w),nullres(z,v)))


def round7():
    rows=[full(n,m,b,layout,guard,detune,c,iters,profile=prof) for n,m,b in ((6,9,2),(12,8,2))
          for layout in ('coarse_input','coarse_output') for guard in (None,0,4)
          for prof,detune,c,iters in (('nearest',0.,.7,5),('nearest',8.,.7,5),('nearest',16.,.7,5),('linear',1.,.7,5))]
    rows+=[full(8,11,2,'coarse_output',4,16.,.8,6,complex_w=True)]
    record(7,parent=6,name='Phase-resolved multi-idler and spectator-signal Bragg scattering',
        hypothesis='An internal mismatch suppressing adjacent idlers can protect strong row-multiplexed transfers. Include both unwanted idler and signal frequencies and calibrate every complex pump coefficient to the actual propagator.',
        construction='Use the same dense B×N encoded pump differences in two address layouts. Propagate exp(−iH) on finite signal and idler bands, H=[[D_s,K†],[K,D_i]], K[i,j]=p[i−j]. Target bins are projected only after the complete unitary. Both frequency rails may extend beyond the nominal target. Compare ordinary linear frequency-dependent detuning to a piecewise-linear nearest-passband model with an independently phase-matched mode at every desired line.',
        falsifier='Zeros in weak-conversion sinc block the program. Spectators in the other signal rail can backconvert idlers during strong conversion. Sweep full operator error, physical cancellation for signed inputs, selected-idler energy and escaped signal. Eigensystem energy conservation asserted per program.',
        scope='Engineered nearest-passband detuning is a design target, not a demonstrated material response. For detune=16, one excluded adjacent bin requires |ΔkL|=16 rad across 25 GHz. Uniform data branch losses 1 dB and common 20 dB endpoint gain limit; no saturation, pump phase noise, or cost of cold passbands, optical reindexer, reference launch and impedance-matched loading included. Two fresh real or complex W operators independent of 17 complex X columns; each may reuse a stored W pump over 17 vectors by replenishing lost mode energy.',
        source='https://doi.org/10.1364/OPEX.13.009131 (two-pump frequency exchange and phase mismatch); extending the Hamiltonian to the finite comb grid is a model assumption.',
        tested=rows)
if __name__=='__main__':round7()
