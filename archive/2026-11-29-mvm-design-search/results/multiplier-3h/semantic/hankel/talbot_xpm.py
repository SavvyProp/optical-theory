"""Frequency-comb XPM phase masks in a finite temporal-bin Talbot lattice."""
import json
from datetime import datetime,timezone
from functools import lru_cache
import numpy as np
from scipy.optimize import minimize
from coherent_bands import OUT,dense,relative
from balanced_bs import coupling
from subvisits import HNU_DATA

@lru_cache(None)
def optics(m):
    j=np.arange(m); F=np.exp(2j*np.pi*np.outer(j,j)/m)/np.sqrt(m)
    d=np.exp(-1j*np.pi*j*j/m)
    C=F@np.diag(d)@F.conj().T
    np.testing.assert_allclose(abs(C),np.ones((m,m))/np.sqrt(m),atol=1e-12)
    return F,C

def unitary_target(w):
    n=len(w);U,sv,Vh=np.linalg.svd(w);s=max(1.,1.02*sv[0]);sig=sv/s;comp=np.sqrt(1-sig**2)
    W=w/s
    block=np.block([[W,-(U*comp)@U.T],[(Vh.T*comp)@Vh,W.T]])
    F,_=optics(2*n)
    return F@block@F.conj().T,s

def obj(x,T,L):
    m=len(T);ph=x.reshape(L,m);Q=np.exp(1j*ph);F,C=optics(m)
    pre=[np.eye(m,dtype=complex)];ops=[]
    for row in Q:
        op=C*row[None,:];ops.append(op);pre.append(op@pre[-1])
    e=pre[-1]-T;adj=2*e/m;grad=np.zeros_like(ph)
    for j in reversed(range(L)):
        grad[j]=np.real(1j*Q[j]*np.diag(pre[j]@adj.conj().T@C))
        adj=ops[j].conj().T@adj
    return np.sum(abs(e)**2)/m,grad.ravel()

def compile_w(w,L,seed):
    m=2*len(w);T,s=unitary_target(w);rng=np.random.default_rng(seed)
    x=rng.uniform(-np.pi,np.pi,(L,m))
    res=minimize(obj,x.ravel(),args=(T,L),jac=True,method='L-BFGS-B',options={'maxiter':950,'ftol':1e-15,'gtol':1e-9})
    ph=res.x.reshape(L,m)
    turns=[];po=[]
    for row in ph:
        # Per-layer carrier phrase can be trimmed once at the output. Pick the
        # smallest mean nonnegative intensity representation on the circle.
        candidates=[(float(np.mean((row-z)%(2*np.pi))),z,(row-z)%(2*np.pi)) for z in row]
        _,z,p=min(candidates,key=lambda v:v[0]);turns.append(z);po.append(p)
    return np.array(po),float(np.sum(turns)),s

def sim_native(ph,global_phase,s,x,*,signal_rep,pump_rep,aperture=.15,gamma_ratio=0.,guard_after_each=False,pump_builder=None):
    n=len(x.T);m=2*n;nt=2**int(np.ceil(np.log2(32*m*max(pump_rep,signal_rep))))
    k=np.rint(np.fft.fftfreq(nt)*nt).astype(int);t=np.arange(nt)/nt;slot=np.floor((t*m+.5)%m).astype(int)
    data_band=(k>=-m*signal_rep//2)&(k<m*signal_rep//2)
    p_band=(k>=-m*pump_rep//2)&(k<m*pump_rep//2)
    gauss=np.exp(-.5*(2*np.pi*k*aperture/m)**2)*data_band
    # Fixed lossless encoder assumption: frequency input j produces a known
    # normalized vector on all spectral replica addresses k ≡ j mod M. Its
    # inverse collects those same vector modes. Verify isometry exactly.
    norm=np.bincount(k%m,gauss**2,minlength=m)
    gauss=gauss/np.sqrt(norm[k%m])
    X=np.pad(x.astype(complex),((0,0),(0,n)))
    E=X[:,k%m]*gauss
    assert abs(np.linalg.norm(E)-np.linalg.norm(X))<1e-8
    F,C=optics(m);ideal=np.eye(m,dtype=complex)
    tal=np.exp(-1j*np.pi*(k%m)**2/m);pump=0.;leak=0.
    kappa=2*coupling(25.,1.)[0]
    for angles in ph:
        target=np.sqrt(angles[slot]/kappa)
        pp=np.fft.fft(target)/nt; pp*=p_band
        if pump_builder is not None:
            pp=pump_builder(angles,k,gauss,p_band,kappa)
        ptime=np.fft.ifft(pp)*nt;phase=kappa*abs(ptime)**2
        wave=np.fft.ifft(E,axis=1)*nt
        # Signal's instantaneous power expressed as equivalent pJ at period T.
        sp=60000*HNU_DATA*.001*abs(wave)**2
        wave*=np.exp(1j*(phase+gamma_ratio*kappa*sp))
        E=np.fft.fft(wave,axis=1)/nt*tal
        leak=max(leak,float(np.sum(abs(E[:,~data_band])**2)/np.sum(abs(E)**2)))
        if guard_after_each:E[:,~data_band]=0
        ideal=C@(np.exp(1j*angles)[:,None]*ideal)
        pump+=np.sum(abs(pp)**2)
    Y=np.stack([np.sum(E[:,k%m==j]*gauss[k%m==j],axis=1) for j in range(m)],axis=1)
    return Y[:,:n]*s*np.exp(1j*global_phase),dict(pump_fj_mac=pump*1000/(.25*n*n),
      max_data_out_of_nominal_spectral_band=leak,ideal_analytic_matrix=(F.conj().T@ideal@F)[:n,:n]*s*np.exp(1j*global_phase),temporal_resolution=nt)

def main():
    rows=[]
    for n in (4,8,12,16,24):
        mats=dense(n,261126);rg=np.random.default_rng(n+1687)
        x=rg.uniform(-np.sqrt(3),np.sqrt(3),(6,n))*np.exp(1j*rg.uniform(-np.pi,np.pi,(6,n)))
        target=x@mats[0].T@mats[1].T
        for L in (2*n+1,4*n):
            pg=[compile_w(w,L,17225+n*41+j) for j,w in enumerate(mats)]
            for ratio_s,ratio_p,width,gamma,filt in ((1,1,.15,0.,True),(2,2,.15,0.,True),(3,4,.15,0.,True),(4,8,.15,0.,True),
                          (4,8,.10,0.,True),(4,8,.15,.02,True),(4,8,.15,.5,True)):
                y=x.copy();part=[];ideal=x
                for ph,g,s in pg:
                    y,v=sim_native(ph,g,s,y,signal_rep=ratio_s,pump_rep=ratio_p,aperture=width,gamma_ratio=gamma,guard_after_each=filt)
                    ideal=ideal@v.pop('ideal_analytic_matrix').T;part.append(v)
                rows.append(dict(width=n,internal_timebins=2*n,depth=L,pump_spectral_replicas=ratio_p,signal_spectral_replicas=ratio_s,
                      occupied_pump_slots=2*n*ratio_p,needed_pump_span_thz=(2*n*ratio_p-1)*.025,signal_slots=2*n*ratio_s,
                      temporal_packet_sigma_in_slot_units=width,self_to_cross_ratio=gamma,true_pair=relative(y,target),ideal_sampled_pair=relative(ideal,target),
                      pump_only_fj_mac=np.mean([q['pump_fj_mac'] for q in part]),stages=part))
        print(n,flush=True)
    d=dict(sequence=38,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='015/025',
      name="Nondepleting two-beam Kerr XPM phase masks between fixed Talbot dispersions",
      construction="A pump comb writes the temporal intensity phase exp(i κ|p(t)|²) onto a signal comb in one two-beam Kerr waveguide. The pump's data-induced phase does not change its useful intensity in a lossless local Kerr step. Encode N native complex fields isometrically into 2N time bins using fixed coherently weighted spectral replicas; the extra N coordinates are vacuum. A quadratic spectral phase exp(−iπk²/M), M=2N even, gives a cyclic Talbot convolution with constant-magnitude mixing elements, equivalent to a DFT up to diagonal chirps. Repeated trained per-time-bin phases and this fixed disperser synthesize a unitary dilation of arbitrary W. The reciprocal spectral-replica decoder collects the first N original frequencies. Fixed per-layer global phase offsets minimize mean nonnegative pump power and are trimmed once at output.",
      hypothesis="A circulant phase mask implemented by degenerate FWM/XPM can use the same native signal color throughout and can reuse any pump pulse whose intensity envelope returns intact, independently of pump optical phase. Conditional arbitrary-unitary constructions with DFTs+phase masks are established (López-Pastor et al., https://arxiv.org/abs/1912.04721); our smaller learned depths and optical finite comb implementation require their own tests.",
      falsifier="Use a true oversampled continuous-time propagation and finite physical pump/data Fourier supports. Build normalized native-to-replica isometry, apply finite-band pump plateau approximations over finite-width temporal bins, exact Talbot dispersive phases, per-visit finite-aperture filtering, and optional signal SPM. Compare against the ideal discretely sampled phase-mask model across two independently programmed matrices and complex probes.",
      assumptions="Fresh independently shaped pump pulse per learned layer at κ=2 times the hypothetical telecom Bragg anchor, 25% wall; reported pump-only. Returning the same intensity profile across repeated W columns requires controlling pump dispersion/filter-induced phase-to-amplitude conversion and measuring overlap, deferred. Optical encoders and decoders require fixed frequency-copy converters/M×replica spectrum, matched inverse routing and insertion loss; fixed Talbot dispersion over occupied guard harmonics per visit, signal amplification, finite source precision, actual Kerr coefficients and control energy are not verified. Finite signal SPM is physically present; zero-SPM case is explicitly an idealized isolating control. Source teeth/spans may exceed budget at large replication.",rows=rows)
    (OUT/'proposal-038.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
