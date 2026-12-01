"""Inverse-design the finite pump comb against the occupied temporal-bin modes."""
import json
from datetime import datetime,timezone
import numpy as np
from scipy.optimize import minimize
from talbot_xpm import OUT,dense,relative,compile_w,sim_native

def weights(k,gauss,m):
    nt=len(k)
    # Each temporal logical coordinate is a translated encoded packet; sum
    # modal intensities rather than assigning equal fidelity to empty windows.
    waves=np.fft.ifft(gauss[None,:]*np.exp(-2j*np.pi*np.arange(m)[:,None]*k/m),axis=1)*nt/np.sqrt(m)
    return abs(waves)**2/m

def bridge(angle,k,gauss,pband,kappa,*,use_wrap=False,reg=.0002,maxiter=120):
    m=len(angle);nt=len(k);freqslots=np.flatnonzero(pband)
    # Use an odd count to preserve a real finite-band continuous-time field.
    half=(len(freqslots)-1)//2;freq=np.r_[np.arange(half+1),np.arange(-half,0)]
    C=len(freq)
    wt=weights(k,gauss,m);allw=np.sum(wt,axis=0);v=np.exp(-1j*angle)@wt
    def parameters(x):
        pp=np.zeros(nt,complex);pp[freq%nt]=np.fft.fft(x)/C
        return pp,np.fft.ifft(pp).real*nt
    def fun(x):
        pp,p=parameters(x);phasor=v*np.exp(1j*kappa*p*p)
        cost=np.mean(2*(allw-phasor.real)+reg*p*p)
        dt=4*kappa*p*phasor.imag+2*reg*p
        coeff=(np.fft.fft(dt)/nt)[freq%nt]
        return cost,np.fft.ifft(coeff).real
    branch=angle.copy()
    if use_wrap:
        # Fixed number of extra 2pi windings. Exact cyclic dynamic program
        # minimizes slew + light usage before refining the physical pump.
        v0=angle[:,None]+2*np.pi*np.arange(3)[None,:];a=np.sqrt(v0/kappa)
        opt=None
        for first in range(3):
            cost=np.full(3,np.inf);cost[first]=.04*v0[0,first];path=[]
            for j in range(1,m):
                jump=cost[:,None]+(a[j-1,:,None]-a[j,None,:])**2+.04*v0[j,None,:]
                pred=np.argmin(jump,axis=0);path.append(pred);cost=jump[pred,np.arange(3)]
            cost+=(a[-1]-a[0,first])**2;end=int(np.argmin(cost));win=float(min(cost));choice=[end]
            for pred in reversed(path):choice.append(int(pred[choice[-1]]))
            if opt is None or win<opt[0]:opt=(win,v0[np.arange(m),choice[::-1]])
        branch=opt[1]
    slots=np.floor((np.arange(nt)*m/nt+.5)%m).astype(int)
    desired=np.sqrt(branch[slots]/kappa)
    start_spec=(np.fft.fft(desired)/nt)[freq%nt]
    start=(np.fft.ifft(start_spec)*C).real
    res=minimize(fun,start,jac=True,method='L-BFGS-B',options={'maxiter':maxiter,'ftol':1e-12,'gtol':1e-8})
    return parameters(res.x)[0]

def main():
    rows=[]
    for n in (4,8,12,16):
        mats=dense(n,261126);rg=np.random.default_rng(n+1687)
        x=rg.uniform(-np.sqrt(3),np.sqrt(3),(6,n))*np.exp(1j*rg.uniform(-np.pi,np.pi,(6,n)))
        tar=x@mats[0].T@mats[1].T;L=2*n+1
        progs=[compile_w(w,L,17225+n*41+j) for j,w in enumerate(mats)]
        for q in (2,4,8):
            for wr in (False,True):
                y=x.copy();led=[]
                for ph,g,s in progs:
                    fn=lambda ag,ix,ga,pb,kc:bridge(ag,ix,ga,pb,kc,use_wrap=wr)
                    y,r=sim_native(ph,g,s,y,signal_rep=4,pump_rep=q,aperture=.15,guard_after_each=True,pump_builder=fn)
                    r.pop('ideal_analytic_matrix');led.append(r)
                rows.append(dict(width=n,depth=L,mode_aware_fit=True,energy_slew_wrap=wr,physical_pump_teeth=2*n*q-1,
                           physical_pump_span_thz=(2*n*q-2)*.025,physical_signal_teeth=2*n*4,
                           pair_error=relative(y,tar),pump_only_fj_mac=np.mean([r['pump_fj_mac'] for r in led]),stages=led))
        print(n,flush=True)
    d=dict(sequence=39,timestamp_utc=datetime.now(timezone.utc).isoformat(),parent='038',
      name="Recompile each XPM pump against finite temporal modes and choose smooth phase windings",
      construction="For each programmed phase mask, minimize the actual modal phase residual sum_j ∫|g_j(t)|² |exp(iκp(t)²)−exp(iφ_j)|² dt over a real band-limited pump amplitude. The real parameter samples have an exact finite-FFT interpolation and analytic Fourier-adjoint gradient. A cyclic integer dynamic program optionally adds 2π windings to smooth the square-root drive amplitude at fixed slots before optical reoptimization. The controls use the supplied W and fixed optical acceptance only.",
      hypothesis="Many of the errors in 038 arise from naively truncating a rectangular target drive, creating avoidable phase ripples precisely where the signal is nonzero. Unoccupied gaps and phase-equivalent windings can improve performance under the same tooth count.",
      falsifier="Replay two distinct dense W and independent complex probes through the full continuous-time Talbot propagation and physical pump comb. Compare error, pump energy and source span against 038's finite-window rectangular design. Signal finite filtering is always active.",
      assumptions="Pump-only conditional .468 Kerr reference scenario as in 038. Independently optimized native encoder has four internal data replicas, 2N logical time bins, estimated fixed lossless encoding; finite strong data SPM, feedback of imprinted pump phase into filtered intensity, native power/gain, passive phase deviations and timing still require evaluation. Optimizing the finite drive does not validate a zero-self-Kerr material or full cost.",rows=rows)
    (OUT/'proposal-039.json').write_text(json.dumps(d,indent=2)+'\n')
if __name__=='__main__':main()
