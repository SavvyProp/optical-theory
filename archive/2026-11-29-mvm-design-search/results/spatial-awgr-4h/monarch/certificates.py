"""Enumerate every selected native coefficient and every reachable raw exterior order.

CW checks separate exact matrix programmability from finite-window hardware scores.
The target is supplied independently of the compiled spectra in every test.
"""
import json,math
import numpy as np
from tile_packet import Tile,HERE,make_w
from slipping_ring import SlippingRing


def audit(c,typ,name,seed,kind):
    m,k,s=c['m'],c['k'],c['stride'];W=make_w(np.random.default_rng(seed),m*k,kind);o=typ(c,W,701)
    fs=o.fs;f=o.freqs.ravel();bin_axis=np.rint(o.axis).astype(int);P=np.fft.fft(np.asarray(o.pumps),axis=-1)/fs
    amp=abs(P).max();support=abs(P)>1e-9*amp
    lo,hi=bin_axis[np.any(support,axis=(0,1))].min(),bin_axis[np.any(support,axis=(0,1))].max()
    rr=np.arange(lo-f.max(),hi-f.min()+1);U=rr[:,None]+f[None,:];good=(U>=lo)&(U<=hi)
    phys=o.awgr.transfer(f)[:,o.wire[np.arange(m*k)//k],np.arange(m*k)];out=np.zeros((m,len(rr),m*k),complex)
    reference=o.native_phase.ravel().conj();scale=o.txlevel*o.rxlevel*o.port**2*np.sqrt(o.gain)*o.guidepass**(o.slot-1)
    peak=0;carrier_count=[];generated=0;useful=0;distinct=set()
    for q in range(m):
        for t in range(o.slot):
            if isinstance(o,SlippingRing):
                g=(q-t)%m;tim=o.slips[t,q]/fs;phloss=1.
            else:
                g=(q-t//o.d)%m;tim=(t%o.d)/o.c['den'];phloss=10**(-o.c['phase_loss_db']*t/20) if o.d>1 else 1.
            h=P[t,q,U%fs]*good
            out[q]+=scale*phloss*h*(reference*phys[g].conj()*np.exp(2j*np.pi*f*tim))[None,:]
            idx=bin_axis[support[t,q]];distinct.update((idx+o.offsets[q]).tolist());carrier_count.append(len(idx));peak=max(peak,len(idx))
            f_active=f[abs(phys[g])>1e-8];generated+=len(f_active)*len(idx)
            useful+=np.sum((idx[:,None]-f_active[None,:]>=0)&(idx[:,None]-f_active[None,:]<k))
    native=(rr>=0)&(rr<k);pred=out[:,native]*o.fband[:k][None,:,None]*o.post[:k][None,:,None]
    goal=W.reshape(m,k,m*k)*o.native_phase[:,:,None]
    err=max(abs(pred-goal).ravel());rel=np.linalg.norm(pred-goal)/np.linalg.norm(goal)
    outside=np.linalg.norm(out[:,~native])/np.linalg.norm(out[:,native]);mx=abs(out[:,~native]).max() if (~native).any() else 0.
    return dict(name=name,seed=seed,kind=kind,N=m*k,m=m,k=k,stride=s,phase_visits=o.d,site_visits=o.slot,
        physical_router_radices=getattr(o.awgr,'modules',[m]),native_basis_rms=rel,native_max_abs_error=err,raw_exterior_to_native_Frobenius=outside,
        max_raw_exterior=mx,raw_idler_range=[int(rr[0]),int(rr[-1])],max_pump_teeth=peak,union_teeth=len(distinct),
        all_programmed_complex_controls=int(support.sum()),input_pump_product_paths=generated,paths_at_native_output=int(useful),
        independent_MVM_real_MACs=(m*k)**2,guide_transits=m*o.slot,MACs_per_guide_transit=(m*k)**2/(m*o.slot))


def main():
    out=[]
    cases=[(8,8,13,0,8,'tile'),(8,8,13,130,8,'seam'),(4,16,17,80,16,'seam'),(4,16,0,16,16,'common'),(2,32,0,32,32,'common'),(8,16,9,0,16,'tile'),(10,10,13,0,10,'tile'),(12,12,13,0,12,'tile')]
    for m,k,s,guard,den,t in cases:
        fs=math.ceil(max(180,2*(m-1)*s+4*k+24)/(m*den))*m*den
        z=dict(m=m,k=k,stride=s,guard=guard,den=den,native_common=t=='common',seam=t in ('seam','common'),samples=fs,
               router_calibration=True,wrapper='duplicate',awgr_xt_db=-13.,awgr_db=1.8,order=4,after_order=4,bwp=2.,phase_loss_db=.05,pitch=25.)
        for kind in ['dense','permutation','rank-half','householder']:
            r=audit(z,Tile if t=='tile' else SlippingRing,t,9261741,kind);out.append(r)
    (HERE/'weak-full-basis.json').write_text(json.dumps(out,indent=1,allow_nan=False))
if __name__=='__main__':main()
