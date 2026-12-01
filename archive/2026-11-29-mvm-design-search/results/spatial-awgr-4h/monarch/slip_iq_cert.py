"""Independently assemble weak folded phase-resolved operator, including ALL idler orders."""
import json
import numpy as np
from tile_packet import HERE,make_w
from iq_pair import decompose,iq


def audit(m,k,gap,kind,seed):
    rng=np.random.default_rng(seed);n=m*k;w=make_w(rng,2*n,kind);A,B=decompose(w);x=iq(np.eye(2*n));rgrid=np.arange(-gap-2*k+2,gap+3*k-2);lo=int(rgrid[0]);nwide=len(rgrid);zout=np.zeros((2*n,m,nwide),complex);j=np.arange(k);L=np.arange(k)
    for q in range(m):
        for p in range(m):
            # These two bands land on each other only outside the native slab.
            a0=x[:,p*k:(p+1)*k];signal={int(t):a0[:,i] for i,t in enumerate(j)}
            signal.update({int(-gap-t):a0[:,i].conj() for i,t in enumerate(j)})
            slip=L+int(p>q);h={}
            for f,W in [(j,B),(-gap-j,A)]:
                for u in np.unique((f[:,None]+j).ravel()):
                    r=u-f;ok=(r>=0)&(r<k);rhs=np.zeros(k,complex);rhs[ok]=W[q*k+r[ok],p*k+j[ok]]
                    h[int(u)]=np.exp(-2j*np.pi*slip[:,None]*f[None,:]/k)@rhs/k
            for u,h0 in h.items():
                for f,avec in signal.items():
                    r=u-f;key=r-lo
                    if not 0<=key<nwide:raise AssertionError('Missing exterior idler')
                    amp=np.sum(h0*np.exp(2j*np.pi*slip*f/k));zout[:,q,key]+=avec.conj()*amp
    wanted=iq(np.eye(2*n)@w.T).reshape(2*n,m,k);native=zout[:,:,-lo:-lo+k];error=float(np.max(abs(native-wanted)));assert error<1e-11
    spill=np.sum(abs(zout)**2,axis=(0,1));purity=float(np.sum(abs(native)**2)/np.sum(spill));native1=np.max(abs(native));active=rgrid[spill>np.max(spill)*1e-16];ex=active[(active<0)|(active>=k)]
    return dict(modes=m,teeth=k,gap=gap,N_real=2*n,kind=kind,seed=seed,basis_columns=2*n,native_max_absolute_error=error,prefilter_native_energy_fraction=purity,
        exterior_ranges=[int(min(ex)),int(max(ex))],nearest_exterior_spacing_bins=int(np.min(np.minimum(abs(ex),abs(ex-(k-1))))),pump_teeth_active_per_mask=4*k-2,arbitrary_real_DOF=4*n*n)

if __name__=='__main__':
    ans=[audit(m,k,g,typ,90217) for m,k,g in [(4,16,36),(4,16,52),(2,32,68),(4,32,68)] for typ in ['dense','rank-half','permutation','identity','householder']]
    (HERE/'folded-iq-basis.json').write_text(json.dumps(ans,indent=1))
