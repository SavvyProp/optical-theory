"""Per-sum-index synthesis with deterministic GDD left in both physical registers."""
from functools import lru_cache
import numpy as np

@lru_cache(maxsize=2)
def maps(m,k,p,pitch,gs,gi,route,swap,regularization):
    j=np.arange(k);q=np.arange(2*k-1);i=q[:,None]-j;mid=(k-1)/2
    inner=k//p;h=np.repeat(np.arange(inner),p);br=np.tile(np.arange(p),inner)
    offset=h*m if route=='travel' else h
    inverse=[];cond=1.;native_cond=1.;st=[];it=[]
    for orient in range(2 if route=='serpentine' else 1):
        ts=-.5*(gi if orient and swap else gs)*(2*np.pi*(j-mid)*pitch/1000.)**2
        ti=-.5*(gs if orient and swap else gi)*(2*np.pi*(i-mid)*pitch/1000.)**2
        st.append(ts);it.append(ti);base=np.exp(-1j*(ts[None,:]+ti)[:,:,None]*offset)
        order=(h+br*inner if route=='travel' else ((inner-1-h) if orient else h)*p+br)
        A=base*np.exp(2j*np.pi*j[:,None]*order[None,:]/k)[None,:,:]
        vals=np.linalg.svd(A,compute_uv=False);co=float(np.max(vals[:,0]/np.maximum(1e-14,vals[:,-1])))
        cond=max(cond,co)
        if not regularization:
            if co>600:raise ValueError(f'Physical per-sum transfer ill-conditioned ({co:.1f})')
            inverse.append(np.linalg.inv(A).astype(np.complex64))
            native_cond=cond
            continue
        keep=np.empty_like(A,dtype=np.complex64)
        for q,operator in enumerate(A):
            inside=(i[q]>=0)&(i[q]<k)
            A0=operator[inside];U,d,Vh=np.linalg.svd(A0,full_matrices=True)
            nc=float(d[0]/max(d[-1],1e-14));native_cond=max(native_cond,nc)
            if nc>600:raise ValueError(f'Native transfer ill-conditioned ({nc:.1f})')
            n=len(d);V=Vh.conj().T;pinv=(V[:,:n]/d)@U.conj().T
            B=np.zeros((k,k),complex)
            if np.all(inside):B[:,inside]=pinv
            else:
                # Enforce every requested native coefficient exactly. Choose
                # the remaining degrees to suppress exterior light and pump
                # norm without inverting nearly singular exterior rows.
                Z=V[:,n:];Ae=operator[~inside]
                Ue,d_e,Vhe=np.linalg.svd(Ae@Z,full_matrices=False)
                ridge=(Vhe.conj().T*(d_e/(d_e**2+regularization*k)))@Ue.conj().T
                outside=Z@ridge
                B[:,inside]=pinv-outside@(Ae@pinv);B[:,~inside]=outside
            keep[q]=B
        inverse.append(keep)
    return tuple(inverse),st,it,cond,native_cond
class Compiler:
    def __init__(self,r):
        self.r=r;c=r.c
        self.inv,self.ts,self.ti,self.condition,self.native_condition=maps(r.m,r.k,r.p,c.spacing_ghz,c.signal_gdd_ps2,
                c.idler_gdd_ps2,c.route,c.swap_mode_gdd,c.exterior_regularization)
    def masks(self,y,t):
        r=self.r;b=int(r.slot[t]);h=int(r.q[t]);t0=b if r.travel else b*r.inner
        indices=slice(h*r.p,(h+1)*r.p)
        out=np.empty((r.m,r.p,2*r.k-1),complex)
        for parity,A in enumerate(self.inv):
            modes=slice(parity,None,2) if r.serp else slice(None)
            if r.c.swap_mode_gdd and b:
                terms=[]
                for dest in np.arange(r.m)[modes]:
                    src=(dest-b)%r.m
                    total=sum(r.inner*self.ts[(src+d)%2] for d in range(b))-self.ts[src%2]+self.ts[parity]
                    terms.append(np.exp(1j*total-1j*self.ti[parity]*(r.V-1-t0)))
                pre=np.asarray(terms)
            else:pre=np.exp(1j*self.ts[parity]*t0-1j*self.ti[parity]*(r.V-1-t0))
            out[modes]=np.einsum('mqj,qrj->mrq',y[modes]*pre,A[:,indices,:],optimize=True)
        return out

if __name__=='__main__':
    from dataclasses import replace
    import json
    from fixed import reference,run
    from weak import HERE
    rows=[]
    for m,k,p in [(2,32,4),(2,64,4),(2,128,8),(4,64,4)]:
        for rt in ('travel','serpentine'):
            for gd in (0.,.0003,.001,.003,.008):
                for comp in ([True] if not gd else [False,True]):
                    x=reference(m,k,p,route=rt,common_bus='signal',tree_layer_db=.025,gain_db=25.8,
                             slot_ps=160.,walk_ps=0.,slices=1,samples_per_tooth=4,min_samples=48,
                             signal_gdd_ps2=gd,idler_gdd_ps2=1.08*gd,gdd_program=comp)
                    rows.append((f'{m}x{k}p{p}-{rt}-{gd:g}ps2-{comp}',x))
    run(rows,HERE/'dispersion-pilot.jsonl',7,1,78613)
