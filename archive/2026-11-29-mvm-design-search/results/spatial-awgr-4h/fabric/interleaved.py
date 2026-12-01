"""Every spatial rail p carries the M teeth p + M*j on a common optical phase chart.

Coarse input sorting gives an orthonormal set over j at fixed p. The shared
fine-frequency bus router resolves p by residue; its reciprocal demux restores
any desired local rail p exactly at every tooth. One step uses M guides, M
visits per guide, and M² independent real matrix coefficients per visit.
"""
from dataclasses import dataclass
from functools import lru_cache
import csv,json
from pathlib import Path
import numpy as np
from hierarchy import CRTRouter,layout,compile_batched
from routed_compiler import SpectralRouter


@lru_cache(maxsize=32)
def assignment(m):
    p=np.repeat(np.arange(m),m);j=np.tile(np.arange(m),m);f=p+m*j
    u=np.arange(2*m*m-1);r=u[:,None]-f;inside=(r>=0)&(r<m*m)
    rows=((r%m)*m+r//m).clip(0,m*m-1)
    return f,u,r,inside,rows


@dataclass(frozen=True)
class InterleavedFabric:
    stride:int
    inlet:object
    mux:object
    demux:object
    native:str='local'

    @property
    def m(self):return self.inlet.m
    def assignment(self):return assignment(self.m)
    def mux_map(self,r):return self.mux.cyclic(r)
    def output_map(self,r):return self.demux.cyclic(r)

    def inlet_map(self,f,physical_encoding=None):
        f=np.asarray(f);m=self.m;p=np.repeat(np.arange(m),m);ports=np.arange(m)
        # Frequency f/M gets a static reference offset so occupied fine tones
        # symmetrically fill each coarse channel. Input wire p->p is fixed.
        a=self.inlet.cyclic((f-(m-1)/2)/m)
        if self.native=='local':return a[(ports[:,None]-p[None,:])%m,np.arange(len(f))]
        v=self.output_map(f) if physical_encoding is None else physical_encoding
        v=v/np.linalg.norm(v,axis=0,keepdims=True)
        return np.einsum('cpf,pf->cf',a[(ports[:,None]-ports[None,:])%m],v)

    def raw_ingress(self,x,pitch_ghz=25.,wrapper='periodic'):
        return self.raw(x,wrapper,'in')
    def raw_egress(self,x,pitch_ghz=25.,wrapper='periodic'):
        return self.raw(x,wrapper,'out')
    def raw(self,x,wrapper,direction):
        if self.native not in ('local','matched'):raise ValueError(self.native)
        x=np.asarray(x);v,m,n=x.shape
        if m!=self.m:raise ValueError('M native local-frame fields required.')
        copies={'periodic':1,'causal':1,'duplicate':2,'copy3':3,'copy4':4}.get(wrapper)
        if copies is None:raise ValueError(wrapper)
        periods=1 if wrapper=='periodic' else 8
        carrier=np.arange(m)
        t=np.arange(n)/n
        buf=np.zeros((v,m,periods*n),complex)
        glob=x*np.exp(2j*np.pi*carrier[:,None]*t)[None,:,:]
        for i in range(copies):buf[:,:,i*n:(i+1)*n]=glob/np.sqrt(copies)
        a=np.fft.fft(buf,axis=2);f=np.fft.fftfreq(periods*n)*n
        if direction=='in':
            h=self.inlet.cyclic((f-(m-1)/2)/m)[(carrier[:,None]-carrier[None,:])%m]
            out=np.fft.ifft(np.einsum('cpf,vpf->vcf',h,a),axis=2)
        else:
            h=self.mux_map(f)
            common=np.einsum('qf,vqf->vf',h,a)
            d=self.output_map(f)
            out=np.fft.ifft(d[None,:,:]*common[:,None,:],axis=2)
            out*=np.exp(-2j*np.pi*carrier[:,None]*np.arange(periods*n)/n)[None,:,:]
        if wrapper=='causal':return out[:,:,:4*n]
        return out[:,:,(copies-1)*n:copies*n]


def make(rad,loss=0.):
    rr=CRTRouter(tuple(SpectralRouter(r,loss_db=loss) for r in rad))
    return InterleavedFabric(rr.m,rr,rr,rr)


def qpm_support(fab,*,cutoff_db=-32):
    """Exact weak dense-operator contribution and true input/idler frequency pairs.

    Weight energy is the expectation over an iid unit-row-norm signed ensemble.
    A calibrated h_q,c[u] is generally excited by many target coefficients. For
    each u, target(r,f), q,c, the physical term written on the native target is
    H_mux[q](r)*conj(G_c[p,j](f))*h[u,q,c]. The Frobenius weight below is the
    product of these two field powers on that physical orientation. Store all
    desired (f,r) pairs per site compactly, never multiplicity as work credit.
    """
    f,u,r,inside,rows=fab.assignment();m=fab.m;n=m*m
    g=fab.inlet_map(f)
    native_r=np.arange(n)
    e=fab.mux_map(native_r)
    global_grid=np.arange(n)
    out=[]
    for q in range(m):
        ef=abs(e[q])**2
        for c in range(m):
            sf=abs(g[c])**2
            active_in=f[sf>np.max(sf)*10**(cutoff_db/10)]
            active_out=native_r[ef>np.max(ef)*10**(cutoff_db/10)]
            out.append(dict(q=q,c=c,visit=(q-c)%m,input_global_f=f.tolist(),input_transfer_power=sf.tolist(),
                native_idler_f=native_r.tolist(),native_idler_transfer_power=ef.tolist(),
                input_above_relative_cutoff=active_in.tolist(),idler_above_relative_cutoff=active_out.tolist(),
                incidence='Cartesian product f × r, with pair weight input_transfer_power[f] × native_idler_transfer_power[r]; pump address u=f+r'))
    return dict(m=m,coordinate_map='external p,j -> f=p+M*j',ordering='input_global_f is p-major, j-minor, idler global indices are increasing',
        cutoff_db=cutoff_db,native_n=n,per_rail_coordinates=m,distinct_input_frequencies=n,
        simultaneous_input_source_rails=m,pump_union_span=2*n-1,stages=out)


def test():
    dest=Path(__file__).resolve().parent
    rows=[];rng=np.random.default_rng(993)
    for rad in [(4,),(6,),(8,),(2,5),(3,4),(2,7),(3,5)]:
        fab=make(rad);m=fab.m;n=m*m
        f,u,r,inside,rows_=fab.assignment()
        w=rng.normal(size=(n,n));w/=np.linalg.norm(w,axis=1,keepdims=True)
        u,h,res=compile_batched(w,fab,batch=4)
        v=fab.output_map(f);desired=v[np.repeat(np.arange(m),m),np.arange(n)]
        np.testing.assert_allclose(np.abs(desired),1.,atol=2e-12)
        assert res['bus_residual']<1e-11
        rows.append(dict(m=m,n=n,radices=rad,**res,pump_union=len(u),max_active_pump=int(max(np.sum(abs(h)>1e-9,axis=0).ravel())),
                         worst_external_rail_error=float(np.max(abs(v-np.eye(m)[:,np.repeat(np.arange(m),m)])))))
        if m in (8,10):
            with (dest/f'interleaved-qpm-{n}.json').open('w') as out:json.dump(qpm_support(fab),out,separators=(',',':'))
    (dest/'interleaved-basis.json').write_text(json.dumps(rows,indent=1)+'\n')
    print(len(rows),'all-basis interleaved native grids')


if __name__=='__main__':test()
