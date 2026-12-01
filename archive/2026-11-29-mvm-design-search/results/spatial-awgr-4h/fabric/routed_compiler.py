"""Calibrated two-router bus and native output distributor for transposed DFG tiles.

A prepared rail p contains K=M distinct carriers s*p+j. Inlet wires use
(-s*p)%M. Guide q contributes idlers on the common global chart and sees the
M inlet rails c over M visits. The intermediate coarse M-port router projects
all wanted bands onto bus 0. A final broadband distributor reconstructs the
native physical output rails. The spatial transfer factors in this module cover
the entire joint transformation, including raw out-of-band mixing products.
"""
from dataclasses import dataclass
from functools import lru_cache
from math import comb, gcd, prod
import numpy as np


@lru_cache(maxsize=96)
def thiran_poles(radix, arm, order):
    """Lossless stable fractional-delay poles at delay order minus arm/radix."""
    if order<1 or order>12:raise ValueError('Use a positive optical allpass order up to twelve.')
    if arm==0:return (0j,)*order
    offset=-arm/radix
    coefficients=[1.]
    for k in range(1,order+1):
        coefficients.append((-1)**k*comb(order,k)*prod((offset+i)/(offset+i+k) for i in range(order+1)))
    poles=np.roots(coefficients)
    if np.max(abs(poles))>=1.:raise ValueError('Unstable programmed allpass.')
    return tuple(poles)


@dataclass(frozen=True)
class SpectralRouter:
    m: int
    loss_db: float = 0.
    flat: bool = False
    ring_loss_db: float = 0.
    arm_phase: tuple = ()
    delay_fraction_error: tuple = ()
    ring_phase: tuple = ()
    coupling_error: tuple = ()
    arm_loss_db: tuple = ()
    order: int = 1

    def cyclic(self, f):
        """All output-minus-input shifts at frequencies normalized by channel pitch."""
        m = self.m
        if not 2 <= m <= 8:
            raise ValueError('Each physical router must have two through eight ports.')
        f = np.asarray(f)
        ell = np.arange(m)
        shape = (-1,) + (1,)*f.ndim
        delays = ell/m + (np.asarray(self.delay_fraction_error) if self.delay_fraction_error else 0)
        phase = np.asarray(self.arm_phase or (0.,)*m)
        amplitudes = 10**(-(np.asarray(self.arm_loss_db or (0.,)*m)+self.loss_db)/20)
        arms = amplitudes.reshape(shape)*np.exp(1j*(phase.reshape(shape)-2*np.pi*delays.reshape(shape)*f))
        if self.flat:
            def column(x): return np.asarray(x).reshape(shape)
            # Every eigenarm has the same group delay at each channel center.
            ring = column(self.ring_phase or (0.,)*m) - 2*np.pi*f
            z = np.exp(1j*ring)*10**(-self.ring_loss_db/20)
            poles=np.array([thiran_poles(m,int(q),self.order) for q in ell])
            if self.coupling_error:
                drift=np.asarray(self.coupling_error)[:,None]
                phase=np.where(abs(poles)>1e-12,np.exp(1j*np.angle(poles)),-1.)
                poles=np.minimum(.995,abs(poles)+drift)*phase
            for i in range(self.order):
                pole=column(poles[:,i]);arms*=(z-pole.conj())/(1-pole*z)
        return np.fft.ifft(arms,axis=0)


@dataclass(frozen=True)
class Fabric:
    stride: int
    inlet: SpectralRouter
    mux: SpectralRouter
    demux: SpectralRouter
    native: str = 'local'

    @property
    def m(self): return self.inlet.m

    def __post_init__(self):
        if self.m != self.mux.m or self.m != self.demux.m:
            raise ValueError('Each stage of the routed-square construction has the same radix.')
        if self.stride < self.m or gcd(self.stride,self.m) != 1:
            raise ValueError('Stationary site labels must be distinct: s>=M and gcd(s,M)=1.')
        if self.native not in ('local','matched'):
            raise ValueError('The native spatial mode is local or a fixed normalized terminal superposition.')

    def inlet_map(self, global_f, physical_encoding=None):
        """G[c,(p,j)] on the working rails given the external p,j basis."""
        m,s = self.m,self.stride
        p = np.repeat(np.arange(m),m)
        a = (-p[::m]*s)%m
        hin = self.inlet.cyclic(global_f)
        if self.native == 'local':
            return hin[(np.arange(m)[:,None] - (-(p*s)%m)[None,:])%m, np.arange(len(p))]
        # Logical coefficients on fixed calibrated spatial superpositions v(f).
        v = physical_encoding
        if v is None:
            v = self.output_map(global_f)
            v = v/np.linalg.norm(v,axis=0,keepdims=True)
        return np.einsum('cpf,pf->cf',hin[(np.arange(m)[:,None]-a[None,:])%m],v)

    def output_map(self, r):
        """Map selected broadband bus to all M physical guide amplitudes."""
        return self.demux.cyclic((np.asarray(r)-(self.m-1)/2)/self.stride)

    def mux_map(self,r):
        # Input stationary guide q at AWGR input −q gives shift +q into output 0.
        return self.mux.cyclic((np.asarray(r)-(self.m-1)/2)/self.stride)

    def raw_ingress(self, data, pitch_ghz=25., wrapper='periodic'):
        """Output global frequency frame; input (batch,M,time) local frame s*p.

        periodic models an explicit cyclic guard. 'causal' zero-pads one finite
        period and returns four periods in order beginning at the input start.
        Positive local RF tone j uses exp(+2π i j t). Use analytic envelopes.
        """
        return _finite(self, data, 'in', pitch_ghz, wrapper)

    def raw_egress(self, data, pitch_ghz=25., wrapper='periodic'):
        """Stationary accumulator local frame s*q in; native frame s*p out.

        No selected-frequency mask is applied. Every exterior idler enters the
        finite physical mux/bus/demux transfer. See raw_ingress for wrapper.
        """
        return _finite(self, data, 'out', pitch_ghz, wrapper)


def _finite(fab, data, direction, pitch_ghz, wrapper):
    x = np.asarray(data)
    if x.ndim!=3 or x.shape[1]!=fab.m or pitch_ghz<=0:
        raise ValueError('Supply batch, physical rail, time samples for one base-frequency period.')
    copies={'periodic':1,'causal':1,'duplicate':2,'copy3':3,'copy4':4}
    if wrapper not in copies:
        raise ValueError('Unknown packet wrapper.')
    v,m,n=x.shape
    p=np.arange(m)
    t=np.arange(n)/n
    global_field=x*np.exp(2j*np.pi*(fab.stride*p)[:,None]*t)[None,:,:]
    if wrapper=='periodic':
        periods=1
        padded=global_field
    else:
        periods=8
        padded=np.zeros((v,m,periods*n),complex)
        padded[:,:,:n]=global_field
        if copies[wrapper]>1:
            for j in range(1,copies[wrapper]):padded[:,:,j*n:(j+1)*n]=global_field
            padded/=np.sqrt(copies[wrapper])
    f=np.fft.fftfreq(periods*n)*n
    bins=np.fft.fft(padded,axis=2)
    if direction=='in':
        tmat=fab.inlet.cyclic(f)[(p[:,None]+fab.stride*p[None,:])%m]
        out=np.fft.ifft(np.einsum('cpf,vpf->vcf',tmat,bins),axis=2)
    else:
        sel=np.einsum('qf,vqf->vf',fab.mux_map(f),bins)
        vb=fab.output_map(f)
        out=np.fft.ifft(vb[None,:,:]*sel[:,None,:],axis=2)
        out*=np.exp(-2j*np.pi*(fab.stride*p)[:,None]*np.arange(periods*n)/n)[None,:,:]
    if wrapper=='causal':return out[:,:,:4*n]
    if copies[wrapper]>1:return out[:,:,(copies[wrapper]-1)*n:copies[wrapper]*n]
    return out


@lru_cache(maxsize=64)
def geometry(m,s):
    p,j=np.repeat(np.arange(m),m), np.tile(np.arange(m),m)
    f=s*p+j
    u=np.unique((f[:,None]+f[None,:]).ravel())
    r=u[:,None]-f
    native=(r>=0)&(r//s<m)&(r%s<m)
    rows=(r//s*m+r%s).clip(0,m*m-1)
    return f,u,r,native,rows


def operator(fab, encoding=None):
    f,u,r,native,rows=geometry(fab.m,fab.stride)
    g=fab.inlet_map(f,encoding).T.conj()          # f,c
    e=fab.mux_map(r).transpose(1,2,0)             # u,f,q
    return (e[:,:,:,None]*g[None,:,None,:]).reshape(len(u),len(f),-1)


def unitary_error(matrices):
    n=matrices.shape[-1]
    gram=matrices @ matrices.swapaxes(1,2).conj()
    return float(np.max(np.linalg.norm(gram-np.eye(n),axis=(1,2))/np.sqrt(n)))


def compile_masks(w, fab, *, penalty=0., return_bus=False):
    """Return sparse global pump addresses u and masks [u,q,c] for one real W.

    The bus target is exactly zero at every exterior idler. On native teeth
    the target has unit projection on the specified native spatial field.
    The incidence matrices have all M² spatial columns. For malformed/near-
    singular physical cases the caller may request an explicit ridge penalty.
    """
    m,s=fab.m,fab.stride
    f,u,r,native,rows=geometry(m,s)
    if w.shape!=(m*m,m*m):
        raise ValueError('Supply one arbitrary signed-real M² × M² matrix.')
    v=fab.output_map(f)
    if fab.native=='local':
        selected=v[np.repeat(np.arange(m),m),np.arange(m*m)]
    else:
        selected=np.linalg.norm(v,axis=0)
    target=np.where(native,w[rows,np.arange(m*m)[None,:]]/selected[rows],0.)
    b=operator(fab)
    if penalty:
        bh=b.conj().swapaxes(1,2)
        h=np.linalg.solve(bh@b+penalty*np.eye(m*m),bh@target[:,:,None])[:,:,0]
    else:
        h=np.linalg.solve(b,target[:,:,None])[:,:,0]
    output=(u,h.reshape(len(u),m,m))
    return (*output,target,b) if return_bus else output


def perturb(router,rng,phase_rms=0., delay_fs=0., pitch_ghz=25., ring_phase_rms=0., coupling_rms=0.):
    m=router.m
    def add(after,sd):
        return tuple(np.array(after or (0.,)*m)+rng.normal(0,sd,m))
    return SpectralRouter(m, router.loss_db,router.flat,router.ring_loss_db,
                          add(router.arm_phase,phase_rms),
                          add(router.delay_fraction_error, delay_fs*pitch_ghz*1e-6),
                          add(router.ring_phase,ring_phase_rms),
                          add(router.coupling_error,coupling_rms),router.arm_loss_db,router.order)


def evaluate(w,fab,actual=None, *, penalty=0., full=False):
    m,s=fab.m,fab.stride
    f,u,r,native,rows=geometry(m,s)
    _,h,target,bcal=compile_masks(w,fab,penalty=penalty,return_bus=True)
    base_v=fab.output_map(f)
    encoding=base_v/np.linalg.norm(base_v,axis=0,keepdims=True) if fab.native=='matched' else None
    actual=actual or fab
    bactual=operator(actual,encoding)
    bus=(bactual@h.reshape(len(u),m*m,1))[:,:,0]
    v=actual.output_map(r)
    fullfield=v*bus[None,:,:]
    if fab.native=='local':
        truth=(np.eye(m)[:,rows//m]*np.where(native,w[rows,np.arange(m*m)],0.)[None,:,:])
    else:
        truth=encoding[:,rows]*np.where(native,w[rows,np.arange(m*m)],0.)[None,:,:]
    power_w=float(np.linalg.norm(w)**2)
    rms=float(np.linalg.norm(fullfield-truth)/np.sqrt(power_w))
    gain=float(np.real(np.vdot(truth,fullfield))/power_w)
    res=dict(native_field_rms=rms, mean_gain_db=20*np.log10(max(1e-15,gain)),
             squared_pump_norm_relative=float(np.linalg.norm(h)**2/power_w),
             exterior_bus_energy_fraction=float(np.linalg.norm(bus[~native])**2/power_w),
             bus_rms_vs_calibration=float(np.linalg.norm(bus-target)/np.linalg.norm(target)),
             normalized_max_gram_error=unitary_error(bcal) if full else None,
             pump_addresses=len(u),span_teeth=int(u[-1]-u[0]+1),
             mean_pump_teeth_per_visit=float(np.sum(abs(h)>1e-9)/m**2),
             max_pump_teeth_per_visit=int(np.max(np.sum(abs(h)>1e-9,axis=0))))
    return (res,h,fullfield,truth) if full else res


def test():
    rg=np.random.default_rng(12431)
    for m,s in [(2,3),(3,5),(5,7),(8,13)]:
        fine=perturb(SpectralRouter(m),rg,phase_rms=.3)
        coarse=perturb(SpectralRouter(m,flat=False),rg,phase_rms=.2)
        dem=SpectralRouter(m,flat=True)
        w=rg.normal(size=(m*m,m*m));w/=np.linalg.norm(w,axis=1,keepdims=True)
        fab=Fabric(s,fine,coarse,dem)
        res,h,actual,truth=evaluate(w,fab,full=True)
        assert res['normalized_max_gram_error']<1e-12 and res['bus_rms_vs_calibration']<1e-12
        matched=Fabric(s,fine,coarse,dem,'matched')
        rs=evaluate(w,matched)
        assert rs['native_field_rms']<2e-12
        # Check all physical time-domain ports against complex transfer.
        n=1024; t=np.arange(n)/n; raw=np.zeros((1,m,n),complex)
        raw[0,1]=np.exp(2j*np.pi*2*t)
        out=fab.raw_egress(raw)
        glob=s+2
        for j in range(m):
            want=fab.mux_map(glob)[1]*fab.output_map(glob)[j]
            np.testing.assert_allclose(out[0,j],want*np.exp(2j*np.pi*(glob-s*j)*t),atol=2e-12)
    print('Inlet, coarse bus compiler, exterior zeros, finite egress and matched-mode tests passed.')


if __name__=='__main__':test()
