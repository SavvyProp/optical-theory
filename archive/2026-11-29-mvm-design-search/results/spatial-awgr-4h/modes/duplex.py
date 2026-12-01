"""One physical idler accumulates coherent products from both high spatial modes."""
from pathlib import Path
import ctypes,hashlib,math,os,subprocess,tempfile
import numpy as np
from numpy.ctypeslib import ndpointer
from weak import HERE

src=HERE/'fivewave.c';key=hashlib.sha256(src.read_bytes()).hexdigest()[:16]
lib=Path(tempfile.gettempdir())/('optical-theory-fivewave-'+key+'.so')
if not lib.exists():
    tmp=lib.with_suffix('.'+str(os.getpid())+'.so');subprocess.run(['cc','-O3','-fPIC','-shared',str(src),'-o',str(tmp),'-lm'],check=True);os.replace(tmp,lib)
joint=ctypes.CDLL(str(lib)).joint;arr=ndpointer(dtype=np.complex128,flags='C_CONTIGUOUS')
joint.restype=None;joint.argtypes=[ctypes.c_long]+[arr]*6+[ctypes.c_int]+[ctypes.c_double]*10

class Duplex:
    def __init__(self,stage):
        self.stage=stage;f=stage.f;c=stage.c;A=stage.A;B=stage.B
        if f.temporal_weave:raise ValueError('One shared idler needs simultaneous input fields')
        # Ordinary trajectories handle each signal exactly. Only A holds the
        # actual idler, including its shared return, vacuum, loss and jitter.
        # The physical facet is the two consecutive Givens rotations below.
        self.b1A=A.b1.copy();self.b2A=A.b2.copy();self.b1B=B.b1.copy();self.b2B=B.b2.copy()
        self.at=A.at
        for r in (A,B):r.at=1.;r.av=0.;r.b1=np.zeros_like(r.b1);r.b2=np.zeros_like(r.b2)
        self.ga=f.duplex_gain_A;self.gb=f.duplex_gain_B
        B.pwalk=(f.duplex_pumpB_walk_ps-f.duplex_signalB_walk_ps)/A.T
        B.iwalk=(c.idler_walk_ps-f.duplex_signalB_walk_ps)/A.T
        if min(self.ga,self.gb)<=0:raise ValueError('Both physical QPM couplings must be positive')
        self.x=min(self.ga,self.gb)*10**(-f.duplex_cross_db/20)*np.exp(.73j)
        self.extra=f.duplex_extra_relative*max(self.ga,self.gb)
        self.mismatch=f.duplex_extra_mismatch_rad
        def normalized(seq):
            if not len(seq):return np.ones(1,complex)
            v=np.array([complex(*j) for j in seq]);return (v/v.mean()).conj()
        coeffA=normalized(f.duplex_sections_A);coeffB=normalized(f.duplex_sections_B)
        if len(coeffA)!=len(coeffB):raise ValueError('Both mode gratings need a common physical segmentation')
        self.slices=len(coeffA)*math.ceil(max(1,c.slices)/len(coeffA));copies=self.slices//len(coeffA)
        self.Acoeff=np.repeat(coeffA,copies)*self.ga;self.Bcoeff=np.repeat(coeffB,copies)*self.gb
        self.low=10**(-f.duplex_native_db_cm*c.ppln_mm/10/20);self.high=10**(-f.duplex_high_db_cm*c.ppln_mm/10/20)
        self.include_loss=self.low<1 or self.high<1
        self.lstep=self.low**(.5/self.slices);self.hstep=self.high**(.5/self.slices)
        self.weak_current=self.low*((1-self.high)/(-math.log(self.high)) if self.high<1 else 1.)
        for r in (A,B):r.cold_s*=self.low;r.cold_i*=self.low
        if len(coeffA)>1:
            for r,coef,sw,pw in ((A,coeffA,0.,c.walk_ps),(B,coeffB,f.duplex_signalB_walk_ps,f.duplex_pumpB_walk_ps)):
                def transfer(i,j,coef=coef,sw=sw,pw=pw,mid=r.mid,T=r.T):
                    delta=2*np.pi*((j-mid)*(pw-sw)+(i-mid)*(pw-c.idler_walk_ps))/T
                    centers=(np.arange(len(coef))+.5)/len(coef)-.5
                    return (np.exp(-1j*delta[...,None]*centers)@coef)/len(coef)*np.sinc(delta/(2*np.pi*len(coef)))
                r.pair_response=transfer
        w=2*np.pi*(A.f-A.mid)/A.T;high=2*np.pi*(A.f-2*A.mid)/A.T
        # The nonlinear interaction sees true walk-off. End facets restore
        # the declared timing origin for the linear registers.
        self.phase=[np.exp(-.5j*z/(self.slices)*om) for z,om in ((f.duplex_signalB_walk_ps,w),(c.idler_walk_ps,w),(c.walk_ps,high),(f.duplex_pumpB_walk_ps,high))]
        self.outfront=None
    def rescale(self):
        for r,g in ((self.stage.A,self.ga),(self.stage.B,self.gb)):
            for mask in r.mask:mask/=g*self.weak_current
            r.mask_scale/=g*self.weak_current
    def facet(self,s,i,b):return self.at*s-b.conj()*i,b*s+self.at*i
    def evolve(self,X,Y,rng,training):
        a,i,p=X;b,unused,q=Y;st=self.stage;r=st.r;c=st.c;f=st.f
        a[:],i[:]=self.facet(a,i,self.b1A);b[:],i[:]=self.facet(b,i,self.b1B)
        extra=np.zeros_like(i)
        if self.extra and c.vacuum and not training:
            vd=r.norm*math.sqrt(r.fs/(4*c.bright));extra+=vd*(rng.normal(size=extra.shape)+1j*rng.normal(size=extra.shape))
        moving=[b,i,p,q];flags=[f.duplex_signalB_walk_ps,c.idler_walk_ps,c.walk_ps,f.duplex_pumpB_walk_ps]
        for x,ph,z in zip(moving,self.phase,flags):
            if z:x[:]=r.advance(x,ph**(-self.slices))
        for part in range(self.slices):
            for x,ph,z in zip(moving,self.phase,flags):
                if z:x[:]=r.advance(x,ph)
            if self.include_loss:
                for x in (a,b,i,extra):x*=self.lstep
                p*=self.hstep;q*=self.hstep
            ga=self.Acoeff[part];gb=self.Bcoeff[part]
            joint(a.size,a,b,i,p,q,extra,max(1,c.steps//self.slices),ga.real,ga.imag,gb.real,gb.imag,self.x.real,self.x.imag,self.extra,self.mismatch,part/self.slices,1/self.slices)
            if self.include_loss:
                for x in (a,b,i,extra):x*=self.lstep
                p*=self.hstep;q*=self.hstep
                if c.vacuum and not training and self.low<1:
                    vd=r.norm*math.sqrt((1-self.lstep**4)*r.fs/(4*c.bright))
                    for x in (a,b,i):x+=vd*(rng.normal(size=x.shape)+1j*rng.normal(size=x.shape))
            for x,ph,z in zip(moving,self.phase,flags):
                if z:x[:]=r.advance(x,ph)
        for x,ph,z in zip(moving,self.phase,flags):
            if z:x[:]=r.advance(x,ph**(-self.slices))
        shape=i.shape[:-1]+(1,)
        pf1=1. if training else np.exp(1j*rng.normal(0,c.facet_jitter,shape));pf2=1. if training else np.exp(1j*rng.normal(0,c.facet_jitter,shape))
        b[:],i[:]=self.facet(b,i,self.b2B*pf2);a[:],i[:]=self.facet(a,i,self.b2A*pf1);unused.fill(0.)
    def flow(self,conjugate,direct,rng,ra,rb,training):
        st=self.stage;A=st.A.trajectory(conjugate,rng,ra,training);B=st.B.trajectory(direct,rng,rb,training)
        for visit in range(st.r.V):self.evolve(next(A),next(B),rng,training)
        def finish(g):
            try:next(g)
            except StopIteration as end:return end.value
            raise ValueError('Mismatched guide schedules')
        a,ea,sa=finish(A);_,eb,sb=finish(B)
        return a,ea,eb,sa,sb
