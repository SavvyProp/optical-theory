"""Depleted multimode propagation on a guarded periodic frequency grid.

Physically one periodically poled guide couples all four low-mode pairs to all
high modes. The independently drawn second matrix receives the complete low
output spectrum including exterior bins. Finite input shutters are a separate
experiment from this periodic-carrier screen.
"""
import ctypes
from dataclasses import asdict,dataclass
from pathlib import Path
import json
import math
import subprocess
import numpy as np
from coupling import HERE,geometry,design

library=Path('/tmp/spatial-awgr-4h-multimode.so')
if not library.exists() or library.stat().st_mtime<(HERE/'coupled.c').stat().st_mtime:
    subprocess.run(['cc','-O3','-shared','-fPIC',str(HERE/'coupled.c'),'-o',str(library),'-lm'],check=True)
prop=ctypes.CDLL(str(library)).march
arr=np.ctypeslib.ndpointer(dtype=np.complex128,flags='C_CONTIGUOUS')
prop.argtypes=[ctypes.c_size_t,ctypes.c_size_t,ctypes.c_int,arr,arr]
prop.restype=ctypes.c_int
HPJ=6.62607015e-34*299792458/1.54e-6*1e12

@dataclass(frozen=True)
class Device:
    slices:int=6
    steps:int=2
    guards:int=4
    min_domain_um:float=.5
    native_mux_lap_db:float=.15
    low_db_cm:float=.5
    high_db_cm:float=1.
    high_mode_delivery_db:float=.35
    port_db:float=1.4
    return_db:float=1.08
    u_ret:float=.78
    bright:float=180000.
    gain_db:float=26.
    trim_db:float=.35
    retention:float=.3
    sat_pj:float=30.
    nsp:float=1.
    loss_phase_rad:float=.006
    return_phase_rad:float=.01
    filter_guard_bins:float=1.5
    noise:bool=True

def domains(binary,min_cells):
    out=binary.copy()
    if min_cells>1:
        while True:
            ends=np.r_[0,np.flatnonzero(np.diff(out))+1,len(out)];length=np.diff(ends)
            k=np.argmin(length)
            if length[k]>=min_cells or len(length)==1:break
            out[ends[k]:ends[k+1]]*=-1
    return out

def tensors(row,d):
    g=geometry(*row['geometry_um']);L=row['length_mm'];pitch=row['pitch_ghz'];k=row['teeth']
    _,_,perm,ph=design(g,L,row['phase_seed'],row['pattern'])
    n=math.ceil(L/.00025);dz=L/n;z=(np.arange(n)+.5)*dz-L/2
    binary0=np.sign(np.cos(z[:,None]*g['dk'][np.arange(4),perm]+ph).sum(axis=1))
    binary=domains(binary0,math.ceil(d.min_domain_um/1000/dz))
    j=np.arange(-d.guards,k+d.guards);df=(j-(k-1)/2)*pitch/1000
    target=g['dk']+2*np.pi*(g['ds']*df[None,:,None,None]+g['di']*df[:,None,None,None])
    chunks=np.array_split(np.arange(n),d.slices);layers=[]
    for chunk in chunks:
        z0=z[chunk[0]];num=len(chunk);size=1<<(16*num-1).bit_length()
        axis=np.fft.fftshift(np.fft.fftfreq(size,dz)*2*np.pi)
        # Interpolate the centered segment envelope first. An absolute carrier
        # phase oscillates too fast between adjacent Fourier-grid samples.
        spec=np.fft.fftshift(np.fft.fft(binary[chunk],size))/num*np.sinc(axis*dz/(2*np.pi))*np.exp(1j*axis*(num-1)*dz/2)
        val=np.interp(target,axis,spec.real)+1j*np.interp(target,axis,spec.imag)
        val*=np.exp(-1j*target*(z0+(num-1)*dz/2))
        layers.append(np.ascontiguousarray(val*g['overlap']*L/10*math.sqrt(pitch/4000)*num/n))
    return layers, float(np.mean(binary!=binary0))

class Stage:
    def __init__(self,row,d,w,seed):
        self.row,self.d=row,d;self.rng=np.random.default_rng(seed)
        k=self.k=row['teeth'];self.L=row['length_mm'];self.V=row['modal_exposures']*k
        H=self.H=len(row['high_modes']);f=self.f=k+2*d.guards;J=d.slices
        self.lo=np.arange(-d.guards,k+d.guards);self.core=slice(d.guards,d.guards+k)
        self.qcore=slice(2*d.guards,2*d.guards+2*k-1);self.high_count=2*f-1
        self.G,self.domain_change=tensors(row,d)
        self.code=np.exp(1j*np.pi*np.arange(k)**2/k)
        self.lh=10**(-d.low_db_cm*self.L/10/(40*J))
        self.ph=10**(-d.high_db_cm*self.L/10/(40*J))
        self.mux=10**(-d.native_mux_lap_db/20);self.highmux=10**(-d.high_mode_delivery_db/40)
        self.port=10**(-d.port_db/40);self.scale=math.sqrt(2*HPJ*d.bright)
        self.gs=np.full(2,math.log(10)*(d.gain_db+d.trim_db)/10)
        self.ff=1<<(4*f-1).bit_length()
        depth=self.lo-(k-1)/2
        self.window=np.sin(.5*np.pi*np.clip((k/2+d.filter_guard_bins-abs(depth))/max(1.,d.filter_guard_bins),0.,1.))
        low_cold=self.lh**(2*J)*self.mux;power=np.array([self.ph**(2*z+1) for z in range(J)])
        G=sum(a*b for a,b in zip(self.G,power))*self.highmux
        mat=G[self.core,self.core,:,:]
        if row['modal_exposures']==2:mat=np.concatenate([mat,mat*np.array([1,-1,1,-1])[:,None]],axis=-1)
        self.cond=float(np.max(np.linalg.cond(mat)))
        if self.cond>1e6:raise ValueError('Singular fabricated coupling surface.')
        phase=np.tile(self.code,2);w=w*phase[:,None]*phase[None,:]
        blocks=w.reshape(2,k,2,k).transpose(1,3,0,2).reshape(k,k,4)
        sol=np.einsum('...ij,...j->...i',np.linalg.pinv(mat,rcond=1e-10),blocks)
        q=np.arange(2*k-1)[:,None];j=np.arange(k);i=q-j
        tab=np.where(((i>=0)&(i<k))[...,None],sol[i.clip(0,k-1),j,:],0)
        spec=np.fft.fft(tab,axis=1)/k
        self.mask=np.zeros((self.V,H,self.high_count),complex)
        for v in range(self.V):
            cols=slice((v//k)*H,(v//k+1)*H)
            self.mask[v,:,self.qcore]=spec[:,v%k,cols].T/(self.port**2*low_cold**self.V*10**(d.gain_db/20))
        self.ret=None
        self.hcold=self.ph**(2*J)*self.highmux**2
        self.ur=d.u_ret*10**(-d.return_db/20)
        self.slip=np.exp(-2j*np.pi*self.lo/k)
    def encode(self,x):
        a=np.zeros((2,self.f),complex);a[:,self.core]=self.scale*x.reshape(2,self.k)*self.code;return a
    def noise(self,shape):
        return (self.rng.normal(size=shape)+1j*self.rng.normal(size=shape))*self.scale/math.sqrt(4*self.d.bright)
    def run(self,inp):
        d=self.d;f=self.f;m=self.H;k=self.k
        s=np.ascontiguousarray(inp*self.port);i=np.zeros_like(s)
        if d.noise:i+=self.noise(i.shape)
        if self.ret is None:top=self.mask;incident=self.mask.copy()
        else:
            top=self.mask*(1-self.ur*self.hcold)
            incident=self.ur*self.ret*np.exp(1j*self.rng.normal(0,d.return_phase_rad,(self.V,m,1)))+top
        pp=np.sum(abs(top)**2)/(.25*(1-d.u_ret**2)) if d.u_ret else np.sum(abs(top)**2)/.25
        self.ret=np.empty_like(incident);before=after=0.
        for v in range(self.V):
            p=incident[v]*self.highmux
            before+=np.sum(abs(incident[v])**2)
            s*=self.mux**.5;i*=self.mux**.5
            z=np.concatenate([s.ravel(),i.ravel(),p.ravel()]);low=z[:4*f];high=z[4*f:]
            for g in self.G:
                low*=self.lh;high*=self.ph
                if prop(f,m,d.steps,g,z):raise MemoryError('Coupled propagator temporary storage')
                low*=self.lh;high*=self.ph
            s=z[:2*f].reshape(2,f)*self.mux**.5;i=z[2*f:4*f].reshape(2,f)*self.mux**.5
            if d.noise:
                sig=math.sqrt(1-(self.mux*self.lh**(2*d.slices))**2)
                s+=sig*self.noise(s.shape);i+=sig*self.noise(i.shape)
            self.ret[v]=high.reshape(m,-1)*self.highmux
            after+=np.sum(abs(self.ret[v])**2)
            if v+1<self.V:
                s*=self.slip*np.exp(1j*self.rng.normal(0,d.loss_phase_rad,(2,1)))
                i*=np.exp(1j*self.rng.normal(0,d.loss_phase_rad,(2,1)))
                if v+1==k and self.V==2*k:s[1]*=-1
        # Pulsed saturated gain evaluated on a complete periodic data word.
        src=np.zeros((2,self.ff),complex);src[:,self.lo%self.ff]=i*self.port
        y=np.fft.ifft(src,axis=-1)*self.ff
        quanta=abs(y)**2/(2*self.ff);acc=np.cumsum(quanta,axis=-1)
        if np.max(acc)>d.sat_pj*30:raise ValueError('Loaded nonlinear instability.')
        cap=d.sat_pj*np.log1p(np.exp(self.gs)[:,None]*np.expm1(acc/d.sat_pj))
        bins=np.diff(cap,axis=-1,prepend=0);gain=np.divide(bins,quanta,out=np.broadcast_to(np.exp(self.gs)[:,None],y.shape).copy(),where=quanta>1e-18)
        added=np.sum(cap[:,-1]-acc[:,-1])
        self.gs=math.log(10)*(d.gain_db+d.trim_db)/10*(1-d.retention)+d.retention*(self.gs-(cap[:,-1]-acc[:,-1])/d.sat_pj)
        fft=lambda a:np.fft.fft(a,axis=-1)[:,self.lo%self.ff]/self.ff*self.window
        clean=fft(y*np.sqrt(np.maximum(1,gain)));out=clean
        if d.noise:
            sig=np.sqrt(self.ff*np.maximum(0,gain-1)*(d.nsp-.5)/(2*d.bright))*self.scale
            out=clean+fft(sig*(self.rng.normal(size=y.shape)+1j*self.rng.normal(size=y.shape)))
        ase=2*HPJ*np.mean(gain-1)*d.nsp*np.sum(self.window**2)
        return out,clean,dict(pump_pj=pp,soa_pj=added/.121,ase_pj=ase/.121,total_high_return_over_incident=after/before)
