"""Finite native multimode combs, signal registers exchanged across a nearest-neighbour ring.

A rectangular native packet of T=1/FSR is duplicated ONCE to supply a guard.
The input multiplexed data *mode* is a physical waveguide and contains K
simultaneous contiguous teeth. M independent output registers accumulate all M
dense source blocks. P parallel branches implement different phase orders.
The idler and high-pump carry all time samples through photon-normalized RK4.
"""
from dataclasses import asdict, dataclass, replace
import argparse
import json
import math
from pathlib import Path
import sys
import numpy as np
from functools import lru_cache
from weak import ROOT, HPJ, layout

ARCHIVE=ROOT/'results/monarch-8x8-1h/system'
sys.path.insert(0,str(ARCHIVE))
from packet import propagate
from wrappers import rotation

@dataclass(frozen=True)
class Config:
    modes:int=4
    teeth:int=16
    parallel:int=2
    gain_db:float=28.5
    trim_db:float=.24
    cap_db:float=30.
    bright:float=180000.
    slope:float=.032
    soa_henry_alpha:float=0.
    material_exterior_floor:float=0.
    material_inverse_penalty:float=0.
    inverse_post_gate_ps:float=0.
    inverse_post_margin_ps:float=0.
    inverse_post_loss_db:float=0.
    inverse_post_extinction_db:float=30.
    reads:int=96
    port_db:float=1.4
    lap_db:float=.15
    idler_lap_db:float=.15
    exchange_db:float=.20
    exchange_idler_db:float=.00
    pump_lap_db:float=1.08
    u_ret:float=.84
    nsp:float=1.
    sat_pj:float=30.
    ret_jitter:float=.01
    lap_jitter:float=.006
    delay_jitter_fs:float=3.
    isolation_db:float=46.
    facet_offset:float=.4
    facet_jitter:float=.015
    residual_db:float=50.
    leak_comp:float=1.
    edge_ps:float=1.5
    shift_center:float=.50
    belt:str='copy'
    slot_ps:float=200.
    exchange_slots:int=1
    route:str='block'
    link_db:float=.03
    active_db:float=0.
    bypass_db:float=.025
    signal_tap:float=1.
    idler_tap:float=1.
    bypass_jitter:float=.003
    spacing_ghz:float=25.
    gate_mm:float=4.
    pitch_mm:float=.035
    samples_per_tooth:int=6
    min_samples:int=64
    steps:int=3
    vacuum:bool=True
    noise:bool=True
    walk_ps:float=0.
    idler_walk_ps:float=0.
    slices:int=1
    terminal_pad:float=2.
    terminal_roll:float=2.
    qpm_comp:bool=True
    guard_fit:float=.0
    terminal_fit:float=.0
    filter_reg:float=.10
    spill_reg:float=.10
    code:str='flat'
    soa_group:int=1
    tdm_gap_ps:float=80.
    tdm_loss_db:float=.15
    tdm_extinction_db:float=35.
    tdm_comp:float=1.
    pack_vectors:int=1
    pack_pattern:str='burst'
    model_fit:str='none'
    fit_strength:float=.85
    fit_target_db:float=.15
    fit_rounds:int=1
    fit_samples:int=12
    fit_group_teeth:int=8
    common_bus:str='none'
    tree_layer_db:float=.025
    tree_jitter:float=.003
    guard_device:str='active'
    read_gate_ps:float=0.
    read_margin_ps:float=0.
    read_extinction_db:float=42.
    mid_gain_db:float=0.
    mid_bypass_db:float=.04
    mid_insert_db:float=.8
    mid_nsp:float=1.6
    fresh_matrices:bool=False
    slow_phase_rad:float=0.
    slow_delay_fs:float=0.
    drift_memory:float=.9
    return_phase_bias:float=0.
    ppln_mm:float=5.
    return_gdd_ps2:float=0.
    return_delay_error_ps:float=0.
    fit_return_carrier:bool=True
    signal_gdd_ps2:float=0.
    idler_gdd_ps2:float=0.
    gdd_program:bool=True
    exterior_regularization:float=0.
    paired_return:bool=False
    dual_mode_tree:bool=False
    dual_delay_mm:float=0.
    tree_modal_imbalance_db:float=.5
    calibrate_tree_split:bool=True
    return_mode_xt_db:float=46.
    return_mode_jitter_rad:float=.0005
    swap_mode_gdd:bool=False
    fractional_flight:bool=False
    weight_cartesian_bits:int=0
    weight_phase_bits:int=0
    weight_tooth_gain_rms:float=0.
    weight_tooth_phase_rms:float=0.
    temporal_rotor:bool=False
    rotor_step:int=0
    rotor_edge_ps:float=1.5
    rotor_extinction_db:float=40.
    rotor_pair_db:float=.20
    rotor_arm_jitter:float=.003
    pump_launch_jitter_fs:float=0.
    pump_return_jitter_fs:float=0.
    rail_delay_correlation:float=0.
    irregular_tree:bool=False

def native_weights(rng,n,kind):
    if kind=='identity':return np.eye(n)
    if kind=='orthogonal':return np.linalg.qr(rng.normal(size=(n,n)))[0]
    if kind=='permutation':return np.eye(n)[rng.permutation(n)]*rng.choice([-1.,1.],size=(n,1))
    if kind=='aligned':return np.ones((n,n))/np.sqrt(n)
    if kind=='unit-aligned':return np.ones((n,n))/n
    if kind=='near-null':return np.eye(n)-.99*np.ones((n,n))/n
    if kind=='unit-rank-one':return np.outer(rng.choice([-1.,1.],n),rng.choice([-1.,1.],n))/n
    if kind=='householder':
        u=np.ones(n)/np.sqrt(n)
        return np.eye(n)-2*np.outer(u,u)
    w=rng.normal(size=(n,n))
    if kind=='operator-normal':return w/np.linalg.norm(w,ord=2)
    return w/np.linalg.norm(w,axis=1,keepdims=True)

@lru_cache(maxsize=3)
def terminal_inverse(k,fs,pad,roll,regularization,spill,material=None,postgate=None):
    """Restricted multi-carrier inverse of the finite output band selector."""
    f=np.fft.fftfreq(3*fs,1/fs);mid=(k-1)/2
    h=np.sin(np.pi/2*np.clip((mid+pad+roll-np.abs(f-mid))/roll,0,1))
    bins=np.arange(1-k,2*k-1)
    basis=np.zeros((3*fs,len(bins)),complex)
    basis[fs:2*fs]=np.exp(2j*np.pi*np.outer(np.arange(fs)/fs,bins))
    filtered=np.fft.ifft(np.fft.fft(basis,axis=0)*h[:,None],axis=0)
    if postgate is not None:
        edge,margin,loss,ext=postgate;t=np.arange(3*fs)/fs-1
        w=np.sin(rotation(t+margin,edge))*np.cos(rotation(t-1-margin,edge))
        filtered*=10**(-loss/20)*(w+1j*10**(-ext/20)*np.sqrt(np.maximum(0.,1-w*w)))[:,None]
    target=basis[:,k-1:2*k-1]
    weights=np.full(3*fs,spill);weights[fs:2*fs]=1.
    normal=filtered.conj().T@(weights[:,None]*filtered)/fs
    cross=filtered.conj().T@(weights[:,None]*target)/fs
    size=2*k-1
    normal+=regularization*np.eye(len(normal))
    cross[k-1:2*k-1]+=regularization*np.eye(k)
    if material is not None:
        pw,iw,cut,penalty=material
        out=np.zeros((k,size,k),np.complex64)
        for j in range(k):
            ii=np.arange(size)-j
            h=np.sinc((j-mid)*pw+(ii-mid)*(pw-iw))
            allowed=((ii>=0)&(ii<k))|(abs(h)>=cut)
            pos=np.flatnonzero(allowed);idx=pos+k-1-j
            # Exclude unavailable exterior idlers and penalize the physical
            # pump amplitude needed to create each retained output field.
            gram=normal[np.ix_(idx,idx)].copy()
            gram.flat[::len(idx)+1]+=penalty/np.maximum(1e-9,h[pos]**2)
            out[j,pos]=np.linalg.solve(gram,cross[idx])
        return out
    lo=k-1;window=slice(lo,lo+size)
    B=np.linalg.inv(normal[window,window])
    X=B@cross[window]
    maps=np.empty((k,size,k),np.complex64)
    maps[0]=X
    for j in range(1,k):
        # The next physical pump aperture drops its last carrier and adds a
        # carrier at the lower edge. Schur complements update the same
        # regularized solve that a fresh dense inversion would perform.
        right=B[:-1,-1]/B[-1,-1]
        Bs=B[:-1,:-1]-right[:,None]*B[-1,:-1]
        Xs=X[:-1]-right[:,None]*X[-1]
        lo-=1;v=normal[lo+1:lo+size,lo];u=Bs@v
        pivot=normal[lo,lo]-np.vdot(v,u)
        if pivot.real<=0:raise ArithmeticError('Nonpositive output-filter inverse pivot')
        row=(cross[lo]-v.conj()@Xs)/pivot
        X[0]=row;X[1:]=Xs-u[:,None]*row
        B[0,0]=1/pivot;B[1:,0]=-u/pivot;B[0,1:]=-u.conj()/pivot
        B[1:,1:]=Bs+u[:,None]*u.conj()/pivot
        maps[j]=X
    return maps


class Ring:
    def __init__(self,c,seed):
        self.c=c
        m,k,p=self.m,self.k,self.p=c.modes,c.teeth,c.parallel
        if k%p or not(m>=1 and k>=2 and p>=1):raise ValueError('K must be divisible by the positive branch count')
        self.V=m*k//p;self.n=m*k
        divisor=k*m if c.route=='travel' and not c.fractional_flight else k
        self.fs=fs=divisor*math.ceil(max(c.samples_per_tooth*k,c.min_samples)/divisor)
        # Working aperture -1T..2T supports the entire reference and shifted guard.
        self.f=np.fft.fftfreq(3*fs,1/fs); self.sl=slice(fs,2*fs)
        self.t=np.arange(fs)/fs
        self.T=1000/c.spacing_ghz;self.speed=c.spacing_ghz/25
        self.norm=math.sqrt(c.slope*2*HPJ*c.bright*self.speed)
        self.port=10**(-c.port_db/40)
        self.gain=10**(c.gain_db/10)
        self.phase=np.exp(2j*np.pi*np.outer(np.arange(k),self.t))
        jj=np.arange(k); self.code=(np.exp(1j*np.pi*jj*jj/k) if c.code=='quadratic' else np.ones(k,complex))
        self.tech=np.random.default_rng(seed+123).uniform(0,2*np.pi,(1,m,p,1))
        srng=np.random.default_rng(seed+17011)
        self.line_factor=np.exp(srng.normal(-.5*c.weight_tooth_gain_rms**2,c.weight_tooth_gain_rms,(m,p,2*k-1))+
                                1j*srng.normal(0,c.weight_tooth_phase_rms,(m,p,2*k-1)))
        self.weight_rms=0.
        self.inner=k//p
        self.travel=c.route=='travel'
        self.serp=c.route=='serpentine'
        if self.serp and m%2:raise ValueError('Alternating fixed-delay sites require an even ring')
        self.slot=np.arange(self.V)%m if self.travel else np.arange(self.V)//self.inner
        self.q=np.arange(self.V)//m if self.travel else np.arange(self.V)%self.inner
        self.ds=10**(-c.lap_db/20)
        self.di=10**(-c.idler_lap_db/20)
        self.es=10**(-(c.link_db if self.travel else c.exchange_db)/20)
        self.ei=10**(-c.exchange_idler_db/20)
        self.u=c.u_ret
        self.return_field=10**(-c.pump_lap_db/20)
        self.return_kernel=None;self.loop_reference=None
        if c.return_gdd_ps2 or c.return_delay_error_ps:
            omega=2*np.pi*(self.f-(k-1))*c.spacing_ghz/1000.
            self.return_kernel=np.exp(-1j*(.5*c.return_gdd_ps2*omega**2+c.return_delay_error_ps*omega))
        self.loop_phase=1.;self.loop_overlap=1.
        # Each branch accesses the phase order b+Pq on a particular input.
        self.orders=(self.q[:,None]+np.arange(p)*self.inner if self.travel else self.q[:,None]*p+np.arange(p))
        # Choose one common relative offset per guide/transit with known
        # carrier phase. Positive shifts delay the signal relative to the idler.
        # Travel a fixed 1/(K M) tooth period extra per neighbour. Every M
        # hops contributes one complete Fourier order on a given matrix block.
        self.frac=self.slot*fs/(m*k) if self.travel else np.zeros(self.V)
        if not c.fractional_flight or not self.travel:self.frac=np.rint(self.frac).astype(int)
        self.shifts=np.rint(self.orders*fs/k).astype(int)+self.frac[:,None]
        self.site_orders=np.broadcast_to(self.orders[:,None,:],(self.V,m,p)).copy()
        if self.serp:
            self.site_orders[:,1::2,:]=((self.inner-1-self.q[:,None])*p+np.arange(p))[:,None,:]
        self.site_shifts=np.rint(self.site_orders*fs/k).astype(int)+self.frac[:,None,None]
        if c.common_bus not in ('none','signal','idler','both'):
            raise ValueError('Unknown shared-register arrangement')
        self.bus_s=c.common_bus in ('signal','both') and p>1
        self.bus_i=c.common_bus in ('idler','both') and p>1
        if (self.bus_s or self.bus_i) and p.bit_count()!=1 and not c.irregular_tree:
            raise ValueError('Shared-register trees require balanced binary branch counts')
        # The entrance splitter and terminal combiner belong to the ordinary
        # port ledger. Every interior encounter traverses two additional trees.
        # Unequal subtree sizes use fixed subtree-power ratios. The shorter
        # path is padded to the full insertion of ceil(log2(P)) layers.
        self.trees=10**(-2*c.tree_layer_db*math.ceil(math.log2(p))/20)
        delta=np.rint(self.shifts[0]-self.shifts[0,0]).astype(int)
        addr=np.arange(3*fs)[None,None,None,:]
        self.front=(addr+delta[None,None,:,None])%(3*fs)
        self.back=(addr-delta[None,None,:,None])%(3*fs)
        self.busphase=np.exp(2j*np.pi*delta[:,None,None]*np.arange(k)/fs)
        self.ws=self.wi=None
        if c.dual_mode_tree:
            rg=np.random.default_rng(seed+67971)
            def lanes():
                a=10**(rg.normal(0,c.tree_modal_imbalance_db,(1,m,p,1))/20)
                return a/np.sqrt(np.sum(abs(a)**2,axis=2,keepdims=True))
            self.ws=lanes();self.wi=lanes()
        edge=c.edge_ps/self.T
        self.early=np.cos(rotation(self.t-1,edge));self.late=np.sin(rotation(self.t,edge))
        if c.guard_device not in ('active','passive'):raise ValueError('Unknown guard realization')
        self.passive_guard=c.guard_device=='passive'
        self.guard_norm=.5 if self.passive_guard else 1/math.sqrt(2)
        full_t=np.arange(3*fs)/fs-1
        self.early_full=np.cos(rotation(full_t,edge));self.late_full=np.sin(rotation(full_t,edge))
        margin=c.read_margin_ps/self.T
        aperture=np.sin(rotation(full_t+margin,c.read_gate_ps/self.T))*np.cos(rotation(full_t-1-margin,c.read_gate_ps/self.T))
        floor=10**(-c.read_extinction_db/20)
        self.capture=aperture+1j*floor*np.sqrt(np.maximum(0,1-aperture**2))
        self.status=layout(asdict(c));self.issue_ns=self.status['issue_ns']
        d=np.abs(self.f-(k-1)/2)
        self.out_filter=np.sin(.5*np.pi*np.clip(((k-1)/2+c.terminal_pad+c.terminal_roll-d)/c.terminal_roll,0,1))
        self.mid=(k-1)/2
        omega=2*np.pi*(self.f-self.mid)*c.spacing_ghz/1000.
        self.pump_delay_omega=-2j*np.pi*(self.f-2*self.mid)*c.spacing_ghz*1e-6
        if abs(c.rail_delay_correlation)>1:raise ValueError('Rail delay correlation must lie in [-1,1]')
        self.gs=np.full(m,c.signal_gdd_ps2,dtype=float);self.gi=np.full(m,c.idler_gdd_ps2,dtype=float)
        if c.swap_mode_gdd:
            if not self.serp:raise ValueError('Alternating modal GDD requires fixed site orientation')
            self.gs[1::2]=c.idler_gdd_ps2;self.gi[1::2]=c.signal_gdd_ps2
        self.sphase=np.exp(-.5j*self.gs[:,None,None]*omega**2) if np.any(self.gs) else None
        self.iphase=np.exp(-.5j*self.gi[:,None,None]*omega**2) if np.any(self.gi) else None
        self.dispersive=None
        if (self.sphase is not None or self.iphase is not None) and c.gdd_program:
            from ring_dispersion import Compiler
            self.dispersive=Compiler(self)
        self.pwalk=(c.walk_ps*c.spacing_ghz/1000)
        self.iwalk=(c.idler_walk_ps*c.spacing_ghz/1000)
        self.carry=None
        self.carry_history=[None]*c.pack_vectors
        self.record_index=0
        self.drift_state={}
        if c.pack_vectors>1 and c.pack_pattern=='burst' and type(self) is Ring:
            raise ValueError('Use packed_replay for a burst calendar')
        # Static crosstalk is normalized, local and reciprocal. The guide uses
        # orthogonal signal/idler polarizations at the same native carrier band.
        self.av=10**(-c.isolation_db/20)
        self.at=math.sqrt(1-self.av*self.av)
        self.b1=self.av*np.exp(1j*self.tech)
        self.b2=-self.b1*np.exp(1j*c.facet_offset)
        if c.paired_return:
            if self.travel or (c.common_bus!='both' if c.dual_mode_tree else c.common_bus!='none'):
                raise ValueError('Dual-mode local returns require block visits and a matching private/shared arm bank')
            self.pair_angle=math.asin(10**(-c.return_mode_xt_db/20))
            self.pair_phase=np.exp(1j*np.random.default_rng(seed+14931).uniform(0,2*np.pi,(1,m,1 if c.dual_mode_tree else p,1)))
        self.active=10**(-c.active_db/20)
        self.bypass=10**(-c.bypass_db/20)
        self.ST=math.sqrt(c.signal_tap);self.SB=math.sqrt(1-c.signal_tap)
        self.IT=math.sqrt(c.idler_tap);self.IB=math.sqrt(1-c.idler_tap)
        self.cold_s=c.signal_tap*self.active+(1-c.signal_tap)*self.bypass
        self.cold_i=c.idler_tap*self.active+(1-c.idler_tap)*self.bypass
        self.tapped=(c.signal_tap<1 or c.idler_tap<1 or c.active_db>0.)
        self.midstage=None
        self.mid_visit=self.V//2-1
        if c.mid_gain_db>0:
            from midgain import Midstage
            self.midstage=Midstage(self)
            self.di*=10**(-c.mid_bypass_db/20)
        if c.walk_ps or c.idler_walk_ps:
            half=c.slices
            self.fi=np.exp(-1j*np.pi*(self.f-self.mid)*self.iwalk/half)
            self.fp=np.exp(-1j*np.pi*(self.f-2*self.mid)*self.pwalk/half)
            self.fi_end=self.fi**(1-half);self.fp_end=self.fp**(1-half)
            self.fi_between=self.fi**2;self.fp_between=self.fp**2
        self.basis_leak=None
        self.shared=None
        if c.soa_group>1:
            from serial_soa import SerialSOA
            self.shared=SerialSOA(self)
        self.rotor=None
        if c.temporal_rotor:
            from rotor import RotorBank
            self.rotor=RotorBank(self)

    def encode(self,x):
        nvec=len(x)
        y=np.zeros((nvec,self.m,3*self.fs),complex)
        y[...,self.sl]=(x.reshape(nvec,self.m,self.k)*self.code)@self.phase
        return y

    def decode(self,field):
        native=np.fft.fft(field[...,self.sl],axis=-1)[...,:self.k]/self.fs/self.code
        return native.reshape(len(field),self.n)

    def leakage(self):
        k,m,p=self.k,self.m,self.p;tone=np.arange(k)
        # Dimension order m,p,input-mode,j. In linear passive paths there is
        # no frequency translation. Track the full complex zero-pump routing.
        s=np.eye(m)[:,None,:,None]*np.exp(-2j*np.pi*self.site_shifts[0,:,:,None,None]*tone/self.fs)*self.code
        s*=self.port*self.guard_norm/np.sqrt(p);i=np.zeros_like(s)
        if self.ws is not None:s*=self.ws[0,:,:,None,:]*math.sqrt(p)
        for t in range(self.V):
            sa,ia=self.facet(self.ST*s,self.IT*i,self.b1[0,:,:,None,:])
            sa,ia=self.facet(sa,ia,self.b2[0,:,:,None,:])
            s=self.ST*self.active*sa+self.SB**2*self.bypass*s
            i=self.IT*self.active*ia+self.IB**2*self.bypass*i
            if t<self.V-1:
                if self.ws is not None:
                    ws=self.ws[0,:,:,None,:];wi=self.wi[0,:,:,None,:]
                    s=self.trees*(s*self.busphase*ws).sum(axis=1,keepdims=True)*ws*self.busphase.conj()
                    i=self.trees*(i*wi).sum(axis=1,keepdims=True)*wi
                else:
                    if self.bus_s:s=self.trees*np.mean(s*self.busphase,axis=1,keepdims=True)*self.busphase.conj()
                    if self.bus_i:i=np.broadcast_to(self.trees*i.mean(axis=1,keepdims=True),i.shape).copy()
                if self.midstage is not None and t==self.mid_visit:i*=self.midstage.field_factor
                hop=self.is_hop(t)
                if hop:s=np.roll(s,1,axis=0)
                previous=np.roll(self.site_shifts[t],1,axis=0) if hop else self.site_shifts[t]
                phase=np.exp(-2j*np.pi*(self.site_shifts[t+1]-previous)[:,:,None,None]*tone/self.fs)
                s*=phase*self.ds*(self.es if hop else 1.)
                i*=self.di*(self.ei if hop else 1.)
                fs=2*np.pi*(tone-self.mid)*self.c.spacing_ghz/1000.
                if self.sphase is not None:s*=np.exp(-.5j*self.gs[:,None,None,None]*fs**2)
                if self.iphase is not None:i*=np.exp(-.5j*self.gi[:,None,None,None]*fs**2)
                if self.c.paired_return and not hop:
                    b=self.pair_phase[0,:,:,None,:]*math.sin(self.pair_angle);a=math.cos(self.pair_angle)
                    if self.c.dual_mode_tree:
                        sm=(s*self.busphase*ws).sum(axis=1,keepdims=True);im=(i*wi).sum(axis=1,keepdims=True)
                        s+=((a-1)*sm-b.conj()*im)*ws*self.busphase.conj()
                        i+=((a-1)*im+b*sm)*wi
                    else:s,i=a*s-b.conj()*i,b*s+a*i
        if self.wi is not None:i=i*self.wi[0,:,:,None,:]*math.sqrt(p)
        out=i.sum(axis=1)*self.port*np.sqrt(self.gain/p)
        return out.transpose(0,2,1)/self.code[None,:,None]

    def is_hop(self,t):
        return self.m>1 and (self.travel or (t+1)%self.inner==0)

    def pair_response(self,i,j):
        return np.sinc((j-self.mid)*self.pwalk+(i-self.mid)*(self.pwalk-self.iwalk))

    def program(self,w):
        c=self.c;m,k,p=self.m,self.k,self.p
        w=w.reshape(m,k,m,k).astype(complex).copy()
        if self.shared is not None:w*=self.shared.program_factor[:,None,None,None]
        if c.leak_comp and (self.av>1e-8 or c.paired_return):
            leak=self.leakage()
            for j in range(k):w[:,j,:,j]-=c.leak_comp*leak[:,j,:]
        w*=self.code[None,:,None,None]/self.code.conj()[None,None,None,:]
        rr=np.arange(k);cc=np.arange(k);q=np.arange(2*k-1)
        i=q[:,None]-cc
        inside=(i>=0)&(i<k);on=i.clip(0,k-1)
        pm=self.pair_response(i,cc[None,:])
        material=None
        if c.material_exterior_floor>0 and c.terminal_fit:
            material=(self.pwalk,self.iwalk,c.material_exterior_floor,c.material_inverse_penalty)
            pm=np.where((~inside)&(abs(pm)<c.material_exterior_floor),1.,pm)
        if not c.terminal_fit:
            # Exterior idler amplitudes are exactly zero in the Fourier
            # program. No inverse is needed for their material response.
            pm=np.where(inside,pm,1.)
        if np.min(np.abs(pm))<.05:raise ValueError('A programmed nonlinear coefficient is effectively singular')
        if not c.qpm_comp:pm=np.ones((1,1))
        post=(c.inverse_post_gate_ps/self.T,c.inverse_post_margin_ps/self.T,c.inverse_post_loss_db,c.inverse_post_extinction_db) if c.inverse_post_gate_ps>0 else None
        inv=(terminal_inverse(k,self.fs,c.terminal_pad,c.terminal_roll,c.filter_reg,c.spill_reg,material,post) if c.terminal_fit else None)
        self.mask=[]; self.mask_scale=0.;block_program={}
        for t in range(self.V):
            block=self.slot[t];branches=self.site_orders[t];out=np.arange(m)
            if block not in block_program:
                source=(out-block)%m
                target=w[out,:,source,:]
                shifted=np.where(inside,target[:,on,cc],0)
                if inv is not None:
                    # Restrict the finite-window inverse to the 2K-1 supplied
                    # pump teeth. Extra output carriers are part of the fit.
                    equalized=np.einsum('jqr,mrj->mqj',inv,target,optimize=True)
                    shifted=(1-c.terminal_fit)*shifted+c.terminal_fit*equalized
                shifted=shifted/pm
                if self.travel:shifted*=np.exp(-2j*np.pi*self.frac[t]*cc/self.fs)
                block_program[block]=(shifted if self.dispersive is not None else np.fft.fft(shifted,axis=-1)/k)
            if self.dispersive is not None:coeff=self.dispersive.masks(block_program[block],t)
            else:coeff=np.take_along_axis(block_program[block],branches[:,None,:],axis=-1).transpose(0,2,1)
            exchanges=(t if m>1 else 0) if self.travel else block
            future_exchanges=(self.V-1-t if m>1 else 0) if self.travel else m-1-block
            sc=(self.ds*self.cold_s*(self.trees if self.bus_s else 1.))**t*self.es**exchanges
            ic=(self.di*self.cold_i*(self.trees if self.bus_i else 1.))**(self.V-1-t)*self.ei**future_exchanges
            if self.midstage is not None and t<=self.mid_visit:ic*=self.midstage.field_factor
            fac=p/(self.port**2*sc*ic*self.guard_norm*np.sqrt(self.gain)*self.ST*self.IT*self.active)
            if self.ws is not None and c.calibrate_tree_split:coeff=coeff/(p*self.ws[0]*self.wi[0])
            ps=np.zeros((m,p,self.fs),complex);ps[:,:,:2*k-1]=fac*coeff
            wave=np.fft.ifft(ps)*self.fs
            if c.guard_fit and not self.passive_guard:
                seam=self.t[None,None,:]-self.site_shifts[t,:,:,None]/self.fs
                through=np.where(seam<0,np.cos(rotation(seam,c.edge_ps/self.T)),np.sin(rotation(seam,c.edge_ps/self.T)))
                # Only the 2K-1 supported input pump teeth enter the device.
                comp=np.fft.fft(wave*((1-c.guard_fit)+c.guard_fit/through))
                comp[...,2*k-1:]=0.
                wave=np.fft.ifft(comp)
            a=np.zeros((m,p,3*self.fs),complex);a[:,:,self.sl]=wave
            self.mask.append(a)
            self.mask_scale=max(self.mask_scale,np.max(abs(a)))
        self.weight_rms=0.
        if c.weight_cartesian_bits or c.weight_phase_bits or c.weight_tooth_gain_rms or c.weight_tooth_phase_rms:
            self.apply_source_precision()
        self.loop_reference=None;self.loop_overlap=1.
        if self.return_kernel is not None:
            corr=np.zeros((m,p),complex);norm=np.zeros((m,p))
            for a in self.mask:
                spec=np.fft.fft(a,axis=-1);power=abs(spec)**2
                corr+=np.sum(power*self.return_kernel,axis=-1);norm+=np.sum(power,axis=-1)
            self.loop_phase=(np.exp(-1j*np.angle(corr))[...,None] if c.fit_return_carrier else 1.)
            self.loop_overlap=float(np.sum(abs(corr))/max(1e-20,np.sum(norm)))

    def apply_source_precision(self):
        c=self.c;fs=self.fs;Q=2*self.k-1
        spectra=np.stack([np.fft.fft(a[...,self.sl],axis=-1)[...,:Q]/fs for a in self.mask])
        y=spectra.copy()
        if c.weight_cartesian_bits:
            if not 2<=c.weight_cartesian_bits<=24:raise ValueError('Use 2–24 signed Cartesian source bits')
            full=np.maximum(abs(y.real),abs(y.imag)).max(axis=(0,3),keepdims=True)
            step=np.maximum(full/(2**(c.weight_cartesian_bits-1)-1),1e-30)
            y=(np.rint(y.real/step)+1j*np.rint(y.imag/step))*step
        if c.weight_phase_bits:
            step=2*np.pi/(2**c.weight_phase_bits)
            y=abs(y)*np.exp(1j*step*np.rint(np.angle(y)/step))
        y*=self.line_factor
        self.weight_rms=float(np.linalg.norm(y-spectra)/max(1e-30,np.linalg.norm(spectra)))
        self.mask_scale=0.
        for t,a in enumerate(self.mask):
            a[...,self.sl]=np.fft.ifft(y[t],n=fs,axis=-1)*fs
            self.mask_scale=max(self.mask_scale,float(np.max(abs(a))))

    def facet(self,s,i,b):
        return self.at*s-b.conj()*i,b*s+self.at*i

    @staticmethod
    def advance(z,mult):
        return np.fft.ifft(np.fft.fft(z,axis=-1)*mult,axis=-1)

    def pump_return(self,field):
        if self.return_kernel is None:return field
        return self.loop_phase*self.advance(field,self.return_kernel)

    def projected(self,field,signal):
        if self.ws is not None:
            if not signal:return (field*self.wi).sum(axis=2,keepdims=True)*self.wi
            a=np.take_along_axis(field,self.front,axis=-1)
            return np.take_along_axis((a*self.ws).sum(axis=2,keepdims=True)*self.ws,self.back,axis=-1)
        if not signal:return field.mean(axis=2,keepdims=True)
        common=np.take_along_axis(field,self.front,axis=-1).mean(axis=2,keepdims=True)
        return np.take_along_axis(common,self.back,axis=-1)

    def shared_register(self,field,signal,vac,rng,training):
        if not training and self.c.tree_jitter:
            field=field*np.exp(1j*rng.normal(0,self.c.tree_jitter,(*field.shape[:-1],1)))
        result=self.trees*self.projected(field,signal)
        if self.c.vacuum and not training:
            v=vac()
            result=result+v+(math.sqrt(1-self.trees**2)-1)*self.projected(v,signal)
        return np.broadcast_to(result,field.shape).copy()

    def systematic(self,key,shape,sigma,rng,training):
        if training or not sigma:return 0.
        fresh=rng.normal(0,sigma,shape);rho=self.c.drift_memory
        if not 0<=rho<1:raise ValueError('Drift correlation must lie in [0,1)')
        old=self.drift_state.get(key)
        value=fresh if old is None else rho*old+math.sqrt(1-rho*rho)*fresh
        self.drift_state[key]=value
        return value

    def evolve(self,s,i,p):
        c=self.c
        if not (c.walk_ps or c.idler_walk_ps):
            propagate(s.size,s,i,p,c.steps)
            return
        ni=c.slices
        # Adjacent spectral translations commute. Joining two neighboring
        # half-steps removes redundant FFT pairs without changing the
        # centered finite-guide, input- and output-time reference.
        if ni>1 and c.idler_walk_ps:i[:]=self.advance(i,self.fi_end)
        if ni>1 and c.walk_ps:p[:]=self.advance(p,self.fp_end)
        for j in range(ni):
            s/=ni;i/=ni;p/=ni
            propagate(s.size,s,i,p,max(1,c.steps//ni))
            s*=ni;i*=ni;p*=ni
            if j+1<ni:
                if c.idler_walk_ps:i[:]=self.advance(i,self.fi_between)
                if c.walk_ps:p[:]=self.advance(p,self.fp_between)
        if ni>1 and c.idler_walk_ps:i[:]=self.advance(i,self.fi_end)
        if ni>1 and c.walk_ps:p[:]=self.advance(p,self.fp_end)

    def flow(self,field,rng,returns=None,training=False):
        trajectory=self.trajectory(field,rng,returns,training)
        while True:
            try:s,i,pump=next(trajectory)
            except StopIteration as end:return end.value
            self.evolve(s,i,pump)

    def trajectory(self,field,rng,returns=None,training=False):
        # An ordinary ring evolves one signal/idler/pump trio. A shared
        # multi-mode guide can synchronize two of these trajectories and
        # evolve their common idler and both pump modes in one physical step.
        c=self.c;m,p,fs=self.m,self.p,self.fs
        multiclock=c.pack_vectors>1 and c.pack_pattern=='uniform'
        if multiclock and not training:
            self.carry=self.carry_history[self.record_index%c.pack_vectors]
        streams=len(field);pay=field[...,self.sl]
        sig_shape=(streams,m,1 if self.bus_s else p,1)
        idl_shape=(streams,m,1 if self.bus_i else p,1)
        ps_slow=self.systematic('signal-phase',sig_shape,c.slow_phase_rad,rng,training)
        pi_slow=self.systematic('idler-phase',idl_shape,c.slow_phase_rad,rng,training)
        ds_slow=self.systematic('signal-delay',sig_shape,c.slow_delay_fs*c.spacing_ghz*1e-6,rng,training)
        di_slow=self.systematic('idler-delay',idl_shape,c.slow_delay_fs*c.spacing_ghz*1e-6,rng,training)
        duplicated=np.zeros((streams,m,3*fs),complex)
        if c.read_gate_ps:
            captured=field*self.capture
            short=np.zeros_like(captured)
            short[...,:2*fs]=captured[...,fs:]
            duplicated=(short+captured if self.passive_guard else short*self.early_full+captured*self.late_full)
        else:
            duplicated[...,:fs]=pay*(1. if self.passive_guard else self.early)
            duplicated[...,fs:2*fs]=pay*(1. if self.passive_guard else self.late)
        duplicated*=self.norm*self.port*self.guard_norm/np.sqrt(p)
        if self.serp:
            index=(np.arange(3*fs)[None,None,None,:]-self.site_shifts[0][None,:,:,None])%(3*fs)
            s=np.take_along_axis(duplicated[:,:,None,:],index,axis=-1)
        else:s=np.stack([np.roll(duplicated,int(round(sh)),axis=-1) for sh in self.shifts[0]],axis=2)
        if self.rotor is not None:s=self.rotor.input(field,rng,training)
        if self.ws is not None:s*=self.ws*math.sqrt(p)
        def vac():
            scale=self.norm*math.sqrt(fs/(4*c.bright))
            return scale*(rng.normal(size=s.shape)+1j*rng.normal(size=s.shape))
        if c.vacuum and not training:s+=vac();i=vac()
        else:i=np.zeros_like(s)
        if self.carry is not None and not training:
            eps=10**(-c.residual_db/20)
            s+=eps*self.carry[0];i+=eps*self.carry[1]
        ret=[]; drive=inc=res=0.;mid_work=mid_ase=0.
        if returns is not None and self.loop_reference is None:
            self.loop_reference=([self.pump_return(v) for v in self.pmean] if self.return_kernel is not None else self.pmean)
        for t,mask in enumerate(self.mask):
            correction=mask if returns is None else mask-self.u*self.return_field*self.loop_reference[t]
            e=correction if c.reads==1 else correction/math.sqrt(1-self.u**2)
            drive+=np.vdot(e,e).real/fs
            inj=correction
            if not training and c.pump_launch_jitter_fs:
                dt=rng.normal(0,c.pump_launch_jitter_fs,(streams,m,p,1))
                inj=self.advance(correction[None,...],np.exp(self.pump_delay_omega*dt))
            if returns is None:
                pump=np.broadcast_to(inj,(streams,*mask.shape)).copy()
            else:
                phase=np.exp(1j*(c.return_phase_bias+rng.normal(0,c.ret_jitter,(streams,m,p,1))))
                resident=self.pump_return(returns[t])
                if not training and c.pump_return_jitter_fs:
                    dt=rng.normal(0,c.pump_return_jitter_fs,(streams,m,p,1))
                    resident=self.advance(resident,np.exp(self.pump_delay_omega*dt))
                pump=self.u*self.return_field*resident*phase+inj
            inc+=np.vdot(pump,pump).real/fs/streams
            if self.tapped:
                # The vacuum on the unused input of each tap appears with
                # opposite sign on the bypass (same optical beamsplitter).
                v1=vac() if c.vacuum and not training and self.SB else 0.
                v2=vac() if c.vacuum and not training and self.IB else 0.
                bypass_s=self.SB*s-self.ST*v1;bypass_i=self.IB*i-self.IT*v2
                s=self.ST*s+self.SB*v1;i=self.IT*i+self.IB*v2
            s,i=self.facet(s,i,self.b1)
            s=np.ascontiguousarray(s);i=np.ascontiguousarray(i);pump=np.ascontiguousarray(pump)
            yield s,i,pump
            phase=1. if training else np.exp(1j*rng.normal(0,c.facet_jitter,(streams,m,p,1)))
            s,i=self.facet(s,i,self.b2*phase)
            if self.tapped:
                ps=pi=1.
                if not training and c.bypass_jitter and (self.SB or self.IB):
                    ps=np.exp(1j*rng.normal(0,c.bypass_jitter,(streams,m,p,1)))
                    pi=np.exp(1j*rng.normal(0,c.bypass_jitter,(streams,m,p,1)))
                s=self.ST*self.active*s+self.SB*self.bypass*ps*bypass_s
                i=self.IT*self.active*i+self.IB*self.bypass*pi*bypass_i
                if c.vacuum and not training:
                    s+=math.sqrt(max(0,1-c.signal_tap*self.active**2-(1-c.signal_tap)*self.bypass**2))*vac()
                    i+=math.sqrt(max(0,1-c.idler_tap*self.active**2-(1-c.idler_tap)*self.bypass**2))*vac()
            res+=np.vdot(pump,pump).real/fs/streams
            ret.append(pump.mean(axis=0) if training else pump)
            if t<self.V-1:
                if self.bus_s:s=self.shared_register(s,True,vac,rng,training)
                if self.bus_i:i=self.shared_register(i,False,vac,rng,training)
                if self.midstage is not None and t==self.mid_visit:
                    i,mid_work,mid_ase=self.midstage.apply(i,rng,training)
                hop=self.is_hop(t)
                if hop:s=np.roll(s,1,axis=1)
                if self.rotor is not None:s=self.rotor.shift(s,vac,rng,training)
                elif self.serp:
                    previous=np.roll(self.site_shifts[t],1,axis=0) if hop else self.site_shifts[t]
                    delta=self.site_shifts[t+1]-previous
                    index=(np.arange(3*fs)[None,None,None,:]-delta[None,:,:,None])%(3*fs)
                    s=np.take_along_axis(s,index,axis=-1)
                else:
                    distance=self.shifts[t+1,0]-self.shifts[t,0]
                    if abs(distance-round(distance))<1e-10:s=np.roll(s,int(round(distance)),axis=-1)
                    else:s=self.advance(s,np.exp(-2j*np.pi*self.f*distance/fs))
                s*=self.ds*(self.es if hop else 1.)
                i*=self.di*(self.ei if hop else 1.)
                if self.sphase is not None:s=self.advance(s,self.sphase)
                if self.iphase is not None:i=self.advance(i,self.iphase)
                if c.paired_return and not hop:
                    angle=(self.pair_angle if training else self.pair_angle+
                           rng.normal(0,c.return_mode_jitter_rad,(streams,m,1 if c.dual_mode_tree else p,1)))
                    b=self.pair_phase*np.sin(angle);a=np.cos(angle)
                    if c.dual_mode_tree:
                        sm=(np.take_along_axis(s,self.front,axis=-1)*self.ws).sum(axis=2,keepdims=True)
                        im=(i*self.wi).sum(axis=2,keepdims=True)
                        s+=np.take_along_axis(((a-1)*sm-b.conj()*im)*self.ws,self.back,axis=-1)
                        i+=((a-1)*im+b*sm)*self.wi
                    else:s,i=a*s-b.conj()*i,b*s+a*i
                if not training:
                    if c.delay_jitter_fs or c.slow_delay_fs:
                        scale=c.delay_jitter_fs*self.c.spacing_ghz*1e-6
                        om=-2j*np.pi*(self.f-self.mid)
                        rs=rng.normal(0,scale,sig_shape);ri=rng.normal(0,scale,idl_shape)
                        if c.rail_delay_correlation:
                            rho=c.rail_delay_correlation
                            common=rng.normal(0,scale*math.sqrt(abs(rho)),(streams,m,1,1))
                            rs=math.sqrt(1-abs(rho))*rs+common
                            ri=math.sqrt(1-abs(rho))*ri+math.copysign(1.,rho)*common
                        s=self.advance(s,np.exp(om*(ds_slow+rs)))
                        i=self.advance(i,np.exp(om*(di_slow+ri)))
                    s*=np.exp(1j*(ps_slow+rng.normal(0,c.lap_jitter,sig_shape)))
                    i*=np.exp(1j*(pi_slow+rng.normal(0,c.lap_jitter,idl_shape)))
                    if c.vacuum:
                        s+=math.sqrt(1-(self.ds*(self.es if hop else 1.))**2)*vac()
                        i+=math.sqrt(1-(self.di*(self.ei if hop else 1.))**2)*vac()
        if not training:
            self.carry=(np.roll(s,1,axis=1) if m>1 else s,i)
            if multiclock:
                self.carry_history[self.record_index%c.pack_vectors]=self.carry
                self.record_index+=1
        if self.wi is not None:i=i*self.wi*math.sqrt(p)
        out=i.sum(axis=2)*self.port/(self.norm*math.sqrt(p))
        # A physical end-of-vector dump aperture rejects out-of-slot bands.
        if c.read_gate_ps:out*=self.capture
        else:out[...,:fs]=0.;out[...,2*fs:]=0.
        return out,ret,dict(pump_pj=drive/(self.c.slope*.25*self.speed),depletion=(inc-res)/max(1e-24,inc),
                            mid_soa_pj=mid_work,mid_ase_pj=mid_ase)

    def amplify(self,pre,state,rng):
        if self.shared is not None:return self.shared.amplify(self,pre,state,rng)
        c=self.c
        gain=np.exp(state[...,None]);en=abs(pre)**2*c.bright*HPJ/self.fs
        acc=np.cumsum(en,axis=-1);att=acc/c.sat_pj
        if max(float(np.nanmax(att)),0)>100:return None,None,None,None,None
        out=c.sat_pj*np.log1p(gain*np.expm1(att))
        ge=np.maximum(1.,np.divide(np.diff(out,axis=-1,prepend=0.),en,out=np.broadcast_to(gain,en.shape).copy(),where=en>1e-16))
        delta=out[...,-1]-acc[...,-1];available=math.log(10)/10*min(c.cap_db,c.gain_db+c.trim_db)
        state=available+(state-delta/c.sat_pj-available)*.35**(self.issue_ns/1.2)
        field_gain=np.sqrt(ge)
        if c.soa_henry_alpha:
            # A fixed optical phase trim removes the nominal unsaturated
            # phase. Carrier-induced gain changes still chirp the outgoing
            # native packet, including correlations across all comb teeth.
            field_gain=field_gain*np.exp(-.5j*c.soa_henry_alpha*(np.log(ge)-available))
        clean=self.advance(pre*field_gain,self.out_filter)
        y=clean
        if c.noise:
            nsp=c.nsp-.5 if c.vacuum else c.nsp
            sigma=np.sqrt(self.fs*nsp*(ge-1)/(2*c.bright))
            z=sigma*(rng.normal(size=pre.shape)+1j*rng.normal(size=pre.shape))
            y=y+self.advance(z,self.out_filter)
        ase=HPJ*np.mean(ge[...,self.sl]-1)*c.nsp*np.sum(self.out_filter**2)/3*self.m
        return y,clean,state,delta.sum(axis=1).mean()/.121,ase/.121

def replay(c,seed=71031,calls=12,streams=2,kind='dense',engine=Ring,*,depth=2):
    rng=np.random.default_rng(seed);n=c.modes*c.teeth
    weight_rng=np.random.default_rng(seed+53187)
    if c.fresh_matrices and c.reads!=1:raise ValueError('Independent matrices on every vector require a direct pump')
    if depth<1:raise ValueError('At least one optical matrix stage is required')
    stages=[];weights=[];states=[];returns=[None]*depth
    for h in range(depth):
        r=engine(c,seed+811*h);w=native_weights(rng,n,kind)
        r.program(w);weights.append(w)
        if c.model_fit!='none':
            from fit import adjust_program
            adjust_program(r,w,seed+8023+h*31)
        train=r.encode(rng.uniform(-math.sqrt(3),math.sqrt(3),(4,n)))
        _,r.pmean,_=r.flow(train,rng,training=True)
        stages.append(r)
        states.append(np.full((streams,c.modes),math.log(10)*min(c.cap_db,c.gain_db+c.trim_db)/10))
    records=[[] for _ in range(depth)]
    for j in range(calls):
        if c.fresh_matrices and j:
            for h,r in enumerate(stages):
                w=native_weights(weight_rng,n,kind);weights[h]=w;r.program(w)
                if c.model_fit!='none':
                    from fit import adjust_program
                    adjust_program(r,w,seed+8023+h*31+431*j)
        x=rng.uniform(-math.sqrt(3),math.sqrt(3),(streams,n))
        if kind in ('householder','aligned','unit-aligned','near-null'):x=np.ones((streams,n))
        field=stages[0].encode(x);truth=x
        for h,(r,w) in enumerate(zip(stages,weights)):
            inp=r.decode(field)
            local=r.encode(inp.conj()@w.T)
            truth=truth@w.T; target=r.encode(truth)
            pre,ret,stat=r.flow(field,rng,returns[h])
            if c.reads>1:returns[h]=ret
            y,clean,states[h],amp,ase=r.amplify(pre,states[h],rng)
            if y is None or not np.isfinite(y).all():
                return dict(failed='loaded numerical overflow',config=asdict(c),seed=seed,kind=kind)
            field=y
            obs=y[...,r.sl];tgt=target[...,r.sl];cl=clean[...,r.sl];loc=local[...,r.sl]
            num=np.sum(abs(obs-tgt)**2);den=np.sum(abs(tgt)**2);nat=r.decode(y)
            per_vector=np.sqrt(np.sum(abs(obs-tgt)**2,axis=(1,2))/np.maximum(1e-30,np.sum(abs(tgt)**2,axis=(1,2))))
            # Local gain of the currently loaded stage on the physical incoming
            # quadrature, apart from the independent next-stage target noise.
            def proj(reference):
                deno=np.maximum(1e-20,np.sum(abs(reference)**2,axis=(1,2)))
                return 20*np.log10(np.maximum(1e-12,abs(np.sum(cl*reference.conj(),axis=(1,2)))/deno))
            records[h].append(dict(pump=stat['pump_pj'],depl=stat['depletion'],amp=amp,ase=ase,
                                    mid=stat.get('mid_soa_pj',0.),mase=stat.get('mid_ase_pj',0.),
                                    num=num,den=den,native_num=np.sum(abs(nat.reshape(streams,n)-truth)**2),native_den=np.sum(abs(truth)**2),
                                    native_per=np.sum(abs(nat.reshape(streams,n)-truth)**2,axis=0),truth_per=np.sum(abs(truth)**2,axis=0),
                                    outside=np.sum(abs(field[...,:r.fs])**2)+np.sum(abs(field[...,2*r.fs:])**2),
                                    outside_clean=np.sum(abs(clean[...,:r.fs])**2)+np.sum(abs(clean[...,2*r.fs:])**2),
                                    vector_rms=per_vector,local_gains=proj(loc),
                                    min_gain=float(np.min(proj(tgt))),min_local=float(np.min(proj(loc))),
                                    mean_gain=float(np.mean(proj(tgt))),spill=(np.sum(abs(clean)**2)-np.sum(abs(cl)**2))/max(1e-20,np.sum(abs(clean)**2))))
        if j==0 or (j+1)%8==0:
            from residence_progress import report
            report(j+1,calls,records,seed)
    stages_out=[];windows=[]
    for rr,r in zip(records,stages):
        R=c.reads;pf=(rr[0]['pump']*(1-c.u_ret**2) if R>1 else np.mean([a['pump'] for a in rr]))
        pump=pf if R==1 else (rr[0]['pump']+(R-1)*np.mean([a['pump'] for a in rr[1:]]))/R
        amp=np.mean([a['amp'] for a in rr]);ase=np.mean([a['ase'] for a in rr])
        mid=np.mean([a['mid'] for a in rr]);mase=np.mean([a['mase'] for a in rr])
        cost=pump+amp+ase+mid+mase
        stages_out.append(dict(pump_pj=pump,soa_pj=amp,ase_pj=ase,pj_vector=cost,
                mid_soa_pj=mid,mid_ase_pj=mase,
                fj_mac=cost*1000/n**2,fresh_direct_pump_pj=pf,
                full_rms=math.sqrt(sum(a['num'] for a in rr)/sum(a['den'] for a in rr)),
                native_rms=math.sqrt(sum(a['native_num'] for a in rr)/sum(a['native_den'] for a in rr)),
                native_absolute_error_rms=math.sqrt(sum(a['native_num'] for a in rr)/(len(rr)*streams*n)),
                native_reference_rms=math.sqrt(sum(a['native_den'] for a in rr)/(len(rr)*streams*n)),
                min_gain_db=min(a['min_gain'] for a in rr),min_local_gain_db=min(a['min_local'] for a in rr),
                mean_gain_db=np.mean([a['mean_gain'] for a in rr]),spill=np.mean([a['spill'] for a in rr]),
                p95_vector_full_rms=float(np.quantile(np.concatenate([a['vector_rms'] for a in rr]),.95)),
                max_vector_full_rms=float(np.max(np.concatenate([a['vector_rms'] for a in rr]))),
                p05_local_gain_db=float(np.quantile(np.concatenate([a['local_gains'] for a in rr]),.05)),
                pump_depletion=np.mean([a['depl'] for a in rr]),peak_normalized_pump=float(r.mask_scale)))
        coordinates=np.sqrt(sum(z['native_per'] for z in rr)/np.maximum(1e-30,sum(z['truth_per'] for z in rr)))
        stages_out[-1].update(native_coordinate_median_rms=float(np.median(coordinates)),native_coordinate_p95_rms=float(np.quantile(coordinates,.95)),
                              native_coordinate_worst_rms=float(np.max(coordinates)),fraction_coordinates_under_10pct=float(np.mean(coordinates<=.10)),
                              fraction_coordinates_under_15pct=float(np.mean(coordinates<=.15)))
        stages_out[-1]['returned_program_field_overlap']=r.loop_overlap
        stages_out[-1]['emitted_power_outside_T_over_target']=sum(t['outside'] for t in rr)/sum(t['den'] for t in rr)
        stages_out[-1]['coherent_output_outside_T_over_target']=sum(t['outside_clean'] for t in rr)/sum(t['den'] for t in rr)
        stages_out[-1]['full_3T_aperture_rms']=math.sqrt(sum(t['num']+t['outside'] for t in rr)/sum(t['den'] for t in rr))
        stages_out[-1]['source_coefficient_field_rms']=r.weight_rms
        stages_out[-1]['programmed_peak_high_W_per_logical_guide']=float(r.mask_scale**2/(c.slope*r.speed*r.T))
        if r.dispersive is not None:
            stages_out[-1]['max_native_transfer_condition']=r.dispersive.native_condition
            stages_out[-1]['max_total_transfer_condition']=r.dispersive.condition
        stages_out[-1]['out_of_native_window_power_over_target']=max(0.,stages_out[-1]['full_rms']**2-stages_out[-1]['native_rms']**2)
        edges=sorted(set([0,min(1,len(rr)),min(8,len(rr)),min(32,len(rr)),min(96,len(rr)),min(256,len(rr)),len(rr)]))
        windows.append([dict(first_call=lo+1,last_call=hi,
                    average_injected_pump_pj=float(np.mean([x['pump'] for x in rr[lo:hi]])),
                    full_rms=math.sqrt(sum(x['num'] for x in rr[lo:hi])/sum(x['den'] for x in rr[lo:hi])),
                    min_local_gain_db=min(x['min_local'] for x in rr[lo:hi]))
                    for lo,hi in zip(edges,edges[1:])])
    a=stages[0].status
    return dict(config=asdict(c),seed=seed,kind=kind,calls=calls,streams=streams,stages=stages_out,depth=depth,
                distinct_matrices_per_stage=calls if c.fresh_matrices else 1,
                measured_residence_windows=windows,
                rate_gvec_s=a['rate_gvec_s'],tops=2*n*n*a['rate_gvec_s']/1000,site_delay_facet_mm2=a['counted_area_mm2'],
                visits_per_guide=a['visits_per_guide'],physical_guides=a['nonlinear_guides'],distinct_pump_teeth=2*c.teeth-1,
                total_pump_spectra=c.modes*c.parallel)

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--config',default='{}');p.add_argument('--seed',type=int,default=71031);p.add_argument('--calls',type=int,default=12);p.add_argument('--streams',type=int,default=2);p.add_argument('--kind',default='dense');a=p.parse_args()
    print(json.dumps(replay(Config(**json.loads(a.config)),a.seed,a.calls,a.streams,a.kind),allow_nan=False))
