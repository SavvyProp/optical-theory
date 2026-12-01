"""Full two-polarization waveguide pipeline, coherent pump returns and loaded gain."""
import json
from functools import partial
from math import sqrt,pi
import numpy as np
from weighted_ordinary_polar import layout,run
from polarization_lanes import pass_full,optics
from integrated_native import Stage,case
from calibrated_return import ControlledBank
from serial_terminal import design
from interleaved_loops import clearance_calendar
from nonlinear_compiler import iterate
from packed_lanes import tap_guard
from inverse_program import COUPLING,PUMP_PHOTON_FJ
from grouped_circular_stress import to_time

class PolBank(ControlledBank):
    def phase(self,z):
        return np.stack([self.phase_path(z[:,:,j]) for j in [0,1]],axis=-1)
    def __call__(self,d,target,c,sl,mode):
        i=self.slot;self.slot+=1;nom=np.vdot(target,target).real
        if i not in self.store or self.learn:inc=np.broadcast_to(target,d.shape);cost=nom;u=0.
        else:
            old=self.phase(self.mean[i][None,:,:])[0];u=self.u
            drive=(target-u*self.r*old)/sqrt(1-u*u);inc=u*self.r*self.phase(self.store[i])+sqrt(1-u*u)*drive
            cost=np.vdot(drive,drive).real
        d,c,p=pass_full(d,inc,c,COUPLING*sqrt(sl),self.gamma,self.eps,True)
        back=np.stack([self.project(p[:,:,j]) for j in [0,1]],axis=-1);self.store[i]=back
        if self.learn:self.mean[i]=np.mean(back,axis=0)
        self.total+=np.array([nom,cost,nom*u,np.sum(abs(inc-target)**2)/len(d),0,0,0])*PUMP_PHOTON_FJ/(1000*self.ns)
        return d,c
class PolStage(Stage):
    def __init__(self,w,k,l,tm,db,br,sl,eta,route,ext,gate,streams,seed,up=14,feedback_coupler=.72,
                 gamma=.65,eps=.15,settle=12.,hop_pol=(0.,0.,0.),outloss=.3):
        self.w=w;self.n=len(w);self.k=k;self.l=l;self.tm=tm;self.s=streams;self.seed=seed;self.up=up;self.sl=sl
        self.gamma=gamma;self.eps=eps;self.cpl=feedback_coupler;self.op=hop_pol;self.ol=10**(-outloss/20)
        self.br=br;self.ga=10**(db/10);self.ns=self.n*up;self.h=self.n//(2*k*l);assert self.n%(2*k*l)==0
        self.cs=clearance_calendar(self.h,40*(1+(self.h-1)/self.n),settle,db_cm=route);self.ct=clearance_calendar(l*tm,40,settle,db_cm=route)
        self.ds=self.cs['extra_db_per_trip'];self.dt=self.ct['extra_db_per_trip'];e=10**(-ext/20)
        self.th=sqrt(1-e*e)*10**(-gate/20);self.leak=e*10**(-gate/20);self.hop=self.th*self.th
        self.u,co=design(l,eta,tm,.25+self.dt,.08+self.dt,.25+self.dt,.3+self.dt,groups=l)
        tr=co.sum()/sqrt(l);rw=co*sqrt(l)/tr
        g=self.ga*(tr*self.ol*self.th**(2*(self.h+l*tm))*10**(-self.ds*(self.h-1)/20))**2
        self.col=1/(1+gamma)
        mk=lambda a:layout(a,k,l,g,sl,gamma,.5,self.col,True)
        z,h,_=iterate(w.astype(complex),w,lambda a:run(mk(a),np.eye(self.n),g,sl,gamma,eps,self.col,rw,br,'rotation')[0].T,13,3)
        self.fit=min(h);pr=mk(z);self.indices=np.concatenate([np.arange(2*self.n-1)+3*j*self.n for j in range(l)])
        self.tones=[]
        for seq,ends in pr:
            q=to_time(seq,self.ns).transpose(0,2,1)
            self.tones.append((np.concatenate((q,q[:,:up*(self.h-1)]),axis=1),ends))
        self.reset()
    def bank(self,learn=False):
        b=PolBank(self.n,self.l,self.up,.8,str(self.cpl),.003,0.,0.,np.random.default_rng(self.seed),controller='mean',learn=learn,known_delay=True)
        b.indices=self.indices;b.gamma=self.gamma;b.eps=self.eps;return b
    def core(self,x,bank,leaks):
        ring=self.j%self.cs['pipeline_periods'];out=np.zeros((len(x),self.l,self.n),complex)
        base=tap_guard(to_time(x,self.ns)*sqrt(self.br/self.k),self.h-1,self.up,1.5,0.,.3);bank.reset()
        for b,(qs,ends) in enumerate(self.tones):
            key=(b,ring);d=np.stack((self.th*base,np.zeros_like(base)),axis=-1);c=np.zeros_like(d)
            if key in self.dmem and leaks:d+=self.leak*self.dmem[key];c+=self.leak*self.cmem[key]
            for m,p in enumerate(qs):
                d,c=bank(d,p,c,self.sl,'depleted')
                if m+1<self.h:
                    d*=self.hop*10**(-(.4+self.ds)/20);c=np.pad(c[:,self.up:],((0,0),(0,self.up),(0,0)))*self.hop*10**(-(.5+self.ds)/20)
                    if any(self.op):d=optics(d,self.op,self.ns,12.5*(self.n-1));c=optics(c,self.op,self.ns,12.5*(3*self.l*self.n-3))
            if leaks:
                va=self.cs['clearing_slots'];hp=va+1
                self.dmem[key]=d*self.leak**hp*self.th**va*10**(-(.4+self.ds)*hp/20)
                self.cmem[key]=c*self.leak**hp*self.th**va*10**(-(.5+self.ds)*hp/20)
            spec=np.fft.fft(c[:,:self.ns]*self.th*self.ol,axis=1)/self.ns
            for j,end in enumerate(ends):
                a=j//2;pol=j%2;ix=np.arange(self.n)+self.n-1+3*a*self.n
                out[:,a]+=spec[:,ix,pol]*np.exp(-2j*pi*ix*end/self.n)*sqrt((self.col if pol else 1-self.col)/self.k)
        return out
if __name__=='__main__':
    for n,k,l,tm,st in [(48,2,1,4,12.),(64,4,1,4,12.),(64,2,1,4,8.),(96,4,1,4,12.)]:
        for seed in [101,159]:
            for gam,route,gate,op,margin in [(.65,.03,.03,(0.,0.,0.),.18),(1.,.03,.03,(0.,0.,0.),.18),(.35,.03,.03,(0.,0.,0.),.18),
                                             (.65,.1,.05,(.01,.003,.04),.18),(.65,.03,.03,(.01,.003,.04),.3)]:
                num=case(n,k,l,tm,25,100000,4.,.65,route,40.,gate,seed,'dense',10.,28.,3.01,True,streams=3,
                         gain_margin_db=margin,stage_factory=partial(PolStage,gamma=gam,settle=st,hop_pol=op))
                num.update(polar_amplitude_ratio=gam,polarization_tensor_leakage=.15,polarization_hop=op,polarization_frequency_pairs=2*l*(2*n-1),
                           physical_compute_visits=n//(2*l),settle_ps=st)
                print(json.dumps(num,allow_nan=False),flush=True)
