"""Finite optical envelopes for a rotating dense DFG MVM; no per-tooth receiver.

Time is measured in native tooth periods. Fields are photon normalized at the
40 ps reference. Native x is signed real; a DFG output conjugates complex x.
Input and output in this model have identical carrier, grid, polarization port,
chirp and pulse envelope. Mean common optical delays are removed in the clock.
"""
import ctypes
import json
import math
import subprocess
import tempfile
from pathlib import Path
import numpy as np
from numpy.ctypeslib import ndpointer
from frontier import HPJ, refill

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
C_SOURCE=ROOT/'results/native-dfg-15min/loaded/threewave.c'
LIBFILE=Path(tempfile.gettempdir())/'optical-monarch-8x8-rk4.so'
if not LIBFILE.exists() or C_SOURCE.stat().st_mtime > LIBFILE.stat().st_mtime:
    subprocess.run(['cc','-O3','-shared','-fPIC',str(C_SOURCE),'-o',str(LIBFILE),'-lm'],check=True)
propagate=ctypes.CDLL(str(LIBFILE)).propagate
arr=ndpointer(dtype=np.complex128,flags='C_CONTIGUOUS')
propagate.argtypes=[ctypes.c_long,arr,arr,arr,ctypes.c_int]
propagate.restype=None


def make_matrix(rng,n,kind):
    if kind=='permutation': return np.eye(n)[rng.permutation(n)] * rng.choice([-1,1],size=(n,1))
    if kind=='rank-one': return np.outer(rng.choice([-1,1],size=n),rng.choice([-1,1],size=n))/math.sqrt(n)
    w=rng.normal(size=(n,n));return w/np.linalg.norm(w,axis=1,keepdims=True)


def jitter(shape,rng,level): return np.exp(1j*rng.normal(0,level,shape))


class Packet:
    def __init__(self, cfg):
        self.cfg=cfg
        c=cfg;self.n=n=c.get('width',64);self.b=b=c.get('tile',8);self.g=g=n//b
        self.pitch=h=c.get('pitch',g)
        if h!=g and g!=b: raise ValueError('Punctured chart requires square lane arrangement')
        self.grid=np.arange(n) if h==g else h*(np.arange(n)//b)+np.arange(n)%b
        self.L=L=c['periods'];self.pad=pad=c.get('pad',2);self.span=S=L+2*pad
        self.fs=fs=c.get('samples',256);self.ns=ns=S*fs
        self.u=np.arange(ns)/fs-pad
        self.f=f=np.fft.fftfreq(ns,1/fs)
        self.window=window=(self.u>=0)&(self.u<L)
        self.env=np.zeros(ns);self.env[window]=np.sqrt(2)*np.sin(np.pi*self.u[window]/L)
        self.car=np.exp(2j*np.pi*self.grid[:,None]*self.u)
        if c.get('cyclic',False): self.env=window.astype(float)
        self.tone=self.car*self.env
        self.slope=c['slope'];self.bright=c.get('bright',180000)
        self.speed=c.get('spacing_ghz',25.)/25.
        self.norm=math.sqrt(self.slope*2*HPJ*self.bright*self.speed/L)
        self.nsp=c.get('nsp',1.58);self.gain=10**(c['gain_db']/10);self.port=10**(-c['port_db']/40)
        self.ds=10**(-c['lap_db']/20);self.di=10**(-c.get('idler_lap_db',c['lap_db'])/20)
        self.u_ret=c.get('u_ret',.80);self.r_ret=10**(-c.get('pump_lap_db',1.08)/20)
        # Causal tapped-delay DFT router, referenced to its common midpoint delay.
        taps=np.arange(h)[:,None,None]; lane=np.arange(g)[None,:,None]
        self.fine=np.mean(np.exp(-2j*np.pi*taps*(f[None,None,:]-lane)/h),axis=0)*np.exp(2j*np.pi*f*(h-1)/(2*h))
        # Remove the mean-delay phase on each *carrier*, a per-pump calibration.
        self.fine_phase=np.exp(2j*np.pi*self.grid*(h-1)/(2*h))
        # Coarse contiguous bands, power-complementary raised-sine crossovers.
        roll=c.get('roll',1.);d=np.abs(f[None,:]-(self.grid[::b,None]+(b-1)/2))
        v=np.clip(((h if h!=g else b)/2+roll/2-d)/roll,0.,1.)
        self.coarse=np.sin(.5*np.pi*v)
        xt=10**(-c.get('xt_db',50.)/20)
        phase=np.random.default_rng(c.get('device',18)).uniform(0,2*np.pi,(g,1))
        self.coarse=self.coarse+xt*np.exp(1j*phase)*(self.coarse==0)
        self.coarse/=np.maximum(1.,np.linalg.norm(self.coarse,axis=0))
        self.carrier_shift=self.car[::b]
        qroll=c.get('terminal_roll',2.)
        self.terminal=np.sin(.5*np.pi*np.clip(((self.grid[-1]+1)/2+c.get('terminal_pad',2.)+qroll/2-np.abs(f-self.grid[-1]/2))/qroll,0,1))
        pg=c.get('pump_guard',.25)
        self.pumpwin=(self.u>=-pg)&(self.u<L+pg)
        self.period_weight=self.pumpwin.sum()/fs
        self.wrap_amp=1/math.sqrt(c.get('input_copies',2)*c.get('output_folds',2)) if c.get('cyclic',False) else 1.
        self.steps=c.get('steps',2)

    def encode(self,x): return (x@self.tone).astype(complex)

    def program(self,w):
        b=self.b;g=self.g;fs=self.fs;amps=[]
        for t in range(g):
            coeff=np.zeros((g,fs),complex)
            for i in range(g):
                p=(i-t)%g;cols=p+g*np.arange(b);q=self.grid[cols,None]+np.arange(b)
                trans=self.port**2*self.ds**t*self.di**(g-1-t)
                block=w[i*b:(i+1)*b,cols].T*self.fine_phase[cols,None]
                np.add.at(coeff[i],q.ravel(),(block/(np.sqrt(self.gain)*trans*self.wrap_amp)).ravel())
            amps.append(np.tile(np.fft.ifft(coeff,axis=-1)*fs,(1,self.span))*self.pumpwin)
        self.pumps=amps

    def flow(self, field, rng, *, training=False, dynamic=True, return_data=None):
        c=self.cfg;g=self.g;v=len(field);ns=self.ns
        s=np.fft.ifft(np.fft.fft(field,axis=-1)[:,None,:]*self.fine,axis=-1)*self.norm*self.port
        if c.get('cyclic',False):
            # One physical native rectangular payload per stage. A splitter/delay
            # duplicates it, and synchronized collection selects a settled period.
            # The measured routing response can replace this exact FIR prototype.
            sl=slice(self.pad*self.fs,(self.pad+1)*self.fs)
            sf=np.fft.fft(field[:,sl],axis=-1)
            indices=(np.arange(self.fs)*self.span)%self.ns
            ss=np.fft.ifft(sf[:,None,:]*self.fine[:,indices],axis=-1)
            s[:]=0;s[:,:,sl]=ss*self.norm*self.port/np.sqrt(c.get('input_copies',2))
        if c.get('vacuum',False) and dynamic:
            def vac(): return self.norm*np.sqrt(self.L*self.fs/(2*self.bright))*(rng.normal(size=s.shape)+1j*rng.normal(size=s.shape))
            s+=vac()
        i=np.zeros_like(s);e_drive=0.;e_inc=0.;e_res=0.;ret=[]
        for t,mask in enumerate(self.pumps):
            if return_data is None:
                p=np.broadcast_to(mask,(v,g,ns)).copy()
            else:
                p=self.u_ret*self.r_ret*return_data[t]*jitter((v,g,1),rng,c.get('ret_jitter',.01))+(mask-self.u_ret*self.r_ret*self.mean[t])
            drive=mask if c['reads']==1 else ((mask if return_data is None else mask-self.u_ret*self.r_ret*self.mean[t])/math.sqrt(1-self.u_ret**2))
            e_drive+=np.sum(abs(drive)**2)/self.fs
            e_inc+=np.sum(abs(p)**2)/(v*self.fs)
            p=np.ascontiguousarray(p);s=np.ascontiguousarray(s);i=np.ascontiguousarray(i)
            propagate(s.size,s,i,p,self.steps)
            e_res+=np.sum(abs(p)**2)/(v*self.fs)
            ret.append(p if not training else p.mean(axis=0))
            if t<g-1:
                phase_s=jitter((v,g,1),rng,c.get('lap_jitter',.006)) if dynamic else 1.
                phase_i=jitter((v,g,1),rng,c.get('lap_jitter',.006)) if dynamic else 1.
                s=np.roll(s,1,axis=1)*self.ds*phase_s;i*=self.di*phase_i
                if c.get('vacuum',False) and dynamic:s+=math.sqrt(1-self.ds**2)*vac()
        y=np.fft.ifft((np.fft.fft(i*self.carrier_shift,axis=-1)*self.coarse).sum(axis=1),axis=-1)*self.port/self.norm
        if c.get('cyclic',False):
            # Split/filter/recombine displaced output windows coherently. For a
            # causal filter of length <=T, only two windows enter the accumulator.
            # Center-frequency scan below includes coherent leakage of all idlers.
            yf=(np.fft.fft(i[:,:,sl]*self.carrier_shift[:,sl],axis=-1)*self.coarse[:,indices]).sum(axis=1)
            y[:]=0;y[:,sl]=np.fft.ifft(yf,axis=-1)*self.port/self.norm/np.sqrt(c.get('output_folds',2))
        return y,ret,{'pump_pj':float(e_drive/self.slope/.25/self.speed),'depletion':float((e_inc-e_res)/max(e_inc,1e-20))}

    def amplify(self,pre,state,rng,noise):
        gain=np.exp(state[:,None]);c=self.cfg
        en=abs(pre)**2*(self.bright*HPJ/(self.L*self.fs))
        acc=np.cumsum(en,axis=-1);sat=c.get('sat_pj',30.)
        out=sat*np.log1p(gain*np.expm1(acc/sat))
        ge=np.maximum(1.,np.divide(np.diff(out,axis=1,prepend=0.),en,out=np.broadcast_to(gain,en.shape).copy(),where=en>1e-16))
        delta=(out[:,-1]-acc[:,-1]); available=min(c.get('cap_db',100.),c['gain_db']+c.get('trim_db',.22))*math.log(10)/10
        # Reference recovery .35 in 1.2 ns; assume exponential inter-vector recovery.
        rho=.35**(c.get('issue_ns',1.2)/1.2)
        state=available+(state-delta/sat-available)*rho
        y=pre*np.sqrt(ge)
        self.clean=np.fft.ifft(np.fft.fft(y,axis=-1)*self.terminal,axis=-1)
        if noise:
            added_nsp=self.nsp-.5 if c.get('vac_rep')=='symmetric' else self.nsp
            sigma=np.sqrt(self.L*self.fs*added_nsp*(ge-1)/(2*self.bright))
            y+=sigma*(rng.normal(size=y.shape)+1j*rng.normal(size=y.shape))
        y=np.fft.ifft(np.fft.fft(y,axis=-1)*self.terminal,axis=-1)
        # ASE estimate for the accepted optical bandwidth during the emitted packet.
        ase=self.bright*HPJ*np.mean((ge[:,self.window]-1)*self.nsp/self.bright)*np.sum(self.terminal**2)/self.span*self.L
        return y,state,float(delta.mean()/.121),float(ase/.121)

    def scores(self,y,target):
        yw=y[:,self.window];tw=target[:,self.window];den=np.sum(abs(tw)**2)
        overlaps=np.sum(yw*tw.conj(),axis=1)/np.sum(abs(tw)**2,axis=1)
        return float(np.sum(abs(yw-tw)**2)),float(den),float(20*np.log10(np.maximum(1e-12,abs(overlaps))).min())


def run(c, model=Packet):
    rng=np.random.default_rng(c['seed']);m=model(c);n=m.n;v=c.get('streams',2);calls=c.get('calls',6)
    w=make_matrix(rng,n,c.get('kind','dense'));m.program(w)
    train=m.encode(rng.uniform(-np.sqrt(3),np.sqrt(3),(max(4,v),n)))
    _,m.mean,_=m.flow(train,rng,training=True,dynamic=False)
    store=None;state=np.full(v,np.log(m.gain)+c.get('trim_db',.22)*math.log(10)/10)
    ss=dd=0.;gain=clean_gain=100.;cold=0.;hot=[];amps=[];ases=[];depl=[];projected_corr=[]
    for j in range(calls):
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),(v,n));target=m.encode(x@w.T)
        pre,ret,stat=m.flow(m.encode(x),rng,return_data=store)
        if c['reads']>1: store=ret
        if j==0: cold=stat['pump_pj']
        else: hot.append(stat['pump_pj'])
        y,state,amp,ase=m.amplify(pre,state,rng,c.get('noise',True));amps.append(amp);ases.append(ase);depl.append(stat['depletion'])
        a,b,gi=m.scores(y,target);ss+=a;dd+=b;gain=min(gain,gi);clean_gain=min(clean_gain,m.scores(m.clean,target)[2])
        projected_corr.extend((np.sum(y[:,m.window]*target[:,m.window].conj(),axis=1)/np.sum(abs(target[:,m.window])**2,axis=1)).real.tolist())
    reads=c['reads'];pump=(cold+(reads-1)*np.mean(hot))/reads
    cost=pump+np.mean(amps)+np.mean(ases)
    return dict(rms=math.sqrt(ss/dd),min_gain_db=gain,clean_min_gain_db=clean_gain,mean_gain_db=float(20*np.log10(np.mean(projected_corr))),pump_pj=float(pump),fresh_direct_pj=float(cold*(1-m.u_ret**2) if reads>1 else cold),soa_pj=float(np.mean(amps)),ase_pj=float(np.mean(ases)),fj_per_mac=float(cost*1000/n**2),mean_depletion=float(np.mean(depl)),vectors=v*calls)


if __name__=='__main__':
    import argparse
    parser=argparse.ArgumentParser();parser.add_argument('config');args=parser.parse_args()
    print(json.dumps(run(json.loads(args.config)),indent=2))
