"""Depleted two-stage optical replay of sparse- and uniform-native DFG rings.

Within one slot, the re-timed copies supply a periodic signal to a one-period
nonlinear aperture. The finite output selector is applied by linear convolution
to a finite burst, with explicit optical splitting for any extra copies. An
unfiltered complex field in the accepted output window drives the next stage.
"""
import json
import math
import sys
from pathlib import Path
import numpy as np
from codes import HPJ, masks, selector, chart

HERE=Path(__file__).resolve().parent
PRIOR=HERE.parents[1]/'monarch-8x8-1h'/'system'
sys.path.insert(0,str(PRIOR))
from packet import propagate, make_matrix

def awgr_weights(freq, radix, xt_db):
    digits=np.arange(radix)
    taps=np.arange(radix)
    resp=(np.exp(-2j*np.pi*np.outer(freq/radix,taps))
          @np.exp(2j*np.pi*np.outer(taps,digits)/radix))/radix
    # A stationary, reciprocal passive mixing matrix blends physical output ports.
    if xt_db<100:
        rng=np.random.default_rng(7115+radix)
        mix=rng.normal(size=(radix,radix))+1j*rng.normal(size=(radix,radix))
        mix=mix-mix.conj().T
        mix*=10**(-xt_db/20)/np.sqrt(np.mean(abs(mix[~np.eye(radix,dtype=bool)])**2))
        unitary=np.linalg.solve(np.eye(radix)-mix/2,np.eye(radix)+mix/2)
        resp=resp@unitary
    return abs(resp)**2

def response(f, bins, radices, xt_db=120):
    if not radices:return np.ones_like(f)
    factors=np.ones((len(bins),len(f)))
    prefix=1
    for rad in radices:
        for rem in np.unique(bins%prefix):
            rows=np.flatnonzero(bins%prefix==rem)
            w=awgr_weights((f-rem)/prefix,rad,xt_db)
            factors[rows]*=w[:,(bins[rows]//prefix)%rad].T
        prefix*=rad
    return np.sum(factors,axis=0)

def broad(f,bins,pad=1.5,roll=1.5):
    half=(bins[-1]-bins[0]+1)/2
    return np.sin(.5*np.pi*np.clip((half+pad+roll/2-abs(f-(bins[0]+bins[-1])/2))/roll,0,1))

def power_db(field_db):return 10**(-field_db/20)

class Stage:
    def __init__(self,c,w):
        self.c=c;self.m=m=c['m'];self.b=b=np.array(c['bins']);self.k=k=len(b);self.n=n=k*m
        self.v=v=c['visits']; self.count=m*v; self.fs=fs=c.get('samples',192)
        self.dt_ps=1000/(c['pitch_ghz']*fs);self.f=np.fft.fftfreq(fs,1/fs)
        self.u=np.arange(fs)/fs; self.grid=b%fs
        self.tone=np.exp(2j*np.pi*np.outer(b,self.u))
        self.speed=c['pitch_ghz']/25
        self.norm=np.sqrt(2*HPJ*c['bright']*c['slope']*self.speed)
        self.gain=10**(c['gain_db']/10)
        self.ds=power_db(c['lap_db']);self.di=power_db(c.get('idler_lap_db',c['lap_db']))
        self.r=power_db(c['return_db'])*c['u_ret']
        self.guard_in=c.get('in_copies',2 if v>1 else 1)
        self.guard_out=c.get('out_copies',3 if list(b)!=list(range(k)) else 1)
        self.added_pad=2
        self.periods=self.guard_out+2*self.added_pad
        self.out_slice=slice((self.added_pad+self.guard_out//2)*fs,(self.added_pad+self.guard_out//2+1)*fs)
        rad=selector(tuple(b),c.get('minimum_fsr'))['radices'] if list(b)!=list(range(k)) else []
        f=np.fft.fftfreq(self.periods*fs,1/fs)
        self.selector=response(f,b,rad,c['xt_db'])
        self.sel_loss=power_db(2*len(rad)*c['router_db'])
        self.broad=broad(f,b,pad=c['terminal_pad']); self.broad_local=broad(self.f,b,pad=c['terminal_pad'])
        self.toa=power_db(c['port_db']/2)
        # Use the frequency response of the actual finite-clipped output slot
        # to calibrate the target carrier's projected coefficient.
        mode=np.exp(2j*np.pi*np.outer(b,self.u))[None]
        impulse=self.collect(mode)[0]
        self.A=np.fft.fft(impulse,axis=-1)[np.arange(k),self.grid]/fs
        self.shifts=(np.arange(v)*c['step'])%1
        self.pumps=[]
        for group in range(m):
            atten=self.ds**(group*v+np.arange(v))*self.di**(self.count-1-group*v-np.arange(v))
            # A includes output selector, capture and the amplitude cost of copies.
            pre=self.toa**2*np.sqrt(self.gain)/np.sqrt(self.guard_in)
            blocks=[]
            for out in range(m):
                inp=(out-group)%m
                target=w[out*k:(out+1)*k,inp*k:(inp+1)*k].astype(complex)
                table=masks(target/(self.A[:,None]*pre),tuple(b),v,c['step'],loss=atten)
                co=np.zeros((v,fs),complex)
                co[:,:table.shape[1]]=table
                blocks.append(np.fft.ifft(co,axis=-1)*fs)
            self.pumps.extend(np.stack(blocks,axis=1))
        self.ase_band=float(np.sum(self.broad_local**2))
        self.mean=None

    def encode(self,x):
        return x.reshape(len(x),self.m,self.k)@self.tone

    def collect(self,raw):
        # Centered prototype describes a causal network after its common
        # positive propagation delay. No periodic wrap around the burst edges.
        ext=np.zeros(raw.shape[:-1]+(self.periods*self.fs,),complex)
        for j in range(self.guard_out):
            start=(self.added_pad+j)*self.fs
            ext[...,start:start+self.fs]=raw/np.sqrt(self.guard_out)
        return np.fft.ifft(np.fft.fft(ext,axis=-1)*self.selector*self.broad,axis=-1)[...,self.out_slice]*self.sel_loss

    def flow(self,field,rng,store=None,training=False):
        c=self.c;fs=self.fs;nvec=len(field)
        sigma=self.norm*math.sqrt(fs/(4*c['bright']))
        def vacuum(shape):
            return sigma*(rng.normal(size=shape)+1j*rng.normal(size=shape))
        s=np.asarray(field,complex)*self.norm*self.toa/np.sqrt(self.guard_in)
        y=np.zeros_like(s)
        if not training and c.get('vacuum',True):
            s+=vacuum(s.shape); y+=vacuum(y.shape)
        out=[];wall=0.;incident=0.;residual=0.
        prev=0.
        for t,mask in enumerate(self.pumps):
            visit=t%self.v
            offset=self.shifts[visit]
            phase_t=offset-prev;prev=offset
            if t and visit==0:s=np.roll(s,1,axis=1)
            if phase_t or c.get('timing_fs',0) and not training:
                change=phase_t
                if c.get('timing_fs',0) and not training:
                    change=change+rng.normal(0,c['timing_fs']*1e-3*c['pitch_ghz']/1000.,(nvec,self.m,1))
                s=np.fft.ifft(np.fft.fft(s,axis=-1)*np.exp(-2j*np.pi*change*self.f),axis=-1)
            if store is None:
                drive=mask
                p=np.broadcast_to(mask,s.shape).copy()
            else:
                drive=mask-self.r*self.mean[t]
                jitter=np.exp(1j*rng.normal(0,c['return_jitter'],(nvec,self.m,1)))
                p=self.r*store[t]*jitter+drive
            coupling=1. if c['reads']==1 else 1-c['u_ret']**2
            wall+=np.sum(abs(drive)**2)/(coupling*fs*c['slope']*.25*self.speed)
            incident+=np.sum(abs(p)**2)
            s=np.ascontiguousarray(s);y=np.ascontiguousarray(y);p=np.ascontiguousarray(p)
            propagate(s.size,s,y,p,c['steps'])
            residual+=np.sum(abs(p)**2)
            out.append(p.mean(axis=0) if training else p)
            if t+1<self.count:
                s*=self.ds; y*=self.di
                if not training and c.get('lap_phase',0):
                    s*=np.exp(1j*rng.normal(0,c['lap_phase'],(nvec,self.m,1)))
                    y*=np.exp(1j*rng.normal(0,c['lap_phase'],(nvec,self.m,1)))
                if not training and c.get('vacuum',True):
                    s+=math.sqrt(1-self.ds**2)*vacuum(s.shape)
                    y+=math.sqrt(1-self.di**2)*vacuum(y.shape)
        return self.collect(y)*self.toa/self.norm, out, float(wall), float(1-residual/max(incident,1.e-20))

    def amp(self,pre,state,rng,noise=True):
        c=self.c;fs=self.fs
        # Independent broadband amplifier on each physical output rail.
        photon_scale=HPJ*c['bright']/fs
        optical=abs(pre)**2*photon_scale
        cumulative=np.cumsum(optical,axis=-1)
        gain=np.exp(state)[...,None];sat=c.get('sat_pj',30.)
        amplified=sat*np.log1p(gain*np.expm1(cumulative/sat))
        gout=np.maximum(1.,np.divide(np.diff(amplified,axis=-1,prepend=0),optical,
                      out=np.broadcast_to(gain,optical.shape).copy(),where=optical>1e-16))
        delta=amplified[...,-1]-cumulative[...,-1]
        bias=min(30.,c['gain_db']+c['trim_db'])*np.log(10)/10
        issue=(self.count+(self.m if self.m>1 else 0)+1)*c['slot_ps']
        rho=.35**(issue/1200)
        state=bias+(state-delta/sat-bias)*rho
        field=pre*np.sqrt(gout)
        clean=np.fft.ifft(np.fft.fft(field,axis=-1)*self.broad_local,axis=-1)
        if noise:
            sd=np.sqrt(fs*(c['nsp']-.5 if c.get('vacuum',True) else c['nsp'])*(gout-1)/(2*c['bright']))
            field+=sd*(rng.normal(size=field.shape)+1j*rng.normal(size=field.shape))
        field=np.fft.ifft(np.fft.fft(field,axis=-1)*self.broad_local,axis=-1)
        ase=HPJ*c['nsp']*self.ase_band*np.mean(gout-1)*self.m
        return field,clean,state,float(np.mean(np.sum(delta,axis=1))/.121),float(ase/.121)

def defaults():
    return dict(m=8,bins=[0,1,4,9,15,22,32,34],visits=4,step=.143,pitch_ghz=25.,reads=96,slope=.032,bright=180000,
                gain_db=28.5,trim_db=.45,nsp=1.,lap_db=.15,port_db=1.4,router_db=.55,xt_db=26.,
                return_db=1.08,u_ret=.83,return_jitter=.01,lap_phase=.004,timing_fs=3.,samples=256,steps=4,
                terminal_pad=1.5,slot_ps=200.,vacuum=True)

def replay(c,seed,calls=16,streams=2,kind='dense'):
    rng=np.random.default_rng(seed)
    n=c['m']*len(c['bins']); ms=[];ws=[];stores=[None,None];ss=[]
    for _ in range(2):
        w=make_matrix(rng,n,kind)
        if kind in ('aligned','householder'):
            u=np.ones(n)/math.sqrt(n)
            w=np.eye(n)-2*np.outer(u,u) if kind=='householder' else np.outer(u,u)
        ms.append(Stage(c,w));ws.append(w)
        m=ms[-1]
        train=m.encode(rng.uniform(-np.sqrt(3),np.sqrt(3),(8,n)))
        _,m.mean,_,_=m.flow(train,rng,training=True)
        ss.append(np.full((streams,c['m']),min(30.,c['gain_db']+c['trim_db'])*np.log(10)/10))
    stages=[]
    for _ in range(2):
        stages.append(dict(err=0.,target=0.,gains=[],local_gains=[],pump=[],amp=[],ase=[],depletion=[],spill=[]))
    for j in range(calls):
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),(streams,n))
        if kind in ('aligned','householder'): x[:]=1
        if kind=='single-tooth':x[:,1:]=0
        field=ms[0].encode(x);truth=x
        for z,(m,w) in enumerate(zip(ms,ws)):
            local=(np.fft.fft(field,axis=-1)[...,m.grid]/m.fs).reshape(streams,n).conj()@w.T
            ref=m.encode(local)
            truth=truth@w.T
            expected=m.encode(truth)
            pre,data,pump,depl=m.flow(field,rng,stores[z])
            if c['reads']>1: stores[z]=data
            field,clean,ss[z],soa,ase=m.amp(pre,ss[z],rng)
            s=stages[z];s['err']+=np.sum(abs(field-expected)**2);s['target']+=np.sum(abs(expected)**2)
            for tr,key in ((expected,'gains'),(ref,'local_gains')):
                v=20*np.log10(np.maximum(1e-14,abs((clean*tr.conj()).sum(axis=(1,2))/
                         np.maximum(1e-18,(abs(tr)**2).sum(axis=(1,2))))))
                s[key].extend(v.tolist())
            s['pump'].append(pump);s['amp'].append(soa);s['ase'].append(ase);s['depletion'].append(depl)
            spectrum=np.fft.fft(clean,axis=-1)/m.fs
            s['spill'].append(max(0.,1-np.sum(abs(spectrum[...,m.grid])**2)/max(np.sum(abs(spectrum)**2),1e-30)))
    out=[]
    for s in stages:
        if c['reads']==1:pump=float(np.mean(s['pump']))
        else:pump=(s['pump'][0]+(c['reads']-1)*np.mean(s['pump'][1:]))/c['reads']
        cost=pump+np.mean(s['amp'])+np.mean(s['ase'])
        out.append(dict(full_rms=float(np.sqrt(s['err']/s['target'])),min_gain_db=min(s['gains']),
                        min_local_gain_db=min(s['local_gains']),pump_pj=float(pump),soa_pj=float(np.mean(s['amp'])),
                        ase_pj=float(np.mean(s['ase'])),mean_depletion=float(np.mean(s['depletion'])),
                        exterior_fraction=float(np.mean(s['spill'])),core_fj_mac=float(cost)*1000/n**2))
    return dict(seed=seed,kind=kind,calls=calls,streams=streams,config=c,stages=out)

if __name__=='__main__':
    cfg=defaults();cfg.update(m=4,bins=[0,1,4,6],visits=3,step=.19,samples=128)
    print(json.dumps(replay(cfg,498,calls=8),indent=1,allow_nan=False))
