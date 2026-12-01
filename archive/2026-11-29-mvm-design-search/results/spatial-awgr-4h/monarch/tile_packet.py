"""Depleted multiport DFG for frequency-staggered WDM input and output.

The input and output maps are both (p,j)->(physical rail p, frequency stride*p+j).
All *time samples* on all rails are passed to the independently programmed next stage.
The weak compiler programs complex pump spectra, including selected native orders and
optionally suppressed guard idlers. Samples outside the output shutter enter the spill ledger.
"""
import argparse
import json
import math
import sys
from pathlib import Path
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[2]
sys.path.insert(0,str(ROOT/'results/monarch-8x8-1h/system'))
sys.path.insert(0,str(HERE.parent/'fabric'))
from packet import propagate
from frontier import HPJ
from router import Router, apply_packet, phase_sigma
from charts import chart, field_program


def make_w(rng,n,kind):
    if kind=='dense':
        w=rng.normal(size=(n,n));return w/np.linalg.norm(w,axis=1,keepdims=True)
    if kind=='complex-dense':
        w=rng.normal(size=(n,n))+1j*rng.normal(size=(n,n));return w/np.linalg.norm(w,axis=1,keepdims=True)
    if kind=='orthogonal':
        q,r=np.linalg.qr(rng.normal(size=(n,n)));return q*np.sign(np.diag(r))
    if kind=='identity':return np.eye(n)
    if kind=='sparse':
        w=np.zeros((n,n));support=max(2,n//12)
        for a in range(n):
            ix=rng.choice(n,support,replace=False);w[a,ix]=rng.normal(size=support)
        return w/np.linalg.norm(w,axis=1,keepdims=True)
    if kind=='rank-half':
        w=rng.normal(size=(n,n//2))@rng.normal(size=(n//2,n))
        return w/np.linalg.norm(w,axis=1,keepdims=True)
    if kind=='permutation':return np.eye(n)[rng.permutation(n)]*rng.choice([-1,1],size=(n,1))
    if kind=='householder':return np.eye(n)-2*np.ones((n,n))/n
    if kind=='rank-one':return np.ones((n,n))/np.sqrt(n)
    if kind=='zeros':return np.zeros((n,n))
    raise ValueError(kind)


def band(f,k,bandwidth,order,advance):
    # Passive analog low-pass in the optical rotating frame. Clock advance
    # removes the nominal common group delay of this measured-time packet.
    center=(k-1)/2
    if order==0:return np.ones_like(f,dtype=complex)
    poles=np.exp(1j*np.pi*(2*np.arange(order)+1+order)/(2*order))
    h=np.ones_like(f,dtype=complex)
    for p in poles:
        h*=(-p)/(1j*(f-center)/bandwidth-p)
    return h*np.exp(2j*np.pi*(f-center)*advance)


def group_delay(bandwidth,order):
    if order==0:return 0.
    poles=np.exp(1j*np.pi*(2*np.arange(order)+1+order)/(2*order))
    return float(-sum((1/p).real for p in poles)/(2*np.pi*bandwidth))


DEFAULT=dict(m=8,k=8,stride=11,extra=0,guard=0,den=13,pitch=25.,gain=29.,trim=.20,
             brightness=180000.,slope=.032,reads=96,pump_db=1.08,coupler=.85,lap_db=.15,
             awgr_db=1.8,awgr_xt_db=-45.,device_seed=701,port_db=.6,phase_loss_db=.05,
             wrapper='duplicate',edge_ps=1.5,rx='direct',bwp=.0,order=4,after_order=2,
             sat_pj=30.,nsp=1.,samples=256,steps=4,cap_gain=30.,lap_phase=.006,
             return_phase=.006,clock_ps=200.,launch_ps=0.,pump_guard=0.,reset_db=50.,
             spatial_jitter_fs=0.,spectral_phase=0.,dynamics=True)


class Tile:
    def __init__(self,config,weights,device):
        c=self.c={**DEFAULT,**config}
        m=self.m=c['m'];k=self.k=c['k'];n=self.n=m*k;s=self.s=c['stride']
        self.rngdev=rng=np.random.default_rng(device)
        self.offsets=np.asarray(c.get('offsets',(np.arange(m)*s).tolist()),dtype=int)
        self.freqs=self.offsets[:,None]+np.arange(k)
        self.fmax=int(self.freqs.max()); self.fs=fs=c['samples']
        if fs<2*self.fmax+2*k:raise ValueError('Aliased internal pump, raise samples.')
        self.xgrid=np.arange(fs)/fs
        self.car=np.exp(2j*np.pi*self.offsets[:,None]*self.xgrid)
        self.wire=np.arange(m) if c.get('native_common',False) else (-s*np.arange(m))%m
        if 'offsets' in c:self.wire=np.asarray(c.get('wire',list(range(m))),dtype=int)
        if 'fine_radix' in c:
            r=c['fine_radix'];self.wire=(np.arange(m)//r)*r+(-s*np.arange(m))%r
        if len(set(self.wire))!=m:raise ValueError('Input AWGR wiring is not bijective')
        self.awgr=self.make_router()
        self.axis=np.fft.fftfreq(fs)*fs
        self.bo=(k-1)/2+max(.5,c['bwp'])
        self.fband=band(self.axis,k,self.bo,c['order'],group_delay(self.bo,c['order']))
        self.post=band(self.axis,k,self.bo,c['after_order'],group_delay(self.bo,c['after_order']))
        self.periods=5; self.ct=2*fs;extfreq=np.fft.fftfreq(self.periods*fs)*fs
        self.extband=band(extfreq,k,self.bo,c['order'],group_delay(self.bo,c['order']))
        self.extpost=band(extfreq,k,self.bo,c['after_order'],group_delay(self.bo,c['after_order']))
        self.bright=c['brightness'];self.gain=10**(c['gain']/10)
        self.slope=c['slope']*c['pitch']/25
        self.norm=np.sqrt(2*HPJ*self.bright*self.slope)
        self.rxlevel=1/np.sqrt(2) if c['rx']=='duplicate' else 1.
        self.txlevel=1/np.sqrt(getattr(self.awgr,'copies',2)) if c['wrapper']=='duplicate' else 1.
        self.guidepass=10**(-c['lap_db']/20)
        self.port=10**(-c['port_db']/40)
        self.refamp=c['coupler']*10**(-c['pump_db']/20)
        if 'offsets' in c:
            from rail_codes import inventory
            if not c.get('router_calibration',False):raise ValueError('General rail format requires calibrated route compiler')
            self.d=d=inventory(m,k,self.offsets,self.wire,c['guard'])['depth']+c.get('extra',0)
        elif c.get('native_common',False):
            self.d=d=k
        else:
            base,pumps,classes=chart(c.get('fine_radix',m),k,s,c['guard'])
            self.d=d=max(len(ix) for _,ix,_ in classes)+c['extra']
        self.tours=int(c.get('tours',1))
        self.slot=m*d*self.tours
        if c.get('link_loss_db') is not None:
            loss=np.asarray(c['link_loss_db'],float)
            if len(loss)!=self.slot-1:raise ValueError('One link loss needed per inter-guide transit')
            self.guidepass=float(10**(-loss.mean()/20))
            self.link_pass=10**(-loss/20)
        self.dshift=np.exp(-2j*np.pi*self.axis[:,None]*np.arange(d)[None,:]/c['den']).T
        # Field phase of native data at each port, for optional fixed chirp.
        self.chirp=np.exp(1j*c['spectral_phase']*np.arange(k)**2)
        rail=np.arange(m)[:,None];tooth=np.arange(k)[None,:]
        angle=c.get('rail_phase',0.)*rail**2+c.get('cross_phase',0.)*rail*tooth
        self.native_phase=np.exp(1j*angle)*self.chirp[None,:]
        self.direct_comp=None
        self.compile(weights)

    def make_router(self):
        m=self.m;c=self.c
        if m==1:return None
        if m>8:
            from crt_inlet import SmallFabric
            return SmallFabric(m,c,self.rngdev)
        eps=phase_sigma(m,c['awgr_xt_db'])
        e=self.rngdev.normal(0,eps,m);e-=e.mean()
        delay=self.rngdev.normal(0,c['spatial_jitter_fs']*c['pitch']*1e-6,size=m)
        return Router(m,1,c['awgr_db'],tuple(e),tuple(delay))

    def encode(self,logical):
        coeff=np.zeros((len(logical),self.m,self.fs),complex)
        coeff[:,:,:self.k]=logical.reshape(-1,self.m,self.k)*self.native_phase
        return np.fft.ifft(coeff,axis=-1)*self.fs

    def decode(self,y):
        v=np.fft.fft(y,axis=-1)[:,:,:self.k]/self.fs
        return (v/self.native_phase).reshape(len(y),self.n)

    def input(self,raw):
        # raw is the complete previous time field at each local carrier origin.
        v=len(raw);m=self.m;fs=self.fs;c=self.c
        if m==1:return raw.copy()*self.norm*self.port
        incoming=np.empty_like(raw)
        incoming[:,self.wire]=raw*self.car
        if hasattr(self.awgr,'flow'):
            result,_=self.awgr.flow(incoming,c['wrapper'],c['edge_ps'],c['pitch'])
            return result*self.norm*self.port
        result=np.empty_like(raw)
        for a in range(v):
            y=apply_packet(incoming[a],self.awgr,wrapper=c['wrapper'],edge_ps=c['edge_ps'],
                           pitch_ghz=c['pitch'])
            if c['wrapper']=='direct':
                # Center the shutter about the mean delay. The uncollected wings
                # are physically rejected and are included by the field test.
                cut=round(fs*(m-1)/(2*m)); y=y[:,cut:cut+fs]
            result[a]=y
        return result*self.norm*self.port

    def compile(self,w):
        m,k,s,d=self.m,self.k,self.s,self.d;c=self.c;fs=self.fs
        base=np.arange(m)[:,None]*k+np.arange(k)
        self.pumps=[]
        normalization=self.txlevel*self.rxlevel*self.port**2*np.sqrt(self.gain)
        if m>1:normalization*=10**(-getattr(self.awgr,'path_db',c['awgr_db'])/20)
        # In the strict one-shot case, all groups yield a square, close-to-unitary
        # linear system for each pump address. Inverting the measured complex
        # AWGR across the physical masks can compensate fixed inter-mode leakage.
        if c.get('router_calibration',False):
            self.pumps=self.calibrated_router_program(w,normalization);return
        for t in range(m):
            wave=np.zeros((d,m,fs),complex)
            for q in range(m):
                group=(q-t)%m;src=base[:,group::m].ravel()
                block=w[q*k:(q+1)*k,src].astype(complex)
                # A DFG signal conjugates the data. Input/output chirps are
                # known native coding phases, so they both enter the pump.
                native_j=src%k
                block*=self.native_phase[q,:,None]*self.native_phase.ravel()[src]
                filt=self.fband[:k]*self.post[:k]
                block/=filt[:,None]*normalization
                pidx,mask=self._complex_program(block)
                for l in range(d):
                    at=t*d+l
                    trans=self.guidepass**(self.slot-1)
                    if d>1:trans*=10**(-c['phase_loss_db']*at/20)
                    group_phase=np.exp(-2j*np.pi*l*group/c['den'])
                    wave[l,q,(pidx+group)%fs]=group_phase*mask[l]/trans
            self.pumps.extend(np.fft.ifft(wave,axis=-1)*fs)

    def _complex_program(self,w):
        c=self.c; source,pumps,classes=chart(self.m,self.k,self.s,c['guard'])
        ph=np.exp(2j*np.pi*source[:,None]*np.arange(self.d)[None,:]/c['den'])
        inverse={}; mask=np.zeros((self.d,len(pumps)),complex)
        for idx,(_,ii,rr) in enumerate(classes):
            key=tuple(ii)
            if key not in inverse:inverse[key]=np.linalg.pinv(ph[ii])
            vals=np.zeros(len(ii),complex);take=(rr>=0)&(rr<self.k);vals[take]=w[rr[take],ii[take]]
            mask[:,idx]=inverse[key]@vals
        return pumps,mask

    def calibrated_router_program(self,w,normal):
        m,k,s,d=self.m,self.k,self.s,self.d;fs=self.fs;c=self.c
        fr=self.freqs.ravel()
        out=np.arange(k); pu=np.unique((fr[:,None]+out).ravel())
        if m==1:
            raw=np.ones((1,1,len(fr)),complex)
        else:
            raw=self.awgr.transfer(fr)/10**(-getattr(self.awgr,'path_db',c['awgr_db'])/20)
        resp=raw[:,self.wire[np.arange(len(fr))//k],np.arange(len(fr))]
        if c['wrapper']=='direct' and m>1:
            aperture=getattr(self.awgr,'aperture',(m-1)/m)
            cut=round(self.fs*aperture/2)/self.fs
            resp*=np.exp(2j*np.pi*fr*cut)
        result=np.zeros((self.slot,m,fs),complex)
        phase=np.exp(2j*np.pi*fr[:,None]*np.arange(d)[None,:]/c['den'])
        guard=c['guard']
        extguard=c.get('cal_guard',guard)
        if c.get('cal_extra_bins',0):
            extra=c['cal_extra_bins'];pu=np.arange(min(pu)-extra,max(pu)+extra+1)
        for u in pu:
            rr=u-fr
            cols=np.flatnonzero((rr>=-extguard)&(rr<k+extguard))
            if not len(cols):continue
            a=(resp[:,cols].conj().T[:,:,None]*phase[cols,None,:]).reshape(len(cols),m*d)
            pinv=np.linalg.pinv(a,rcond=c.get('cal_rcond',1e-8))
            r=rr[cols];take=(r>=0)&(r<k)
            for q in range(m):
                goal=np.zeros(len(cols),complex)
                cc=cols[take]
                vals=w[q*k+r[take],cc]*self.native_phase[q,r[take]]*self.native_phase.ravel()[cc]
                pair=self.pair_gain(fr[cc],r[take]) if hasattr(self,'pair_gain') else 1.
                goal[take]=vals/(pair*normal*self.fband[r[take]]*self.post[r[take]]*self.guidepass**(self.slot-1))
                coeff=(pinv@goal).reshape(m,d)
                for g in range(m):
                    start=((q-g)%m)*d
                    for l in range(d):
                        phloss=10**(-c['phase_loss_db']*(start+l)/20) if d>1 else 1.
                        for tour in range(self.tours):
                            step=start+l+tour*m*d
                            loss=10**(-c['phase_loss_db']*step/20) if d>1 else 1.
                            result[step,q,u%fs]=coeff[g,l]/(self.tours*loss)
        return list(np.fft.ifft(result,axis=-1)*fs)

    def evolve(self,signal,idler,pump):
        propagate(signal.size,signal,idler,pump,self.c['steps'])

    def return_filter(self,streams,rng,cold):
        c=self.c
        if not (c.get('fiber_timing_step_fs',0.) or c.get('fiber_phase_step_rad',0.) or c.get('fiber_timing_jitter_fs',0.)):return None
        shape=(streams,self.m,1)
        if cold or not hasattr(self,'fiber_drift'):
            self.fiber_drift=(np.zeros(shape),np.zeros(shape));return None
        rho=c.get('fiber_drift_memory',1.);tim,ph=self.fiber_drift
        tim=rho*tim+rng.normal(0,c.get('fiber_timing_step_fs',0.),shape)
        ph=rho*ph+rng.normal(0,c.get('fiber_phase_step_rad',0.),shape)
        self.fiber_drift=(tim,ph)
        jitter=rng.normal(0,c.get('fiber_timing_jitter_fs',0.),shape)
        f=np.fft.fftfreq(3*self.fs)*self.fs
        # Carrier-locked group-timing residual; the distinct optical carrier
        # phase diffusion is the independent ph variable. Keep both explicit.
        fc=(self.fmax+self.k-1)/2
        return np.exp(1j*ph-2j*np.pi*(f[None,None,:]-fc)*(tim+jitter)*c['pitch']*1e-6)

    def shifted_return(self,p,H):
        if H is None:return p
        fs=self.fs;z=np.zeros((*p.shape[:-1],3*fs),complex);z[...,fs:2*fs]=p
        return np.fft.ifft(np.fft.fft(z,axis=-1)*H,axis=-1)[...,fs:2*fs]

    def flow(self,raw,ret,mean,rng,training=False):
        m,fs,d=self.m,self.fs,self.d;c=self.c;v=len(raw)
        arr=self.input(raw); i=np.zeros_like(arr)
        if c.get('input_vacuum',False) and not training:
            vac=self.norm*np.sqrt(fs/(4*self.bright))
            arr+=vac*(rng.normal(size=arr.shape)+1j*rng.normal(size=arr.shape))
            i+=vac*(rng.normal(size=i.shape)+1j*rng.normal(size=i.shape))
        if c.get('model_clear',False) and hasattr(self,'last_clear') and not training:
            leak=10**(-c['reset_db']/20)
            arr+=leak*self.last_clear[0];i+=leak*self.last_clear[1]
        energy=incident=left=0.;new=[];phasei=0
        fiber=self.return_filter(v,rng,ret is None) if not training else None
        for t in range(m*self.tours):
            for l in range(d):
                mask=self.pumps[t*d+l];idx=t*d+l
                if ret is None or c['reads']==1:
                    pp=np.broadcast_to(mask,(v,m,fs)).copy()
                    drive=mask if c['reads']==1 else mask/np.sqrt(1-c['coupler']**2)
                else:
                    top=mask-self.refamp*mean[idx]
                    pp=self.refamp*self.shifted_return(ret[idx],fiber)*np.exp(1j*rng.normal(0,c['return_phase'],(v,m,1)))+top
                    drive=top/np.sqrt(1-c['coupler']**2)
                if l or phasei:
                    phase=l-phasei
                    arr=np.fft.ifft(np.fft.fft(arr,axis=-1)*np.exp(-2j*np.pi*self.axis*phase/c['den']),axis=-1)
                phasei=l
                if idx and d>1:
                    arr*=10**(-c['phase_loss_db']/20)
                energy+=np.sum(abs(drive)**2)/fs
                incident+=np.sum(abs(pp)**2)/(v*fs)
                arr=np.ascontiguousarray(arr);i=np.ascontiguousarray(i);pp=np.ascontiguousarray(pp)
                self.evolve(arr,i,pp)
                left+=np.sum(abs(pp)**2)/(v*fs)
                new.append(pp.mean(axis=0) if training else pp)
                if idx<self.slot-1:
                    passage=self.link_pass[idx] if hasattr(self,'link_pass') else self.guidepass
                    arr*=passage*np.exp(1j*rng.normal(0,0 if training else c['lap_phase'],(v,m,1)))
                    i*=passage*np.exp(1j*rng.normal(0,0 if training else c['lap_phase'],(v,m,1)))
            arr=np.roll(arr,1,axis=1)
        if c.get('model_clear',False) and not training:self.last_clear=(arr.copy(),i.copy())
        y=i*(self.port/self.norm)
        return y,new,dict(pump_pJ=energy/(self.slope*.25),depletion=(incident-left)/max(1e-20,incident))

    def amplifier(self,raw,state,rng):
        c=self.c;v,m,fs=raw.shape;sl=slice(self.ct,self.ct+fs);rxtype=c['rx']
        if rxtype in ('circular','duplicate'):
            pre=self.rxlevel*np.fft.ifft(np.fft.fft(raw,axis=-1)*self.fband,axis=-1)
        elif rxtype=='direct':
            ext=np.zeros((v,m,self.periods*fs),complex);ext[:,:,sl]=raw
            pre=np.fft.ifft(np.fft.fft(ext,axis=-1)*self.extband,axis=-1)
        else:raise ValueError(rxtype)
        nt=pre.shape[-1];gain=np.exp(state)[:,:,None];e=abs(pre)**2*(self.bright*HPJ/fs)
        acc=np.cumsum(e,axis=-1);sat=c['sat_pj'];out=sat*np.log1p(gain*np.expm1(acc/sat))
        ge=np.maximum(1.,np.divide(np.diff(out,axis=-1,prepend=0),e,
                      out=np.broadcast_to(gain,e.shape).copy(),where=e>1e-16))
        delta=out[:,:,-1]-acc[:,:,-1]
        issue_ps=c.get('issue_ps',(self.slot+1)*c['clock_ps']+1000/c['pitch'])
        rho=np.exp(-issue_ps/c.get('recovery_ps',-1200/np.log(.35)))
        maximum=min(c['cap_gain'],c['gain']+c['trim'])*np.log(10)/10
        state=maximum+(state-delta/sat-maximum)*rho
        clean=pre*np.sqrt(ge)
        h=self.post if nt==fs else self.extpost
        clean=np.fft.ifft(np.fft.fft(clean,axis=-1)*h,axis=-1)
        sigma=np.sqrt(fs*c['nsp']*(ge-1)/(2*self.bright))
        added=sigma*(rng.normal(size=pre.shape)+1j*rng.normal(size=pre.shape))
        noise=np.fft.ifft(np.fft.fft(added,axis=-1)*h,axis=-1)
        ase=HPJ*c['nsp']*float(np.mean(ge-1))*np.sum(abs(h)**2)/self.periods if nt!=fs else HPJ*c['nsp']*float(np.mean(ge-1))*np.sum(abs(h)**2)
        # ASE energy over one accepted packet in each output rail. Continuous
        # bias, rejected ASE outside the optical data aperture and clock drivers
        # are reported as separate unpriced electrical loads.
        ase*=m
        if nt!=fs:
            leakage=np.sum(abs(clean)**2)-np.sum(abs(clean[:,:,sl])**2)
            spill=float(leakage/max(1e-24,np.sum(abs(clean[:,:,sl])**2)))
            y=clean[:,:,sl]+noise[:,:,sl];clean=clean[:,:,sl]
        else:
            spill=0.;y=clean+noise
        edge=c.get('output_shutter_edge_ps',0.)*c['pitch']/1000
        if edge:
            dist=np.minimum((np.arange(fs)+.5)/fs,1-(np.arange(fs)+.5)/fs)
            aperture=np.sin(np.pi/2*np.minimum(1,dist/edge))
            clean=clean*aperture;y*=aperture
        return y,clean,state,float(np.mean(delta.sum(1))/.121),ase/.121,spill


def replay(c,seed=11,calls=12,streams=2,kind='dense',probe='dense',factory=Tile):
    rng=np.random.default_rng(seed);m,k=c.get('m',8),c.get('k',8);n=m*k
    objs=[];weights=[];states=[];means=[];returns=[]
    for a in range(2):
        w=make_w(rng,n,kind[a] if isinstance(kind,(tuple,list)) else kind); obj=factory(c,w,c.get('device_seed',701)+a)
        if c.get('deployment_trim_db',0.):
            obj.c['calibration_trim_db']=obj.c['trim']
            obj.c['trim']+=c['deployment_trim_db']
        if 'max_coupling' in c and any(np.max(np.abs(a))>c['max_coupling'] for a in obj.pumps):
            raise ValueError('Peak normalized pump exceeds the qualified weak compiler range')
        reference=obj.encode(rng.uniform(-np.sqrt(3),np.sqrt(3),(c.get('train_vectors',4),n)))
        if c.get('return_calibration')=='nominal':reference=np.zeros_like(reference[:1])
        _,mean,_=obj.flow(reference,None,None,rng,training=True)
        if hasattr(obj,'finalize_return'):mean=obj.finalize_return(mean)
        copies=min(obj.c['reads'],max(1,int(c.get('reservoir_interleave',1))))
        objs.append(obj);means.append(mean);returns.append([None]*copies);weights.append(w)
        states.append(np.full((streams,m),min(obj.c['cap_gain'],obj.c['gain']+obj.c['trim'])*np.log(10)/10))
    num=np.zeros(2);den=np.zeros(2); bins_num=np.zeros(2); rail=[[],[]];gain=[[],[]];depl=[[],[]];spill=[[],[]]
    in_den=np.zeros(2);worst=[0.,0.];cold=[[],[]];hot=[[],[]]
    window=c.get('record_window',0);trends=[{},{}]
    for u in range(calls):
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),(streams,n))
        if probe=='complex':x=(x+1j*rng.uniform(-np.sqrt(3),np.sqrt(3),(streams,n)))/np.sqrt(2)
        if probe=='aligned':x=np.ones((streams,n))
        if probe=='edge':x[:,1:-1]=0.
        if probe=='weak':x*=.10
        if probe=='very-weak':x*=.01
        if probe=='row-sign':x=np.tile(np.sign(weights[0][u%n]),(streams,1))
        if probe=='chirp-sign':
            ts=(u%23)/23
            phase=2*np.pi*objs[0].freqs.ravel()*ts+np.angle(objs[0].native_phase.ravel())
            x=np.tile(np.where(np.cos(phase)>=0,1.,-1.),(streams,1))
        y=objs[0].encode(x)
        for a,(o,w) in enumerate(zip(objs,weights)):
            true_w=x@w.T;true=o.encode(true_w)
            native=o.decode(y) if hasattr(o,"decode") else np.fft.fft(y,axis=-1)[:,:,:k]/o.fs/o.chirp
            native=native.reshape(streams,n)
            local=o.encode((native.conj() if getattr(o,'conjugates',True) else native)@w.T)
            reservoir=returns[a];read=u%o.c['reads'];key=read%len(reservoir)
            is_cold=read<len(reservoir)
            if is_cold:reservoir[key]=None
            in_den[a]+=np.vdot(y,y).real
            raw,rt,stats=o.flow(y,reservoir[key],means[a],rng)
            (cold if is_cold else hot)[a].append(stats['pump_pJ'])
            if o.c['reads']>1:reservoir[key]=rt
            y,clean,states[a],soa,ase,tail=o.amplifier(raw,states[a],rng)
            err=y-true;ne=np.sum(abs(err)**2,axis=(1,2));de=np.sum(abs(true)**2,axis=(1,2))
            worst[a]=max(worst[a],float(np.sqrt(np.max(ne/np.maximum(1e-24,de)))))
            num[a]+=ne.sum();den[a]+=de.sum()
            if window:
                seg=trends[a].setdefault(str(u//window),[0.,0.,0.,0]);seg[0]+=ne.sum();seg[1]+=de.sum();seg[2]+=stats['pump_pJ'];seg[3]+=1
            if hasattr(o,'decode'):
                ebin=o.decode(err)
            else:
                ebin=np.fft.fft(err,axis=-1)[:,:,:k]/o.fs
            bins_num[a]+=np.vdot(ebin,ebin).real*getattr(o,'logical_samples',o.fs)
            proj=np.sum(clean*local.conj(),axis=(1,2))/np.maximum(1e-24,np.sum(abs(local)**2,axis=(1,2)))
            local_gain_db=20*np.log10(np.maximum(1e-15,abs(proj)))
            gain[a].extend(local_gain_db.tolist())
            rail[a].append((stats['pump_pJ'],soa,ase,stats.get('weight_pJ',0.),stats.get('reference_pJ',0.))); depl[a].append(stats['depletion']);spill[a].append(tail)
            x=true_w
    rows=[]
    for a in range(2):
        arr=np.array(rail[a]);reads=objs[a].c['reads']
        fill=np.mean(cold[a]);refill=np.mean(hot[a]) if hot[a] else fill
        nfill=len(returns[a])
        pump=(nfill*fill+(reads-nfill)*refill)/reads
        soa=arr[:,1].mean();ase=arr[:,2].mean()
        rows.append(dict(gain_statistic_version=2,reservoir_copies=nfill,pump_pJ=pump,pump_cold_pJ=fill,pump_hot_pJ=refill,worst_vector_field_rms=worst[a],
                         full_error_per_input_rms=np.sqrt(num[a]/max(in_den[a],1e-24)),soa_pJ=soa,ase_pJ=ase,core_fJ_per_MAC=(pump+soa+ase)*1000/n**2,
                         ratio_full_field_rms=np.sqrt(num[a]/max(den[a],1e-24)),ratio_native_field_rms=np.sqrt(bins_num[a]/max(den[a],1e-24)),
                         min_local_gain_db=min(gain[a]),median_local_gain_db=float(np.median(gain[a])),
                         mean_depletion=float(np.mean(depl[a])),clean_spill_before_shutter=float(np.mean(spill[a]))))
    for a,obj in enumerate(objs):
        if hasattr(obj,'source_ledger'):rows[a]['source_frontend']=obj.source_ledger
    if hasattr(objs[0],'references'):
        for a in range(2):
            q=np.asarray(rail[a]);R=objs[a].c['reads']
            qh=q[1:,3:].mean(axis=0) if len(q)>1 else q[0,3:]
            pay=(q[0,3:]+(R-1)*qh)/R
            rows[a]['weight_pJ']=float(pay[0]);rows[a]['reference_pJ']=float(pay[1])
    if window:
        for a in range(2):
            rows[a]['read_windows']=[dict(first_read=int(i)*window+1,full_rms=float(np.sqrt(v[0]/max(1e-30,v[1]))),mean_pump_pJ=v[2]/v[3]) for i,v in trends[a].items()]
    o=objs[0];spectra=np.fft.fft(np.asarray(o.pumps),axis=-1)/o.fs
    active=abs(spectra)>max(1e-12,abs(spectra).max()*1e-8)
    scale=getattr(o,'source_grid_scale',1)
    weights=np.rint(o.axis*scale).astype(int)
    address=set()
    for q in range(m):address.update((scale*o.offsets[q]+weights[active[:,q].any(axis=0)]).tolist())
    support=dict(source_grid_GHz=o.c['pitch']/scale,max_tones_per_mask=int(np.max(active.sum(axis=2))),unique_global_addresses=len(address),
                 global_min=min(address) if address else 0,global_max=max(address) if address else 0,
                 all_programmed_nonzero_coefficients=int(active.sum()),peak_normalized_coupling=float(np.max(np.abs(o.pumps))))
    diagnostics={}
    if hasattr(o,'gram'):diagnostics['native_gram_condition']=float(np.max(np.linalg.cond(o.gram)))
    if hasattr(o,'loaded_history'):diagnostics['calibration_frame_full_rms']=o.loaded_history
    if hasattr(o,'compile_report'):diagnostics['last_solver_mean_residual']=np.mean([v['after'] for v in o.compile_report[-m:]]) if o.compile_report else None
    return dict(settings=objs[0].c,stage=rows,N=n,seed=seed,calls=calls,streams=streams,matrix=kind,probe=probe,program_support=support,diagnostics=diagnostics,
                physical_awgr_radix=max(getattr(objs[0],'physical_router_modules',getattr(objs[0].awgr,'modules',[m])),default=0),
                physical_awgr_count=len(getattr(objs[0],'physical_router_modules',getattr(objs[0].awgr,'modules',[m] if m>1 else []))),
                physical_awgr_module_radices=getattr(objs[0],'physical_router_modules',getattr(objs[0].awgr,'modules',[m] if m>1 else [])),
                guides=m,guide_visits=m*objs[0].slot,
                issue_ps=objs[0].c.get('issue_ps',(objs[0].slot+1)*objs[0].c['clock_ps']+1000/objs[0].c['pitch']))


if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--cfg',default='{}');ap.add_argument('--seed',type=int,default=11);ap.add_argument('--calls',type=int,default=12);ap.add_argument('--streams',type=int,default=2);ap.add_argument('--kind',default='dense');ap.add_argument('--probe',default='dense');a=ap.parse_args()
    print(json.dumps(replay(json.loads(a.cfg),a.seed,a.calls,a.streams,a.kind,a.probe),allow_nan=False))
