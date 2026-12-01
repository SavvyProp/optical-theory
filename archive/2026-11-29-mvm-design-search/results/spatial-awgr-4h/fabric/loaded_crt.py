"""Loaded two independent routed MVM stages using the complete native complex field.

A one-shot grid has M² independent native coordinates. All nonlinear rails and
all pump orders propagate jointly through each guide pass. A single saturable
optical amplifier receives the selected broadband bus. The inherited physical
three-wave propagation, amplifier and wall-energy accounting match the local
terminal comparison in the same campaign.
"""
import argparse,json,sys
from dataclasses import replace
from pathlib import Path
from math import prod,ceil
import numpy as np
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent/'monarch'))
from bus_tile import BusTile
from tile_packet import replay
from hierarchy import CRTRouter,layout,compile_batched
from routed_compiler import Fabric,SpectralRouter,perturb
from router import phase_sigma
from interleaved import InterleavedFabric
from circular_port import flow as circular_flow,calibrated as circular_calibrated
from tile_packet import HPJ,propagate


class OpticalHierarchy(BusTile):
    def encode(self,x):
        if self.c.get('chart')!='interleaved':return super().encode(x)
        if self.fab.native!='local':raise ValueError('Use the same local physical field on both native ports.')
        spec=np.zeros((len(x),self.m,self.fs),complex)
        spec[:,:,self.m*np.arange(self.m)]=x.reshape(-1,self.m,self.m)*self.chirp
        return np.fft.ifft(spec,axis=2)*self.fs

    def decode(self,y):
        if self.c.get('chart')!='interleaved':return super().decode(y)
        spec=np.fft.fft(y,axis=2)/self.fs
        return (spec[:,:,self.m*np.arange(self.m)]/self.chirp).reshape(len(y),self.n)

    def make_router(self):
        c=self.c;r=c['radices'];assert prod(r)==self.m
        # Every physical bank in a digit initially shares its complex response.
        # Independent fabrication variation across copies is a separate case.
        stages=[]
        for i,a in enumerate(r):
            led=layout(r)
            db=c['fine_db_list'][i]
            rt=SpectralRouter(a,loss_db=db)
            sigma=phase_sigma(a,c['awgr_xt_db'])
            grid=c['pitch']*(self.m if c.get('chart')=='interleaved' else 1)
            rt=perturb(rt,self.rngdev,phase_rms=sigma,delay_fs=c.get('device_delay_fs',.0),pitch_ghz=grid)
            if c.get('centered_arms') and c['wrapper']=='active' and c.get('chart')=='interleaved':
                off=self.m*.5-(a-1)/(2*a)
                rt=replace(rt,delay_fraction_error=tuple(np.asarray(rt.delay_fraction_error)+off))
            stages.append(rt)
        return CRTRouter(tuple(stages))

    def input(self,raw):
        c=self.c;w=c['wrapper'];f=self.actual
        if w=='active':
            inter=c.get('chart')=='interleaved';scale=self.m if inter else 1;offset=(self.m-1)/2 if inter else 0.
            rawglobal=raw*self.car
            if not inter:
                reordered=np.empty_like(rawglobal);reordered[:,self.wire]=rawglobal;rawglobal=reordered
            y=circular_flow(rawglobal,f.inlet,scale,offset,pitch=c['pitch'],edge_ps=c['commutator_edge_ps'],switch_db=c['switch_db'])
        elif w=='centered':
            long=f.raw_ingress(raw,pitch_ghz=c['pitch'],wrapper='causal')
            ci=round(self.fs*self._input_advance); y=long[:,:,ci:ci+self.fs]
        else:y=f.raw_ingress(raw,pitch_ghz=c['pitch'],wrapper=w)
        # Finite-edge time extraction from the last replicated interval. Any
        # field outside this T gate is discarded. The next stage receives y.
        edge=c['edge_ps']*c['pitch']/1000
        dist=np.minimum((np.arange(self.fs)+.5)/self.fs,1-(np.arange(self.fs)+.5)/self.fs)
        gate=np.sin(np.pi/2*np.minimum(1.,dist/edge)) if edge else 1.
        return y*gate*self.norm*self.port

    def compile(self,w):
        c=self.c;m=self.m;s=self.s;fs=self.fs
        inter=c.get('chart')=='interleaved'
        if inter:
            self.freqs=np.arange(m)[:,None]+m*np.arange(m)[None,:];self.fmax=m*m-1
            self.car=np.exp(2j*np.pi*np.arange(m)[:,None]*self.xgrid)
        if m!=self.k or self.d!=1 or fs<4*self.fmax+8:
            raise ValueError('Full spectral extent and one-shot M² grid required.')
        rad=c['radices']
        def bank(flat,selected):
            calibrated=[];actual=[]
            for i,r in enumerate(rad):
                base=SpectralRouter(r,loss_db=c['coarse_db_list'][i],flat=flat,order=c['filter_order'] if flat else 1,
                                    ring_loss_db=c['ring_db'] if flat else 0.)
                eps=c['demux_phase'] if selected else c['mux_phase']
                grid=c['pitch']*(1 if inter else s)
                rt=perturb(base,self.rngdev,phase_rms=eps,delay_fs=c['device_delay_fs'],pitch_ghz=grid,
                           coupling_rms=c['ring_coupling_sigma'],ring_phase_rms=c['ring_phase_sigma'])
                calibrated.append(rt)
                actual.append(perturb(rt,self.rngdev,phase_rms=c['drift_phase'],delay_fs=c['drift_delay_fs'],pitch_ghz=grid))
            return CRTRouter(tuple(calibrated)),CRTRouter(tuple(actual))
        mux,actual_mux=bank(False,False);dem,actual_dem=bank(c['filter_order']>0,True)
        make=InterleavedFabric if inter else Fabric
        self.raw_cal=make(s,self.awgr,mux,dem,c['native'])
        fin=self.awgr;steadymux=mux;steadydem=dem
        if c['wrapper']=='active':
            fin=circular_calibrated(fin,m if inter else 1,(m-1)/2 if inter else 0.,c['pitch'],c['commutator_edge_ps'],c['switch_db'],fs)
        if c['bus_wrapper']=='active':
            if c['filter_order']>0:raise ValueError('Current active terminal wraps target a bare finite router.')
            scale=1 if inter else s;off=0. if inter else (m-1)/2
            steadymux=circular_calibrated(mux,scale,off,c['pitch'],c['commutator_edge_ps'],c['switch_db'],fs)
            steadydem=circular_calibrated(dem,scale,off,c['pitch'],c['commutator_edge_ps'],c['switch_db'],fs)
        self.fab=make(s,fin,steadymux,steadydem,c['native'])
        actual_in=CRTRouter(tuple(perturb(r,self.rngdev,phase_rms=c['drift_phase'],delay_fs=c['drift_delay_fs'],pitch_ghz=c['pitch']*(m if inter else 1)) for r in self.awgr.stages))
        self.actual=make(s,actual_in,actual_mux,actual_dem,c['native'])
        f=self.freqs.ravel();v=self.fab.output_map(f);self.basis=v/np.linalg.norm(v,axis=0,keepdims=True)
        self.buswidth=self.fmax/2+c['bus_pad'];self.busorder=c['bus_order']
        sterm=1 if inter else s
        self.dmux=c.get('mux_advance',sum((a-1)/(2*a*sterm) for a in rad))
        self.ddem=c.get('demux_advance',len(rad)*c['filter_order']/sterm if dem.flat else self.dmux)
        self.periods=c.get('ext_periods',8);self.eguard=c['bus_wrapper']
        copies=dict(periodic=1,causal=1,centered=1,duplicate=2,copy3=3,copy4=4,active=1)
        if self.eguard.startswith('copy') or self.eguard=='active':
            self.dmux=self.ddem=0.
        self.txlevel=1/np.sqrt(copies[c['wrapper']]);self.outcopies=copies[self.eguard]
        self._input_advance=c.get('input_advance',sum((a-1)/(2*a) for a in rad)/(m if inter else 1))
        # Round to the actual collected sampling grid; the carrier phase is
        # consequently determined by the same aperture on every source rail.
        self._input_advance=round(fs*self._input_advance)/fs if c['wrapper']=='centered' else 0.
        norm=self.txlevel/np.sqrt(self.outcopies)*self.port**2*np.sqrt(self.gain)*self.guidepass**(m-1)
        ht=self.bush(f)*np.exp(2j*np.pi*f*(self.dmux+self.ddem));ph=np.tile(self.chirp,m)
        target=w*(ph/ht)[:,None]*ph[None,:]*np.exp(2j*np.pi*f*self._input_advance)[None,:]
        u,mask,self.compiler_stats=compile_batched(target,self.fab,batch=6)
        self.finite_history=None
        if c.get('finite_steps',0):
            from finite_masks import refine
            u,mask,self.finite_history=refine(self,w,u,mask,c.get('fit_guard',0),c['finite_steps'],c.get('fit_ridge',.005))
        self.global_pumps=u;program=np.zeros((m,m,fs),complex)
        for q in range(m):
            for g in range(m):
                origin=q if inter else s*q
                program[(q-g)%m,q,(u-origin)%fs]=mask[:,q,g]/norm
        self.max_teeth=int(np.max(np.sum(abs(mask)>1e-10,axis=0)))
        self.pumps=list(np.fft.ifft(program,axis=-1)*fs)
        self.nt=fs*(self.periods if self.eguard!='periodic' else 1);self.ff=np.fft.fftfreq(self.nt)*fs
        self.hmux=self.actual.mux_map(self.ff)*np.exp(2j*np.pi*self.ff*self.dmux)
        self.hdem=self.actual.output_map(self.ff)*np.exp(2j*np.pi*self.ff*self.ddem)*self.bush(self.ff)
        carriers=np.arange(m) if inter else s*np.arange(m)
        self.negative_car=np.exp(-2j*np.pi*carriers[:,None]*np.arange(self.nt)/fs)
        self.broad_modes=np.sum(abs(self.bush(self.ff))**2)*fs/self.nt

    def amplifier(self,raw,state,rng):
        # Exact same three-wave-to-SOA plane and accepted-ASE conventions as
        # BusTile; allow enough paid copies to fill long cascaded fine routers.
        if self.eguard in ('causal','periodic','duplicate'):
            return super().amplifier(raw,state,rng)
        if self.eguard=='active':return self.active_terminal(raw,state,rng)
        fs=self.fs;c=self.c;m=self.m;nt=self.nt;glob=raw*self.car
        ext=np.zeros((len(raw),m,nt),complex)
        for j in range(self.outcopies):ext[:,:,(1+j)*fs:(2+j)*fs]=glob/np.sqrt(self.outcopies)
        sel=np.fft.ifft(np.einsum('qf,vqf->vf',self.hmux,np.fft.fft(ext,axis=-1)),axis=-1)
        gain=np.exp(state[:,0])[:,None];power=abs(sel)**2*self.bright*HPJ/fs
        acc=np.cumsum(power,axis=-1);sat=c['sat_pj'];out=sat*np.log1p(gain*np.expm1(acc/sat))
        ge=np.maximum(1.,np.divide(np.diff(out,axis=-1,prepend=0),power,
            out=np.broadcast_to(gain,power.shape).copy(),where=power>1e-16))
        delta=out[:,-1]-acc[:,-1];rho=.35**(c['issue_ps']/1200)
        maxlog=min(c['gain']+c['trim'],c['cap_gain'])*np.log(10)/10
        state=maxlog+(state-delta[:,None]/sat-maxlog)*rho
        def eject(bus):
            return np.fft.ifft(self.hdem[None,:,:]*np.fft.fft(bus,axis=-1)[:,None,:],axis=-1)*self.negative_car
        clean=eject(sel*np.sqrt(ge));sigma=np.sqrt(fs*c['nsp']*(ge-1)/(2*self.bright))
        noise=eject(sigma*(rng.normal(size=sel.shape)+1j*rng.normal(size=sel.shape)))
        sl=slice(self.outcopies*fs,(self.outcopies+1)*fs)
        inside=clean[:,:,sl];spill=max(0.,float((np.linalg.norm(clean)**2/np.linalg.norm(inside)**2)-1.))
        edge=c['output_shutter_edge_ps']*c['pitch']/1000
        d=np.minimum((np.arange(fs)+.5)/fs,1-(np.arange(fs)+.5)/fs)
        ap=np.sin(np.pi/2*np.minimum(1.,d/edge)) if edge else 1.
        ase=HPJ*c['nsp']*float(np.mean(ge[:,sl]-1))*self.broad_modes
        return (inside+noise[:,:,sl])*ap,inside*ap,state,float(delta.mean()/.121),float(ase/.121),spill

    def active_terminal(self,raw,state,rng):
        fs=self.fs;m=self.m;c=self.c;inter=c.get('chart')=='interleaved'
        scale=1 if inter else self.s;off=0. if inter else (m-1)/2
        args=dict(pitch=c['pitch'],edge_ps=c['commutator_edge_ps'],switch_db=c['switch_db'])
        glob=raw*self.car;term=np.empty_like(glob);term[:,(-np.arange(m))%m]=glob
        bus=circular_flow(term,self.actual.mux,scale,off,**args)[:,0]
        gain=np.exp(state[:,0,None]);e=abs(bus)**2*self.bright*HPJ/fs;sat=c['sat_pj']
        acc=np.cumsum(e,axis=-1);out=sat*np.log1p(gain*np.expm1(acc/sat));delta=out[:,-1]-acc[:,-1]
        ge=np.maximum(1.,np.divide(np.diff(out,axis=-1,prepend=0),e,out=np.broadcast_to(gain,e.shape).copy(),where=e>1e-16))
        rho=.35**(c['issue_ps']/1200);maxlog=min(c['gain']+c['trim'],c['cap_gain'])*np.log(10)/10
        state=maxlog+(state-delta[:,None]/sat-maxlog)*rho
        # A fast broadband bandpass after the common SOA is still a finite
        # optical device; include out-of-window spill before the active demux.
        periods=self.periods;nt=fs*periods;sl=slice(2*fs,3*fs);ff=np.fft.fftfreq(nt)*fs
        analog=self.bush(ff)
        def restore(field):
            buf=np.zeros((len(raw),nt),complex);buf[:,sl]=field
            wave=np.fft.ifft(np.fft.fft(buf,axis=-1)*analog,axis=-1)
            projected=np.zeros_like(raw);projected[:,0]=wave[:,sl]
            native=circular_flow(projected,self.actual.demux,scale,off,**args)*self.car.conj()
            leak=max(0.,float(np.linalg.norm(wave)**2/max(1e-30,np.linalg.norm(wave[:,sl])**2)-1.))
            return native,leak
        clean,spill=restore(bus*np.sqrt(ge));sigma=np.sqrt(fs*c['nsp']*(ge-1)/(2*self.bright))
        noise,_=restore(sigma*(rng.normal(size=bus.shape)+1j*rng.normal(size=bus.shape)))
        edge=c['output_shutter_edge_ps']*c['pitch']/1000;t=(np.arange(fs)+.5)/fs
        aperture=np.sin(np.pi/2*np.minimum(1.,np.minimum(t,1-t)/edge)) if edge else 1.
        ase=HPJ*c['nsp']*float(np.mean(ge-1))*self.broad_modes
        return (clean+noise)*aperture,clean*aperture,state,float(delta.mean()/.121),float(ase/.121),spill

    def flow(self,raw,ret,mean,rng,training=False):
        """One-shot square-bank propagation, including residual dark-slot fields."""
        c=self.c;m=self.m;fs=self.fs;v=len(raw)
        if self.d!=1:raise ValueError('This loaded compiler uses square one-shot tile transits.')
        arr=self.input(raw);idler=np.zeros_like(arr)
        # Extract/clear exchange gates each have an unwanted field coefficient
        # 10^(-extinction/20). A dark intermediate guide/lap costs its normal
        # signal loss. Timing slack leaves both switching edges in the guard.
        residual=10**(-c['reset_db']/10)*self.guidepass*np.exp(1j*c.get('reset_phase',.31))
        prev=getattr(self,'previous_registers',None)
        if prev is not None and not training and prev[0].shape==arr.shape:
            arr+=residual*prev[0];idler+=residual*prev[1]
        wanted=np.sqrt(1-10**(-c['reset_db']/10));arr*=wanted
        if c.get('input_vacuum',False) and not training:
            arr+=self.norm*np.sqrt(fs/(2*self.bright))*(rng.normal(size=arr.shape)+1j*rng.normal(size=arr.shape))
        energy=incident=left=0.;new=[]
        for t,mask in enumerate(self.pumps):
            if ret is None or c['reads']==1:
                pp=np.broadcast_to(mask,(v,m,fs)).copy();drive=mask if c['reads']==1 else mask/np.sqrt(1-c['coupler']**2)
            else:
                top=mask-self.refamp*mean[t]
                pp=self.refamp*ret[t]*np.exp(1j*rng.normal(0,c['return_phase'],(v,m,1)))+top
                drive=top/np.sqrt(1-c['coupler']**2)
            energy+=np.sum(abs(drive)**2)/fs;incident+=np.sum(abs(pp)**2)/(v*fs)
            arr=np.ascontiguousarray(arr);idler=np.ascontiguousarray(idler);pp=np.ascontiguousarray(pp)
            propagate(arr.size,arr,idler,pp,c['steps'])
            left+=np.sum(abs(pp)**2)/(v*fs);new.append(pp.mean(axis=0) if training else pp)
            if t<m-1:
                arr*=self.guidepass*np.exp(1j*rng.normal(0,0 if training else c['lap_phase'],(v,m,1)))
                idler*=self.guidepass*np.exp(1j*rng.normal(0,0 if training else c['lap_phase'],(v,m,1)))
            arr=np.roll(arr,1,axis=1)
        self.previous_registers=None if training else (arr,idler)
        return idler*(self.port/self.norm)*wanted,new,dict(pump_pJ=energy/(self.slope*.25),depletion=(incident-left)/max(1e-20,incident))


def settings(rad=(2,5),stride=13,pitch=25.,order=3):
    m=prod(rad)
    # Independent analog stages. Losses here are deliberately favorable, and
    # separate measured-component proxies are exercised in the campaign.
    return dict(radices=tuple(rad),m=m,k=m,stride=stride,pitch=pitch,gain=26.,trim=.4,cap_gain=32.,
                fine_db_list=tuple(.4 if x==2 else .8 for x in rad),coarse_db_list=tuple(.35 if x==2 else .65 for x in rad),
                awgr_xt_db=-24.,mux_phase=.1,demux_phase=.025,device_delay_fs=1.,
                drift_phase=.003,drift_delay_fs=.5,ring_coupling_sigma=.0015,ring_phase_sigma=.005,
                filter_order=order,ring_db=.02,samples=max(512,2**ceil(np.log2(4*((m-1)*stride+m-1)+8))),steps=4,
                wrapper='copy3' if len(rad)>1 else 'duplicate',bus_wrapper='causal',edge_ps=.5,output_shutter_edge_ps=.5,
                native='local',bus_pad=8.,bus_order=6,sat_pj=100.,lap_db=.12,port_db=.6,lap_phase=.002,return_phase=.003,
                clock_ps=200.,issue_ps=(m+1)*100.,spectral_phase=0.,slope=.032,brightness=180000.,reads=96,
                commutator_edge_ps=1.5,switch_db=.03,reset_db=40.,feedback_model='two-edge-reciprocal-register')


def loaded(c,seed,calls=5,streams=2,kind='dense',probe='dense'):
    devices=[]
    def build(config,w,device):
        obj=OpticalHierarchy(config,w,device);devices.append(obj);return obj
    row=replay(c,seed,calls,streams,kind,probe,factory=build)
    row['physical_router']=layout(c['radices'])
    row['physical_awgr_count']=row['physical_router']['total_router_devices']
    row['physical_awgr_radix']=max(c['radices'])
    row['physical_awgr_module_radices']={k:row['physical_router'][k] for k in ['fine_bank_counts','fine_bank_radices','coarse_tree_counts','coarse_tree_radices']}
    row['bus_amplifiers']=1
    row['masks']=[dict(active_teeth_max=d.max_teeth,pump_grid_span=int(d.global_pumps[-1]-d.global_pumps[0]+1),
                       analytic=d.compiler_stats,finite=d.finite_history) for d in devices]
    row['additional_dark_clear_guide_transits']=c['m'];row['native_physical_field_order']=c.get('chart','grouped')
    return row


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--radices',nargs='+',type=int,default=(2,5));p.add_argument('--stride',type=int,default=13)
    p.add_argument('--pitch',type=float,default=25.);p.add_argument('--order',type=int,default=3)
    p.add_argument('--cfg',default='{}');p.add_argument('--seed',type=int,default=12441);p.add_argument('--calls',type=int,default=6);p.add_argument('--streams',type=int,default=2)
    p.add_argument('--kind',default='dense');p.add_argument('--probe',default='dense');p.add_argument('--output',type=Path)
    a=p.parse_args();c={**settings(a.radices,a.stride,a.pitch,a.order),**json.loads(a.cfg)};result=loaded(c,a.seed,a.calls,a.streams,a.kind,a.probe)
    out=json.dumps(result,indent=2,allow_nan=False)+'\n'
    if a.output:a.output.write_text(out)
    else:print(out)
