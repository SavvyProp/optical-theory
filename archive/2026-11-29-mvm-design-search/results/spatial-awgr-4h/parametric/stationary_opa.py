"""All-stationary cross-bank DFG MVM with an optical-restoration pump per output or group."""
from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch
import math
import sys
import numpy as np
from physical import HERE,Config,OPA,Chain,UnfilteredPump,SerialPump,delay_area,V_MM_PER_PS,site_prices
# Choose the campaign's physical stationary routing model explicitly.
sys.path.insert(0,str(HERE.parent/'fabric'))
from stationary_run import setup
import banked_star
BaseBanks=banked_star.NativeBanks

def pair_code(f,style):
    C=np.zeros((f,f),complex)
    for j in range(f//2):
        C[j,2*j]=C[f-1-j,2*j]=1/math.sqrt(2)
        C[j,2*j+1]=1j/math.sqrt(2);C[f-1-j,2*j+1]=-1j/math.sqrt(2)
        if style=='quadratic':
            phase=np.exp(1j*np.pi*j*j/(f//2));C[j]*=phase;C[f-1-j]*=phase.conjugate()
    return C

class RestoredBank(BaseBanks):
    def __init__(self,c,W,device,*,o,ch):
        h=c['banks'];F=c['native_lines'];self.hermitian=o.scheme=='real-quadrature'
        if c.get('model_fit'):raise ValueError('This operating point uses a direct compiler.')
        self.cap=pair_code(F,o.pair_phase) if self.hermitian else None
        if self.hermitian:
            if F%2 or c['chirp']!=0.:raise ValueError('Paired quadratures use an even base with flat optical phase')
            big=np.kron(np.eye(h),self.cap);W=big@W@big.T
        super().__init__(c,W,device)
        cfg=Config(modes=h,teeth=F,parallel=1,bright=c['bright'],gain_db=c['gain_db'],trim_db=c['trim_db'],
                   cap_db=c['cap_db'],samples_per_tooth=self.FS/F,min_samples=self.FS,
                   spacing_ghz=c['pitch'],code='flat',noise=c['noise'],vacuum=c['source_vacuum'],
                   slot_ps=max(200.,2300./c['pitch']),terminal_pad=4.,terminal_roll=2.)
        self.gain_cell=SerialPump(cfg,device,opa=o,chain=ch) if ch else UnfilteredPump(cfg,device,opa=o)
        if self.gain_cell.fs!=self.FS or self.gain_cell.ns!=self.ns:raise ValueError('Restoration and matrix time bases disagree.')
        # Keep any input image-rejection filter separate. Output sees exactly
        # the existing causal native terminal filter used by the matrix compiler.
        self.gain_cell.out_filter=self.out_h
        self.obs=[];self.last_target=None
    def encode(self,x):
        if self.hermitian:
            x=(x.reshape(len(x),self.h,self.f)@self.cap.T).reshape(len(x),self.n)
        y=super().encode(x);self.last_target=y;return y
    def decode(self,y):
        x=super().decode(y)
        return (x.reshape(len(x),self.h,self.f)@self.cap.conj()).reshape(len(x),self.n) if self.hermitian else x
    def amplifier(self,raw,state,rng):
        y,clean,recovery,cost,ase=self.gain_cell.amplify(raw,state,rng)
        c=self.c;edge=c['output_shutter_ps']*c['pitch']/1000;t=self.u
        margin=c.get('restorer_read_margin_ps',0.)*c['pitch']/1000
        z=np.clip(np.minimum(t+margin,1+margin-t)/edge,0,1) if edge else ((t>=-margin)&(t<1+margin)).astype(float)
        floor=10**(-c.get('read_extinction_db',40.)/10);sh=np.sqrt(floor+(1-floor)*np.sin(.5*np.pi*z)**2)
        y=y*sh;clean=clean*sh
        target=self.last_target
        if target is not None and y.shape==target.shape:
            err=y-target;den=np.vdot(target,target).real
            self.obs.append((den,np.vdot(err,err).real,np.sum(abs(err[...,self.sl])**2)))
        spill=np.sum(abs(clean[...,~self.pumpwin])**2)/max(1e-20,np.sum(abs(clean)**2))
        return y,clean,recovery,cost,ase,spill

def audit(geo,o,ch):
    h=geo['h'];g=ch.group if ch else 1;groups=h//g;p=site_prices()
    lens=[o.length_mm*(ch.length_ratio**j if ch else 1.) for j in range(g)];w=sum(lens);link=ch.link_mm if ch else .5
    extra=dict(removed_terminal_gain=-h*p['gain_die'],restoring_guides=groups*w*p['ppln']/5.,
               restoration_adddrop=2*h*p['triplexer'],native_input_filter=(o.terminal_filter_area_mm2*h if o.prefilter_kind!='none' else 0.),
               common_pump_ports=groups*.0762,pump_fiber_fanout=.75*(.1+.127*(2*groups-1)),phase_and_access=groups*.12+(2*h+groups)*.132,
               group_data_alignment=groups*sum(delay_area(w-L+(g-1)*link,1) for L in lens) if g>1 else 0.,
               series_high_links=groups*(g-1)*link*.11)
    flight=(w+(g-1)*link+2.4)/V_MM_PER_PS;period=geo['issue_ps']
    return dict(occupied_optical_mm2=geo['area_mm2']+sum(extra.values()),base_optical_mm2=geo['area_mm2'],restoration_components_mm2=extra,
                high_onchip_flight_ps=flight,positive_synchronous_pump_storage=bool(period>flight),
                additional_offchip_fiber_m=(period-flight)*.00020,restoration_pump_reservoirs=groups,restoring_guides=h)

def physical(c,geo,o,ch,seed,calls,kind='dense'):
    instances=[]
    def make(*args,**kwargs):
        obj=RestoredBank(*args,**kwargs,o=o,ch=ch);instances.append(obj);return obj
    with patch.object(banked_star,'NativeBanks',make):r=banked_star.replay(c,seed,calls,1,kind)
    layout=audit(geo,o,ch);n=r['n']
    if not layout['positive_synchronous_pump_storage']:raise ValueError('Pump route does not fit the scheduled vector period')
    # The original extraction gates remain active. Widening the terminal
    # shutter adds two margins of bias on each of the H output electrodes.
    gate=geo['sum_gate_on_ps_per_vector']/50+2*c.get('restorer_read_margin_ps',0.)*c['banks']/50
    rate=1000/geo['issue_ps']
    for s,sim in zip(r['layers'],instances):
        s['restoration_pump_pj']=s.pop('soa_pj');den,full,native=np.sum(sim.obs[-calls:],axis=0)
        s.update(native_time_window_rms=math.sqrt(native/den),entire_3T_rms=math.sqrt(full/den),
                 including_1V_gates_fj=s['reused_core_fj']+gate*1000/n**2,
                 other_power_headroom_mw_at_10=(10-s['reused_core_fj']-gate*1000/n**2)*n**2*rate/1000)
        s['restoring_pump_history']={k:float(np.mean([z[k] for z in sim.gain_cell.ledger])) for k in sim.gain_cell.ledger[0]}
    r.update(opa=asdict(o),chain=asdict(ch) if ch else None,base_geometry=geo,restoration_layout=layout,rate_gvec_s=rate,tops=2*n*n*rate/1000)
    return r
