"""Stationary DFG banks with calibrated narrow-band integrated or shared external erbium gain."""
from dataclasses import dataclass,asdict
from pathlib import Path
from unittest.mock import patch
import math
import sys
import numpy as np
from scipy.optimize import brentq
HERE=Path(__file__).resolve().parent
for sub in ['gain-sharing','fabric']:sys.path.insert(0,str(HERE.parent/sub))
from stationary_run import setup
import banked_star as bank
from banked_star import HPJ
from dual import jones
Base=bank.NativeBanks

@dataclass(frozen=True)
class Er:
    platform:str='fiber'
    pump_optical_mw:float=11.
    laser_to_pump:float=.4
    grouped:int=2
    facet_each_db:float=.85
    psr_each_db:float=.55
    pdg_db:float=.45
    span_gain_droop_db:float=1.5  # assumed gain deviation at the native band edges
    ripple_db:float=.4
    nf_db:float=5.5
    lifetime_ns:float=8.e6
    fiber_m:float=20.
    beta2_ps2_m:float=-.022
    residual_delay_fs:float=25.
    fiber_nonlinearity_per_W_km:float=3.
    compensation_gdd_ps2:float=0.
    compensation_loss_db:float=0.
    compensation_beta3_ps3:float=0.
    residual_rotation_rad:float=.01
    target_bias_db:float=.23
    psat_multiplier:float=1.

def fixture(q):
    if q.platform=='fiber':
        # Two measured power/gain/compression pairs on the same EDFA. Between
        # the endpoints this is a log-pump interpolation, at the native center.
        if not 11<=q.pump_optical_mw<=54:raise ValueError('Outside the two characterized pump endpoints')
        z=math.log(q.pump_optical_mw/11)/math.log(54/11)
        return 25.+12*z,10**((2.5+8.5*z)/10)*q.psat_multiplier
    if q.platform=='integrated':
        if q.grouped!=1:raise ValueError('The integrated source supports a single TE waveguide')
        # Multi-tooth measured center range ~18–21 dB near 1531 nm. Compressing
        # input of -10 dBm is the separate single-line device measurement.
        return 20.,5.*q.psat_multiplier
    raise ValueError('Unsupported erbium device')

class DopedBank(Base):
    def __init__(self,c,W,device,*,er):
        q=self.er=er
        h,F=c['banks'],c['native_lines'];g=q.grouped
        if h%g or g not in (1,2):raise ValueError('Each gain unit must receive a complete group of native rails')
        self.units=h//g;self.group=g;self.G0,psat=fixture(q);self.H0=self.G0*math.log(10)/10
        self.P=psat*(1-2*math.exp(-self.H0))/math.log(2);self.rng_er=np.random.default_rng(device+25989)
        psr=q.psr_each_db if g==2 else 0.
        self.at=10**(-(q.facet_each_db+psr+.5*q.compensation_loss_db)/20)
        self.g0_pol=np.array([10**(q.pdg_db/40),10**(-q.pdg_db/40)]) if g==2 else np.ones(1)
        if g==2:
            self.enter=np.stack([jones(10**(-30/20),self.rng_er.uniform(0,2*np.pi)) for _ in range(self.units)])
            self.exit=np.stack([jones(10**(-30/20),self.rng_er.uniform(0,2*np.pi)) for _ in range(self.units)])
        else:self.enter=self.exit=np.ones((h,1,1),complex)
        self.phase=self.rng_er.uniform(0,2*np.pi)
        self.freq_F=F;self.pitch=c['pitch'];self.acq=c['issue_ps']/1000.
        target_mw=F*g*c['bright']*HPJ/self.acq / self.at**2
        self.nom_h=self.H0-target_mw*(1-math.exp(-self.H0))/self.P
        if self.nom_h<math.log(2):raise ValueError('Target output exceeds nominal EDFA pump/compression range')
        self.nom_h=min(self.H0,self.nom_h)
        # Invert the static measured/specified Jones matrix and the assumed
        # complex spectral transfer in the native dense matrix coefficients.
        stat=self.exit@np.diag(self.g0_pol)@self.enter
        ww=np.einsum('gij,gjkn->gikn',np.linalg.inv(stat),W.reshape(self.units,g,F,h*F)).reshape(h*F,h*F)
        line=self.response(np.arange(F),False)
        ww=ww.reshape(h,F,h*F)/line[None,:,None]
        extgain=self.nom_h*10/math.log(10)+40*math.log10(self.at)-q.target_bias_db
        cc=dict(c,gain_db=extgain,trim_db=0.,cap_db=50.,model_fit=0)
        super().__init__(cc,ww.reshape(h*F,h*F),device)
        self.xfer=self.response(self.freq,False);self.spectral=self.response(self.freq,True)
        self.hstate=None;self.eg=[];self.trained_mw=None
    def response(self,f,amplitude_only):
        F=self.freq_F;q=self.er;u=(f-(F-1)/2)/(F/2);omega=2*np.pi*(f-(F-1)/2)*self.pitch/1000
        gd=-q.span_gain_droop_db*np.minimum(u**2,25.)+q.ripple_db*np.cos(np.pi*1.5*u+self.phase)
        amp=10**(gd/20)
        if amplitude_only:return amp
        return amp*np.exp(.5j*(q.beta2_ps2_m*q.fiber_m+q.compensation_gdd_ps2)*omega**2+
                          1j*q.compensation_beta3_ps3*omega**3/6)
    def flow(self,*args,**kw):
        raw,rt,st=super().flow(*args,**kw)
        if kw.get('training') or len(args)>=5 and args[4]:
            v=raw.reshape(len(raw),self.units,self.group,self.ns)
            z=self.at*np.einsum('gij,agjt->agit',self.enter,v)*self.g0_pol[None,None,:,None]
            power=np.mean(np.sum(abs(np.fft.ifft(np.fft.fft(z,axis=-1)*self.spectral,axis=-1))**2,axis=(2,3)),axis=0)*self.bright*HPJ/self.FS/self.acq
            # Stationary gain under the directly simulated mean input. The
            # four calibration inputs are computed, then frozen for this W.
            self.trained_mw=power
            self.equilibrium=np.array([brentq(lambda hh:self.H0-hh-p*math.expm1(hh)/self.P,-5.,self.H0+1) for p in power])
            if self.hstate is None:self.hstate=self.equilibrium
        return raw,rt,st
    def amplifier(self,raw,state,rng):
        q=self.er;v=len(raw);g=self.group;h=self.h
        z=raw.reshape(v,self.units,g,self.ns)*self.at
        z=np.einsum('gij,agjt->agit',self.enter,z)*self.g0_pol[None,None,:,None]
        # Static second-order dispersion is compensated in the programmed W.
        # Residual differential group delay and Jones drift act after calibration.
        zz=np.fft.fft(z,axis=-1)*self.xfer
        if g==2:
            delay=q.residual_delay_fs*1e-3
            omega=2*np.pi*(self.freq-(self.f-1)/2)*self.pitch/1000
            zz[:,:,1]*=np.exp(-1j*omega*delay)
        z=np.fft.ifft(zz,axis=-1)*np.exp(.5*self.hstate)[None,:,None,None]
        length=q.fiber_m/1000*(1-np.exp(-self.hstate))/np.maximum(self.hstate,1.e-6)
        power_W=abs(z)**2*self.bright*HPJ/(1000/self.pitch)
        kerr=q.fiber_nonlinearity_per_W_km*length[None,:,None,None]*np.sum(power_W,axis=2,keepdims=True)
        z=z*np.exp(1j*kerr)
        if g==2:
            angle=self.rng_er.normal(0,q.residual_rotation_rad,(v,self.units,1))
            z=np.stack([np.cos(angle)*z[:,:,0]+np.sin(angle)*z[:,:,1],
                        -np.sin(angle)*z[:,:,0]+np.cos(angle)*z[:,:,1]],axis=2)
        generated=np.mean(np.sum(abs(z)**2,axis=(2,3)),axis=0)*self.bright*HPJ/self.FS/self.acq
        ratio=self.acq/q.lifetime_ns
        self.hstate=self.hstate+ratio*(self.H0-self.hstate-(generated-self.trained_mw)/self.P)
        def emit(x):
            y=self.at*np.einsum('gij,agjt->agit',self.exit,x).reshape(raw.shape)
            y=np.fft.ifft(np.fft.fft(y,axis=-1)*self.out_h,axis=-1)
            t=self.u;edge=self.c['output_shutter_ps']*self.pitch/1000;pad=self.c.get('erbium_shutter_margin_ps',1.)*self.pitch/1000
            sh=np.sin(.5*np.pi*np.clip(np.minimum(t+pad,1+pad-t)/edge,0,1))
            off=10**(-self.c.get('output_shutter_er_db',30.)/10)
            return y*np.sqrt(off+(1-off)*sh**2)
        clean=emit(z);y=clean
        if self.c['noise']:
            nsp=10**(q.nf_db/10)/2
            # Propagate a spectral ASE source per amplified polarization. The
            # already populated input vacuum supplies its half-quantum part.
            dg=np.maximum(0,np.exp(self.hstate)[None,:,None,None]*self.g0_pol[None,None,:,None]**2*self.spectral[None,None,None,:]**2-1)
            zz=rng.normal(size=z.shape)+1j*rng.normal(size=z.shape)
            input_loss_vacuum=.5*(1-self.at**2)*(dg+1)
            noise=np.fft.ifft(np.fft.fft(zz,axis=-1)*np.sqrt(self.FS*(max(0,nsp-.5)*dg+input_loss_vacuum)/(2*self.bright)),axis=-1)
            y=clean+emit(noise)
        self.eg.append(dict(average_output_mw_per_amp=generated.tolist(),max_nonlinear_phase_rad=float(np.max(abs(kerr))),
                            loaded_center_gain_db=(self.hstate*10/math.log(10)).tolist()))
        cost=self.units*q.pump_optical_mw/self.er.laser_to_pump*self.acq
        return y,clean,state,cost,0.,float(np.sum(abs(clean[...,~self.pumpwin])**2)/max(1e-15,np.sum(abs(clean)**2)))

def run(c,layout,q,seed,calls):
    hold=[]
    def factory(*args,**kwargs):
        o=DopedBank(*args,**kwargs,er=q);hold.append(o);return o
    with patch.object(bank,'NativeBanks',factory):
        r=bank.replay(c,seed,calls,1)
    n=r['n'];h=c['banks'];group=q.grouped;g=h//group
    gate=layout['sum_gate_on_ps_per_vector']/50 + h*2*c.get('erbium_shutter_margin_ps',1.)/50
    for st,sim in zip(r['layers'],hold):
        st['total_erbium_pump_electrical_pj']=st.pop('soa_pj')
        st.update(including_1V_gates_fj=st['reused_core_fj']+gate*1000/n**2,
            design_nominal_center_gain_db=sim.nom_h*10/math.log(10),
            stationary_gain_per_amp_db=(sim.equilibrium*10/math.log(10)).tolist(),
            realized_mean_optical_output_mw=float(np.mean([z['average_output_mw_per_amp'] for z in sim.eg])),
            peak_sampled_Kerr_phase_rad=max(z['max_nonlinear_phase_rad'] for z in sim.eg))
    extra=-.75*h+(.04*g if group==2 else 0.)+2*.0381*g+.75*(.1+.127*(2*g-1))+.2*g
    if q.platform=='integrated':
        from footprint import delay_area
        extra+=g*(delay_area(100.,1)+.7)
    r.update(erbium=asdict(q),physical_gain_modules=g,total_occupied_pic_mm2=layout['area_mm2']+extra,base_layout=layout,
             valid_shutter_model_version=2, modeled_external_gain_path_latency_ns=(q.fiber_m*1.47/.299792458 if q.platform=='fiber' else 0.),
             gain_system_footprint=('external fiber module unpriced in die area' if q.platform=='fiber' else 'dimensioned active spiral, pump ports and coupling'),
             classification='device-anchored on-axis power/gain; assumed full-band transfer, polarization stability, and laser wall efficiency')
    return r
