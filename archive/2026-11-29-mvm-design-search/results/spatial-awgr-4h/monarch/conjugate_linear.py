"""Nonconjugating complex arm from a fixed-tone DFG conjugator and a DFG bank.

A separate frequency-reflected idler band is selected after the fixed guide.
The single restoration pump survives W changes, and its rejected temporal
modes, loss and extracted/depleted photons are charged at every reuse.
"""
import numpy as np
from tile_packet import Tile,HPJ,propagate
from tapered_fit import TaperedFit
from fwm_stage import FWMStage


def return_phase(o,rng,v,m):
    c=o.c;step=c.get('image_phase_step_rad',0.);white=rng.normal(0,c.get('image_return_phase',.006),(v,m,1))
    if not step:return white
    if not hasattr(o,'mono_carrier_drift'):o.mono_carrier_drift=np.zeros((v,m,1))
    o.mono_carrier_drift=c.get('image_phase_memory',1.)*o.mono_carrier_drift+rng.normal(0,step,(v,m,1))
    return white+o.mono_carrier_drift


class DoubleDFG(TaperedFit):
    conjugates=False
    compile=FWMStage.compile
    fit=FWMStage.fit

    def __init__(self,c,w,device):
        self.at=1.;self.kappa=c.get('image_conversion',.55);self.mono=np.arcsinh(self.kappa);self.bridge=10**(-c.get('image_selector_db',1.)/20)
        self.work=self.kappa*self.bridge;self.active_input=None
        super().__init__({**c,'wrapper':c['wrapper'],'cg_steps':0},w,device)
        self.c['cg_steps']=c.get('cg_steps',8);self.basis_in=self.input(self.encode(np.eye(self.n)))/self.norm
        if self.c['cg_steps']:self.fit(w)
        self.program_fields();self.configure_image(c)

    def configure_image(self,c):
        c=self.c
        self.counter=0;self.image_returns=[None]*max(1,min(c.get('image_copies',1),c['image_lifetime']))
        self.image_slope=c.get('image_slope',.12)*c['pitch']/25;self.rescale=np.sqrt(self.image_slope/self.slope)
        fs=self.fs;self.extfreq=np.fft.fftfreq(3*fs)*fs;self.pre_vac=np.flatnonzero((self.axis>=-self.fmax-c.get('image_guard',2))&(self.axis<=c.get('image_guard',2)))
        self.extf_in=self.extfreq-self.fmax/2;self.extf_out=self.extfreq+self.fmax/2
        e=c.get('image_cells',1);dt=c['pitch']/1000;dx=c.get('image_idler_walk_ps',0.)*dt;dp=c.get('image_pump_walk_ps',0.)*dt
        beta=c.get('image_gdd_fs2',0.)*(2*np.pi*c['pitch']*1e-6)**2
        self.Ds=np.exp(.25j*beta*self.extf_in**2/e);self.Di=np.exp(.25j*beta*self.extf_out**2/e-1j*np.pi*self.extf_out*dx/e);self.Dp=np.exp(-1j*np.pi*self.extfreq*dp/e)
        self.center_i=np.exp(1j*np.pi*self.extf_out*dx);self.center_p=np.exp(1j*np.pi*self.extfreq*dp)
        self.cells=e;self.pre_tau=10**(-c.get('image_guide_db',.25)/20);self.pump_tau=10**(-c.get('image_pump_guide_db',.5)/20)

    def program_fields(self):self.effective=np.array(self.pumps).copy()

    def input(self,raw):
        return self.active_input if self.active_input is not None else super().input(raw)

    @staticmethod
    def filt(x,H):return np.fft.ifft(np.fft.fft(x,axis=-1)*H,axis=-1)

    def image(self,raw,rng,training):
        if self.c.get('same_mode_spectral_head',False):
            from same_mode_head import image
            return image(self,raw,rng,training)
        c=self.c;F=self.fs;v=len(raw);m=self.m;T=c['image_lifetime'];phase_index=self.counter%T;key=phase_index%len(self.image_returns);cold=training or phase_index<len(self.image_returns) or self.image_returns[key] is None
        r=c.get('image_coupler',.85);rho=r*10**(-c.get('image_return_db',1.08)/20);p0=self.mono
        drive=p0 if cold else p0-rho*self.pump_tau*p0*np.sqrt(1-c.get('head_assumed_depletion',0.))
        if cold:p=np.full((v,m,F),p0,dtype=complex)
        else:p=np.broadcast_to(drive+rho*self.image_returns[key]*np.exp(1j*return_phase(self,rng,v,m)),(v,m,F)).copy()
        before=float(np.mean(abs(p)**2));self.head_history=getattr(self,'head_history',[])
        cost=m*drive**2/(self.image_slope*.25*(1-r*r if T>1 else 1.))
        src=(self.image_ingress(raw) if hasattr(self,'image_ingress') else Tile.input(self,raw))*self.rescale;idler=np.zeros_like(src)
        if not training and c.get('image_vacuum',True):
            sp=np.zeros_like(src);nn=len(self.pre_vac);sigma=np.sqrt(self.image_slope*HPJ/2)
            sp[:,:,self.pre_vac]=sigma*(rng.normal(size=(v,m,nn))+1j*rng.normal(size=(v,m,nn)));idler=np.fft.ifft(sp,axis=-1)*F
        if c.get('head_echo_segments',0):
            from head_echo import uniform_head
            s,i,p=uniform_head(self,src,idler,p)
        elif self.cells==1 and not c.get('image_pump_walk_ps',0.) and not c.get('image_gdd_fs2',0.) and not c.get('image_idler_walk_ps',0.):
            s=np.ascontiguousarray(src);i=np.ascontiguousarray(idler);p=np.ascontiguousarray(p);propagate(s.size,s,i,p,c.get('image_rk_steps',5));s*=self.pre_tau;i*=self.pre_tau;p*=self.pump_tau
        else:
            sl=slice(F,2*F);z=np.zeros((3,v,m,3*F),complex);z[0,:,:,sl]=src;z[1,:,:,sl]=idler;z[2,:,:,sl]=p;s,i,p=z;i=self.filt(i,self.center_i);p=self.filt(p,self.center_p)
            ds=self.pre_tau**(.5/self.cells);dp=self.pump_tau**(.5/self.cells)
            for _ in range(self.cells):
                s=np.ascontiguousarray(self.filt(s,self.Ds)*ds/self.cells);i=np.ascontiguousarray(self.filt(i,self.Di)*ds/self.cells);p=np.ascontiguousarray(self.filt(p,self.Dp)*dp/self.cells)
                propagate(s.size,s,i,p,c.get('image_rk_steps',2));s=self.filt(s,self.Ds)*(self.cells*ds);i=self.filt(i,self.Di)*(self.cells*ds);p=self.filt(p,self.Dp)*(self.cells*dp)
            s=s[:,:,sl];i=self.filt(i,self.center_i)[:,:,sl];p=self.filt(p,self.center_p)[:,:,sl]
        if not training:
            ret=p.mean(axis=-1,keepdims=True);end=float(np.mean(abs(p)**2));coherent=float(np.mean(abs(ret)**2));self.image_returns[key]=ret;self.counter+=1
            self.head_history.append((before,end,coherent,self.pump_tau,float(cost)))
        bleed=c.get('image_filter_leak_db',-99.)
        if bleed>-90:
            # Leak is the original data on a DETUNED carrier. Propagate it
            # only inside a numerical window that can represent this carrier.
            separation=c.get('image_separation_bins',self.fmax+4)
            if separation+self.fmax>=self.fs/2:raise ValueError('Raise time sampling to contain leaking image and data bands')
            i+=src*np.exp(-2j*np.pi*separation*np.arange(F)/F)*10**(bleed/20)
        if getattr(self,'return_both',False):return s/self.rescale,self.bridge*i/self.rescale,float(cost)
        return self.bridge*i/self.rescale,float(cost)

    def flow(self,raw,ret,mean,rng,training=False):
        image,mono=self.image(raw,rng,training);self.active_input=image
        try:y,out,stats=Tile.flow(self,raw,ret,mean,rng,training)
        finally:self.active_input=None
        stats['reference_pJ']=mono;stats['pump_pJ']+=mono;return y,out,stats
