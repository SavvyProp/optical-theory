"""Continuous analog filters, chopped output and two-reservoir dynamic SOA gain.

One true physical native pulse arrives at each interval of the clock calendar.
Filter states and fast/slow gain deficits carry over across independent inputs.
The egress receives no clean re-encoding. Optional alpha_H tracks phase induced
by the time-dependent carrier deficit with one fixed calibrated reference gain.
"""
import ctypes,hashlib,os,subprocess,tempfile
import numpy as np
from numpy.ctypeslib import ndpointer
from scipy import signal
from tile_packet import HERE,HPJ,group_delay
from loaded_fit import LoadedTaper
src=HERE/'soa_time.c';name=hashlib.sha256(src.read_bytes()).hexdigest()[:14];so=f'/tmp/optical-awgr-soa-{name}.so'
if not os.path.exists(so):
    fd,tmp=tempfile.mkstemp(suffix='.so');os.close(fd);subprocess.run(['cc','-O3','-std=c99','-shared','-fPIC',str(src),'-o',tmp,'-lm'],check=True);os.replace(tmp,so)
amp=ctypes.CDLL(so).soa;D=ctypes.c_double;A=ndpointer(dtype=np.float64,flags='C_CONTIGUOUS');amp.argtypes=[ctypes.c_long,ctypes.c_long,A,A,A,A,D,D,D,D,D,A];amp.restype=None


class StreamAmp(LoadedTaper):
    def __init__(self,c,w,device):
        self.live=False;super().__init__(c,w,device);self.live=True;self.tick=0;self.states={}
        fs=self.fs;k=self.k
        def poles(order,bw):
            if order==0:return np.array([[1,0,0,1,0,0]],complex)
            sos=signal.butter(order,2*bw/fs,output='sos').astype(complex)
            phase=np.exp(2j*np.pi*(k-1)/2*np.arange(3)/fs)
            sos[:,:3]*=phase;sos[:,3:]*=phase;return sos
        bp=self.bo;ba=(k-1)/2+c.get('post_bwp',c['bwp']);self.sos=[poles(c['order'],bp),poles(c['after_order'],ba)]
        delay=group_delay(bp,c['order'])+group_delay(ba,c['after_order']);self.cut=round(delay*fs)
        # One fixed fractional-sample capture reference is included explicitly.
        self.reference_phase=np.exp(-2j*np.pi*(k-1)/2*self.cut/fs)
        _,h=signal.sosfreqz(self.sos[1],worN=4096,whole=True);self.noise_gain=float(np.mean(abs(h)**2))

    def chain(self,inp,j,key):
        s=self.sos[j];sig=inp.shape[:-1];zi=self.states.get(key)
        if zi is None:zi=np.zeros((len(s),*sig,2),complex)
        y,z=signal.sosfilt(s,inp,axis=-1,zi=zi);self.states[key]=z;return y

    def amplifier(self,raw,state,rng):
        if not self.live:return super().amplifier(raw,state,rng)
        c=self.c;v,m,F=raw.shape;clocks=c.get('issue_pattern_ps',[c['issue_ps']]);issue=clocks[self.tick%len(clocks)];self.tick+=1
        T=1000/c['pitch'];dt=T/F;ns=round(issue/dt)
        if ns<self.cut+F:raise ValueError('Next injection precedes physical output shutter closure')
        z=np.zeros((v,m,ns),complex);z[:,:,:F]=raw;pre=self.chain(z,0,'pre')
        energy=np.ascontiguousarray(abs(pre)**2*self.bright*HPJ/F);gg=np.empty_like(energy);delta=np.empty((v,m))
        if not hasattr(self,'fast'):
            self.fast=np.zeros((v,m));self.slow=np.zeros((v,m))
        mx=min(c['cap_gain'],c['gain']+c['trim'])*np.log(10)/10
        amp(v*m,ns,energy,gg,self.fast,self.slow,mx,c['sat_pj'],c.get('fast_fraction',0.),np.exp(-dt/c.get('fast_tau_ps',15.)),np.exp(-dt/c.get('slow_tau_ps',1143.)),delta)
        field=pre*np.sqrt(gg);ah=c.get('alpha_H',0.)
        if ah:field*=np.exp(-.5j*ah*(np.log(gg)-mx+c.get('calibrated_gain_phase_db',0.)*np.log(10)/10))
        clean=self.chain(field,1,'clean');noise=np.sqrt(F*c['nsp']*(gg-1)/(2*self.bright))*(rng.normal(size=z.shape)+1j*rng.normal(size=z.shape));noise=self.chain(noise,1,'noise')
        sl=slice(self.cut,self.cut+F);opt=clean[:,:,sl]*self.reference_phase
        ase=HPJ*c['nsp']*np.sum(gg-1)/v*self.noise_gain
        tail=(np.sum(abs(clean)**2)-np.sum(abs(opt)**2))/max(1e-30,np.sum(abs(opt)**2))
        return (opt+noise[:,:,sl]*self.reference_phase)*self.gate,opt*self.gate,mx-self.fast-self.slow,float(np.mean(delta.sum(1))/.121),float(ase/.121),float(tail)
