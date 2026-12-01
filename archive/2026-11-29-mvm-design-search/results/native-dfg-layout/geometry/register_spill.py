"""Propagate off-time feedback-register light through the SOA and bandpass."""
import json
import math

import numpy as np

from register_feedback import HERE,TP,MM_PS,handoff,make_window,scatter


latest=None
parent=handoff.OpticalStage
colour=make_window(1.5,.03)


class ExtendedStage(parent):
    def branch_window(self,b,y,mode):
        global latest
        if b==0:self.extended=np.zeros((len(y),5*self.ns),complex)
        factor=self.amp/(np.sqrt(self.B)*self.norm)
        if b==0:self.extended[:,self.ns:2*self.ns]+=y*factor
        else:
            s=b*TP/self.B;off=round(s*self.ns/TP)
            t=(np.arange(self.ns)+.5)*TP/self.ns
            a=10**(-.03/20)
            loop=10**(-((TP*MM_PS-1.9)*.03/10)/20)
            mem=np.zeros_like(y)
            for lap in range(4):
                c,d=scatter(t+TP*lap,s,1.5,40.)
                x=y if lap==0 else 0.
                pulse=a*(c*x+d*mem)
                mem=a*loop*(d*x-c*mem)
                start=self.ns-off+lap*self.ns
                self.extended[:,start:start+self.ns]+=pulse*factor
        latest=self.extended
        return super().branch_window(b,y,mode)


def amplifier(wave,amp,rng):
    y=latest
    n=wave.shape[1]
    if y.shape[1]!=5*n:raise ValueError('Time-frame mismatch')
    np.testing.assert_allclose(y[:,n:2*n],wave,atol=1e-10,rtol=1e-10)
    en=abs(y)**2*amp.pb*handoff.PHOTON_PJ/n
    acc=np.cumsum(en,axis=1)
    g=np.exp(amp.state[:,None])
    out=np.log1p(g*np.expm1(acc/amp.sat))*amp.sat
    delta=np.diff(out,axis=1,prepend=0)
    gi=np.maximum(1.,np.divide(delta,en,out=np.broadcast_to(g,en.shape).copy(),where=en>1.e-20))
    wall=float(np.mean(out[:,-1]-acc[:,-1])/handoff.SOA)
    amp.state=amp.available+(amp.state-(out[:,-1]-acc[:,-1])/amp.sat-amp.available)*amp.rho
    noise=(rng.normal(size=y.shape)+1j*rng.normal(size=y.shape))*np.sqrt(n*amp.nsp*(gi-1)/(2*amp.pb))
    return y*np.sqrt(gi),noise,wall


def selector(wave,padding,frames=12):
    n=wave.shape[1]//5
    arr=np.zeros((len(wave),frames*n),complex)
    arr[:,3*n:8*n]=wave
    f=np.fft.fftfreq(frames*n,1/n)
    p=np.clip(np.minimum((f+.5+padding)/2+.5,(64-.5+padding-f)/2+.5),0,1)
    out=np.fft.ifft(np.fft.fft(arr)*(.5-.5*np.cos(np.pi*p)))
    kept=out[:,4*n:5*n]
    spill=1-handoff.energy(kept)/handoff.energy(out)
    return kept,spill


if __name__=='__main__':
    handoff.OpticalStage=ExtendedStage
    handoff.window=colour
    handoff.amplify=amplifier
    handoff.select=selector
    records=[]
    for seed in (101,36117,9026,9283):
        records.append(handoff.simulate(seed,4.,False,calls=96,margin=(.26,.29)))
        (HERE/'register-physical-spill.json').write_text(json.dumps(dict(seeds=records),indent=2)+'\n')
