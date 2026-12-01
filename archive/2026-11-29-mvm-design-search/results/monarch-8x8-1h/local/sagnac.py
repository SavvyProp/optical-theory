"""Counterpropagating balanced type-0 arms in one reflecting Sagnac PPLN per site.

The weak-signal reverse grating follows the conjugated, reversed fabricated
profile. A shared all-pass pump equalizer is synthesized on the diagonal SHG
slice, with the orthogonal high-frequency superport recombined on extraction.
Reflection routing loss and equalizer loss are explicit sensitivities. The
cross-direction nonlinear terms are assumed mismatched and facets reflectionless.
"""
import json
import numpy as np
from type0_port import PairedCRT, HERE, config, run
from crt import CRT

class SagnacCRT(PairedCRT):
    def transfers(self, mismatch):
        p=self.pair
        z=(np.arange(p.M)+.5)/p.M-.5
        unit=np.sinc(mismatch/(2*np.pi*p.M))
        wave=np.exp(-1j*mismatch[...,None]*z)*p.highatt**(z+.5)
        return [unit*np.mean(wave*profile,axis=-1) for profile in (p.chi,p.chi[::-1].conj())]
    def program(self,w):
        p=self.pair;n=self.span
        q=self.f
        # At given pump frequency the equalizer acts on all signal/idler pairs alike.
        df=(q/2-self.grid.mean())*self.cfg['spacing_ghz']/1000
        beta=.004*self.cfg['device_model'].get('length_mm',21)/21
        hf,hb=self.transfers(p.dpump-(2*np.pi*df)**2*beta)
        self.eq=np.exp(1j*np.angle(hf*hb.conj())) if self.cfg['equalize'] else np.ones(self.ns)
        self.trans=10**(-self.cfg['equalizer_db']/20)
        x=self.grid[:,None];y=self.grid[None,:];qix=(x+y)*n
        hf,hb=self.transfers(p.dpump[qix]-p.dfund[x*n]-p.dfund[y*n])
        hb*=self.eq[qix]*self.trans
        self.mismatch=float(np.linalg.norm((hf-hb)*w)/np.linalg.norm((hf+hb)*w))
        self.spill=0.
        CRT.program(self,w/((hf+hb)*.5*p.nativeend**self.stations))
    def eq_apply(self,w,back=False):
        return np.fft.ifft(np.fft.fft(w,axis=-1)*(self.eq.conj() if back else self.eq),axis=-1)*self.trans
    def one_mix(self,s,i,p):
        dev=self.pair;hf=dev.chi
        r=-self.eq_apply(p)
        self.spill=max(self.spill,float(np.sum(abs(r[...,~self.pumpwin])**2)/max(1e-30,np.sum(abs(r)**2))))
        a,b=dev.arm((s+i)/np.sqrt(2),p)
        dev.chi=hf[::-1].conj()
        try:
            c,d=dev.arm((s-i)/np.sqrt(2),r)
        finally:
            dev.chi=hf
        a*=dev.real_r[0];c*=dev.real_r[1]
        s[:]=(a+c)/np.sqrt(2);i[:]=(a-c)/np.sqrt(2)
        p[:]=(b-self.eq_apply(d,back=True))/2

if __name__=='__main__':
    with (HERE/'sagnac.jsonl').open('w') as dst:
        for src in ('chen5','sidewall'):
            for pitch in (25.,50.):
                for equal,low_loss,high_loss in ((False,0.,0.),(True,0.,0.),(True,.20,.25),(True,.50,.65)):
                    if src=='sidewall':
                        d=dict(profile='fit-0',length_mm=21.,mult=3,native_db_cm=.25,high_db_cm=.9,phase_error=.002)
                    else:
                        ll=5.
                        d=dict(profile='qpm12',length_mm=ll,extra_walk=(.164-3.75034/21)*ll,
                            intrinsic_shg21=20.44*2.1**2,native_db_cm=.76,high_db_cm=.69,mult=4,phase_error=.002)
                    c=config(pitch,d,11893,calls=4)
                    c.update(equalize=equal,equalizer_db=high_loss,pump_guard=.06,port_db=1.4+low_loss,lap_db=.15+low_loss)
                    result=run(c,SagnacCRT)
                    trial=SagnacCRT(c);trial.program(np.ones((64,64)))
                    v={'source':src,'config':c,'equalized_difference_over_sum':trial.mismatch,'result':result}
                    dst.write(json.dumps(v,allow_nan=False)+'\n');dst.flush()
