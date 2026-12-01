"""Independent block-continuity check for the physical external fiber."""
from pathlib import Path
from collections import deque
import json,numpy as np
from physical_stream import PumpStream,rotate
HERE=Path(__file__).resolve().parent

def run():
    rng=np.random.default_rng(773149);sq=[];dummy=object.__new__(PumpStream)
    for Q in (512,1024,1536):
        # Native pulse shape and guard then hold broadband random envelopes
        # of the optical guide. The non-integer word delay crosses blocks.
        K=31;fs=256;T=40.;raw=rng.normal(size=(1,2,Q*K))+1j*rng.normal(size=(1,2,Q*K));freq=np.fft.fftfreq(Q*K)*fs
        raw=rotate(raw,np.exp(-.5*((freq-45)/36)**8));edge=np.sin(.5*np.pi*(np.arange(Q//2)+.5)/(Q//2))**2
        raw[:,:,:Q//2]*=edge;raw[:,:,-Q//2:]*=edge[::-1];blocks=np.split(raw,K,axis=-1);window=np.ones(3*Q);window[:Q//2]=edge;window[-Q//2:]=edge[::-1]
        for lag,extra in ((3,0),(3,Q//2),(3,Q//4),(5,13)):
            history=deque(maxlen=lag+3);z=np.zeros((1,2,Q),complex);delayed=[];filtered=[];GDD=.022
            w=2*np.pi/T*(np.fft.fftfreq(3*Q)*fs-63);H=np.exp(-.5j*GDD*w**2)
            for b in blocks:
                delayed.append(dummy.delayed(history,lag,extra,z));ex=np.concatenate([dummy.delayed(history,lag+k,extra,z) for k in (1,0,-1)],axis=-1);filtered.append(rotate(ex*window,H)[:,:,Q:2*Q]);history.append(b)
            ref=np.pad(raw,((0,0),(0,0),(lag*Q+extra,0)))[:,:,:K*Q];d=np.concatenate(delayed,axis=-1);f=np.concatenate(filtered,axis=-1);w=np.fft.fftfreq(K*Q)*fs;ref_f=rotate(ref,np.exp(-.5j*GDD*(2*np.pi/T*(w-63))**2));sl=slice((lag+2)*Q,-2*Q)
            a=float(np.max(abs(d-ref)));b=float(np.linalg.norm((f-ref_f)[:,:,sl])/np.linalg.norm(ref_f[:,:,sl]));sq.append(dict(Q=Q,bus_delay_samples=lag*Q+extra,integer_delay_max_field_error=a,fiber_GDD_ps2=GDD,finite_block_filter_RMS_error=b));assert a<1e-12 and b<2e-4
    (HERE/'stream-delay-checks.json').write_text(json.dumps(sq,indent=1)+'\n')

if __name__=='__main__':run()
