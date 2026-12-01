"""Finite-register and filter leakage into a released 40 ps native window.

Both runs retain same realized stimulated guide fields, intervector recirculation
and adjacent packets. Source histories differ only in whether idler gates can
drop light during the fifteen circulation visits and the two dark clears. This
isolates the inactive-output contribution absent from the archive's single-slot
model. Equivalent group delay, ideal 40 ps output sampling and a linear-band
selector are assumed. The off-slot ASE of the SOA is not propagated here.
"""
import json
from pathlib import Path

import numpy as np
from scipy.special import ndtr

from residual import compare


def rect(t,start,end):
    return ndtr((t-start)*2.5631/1.5)-ndtr((t-end)*2.5631/1.5)


def test(seed,er):
    rate=9.6
    width=384
    grid=640
    period=18*grid
    dt=1/rate
    length=55*period
    pre=np.zeros((4,2,length),complex)
    def capture(b,vec,visit,field):
        start=(18*vec+5*visit)*grid
        # The final drop gate selects a 40 ps computation packet. Program every
        # other instant between events to circulate; dark clears dump the residue.
        if visit==15:
            pre[b,0,start:start+width]+=field[:width]
        else:
            pre[b,1,start:start+len(field)]+=field
    compare(seed,er,capture)
    summed=np.zeros((2,length),complex)
    abs_t=(np.arange(length)+.5)*dt
    start_time=15*5*grid*dt
    # Rectangles can begin/end across a coordinate boundary. Use one spare
    # empty window on either end of a local frame to retain the finite edges.
    t=(abs_t-start_time+200)%1200-200
    lo=np.arctan(10**(-er/20))
    swing=np.pi/2-2*lo
    for b in range(4):
        adv=b*10
        if adv:
            first=lo+swing*rect(t,0,adv)
            second=lo+swing*rect(t,80-adv,80)
            short=np.roll(pre[b]*np.cos(first),int((40-adv)*rate),axis=1)
            long=np.roll(pre[b]*np.sin(first),int((80-adv)*rate),axis=1)
            out=(short*np.cos(second)+long*np.sin(second))*10**(-.06/20)
        else:
            out=np.roll(pre[b],width,axis=1)
        summed+=out/2
    f=np.fft.fftfreq(length,dt)*40
    roll=2.;pad=4.
    z=np.clip(np.minimum((f+.5+pad)/roll+.5,(64-.5+pad-f)/roll+.5),0,1)
    filt=.5-.5*np.cos(np.pi*z)
    # Wrapping np.roll/FFT is harmless on measured interior vectors; explicitly
    # omit the leading and trailing vectors from the 40-vector sequence.
    indices=(18*np.arange(5,35)[:,None]+75)*grid+width+np.arange(width)
    r={}
    for label,raw in [('before_native_filter',summed),('after_native_filter',np.fft.ifft(np.fft.fft(summed)*filt))]:
        wanted,unwanted=raw[:,indices]
        r[label]=dict(relative_rms=float(np.linalg.norm(unwanted)/np.linalg.norm(wanted)),
            worst_vector=float(np.max(np.linalg.norm(unwanted,axis=1)/np.linalg.norm(wanted,axis=1))))
    return dict(seed=seed,er_db=er, measured_interior_vectors=30, **r)


if __name__=='__main__':
    results=[test(seed,er) for seed in (101,36117) for er in (30,40)]
    Path(__file__).with_suffix('.json').write_text(json.dumps(results,indent=2)+'\n')
