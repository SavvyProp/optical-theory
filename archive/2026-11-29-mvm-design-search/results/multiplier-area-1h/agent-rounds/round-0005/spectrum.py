"""Resolved spectrum of two repeating 4.533 ns weight-port frames."""
import numpy as np
import loaded as l
from scipy.signal import resample

def limit(p,cap):
    samples=12*l.N
    slot=10*samples//3
    frame=34*slot
    width=2*samples
    freq=np.fft.fftfreq(frame,d=40/samples) # THz relative to lowest pump carrier
    inside=np.abs(freq-(l.N-1)*.025)<=3.25
    budget=[];new=[]
    for s,qs in p:
        wave=np.zeros(frame,complex)
        starts=(np.arange(len(qs))*3%34)*slot
        for start,q in zip(starts,qs):
            wave[start:start+width]=resample(q,width)
        spec=np.fft.fft(wave);power=abs(spec)**2
        order=np.flatnonzero(inside)[np.argsort(power[inside])[::-1]]
        kept=order[:cap]
        sums=np.cumsum(power[order])/power.sum()
        budget.append(dict(in_span_energy=float(sums[-1]),fraction_in_cap=float(sums[cap-1]),
                      lines_for_90pct_in_span=int(np.searchsorted(sums,.9)+1)))
        filtered=np.zeros_like(spec);filtered[kept]=spec[kept]
        reconstructed=np.fft.ifft(filtered)
        new.append((s,np.array([resample(reconstructed[t:t+width],2*l.NS) for t in starts])))
    return new,budget

def measure(cap):
    rng=np.random.default_rng(l.SEED+2)
    ws,x=l.inputs(rng,4)
    z=x.T.copy();budgets=[]
    for w in ws:
        p,b=limit(l.pumps(w,27),cap);budgets.append(b)
        raw,_=l.sfg(p,z,'weak',edge=0.)
        z=raw*np.sqrt(l.ETA/l.BRIGHT)*10**(27/20)
    truth=x.T@ws[0].T@ws[1].T
    scale=np.vdot(z,truth)/np.vdot(z,z)
    return dict(layout='opposite-slip',B=4,useful_MACs_per_stage=4*l.N**2,
        model='weak isolated two-stage with resolved weight-port cap per branch in 6.5 THz, repeating W, most energetic spectral lines. Zero outside accepted weight windows.',
        frame_ps=34*400/3,resolution_GHz=1000/(34*400/3),lines_per_branch=cap,stages=budgets,
        two_stage_rms=l.rel(z,truth),best_postfit_scalar_rms=l.rel(scale*z,truth),
        **l.row_common())
if __name__=='__main__':
    for cap in [256,516]:
        row=measure(cap);l.save(row);print(cap,row['two_stage_rms'],row['best_postfit_scalar_rms'],row['stages'],flush=True)
