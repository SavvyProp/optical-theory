"""Fixed resolved-line cap over an entire repeated weight frame, favorable to fresh W."""
import numpy as np
from scipy.signal import resample
from loaded_test import r,fb,l
def resolve(p,cap):
    per=768
    slot=2560
    frame=slot*34
    start=(np.arange(33)*3%34)*slot
    freq=np.fft.fftfreq(frame,40/per)
    ins=np.flatnonzero(abs(freq-1.575)<=3.25)
    plans=[];stats=[]
    for s,m in p:
        wave=np.zeros(frame,complex)
        for k,v in zip(start,m):
            wave[k:k+2*per]=resample(v,2*per)
        sp=np.fft.fft(wave)
        selected=ins[np.argsort(abs(sp[ins]))[-cap:]]
        frac=np.sum(abs(sp[selected])**2)/np.sum(abs(sp)**2)
        clipped=np.zeros_like(sp)
        clipped[selected]=sp[selected]/np.sqrt(frac)
        wave2=np.fft.ifft(clipped)
        # Equal entire-frame energy including light dumped between wanted packets.
        inside=np.array([wave2[k:k+2*per] for k in start])
        stats.append(dict(retained_spectral_fraction=frac,
            energy_in_open_windows_fraction=np.sum(abs(inside)**2)/np.sum(abs(wave2)**2),
            whole_frame_energy_ratio=np.vdot(wave2,wave2).real/np.vdot(wave,wave).real))
        plans.append((s,resample(inside,2*l.NS,axis=1)))
    return plans,stats
def test(B,seed):
    ws,x=l.inputs(np.random.default_rng(seed),B)
    if B==1:x=x.real*np.sqrt(2)
    plans=r.fields(ws,x,'weak',4)
    truth=l.to_time(x.T@ws[0].T@ws[1].T,l.NS)
    rows=[]
    for cap in [256,516]:
        for a,mode in enumerate(['native-only','extended-idler']):
            y=l.to_time(x.T,l.NS)
            stages=[]
            for pair in plans:
                weights,stats=resolve(pair[a],cap)
                stages.append(dict(branches=stats,whole_frame_weight_optical_pJ=r.energy(pair[a])))
                y=r.response(weights,y,'weak')
            scale=np.vdot(y,truth)/np.vdot(y,y)
            rows.append(dict(**r.common(B,seed,mode),model='fixed line cap, repeated W, isolated weak SFG, noiseless fixed gain, aligned causal filters, closed-slot residual ideally dumped',resolved_cap_per_weight_port=cap,resolution_GHz=1000/(34*400/3),total_span_THz=6.5,stages=stages,two_stage_full_rms=l.rel(y,truth),best_possible_scalar_full_rms=l.rel(scale*y,truth)))
    return rows
if __name__=='__main__':
    rows=test(1,r.SEED+1)+test(4,r.SEED+4)
    r.save(rows)
    for row in rows:print(row['B'],row['resolved_cap_per_weight_port'],row['compiler'],row['two_stage_full_rms'],row['best_possible_scalar_full_rms'])
