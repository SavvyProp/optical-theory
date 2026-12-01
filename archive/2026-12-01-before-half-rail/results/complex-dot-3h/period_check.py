"""Energy reaching each converter outside the three-word handoff, over one issue."""
import numpy as np
from routing_complex import output_clock,T


def full_period(parts,port,d,sim,fs,route):
    from transport import interleave
    T=port.word_ps
    rails,fold=port.rails,port.teeth//d.rows
    issue=route['issue_ns']*1000
    slot=round(route['slot_ps']/T*fs)
    samples=round(issue/T*fs)
    release=(np.arange(rails)*fold+fold-1)*slot
    line=np.zeros((sim.calls,samples),complex)
    for r in range(rails):
        for o in range(fold):
            for a in range(fold):
                w=np.pad(parts[r,o,a],((0,0),(0,fs)))
                w=interleave(w,port.row_carrier(a,d.conjugate_output)%fold,fold,fs,d.filter_phase,d.filter_delay_fs,T)
                # Lift all sources to the common pre-destination reference.
                w=w*10**(route['output_db'][r*fold+o]/20)
                off=(r*fold+o+fold-1-a)*slot-sim.words//2*fs
                for lap in range(off//samples,(off+w.shape[-1]-1)//samples+1):
                    lo=max(0,lap*samples-off);hi=min(w.shape[-1],(lap+1)*samples-off)
                    line[:,off+lo-lap*samples:off+hi-lap*samples]+=np.roll(w[:,lo:hi],lap,axis=0)
    t,clock,_=output_clock(rails,fold,route['slot_ps'],issue,d.gate_mm,d.gate_width,word=T)
    time=np.arange(samples)/fs*T
    outside=core=0.
    for r in range(rails):
        transfer=np.interp(time,t,clock[r],period=issue)
        # In 'after' and 'both' the last shutter is after conversion. Its
        # rejection outside the pump pulse also applies to any passive leakage.
        w=line*transfer*10**(-route['output_db'][r*fold+fold-1]/20)
        rel=(np.arange(samples)-release[r]+samples//2)%samples-samples//2
        outside+=np.sum(abs(w[:,(rel< -fs)|(rel>=2*fs)])**2)/fs
        core+=np.sum(abs(w[:,(rel>=0)&(rel<fs)])**2)/fs
    return dict(before_gain_outside_three_words=float(outside),before_gain_core=float(core),
                outside_to_core_ratio=float(outside/max(core,1e-30)),period_samples=samples)
