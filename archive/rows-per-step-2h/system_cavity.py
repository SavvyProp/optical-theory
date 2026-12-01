"""Screen time-dependent capture and release in a short row-bus loop.

The loop coherently averages K temporal bins. A short passive box of width
T/K removes its FSR aliases after release. This deliberately favorable screen
feeds the DFG's direct weak-field cross products and omits optical walkoff,
terminal loss, physical output switching and electrical path deskew.
"""
from pathlib import Path
import json
import numpy as np
from input_replay import electrode_transfer,T,NG,C,MACS
from system_replay import HERE,PORT,F,D


def trial(K,group,slot,access,fraction,raw,truth,ideal=False):
    fs=raw.shape[-1];n=4096
    lap_ps=T/K;delta=fs//K
    loop_len=lap_ps*C/NG
    el=(loop_len-access)*fraction
    if el<.12:return None
    t=np.arange(n)*slot/n
    stages=np.r_[1/np.arange(1,K+1),1/np.arange(K+1,0,-1)]
    levels=2*np.arcsin(np.sqrt(stages))/np.pi
    bias=np.mean(levels)
    active=np.minimum((t/lap_ps).astype(int),len(levels)-1)
    goal=np.where(t<(2*K+1)*lap_ps,levels[active],bias)
    response=electrode_transfer(el,group,slot,n)
    inverse=response.conj().mean(axis=0)/((abs(response)**2).mean(axis=0)+(.024*el/23)**2)
    voltage0=np.fft.irfft(np.fft.rfft(goal-bias)*inverse,n=n)
    v=np.clip(voltage0,-8.,8.)
    angle=bias+np.fft.irfft(response*np.fft.rfft(v),n=n)
    if ideal:angle=np.tile(goal,(group,1))
    price=float(np.mean(v**2)*slot/(50*.65))
    lap_field=1. if ideal else 10**(-(.15+(loop_len-el)*.036/10)/20)
    receipts=[]
    for g in sorted(set([0,group//2,group-1])):
        state=np.zeros((len(raw),delta),complex)
        released=[]
        for j in range(2*K+1):
            times=j*lap_ps+(np.arange(delta)+.5)*T/fs
            a=(2*np.arcsin(np.sqrt(stages[j]))/np.pi+np.zeros(delta) if ideal else
               np.interp(times,t,angle[g],period=slot))*np.pi/2
            data=raw[:,j*delta:(j+1)*delta] if j<K else 0.
            if j>=K:released.append(np.sin(a)*state)
            state=lap_field*(np.sin(a)*data+np.cos(a)*state)
        field=np.concatenate(released,axis=1)
        cs=np.cumsum(np.pad(field,((0,0),(1,0))),axis=1)
        # Central T exactly fits inside the released plateau of T+T/K.
        output=(cs[:,delta:]-cs[:,:-delta])/delta
        output=output[:,:fs]
        fit=np.sum(output*truth.conj()[:,None])/(fs*np.sum(abs(truth)**2))
        rms=np.linalg.norm(output/fit-truth[:,None])/(np.linalg.norm(truth)*np.sqrt(fs))
        receipts.append((abs(fit),rms))
    return dict(K=K,group=group,slot_ps=slot,available_loop_mm=loop_len,access_mm=access,
        electrode_mm=el,rf_pj_per_group_slot=price,unclipped_v_peak=float(np.max(abs(voltage0))),
        insertion_per_lap_db=-20*np.log10(lap_field),modes_tested=len(truth),
        weakest_calibrated_field=float(min(x[0] for x in receipts)),
        mean_mask_inverse_power=float(np.mean([1/x[0]**2 for x in receipts])),
        largest_relative_field_rms=float(max(x[1] for x in receipts)),
        per_site_gain_error=receipts)


def main():
    rng=np.random.default_rng(104358);fs=512;nvec=192
    x=(rng.uniform(-np.sqrt(3),np.sqrt(3),(nvec,D))@PORT.T)
    pumps=(rng.normal(size=(nvec,F))+1j*rng.normal(size=(nvec,F)))/np.sqrt(2*F)
    truth=np.sum(pumps*x.conj(),axis=1)
    raw=np.fft.ifft(pumps,n=fs,axis=1)*np.fft.ifft(x,n=fs,axis=1).conj()*fs**2
    rows=[]
    for K in (2,4,8):
        for group in (1,2,4,8,16,32):
            for slot in (112.,145.,180.):
                for access in (0.,.5,1.5):
                    for frac in (.55,.85,1.):
                        r=trial(K,group,slot,access,frac,raw,truth)
                        if not r:continue
                        r['rf_fj_mac_64']=r['rf_pj_per_group_slot']*np.ceil(66/group)*16*1000/MACS
                        r['rf_fj_mac_32']=r['rf_pj_per_group_slot']*np.ceil(33/group)*32*1000/MACS
                        rows.append(r)
    controls=[trial(k,1,180.,0.,1.,raw,truth,True) for k in (2,4,8)]
    assert max(z['largest_relative_field_rms'] for z in controls)<1.e-11
    out=HERE/'replay/cavity-screen.json'
    out.write_text(json.dumps(dict(controls=controls,settings=rows),indent=1)+'\n')

if __name__=='__main__':main()
