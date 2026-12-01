"""Observe all padded receiver samples from a test-local copy of the frozen solver."""
import argparse
import inspect
import json
import sys
from pathlib import Path

import numpy as np

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
import finite
from bus import Config


def observer():
    source=inspect.getsource(finite.simulate_finite)
    replacements={
        "np.zeros((c.calls,3*f.per_word),complex)":"np.zeros((c.calls,samples),complex)",
        "longread=np.arange(stop-f.per_word,stop+2*f.per_word)":"longread=np.arange(samples)",
    }
    for old,new in replacements.items():
        if source.count(old)!=1:
            raise RuntimeError("The frozen waveform readout no longer matches its test observer.")
        source=source.replace(old,new)
    ns=vars(finite).copy()
    exec(compile(source,str(HERE/"observation_only.py"),"exec"),ns)
    return ns["simulate_finite"]


def run(periods, teeth, seed, out, challenge):
    full=observer()
    fs=528
    cfg=Config(groups=teeth,calls=3,seed=seed,nodes=24,rows=1,depth=8,length_mm=9.,
        gain_db=50.,brightness=500000*10**.9,mid_loss_db=.15,input_excess_db=.49,
        output_excess_db=1.05+.15794,return_db=1.7,return_field=.71,challenge=challenge)
    w=finite.Window(per_word=fs,periods=periods,average_words=2.25,release_start_words=1.1,
        mux_taps=256,registration="linear",calibration_iterations=1)
    groups=np.round(np.linspace(0,131,teeth)).astype(int)
    if len(np.unique(groups))!=len(groups):raise ValueError("Repeated group.")
    rec=0
    for ix in np.array_split(groups,max(1,int(np.ceil(teeth/5)))):
        _,record=full(cfg,w,group_ids=ix,return_record=True)
        rec+=record
    origin=fs+round(w.release_start_words*fs)
    u=((np.arange(periods*fs)-origin)/fs+periods/2)%periods-periods/2
    power=abs(rec)**2
    energy=power[:,(u>=0)&(u<1)].sum(axis=1)
    def ratio(mask):
        return (power[:,mask].sum(axis=1)/energy).tolist()
    tau=180/(1000/24)
    missing=(u<-1)|(u>=2)
    adjacent=[]
    for n in range(-7,8):
        if n==0:continue
        # Full lit native window and conservative 12 ps RF/OPA shoulder check.
        left=n*tau
        if left-.3<min(u) or left+1+.3>max(u):continue
        adjacent.append(dict(slot_offset=n,active_word=ratio((u>=left)&(u<left+1)),
            wide_guard=ratio((u>=left-.3)&(u<left+1+.3))))
    data=dict(periods=periods,samples_per_word=fs,output_teeth=teeth,
        seed=seed,challenge=challenge,whole_central_word_energy=energy.tolist(),
        outside_three_word_over_central=ratio(missing),adjacent=adjacent,
        edge_half_word_over_central=ratio(abs(u)>periods/2-.5))
    if "restored" in out.stem:
        sys.path.insert(0,str(HERE.parents[1]))
        sys.path.insert(0,str(HERE.parents[2]/"2026-11-29-mvm-design-search/results/spatial-awgr-4h/parametric"))
        from gates import field_trace
        from system import Candidate,System,output_amplifier,gating
        settings=json.loads((HERE.parents[1]/"qualification/201-folded-low.json").read_text())["settings"]
        case=System(**settings)
        device=Candidate(loss_db=case.gain,input_gain_db=case.front,output_length_mm=case.output_amp_length,
            output_nominal_extra_db=case.output_extra_db,output_coupler=case.output_coupling,
            output_feed_loading=case.output_feed,guard_ps=case.amp_guard,brightness=case.brightness,
            eta=case.amp_eta,terminal_pad=case.terminal_pad,return_db=case.source_return)
        amp=output_amplifier(case,device,seed+277)
        gate=gating(case,fs)[0]
        # Repeat the same sampled rail into each independent gain guide. This
        # measures lit-word gain with this loading, for the energy denominator.
        intended=rec[:,(origin+np.arange(-fs,2*fs))%(periods*fs)]
        restored=[]
        for signal in intended:
            _,clean=amp.apply(np.broadcast_to(signal,(1,8,3*fs))*gate)
            restored.append(np.sum(abs(clean[0,0,fs:2*fs])**2))
        bright_gain=np.asarray(restored)/energy
        tau_ps=180.
        clock,fields,_=field_trace(case.gate_length,1000/24,2)
        t=(u-.5)*1000/24
        nearest=(t+tau_ps/2)%tau_ps-tau_ps/2
        leakage=np.array([np.interp(nearest,clock,row,left=0,right=0) for row in fields])**2
        leakage=leakage.max(axis=0)
        leakage=leakage+10**(-case.gate_floor_db/10)*(1-leakage)
        dark=missing & (abs(nearest)>(1000/24)/2+12.5)
        dark_output=(power[:,dark]*leakage[None,dark]).sum(axis=1)/np.asarray(restored)
        data.update(lit_central_energy_gain_db=(10*np.log10(bright_gain)).tolist(),
            outside_crop_and_dark_unpumped_over_restored_intended=dark_output.tolist(),
            assumed_max_dark_opa_power_gain=1.0,gate_floor_db=case.gate_floor_db)
    out.write_text(json.dumps(data,indent=2)+"\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("periods",type=int);parser.add_argument("teeth",type=int)
    parser.add_argument("seed",type=int);parser.add_argument("name")
    parser.add_argument("--challenge",default="dense")
    a=parser.parse_args()
    run(a.periods,a.teeth,a.seed,HERE/(a.name+".json"),a.challenge)
