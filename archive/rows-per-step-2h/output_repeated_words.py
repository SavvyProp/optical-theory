"""Screen all-passive pulse replication before the row buses and a shorter FIR."""
import argparse
import json
from pathlib import Path
import numpy as np
from output_clock import natural_output_ports
from output_natural import finite_source
from output_optics import (C_MM_PS,GROUP_INDEX,OutputSettings,T_PS,_interleave,
                           output_preemphasis)
from output_trials import Probe

HERE=Path(__file__).resolve().parent


def fit(w,y):
    shape=np.vdot(y,w)/np.vdot(y,y)
    return float(abs(shape)),float(np.linalg.norm(w-shape*y)/(abs(shape)*np.linalg.norm(y)))


def screening(seed,fs=512):
    probe=Probe(seed,fs=fs,calls=4)
    ratio=10.**(-.036*T_PS*C_MM_PS/GROUP_INDEX/10./20.)
    results=[]
    for R in (1,2,4):
        s=OutputSettings(fold=R,router='natural')
        for n in (1,2,3):
            coeff=tuple(ratio**np.arange(n))
            for H in ((1.875,2.,2.25,2.5) if n==1 else (.875,1.,1.125,1.25,1.5,2.)):
                trials=[]
                # Release is compiled into a per-row phase reference. Search
                # for a full external T-word on the finite FIR plateau.
                start=max(.75,(n+H-1+(R-1)/R)/2-.375)
                for release in np.arange(round(start*16)/16,start+.8125,.0625):
                    x=probe.records(R,0,H,release,coeff,1.)
                    out=sum(_interleave(v*np.exp(2j*np.pi*o*probe.t),o,s,fs)
                            for o,v in enumerate(x))
                    gain,error=fit(out[:,fs:2*fs],probe.ref[:,fs:2*fs])
                    trials.append(dict(fold=R,word_copies=n,hold=H,release=release,
                        fit_gain=gain,scalar_fitted_native_rms=error,
                        matrix_pump_times_one_unattenuated_period=n/gain**2,
                        required_front_gain_increase_db=float(10*np.log10(n)) if n>1 else 0.))
                results.append(min(trials,key=lambda x:x['scalar_fitted_native_rms']))
    return results


def check(seed,R,n,H,release,S,G,fs=512):
    ratio=10.**(-.036*T_PS*C_MM_PS/GROUP_INDEX/10./20.)
    x,y,_=finite_source(seed,R,H,release,fs,3,copy_products=tuple(ratio**np.arange(n)),
                        pump_compensation=1.)
    s=OutputSettings(fold=R,router='natural',offset_stride=G,slot_ps=S)
    x=x*output_preemphasis(s)[None,:,None,None,None]
    z,diag=natural_output_ports(x,s,fs,6700.,3.)
    gain,error=fit(z[...,fs:2*fs],y)
    return dict(fold=R,word_copies=n,hold=H,release=release,slot_ps=S,stride=G,
                gain=gain,post_shutter_pre_PSA_fitted_rms=error,
                matrix_pump_times_one_unattenuated_period=n/gain**2,
                wrong_routes_and_vectors_rms=diag['foreign_field_rms_in_word'])


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--out',type=Path,default=HERE/'output_repeated_words.json')
    ap.add_argument('--seed',type=int,default=40761)
    args=ap.parse_args()
    result=dict(training_seed=args.seed,cases=screening(args.seed),validation=[])
    args.out.write_text(json.dumps(result,indent=1)+'\n')
    for R in (1,2,4):
        for n,H in ((1,2.),(1,2.5),(2,1.),(3,1.)):
            row=next(q for q in result['cases'] if q['fold']==R and q['word_copies']==n and q['hold']==H)
            print(R,n,H,row,flush=True)
            for S,G in ((112.,1),(144.,1),(180.,8)):
                result['validation'].append(check(args.seed+5033,R,n,H,row['release'],S,G))
        args.out.write_text(json.dumps(result,indent=1)+'\n')

if __name__=='__main__':
    main()
