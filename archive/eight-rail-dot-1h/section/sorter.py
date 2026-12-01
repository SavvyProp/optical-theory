"""Conditioning and finite loaded traces for the causal native input interleaver."""
from dataclasses import asdict
import json

import numpy as np
from bus import F,HERE,Config
from finite import Window,simulate_finite


def primitives(rows,end):
    # Dimensionless, flat perfect-phase-match weak integral. A causal lossless
    # interleaver contributes one delayed input copy per residue Fourier phase.
    # Test equal static rectangular weight apertures extending to end*T.
    k=np.arange(rows)
    j=np.arange(F)
    target=k[:,None]+j
    mats=[]
    for r in range(rows):
        p=np.arange(F)+r  # one independent 132-address mask on each residue
        d=p[:,None,None]-target[None,:,:]
        response=np.zeros(d.shape,complex)
        for step in range(rows):
            start=step/rows
            stop=min(1+start,end)
            window=stop-start
            phase=np.exp(2j*np.pi*(j-r)*start)/rows
            response+=phase[None,None,:]*np.sinc(d*window)*window*np.exp(1j*np.pi*d*(start+stop))
        mats.append(response.reshape(F,-1).T)
    matrix=np.concatenate(mats,axis=1)
    sigma=np.linalg.svd(matrix,compute_uv=False)
    return dict(rows=rows,pump_stop_words=end,largest_sv=float(sigma.max()),
        smallest_sv=float(sigma.min()),condition=float(sigma.max()/sigma.min()),
        median_sv=float(np.median(sigma)),below_0p1=int((sigma<.1).sum()))


def main():
    results=dict(idealized_compiler=[primitives(r,end) for r in (2,4) for end in (1,1.125,1.25,1.375,1.5,1.625,1.75)])
    (HERE/'sorter-conditioning.json').write_text(json.dumps(results,indent=2)+'\n')
    for rows in (2,4):
        d=(rows-1)/rows
        for tail in (0,d/2,d,d+.10):
            c=Config(rows=rows,groups=2,calls=2,seed=2055177,nodes=36,length_mm=9.,
                     gain_db=51.,brightness=500000*10)
            win=Window(physical_input_sorter=True,pump_tail_words=tail,average_words=2.25+d,
                       release_start_words=1.10+d,periods=7,mux_taps=256,
                       registration="linear",calibration_iterations=2)
            data=simulate_finite(c,win)
            with (HERE/'sorter-window.jsonl').open('a') as f:f.write(json.dumps(data)+'\n')
            print(rows,tail,data['supplied_weight_fj_mac'],data['relative_finite_word_field_rms'],flush=True)


if __name__=="__main__":main()
