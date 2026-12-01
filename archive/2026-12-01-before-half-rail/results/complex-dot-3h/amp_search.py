"""Screen nondegenerate conversion and pre-gain on finite, independent complex words."""
import argparse
from dataclasses import asdict
import json
from pathlib import Path
import time
import numpy as np
from complex_mvm import Port,complex_normal
from guide_search import OUT,save
from sideband import Gain,Sideband


def probe(rng,width,converting,db,length,gap,guard,coupling,seed,brightness=500000.,calls=10):
    p=Port(width,width)
    g=Gain(db=db,length=length,gap=gap,guard=guard,coupling=coupling,brightness=brightness)
    a=Sideband(p,g,converting,seed)
    # The front sees native brightness. The output must restore native brightness.
    scale=10**(-db/20) if converting else 1.
    x=complex_normal(rng,(calls,p.size))
    # Fixed per-tooth response using separate weak pilots. Apply its inverse
    # to the launch for an output cell, or the receiver for a front cell.
    pilot=a.clean_transfer()[p.active]/10**(db/20)
    resolved=pilot[::-1] if converting else pilot
    a.peak_w=0
    launched=(x/resolved.conj()[::-1] if converting else x)*scale
    w=a.encode_wave(p.encode(launched))
    w+=a.vacuum_field(w.shape)
    z=a.apply(w)
    norm=1. if converting else 10**(db/20)
    decoded=p.decode(np.fft.fft(z[...,a.sl],axis=-1)[...,:p.slots]/a.fs)/norm
    if not converting:
        decoded=decoded/resolved
    target=x[:,::-1].conj() if converting else x
    proj=np.sum(decoded*target.conj())/np.sum(abs(target)**2)
    e=np.linalg.norm(decoded-proj*target)/(abs(proj)*np.linalg.norm(target))
    return dict(width=width,conjugating=converting,db=db,length=length,guard=guard,gap=gap,
                coupling=coupling,seed=seed,calls=calls,gain_db=float(20*np.log10(abs(proj))),
                complex_coordinates_rms=float(e),pump_pj_per_rail=a.meter()['amortized_pj'],
                peak_w=a.peak_w,pilot_edge_min_ratio=float(np.min(abs(resolved))))


def run():
    path=OUT/'amp-trials.jsonl'
    index=sum(1 for _ in path.open()) if path.exists() else 0
    rng=np.random.default_rng(93581+index)
    best={}
    while not json.loads((OUT/'guide-progress.json').read_text())['complete']:
        conv=bool(index%2)
        width=int(rng.choice([64,128],p=[.24,.76]))
        db=float(rng.choice([29,32,35,38,41,44] if conv else [0,4,7,10,13,16]))
        key=(conv,width,db)
        if key in best and rng.random()<.50:
            _,length,guard,gap,coupling=best[key]
            length=np.clip(length*rng.uniform(.8,1.25),.45,12.)
            coupling=np.clip(coupling+rng.normal(0,.04),.4,.88)
            gap=int(np.clip(gap+rng.choice([-4,0,4]),8,40))
            guard=np.clip(guard+rng.uniform(-.6,.6),1.,7.)
        else:
            length=np.exp(rng.uniform(np.log(1.8 if conv else .45),np.log(11. if conv else 3.)))
            coupling=rng.uniform(.42,.88);gap=int(rng.choice([8,16,24,32]));guard=rng.uniform(1.,6.)
        result=probe(rng,width,conv,db,float(length),gap,float(guard),float(coupling),int(rng.integers(2**30)))
        score=result['pump_pj_per_rail']*(1+max(0.,result['complex_coordinates_rms']-.12)*25
                                        +max(0.,-result['gain_db']-1.2)*2)
        if key not in best or score<best[key][0]:
            best[key]=(score,length,guard,gap,coupling)
        with path.open('a') as f:
            f.write(json.dumps(result)+'\n')
        index+=1


if __name__=='__main__':
    run()
