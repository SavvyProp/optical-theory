"""Sweep finite packet clocks and RF demux overlap for compressed row scheduling."""
import argparse
import json
from pathlib import Path
import numpy as np
from output_clock import natural_output_ports
from output_natural import finite_source,full_train
from output_optics import OutputSettings,output_preemphasis

HERE=Path(__file__).resolve().parent


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--seed',type=int,default=5524)
    ap.add_argument('--out',type=Path,default=HERE/'output_short_slots.json')
    a=ap.parse_args()
    fs=512
    result=dict(seed=a.seed,fs=fs,independent_vectors=3,finite_source_words=7,operator=[],continuous=[])
    for R,H,release in ((2,2.,1.25),(2,2.5,1.5),(4,2.,1.375),(4,2.25,1.5),(4,2.5,1.625)):
        fields,target,_=finite_source(a.seed,R,H,release,fs)
        for G in (1,2,4,8):
            for slot in (64.,72.,80.,88.,96.,100.,104.,108.,112.,120.,128.,144.,180.):
                settings=OutputSettings(fold=R,router='natural',offset_stride=G,slot_ps=slot)
                weighted=fields*output_preemphasis(settings)[None,:,None,None,None]
                # Five words retain the physical support of all apertures here.
                weighted=weighted[...,fs:-fs]
                for issue in (6.7,slot*8*R/1000):
                    for mm in (3.,4.5):
                        _,diagnostic=natural_output_ports(weighted,settings,fs,issue*1000,mm)
                        result['operator'].append(dict(fold=R,hold=H,release=release,
                            stride=G,slot_ps=slot,issue_ns=issue,gate_mm=mm,**diagnostic))
                if G in (1,8) and slot in (80.,96.,112.,128.,180.):
                    row=full_train(fields,target,settings,6.7,fs,gate_mm=3.)
                    result['continuous'].append(dict(hold=H,release=release,**row))
        print(R,H,'cases',len(result['operator']),flush=True)
        a.out.write_text(json.dumps(result,indent=1)+'\n')

if __name__=='__main__':
    main()
