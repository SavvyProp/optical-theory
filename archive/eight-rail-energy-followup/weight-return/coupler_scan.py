"""Minimize the wall energy of a coherent matrix-pump injection coupler with propagated pump returns."""
import argparse
import csv
import json
import math
from pathlib import Path

def optimum(A,B,C):
    if C==0: return 0
    return 2*C/(A+B+math.sqrt(max(0.,(A+B)**2-4*C**2)))

def cost(record, stage, *, loss, insertion, switched, residence, setting=None):
    # Acold is the direct electrical fill, A is the target in the refill window,
    # B the norm of the dispersed DFG residual, and C its overlap with the target.
    Acold,A,B,C=record['moments_pj']
    projected_amplitude=10**(-(loss+insertion)/20)
    injection_efficiency=10**(-insertion/10)
    G=(residence-1)/residence
    stiff_A=G*A + (0. if switched else Acold/residence)
    if setting is None: setting=optimum(stiff_A, G*projected_amplitude**2*B, G*projected_amplitude*C)
    fill=Acold*(1 if switched else 1/(1-setting**2))/injection_efficiency
    refill=(A-2*projected_amplitude*setting*C+projected_amplitude**2*setting**2*B)/((1-setting**2)*injection_efficiency)
    avg=fill/residence + G*refill
    scale=1000/1024**2
    return dict(u=setting, fill=fill*scale, refill=refill*scale, weight=avg*scale, total=(avg+stage['gate_pj']+stage['restoration_pj'])*scale)

def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('input',type=Path)
    parser.add_argument('--csv',type=Path,required=True)
    a=parser.parse_args()
    d=json.loads(a.input.read_text())
    out=[]
    for i,(item,s) in enumerate(zip(d['ledger'],d['result']['stages']),1):
        out.append(dict(stage=i,loss_db=1.08,insertion_db=0,residence=96,switched=False,fixed_u=.84,**cost(item,s,loss=1.08,insertion=0,switched=False,residence=96,setting=.84)))
        for loss in (0.,.15,.30,.50,.60,.80,1.08,1.5,2.,6.0):
            for addloss in (0.,.03,.05,.1,.12,.15):
                for res in (96,512,2048):
                    for sw in (True,False):
                        out.append(dict(stage=i,loss_db=loss,insertion_db=addloss,residence=res,switched=sw,fixed_u='',**cost(item,s,loss=loss,insertion=addloss,switched=sw,residence=res)))
    with a.csv.open('w') as f:
        w=csv.DictWriter(f,fieldnames=out[0]);w.writeheader();w.writerows(out)
if __name__=='__main__':main()
