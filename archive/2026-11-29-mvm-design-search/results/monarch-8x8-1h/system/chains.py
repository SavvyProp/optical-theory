"""Eight independent programmed layers with real inter-layer waveforms and no modal reset."""
import json
from pathlib import Path
import numpy as np
from packet import make_matrix
from crt import CRT
HERE=Path(__file__).resolve().parent

def run_chain(c,seed,layers=8,calls=24):
    cfg=dict(c,seed=seed,exchange_db=40,clear_encounters=1)
    rng=np.random.default_rng(seed);v=2;ms=[];ws=[];states=[];stores=[None]*layers
    for j in range(layers):
        cc=dict(cfg,device=seed+j*91)
        m=CRT(cc);w=make_matrix(rng,m.n,'dense');m.program(w);x=rng.uniform(-np.sqrt(3),np.sqrt(3),(6,m.n))
        _,m.mean,_=m.flow(m.encode(x),rng,training=True,dynamic=False);ws.append(w);ms.append(m)
        states.append(np.full(v,np.log(10)*(cc['gain_db']+cc['trim_db'])/10))
    errs=np.zeros(layers);total=np.zeros(layers);gains=[[] for _ in ms];costs=[[] for _ in ms]
    for j in range(calls):
        target=rng.uniform(-np.sqrt(3),np.sqrt(3),(v,m.n));field=ms[0].encode(target)
        for k,m in enumerate(ms):
            inc=np.fft.fft(field[:,m.sl],axis=-1)[:,m.grid]/m.fs
            local=m.encode(inc.conj()@ws[k].T)
            target=target@ws[k].T;ideal=m.encode(target)
            pre,stores[k],stat=m.flow(field,rng,return_data=stores[k])
            field,states[k],amp,ase=m.amplify(pre,states[k],rng,True);a,b,_=m.scores(field,ideal)
            errs[k]+=a;total[k]+=b;gains[k].append(m.scores(m.clean,local)[2]);costs[k].append([stat['pump_pj'],amp+ase])
    out=[]
    for k in range(layers):
        e=np.array(costs[k]);reads=c['reads'];pump=(e[0,0]+(reads-1)*np.mean(e[1:,0]))/reads
        out.append(dict(stage=k+1,full_rms=float(np.sqrt(errs[k]/total[k])),min_local_gain_db=min(gains[k]),core_fj_mac=float((pump+np.mean(e[:,1]))*1000/m.n**2)))
    return out
if __name__=='__main__':
    cfg=json.loads((HERE/'calibrated-star.json').read_text())['full 8-way input, design target']
    with (HERE/'chains.jsonl').open('w',buffering=1) as f:
        for seed in [728917,72103]:
            f.write(json.dumps(dict(seed=seed,vectors=48,per_matrix_reuse_energy=96,stages=run_chain(cfg,seed)),separators=(',',':'))+'\n')
