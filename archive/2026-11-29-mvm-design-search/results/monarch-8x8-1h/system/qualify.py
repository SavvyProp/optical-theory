"""Two independent, depleted fully loaded stages sharing the actual optical port waveform."""
import argparse
import json
import math
from pathlib import Path
import numpy as np
from crt import CRT
from packet import make_matrix,HPJ
from shortlist import summaries

HERE=Path(__file__).resolve().parent

def replay(c,seed=772047,kind='dense',calls=96,streams=2):
    rng=np.random.default_rng(seed);n=c.get('width',64)
    stages=[];matrices=[];states=[];returns=[None,None]
    for j in range(2):
        cc=dict(c,device=seed+127*j,seed=seed)
        m=CRT(cc);w=make_matrix(rng,n,kind)
        if kind=='orthogonal':w=np.linalg.qr(rng.normal(size=(n,n)))[0]
        if kind=='aligned':w=np.ones((n,n))/np.sqrt(n)
        m.program(w);train=m.encode(rng.uniform(-np.sqrt(3),np.sqrt(3),(6,n)))
        _,m.mean,_=m.flow(train,rng,training=True,dynamic=False)
        stages.append(m);matrices.append(w)
        states.append(np.full(streams,min(cc.get('cap_db',30),cc['gain_db']+cc.get('trim_db',.22))*math.log(10)/10))
    num=np.zeros(2);den=np.zeros(2);native_num=np.zeros(2);native_den=np.zeros(2)
    noise_free_gain=[[],[]];retention=[[],[]];rails=[[],[]];dark_peak=[0.,0.];peak_mw=np.zeros(2);tails=[[],[]];local_g=[[],[]]
    for j in range(calls):
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),(streams,n))
        if kind=='aligned':x=np.ones((streams,n))
        if kind=='edge':x[:,1:-1]=0.
        field=stages[0].encode(x);truth=x
        for k,(m,w) in enumerate(zip(stages,matrices)):
            # Reference per-stage transfer on its incoming native coordinates,
            # with the same conjugating DFG convention for inherited noise.
            incoming=np.fft.fft(field[:,m.sl],axis=-1)[:,m.grid]/m.fs
            local=m.encode(incoming.conj()@w.T)
            truth=truth@w.T;target=m.encode(truth)
            pre,ret,stat=m.flow(field,rng,return_data=returns[k])
            if c['reads']>1:returns[k]=ret
            field,states[k],amp,ase=m.amplify(pre,states[k],rng,True)
            a,b,_=m.scores(field,target);num[k]+=a;den[k]+=b
            nn=np.fft.fft(field[:,m.sl],axis=-1)[:,m.grid]/m.fs
            native_num[k]+=np.sum(abs(nn-truth)**2);native_den[k]+=np.sum(abs(truth)**2)
            measured=m.clean[:,m.window];desired=target[:,m.window];reference=local[:,m.window]
            noise_free_gain[k].extend(20*np.log10(np.maximum(1e-15,abs(np.sum(measured*desired.conj(),axis=1)/np.sum(abs(desired)**2,axis=1)))))
            local_g[k].extend(20*np.log10(np.maximum(1e-15,abs(np.sum(measured*reference.conj(),axis=1)/np.sum(abs(reference)**2,axis=1)))))
            retfrac=c.get('u_ret',.80)
            fresh=stat['pump_pj']*(1-retfrac**2) if j==0 and c['reads']>1 else stat['pump_pj']
            retention[k].append(stat['depletion']);rails[k].append([stat['pump_pj'],amp,ase,fresh])
            # Deterministic optical signal leaking into neighboring empty time, separated from ASE pedestal.
            tails[k].append(np.sum(abs(m.clean[:,~m.window])**2)/max(1e-12,np.sum(abs(m.clean)**2)))
            peak_mw[k]=max(peak_mw[k],np.max(abs(measured)**2)*m.bright*HPJ*1000/(1000/c.get('spacing_ghz',25.)))
    rows=[]
    for k in range(2):
        a=np.array(rails[k]);R=c['reads']
        pump=(a[0,0]+(R-1)*a[1:,0].mean())/R
        soa=a[:,1].mean();ase=a[:,2].mean()
        rows.append(dict(pump_pj=pump,soa_pj=soa,ase_pj=ase,pj_per_vector=pump+soa+ase,fj_per_mac=(pump+soa+ase)*1000/n**2,
          measured_fresh_pump_pj=a[0,3],native_rms=np.sqrt(native_num[k]/native_den[k]),full_rms=np.sqrt(num[k]/den[k]),min_gain_db=min(noise_free_gain[k]),min_local_gain_db=min(local_g[k]),
          gain_p10_db=np.percentile(noise_free_gain[k],10),mean_gain_db=np.mean(noise_free_gain[k]),mean_spill_fraction=float(np.mean(tails[k])),
          maximum_temporal_peak_mw=peak_mw[k],mean_depletion=np.mean(retention[k])))
    return dict(seed=seed,matrix=kind,calls=calls,streams=streams,config=c,stages=rows)

def freeze():
    panels={'physical-trials':['both active 25 GHz','one circular input arm bank 25 GHz','both active measured loss proxies','both active 50 GHz','two circular arm banks 0.5 ps','both active 0.008 per pJ','both active 6 dB return'],
            'coarse-trials':['coarse cooperative relative active fold','coarse cooperative 2.5 dB ports','coarse cooperative 50 GHz','coarse cooperative measured loss proxies','coarse cooperative native slope','coarse cooperative 64-tooth limit','coarse cooperative 96-tooth limit','coarse cooperative static output fold','coarse cooperative fresh weights']}
    frozen={}
    for src,ns in panels.items():
        vals=summaries(src)
        for key in ns:
            c=dict(vals[key]['config']);c['issue_ns']=.9 if c.get('coarse_output') else 1.1
            frozen[key]=c
    (HERE/'frozen.json').write_text(json.dumps(frozen,indent=1)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--freeze',action='store_true');p.add_argument('--file',default='frozen');p.add_argument('--out',default='holdout');p.add_argument('--calls',type=int,default=96);p.add_argument('--seeds',default='710153,802187,918713');p.add_argument('--kinds',default='dense');p.add_argument('--streams',type=int,default=2);a=p.parse_args()
    if a.freeze:freeze()
    cs=json.loads((HERE/(a.file+'.json')).read_text())
    with (HERE/(a.out+'.jsonl')).open('w',buffering=1) as f:
        for seed in map(int,a.seeds.split(',')):
            for key,c in cs.items():
                for kind in a.kinds.split(','):
                    r=replay(c,seed,kind,a.calls,a.streams);f.write(json.dumps(dict(panel=key,**r),allow_nan=False,separators=(',',':'))+'\n')
