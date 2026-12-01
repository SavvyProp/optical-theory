"""Frozen multimode decks, independent pair replays and conservation/basis checks."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
import math
import argparse
import time
import warnings
import numpy as np
from loaded import HERE,Device,Stage,prop

def dense(rng,n):
    w=rng.normal(size=(n,n));return w/np.linalg.norm(w,axis=1,keepdims=True)

def replay(row,d,seed,calls,reads=96):
    rng=np.random.default_rng(seed);n=row['width'];w=[dense(rng,n),dense(rng,n)]
    stages=[Stage(row,d,W,seed+731*j) for j,W in enumerate(w)];stats=[[],[]]
    for j in range(calls):
        if j%reads==0:
            for stage in stages:stage.ret=None
        x=rng.uniform(-np.sqrt(3),np.sqrt(3),n)
        field=stages[0].encode(x)
        if d.noise:field+=stages[0].noise(field.shape)
        for h,(s,W) in enumerate(zip(stages,w)):
            inp=(field[:,s.core]/s.scale/s.code).ravel()
            local=s.encode(W@inp.conj());x=W@x;reference=s.encode(x)
            field,clean,b=s.run(field)
            gain=20*np.log10(max(1e-14,abs(np.vdot(local,clean))/np.vdot(local,local).real))
            num=np.sum(abs(field-reference)**2);den=np.sum(abs(reference)**2)
            stats[h].append(dict(num=float(num),den=float(den),gain=float(gain),**b))
    summary=[]
    for series in stats:
        pf=series[0]['pump_pj'];warm=np.mean([r['pump_pj'] for r in series[1:]])
        pump=(pf+(reads-1)*warm)/reads
        soa=np.mean([r['soa_pj'] for r in series]);ase=np.mean([r['ase_pj'] for r in series]);total=pump+soa+ase
        summary.append(dict(pump_pj=pump,soa_pj=soa,ase_pj=ase,pj_vector=total,fj_mac=total*1000/n**2,
                periodic_multibin_rms=math.sqrt(sum(r['num'] for r in series)/sum(r['den'] for r in series)),
                min_local_gain_db=min(r['gain'] for r in series),return_over_incident=np.mean([r['total_high_return_over_incident'] for r in series])))
    return dict(stages=summary,n=n,reads=reads,calls=calls,modal_condition=stages[0].cond,
                poling_flip_fraction_for_fabrication=stages[0].domain_change)

def checks(row):
    rng=np.random.default_rng(34857)
    d=Device(slices=6,steps=6,noise=False,loss_phase_rad=0.,return_phase_rad=0.,trim_db=0.,gain_db=26.,
             bright=.001,retention=0.,sat_pj=1e12,guards=3)
    n=row['width'];w=dense(rng,n);s=Stage(row,d,w,174)
    # Suppress high-order excursions for the independent weak basis audit.
    s.mask*=.01;mat=[]
    for x in np.eye(n):
        s.ret=None;field,_,_=s.run(s.encode(x))
        mat.append((field[:,s.core]/s.scale/s.code).ravel()/.01)
    err=np.linalg.norm(np.array(mat).T-w)/np.linalg.norm(w)
    f=s.f;h=s.H
    z=np.ascontiguousarray(.1*(rng.normal(size=4*f+h*(2*f-1))+1j*rng.normal(size=4*f+h*(2*f-1))))
    energy=lambda z:.5*np.sum(abs(z[:4*f])**2)+np.sum(abs(z[4*f:])**2)
    before=energy(z)
    for g in s.G:
        if prop(f,h,12,g,z):raise MemoryError()
    residual=float(abs(energy(z)/before-1))
    if residual>1e-7 or err>.002:raise ValueError((err,residual))
    return dict(width=n,weak_all_basis_relative_error=float(err),lossless_full_multimode_energy_residual=residual)

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--tag',default='first');parser.add_argument('--sizes',nargs='+',type=int,default=[16,32,64])
    parser.add_argument('--calls',nargs='+',type=int,default=[5,96]);parser.add_argument('--seeds',nargs='+',type=int,default=[833491,973371]);arg=parser.parse_args()
    sf=HERE/(arg.tag+'-frozen.json');rf=HERE/(arg.tag+'-loaded.jsonl')
    if not sf.exists():
        r=json.loads((HERE/'status.json').read_text())['best']
        chosen={k:v for k,v in r.items() if v['width'] in arg.sizes and v['passive_loss_each_visit_db']==.1 and v['pitch_ghz']==25.}
        sf.write_text(json.dumps(dict(frozen=datetime.now(timezone.utc).isoformat(),cases=chosen),indent=1)+'\n')
    selected=json.loads(sf.read_text())['cases']
    chk=HERE/(arg.tag+'-checks.json')
    if not chk.exists():chk.write_text(json.dumps(checks(next(v for v in selected.values() if v['width']==16 and v['modal_exposures']==2)),indent=2)+'\n')
    seen={tuple(r['id']) for r in map(json.loads,rf.open())} if rf.exists() else set()
    with rf.open('a',buffering=1) as fp:
        for calls in arg.calls:
            for seed in arg.seeds:
                for name,r in sorted(selected.items(),key=lambda x:(x[1]['width'], -x[1]['modal_exposures'])):
                    for profile in ['projected','mux-floor','noise-and-loss','finer']:
                        if calls>=96 and (r['width']>32 or profile not in ['projected','noise-and-loss']):continue
                        if r['width']>=64 and calls<96 and profile!='projected':continue
                        id_=(name,profile,seed,calls)
                        if id_ in seen:continue
                        d=Device(guards=max(3,r['teeth']//4),native_mux_lap_db=.35,low_db_cm=.5)
                        if profile=='mux-floor':d=replace(d,native_mux_lap_db=.10,low_db_cm=.2,high_db_cm=.65)
                        if profile=='noise-and-loss':d=replace(d,native_mux_lap_db=.8,low_db_cm=1.,high_db_cm=2.,nsp=2.29,return_db=3.)
                        if profile=='finer':d=replace(d,slices=12,steps=4,guards=r['teeth']//2)
                        t=time.time();out=dict(id=id_,device=asdict(d))
                        try:
                            with warnings.catch_warnings(),np.errstate(invalid='raise',over='raise'):
                                warnings.simplefilter('ignore',RuntimeWarning);q=replay(r,d,seed,calls)
                            json.dumps(q,allow_nan=False);out.update(q)
                        except (ValueError,ArithmeticError) as err:out['failed']=str(err)
                        out.update(utc=datetime.now(timezone.utc).isoformat(),seconds=time.time()-t)
                        fp.write(json.dumps(out,separators=(',',':'),allow_nan=False)+'\n')
if __name__=='__main__':main()
