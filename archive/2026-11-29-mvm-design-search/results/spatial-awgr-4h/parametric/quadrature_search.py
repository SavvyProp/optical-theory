"""Energy-preserving real-quadrature native MVM with an electrically unbiassed restorer."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
import json
import math
import random
import time
import warnings
import numpy as np
from restorer import HERE,Config,OPA,Parametric,run

def basis():
    rng=np.random.default_rng(91731);out=[]
    for m,k in [(1,8),(2,32),(2,64),(4,64)]:
        c=Config(modes=m,teeth=k,parallel=2,code='flat')
        s=Parametric(c,1,opa=OPA(scheme='real-quadrature'))
        C=s.logical_to_teeth;n=m*k;I=np.eye(n);w=rng.normal(size=(n,n))/math.sqrt(n)
        enc=s.encode(I);native=s.decode(enc)
        logical=C@w@C.T@C.conj()
        amp=enc[...,s.sl]*s.mix[s.sl]
        out.append(dict(modes=m,teeth=k,width=n,independent_real_dimension=np.linalg.matrix_rank(C),
                  energy_max_error=np.max(abs(C.conj().T@C-I)),decode_max=np.max(abs(native-I)),
                  compiled_basis_max=np.max(abs(logical-C@w)),unamplified_quadrature_max=np.max(abs(amp.imag))))
    (HERE/'quadrature-basis.json').write_text(json.dumps(out,indent=2,default=float)+'\n')

def main():
    basis()
    base=json.loads((HERE.parent/'modes/frozen-pilot.json').read_text())
    end=datetime.fromisoformat(json.loads((HERE.parent/'campaign.json').read_text())['deadline_utc']).timestamp()
    sf=HERE/'quadrature-status.json';old=json.loads(sf.read_text()) if sf.exists() else {}
    i=old.get('trials',0);best=old.get('best',{});fail=old.get('failures',0)
    with (HERE/'quadrature-trials.jsonl').open('a',buffering=1) as fp:
        while time.time()<end:
            rng=random.Random(984605+i)
            width=rng.choice([64,96,128,128,192,256]);m=rng.choice([2,2,4]);k=width//m
            reg=['matched','new-brightness','fresh-matrix','poor-pump-return','short-life'][i%5]
            b=(rng.choice([35000,65000,100000,140000]) if reg=='new-brightness' else 180000)
            key=f'{width}-{reg}';ref=base['pilot-128' if width>64 else 'pilot-64']
            p=rng.choice([x for x in (2,4,8) if k%x==0]);rg=6. if reg=='poor-pump-return' else 1.08
            c=Config(**(ref|dict(modes=m,teeth=k,parallel=p,route='travel',code='flat',bright=b,
                         gain_db=rng.uniform(22.,29.2),trim_db=rng.uniform(.15,.8),
                         guard_fit=1.,terminal_fit=1.,samples_per_tooth=6,min_samples=96,slices=2,
                         reads=1 if reg=='fresh-matrix' else 96,gate_mm=1.9,pitch_mm=.035)))
            o=OPA(scheme='real-quadrature',length_mm=rng.uniform(8.,25.),
                  return_db=rg,coupling=rng.uniform(.5,.88),pump_excess_db=rng.uniform(-.15,.45),
                  guard_ps=rng.choice([3.,5.,8.]),reservoir_reads=32 if reg=='short-life' else 2048,
                  reference_phase_rad=rng.choice([.01,.035,.06]),slices=5,steps_per_slice=4)
            phase='search'
            if key in best and rng.random()<.68:
                rec=best[key];c=Config(**rec['c']);o=OPA(**rec['opa'])
                if i%8==0:phase='holdout'
                else:
                    c=replace(c,gain_db=min(29.5,max(20.,c.gain_db+rng.gauss(0,.65))))
                    o=replace(o,length_mm=min(27.,max(6.,o.length_mm+rng.gauss(0,1.8))),
                              pump_excess_db=min(1.,max(-1.,o.pump_excess_db+rng.gauss(0,.17))),
                              coupling=min(.93,max(.35,o.coupling+rng.gauss(0,.05))))
            row=dict(i=i,group=key,phase=phase);start=time.time()
            try:
                with warnings.catch_warnings(),np.errstate(invalid='raise',over='raise'):
                    warnings.simplefilter('ignore',RuntimeWarning);r=run(c,o,9307351+i*37,96 if phase=='holdout' else 5,1)
                json.dumps(r,allow_nan=False)
                a,b=r['stages']
                score=max(a['fj_mac'],b['fj_mac'])+180*max(0,a['full_rms']-.1)+110*max(0,b['full_rms']-.15)+4*max(0,-.1-min(a['min_local_gain_db'],b['min_local_gain_db']))
                row.update(r,score=score)
                if phase=='search' and (key not in best or score<best[key]['score']):
                    best[key]=dict(score=score,i=i,c=asdict(c),opa=asdict(o))
            except (ArithmeticError,ValueError,KeyError) as e:
                row.update(failed=str(e),config=asdict(c),opa=asdict(o));fail+=1
            row.update(utc=datetime.now(timezone.utc).isoformat(),elapsed_s=time.time()-start)
            fp.write(json.dumps(row,allow_nan=False,separators=(',',':'))+'\n');i+=1
            tmp=sf.with_suffix('.tmp');tmp.write_text(json.dumps(dict(trials=i,failures=fail,utc=row['utc'],complete=time.time()>=end,best=best)));tmp.replace(sf)
if __name__=='__main__':main()
