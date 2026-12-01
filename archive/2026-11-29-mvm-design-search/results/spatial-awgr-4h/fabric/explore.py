"""Bounded Monte Carlo exploration of exact routed tile masks and component tolerance.

Each trial compares calibrated carriers with an independently perturbed device.
Per-trial values are optical routing metrics; depleted waveguide and wall
electrical budgets must be joined to matched independent loaded-core replays.
"""
from datetime import datetime,timezone
from pathlib import Path
from math import gcd
import argparse,json,time
import numpy as np
from routed_compiler import Fabric,SpectralRouter,perturb,evaluate
from router import phase_sigma

HERE=Path(__file__).resolve().parent
PARENT=HERE.parent
PORT_CASES={
    'optimistic':dict(il=.7,xt=-28.,fused_ring_db=.015),
    'si_nitride_proxy':dict(il=1.8,xt=-13.,fused_ring_db=.05),
    'high_loss_route':dict(il=3.6,xt=-13.,fused_ring_db=.08)}
# Laboratory values apply at coarse channel pitch. Fine-pitch application and
# simultaneous preservation of channel phases are modeled extrapolations.


def get_case(rng):
    m=int(rng.choice([2,3,4,5,6,7,8],p=[.05,.06,.12,.13,.15,.14,.35]))
    s=int(rng.choice([s for s in range(m+1,3*m+2) if gcd(s,m)==1]))
    permitted=[p for p in (12.5,25.,50.,100.,200.) if (2*s+2)*(m-1)*p<=6500]
    if not permitted:return get_case(rng)
    return dict(m=m,s=s,pitch=float(rng.choice(permitted)),native=str(rng.choice(['local','matched'])),
                flat=bool(rng.random()<.7),mux_flat=bool(rng.random()<.16),
                process=str(rng.choice(list(PORT_CASES),p=[.4,.45,.15])),
                phase_drift=float(rng.choice([0.,.005,.015,.04,.08])),
                delay_drift_fs=float(rng.choice([0.,1.,3.,8.,20.])),
                asm_delay_fs=float(rng.choice([1.,5.,12.,25.])),
                ring_force=float(rng.choice([.5,1.,2.])),
                calibrate=bool(rng.random()<.84))


def sample(case,seed):
    rng=np.random.default_rng(seed)
    m,s,pitch=case['m'],case['s'],case['pitch']
    p=PORT_CASES[case['process']]
    def make(flat,step):
        base=SpectralRouter(m,loss_db=p['il'],flat=flat,ring_loss_db=p['fused_ring_db'] if flat else 0.)
        cal=perturb(base,rng,phase_rms=phase_sigma(m,p['xt']),delay_fs=case['asm_delay_fs'],
                    pitch_ghz=step,ring_phase_rms=.02*case['ring_force'],coupling_rms=.003*case['ring_force'])
        actual=perturb(cal,rng,phase_rms=case['phase_drift'],delay_fs=case['delay_drift_fs'],
                    pitch_ghz=step,ring_phase_rms=case['phase_drift']*case['ring_force'],coupling_rms=.002*case['ring_force'])
        return (cal if case['calibrate'] else base), actual
    router_pairs=[make(False,pitch),make(case['mux_flat'],s*pitch),make(case['flat'],s*pitch)]
    cal=Fabric(s,*[v[0] for v in router_pairs],native=case['native'])
    actual=Fabric(s,*[v[1] for v in router_pairs],native=case['native'])
    w=rng.normal(size=(m*m,m*m));w/=np.linalg.norm(w,axis=1,keepdims=True)
    return evaluate(w,cal,actual)


def write_status(dest,data):
    tmp=dest.with_suffix('.tmp');tmp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n');tmp.replace(dest)


def run():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--deadline',default=json.loads((PARENT/'campaign.json').read_text())['deadline_utc'])
    parser.add_argument('--seed',type=int,default=7148401)
    parser.add_argument('--name',default='routing-trials')
    parser.add_argument('--interval',type=float,default=.65)
    parser.add_argument('--max-trials',type=int)
    args=parser.parse_args()
    end=datetime.fromisoformat(args.deadline).timestamp()
    output=HERE/(args.name+'.jsonl');progress=HERE/(args.name+'-status.json')
    if output.exists():
        with output.open() as stream:
            count=sum(bool(line.strip()) for line in stream)
    else:count=0
    start=datetime.now(timezone.utc).isoformat();errors=0
    best={}
    with output.open('a',buffering=1) as log:
        while time.time()<end and (not args.max_trials or count<args.max_trials):
            tick=time.monotonic()
            seed=args.seed+count
            case=get_case(np.random.default_rng(seed+40213))
            try:
                result=sample(case,seed)
            except np.linalg.LinAlgError:
                result={'singular':True};errors+=1
            res=dict(trial=count,utc=datetime.now(timezone.utc).isoformat(),seed=seed,config=case,result=result)
            log.write(json.dumps(res,separators=(',',':'),allow_nan=False)+'\n')
            if 'native_field_rms' in result:
                label=f"{case['native']}:{case['m']}:{case['process']}"
                score=result['native_field_rms']
                if label not in best or score<best[label]['rms']:
                    best[label]=dict(trial=count,rms=score)
            count+=1
            if count%10==1:
                write_status(progress,dict(started=start,latest_utc=res['utc'],completed=count,errors_since_resume=errors,selected=best))
            time.sleep(max(0.,min(end-time.time(),args.interval-(time.monotonic()-tick))))
    write_status(progress,dict(started=start,latest_utc=datetime.now(timezone.utc).isoformat(),completed=count,
                              errors_since_resume=errors,finished=True,selected=best))


if __name__=='__main__':run()
