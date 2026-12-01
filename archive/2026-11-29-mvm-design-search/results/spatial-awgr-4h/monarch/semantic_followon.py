"""Continue semantic candidate optimization on newly invented paired-quadrature circuits.

Elites compete only on actual core measures for their own prepared-fresh / repeated
workload. Families with unsupported peaks, aperture, topology and numerical failures
remain recorded. The real-time cutoff is the root campaign's UTC deadline.
"""
import datetime,gzip,hashlib,json,random,time
from pathlib import Path
import numpy as np
from tile_packet import HERE
from iq_pair import replay
from twin_slip import TwinSlip,geometry as slip_geo
from temporal_twin import TemporalTwin,geometry as time_geo
from resident_iq import ResidentIQ,geometry as resident_geo,configs as resident_configs
from head_restore import cases as restore
from same_fold import cases as single_fold
from same_mode_study import points as single_stagger
from dual_code_study import points as redundant
from dual_code import DualCode
from matched_head import configs as modal_echo


def presets():
    choices={}
    def put(l,records,cls):choices[l]=[(c,g,cls) for _,c,g in records]
    for cl,g in [(TwinSlip,slip_geo),(TemporalTwin,time_geo)]:
        put('width-128 '+cl.__name__,[(t,c,gg) for t,c,gg,x in restore() if x==cl],cl)
    put('within-vector high train',resident_configs(),ResidentIQ)
    put('same-mode fixed head folded',single_fold(),TwinSlip)
    put('same-mode fixed head staggered',single_stagger(),TemporalTwin)
    put('no-head redundant native',redundant(),DualCode)
    put('segmented fixed head swap',modal_echo(),TemporalTwin)
    return choices

def run():
    d=json.loads((HERE.parent/'campaign.json').read_text());end=datetime.datetime.fromisoformat(d['deadline_utc']).timestamp();rng=random.Random(818157);P=presets();elite={};count=0;start=time.time()
    file=HERE/'semantic-v4-trials.jsonl';status=HERE/'semantic-v4-state.json';pins={}
    for fil in ['semantic_followon.py','resident_iq.py','temporal_twin.py','twin_band.py','twin_slip.py','head_echo.py','head_two.c','same_mode_head.py','dual_code.py','iq_pair.py']:
        pins[fil]=hashlib.sha256((HERE/fil).read_bytes()).hexdigest()
    (HERE/'semantic-v4-lock.json').write_text(json.dumps(dict(start_utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),deadline_utc=d['deadline_utc'],sha256=pins,
        arms={k:len(v) for k,v in P.items()},rng_seed=818157,ruling='Mutate best scored measured candidates separately for each physical family and weight lifetime; exploration chance >=25%.'),indent=1))
    with file.open('a',buffering=1) as out:
        while time.time()<end:
            fam=list(P)[count%len(P)] if rng.random()<.7 or not count else rng.choice(list(P));base,g,cl=rng.choice(P[fam]);c=dict(base);R=rng.choice([1,96,96]);role=fam+f' R{R}';axes=dict(gain=[24.5,25.5,26.,26.5,27.,27.75,28.5],brightness=[65000.,90000.,110000.,145000.,180000.],
                deployment_trim_db=[.15,.35,.55,.8,1.0],nsp=[1.,1.6,2.3],head_assumed_depletion=[0.,.025,.05,.075,.10],image_conversion=[.45,.55,.65,.75],joint_epochs=[0,1],cg_steps=[4,6,9])
            pr=elite.get(role)
            for key,vals in axes.items():
                if key in ['head_assumed_depletion','image_conversion'] and cl==DualCode:continue
                c[key]=pr['settings'][key] if pr is not None and rng.random()<.68 else rng.choice(vals)
            c.update(reads=R,record_source_ledger=True,strict_source=True);c['issue_ps']=g['issue_ps']
            seed=rng.randint(1,2**31-1);t=time.time();row=dict(trial=count+1,family=fam,seed=seed,settings=c,layout=g)
            try:
                with np.errstate(over='raise',invalid='raise'):s=replay(c,seed,6,factory=cl)
                ss=s['stage'];e=max(x['core_fJ_per_real_MAC'] for x in ss);q1,q2=[x['full_field_rms'] for x in ss];gm=min(x['min_local_gain_db'] for x in ss)
                sc=e+120*max(0,q1-.10)+80*max(0,q2-.15)+8*max(0,-.1-gm)+.025*g['site_area_mm2']+.18/max(.01,g['TOPS_mm2']);row.update(stages=ss,score=sc,program=s['source_support'])
                json.dumps(row,allow_nan=False)
                if not pr or sc<pr['score']:elite[role]=dict(settings=c,score=sc,trial=count+1,ranking_metrics=[e,q1,q2,gm,g['site_area_mm2'],g['TOPS_mm2']])
            except (ArithmeticError,ValueError,RuntimeError) as exc:row['failed']=str(exc)
            count+=1;row.update(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),wall_elapsed=time.time()-t);out.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
            tmp=status.with_suffix('.tmp');tmp.write_text(json.dumps(dict(start=start,count=count,updated=time.time(),deadline=end,best=elite),separators=(',',':')));tmp.replace(status)
    (HERE/'semantic-v4-completion.json').write_text(json.dumps(dict(start=start,end=time.time(),deadline=end,trials=count),indent=1))
if __name__=='__main__':run()
