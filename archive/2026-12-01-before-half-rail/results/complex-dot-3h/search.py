"""Adaptive full-matrix search. A lane owns one matrix size and preserves every trial."""
import argparse
from dataclasses import asdict
from pathlib import Path
import json,os,subprocess,sys,time
import numpy as np
from guide_search import HERE,OUT,save
from system_run import Design


def starts(n):
    base=dict(size=n,rows=64,input_replay='butterfly',matrix_length=10.5,gap=24,
              front_db=9.,front_length=1.,out_length=5.,output_db=39.,mask_trim_db=1.2,
              gain_guard=2.,gate_width=41.,slot_words=4)
    yield base
    for changes in [
        dict(rows=128),dict(rows=32),dict(rows=64,input_replay='tap'),
        dict(rows=64,front_db=7.,front_length=1.1,output_db=36.,out_length=6.),
        dict(rows=64,front_db=11.,front_length=.70,output_db=40.,out_length=4.),
        dict(rows=128,front_db=6.,front_length=1.4,output_db=37.,out_length=6.,gate_width=40.),
        dict(rows=128,front_db=0.,output_db=40.,out_length=5.),
        dict(width=64,rows=64,front_db=7.,front_length=1.6,output_db=37.,out_length=6.),
        dict(width=256,rows=128,front_db=8.,front_length=.7,output_db=37.,out_length=4.),
        dict(rows=32,input_replay='tap',slot_words=3),
        dict(rows=64,hold=2.5,release=1.35),
        dict(rows=64,front_db=10.,output_db=35.,front_length=.9,out_length=5.),
        dict(rows=128,front_db=11.,output_db=35.,front_length=.7,out_length=4.),
        dict(rows=64,gap=8,filter_extra=7.,order=5),dict(rows=64,gap=32,filter_extra=32.,order=6),
        dict(rows=64,gain_loading=.5),dict(rows=64,gain_loading=1.7),
    ]:yield {**base,**changes}


def rank(s,mode):
    v=s['stages'][0]; r=v['resources']; p=v['optical_field']; error=p['rms']
    gain=v['stage_transfer']['min_gain_db'];coord=v['coordinates']['rms']
    e=v['fj_per_cmac']
    if mode=='precision':return error+max(0.,-.15-gain)*.04+.001*e
    if mode=='energy':return e*(1+3*max(0,error-.26)+max(0,-.3-gain)*.5)
    if mode=='compact':return e**.6*r['sites_mm2']**.4*(1+5*max(0,error-.25)+max(0,-.2-gain))
    if mode=='package':return e**.6*r['four_edge_port_floor_mm2']**.4*(1+5*max(0,error-.25)+max(0,-.2-gain))
    if mode=='coordinates':return coord+max(0.,-.15-gain)*.03+.0018*e
    return e*(1+9*max(0,error-.21)+max(0,-.12-gain))


def match_gain(n,rng,valid):
    """Choose a measured circuit and retest its actual optical gain after trimming."""
    ceiling=int(rng.choice([300,600,2048]))
    precision=float(rng.choice([.18,.21,.25,.30]))
    families={}
    for v in valid:
        d={**asdict(Design()),**v['design']}
        if d['width']!=128 or d['brightness']!=500000:continue
        a=v['stages'][0]
        if a['resources']['total_guides']>ceiling:continue
        g=a['stage_transfer']['min_gain_db']
        if not -3<g<1.8:continue
        name=tuple(sorted((k,w) for k,w in d.items() if k!='mask_trim_db'))
        families.setdefault(name,[]).append((d,a))
    options=[]
    for examples in families.values():
        if len(examples)>3:continue
        d,a=min(examples,key=lambda pair:abs(pair[1]['stage_transfer']['min_gain_db']-.18))
        g=a['stage_transfer']['min_gain_db']
        if abs(g-.18)<.18:continue
        slope=.82
        if len(examples)>1:
            xs=[p[0]['mask_trim_db'] for p in examples];ys=[p[1]['stage_transfer']['min_gain_db'] for p in examples]
            if np.ptp(xs)>.2:slope=float(np.clip(np.polyfit(xs,ys,1)[0],.48,1.15))
        step=float(np.clip((.18-g)/slope,-1.8,2.))
        adjusted=round(float(np.clip(d['mask_trim_db']+step,-1.,5.)),2)
        if any(abs(adjusted-old['mask_trim_db'])<.10 for old,_ in examples):continue
        estimate=a['fj_per_cmac']+a['energy_fj_per_cmac']['matrix']*(10**(step/10)-1)
        score=estimate*(1+10*max(0,a['optical_field']['fitted_rms']-precision))
        options.append((score,{**d,'mask_trim_db':adjusted}))
    if not options:return None
    top=sorted(options,key=lambda x:x[0])[:3]
    return top[int(rng.integers(len(top)))][1]


def adaptive(n,index,rng,old):
    valid=[v for v in old if v.get('stages')]
    if index%4==0:
        matched=match_gain(n,rng,valid)
        if matched:return matched
    mode=str(rng.choice(['precision','energy','compact','package','coordinates','balanced']))
    if not valid or rng.random()<.10:
        parent=next(starts(n))
    else:
        # Compare within a rotating guide budget, so wider/compact methods
        # receive optimization even if a large parallel bank has lower energy.
        ceiling=int(rng.choice([300,600,2048]))
        good=[v for v in valid if v['stages'][0]['resources']['total_guides']<ceiling] or valid
        chosen=sorted(good,key=lambda v:rank(v,mode))[:int(rng.choice([2,3,5]))]
        parent=dict(chosen[int(rng.integers(len(chosen)))]['design'])
    d={**asdict(Design()),**parent}
    for _ in range(int(rng.choice([1,2,2,3,4]))):
        key=str(rng.choice(['precision','matrix','gain','front','output','shape','front','throughput','port','area','trim','trim','filters','loading','reuse','reuse','hybrid','shutter','lattice','return','two_gains','envelope','envelope','calibration','aperture','calibration','aperture','depth','depth','share','feed','bright','pitch']))
        if key=='precision':
            d['release']=round(float(rng.uniform(.85,1.30)),2)
            d['gate_width']=round(float(rng.uniform(.94,1.18))*1000/d.get('pitch_ghz',24.),1)
        elif key=='matrix':
            d['matrix_length']=round(float(np.clip(d['matrix_length']+rng.normal(0,2.),5,18))*4)/4
            d['pad_ps']=round(float(rng.uniform(0.,3.)),1)
        elif key=='gain':
            d['front_db']=float(np.clip(d['front_db']+rng.normal(0,2.),0.,15.))
            d['output_db']=float(np.clip(d['output_db']+rng.normal(0,2.),29.,45.))
        elif key=='front':
            d['front_length']=round(float(np.clip(d['front_length']*rng.uniform(.70,1.45),.44,2.8)),2)
            if rng.random()<.34:d['front_groups']=int(rng.choice([1,2,4]))
        elif key=='output':
            d['out_length']=round(float(np.clip(d['out_length']*rng.uniform(.68,1.4),2.,11.)),2)
        elif key=='shape':
            d['rows']=int(d['width']//rng.choice([1,2,4,8],p=[.32,.34,.26,.08]))
        elif key=='area':d['input_replay']=str(rng.choice(['tap','butterfly']))
        elif key=='throughput':d['slot_words']=int(rng.choice([3,4,5,6]))
        elif key=='port':
            width=int(rng.choice([64,128,256],p=[.25,.60,.15]))
            d['rows']=width*d['rows']//d['width'];d['width']=width
        elif key=='trim':
            previous=next((v for v in valid if v['design']==parent),None)
            gain=previous['stages'][0]['stage_transfer']['mean_gain_db'] if previous else 0.
            d['mask_trim_db']=round(float(np.clip(d['mask_trim_db']-gain+rng.normal(.05,.28),-.8,3.4)),2)
        elif key=='pitch':
            old_pitch=d.get('pitch_ghz',24.)
            d['pitch_ghz']=float(rng.choice([12,18,24,32,40],p=[.15,.25,.4,.15,.05]))
            ratio=old_pitch/d['pitch_ghz']
            d['tap_width']*=ratio;d['gate_width']*=ratio
        elif key=='share':d['share_output']=not d.get('share_output',False)
        elif key=='feed':d['feed_mode']=str(rng.choice(['legacy','scalar','shaped']))
        elif key=='bright':
            d['brightness']=float(rng.choice([250000,500000,1000000,1500000],p=[.12,.50,.24,.14]))
        elif key=='depth':
            d['partial_depth']=int(rng.choice([0,1,2,4,8]))
            if d['partial_depth']>n//d['width']:d['partial_depth']=0
        elif key=='calibration':
            d['end_cal']=str(rng.choice(['diagonal','matrix','temporal','loaded'],p=[.1,.15,.45,.30]))
            if d['end_cal']=='loaded':d['pilot_blend']=float(rng.choice([.20,.50,.80]))
        elif key=='aperture':
            d['hold']=float(rng.choice([2.,2.5,3.,3.5]))
            if d['rows']==d['width']:d['hold']=float(rng.choice([1.875,2.,2.125,2.25,2.5,3.]))
            d['release']=round(float((1+d['hold'])/2-.5+rng.uniform(-.10,.20)),2)
        elif key=='return':
            d['input_replay']='return'
            d['read_tap']=float(rng.choice([.30,.45,.6,.8,1.]))
            d['loop_gain_db']=float(rng.choice([0.,0.,.6,1.,1.4,1.8]))
            d['loop_gain_length']=float(rng.choice([1.4,2.1,3.,4.]))
        elif key=='two_gains':
            d['output_sections']=int(rng.choice([1,2,3],p=[.28,.42,.30]))
            d['output_split']=float(rng.choice([.4,.5,.6])) if d['output_sections']==2 else 0.
            d['out_first_length']=float(rng.choice([3.,4.5,6.,8.]))
            d['conjugate_first']=bool(rng.integers(2))
        elif key=='envelope':
            d['roll']=float(rng.choice([0.,.10,.15,.22,.30]))
            d['gate_width']=round(float(rng.uniform(.95,1.055))*1000/d.get('pitch_ghz',24.),1)
        elif key=='reuse':
            d['signal_reuse']=int(rng.choice([1,2,4,8,16],p=[.10,.15,.33,.32,.10]))
        elif key=='hybrid':
            d['input_replay']='hybrid';d['burst']=int(rng.choice([2,4,8,16]))
        elif key=='shutter':d['gate_position']=str(rng.choice(['before','after','both']))
        elif key=='lattice':
            d['filter_type']='lattice';d['gap']=int(rng.choice([16,24,32,40]))
            d['fir_taps']=int(rng.choice([13,17,21,25]))
        elif key=='filters':
            d['gap']=int(rng.choice([8,12,16,24,32]))
            d['filter_extra']=float(rng.choice([6,12,18,24,32]))
            d['order']=int(rng.choice([3,4,5,6]))
        else:
            d['gain_loading']=round(float(rng.uniform(.45,1.65)),2)
            d['gain_coupling']=round(float(rng.uniform(.50,.83)),2)
            d['matrix_coupling']=round(float(rng.uniform(.63,.86)),2)
    if d.get('partial_depth',0)>n//d['width']:d['partial_depth']=0
    fold=d['width']//d['rows']
    if fold>1:d['hold']=round(fold*d['hold'])/fold
    d['signal_reuse']=min(d.get('signal_reuse',1),d['rows'])
    if d['input_replay']!='butterfly' or not d['front_db']:d['front_groups']=1
    else:d['front_groups']=min(d.get('front_groups',1),d['rows']//d['signal_reuse'])
    if d['input_replay']=='hybrid':
        d['burst']=min(d['rows']//d['signal_reuse'],n//d['rows'],d.get('burst',4))
    if rng.random()<.10:d['paired_pumps']=not d.get('paired_pumps',False)
    if d['rows']%(2*d['front_groups']*d['signal_reuse']):d['paired_pumps']=False
    return d


def launch(n,workers):
    from validation import next_panel,execute
    directory=OUT/'systems';directory.mkdir(exist_ok=True)
    initial=list(starts(n))
    def source_stamp():
        return tuple(path.stat().st_mtime_ns for path in (Path(__file__),HERE/'validation.py',HERE/'system_run.py'))
    modified=source_stamp()
    while not json.loads((OUT/'guide-progress.json').read_text())['complete']:
        if source_stamp()!=modified:
            os.execv(sys.executable,[sys.executable,'-B',__file__,*sys.argv[1:]])
        files=sorted(directory.glob(f's{n}-*.json'))
        old=[json.loads(p.read_text()) for p in files]
        i=len(files);rng=np.random.default_rng(219721+n+97*i)
        settings=OUT/'worker-allocation.json'
        allocation=json.loads(settings.read_text()) if settings.exists() else {}
        panel=next_panel(n)
        if i%2==0 and panel:execute(panel,workers,allocation.get('panel_nice',0))
        request=OUT/'proposals'/f'{n}-{i:04}.json'
        if request.exists():
            job=json.loads(request.read_text())
            design=adaptive(n,i,rng,old) if job.get('adaptive') else job['design']
            extra=job.get('simulation',{})
        else:
            design=initial[i] if i<len(initial) else adaptive(n,i,rng,old)
            extra={}
        sim=dict(stages=1,calls=3,workers=workers,nodes=9,iterations=3,seed=493711)
        sim.update(extra)
        target=directory/f's{n}-{i:04}.json'
        cmd=[sys.executable,'-B',str(HERE/'system_run.py'),'--design',json.dumps(design),'--simulation',
             json.dumps(sim),'--out',str(target)]
        if allocation.get('screen_nice'):cmd=['nice','-n',str(allocation['screen_nice']),*cmd]
        p=subprocess.run(cmd,text=True,capture_output=True)
        if p.returncode:
            save(target,dict(design=design,simulation=sim,error=p.stderr[-1800:]))
        progress=OUT/f'system-progress-{n}.json'
        save(progress,dict(trials=i+1,successful=sum('stages' in v for v in old)+int(p.returncode==0),
                           latest=target.name,completed_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    while next_panel(n):execute(next_panel(n),workers)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('size',type=int);a.add_argument('--workers',type=int,default=5)
    args=a.parse_args();launch(args.size,args.workers)
