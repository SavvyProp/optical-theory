"""One-thread numerical refinement, agent-authored architecture challenges and holdouts."""
from dataclasses import asdict,replace
from datetime import datetime,timezone
from pathlib import Path
from functools import partial
import json,math,os,signal,subprocess,sys,time,warnings
from fixed import reference
from weak import HERE,END,layout
sys.path.insert(0,str(HERE))
from ring import Config,replay
from training import runsearch
from audit import floorplan,optical_calendar
from electrical import gate_schedule
from decision_a import point

class Expired(BaseException):pass

def now():return datetime.now(timezone.utc).isoformat()
def log(path,item):
    with path.open('a') as fp:fp.write(json.dumps(item,separators=(',',':'),allow_nan=False)+'\n')
def routes(c):
    d=asdict(c);return dict(plan_mm2=floorplan(d)['nominal_occupied_optical_mm2'],
        route_flight_ok=floorplan(d)['positive_flight'],signal_margin_ps=optical_calendar(d)['signal_margin_ps'],
        pulse_count=gate_schedule(d)['device_pulses'],one_volt_terminated_pj=gate_schedule(d)['equivalent_device_ps_linear_ramps']/50.)
def uniform(n=128,m=2,k=64,p=4,B=2,micro=104.):
    s=B*micro;d=(s-140)*.299792458/2.2/10*.08
    return replace(point(),modes=m,teeth=k,parallel=p,pack_vectors=B,pack_pattern='uniform',
                    slot_ps=s,lap_db=.15+d,idler_lap_db=.15+d)
def case(name,c,calls=16,streams=2,seed=80719,kind='dense',depth=2,group='fixed',engine='ring',options=None):
    return dict(name=name,config=asdict(c),calls=calls,streams=streams,seed=seed,kind=kind,depth=depth,
                group=group,engine=engine,options=options or {})
def manual():
    a=point();B=uniform()
    t256=reference(4,64,8,route='serpentine',common_bus='both',tree_layer_db=.025,gain_db=26.6,trim_db=.10,
               model_fit='block',fit_rounds=2,fit_strength=.75,fit_target_db=.18,bright=240000,slot_ps=160.)
    t512=reference(4,128,16,route='serpentine',common_bus='both',tree_layer_db=.025,gain_db=27.4,trim_db=.08,
               model_fit='block',fit_rounds=2,fit_strength=.67,fit_target_db=.18,bright=240000,slot_ps=180.)
    yield case('128-uniform-two-resident',B,96)
    yield case('256-four-rail-partition-hold',t256,24)
    yield case('128-one-slot-realistic33',replace(a,edge_ps=33.,read_gate_ps=33.,read_margin_ps=16.5,slot_ps=232.,lap_db=.2503,idler_lap_db=.2503),32)
    yield case('512-sixteen-Fourier-arms',t512,10,1)
    yield case('128-no-source-specific-fit',replace(a,model_fit='none',trim_db=-.05),96)
    yield case('128-6p6dB-NF',replace(a,nsp=2.3),96)
    yield case('128-source-archive-reference-slope',replace(a,slope=.008),24)
    yield case('128-fresh-independent-matrix-direct',replace(a,reads=1,fresh_matrices=True,model_fit='none'),96)
    yield case('128-return-256-distinct-vectors',replace(a,reads=256),256,1)
    yield case('128-one-layer-normalized-dark',a,12,2,kind='near-null')
    yield case('128-unit-operator-rank1',a,12,2,kind='unit-aligned')
    yield case('128-row-unit-peak-rank1',a,12,2,kind='aligned')
    yield case('128-signed-permutation',a,12,2,kind='permutation')
    yield case('128-orthogonal',a,12,2,kind='orthogonal')
    yield case('128-positive-gain-eight-stages',a,16,1,depth=8)
    yield case('128-medium-route-loss',replace(a,port_db=2.5,lap_db=.30,idler_lap_db=.30,exchange_db=.35),32)
    yield case('128-high-route-loss',replace(a,port_db=3.9,lap_db=.60,idler_lap_db=.60,exchange_db=.6),12,1)
    yield case('128-return-dispersion-semimatched',replace(a,return_gdd_ps2=.03,u_ret=.74),96,1)
    yield case('128-return-cleanup-extra-loss',replace(a,return_gdd_ps2=.002,pump_lap_db=1.58,u_ret=.82),96,1)
    for gd in (.001,.003,.008):
        for prog in (False,True):
            yield case(f'128-residual-register-gdd-{gd:g}-{prog}',replace(a,signal_gdd_ps2=gd,idler_gdd_ps2=1.08*gd,gdd_program=prog),12,1)
    for sig,dt in ((.001,.3),(.002,1.),(.005,3.)):
        yield case(f'128-slow-phase-{sig:g}-delay-{dt:g}',replace(a,slow_phase_rad=sig,slow_delay_fs=dt),32,1)
    for fs,steps in ((4,3),(6,6),(9,9),(12,12)):
        yield case(f'128-grid-{fs}-{steps}',replace(a,samples_per_tooth=fs,steps=steps,slices=steps),12,1)
    for z in (1.,1.6,2.3):
        yield case(f'256-shorter-spectrum-{z:g}NF',replace(t256,nsp=z),32,1)
    yield case('128-fresh-with-scalar-program-fit',replace(a,reads=1,fresh_matrices=True),24,1)
    yield case('128-optical-memory-1000',replace(a,reads=1024),1024,1)
def selectors():
    path=HERE/'precision-guided.jsonl'
    if not path.exists():return []
    rows=[]
    for line in path.open():
        if line.endswith('\n'):
            x=json.loads(line)
            if x.get('stages') and x['config']['modes']>1 and x['config']['port_db']>=1.4 and x['config']['nsp']>=1.59:
                rows.append(x)
    chosen=[]
    for n in (64,128,256,512):
        for want in ('wave','area','energy','slow'):
            r0=[r for r in rows if r['n']==n and r['config']['reads']==96 and (want!='slow' or r['config']['read_gate_ps']>=10.)]
            if not r0:continue
            def metric(r):
                c=r['config'];s,t=r['stages'];g=min(s['min_local_gain_db'],t['min_local_gain_db'])
                err=max(0.,s['full_rms']-.105)*50+max(0.,t['full_rms']-.15)*25+1.5*max(0,.08-g)
                amp=max(s['fj_mac'],t['fj_mac'])+r['gate1V_fj']
                return math.log1p(amp)+err+({'area':max(0,r['cell_area']-45)/35,'wave':.5*err,'slow':0.,'energy':0.}[want])
            x=min(r0,key=metric);d=x['config'].copy()
            # The proposal may originate from a newer optical engine than
            # this long-lived orchestrator. The fresh child validates it.
            d.update(samples_per_tooth=6,steps=3,slices=3,walk_ps=.15)
            # Distinct seed and finer physical response. 96 independent reads
            # for shortlisted <=256 widths; larger clock/geometry challengers
            # first get 16 reads so they cannot consume the full broad search.
            qty=96 if n<=256 else 16
            chosen.append(dict(name=f'architecture-{x["id"]}-held',config=d,calls=qty,streams=1,seed=408311,
                               kind='dense',depth=2,group='adaptive holdout',engine='ring',options={}))
    return chosen

def trial(job):
    os.environ['MVM_MODES_CASE']=job['name']
    c=Config(**job['config']);start=time.time()
    try:
        with warnings.catch_warnings():
            warnings.simplefilter('ignore',RuntimeWarning)
            if job['engine']=='bridge':
                from bridge import Bridge,solve
                r=solve(c,Bridge(**job['options']),job['seed'],job['calls'],job['streams'],job['kind'])
            elif job['engine']=='jacobian':
                from jacobian import search
                r=search(c,job['seed'],**job['options'])
            elif job['engine']=='guardframe':
                from guard_frame import run
                run()
                r=dict(config=asdict(c),artifact='guard-frame.jsonl',seed=job['seed'])
            elif job['engine']=='sizefocus':
                from sizefocus import run
                r=run(**job['options']);r['config']=asdict(c)
            elif job['engine']=='brightness':
                from brightness import run
                r=run();r['config']=asdict(c)
            elif job['engine']=='quadrature':
                from quadrature import replay_quad,Front
                r=replay_quad(c,Front(**job['options']),job['seed'],job['calls'],job['streams'],job['kind'],job['depth'])
            elif job['engine']=='quadsearch':
                from quad_search import run
                r=run(**job['options']);r['config']=asdict(c)
            elif job['engine']=='duplexmaterial':
                from duplex_material import run
                r=run(**job['options']);r['config']=asdict(c)
            elif job['engine']=='quadopt':
                from quad_opt import run
                r=run(**job['options']);r['config']=asdict(c)
            elif job['engine']=='sourcequad':
                from material_cases import run
                r=run(**job['options']);r['config']=asdict(c)
            elif job['engine']=='sourcebanks':
                from calibrated_banks import run
                r=run(**job['options']);r['config']=asdict(c)
            elif job['engine']=='pairedvectors':
                from paired_vectors import run
                r=run(**job['options']);r['config']=asdict(c)
            elif job['engine']=='endwindow':
                from output_window import run
                r=run(**job['options']);r['config']=asdict(c)
            elif job['engine']=='halfarea':
                from halfarea import run
                r=run(**job['options']);r['config']=asdict(c)
            elif job['engine']=='unequal':
                from unequal import run
                r=run(**job['options']);r['config']=asdict(c)
            elif job['engine']=='quadregime':
                from quad_regimes import run
                r=run(**job['options']);r['config']=asdict(c)
            else:r=replay(c,job['seed'],job['calls'],job['streams'],job['kind'],depth=job['depth'])
        if 'stages' in r and job['engine']!='quadrature':r.update(routes(c))
        if any(not npfinite(v) for s in r.get('stages',[]) for v in s.values()):raise ValueError('nonfinite metrics')
    except (ArithmeticError,ValueError,ImportError,MemoryError) as exc:
        r=dict(config=asdict(c),failed=str(exc))
    r.update(name=job['name'],utc=now(),seconds=time.time()-start,group=job['group'],engine=job['engine'])
    return r
def npfinite(x):return math.isfinite(float(x))
def subprocess_work(mode,data):
    # A fresh interpreter loads each newly proposed optical engine. Only
    # one heavy BLAS/RK4 job runs at a time in this campaign branch.
    env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1')
    proc=subprocess.Popen([sys.executable,'-Bu',str(HERE/'pacer.py'),mode],
            stdin=subprocess.PIPE,stdout=subprocess.PIPE,stderr=subprocess.PIPE,text=True,env=env)
    try:
        out,err=proc.communicate(input=json.dumps(data),timeout=max(.1,END-time.time()))
    except BaseException:
        proc.terminate()
        try:proc.wait(timeout=2)
        except subprocess.TimeoutExpired:proc.kill();proc.wait()
        raise
    if proc.returncode:raise RuntimeError(err[-1800:])
    return json.loads(out) if out else None
def main():
    path=HERE/'adaptive-validation.jsonl';journal=HERE/'activity.jsonl';st=HERE/'pacer-status.json';begin=now()
    old={}
    if path.exists():old={json.loads(l)['name']:json.loads(l).get('seconds',0.) for l in path.open() if l.endswith('\n')}
    i=0
    if st.exists():i=json.loads(st.read_text())['epoch']
    known=list(manual())
    def mark(done,act):
        v=dict(started=begin,epoch=i,updated=now(),done=done,running=act,scored_validation_rows=len(old),deadline=END)
        f=st.with_suffix('.tmp');f.write_text(json.dumps(v));f.replace(st)
    def expire(*_):raise Expired()
    signal.signal(signal.SIGALRM,expire);signal.setitimer(signal.ITIMER_REAL,max(.1,END-time.time()))
    try:
        while time.time()<END:
            rem=END-time.time();mark(False,'precision feedback')
            try:subprocess_work('--search',6 if rem<75 else 17)
            except RuntimeError as exc:log(journal,dict(utc=now(),event='search chunk error',epoch=i,reason=str(exc)))
            rem=END-time.time()
            if rem<60:continue
            queue=[]
            cadence=5
            allocation=HERE/'allocation.json'
            if allocation.exists():cadence=max(2,int(json.loads(allocation.read_text()).get('adaptive_holdout_every',5)))
            if i%cadence==1:queue.extend(selectors())
            late=HERE/'new-cases.jsonl'
            if late.exists():
                queue.extend(json.loads(l) for l in late.open() if l.endswith('\n'))
            queue.extend(known);queue.extend(selectors())
            queue=[j for j in queue if j['name'] not in old]
            if allocation.exists():
                deferred=set(json.loads(allocation.read_text()).get('deferred_expensive_cases',[]))
                queue=[j for j in queue if j['name'] not in deferred]
            # Reserve time for short interactive adjustments at the deadline.
            if rem<600:queue=[j for j in queue if j['calls']<=32 and j['config']['modes']*j['config']['teeth']<=256]
            if queue:
                job=queue[0];mark(False,job['name']);log(journal,dict(utc=now(),event='begin physical holdout',epoch=i,name=job['name']))
                try:r=subprocess_work('--case',job)
                except RuntimeError as exc:r=dict(name=job['name'],config=job['config'],failed=str(exc),seconds=0.,utc=now())
                log(path,r);old[job['name']]=r['seconds']
            i+=1;mark(False,'completed epoch')
    except Expired:log(journal,dict(utc=now(),event='deadline',epoch=i))
    except Exception as exc:
        log(journal,dict(utc=now(),event='interrupted error',epoch=i,reason=repr(exc)))
        mark(False,'interrupted by '+repr(exc));raise
    mark(True,'finished wall-time budget')
if __name__=='__main__':
    if sys.argv[1:]==['--case']:print(json.dumps(trial(json.load(sys.stdin)),separators=(',',':'),allow_nan=False))
    elif sys.argv[1:]==['--search']:
        wanted=int(json.load(sys.stdin));allocation=HERE/'allocation.json'
        if allocation.exists():wanted=min(wanted,int(json.loads(allocation.read_text())['proposals_per_semantic_cycle']))
        runsearch(additional=wanted,honor_stop=False)
    else:main()
