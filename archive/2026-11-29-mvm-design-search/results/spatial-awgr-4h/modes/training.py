"""Matched shortlist tuning with physically routed calendars and separate matrix work regimes."""
from dataclasses import replace,asdict
import json,math,random,time,warnings,sys,signal
from fixed import reference,run
from weak import HERE,layout,END,weak
sys.path.insert(0,str(HERE))
from audit import floorplan,optical_calendar
from electrical import gate_schedule
from ring import replay
from guided import params,iso

class PilotTimeout(TimeoutError):
    pass

def bounded_pilot(c):
    # Large, high-rank fresh programs can otherwise consume minutes of an
    # adaptive proposal block. Longer independent holdouts use pacer.py and
    # keep their own explicit work allocation.
    def expired(*_):raise PilotTimeout('pilot reserved 35 s; long replay requires an explicit holdout')
    previous=signal.signal(signal.SIGALRM,expired);signal.setitimer(signal.ITIMER_REAL,35.)
    try:return replay(c,84219,6,1)
    finally:
        signal.setitimer(signal.ITIMER_REAL,0.)
        signal.signal(signal.SIGALRM,previous)

def sweep(roundno,seed):
    rng=random.Random(seed)
    # Persistently schedule all three development widths plus the archived size;
    # high spectral occupancy is always <=255 input pump lines at 25 GHz.
    n=[64,128,256,512,128,256,256,512][roundno%8]
    max_native_teeth=256 if rng.random()<.22 else 128
    modeset=[m for m in (1,2,4,8,16) if 16<=n//m<=max_native_teeth]
    if n==64 and roundno%3:modeset=[2,4]
    if n==128 and roundno%3:modeset=[2,4,8]
    m=rng.choice(modeset);k=n//m
    pitches=[x for x in (12.5,18.75,25.,37.5,50.) if (2*k-2)*x<=6500]
    pitch=25. if 25. in pitches and rng.random()<.55 else rng.choice(pitches)
    p=rng.choice([p for p in (1,2,4,8,16,32) if p<=k and 8<=n//p<=130])
    route=rng.choice(['travel','serpentine'] if m>1 else ['travel','block'])
    bus=rng.choice(['none','signal','both','both','idler'])
    loss=rng.choices(['low','medium','high'],[.70,.25,.05])[0]
    B=rng.choices([1,2,3],[.84,.13,.03])[0]
    e=rng.choices([0.,3.,10.,20.,33.],[.42,.16,.16,.10,.16])[0]
    mar=rng.choice([.35,.7,1.15])*e
    base=reference(m,k,p,loss=loss,route=route,common_bus=bus,
              fractional_flight=m>8 and route=='travel',
              gain_db=rng.uniform(22.7,28.9),trim_db=rng.uniform(-.75,.75),
              tree_layer_db=rng.choices([.01,.025,.05,.075],[.23,.5,.2,.07])[0],
              reads=rng.choices([1,96,256],[.14,.80,.06])[0],
              nsp=rng.choices([1.,1.6,2.3],[.08,.66,.26])[0],
              bright=rng.choices([40000,60000,90000,120000,140000,180000,240000,320000],
                                 [.06,.13,.12,.08,.05,.32,.16,.08])[0],
              u_ret=rng.uniform(.8,.91),pump_lap_db=rng.choices([1.08,2.5,5.],[.81,.14,.05])[0],
              read_gate_ps=e,read_margin_ps=mar,edge_ps=e or 1.5,guard_device=rng.choices(['active','passive'],[.91,.09])[0],
              pack_vectors=B,pack_pattern='uniform',code=rng.choices(['quadratic','flat'],[.8,.2])[0],
              guard_fit=1.,terminal_fit=1.,terminal_pad=rng.choice([2.,3.5,5.]),terminal_roll=rng.choice([1.5,2.5,3.5]),
              filter_reg=rng.choice([.03,.08,.18]),spill_reg=.15,slices=1,steps=2,walk_ps=0.,samples_per_tooth=4,
              model_fit=rng.choices(['none','scalar','block'],[.52,.33,.15] if n<256 else [.24,.42,.34])[0],
              fit_strength=rng.choice([.7,.86,1.]),fit_target_db=rng.choice([.12,.22,.35]),
              slope=rng.choices([.032,.008],[.86,.14])[0],spacing_ghz=pitch)
    # Require actual shifted supports and paid flight, and pay length-specific
    # propagation against the archived 140 ps lap at 0.08 dB/cm.
    for micro in (68.,80.,92.,96.,108.,120.,132.,140.,152.,168.,188.,208.,232.,260.,288.,320.,360.,400.):
        slot=micro*B;dl=(slot-140)*.299792458/2.2/10*.08
        c=replace(base,slot_ps=slot,lap_db=base.lap_db+dl,idler_lap_db=base.idler_lap_db+dl)
        try:
            d=asdict(c);clk=optical_calendar(d);f=floorplan(d)
            if clk['pass_signal_packet'] and f['positive_flight']:return c
        except ValueError:pass
    return c

def rank(r,weight):
    s,t=r['stages'];cost=max(x['fj_mac'] for x in (s,t));n=r['n']
    g=min(s['min_local_gain_db'],t['min_local_gain_db'])
    return (math.log1p(cost+r['gate1V_fj']*.6)+55*max(0,s['full_rms']-.10)+30*max(0,t['full_rms']-.15)+
        2.0*max(0,.10-g)+weight*max(0,r['cell_area']-50)/75+.2/(.045+r['tops']/r['cell_area']))
def runsearch(additional=None,honor_stop=True):
    outfile=HERE/'precision-guided.jsonl';status=HERE/'precision-guided-status.json';seen=set();bins={};i=0;loads=0
    if outfile.exists():
        for l in outfile.open():
            if not l.endswith('\n'):continue
            r=json.loads(l);i+=1;seen.add(r['id'])
            if 'stages' in r:bins.setdefault(r['n'],[]).append(r);loads+=1
    rng=random.Random(851093+i);begin=iso();initial_iteration=i
    def mark(done):
        jj=status.with_suffix('.tmp');jj.write_text(json.dumps(dict(started=begin,updated=iso(),rows=i,loaded=loads,done=done,until=END)));jj.replace(status)
    with outfile.open('a',buffering=1) as out:
        while (time.time()<END and (additional is None or i-initial_iteration<additional)
               and (not honor_stop or not (HERE/'precision-guided.stop').exists())):
            c=sweep(i,rng.randrange(10**9));n=c.modes*c.teeth;parent='sample'
            if bins.get(n) and rng.random()<.58:
                compatible=[r for r in bins[n] if r['config']['nsp']==c.nsp and r['config']['port_db']==c.port_db and r['config']['reads']==c.reads]
                if compatible:
                    rr=rng.sample(compatible,min(12,len(compatible)));w=rng.choice([.2,1.,2.5])
                    b=min(rr,key=lambda r:rank(r,w));d=b['config'];initial=type(c)(**d);first,second=b['stages']
                    g=min(first['min_local_gain_db'],second['min_local_gain_db']);parent=b['id'];how=rng.randrange(8)
                    if how==0:c=replace(initial,trim_db=max(-3.,min(1.8,initial.trim_db+.9*(rng.uniform(.12,.3)-g))))
                    elif how==1:c=replace(initial,gain_db=max(21.,min(29.5,initial.gain_db+rng.uniform(-1.7,1.7))),trim_db=max(-3.,min(1.6,initial.trim_db+.6*(.16-g))))
                    elif how==2:c=replace(initial,bright=c.bright,model_fit=c.model_fit,fit_target_db=c.fit_target_db)
                    elif how==3:c=replace(initial,guard_device=c.guard_device,code=c.code,terminal_pad=c.terminal_pad,terminal_roll=c.terminal_roll,filter_reg=c.filter_reg)
                    elif how==4:c=replace(initial,model_fit=c.model_fit,fit_strength=c.fit_strength,fit_target_db=c.fit_target_db,trim_db=c.trim_db)
                    elif how==5:c=replace(initial,u_ret=c.u_ret,pump_lap_db=c.pump_lap_db)
                    elif how==6:c=replace(c,gain_db=initial.gain_db,trim_db=initial.trim_db,model_fit=initial.model_fit)
                    else:c=replace(initial,tree_layer_db=c.tree_layer_db,common_bus=c.common_bus)
            d=asdict(c);uid=params(c)
            if uid in seen:continue
            seen.add(uid);r=dict(trial=i,id=uid,config=d,n=n,parent=parent,utc=iso())
            try:
                place=floorplan(d);clk=optical_calendar(d);r['cell_area']=place['nominal_occupied_optical_mm2'];r['timing_margin_ps']=clk['signal_margin_ps']
                r['min_free_mm']=place['shortest_signal_free_mm'];weakest=weak(d);r['weak_fj']=weakest['fj_mac']
                if not place['positive_flight'] or not clk['pass_signal_packet']:r['disposition']='timing or geometry'
                elif weakest['fj_mac']>55 or n/c.parallel>144:r['disposition']='high-drive screen'
                else:
                    with warnings.catch_warnings():
                        warnings.simplefilter('ignore',RuntimeWarning);z=bounded_pilot(c)
                    if 'failed' in z:r['disposition']=z['failed']
                    else:
                        r.update(stages=z['stages'],rate=z['rate_gvec_s'],tops=z['tops'],disposition='two-stage loaded')
                        if not all(math.isfinite(v) for st in r['stages'] for v in st.values()):raise ValueError('nonfinite result')
                        r['gate1V_fj']=gate_schedule(d)['equivalent_device_ps_linear_ramps']/50.*1000/n**2
                        r['ranking']=rank(r,.7);bins.setdefault(n,[]).append(r);loads+=1
            except (ValueError,ArithmeticError,MemoryError,PilotTimeout) as err:r['disposition']=str(err);r.pop('stages',None)
            i+=1;out.write(json.dumps(r,separators=(',',':'),allow_nan=False)+'\n')
            if i%8==0 or i==1:mark(False)
    mark(True)
if __name__=='__main__':runsearch()
