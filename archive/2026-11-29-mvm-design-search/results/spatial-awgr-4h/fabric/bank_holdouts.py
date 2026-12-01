"""Independent, physically sequenced native-bus qualification and sensitivities.

The deck is fixed before running holdouts. Each 96-use result carries the exact
cold plus 95 realized refill energies. Its independent second layer receives the
first's complete emitted optical packet. In fresh mode every record independently
draws two new matrices and vectors and uses direct pump injection without reuse.
"""
import argparse,datetime,gzip,json,math
from pathlib import Path
from banked_star import config,replay
from bank_geometry import audit

HERE=Path(__file__).resolve().parent
CASES={
    'one-64':(1,8,1,25.),'two-64':(2,8,1,25.),'one-128':(1,8,2,25.),
    'two-128':(2,8,2,25.),'one-256':(1,8,4,12.5),'four-64':(4,8,1,25.),
    'one-64-compact':(1,4,4,25.),'two-64-compact':(2,4,4,25.),
    'one-144':(1,6,4,22.),'two-108':(2,6,3,25.),'one-180':(1,6,5,18.),
    'one-192':(1,8,3,16.5),'two-96':(2,4,6,25.),
    'two-64-wide-pitch':(2,8,1,50.),'four-32-wide-pitch':(4,4,2,100.),
    'one-196':(1,7,4,16.5),'two-144':(2,6,4,22.),'one-225':(1,5,9,14.4),
    'two-125':(2,5,5,25.),'two-128-slim':(2,4,8,25.),'two-180':(2,6,5,18.),
    'one-250':(1,5,10,12.5),'two-256':(2,8,4,12.5),'two-192':(2,8,3,16.5),
}
PROFILES={
    'nominal':{},
    'locked':dict(return_jitter_fs=1.,lap_phase=.002,facet_offset=.07,facet_jitter=.02),
    'measured-ported':dict(return_jitter_fs=3.,lap_phase=.006,port_db=3.6,xt_db=15.,isolation_db=25.,facet_offset=.7,facet_jitter=.03),
    'measured-ported-locked':dict(return_jitter_fs=1.,lap_phase=.002,port_db=3.6,xt_db=15.,isolation_db=25.,facet_offset=.07,facet_jitter=.02),
    'psr-source-upper':dict(return_jitter_fs=3.,lap_phase=.006,port_db=4.6,xt_db=15.,isolation_db=20.,
                           facet_offset=.7,facet_jitter=.03,lap_db=1.15,idler_db=1.15),
    'psr-source-mid':dict(return_jitter_fs=1.,lap_phase=.002,port_db=4.1,xt_db=15.,isolation_db=23.3,
                         facet_offset=.07,facet_jitter=.02,lap_db=.65,idler_db=.65),
    'as-built':dict(as_built_signal_fs=8.,as_built_idler_fs=8.,temperature_signal_fs=1.,temperature_idler_fs=1.),
    'rotated-as-built':dict(as_built_signal_fs=8.,as_built_idler_fs=8.,temperature_signal_fs=1.,temperature_idler_fs=1.,signal_hop=0,idler_hop=-1),
    'reflective-target':dict(clock_route='reflective',junction_er_s_db=32.,junction_er_i_db=32.,junction_angle_sigma=.002,
        junction_phase_style='dual',junction_phase_seed=433,return_jitter_fs=1.,lap_phase=.002,isolation_db=55.,facet_offset=.07,
        terminal_s_leak_db=43.,port_db=2.25,lap_db=.18,idler_db=.21),
    'reflective-center':dict(clock_route='reflective',junction_er_s_db=20.,junction_er_i_db=20.,junction_angle_sigma=.005,
        junction_phase_style='dual',junction_phase_seed=433,return_jitter_fs=1.,lap_phase=.002,isolation_db=45.,facet_offset=.07,
        terminal_s_leak_db=43.,port_db=3.6,lap_db=.24,idler_db=.45,xt_db=15.),
    'reflective-band-edge':dict(clock_route='reflective',junction_er_s_db=10.,junction_er_i_db=10.,junction_angle_sigma=.01,
        junction_phase_style='dual',junction_phase_seed=433,return_jitter_fs=3.,lap_phase=.006,isolation_db=45.,facet_offset=.7,
        terminal_s_leak_db=43.,port_db=3.6,lap_db=.3,idler_db=.45,xt_db=15.),
}
def setup(name,profile):
    h,m,d,pitch=CASES[name];g=2 if m%2==0 else 1
    c=config(h,m,g,pitch,d,'uniform-walk');F=m*m*d
    # A single common bias/drive setting is fixed by geometry, not by test seed.
    c.update(gain_db=26.5,trim_db=.36,sat_pj=70.,fit_steps=4,fit_terminal=True,band_order=4,band_pad=8.,
             fs=h*F*math.ceil(4/h),slices=4,clock_ps=240. if pitch<20 else 160.,nr_streams=2,gate_length=1.9,device_seed=4177)
    c.update(PROFILES[profile])
    gg=audit(h,m,d,g,pitch,c['clock_ps'],c['gate_length'],c['nr_streams'])
    if not gg or not gg['schedule_ok'] or not gg['uniform_starts']:
        c['nr_streams']=1;gg=audit(h,m,d,g,pitch,c['clock_ps'],c['gate_length'],1)
    if not gg or not gg['schedule_ok']:raise RuntimeError('No legal clock for frozen case '+name)
    if c.get('clock_route')=='reflective':
        from reflect_geometry import geometry
        gg=geometry(h,m,d,g,pitch,c['clock_ps'],c['gate_length'],c['nr_streams'])
    c['issue_ps']=gg['issue_ps'];return c,gg

def small(q):return [(None if v is None else round(v,4)) for a in q['layers'] for v in (a['reused_core_fj'],a['full_rms'],a['min_local_gain_db'])]
def main():
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--cases',nargs='+',required=True);p.add_argument('--profiles',nargs='+',default=['nominal','locked'])
    p.add_argument('--seeds',nargs='+',type=int,default=[730223,946327,530077]);p.add_argument('--calls',type=int,default=96);p.add_argument('--streams',type=int,default=1)
    p.add_argument('--reads',type=int,default=96);p.add_argument('--kinds',nargs='+',default=['dense']);p.add_argument('--probe',default='dense');p.add_argument('--overrides',default='{}');a=p.parse_args()
    path=HERE/(a.name+'.jsonl');old={tuple(z['index']) for line in path.open() for z in [json.loads(line)]} if path.exists() else set()
    for seed in a.seeds:
        for profile in a.profiles:
            for name in a.cases:
                for kind in a.kinds:
                    ix=(seed,profile,name,kind); 
                    if ix in old:continue
                    c,gg=setup(name,profile);c.update(json.loads(a.overrides));c['device_seed']=198197+seed%19997;c['reads']=a.reads
                    row=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),index=ix,geometry=gg)
                    try:
                        result=replay(c,seed,a.calls,a.streams,kind,a.probe)
                        json.dumps(result,allow_nan=False)
                        row['result']=result
                    except (ValueError,ArithmeticError) as exc:row['rejected']=str(exc)
                    with path.open('a') as f:f.write(json.dumps(row,separators=(',',':'),allow_nan=False)+'\n')
                    print(ix,small(result) if 'result' in row else row['rejected'],flush=True)
if __name__=='__main__':main()
